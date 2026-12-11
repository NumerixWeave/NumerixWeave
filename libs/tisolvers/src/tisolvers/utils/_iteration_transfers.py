"""Attribute host crossings to the solver iteration executing in this context."""

import functools
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import count
from statistics import fmean, median

KINDS = (
    "scalar_read",
    "indexed_read",
    "component_read",
    "component_lookup",
    "to_numpy",
    "from_numpy",
    "kernel_arg_upload",
    "kernel_return",
    "sync",
)
_ids = count(1)
_current = ContextVar("transfer_solve", default=())
_section = ContextVar("transfer_section", default=None)


def _metrics():
    return {
        kind: {"count": 0, "seconds": 0.0, "backlog_seconds": 0.0, "bytes": 0} for kind in KINDS
    }


def _wait(metrics):
    return sum(m["seconds"] for k, m in metrics.items() if k != "kernel_arg_upload")


def _backlog(metrics):
    return sum(m["backlog_seconds"] for m in metrics.values())


class Solve:
    def __init__(self, instance, solver, guard, parent, split, scope="solve"):
        self.instance = instance
        self.guard = guard
        self.identity = {
            "solver": solver,
            "solve_id": next(_ids),
            "scope": scope,
            "parent_solve_id": parent.identity["solve_id"] if parent else None,
            "parent_iteration": parent.iterations if parent else None,
            "split": split,
        }
        self.iterations = 0
        self.waits = []
        self.warm_waits = []
        self.backlog = 0.0
        self.section_seconds = Counter()
        self.section_backlog = Counter()
        self.warm_section_seconds = Counter()
        self.warm_section_backlog = Counter()
        self.row = self.new_row("setup")

    def new_row(self, kind):
        return dict(
            self.identity,
            type=kind,
            iteration=self.iterations,
            first_use_read=False,
            kinds=_metrics(),
            unmeasured_in_iteration=Counter(),
        )

    def start(self):
        self.flush()
        self.iterations += 1
        self.row = self.new_row("iteration")
        if self.identity["solver"] in ("lbfgs", "lbfgs_box", "lbfgs_mixed_box"):
            self.row["sections"] = {key: _metrics() for key in ("two_loop", "history_update")}
        elif self.identity["solver"] == "safeguarded_anderson":
            self.row["sections"] = {"proposal": _metrics()}

    def flush(self):
        if self.row is None:
            return
        if self.row["type"] == "iteration":
            metrics = self.row["kinds"]
            wait = _wait(metrics)
            self.waits.append(wait)
            if not self.row["first_use_read"]:
                self.warm_waits.append(wait)
            self.backlog += _backlog(metrics)
            for name, metrics in self.row.get("sections", {}).items():
                seconds = _wait(metrics)
                backlog = _backlog(metrics)
                self.section_seconds[name] += seconds
                self.section_backlog[name] += backlog
                if not self.row["first_use_read"]:
                    self.warm_section_seconds[name] += seconds
                    self.warm_section_backlog[name] += backlog
        self.guard.on_record(self.row)
        self.row = None

    def finish(self):
        self.flush()
        row = dict(
            self.identity,
            type="summary",
            iterations=self.iterations,
            mean_host_wait_seconds=fmean(self.waits) if self.waits else None,
            median_host_wait_seconds=median(self.waits) if self.waits else None,
            steady_state_iterations=len(self.warm_waits),
            steady_state_mean_host_wait_seconds=fmean(self.warm_waits) if self.warm_waits else None,
            mean_backlog_seconds=self.backlog / self.iterations if self.iterations else None,
        )
        if self.section_seconds:
            row["section_mean_host_wait_seconds"] = {
                k: v / self.iterations for k, v in self.section_seconds.items()
            }
            row["section_mean_backlog_seconds"] = {
                k: v / self.iterations for k, v in self.section_backlog.items()
            }
            for metric, sums in (
                ("host_wait", self.warm_section_seconds),
                ("backlog", self.warm_section_backlog),
            ):
                row[f"section_steady_state_mean_{metric}_seconds"] = {
                    k: sums[k] / len(self.warm_waits) if self.warm_waits else None
                    for k in self.section_seconds
                }
        self.guard.on_record(row)


def start_iteration():
    for run in _current.get():
        run.start()


def measuring():
    runs = _current.get()
    return runs and runs[0].row is not None


def current_runs():
    return _current.get()


def count_unmeasured(run, name):
    run.row["unmeasured_in_iteration"][name] += 1
    section = _section.get()
    if section in run.row.get("sections", {}):
        sections = run.row.setdefault("section_unmeasured_in_iteration", {})
        sections.setdefault(section, Counter())[name] += 1


def metrics_for(run, kind):
    yield run.row["kinds"][kind]
    section = _section.get()
    if section in run.row.get("sections", {}):
        yield run.row["sections"][section][kind]


def add(kind, seconds, size, backlog):
    for run in _current.get():
        for metric in metrics_for(run, kind):
            metric["seconds"] += seconds
            metric["backlog_seconds"] += backlog
            metric["bytes"] += size


@contextmanager
def observing(runs):
    token = _current.set(runs)
    section = _section.set(None)
    try:
        yield
    finally:
        _section.reset(section)
        _current.reset(token)


@contextmanager
def section_named(name):
    token = _section.set(name)
    try:
        yield
    finally:
        _section.reset(token)


def install(patch, guards):
    from ..linear.bicgstab import BiCGSTABSolver
    from ..linear.cg_pcg import CGPCGSolver
    from ..linear.gmres import GMRESSolver
    from ..nonlinear.anderson import AndersonMixer
    from ..nonlinear.lbfgs_adapt import LBFGSAdapter
    from ..nonlinear.lbfgs_box import LBFGSBoxAdapter
    from ..nonlinear.lbfgs_mixed_box import MixedLBFGSHistory, MixedProjectedLBFGS
    from ..nonlinear.safeguarded_anderson import SafeguardedAndersonFixedPoint, TensorAndersonMixer

    def instrument(cls, method, solver, standalone=False):
        original = getattr(cls, method)

        @functools.wraps(original)
        def wrapped(instance, *args, **kwargs):
            parents = _current.get()
            if standalone and parents:
                parent = parents[0]
                if solver in ("lbfgs", "lbfgs_box") and parent.instance is instance:
                    start_iteration()
                    return original(instance, *args, **kwargs)
                if (
                    solver == "tensor_anderson"
                    and getattr(parent.instance, "mixer", None) is instance
                ):
                    with section_named("proposal"):
                        return original(instance, *args, **kwargs)

            runs = []
            split = any(g.split for g in guards)
            for guard in guards:
                parent = next((run for run in parents if run.guard is guard), None)
                if standalone:
                    # The caller owns the outer loop. Only the observed sequence
                    # of proposals or steps on this instance has a known length.
                    key = (
                        instance,
                        parent.identity["solve_id"] if parent else None,
                        parent.iterations if parent else None,
                        split,
                    )
                    if key not in guard._sequences:
                        guard._sequences[key] = Solve(
                            instance, solver, guard, parent, split, "instance_sequence"
                        )
                    runs.append(guard._sequences[key])
                else:
                    name = getattr(instance, "_transfer_guard_name", solver)
                    runs.append(Solve(instance, name, guard, parent, split))

            with observing(runs):
                if standalone:
                    start_iteration()
                try:
                    return original(instance, *args, **kwargs)
                finally:
                    for run in runs:
                        if standalone:
                            run.flush()
                        else:
                            run.finish()

        patch(cls, method, wrapped)

    for cls, name in (
        (BiCGSTABSolver, "bicgstab"),
        (GMRESSolver, "gmres"),
        (LBFGSAdapter, "lbfgs"),
        (LBFGSBoxAdapter, "lbfgs_box"),
        (MixedProjectedLBFGS, "lbfgs_mixed_box"),
        (SafeguardedAndersonFixedPoint, "safeguarded_anderson"),
    ):
        instrument(cls, "solve", name)
    for name in ("cg", "pcg", "device_diagonal_pcg"):
        instrument(CGPCGSolver, f"_solve_{name}", name)
    instrument(AndersonMixer, "_propose", "anderson", standalone=True)
    instrument(TensorAndersonMixer, "propose_into", "tensor_anderson", standalone=True)
    instrument(TensorAndersonMixer, "proposal_reason", "tensor_anderson", standalone=True)
    instrument(LBFGSAdapter, "step", "lbfgs", standalone=True)
    instrument(LBFGSBoxAdapter, "_box_step", "lbfgs_box", standalone=True)

    def instrument_section(cls, method, section):
        original = getattr(cls, method)

        @functools.wraps(original)
        def wrapped(instance, *args, **kwargs):
            if not measuring():
                return original(instance, *args, **kwargs)
            solver = _current.get()[0].instance
            if cls is MixedLBFGSHistory:
                if getattr(solver, "history", None) is not instance:
                    return original(instance, *args, **kwargs)
            elif solver is not instance:
                return original(instance, *args, **kwargs)
            with section_named(section):
                return original(instance, *args, **kwargs)

        patch(cls, method, wrapped)

    instrument_section(LBFGSAdapter, "_compute_direction", "two_loop")
    instrument_section(LBFGSAdapter, "_update_history", "history_update")
    instrument_section(LBFGSBoxAdapter, "_store_pair", "history_update")
    instrument_section(LBFGSBoxAdapter, "_finish_box_step", "history_update")
    instrument_section(MixedLBFGSHistory, "apply_inverse", "two_loop")
    instrument_section(MixedLBFGSHistory, "update", "history_update")
