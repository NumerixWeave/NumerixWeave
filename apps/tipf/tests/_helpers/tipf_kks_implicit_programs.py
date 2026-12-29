"""Rank programs for the KKS ``implicit_fd`` step on x-slabs.

The functions named ``rank_*`` run inside :func:`tidist.testing.run_ranks` children (CPU
Taichi in f64, loopback transport) and must stay importable by module name. Every rank builds
the scenario through the manager; rank 0 also builds the serial run in the same process.

The physics, grids and perturbation are those of :mod:`tipf_kks_slab_programs`, with a smaller
perturbation and the settings that make the serial Newton solve converge from a config: the
partition Newton stops at 1e-10, because its stopping noise enters the finite-difference
Jacobian, and ``newton_tol`` keeps its default 1e-8.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from tipf_kks_slab_programs import QUANTITIES, SkipExchanges, Views, full_array, scenario_config

#: name -> (scenario of ``tipf_kks_slab_programs`` or None, faces set on top of its own).
KKS_IMPLICIT_SCENARIOS: dict[str, tuple[str, dict[str, dict[str, dict[str, Any]]]]] = {
    "neumann_2d": ("01a_case2_2d", {}),
    # phis periodic and c Neumann along x, so the two topologies differ at the domain edge.
    "mixed_policies_2d": ("mixed_policies_2d", {}),
    # CASE_5 has liquid at x_min; the reservoir holds it slightly below its start value.
    "reservoir_2d": ("02a_case5_2d", {"c": {"x_min": {"kind": "dirichlet", "value": [0.94]}}}),
    # Three-component Dirichlet values on both cut-axis faces, near the CASE_2 state there.
    "phis_dirichlet_2d": (
        "01a_case2_2d",
        {
            "phis": {
                "x_min": {"kind": "dirichlet", "value": [0.0, 1.0, 0.0]},
                "x_max": {"kind": "dirichlet", "value": [0.01, 0.98, 0.01]},
            }
        },
    ),
    # z-dependent perturbation, periodic z, the 19-point stencils.
    "neumann_3d": ("01b_case2_3d", {}),
}

#: Scenarios run in check mode (NaN ghost planes before every exchange and after every load).
KKS_IMPLICIT_CHECKED = frozenset({"reservoir_2d", "neumann_3d"})

#: Scenarios whose concentration faces are all closed, so the inventory is conserved.
KKS_IMPLICIT_CLOSED = frozenset(KKS_IMPLICIT_SCENARIOS) - {"reservoir_2d"}

KKS_IMPLICIT_STEPS = 3

#: Relative amplitudes of the start perturbation of ``phis`` and ``c``; c stays below 1.
AMPLITUDES = (0.1, 0.01)

#: Requested step per concentration update and dimension [s]. ``explicit``: 0.4 dt_c in 2-D and
#: 0.6 dt_c in 3-D, below every limit of the model. The others: 9.6 dt_c.
TIME_STEPS = {
    "explicit": {2: 1.0e-9, 3: 1.0e-9},
    "subcycled": {2: 2.4e-8, 3: 1.6e-8},
    "linearly_implicit": {2: 2.4e-8, 3: 1.6e-8},
}


def kks_implicit_config(
    name: str,
    directory: str | Path,
    *,
    update: str = "explicit",
    decomposition: str = "x_slab",
    krylov: str = "gmres",
    n_steps: int = KKS_IMPLICIT_STEPS,
    check_halos: bool | None = None,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The raw ``implicit_fd`` config of scenario ``name``; ``options`` go into
    ``solver.implicit``."""
    base, faces = KKS_IMPLICIT_SCENARIOS[name]
    check = name in KKS_IMPLICIT_CHECKED if check_halos is None else check_halos
    raw = scenario_config(
        base, directory, decomposition=decomposition, check_halos=check, n_steps=n_steps
    )
    raw["name"] = name
    raw["allow_experimental"] = True  # also without a decomposition: linearly_implicit needs it
    for field, policy in faces.items():
        raw["bc"]["fields"][field].update(policy)
    raw["time"]["dt"] = TIME_STEPS[update][raw["grid"]["dims"]]
    raw["solver"] = {
        "kind": "implicit_fd",
        "newton_max_iter": 100,
        "newton_norm_tol": 1.0e-10,
        "newton_res_tol": 1.0e-10,
        "implicit": {"krylov": krylov, "concentration_update": update, **(options or {})},
    }
    return raw


def build(name: str, directory: Path, *, context: Any = None, **overrides: Any) -> Any:
    """The manager of scenario ``name``: x_slab with ``context``, else serial."""
    from tipf.Sim_managers.config.schema import SimConfig
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    if context is None:
        overrides["decomposition"] = "none"
    raw = kks_implicit_config(name, directory, **overrides)
    return UnifiedSimManager(SimConfig.model_validate(raw), context=context)


def diagnostics(manager: Any) -> dict[str, Any]:
    """Inventory, energy and simplex error of the whole grid (collective on slabs)."""
    model = manager._legacy_model
    if manager._context is None:
        return model.owned_diagnostics()
    from tipf.parallel.slab import global_kks_diagnostics

    return global_kks_diagnostics(manager._context, model)


def trajectory(manager: Any, steps: int = KKS_IMPLICIT_STEPS) -> dict[str, Any]:
    """Perturbed start, then per step the owned state, the solve's outcome, the diagnostics
    and, on slabs, the number of model-field exchanges beside the residual evaluations."""
    views = Views(manager)
    views.perturb(AMPLITUDES)
    model, strategy = views.model, manager._strategy
    exchange = getattr(manager, "_halo_exchange", None)
    out: dict[str, Any] = {
        "start": {"phis": views.get(model.phis), "c": views.get(model.c)},
        "dt": float(model.dt[None]),
        "dt_c": model.dt_c,
        "states": [],
        "solve": [],
        "exchanges": [],
        "diagnostics": [diagnostics(manager)],
    }
    for step in range(steps):
        before = 0 if exchange is None else exchange.refreshes
        result = strategy.step(step)
        solve = strategy.last_result
        out["states"].append(views.quantities())
        out["solve"].append(
            {
                "status": solve["status"],
                "newton": solve["iters"],
                "krylov": solve["total_krylov_iters"],
                "c_substeps": result.c_substeps,
                "c_linear_iters": result.c_linear_iters,
            }
        )
        if exchange is not None:
            evaluations = strategy._solver.residual_evaluations
            out["exchanges"].append(exchange.refreshes - before - evaluations)
        out["diagnostics"].append(diagnostics(manager))
    return out


def rank_kks_implicit_compare(
    ctx: Any, cases: list[tuple[str, str, str]], root: str
) -> dict[str, Any]:
    """Each ``(scenario, concentration update, krylov)`` as x_slab, and serially on rank 0.

    The serial solvers reduce over a one-rank space, as a slab's do.
    """
    from tipf_imex_slab_programs import serial_solvers_on_a_one_rank_space

    result: dict[str, Any] = {"slab": {}, "serial": {}, "start": {}}
    for case in cases:
        name, update, krylov = case
        key = "/".join(case)
        directory = Path(root) / update / krylov / name
        options = {"update": update, "krylov": krylov}
        manager = build(name, directory / "x_slab", context=ctx, **options)
        result["start"][key] = manager._grid.owned_start
        result["slab"][key] = trajectory(manager)
        if ctx.rank == 0:
            with serial_solvers_on_a_one_rank_space():
                serial = build(name, directory / "serial", **options)
            result["serial"][key] = trajectory(serial)
    return result


class SkipSubstepRefreshes:
    """Exchange wrapper that leaves out every refresh of ``names`` that completes no started
    exchange: the ones between the sub-steps of the concentration update."""

    def __init__(self, inner: Any, names: tuple[str, ...]) -> None:
        self._inner = inner
        self._names = names

    def start(self, name: str) -> None:
        self._inner.start(name)

    def refresh(self, name: str) -> None:
        if name not in self._names or name in self._inner.in_flight():
            self._inner.refresh(name)


def rank_kks_implicit_faulty_exchange(
    ctx: Any,
    name: str,
    update: str,
    root: str,
    skipped: tuple[str, ...],
    between_substeps: bool = False,
) -> dict[str, Any]:
    """The x_slab trajectory with the exchanges of ``skipped`` left out after the first step, or
    ``between_substeps`` in every step; the serial run on rank 0."""
    manager = build(name, Path(root) / "fault", context=ctx, update=update, check_halos=False)
    ops = manager._strategy.ops
    skip = SkipSubstepRefreshes if between_substeps else SkipExchanges
    ops._exchange = skip(ops._exchange, skipped)
    manager._halo_exchange = None
    result = {"slab": trajectory(manager)}
    if ctx.rank == 0:
        result["serial"] = trajectory(build(name, Path(root) / "serial", update=update))
    return result


def _solid_and_mixed(shape: tuple[int, ...], cut: int) -> tuple[np.ndarray, np.ndarray]:
    """Pure phase 1 below global plane ``cut``, one tenth liquid from there on, with ``c``."""
    phis = np.zeros((*shape, 3))
    phis[..., 0] = 1.0
    phis[cut:] = (0.9, 0.0, 0.1)
    # Equilibrium concentrations of the solid and the liquid at 900 K.
    c = (phis * np.array([0.01, 0.01, 100.0 / 105.0])).sum(axis=-1, keepdims=True)
    return phis, c


class _GateFrozen(Exception):
    """Ends a step once its activity gate is frozen."""


def _step_up_to_the_frozen_gate(strategy: Any) -> None:
    """Run ``strategy.step(0)`` until it has frozen the activity gate, and leave it there.

    The Newton solve that follows does not converge from a sharp jump, on one process either,
    and the gate does not depend on it. A step that never freezes a gate is an error.
    """
    freeze = strategy._freeze_phi_gate

    def freeze_and_stop() -> None:
        freeze()
        raise _GateFrozen

    strategy._freeze_phi_gate = freeze_and_stop
    try:
        strategy.step(0)
    except _GateFrozen:
        return
    raise AssertionError("the step froze no activity gate")


def rank_kks_gate_at_the_cut(ctx: Any, root: str, skip_refresh: bool) -> dict[str, Any]:
    """The activity gate one step freezes when its start state differs from the ghost planes.

    The ghost planes hold a pure solid. Then a mixed region that begins at the first plane of
    rank 1 is written on the owned planes only, as an accepted step leaves them. The last
    plane of rank 0 is pure, so its gate is open only if the step refreshed ``phis`` first.
    ``skip_refresh`` leaves out the first refresh of ``phis`` in the step. Rank 0 also returns
    the serial gate. The step ends when the gate is frozen, before the solve.
    """
    name = "neumann_2d"
    manager = build(name, Path(root) / "x_slab", context=ctx, check_halos=False)
    model, views, ops = manager._legacy_model, Views(manager), manager._strategy.ops
    shape = tuple(model.global_size)
    cut = -(-shape[0] // ctx.size)
    solid, _ = _solid_and_mixed(shape, shape[0])
    phis, c = _solid_and_mixed(shape, cut)
    views.put(model.phis, solid[views.x_range()])
    manager._halo_exchange.refresh("phis")
    views.put(model.phis, phis[views.x_range()])
    views.put(model.c, c[views.x_range()])
    skipped = [0]
    if skip_refresh:
        refresh = ops.refresh

        def without_the_first(name: str) -> None:
            if name == "phis" and not skipped[0]:
                skipped[0] += 1
                return
            refresh(name)

        ops.refresh = without_the_first
    _step_up_to_the_frozen_gate(manager._strategy)
    lo, hi = manager._grid.owned_storage
    result: dict[str, Any] = {
        "gate": full_array(model._phi_gate)[lo:hi],
        "skipped": skipped[0],
        "cut": cut,
    }
    if ctx.rank == 0:
        serial = build(name, Path(root) / "serial")
        serial_views = Views(serial)
        serial_views.put(serial._legacy_model.phis, phis)
        serial_views.put(serial._legacy_model.c, c)
        _step_up_to_the_frozen_gate(serial._strategy)
        result["serial"] = full_array(serial._legacy_model._phi_gate)
    return result


def rank_kks_implicit_failure(ctx: Any, fault: str, update: str, root: str) -> dict[str, Any]:
    """One step with ``fault`` injected; report what this rank raised and the state after it.

    ``nonfinite_rate``: a rate of rank 1 is NaN in every residual. ``c_range``: a cell of rank
    1 holds c = 1.5 after the concentration update. ``unequal_dt_c``: the ``dt_c`` of rank 1
    is one ulp larger. ``large_dt``: ``dt`` is twice ``dt_c`` on every rank.
    ``nonfinite_c_rate``: the species rate of rank 1 holds a NaN when the linearly implicit
    solve reads it. ``cg_maxiter``: that solve may take one iteration only.
    """
    options = {"concentration_linear": {"maxiter": 1}} if fault == "cg_maxiter" else None
    manager = build("neumann_2d", Path(root) / fault, context=ctx, update=update, options=options)
    views = Views(manager)
    views.perturb(AMPLITUDES)
    strategy, model = manager._strategy, manager._legacy_model
    cell = (manager._grid.owned_storage[0] + 1, 3)
    if fault == "nonfinite_rate" and ctx.rank == 1:
        assemble = strategy.ops.assemble

        def with_a_nan(F: Any, x: Any, phis: Any, phi_old: Any, rate: Any, dt: float) -> None:
            rate[cell][0] = float("nan")
            assemble(F, x, phis, phi_old, rate, dt)

        strategy.ops.assemble = with_a_nan
    elif fault == "c_range" and ctx.rank == 1:
        writeback = model.boundary.final_writeback

        class Planted:
            """The bound plan, whose writeback also plants the bad concentration."""

            def __getattr__(self, name: str) -> Any:
                return getattr(model.boundary, name)

            def final_writeback(self) -> None:
                writeback()
                model.c[cell][0] = 1.5

        strategy._boundary_plan = Planted()
    elif fault == "unequal_dt_c" and ctx.rank == 1:
        model._dt_c[None] = float(np.nextafter(model.dt_c, np.inf))
    elif fault == "nonfinite_c_rate" and ctx.rank == 1:
        compute_c_rate = model.compute_c_rate

        def with_a_nan_rate() -> None:
            compute_c_rate()
            model.c_rate[cell][0] = float("nan")

        model.compute_c_rate = with_a_nan_rate
    elif fault == "large_dt":
        model.dt[None] = 2.0 * model.dt_c
    before, c_before = views.get(model.phis), views.get(model.c)
    refreshes = manager._halo_exchange.refreshes
    outcome: dict[str, Any] = {"type": None, "message": ""}
    try:
        strategy.step(0)
    except Exception as exc:
        outcome = {"type": type(exc).__name__, "message": str(exc)}
    return {
        **outcome,
        "unchanged": bool(np.array_equal(before, views.get(model.phis))),
        "c_unchanged": bool(np.array_equal(c_before, views.get(model.c))),
        "refreshes": manager._halo_exchange.refreshes - refreshes,
        "in_flight": manager._halo_exchange.in_flight(),
    }


def rank_kks_subcycle_retry(ctx: Any, root: str, max_substeps: int) -> dict[str, Any]:
    """One sub-cycled step in which one cell of rank 1 leaves c = 1.5 at the end of the first
    attempt, on slabs and, with the same cell, serially on rank 0.

    With ``max_substeps`` below twice the planned count the retry is not allowed. Else each run
    is followed by a clean one that starts with twice the planned count.
    """
    options = {"update": "subcycled", "options": {"subcycle": {"max_substeps": max_substeps}}}
    managers = [build("neumann_2d", Path(root) / "x_slab", context=ctx, **options)]
    if ctx.rank == 0:
        managers.append(build("neumann_2d", Path(root) / "serial", **options))
    outcomes = []
    planned = managers[0]._strategy._c_stage.planned_substeps(
        float(managers[0]._legacy_model.dt[None])
    )
    if max_substeps >= 2 * planned:
        options["options"]["subcycle"]["substeps"] = 2 * planned
        for manager in list(managers):
            context = manager._context
            where = Path(root) / ("serial_clean" if context is None else "x_slab_clean")
            managers.append(build("neumann_2d", where, context=context, **options))
    for manager in managers:
        clean = manager.cfg.solver.implicit.subcycle.substeps != "auto"
        views = Views(manager)
        views.perturb(AMPLITUDES)
        model, strategy = manager._legacy_model, manager._strategy
        plane = -(-model.global_size[0] // ctx.size) + 1  # the second plane of rank 1
        if views.slab:
            grid = manager._grid
            owned = grid.owned_start <= plane < grid.owned_stop
            plane += grid.halo - grid.owned_start
        else:
            owned = True
        calls = [0]
        coefficients: list[np.ndarray] = []
        compute_c = model.compute_c

        def planted(
            model: Any = model,
            compute_c: Any = compute_c,
            calls: list[int] = calls,
            planned: int = planned,
            cell: tuple[int, int] = (plane, 3),
            owned: bool = owned and not clean,
            views: Any = views,
            coefficients: list[np.ndarray] = coefficients,
        ) -> None:
            coefficients.append(views.get(model.D_phi_i))
            compute_c()
            calls[0] += 1
            if owned and calls[0] == planned:
                model.c[cell][0] = 1.5

        model.compute_c = planted
        before = views.get(model.c)
        outcome: dict[str, Any] = {"type": None, "message": ""}
        try:
            strategy.step(0)
        except Exception as exc:
            outcome = {"type": type(exc).__name__, "message": str(exc)}
        last = strategy._c_stage.last
        outcomes.append(
            {
                **outcome,
                "planned": planned,
                "calls": calls[0],
                "n_sub": last.n_sub,
                "retries": last.retries,
                "partition_nonconverged": last.partition_nonconverged,
                "dt_restored": float(model.dt[None]) == manager.cfg.time.dt / model.t_f,
                "c_unchanged": bool(np.array_equal(before, views.get(model.c))),
                "state": views.quantities(),
                "coefficients": coefficients,
            }
        )
    names = ["slab", "serial"] if ctx.rank == 0 else ["slab"]
    names += [f"{name}_clean" for name in names] if len(outcomes) > len(names) else []
    return {"serial": None, **dict(zip(names, outcomes, strict=True))}


def rank_c_operator_cases(ctx: Any, cases: list[tuple], stale: bool) -> list[dict[str, Any]]:
    """This rank's owned rows of the concentration operator for each ``(shape, faces, coeff,
    lifted, diffusivity)``, probed column by column.

    ``stale`` leaves out the refresh of the coefficient, whose ghost planes then hold zero.
    """
    import taichi as ti
    from tipf_imex_slab_programs import slab_setup

    from tipf.parallel.imex import SlabVariableHelmholtzOperator
    from tipf.parallel.slab import scatter_owned

    results = []
    for shape, faces, coeff, lifted, diffusivity in cases:
        grid, bound, _ = slab_setup(ctx, shape, faces)
        coefficient = ti.field(ti.f64, shape=grid.d_size)
        scatter_owned(coefficient, grid, diffusivity[grid.owned_start : grid.owned_stop])
        op = SlabVariableHelmholtzOperator(
            ctx,
            grid,
            bound.neighbor_map("phis"),
            bound.plan.face_codes("phis"),
            coefficient=coefficient,
            dx=0.5,
            free_mask=bound.free_mask("phis") if lifted else None,
        )
        op.set_coeff(coeff)
        if not stale:
            op.refresh_coefficient()
        x, y = ti.field(ti.f64, shape=op.dims), ti.field(ti.f64, shape=op.dims)
        n = grid.owned_count
        columns = np.zeros((n * int(np.prod(shape[1:])), int(np.prod(shape))))
        padding_kept = True
        for q in range(columns.shape[1]):
            unit = np.zeros(shape)
            unit.reshape(-1)[q] = 1.0
            local = np.full(op.dims, 3.25)
            local[:n] = unit[grid.owned_start : grid.owned_stop]
            x.from_numpy(local)
            op.apply_A(y, x)
            result = y.to_numpy()
            columns[:, q] = result[:n].reshape(-1)
            padding_kept = padding_kept and bool(np.all(result[n:] == 3.25))
        results.append(
            {
                "start": grid.owned_start,
                "columns": columns,
                "padding_kept": padding_kept,
                "operand_refreshes": op.exchange.refreshes,
                "coefficient_refreshes": op.coefficient_exchange.refreshes,
            }
        )
    return results


def rank_kks_stale_diffusivity(ctx: Any, root: str) -> list[dict[str, Any]]:
    """The diagnostics of a linearly implicit run whose ``D_eff`` is never exchanged."""
    manager = build(
        "neumann_2d", Path(root), context=ctx, update="linearly_implicit", check_halos=False
    )
    manager._strategy._c_linear.ops.refresh_coefficient = lambda: None
    return trajectory(manager)["diagnostics"]


def rank_kks_implicit_run(ctx: Any, name: str, update: str, root: str) -> dict[str, Any]:
    """``run_x_slab`` of a scenario with a dump per step; rank 0 also runs it serially."""
    from tipf.parallel.launch import run_x_slab
    from tipf.Sim_managers.config.schema import SimConfig
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    def config(directory: str, **options: Any) -> SimConfig:
        raw = kks_implicit_config(name, Path(root) / directory, update=update, **options)
        raw["output"]["frequency"] = 1
        return SimConfig.model_validate(raw)

    manager = run_x_slab(config("x_slab"), context=ctx)
    result = {
        "owned": manager._grid.owned_count,
        "storage": list(manager._grid.d_size),
        "checks": manager._step_boundary.checks,
    }
    if ctx.rank == 0:
        UnifiedSimManager(config("serial", decomposition="none")).run()
    return result


__all__ = [
    "AMPLITUDES",
    "KKS_IMPLICIT_CHECKED",
    "KKS_IMPLICIT_CLOSED",
    "KKS_IMPLICIT_SCENARIOS",
    "KKS_IMPLICIT_STEPS",
    "QUANTITIES",
    "TIME_STEPS",
    "SkipSubstepRefreshes",
    "build",
    "diagnostics",
    "kks_implicit_config",
    "rank_c_operator_cases",
    "rank_kks_gate_at_the_cut",
    "rank_kks_implicit_compare",
    "rank_kks_implicit_failure",
    "rank_kks_implicit_faulty_exchange",
    "rank_kks_implicit_run",
    "rank_kks_stale_diffusivity",
    "rank_kks_subcycle_retry",
    "trajectory",
]
