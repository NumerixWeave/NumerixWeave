"""Runs with a fixed time step and no ``n_steps`` end on ``solver.time.total`` itself.

``total / dt`` steps when that is a whole number up to rounding, otherwise one more, shorter
step. A scripted strategy records the start, end and dt of every step; nothing is solved.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tifem.Sim_managers.config.schema import SimConfig
from tifem.Sim_managers.strategies.base import (
    CutbackBudgetExhausted,
    SolveStrategyBase,
    StepResult,
    fixed_step_count,
)


def _config(tmp_path, analysis="quasi_static", frequency=10_000, **time):
    return SimConfig.model_validate(
        {
            "name": "fixed_steps",
            "mesh": {"file": "mesh.inp", "element_type": "hex8"},
            "physics": {"mechanics": {"analysis_type": analysis}},
            "materials": [
                {
                    "id": 0,
                    "regions": [1],
                    "type": "Elastic",
                    "Elastic": {"E": 210000, "nu": 0.3, "rho": 7850},
                }
            ],
            "boundary_conditions": {"dirichlet": [], "loads": []},
            "solver": {"time": time},
            "output": {"directory": str(tmp_path / "out"), "frequency": frequency, "fields": []},
        }
    )


class _Recorder(SolveStrategyBase):
    """Takes its dt as the implicit routes do; a step with ``dt > dt_ok`` reports a failure."""

    def __init__(self, config, dt_ok=float("inf"), checkpoint=None):
        field = SimpleNamespace(to_numpy=lambda: np.zeros(3), from_numpy=lambda arr: None)
        super().__init__(
            config, SimpleNamespace(sim=SimpleNamespace(Displacement=field), fe_operators={})
        )
        self.dt_ok = dt_ok
        self.checkpoint = checkpoint
        self.steps: list[tuple[float, float, float]] = []  # accepted (start, end, dt)

    def _supports_cutback(self):
        return True

    def _checkpoint_load(self):
        return self.checkpoint

    def initialize(self):
        time = self.config.solver.time
        if time.n_steps is not None:
            self.dt = time.total / time.n_steps
        else:
            self.dt = time.total / 100 if time.dt == "auto" else time.dt

    def _step(self):
        end = self._step_end_time()
        ok = self._dt <= self.dt_ok * (1.0 + 1.0e-12)
        if ok:
            self.steps.append((self._time, end, self._dt))
        return StepResult(
            step=self._step_count, time=end, dt=self._dt, converged=ok, solver_failed=not ok
        )

    def _get_output_fields(self):
        return {}


@pytest.mark.parametrize(
    ("total", "dt", "count"),
    [
        (0.3, 0.1, 3),  # 0.3 / 0.1 is 2.9999999999999996
        (0.7, 0.1, 7),
        (1.0, 0.25, 4),
        (1.0, 0.4, 3),
        (0.25, 0.1, 3),  # halves go up, whether the whole part is even or odd
        (0.75, 0.5, 2),
        (0.3, 1.0, 1),
        (1.0, 1.0e-5, 100_000),
        (1.0e-3, 3.333333e-4, 3),  # a third written with seven digits
        (1.0, 1.0 / (93.0 + 1.0e-7), 93),
        (1.0, 1.0 / (93.0 + 1.0e-4), 94),
    ],
)
def test_step_count(tmp_path, total, dt, count):
    assert fixed_step_count(total, dt) == count
    assert _Recorder(_config(tmp_path, total=total, dt=dt))._run_step_limit() == count


@pytest.mark.parametrize("dt", [0.0, -0.1, float("nan"), float("inf"), 5.0e-324])
def test_a_dt_without_a_count_is_refused(dt):
    with pytest.raises(ValueError, match="dt="):
        fixed_step_count(1.0, dt)


@pytest.mark.parametrize("cutback", [True, False])
@pytest.mark.parametrize(
    ("total", "dt", "count", "last"),
    [
        (0.3, 0.1, 3, 0.1),
        (0.7, 0.1, 7, 0.1),
        (1.0, 0.4, 3, 0.2),
        (0.25, 0.1, 3, 0.05),
        (0.3, 1.0, 1, 0.3),
    ],
)
def test_the_last_step_ends_on_total_and_the_others_are_full(
    tmp_path, cutback, total, dt, count, last
):
    s = _Recorder(_config(tmp_path, total=total, dt=dt, cutback={"enabled": cutback}))
    s.execute()
    assert len(s.steps) == s.step_count == count
    t = 0.0
    for start, end, step_dt in s.steps[:-1]:
        assert (start, end) == (t, t + dt)
        assert step_dt == pytest.approx(dt, rel=1e-12)
        t = end
    assert s.steps[-1][:2] == (t, total)
    assert s.steps[-1][2] == pytest.approx(last, rel=1e-12)
    if last == dt and not cutback:
        assert s.steps[-1][2] == dt  # rounding of the end time does not change the step
    assert s.time == total
    assert s.dt == dt  # the nominal step again, as a checkpoint saves it


def test_cut_steps_of_a_shorter_last_step_end_on_total(tmp_path):
    s = _Recorder(_config(tmp_path, total=1.0, dt=0.4), dt_ok=0.1)
    s.execute()
    assert s.step_count == 3 and s.time == 1.0
    assert s.steps[-1][1] == 1.0
    assert min(dt for *_, dt in s.steps) > 0.09  # no sliver left by the rounding
    for (_, end, _), (start, _, _) in zip(s.steps, s.steps[1:], strict=False):
        assert start == end


@pytest.mark.parametrize("cutback", [True, False])
@pytest.mark.parametrize(("total", "dt"), [(1.5, 0.5), (1.0, 0.4)])
def test_a_step_after_the_run_keeps_the_nominal_dt(tmp_path, total, dt, cutback):
    s = _Recorder(_config(tmp_path, total=total, dt=dt, cutback={"enabled": cutback}))
    s.execute()
    s._step_count += 1
    s._advance()
    assert s.steps[-1] == (total, total + dt, pytest.approx(dt, rel=1e-14))


def test_a_failing_step_after_the_run_exhausts_the_cut_back(tmp_path):
    s = _Recorder(_config(tmp_path, total=1.5, dt=0.5))
    s.execute()
    s.dt_ok = 0.0
    with pytest.raises(CutbackBudgetExhausted):
        s._advance()
    assert s.time == 1.5 and s.dt == 0.5


def test_a_shorter_last_step_keeps_the_cut_dt_for_a_continued_run(tmp_path):
    s = _Recorder(_config(tmp_path, total=1.0, dt=0.4, cutback={"grow_after": 100}), dt_ok=0.2)
    s.execute()
    # The last step, 0.2 long, needed no cut of its own; a restart to a later end time does.
    assert s.steps[-1] == (0.8, 1.0, pytest.approx(0.2))
    assert s._cutback_dt == pytest.approx(0.2)


def test_auto_dt_has_its_count_before_the_run_is_initialized(tmp_path):
    assert _Recorder(_config(tmp_path, total=5.0, dt="auto"))._run_step_limit() == 100


@pytest.mark.parametrize("total", [5.0, 1.0e-4, 1.0])
def test_auto_dt_takes_a_hundred_steps(tmp_path, total):
    s = _Recorder(_config(tmp_path, total=total, dt="auto"))
    s.execute()
    assert s.step_count == 100 and s.time == total


@pytest.mark.parametrize("n_steps", [2, 7])
def test_n_steps_keeps_its_count_and_its_summed_end_time(tmp_path, n_steps):
    s = _Recorder(_config(tmp_path, total=0.7, dt=0.1, n_steps=n_steps))
    s.execute()
    t = 0.0
    for _ in range(n_steps):
        t += 0.7 / n_steps
    assert s.step_count == n_steps and s.time == t


def test_a_run_cut_short_by_a_smaller_budget_does_not_jump_to_total(tmp_path):
    s = _Recorder(_config(tmp_path, total=1.0, dt=0.25))
    s._run_step_limit = lambda: 2
    s.execute()
    assert s.step_count == 2 and s.time == 0.5


@pytest.mark.parametrize(
    ("total", "checkpoint", "ends"),
    [
        # Mid-run: the steps left are those of the uninterrupted run.
        (1.0, (1, 0.8, 0.4), [1.0]),
        # The last checkpoint of a run that used to stop one step short of 0.3.
        (0.3, (1, 0.2, 0.1), [0.3]),
        # Taken at the end time: nothing left, also when an old run went past it.
        (1.0, (2, 1.0, 0.4), []),
        (5.0, (100, 5.05, 0.05), []),
        # Taken after a shorter last step, and the end time moved on.
        (2.0, (2, 1.0, 0.4), [1.4, 1.7999999999999998, 2.0]),
    ],
)
def test_restart_counts_the_steps_left_from_the_checkpoint_time(tmp_path, total, checkpoint, ends):
    s = _Recorder(_config(tmp_path, total=total, dt=checkpoint[2]), checkpoint=checkpoint)
    s.execute()
    assert [end for _, end, _ in s.steps] == ends
    if ends:
        assert s.time == total


@pytest.mark.parametrize(
    ("time", "checkpoint", "ends"),
    [
        # Three steps of 0.1 taken: the steps left have the new dt, the last one is shorter.
        ({"dt": 0.25}, (2, 0.3, 0.1), [0.55, 0.8, 1.0]),
        ({"n_steps": 4}, (2, 0.3, 0.1), [0.55, 0.8, 1.0]),
        # Close to a time of the new grid, and not on it.
        ({"n_steps": 4}, (1, 0.5000001, 0.25), [0.7500001, 1.0]),
        # The restored step index is above the new count, the end time is not reached.
        ({"n_steps": 2}, (4, 0.5, 0.1), [1.0]),
    ],
)
def test_a_restart_with_another_step_ends_on_total(tmp_path, time, checkpoint, ends):
    s = _Recorder(_config(tmp_path, **{"total": 1.0, "dt": "auto", **time}), checkpoint=checkpoint)
    s.execute()
    assert [end for _, end, _ in s.steps] == pytest.approx(ends, rel=1e-12)
    assert s.time == 1.0
    assert s.step_count == checkpoint[0] + 1 + len(ends)


@pytest.mark.parametrize(
    ("time", "done"),
    [
        ({"total": 0.7, "dt": 0.1}, 3),
        ({"total": 1.0, "dt": 0.4}, 1),
        ({"total": 0.7, "dt": "auto", "n_steps": 7}, 5),  # ends on the summed time
        ({"total": 5.0, "dt": "auto"}, 60),
    ],
)
def test_an_unchanged_restart_takes_the_steps_of_the_uninterrupted_run(tmp_path, time, done):
    full = _Recorder(_config(tmp_path, **time))
    full.execute()
    checkpoint = (done - 1, full.steps[done - 1][1], full.dt)
    s = _Recorder(_config(tmp_path, **time), checkpoint=checkpoint)
    s.execute()
    assert s.steps == full.steps[done:]
    assert (s.time, s.step_count) == (full.time, full.step_count)


def test_an_unchanged_restart_keeps_a_last_step_just_above_the_tolerance(tmp_path):
    """The run has 10001 steps. Counted from the checkpoint, with an allowance for the rounding of
    the clock, the last two would become one and pass over 10000."""
    total = 10000.00000101
    config = _config(tmp_path, total=total, dt=1.0)
    assert _Recorder(config)._run_step_limit() == 10_001
    s = _Recorder(config, checkpoint=(9998, 9999.0, 1.0))
    s.execute()
    assert [end for _, end, _ in s.steps] == [10000.0, total]
    assert s.step_count == 10_001


@pytest.mark.parametrize(
    ("total", "checkpoint", "written"),
    [
        (1.0, (1, 0.8, 0.4), [2]),
        (2.0, (2, 1.0, 0.4), [5]),
        (1.0, (2, 1.0, 0.4), []),  # no step left, so nothing to write
    ],
)
def test_a_resumed_run_writes_its_last_step(tmp_path, total, checkpoint, written):
    s = _Recorder(_config(tmp_path, total=total, dt=checkpoint[2]), checkpoint=checkpoint)
    s.execute()
    names = sorted(path.name for path in (tmp_path / "out").glob("step_*"))
    assert names == [f"step_{step:08d}" for step in written]


def _vtu_run(tmp_path, total, frequency, checkpoint=None, shift=0.0):
    """A run of steps of 0.25 with raw VTU output of a one-element mesh."""
    config = _config(tmp_path, frequency=frequency, total=total, dt=0.25)
    s = _Recorder(config, checkpoint=checkpoint)
    mesh = SimpleNamespace(
        X0=np.arange(24.0).reshape(8, 3) + shift,
        ICON=np.arange(8, dtype=np.int32).reshape(1, 8),
        vtk_cell_types=np.array([12], dtype=np.uint8),
        nGP=8,
    )
    s._get_mesh = lambda: mesh
    return s


def _marked_run(tmp_path):
    """Steps 0 to 3 of a first run, each with a file of its own; returns the files."""
    _vtu_run(tmp_path, 1.0, 1).execute()
    out = tmp_path / "out"
    for step in range(4):
        (out / f"step_{step:06d}" / "marker").write_text(str(step))
    return out, _files(out)


def _files(root):
    return {path.relative_to(root): path.read_bytes() for path in root.rglob("*") if path.is_file()}


@pytest.mark.parametrize(
    ("total", "checkpoint", "frequency", "replaced", "added"),
    [
        (1.0, (1, 0.5, 0.25), 10_000, [3], []),  # only the last step is due
        (1.0, (1, 0.5, 0.25), 1, [2, 3], []),
        (1.5, (3, 1.0, 0.25), 10_000, [], [5]),  # the end time moved on
        (1.0, (3, 1.0, 0.25), 1, [], []),  # no step left: nothing is touched
    ],
    ids=["last_step", "every_step", "longer", "complete"],
)
def test_a_resumed_run_keeps_the_vtu_output_in_its_directory(
    tmp_path, total, checkpoint, frequency, replaced, added
):
    out, before = _marked_run(tmp_path)
    _vtu_run(tmp_path, total, frequency, checkpoint).execute()
    after = _files(out)
    assert json.loads(after[Path("manifest.json")])["steps"] == [0, 1, 2, 3, *added]
    rewritten = {f"step_{step:06d}" for step in replaced}
    for path, data in before.items():
        if path.name == "marker":
            assert (path in after) == (path.parts[0] not in rewritten), path
        elif path.parts[0] not in rewritten and path.name != "manifest.json":
            assert after[path] == data, path
    if not (replaced or added):
        assert after == before


def test_a_resumed_run_stops_before_its_first_step_on_output_of_another_mesh(tmp_path):
    out, before = _marked_run(tmp_path)
    s = _vtu_run(tmp_path, 1.0, 1, (1, 0.5, 0.25), shift=0.5)
    with pytest.raises(ValueError, match="Current mesh differs"):
        s.execute()
    assert s.steps == [] and _files(out) == before


def test_a_resumed_run_stops_before_its_first_step_on_output_without_a_manifest(tmp_path):
    """The mesh and step files of a run whose manifest is lost; the diagnostics stay whole."""
    out, _ = _marked_run(tmp_path)
    (out / "manifest.json").unlink()
    before = _files(out)
    s, diagnostics = _with_diagnostics(_vtu_run(tmp_path, 1.0, 1, (1, 0.5, 0.25)), tmp_path)
    with pytest.raises(ValueError, match="without a valid manifest"):
        s.execute()
    assert s.steps == [] and not s.resumed
    assert _files(out) == before and _files(tmp_path / "csv") == diagnostics


def _with_diagnostics(s, tmp_path, last="0.75"):
    """Two CSV files of an earlier run with rows past the time 0.5, and a file of the user's;
    ``last`` is the time in the last row of the second one. Returns the files too."""
    folder = tmp_path / "csv"
    folder.mkdir()
    s._solver_diag_path = folder / "iterations.csv"
    s._solver_diag_fieldnames = ("step", "iteration")
    s._step_diag_fieldnames = ("step", "time")
    s._step_diagnostics_path = lambda: folder / "steps.csv"
    s._record_step_diagnostics = lambda **_: None
    (folder / "iterations.csv").write_text("step,iteration\n1,0\n2,0\n2,1\n3,0\n")
    (folder / "steps.csv").write_text(f"step,time\n1,0.25\n2,0.5\n3,{last}\n")
    (folder / "steps.csv.partial").write_text("notes")
    return s, _files(folder)


@pytest.mark.parametrize("failure", ["malformed", "checkpoints", "record"])
def test_a_restart_that_fails_changes_no_diagnostics_file(tmp_path, failure):
    """The second file cannot be read, or a later step of taking over the run's files fails."""
    s = _Recorder(_config(tmp_path, total=1.0, dt=0.25), checkpoint=(1, 0.5, 0.25))
    s, before = _with_diagnostics(s, tmp_path, "0.7x" if failure == "malformed" else "0.75")
    called = []

    def fail(name):
        called.append(name)
        if name == failure:
            raise OSError(name)

    s._checkpoint_mgr = SimpleNamespace(set_aside_later=lambda step: fail("checkpoints"))
    s.on_resume = lambda: fail("record")
    match = r"steps\.csv, line 4: time is '0\.7x'" if failure == "malformed" else failure
    with pytest.raises((ValueError, OSError), match=match):
        s.execute()
    assert s.steps == [] and s.resumed == (failure != "malformed")
    assert called == {"malformed": [], "checkpoints": ["checkpoints"]}.get(
        failure, ["checkpoints", "record"]
    )
    assert _files(tmp_path / "csv") == before


def test_a_resumed_run_leaves_a_file_with_the_name_of_a_partial_one(tmp_path):
    s = _Recorder(_config(tmp_path, total=1.0, dt=0.25), checkpoint=(1, 0.5, 0.25))
    s, before = _with_diagnostics(s, tmp_path)
    (tmp_path / "csv" / "steps.csv").chmod(0o640)
    s.execute()
    after = _files(tmp_path / "csv")
    assert after.keys() == before.keys()
    assert after[Path("steps.csv.partial")] == b"notes"
    assert after[Path("iterations.csv")].split() == [b"step,iteration", b"1,0", b"2,0", b"2,1"]
    assert after[Path("steps.csv")].split() == [b"step,time", b"1,0.25", b"2,0.5"]
    assert (tmp_path / "csv" / "steps.csv").stat().st_mode & 0o777 == 0o640


def test_a_law_grid_counts_a_time_just_before_a_grid_time_as_before_it():
    """A checkpoint of a run with another ``total`` or count may lie anywhere between two times of
    the new grid; the next step ends on the nearest one."""
    from tifem.Sim_managers.strategies.quasi_static import QuasiStaticStrategy

    s = object.__new__(QuasiStaticStrategy)
    s._law_grid = (1.0, 4)
    for t, end, left in ((0.4999999, 0.5, 3), (0.5, 0.75, 2), (0.5000001, 0.75, 2)):
        s._time = t
        assert s._nominal_step_end(t, 0.1) == end
        assert s._fixed_step_limit(resumed_at=7) == 7 + left
    # Every time of a grid counts as reached, also as a finer grid with the same time rounds it.
    for total in (1.0, 3.0, 0.7, 1.0e-5 / 3.0):
        for count in (3, 7, 12, 93):
            for k in range(count + 1):
                for finer in (1, 2, 3):
                    s._law_grid = (total, finer * count)
                    assert s._law_grid_steps(total * k / count) == finer * k


def test_restart_of_a_long_run_allows_for_the_rounding_of_the_summed_time(tmp_path):
    dt = 1.0e-6
    s = _Recorder(_config(tmp_path, total=2.0, dt=dt))
    s.dt = dt
    for _ in range(1_999_990):
        s._time += dt
    # The sum lags by more than the tolerance of a fresh run, which would add an 11th step.
    assert fixed_step_count(2.0 - s._time, dt) == 11
    assert s._fixed_step_limit(resumed_at=1_999_990) == 2_000_000
    s.dt = 2.0 * dt  # another grid: the steps left are counted from the summed time
    assert s._fixed_step_limit(resumed_at=1_999_990) == 1_999_995


def test_explicit_and_path_following_routes_keep_their_own_end():
    from tifem.Sim_managers.strategies.explicit_dynamic import ExplicitDynamicStrategy
    from tifem.Sim_managers.strategies.quasi_static import QuasiStaticStrategy

    time = SimpleNamespace(total=1.0, dt=0.1, n_steps=None)
    for cls, limit in ((ExplicitDynamicStrategy, None), (QuasiStaticStrategy, 7)):
        s = object.__new__(cls)
        s._config = SimpleNamespace(
            solver=SimpleNamespace(
                time=time, path="arc_length", arc_length=SimpleNamespace(max_steps=7)
            )
        )
        assert s._run_step_limit() == limit
        assert s._fixed_step_limit() is None
        # At the end time with steps of the budget left: explicit stops, a path goes on.
        s._time = 1.0
        assert s._run_ends(3, 7, 1.0) == (cls is ExplicitDynamicStrategy)
        assert s._run_ends(7, 7, 2.0)


@pytest.mark.parametrize("analysis", ["quasi_static", "implicit_dynamic"])
@pytest.mark.parametrize("dt", [0.0, -0.1, float("nan"), float("inf")])
def test_the_schema_refuses_a_dt_that_gives_no_count(tmp_path, analysis, dt):
    with pytest.raises(ValueError, match="needs a finite dt > 0"):
        _config(tmp_path, analysis, total=1.0, dt=dt)
    assert _config(tmp_path, analysis, total=1.0, dt=dt, n_steps=4).solver.time.n_steps == 4
