"""``solver.time.cutback``: an unconverged step rolls back, retries with a cut dt, lands on the
nominal step end exactly, grows back, and raises once the cut budget is spent.

A scripted strategy stands in for the Newton solve: a step with ``dt`` above ``dt_ok`` corrupts
the state and reports ``solver_failed``; a step at or below it integrates ``u' = 1`` exactly.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from tifem.Sim_managers.config.schema import CutbackConfig, SimConfig
from tifem.Sim_managers.strategies.base import (
    CutbackBudgetExhausted,
    SolveStrategyBase,
    StepResult,
)


def _field(shape):
    data = np.zeros(shape)

    def from_numpy(arr):
        data[...] = arr

    return SimpleNamespace(to_numpy=lambda: data.copy(), from_numpy=from_numpy, data=data)


def _config(tmp_path, cutback=None, analysis="implicit_dynamic"):
    time = {"total": 1.0, "dt": 0.25}
    if cutback is not None:
        time["cutback"] = cutback
    return SimConfig.model_validate(
        {
            "name": "cutback",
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
            "output": {"directory": str(tmp_path / "out"), "frequency": 10_000, "fields": []},
        }
    )


class _ScriptedStrategy(SolveStrategyBase):
    """``u`` integrates ``u' = 1``; ``dt > dt_ok`` corrupts ``u``/``Velocity`` and fails."""

    def __init__(self, config, dt_ok):
        sim = SimpleNamespace(
            Displacement=_field(3),
            Displacement0=_field(3),
            Velocity=_field(3),
            Velocity0=_field(3),
            Acceleration=_field(3),
        )
        super().__init__(config, SimpleNamespace(sim=sim, fe_operators={}))
        self.sim = sim
        self.dt_ok = dt_ok
        self.attempts: list[tuple[float, float, bool]] = []

    def _supports_cutback(self):
        return True

    def initialize(self):
        self.dt = 0.25

    def _step(self):
        t = self._step_end_time()
        ok = self._dt <= self.dt_ok * (1.0 + 1e-12)
        self.attempts.append((self._time, self._dt, ok))
        u = self.sim.Displacement
        if ok:
            u.from_numpy(u.to_numpy() + self._dt)
            self.sim.Displacement0.from_numpy(u.to_numpy())  # archive on acceptance
        else:
            u.from_numpy(np.full(3, 1e7))  # the unconverged iterate
            self.sim.Velocity.from_numpy(np.full(3, -1.0))
        return StepResult(
            step=self._step_count,
            time=t,
            dt=self._dt,
            converged=ok,
            iterations=3,
            residual_norm=0.0 if ok else 1.0,
            solver_failed=not ok,
        )

    def _get_output_fields(self):
        return {}


def _march(strategy, n):
    results = []
    for k in range(n):
        strategy._step_count = k + 1
        result = strategy._advance()
        strategy._time = result.time
        results.append(result)
    return results


def test_defaults_are_on_and_bounded():
    cfg = CutbackConfig()
    assert cfg.enabled and cfg.factor == 0.5 and cfg.max_cuts == 6
    assert cfg.growth == 2.0 and cfg.grow_after == 2 and cfg.dt_min is None


def test_failed_step_is_rolled_back_cut_and_lands_on_the_nominal_end(tmp_path):
    s = _ScriptedStrategy(_config(tmp_path), dt_ok=0.0625)  # needs two cuts
    s.initialize()
    results = _march(s, 4)

    # Each nominal step ends on k * 0.25 exactly; the state is u = t (no trace of 1e7).
    assert [r.time for r in results] == [0.25, 0.5, 0.75, 1.0]
    assert all(r.dt == 0.25 and r.converged for r in results)
    np.testing.assert_array_equal(s.sim.Displacement.data, 1.0)
    np.testing.assert_array_equal(s.sim.Velocity.data, 0.0)
    assert s._dt == 0.25

    first = [a for a in s.attempts if a[0] < 0.25]
    assert first[:3] == [(0.0, 0.25, False), (0.0, 0.125, False), (0.0, 0.0625, True)]
    assert results[0].metadata["cutback"]["cuts"] == 3
    assert results[0].metadata["cutback"]["substeps"] == 4
    # Growth is tried after every second accepted cut step (0.0625 -> 0.125 fails and is cut
    # again), never above the nominal dt.
    assert max(dt for _t, dt, _ok in s.attempts) == 0.25
    assert all(dt <= 0.125 for _t, dt, _ok in s.attempts[1:])


def test_the_dt_grows_back_to_the_nominal_one(tmp_path):
    s = _ScriptedStrategy(_config(tmp_path), dt_ok=0.125)
    s.initialize()
    _march(s, 1)  # 0.25 fails, two accepted 0.125 steps, then growth
    assert s._cutback_dt is None
    s.dt_ok = 1.0  # the difficulty is gone
    attempts_before = len(s.attempts)
    _march(s, 1)
    assert s.attempts[attempts_before:] == [(0.25, 0.25, True)]


def test_exhausted_budget_raises_with_the_last_accepted_state(tmp_path):
    s = _ScriptedStrategy(_config(tmp_path, {"max_cuts": 3}), dt_ok=0.25)
    s.initialize()
    _march(s, 2)
    np.testing.assert_array_equal(s.sim.Displacement.data, 0.5)
    s.dt_ok = 1e-9  # unreachable within 3 cuts (0.25 / 8)
    with pytest.raises(CutbackBudgetExhausted, match="cut-back floor"):
        _march(s, 1)
    assert [dt for _t, dt, _ok in s.attempts[2:]] == [0.25, 0.125, 0.0625, 0.03125]
    np.testing.assert_array_equal(s.sim.Displacement.data, 0.5)  # rolled back
    np.testing.assert_array_equal(s.sim.Velocity.data, 0.0)
    assert s._time == 0.5 and s._dt == 0.25


def test_dt_min_bounds_the_cuts(tmp_path):
    s = _ScriptedStrategy(_config(tmp_path, {"dt_min": 0.1}), dt_ok=0.0625)
    s.initialize()
    with pytest.raises(CutbackBudgetExhausted):
        _march(s, 1)
    assert [dt for _t, dt, _ok in s.attempts] == [0.25, 0.125]


def test_disabled_policy_stops_the_run_at_a_failed_step_and_commits_nothing(tmp_path):
    s = _ReportingStrategy(
        _config(tmp_path, {"enabled": False}), dt_ok=0.1, metadata={"newton": _NEWTON}
    )
    s.initialize()
    with pytest.raises(RuntimeError, match=r"failed at step 1 \(t=0.25, dt=0.25\)") as excinfo:
        _march(s, 1)
    text = str(excinfo.value)
    assert "Newton status 'failed' (line search failed to reduce ||F||)" in text
    assert "solver.time.cutback.enabled: true" in text
    assert s.attempts == [(0.0, 0.25, False)]
    np.testing.assert_array_equal(s.sim.Displacement0.data, 0.0)  # nothing committed


class _StagnatingStrategy(_ScriptedStrategy):
    """Every step ends 'stagnated': unconverged, kept (not solver_failed) and committed."""

    def _step(self):
        result = super()._step()
        self.sim.Displacement0.from_numpy(self.sim.Displacement.to_numpy())
        result.converged, result.solver_failed = False, False
        result.metadata = {"newton": {**_NEWTON, "status": "stagnated"}}
        return result


def test_disabled_policy_keeps_and_commits_a_stagnated_step(tmp_path):
    s = _StagnatingStrategy(_config(tmp_path, {"enabled": False}), dt_ok=1.0)
    s.initialize()
    results = _march(s, 2)
    assert [r.converged for r in results] == [False, False]
    np.testing.assert_array_equal(s.sim.Displacement0.data, 0.5)


def test_unsupported_strategy_never_cuts(tmp_path):
    s = _ScriptedStrategy(_config(tmp_path), dt_ok=0.1)
    s._supports_cutback = lambda: False
    s.initialize()
    (result,) = _march(s, 1)
    assert result.solver_failed and len(s.attempts) == 1


_NEWTON = {
    "status": "failed",
    "reason": "line search failed to reduce ||F||",
    "iterations": 7,
    "residual_norm": 3.2e-4,
    "tol": 1.0e-6,
}


class _ReportingStrategy(_ScriptedStrategy):
    """A failed step carries the Newton outcome the way the strategies report it."""

    def __init__(self, config, dt_ok, metadata):
        super().__init__(config, dt_ok)
        self.failure_metadata = metadata

    def _step(self):
        result = super()._step()
        if result.solver_failed:
            result.metadata = dict(self.failure_metadata)
        return result


@pytest.mark.parametrize(
    "metadata",
    [
        {"newton": _NEWTON},
        # A transient coupled step keeps the mechanical sub-solver metadata instead.
        {"solver_diagnostics": {"mechanical": {**_NEWTON, "iterations": None}}},
    ],
)
def test_cutback_warning_and_exhausted_budget_name_the_newton_status_and_reason(
    tmp_path, caplog, metadata
):
    s = _ReportingStrategy(_config(tmp_path, {"max_cuts": 1}), 1e-9, metadata)
    s.initialize()
    with caplog.at_level("WARNING"), pytest.raises(CutbackBudgetExhausted) as excinfo:
        _march(s, 1)
    for text in (caplog.text, str(excinfo.value)):
        assert "Newton status 'failed' (line search failed to reduce ||F||)" in text
        assert "tol = 1.000000e-06" in text
    assert "||R|| = " in caplog.text
    assert "rolled back, retrying" in caplog.text


def test_capped_inner_solves_warn_first_then_count_and_report_on_abort(tmp_path, caplog):
    from tifem.Sim_managers.strategies._inner_solve_report import (
        INNER_CAP_CONFIG_KEY,
        record_inner_cap_hits,
    )

    s = _ScriptedStrategy(_config(tmp_path), dt_ok=1.0)
    capped = {"iters": 4, "krylov_cap_hits": 3, "krylov_maxiter": 500, "krylov_method": "cg"}
    with caplog.at_level("WARNING"):
        for k in range(5):
            record_inner_cap_hits(s, capped, where=f"Step {k + 1}")
        record_inner_cap_hits(s, {"iters": 2, "krylov_cap_hits": 0}, where="Step 6")
        record_inner_cap_hits(s, {"iters": 2}, where="Step 7")  # no counter: ignored
    warnings = [r.getMessage() for r in caplog.records]
    assert len(warnings) == 3  # the first three solves; the rest are counted
    assert "Step 1: the inner cg solve of Newton-Krylov stopped at its iteration cap" in warnings[0]
    assert f"({INNER_CAP_CONFIG_KEY} = 500) in 3 of 4 Newton iterations" in warnings[0]
    assert "counted and reported at the end of the run" in warnings[2]

    caplog.clear()

    def abort():
        raise RuntimeError("abort")

    s._step = abort
    with caplog.at_level("WARNING"), pytest.raises(RuntimeError, match="abort"):
        s.execute()
    (total,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Run ")]
    assert total == (
        f"Run aborted: the inner cg solve of Newton-Krylov stopped at its iteration cap "
        f"({INNER_CAP_CONFIG_KEY} = 500) in 15 of 22 Newton iterations (5 Newton solves)."
    )
