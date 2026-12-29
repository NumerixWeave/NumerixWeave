"""Unconverged implicit steps roll back to the accepted state and retry with a cut dt.

Through ``UnifiedSimManager.run()`` on a power-law EVP bar in uniaxial strain (every node's
displacement prescribed except the free ``u_z`` interior, so the plastic flow is
deterministic), the mechanical solve of one step is forced to report non-convergence:

- ``corrupt``: the real solve runs (mutating displacement, velocity, acceleration, stress,
  plastic history, heat source, temperature) and then reports failure;
- ``clean``: the failure is reported before anything runs.

A complete rollback makes the two runs bitwise identical, and both reach the end time on the
uncut grid. With every retry failing, the cut budget runs out and the run raises with the
last accepted state. Routes: the staggered thermo-mechanical pass with implicit-dynamic
mechanics (demo 11's), the plain implicit-dynamic strategy, the quasi-static Newton and the
quasi-static thermo-mechanical stagger, whose finished trial is rejected before its archive.
"""

import dataclasses
import gc
from copy import deepcopy

import numpy as np
import pytest

ti = pytest.importorskip("taichi")

DT, NSTEPS, FAIL_STEP = 0.01, 6, 3
T0 = 293.15  # [K]
H_MM = 1.0
EPS_END = 0.02
STATE = ("Displacement", "Velocity", "Acceleration", "Stress", "PEEQ", "Temperature", "El_Temp")
STATE += ("Temperature0", "El_Temp0", "Heat_Source", "T_GP")
ROUTES = (
    ("implicit_dynamic", True),
    ("implicit_dynamic", False),
    ("quasi_static", True),
    ("quasi_static", False),
)


def _write_mesh(path, nx=2, *, material_ids=None):
    idx, nodes = {}, []
    for i in range(nx + 1):
        for j in range(2):
            for k in range(2):
                idx[(i, j, k)] = len(nodes) + 1
                nodes.append((i * H_MM, j * H_MM, k * H_MM))
    lines = ["*HEADING", "cutback bar", "*NODE"]
    lines += [f"{n}, {x!r}, {y!r}, {z!r}" for n, (x, y, z) in enumerate(nodes, 1)]
    lines.append("*ELEMENT, TYPE=C3D8")
    for e in range(nx):
        conn = [(e, 0, 0), (e + 1, 0, 0), (e + 1, 1, 0), (e, 1, 0)]
        conn += [(e, 0, 1), (e + 1, 0, 1), (e + 1, 1, 1), (e, 1, 1)]
        lines.append(f"{e + 1}, " + ", ".join(str(idx[c]) for c in conn))
    if material_ids is None:
        lines += ["*ELSET, ELSET=0", ", ".join(str(e + 1) for e in range(nx))]
    else:
        for material_id in dict.fromkeys(material_ids):
            elements = ", ".join(
                str(e + 1) for e, owner in enumerate(material_ids) if owner == material_id
            )
            lines += [f"*ELSET, ELSET={material_id}", elements]
    sets = {
        "all": list(range(1, len(nodes) + 1)),
        "z0": [idx[(i, j, 0)] for i in range(nx + 1) for j in range(2)],
        "z1": [idx[(i, j, 1)] for i in range(nx + 1) for j in range(2)],
    }
    for name, ids in sets.items():
        lines += [f"*NSET, NSET={name}", ", ".join(map(str, sorted(ids)))]
    path.write_text("\n".join(lines) + "\n")


def _raw(route, thermal, mesh, out, cutback):
    u_end = EPS_END * H_MM * 1e-3
    ramp = {"type": "ramp", "start": 0.0, "end": u_end, "t_start": 0.0, "t_end": DT * NSTEPS}
    physics = {
        "mechanics": {"enabled": True, "formulation": "total_lagrangian", "analysis_type": route}
    }
    solver = {
        "time": {"total": DT * NSTEPS, "dt": DT, "cutback": cutback},
        "mechanical": {
            "type": "newton_krylov",
            "linear_solver": "cg",
            "preconditioner": "diagonal",
            "rtol": 1e-10,
            "atol": 1e-12,
            "maxiter": 50,
        },
    }
    if thermal:
        physics["thermal"] = {
            "enabled": True,
            "coupling": "staggered",
            "initial_temperature": T0,
        }
        solver["thermal"] = {
            "type": "implicit",
            "linear_solver": "cg",
            "preconditioner": "diagonal",
            "rtol": 1e-13,
            "maxiter": 2000,
        }
    return {
        "name": f"cutback_{route}_{thermal}",
        "mesh": {"file": str(mesh), "element_type": "hex8", "dim": 3, "scale_factor": 1e-3},
        "physics": physics,
        "materials": [
            {
                "id": 0,
                "regions": [0],
                "type": "PowerLawModel",
                "Elastic": {"E": 200.0e9, "nu": 0.3, "rho": 7850.0},
                "Plastic": {
                    "sigma0": 350.0e6,
                    "eps0": 1.0e-3,
                    "n": 0.3,
                    "edot0": 1.0,
                    "m": 0.02,
                    "k": 1.0,
                    "T_ref": 293.0,
                    "T_melt": 1793.0,
                },
                "Thermal": {
                    "thermal_expansion": 0.0,
                    "specific_heat": 460.0,
                    "QT_factor": 0.9,
                    "conductivity": 45.0,
                },
            }
        ],
        "boundary_conditions": {
            "dirichlet": [
                {"field": "displacement", "region": "all", "components": ["x"], "value": 0.0},
                {"field": "displacement", "region": "all", "components": ["y"], "value": 0.0},
                {"field": "displacement", "region": "z0", "components": ["z"], "value": 0.0},
                {"field": "displacement", "region": "z1", "components": ["z"], "value": ramp},
            ]
        },
        "solver": solver,
        "output": {"directory": str(out), "frequency": 10_000, "fields": ["displacement"]},
    }


def _run(tmp, monkeypatch, route, thermal, mode, *, fail_always=False, cutback=None, holder=None):
    """Run with the solve of step ``FAIL_STEP`` forced to fail (first attempt, or every attempt
    from then on). Returns ``(record, sim)``."""
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.strategies.quasi_static import QuasiStaticStrategy
    from tifem.Sim_managers.strategies.staggered import StaggeredMultiPhysicsStrategy
    from tifem.Sim_managers.strategies.sub_solvers.mechanical import MechanicalSubSolver
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    mesh = tmp / "bar.inp"
    _write_mesh(mesh)
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=True, log_level=ti.WARN)
    raw = _raw(route, thermal, mesh, tmp / f"out_{mode}", cutback or {})
    mgr = UnifiedSimManager(config=SimConfig(**raw))
    strategy = mgr.strategy
    sim = strategy._get_sim()
    rec = {"calls": [], "state_before_failure": None}

    def must_fail():
        step = strategy._step_count
        first = not any(c[0] == step for c in rec["calls"])
        rec["calls"].append((step, strategy._time, strategy._dt))
        fail = (step == FAIL_STEP and first) or (fail_always and step >= FAIL_STEP)
        if fail and rec["state_before_failure"] is None:
            rec["state_before_failure"] = sim.Displacement.to_numpy()
        return fail

    if route == "quasi_static" and thermal:
        real_stagger = StaggeredMultiPhysicsStrategy._step

        def stagger(self):
            if not must_fail():
                return real_stagger(self)

            def rejected(*, step, t):
                return self._rejected_step("forced failure", step=step, t=t)

            if mode == "clean":
                return rejected(step=self._step_count, t=self._step_end_time())
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(self, "_refuse_failed_returns", rejected)
                return real_stagger(self)

        monkeypatch.setattr(StaggeredMultiPhysicsStrategy, "_step", stagger)
    elif route == "quasi_static":
        real_newton = QuasiStaticStrategy._newton_solve

        def newton(self, r_ref=None):
            fail = must_fail()
            if fail and mode == "clean":
                return False, 0, 1.0
            converged, iters, r_norm = real_newton(self, r_ref=r_ref)
            return (False if fail else converged), iters, r_norm

        monkeypatch.setattr(QuasiStaticStrategy, "_newton_solve", newton)
    else:
        real_step = MechanicalSubSolver.step

        def step(self, t, dt):
            from tifem.Sim_managers.strategies.sub_solvers._result import SubSolveResult

            fail = must_fail()
            if fail and mode == "clean":
                return SubSolveResult(converged=False, iterations=0, residual_norm=1.0)
            result = real_step(self, t, dt)
            return dataclasses.replace(result, converged=False) if fail else result

        monkeypatch.setattr(MechanicalSubSolver, "step", step)

    if holder is not None:
        holder.update(rec=rec, sim=sim)
    try:
        mgr.run()
    finally:
        monkeypatch.undo()  # the next run in this test must wrap the real solve, not this wrapper
    rec["state"] = {n: getattr(sim, n).to_numpy() for n in STATE if hasattr(sim, n)}
    rec["time"] = strategy._time
    rec["steps"] = strategy._step_count
    return rec, sim


@pytest.mark.parametrize(("route", "thermal"), ROUTES, ids=lambda v: str(v))
def test_rollback_makes_a_corrupted_attempt_leave_no_trace(tmp_path, monkeypatch, route, thermal):
    clean, _ = _run(tmp_path, monkeypatch, route, thermal, "clean")
    corrupt, _ = _run(tmp_path, monkeypatch, route, thermal, "corrupt")

    for rec in (clean, corrupt):
        assert rec["steps"] == NSTEPS
        assert rec["time"] == pytest.approx(DT * NSTEPS, rel=1e-15)
        at_fail = [(t, dt) for s, t, dt in rec["calls"] if s == FAIL_STEP]
        t_start = at_fail[0][0]
        # Full dt failed, then two half steps from the same start; the next step is whole again
        # (two accepted cut steps grow the dt back).
        assert [dt for _t, dt in at_fail] == pytest.approx([DT, DT / 2, DT / 2], rel=1e-12)
        assert at_fail[1][0] == t_start and at_fail[2][0] == pytest.approx(t_start + DT / 2)
        assert [dt for s, _t, dt in rec["calls"] if s == FAIL_STEP + 1] == pytest.approx([DT])

    assert set(clean["state"]) == set(corrupt["state"])
    for name, value in clean["state"].items():
        np.testing.assert_array_equal(corrupt["state"][name], value, err_msg=name)
    assert clean["state"]["PEEQ"].max() > 0.005  # the bar flowed


@pytest.mark.parametrize(("route", "thermal"), ROUTES[:3], ids=lambda v: str(v))
def test_exhausted_cut_budget_raises_with_the_last_accepted_state(
    tmp_path, monkeypatch, route, thermal
):
    from tifem.Sim_managers.strategies.base import CutbackBudgetExhausted

    holder = {}
    with pytest.raises(CutbackBudgetExhausted, match="cut-back floor"):
        _run(
            tmp_path,
            monkeypatch,
            route,
            thermal,
            "corrupt",
            fail_always=True,
            cutback={"max_cuts": 2},
            holder=holder,
        )
    rec, sim = holder["rec"], holder["sim"]
    dts = [dt for s, _t, dt in rec["calls"] if s == FAIL_STEP]
    assert dts == pytest.approx([DT, DT / 2, DT / 4], rel=1e-12)
    np.testing.assert_array_equal(sim.Displacement.to_numpy(), rec["state_before_failure"])


# --- the quasi-static thermo-mechanical stagger ----------------------------------------------


def _thermal_manager(tmp, name, *, route="quasi_static", cutback=None, restart=None):
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    mesh = tmp / "bar.inp"
    _write_mesh(mesh)
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=True, log_level=ti.WARN)
    raw = _raw(route, True, mesh, tmp / f"out_{name}", cutback or {})
    if restart is not None:
        raw["restart"] = restart
    return UnifiedSimManager(config=SimConfig(**raw))


def _state(manager):
    sim = manager.strategy._get_sim()
    return {name: getattr(sim, name).to_numpy() for name in STATE if hasattr(sim, name)}


def _assert_equal_to_rounding(state, expected):
    assert set(state) == set(expected)
    for name, value in expected.items():
        atol = 1.0e-9 * np.abs(value).max()
        np.testing.assert_allclose(state[name], value, rtol=0.0, atol=atol, err_msg=name)


def _reject_trials(strategy, fails):
    """Reject each finished trial for which ``fails(step, dt)`` holds; list all of them."""
    refuse, trials = strategy._refuse_failed_returns, []

    def refused(*, step, t):
        trials.append((step, strategy._dt))
        if fails(step, strategy._dt):
            return strategy._rejected_step("forced failure", step=step, t=t)
        return refuse(step=step, t=t)

    strategy._refuse_failed_returns = refused
    return trials


def _advance_by(manager, dts):
    strategy = manager.strategy
    strategy.initialize()
    for number, dt in enumerate(dts):
        strategy.dt = dt
        result = strategy._advance_execution_step(number)
        assert result.converged
        strategy._time = result.time


def test_a_cut_stagger_step_equals_the_same_sub_steps_taken_directly(tmp_path):
    manager = _thermal_manager(tmp_path, "cut")
    trials = _reject_trials(manager.strategy, lambda step, dt: step == 3 and dt > 0.75 * DT)
    _advance_by(manager, [DT] * 4)
    assert [dt for step, dt in trials if step == 3] == pytest.approx([DT, DT / 2, DT / 2])
    cut = _state(manager)

    manager = _thermal_manager(tmp_path, "direct")
    _advance_by(manager, [DT, DT, DT / 2, DT / 2, DT])
    _assert_equal_to_rounding(cut, _state(manager))
    assert cut["Temperature"].min() > T0 + 0.1 and cut["Heat_Source"].min() > 0.0


def test_an_uncut_stagger_run_does_not_depend_on_the_cutback(tmp_path):
    states = []
    for enabled in (True, False):
        manager = _thermal_manager(tmp_path, str(enabled), cutback={"enabled": enabled})
        manager.run()
        states.append(_state(manager))
    for name, value in states[1].items():
        np.testing.assert_array_equal(states[0][name], value, err_msg=name)


def test_a_restart_after_a_cut_equals_the_uninterrupted_stagger_run(tmp_path):
    """The cut dt is carried over the later steps, so the restart has to know it."""
    cutback, saved = {"grow_after": 100}, tmp_path / "checkpoint"
    manager = _thermal_manager(
        tmp_path,
        "whole",
        cutback=cutback,
        restart={"checkpoint_frequency": 1, "checkpoint_directory": str(saved)},
    )
    whole = _reject_trials(manager.strategy, lambda step, dt: step == 3 and dt > 0.75 * DT)
    manager.run()
    expected = _state(manager)

    # Checkpoints are numbered from 0: this one is written after step 4.
    manager = _thermal_manager(
        tmp_path,
        "resumed",
        cutback=cutback,
        restart={"restart_from": str(saved), "restart_step": 3},
    )
    resumed = _reject_trials(manager.strategy, lambda step, dt: False)
    manager.run()
    assert [step for step, _dt in resumed] == [5, 5, 6, 6]
    assert [dt for _step, dt in resumed] == pytest.approx([DT / 2] * 4)
    assert [dt for step, dt in whole if step > 4] == pytest.approx([DT / 2] * 4)
    _assert_equal_to_rounding(_state(manager), expected)


def test_a_checkpoint_without_cutback_state_still_loads_on_the_stagger(tmp_path, caplog):
    """A run without cut-back writes the checkpoint this route wrote before it could cut."""
    saved = tmp_path / "checkpoint"
    manager = _thermal_manager(
        tmp_path,
        "old",
        cutback={"enabled": False},
        restart={"checkpoint_frequency": 1, "checkpoint_directory": str(saved)},
    )
    manager.run()
    expected = _state(manager)
    manager = _thermal_manager(
        tmp_path, "new", restart={"restart_from": str(saved), "restart_step": 3}
    )
    with caplog.at_level("WARNING"):
        manager.run()
    assert "cutback state starts fresh" in caplog.text
    assert manager.strategy._step_count == NSTEPS
    _assert_equal_to_rounding(_state(manager), expected)


@pytest.mark.parametrize("route", ["quasi_static", "implicit_dynamic"])
def test_a_failed_thermal_solve_is_cut_or_stops_the_run(tmp_path, route):
    for enabled in (True, False):
        manager = _thermal_manager(
            tmp_path, str(enabled), route=route, cutback={"enabled": enabled}
        )
        strategy, solver = manager.strategy, manager.components.solvers.thermal
        strategy.initialize()
        before, solve = _state(manager), solver.solve

        def fails_at_the_whole_step(*args, _solve=solve, _strategy=strategy, **kwargs):
            outcome = _solve(*args, **kwargs)
            return (1, 7, 1.0) if _strategy._dt > 0.75 * DT else outcome

        solver.solve = fails_at_the_whole_step
        if enabled:
            result = strategy._advance_execution_step(0)
            cutback = result.metadata["cutback"]
            assert result.converged and (cutback["cuts"], cutback["substeps"]) == (1, 2)
            continue
        with pytest.raises(RuntimeError, match="Thermal backward-Euler linear solve") as info:
            strategy._advance_execution_step(0)
        assert "solver.time.cutback.enabled: true" in str(info.value)
        np.testing.assert_array_equal(_state(manager)["Temperature0"], before["Temperature0"])


def test_a_pass_with_a_nan_ends_the_stagger_and_cuts_the_step(tmp_path, caplog):
    manager = _thermal_manager(tmp_path, "nan")
    strategy = manager.strategy
    strategy.initialize()
    solve, passes = strategy._solve_thermal, []

    def breaks_at_the_whole_step(time=None):
        outcome = solve(time)
        if strategy._dt > 0.75 * DT:
            passes.append(strategy._dt)
            strategy._sim.Temperature.fill(float("nan"))
        return outcome

    strategy._solve_thermal = breaks_at_the_whole_step
    with caplog.at_level("WARNING"):
        result = strategy._advance_execution_step(0)
    assert result.converged and result.metadata["cutback"]["cuts"] == 1
    assert len(passes) == 1
    assert "gave a non-finite field after 1 passes" in caplog.text
    assert np.isfinite(manager.strategy._sim.Temperature.to_numpy()).all()


def test_group_failure_restores_live_and_archived_material_state(tmp_path, monkeypatch):
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    mesh = tmp_path / "bar.inp"
    _write_mesh(mesh, nx=3, material_ids=(7, 101, 7))
    raw = _raw("quasi_static", False, mesh, tmp_path / "out", {})
    soft = raw["materials"][0]
    soft.update(id=7, regions=[7])
    hard = deepcopy(soft)
    hard.update(id=101, regions=[101])
    hard["Plastic"]["sigma0"] *= 2.0
    raw["materials"].append(hard)

    manager = UnifiedSimManager(config=SimConfig.model_validate(raw))
    strategy = manager.strategy
    operator = manager.components.fe_operators["mechanical"]
    assert isinstance(operator, GroupedMechanicalOperator)
    assert manager.domain_manager.perm2orig.tolist() == [0, 2, 1]
    strategy.initialize()
    before = {
        name: getattr(manager, name).to_numpy()
        for name in ("Displacement", "Stress", "Stress0", "PEEQ", "PEEQ0", "El_Temp", "El_Temp0")
    }

    visited = []
    first, second = operator.group_operators
    assemble_first = first.assemble_residual

    def record_first(*args, **kwargs):
        assemble_first(*args, **kwargs)
        visited.append(7)

    def fail_second(*args, **kwargs):
        visited.append(101)
        # Simulate a late failure after live and archived state on both groups changed.
        manager.Stress.fill(123.0)
        manager.PEEQ.fill(0.25)
        manager.PEEQ0.fill(0.5)
        manager.El_Temp.fill(800.0)
        manager.El_Temp0.fill(900.0)
        raise RuntimeError("second material failed")

    monkeypatch.setattr(first, "assemble_residual", record_first)
    monkeypatch.setattr(second, "assemble_residual", fail_second)
    with pytest.raises(RuntimeError, match="second material failed"):
        strategy._advance()

    assert visited == [7, 101]
    assert strategy._time == 0.0
    assert strategy._dt == DT
    for name, expected in before.items():
        np.testing.assert_array_equal(getattr(manager, name).to_numpy(), expected, err_msg=name)


# --- failed local returns on the single-material route -------------------------------------
#
# A failed local return (``EVP_Uni`` radial return out of iterations or with a stalled line
# search) sets the law's ``simulation_failed_flag``. The implicit strategies read it with the
# residual norm, so the step fails exactly as an unconverged Newton solve does on that route.

SWIFT_VOCE = {"sigma0": 350.0e6, "Q_inf": 150.0e6, "b": 12.0, "K": 400.0e6, "n": 0.4, "p0": 2.0e-3}


@pytest.fixture
def stalling_law():
    """Register ``StallingTestLaw``: SwiftVoce with a slope whose radial return always stalls.

    The slope ``-1e30`` drives the Newton derivative to its ``-1e-24`` cap, so every plastic
    point's first step overshoots and the line search cannot reduce the residual.
    """
    from ticonstit import registry
    from ticonstit.generated.plasticity.swift_voce import SwiftVoce

    @ti.data_oriented
    class StallingTestLaw(SwiftVoce):
        @ti.func
        def eval_components(self, peeq, edot, T, yield_scale: ti.f64 = 1.0):
            R, H, Q, _dR, dH, dQ = SwiftVoce.eval_components(self, peeq, edot, T, yield_scale)
            return R, H, Q, -1.0e30, dH, dQ

    saved = registry.snapshot_registry_for_tests()
    spec = registry.get("plasticity", "SwiftVoce")
    registry.register_plasticity(
        "StallingTestLaw",
        StallingTestLaw,
        spec.required,
        spec.optional,
        generated=True,
        source_hash="test",
        contract=spec.contract,
    )
    yield "StallingTestLaw"
    registry.restore_registry_for_tests(saved)


def _stalling_manager(tmp, route, law, cutback):
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    mesh = tmp / "bar.inp"
    _write_mesh(mesh)
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=True, log_level=ti.WARN)
    raw = _raw(route, False, mesh, tmp / "out", cutback)
    material = raw["materials"][0]
    material["type"] = law
    material["Plastic"] = dict(SWIFT_VOCE)
    return UnifiedSimManager(config=SimConfig(**raw))


@pytest.mark.parametrize("route", ["implicit_dynamic", "quasi_static"])
def test_failed_local_return_cuts_back_and_exhausts_with_its_count(tmp_path, route, stalling_law):
    from tifem.Sim_managers.strategies.base import CutbackBudgetExhausted

    manager = _stalling_manager(tmp_path, route, stalling_law, {"max_cuts": 2})
    with pytest.raises(CutbackBudgetExhausted) as info:
        manager.run()
    message = str(info.value)
    # One HEX8 bar of two elements: 16 Gauss points, all plastic and all stalled.
    assert "the local return map failed" in message
    assert "local return(s) did not converge" in message
    assert int(message.split("(")[1].split(" local return")[0]) >= 16
    # The state is the last accepted step's: elastic, so no plastic strain was committed.
    assert manager.PEEQ.to_numpy().max() == 0.0


@pytest.mark.parametrize("route", ["implicit_dynamic", "quasi_static"])
def test_failed_local_return_without_cutback_stops_the_run(tmp_path, route, stalling_law, caplog):
    """With cut-back off a failed step is not retried, so the run stops at it."""
    manager = _stalling_manager(tmp_path, route, stalling_law, {"enabled": False})
    strategy = manager.strategy
    strategy.initialize()
    with (
        caplog.at_level("WARNING", logger="tifem.Sim_managers.strategies.base"),
        pytest.raises(RuntimeError, match="local return") as excinfo,
    ):
        for step in range(NSTEPS):
            result = strategy._advance_execution_step(step)
            strategy._time = result.time
    message = str(excinfo.value)
    # ``step`` counts from 0 and is the step that failed.
    assert f"Implicit step failed at step {step + 1} (t=" in message
    assert "local return(s) did not converge" in message
    assert "solver.time.cutback.enabled: true" in message
    assert "the local return map failed" in caplog.text
    # A rejected step leaves the start state: no plastic strain is ever committed.
    assert manager.PEEQ.to_numpy().max() == 0.0


@pytest.mark.parametrize("route", ["implicit_dynamic", "quasi_static"])
def test_cut_back_retry_starts_with_a_cleared_local_failure_flag(tmp_path, monkeypatch, route):
    """A flag left set by the failed attempt would fail every retry; it is reset per attempt."""
    from tifem.Sim_managers.strategies.quasi_static import QuasiStaticStrategy
    from tifem.Sim_managers.strategies.sub_solvers.mechanical import MechanicalSubSolver

    holder = {}
    law = {}

    def mark_failed_once(strategy):
        step = strategy._step_count
        calls = holder.setdefault("calls", [])
        first = not any(c[0] == step for c in calls)
        calls.append((step, strategy._dt))
        if step == FAIL_STEP and first:
            constit = law["constit"]
            constit.simulation_failed_flag[None] = 1
            constit.failed_point_count[None] = 3
            constit.failed_point_residual[None] = 0.5

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    mesh = tmp_path / "bar.inp"
    _write_mesh(mesh)
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=True, log_level=ti.WARN)
    manager = UnifiedSimManager(config=SimConfig(**_raw(route, False, mesh, tmp_path / "o", {})))
    strategy = manager.strategy
    law["constit"] = manager.components.fe_operators["mechanical"].integrator._constit

    if route == "quasi_static":
        real = QuasiStaticStrategy._newton_solve

        def newton(self, r_ref=None):
            mark_failed_once(self)
            return real(self, r_ref=r_ref)

        monkeypatch.setattr(QuasiStaticStrategy, "_newton_solve", newton)
    else:
        real_step = MechanicalSubSolver.step

        def step(self, t, dt):
            mark_failed_once(strategy)
            return real_step(self, t, dt)

        monkeypatch.setattr(MechanicalSubSolver, "step", step)

    with pytest.MonkeyPatch.context() as log_patch:
        warnings = []
        from tifem.Sim_managers.strategies import base as base_module

        log_patch.setattr(base_module.logger, "warning", lambda msg, *a: warnings.append(msg % a))
        manager.run()

    assert strategy._step_count == NSTEPS
    dts = [dt for s, dt in holder["calls"] if s == FAIL_STEP]
    assert dts == pytest.approx([DT, DT / 2, DT / 2], rel=1e-12)
    assert any("3 local return(s) did not converge" in w and "5.000e-01" in w for w in warnings)


def test_failed_local_return_fails_the_quasi_static_stagger_step(tmp_path, stalling_law, caplog):
    """The staggered strategy with quasi-static mechanics (one projected solve per pass)
    reads the flag after each mechanical pass. With the cut-back off the step is unconverged
    and not archived; on, it is cut until the cuts are used up."""
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.strategies.base import CutbackBudgetExhausted
    from tifem.Sim_managers.strategies.staggered import StaggeredMultiPhysicsStrategy
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    mesh = tmp_path / "bar.inp"
    _write_mesh(mesh)
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=True, log_level=ti.WARN)
    raw = _raw("quasi_static", True, mesh, tmp_path / "out", {"enabled": False, "max_cuts": 2})
    material = raw["materials"][0]
    material["type"] = stalling_law
    material["Plastic"] = dict(SWIFT_VOCE)
    manager = UnifiedSimManager(config=SimConfig(**raw))
    strategy = manager.strategy
    assert isinstance(strategy, StaggeredMultiPhysicsStrategy)
    strategy.initialize()
    results = []
    with caplog.at_level("WARNING", logger="tifem.Sim_managers.strategies.base"):
        for step in range(NSTEPS):
            result = strategy._advance_execution_step(step)
            strategy._time = result.time
            results.append(result)
    failed = [r for r in results if not r.converged]
    assert failed, "no stagger step reported the failed local returns"
    for result in failed:
        assert "local return(s) did not converge" in result.metadata["material_failure"]
    assert "the local return map failed" in caplog.text
    assert manager.PEEQ0.to_numpy().max() == 0.0  # nothing archived from a failed step

    manager.config.solver.time.cutback.enabled = True
    with pytest.raises(CutbackBudgetExhausted, match=r"local return\(s\) did not converge"):
        strategy._advance_execution_step(NSTEPS)
    assert manager.PEEQ0.to_numpy().max() == 0.0


def test_failed_local_return_stops_the_ungrouped_explicit_run(tmp_path, stalling_law):
    """The ungrouped explicit step has no snapshot to retry from: it stops, as it does on
    invalid kinematics, naming the failed returns."""
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    mesh = tmp_path / "bar.inp"
    _write_mesh(mesh)
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=True, log_level=ti.WARN)
    raw = _raw("explicit_dynamic", False, mesh, tmp_path / "out", {})
    raw["materials"][0]["type"] = stalling_law
    raw["materials"][0]["Plastic"] = dict(SWIFT_VOCE)
    raw["solver"]["mechanical"] = {"type": "explicit_central_diff"}
    raw["solver"]["time"] = {
        "total": 2.0e-6,
        "dt": 1.0e-8,
        "n_steps": 200,
        "integrator": {"type": "central_difference"},
    }
    # Pull the free face fast enough to yield within the run.
    raw["boundary_conditions"]["dirichlet"][-1] = {
        "field": "velocity",
        "region": "z1",
        "components": ["z"],
        "value": 20.0,
    }
    manager = UnifiedSimManager(config=SimConfig(**raw))
    with pytest.raises(RuntimeError, match="local return map failed") as info:
        manager.run()
    assert "local return(s) did not converge" in str(info.value)
