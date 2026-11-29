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
mechanics (demo 11's), the plain implicit-dynamic strategy and the quasi-static Newton.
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
ROUTES = (
    ("implicit_dynamic", True),
    ("implicit_dynamic", False),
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

    if route == "quasi_static":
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


@pytest.mark.parametrize(("route", "thermal"), ROUTES[:2], ids=lambda v: str(v))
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
