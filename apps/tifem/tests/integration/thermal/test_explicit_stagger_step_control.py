"""Explicit mechanics on the thermo-mechanical stagger takes the explicit strategy's step control.

A 1 x 1 x 3 HEX8 bar (1 mm cubes) run through ``execute()``, once by the explicit strategy and
once by ``StaggeredMultiPhysicsStrategy`` with the thermal coupling inert (no expansion, no
Taylor-Quinney heat, no thermal softening). The stagger steps with the dt the explicit stepper
resolves, so both runs take the same steps and end in the same state, bitwise:

* a face driven into the bar at 200 m/s compresses the top element until the deformed-mesh CFL
  cuts dt; a numeric ``solver.time.dt`` above the CFL limit is only a cap, and both routes run
  until the end time (the last step clipped onto it) instead of stopping after
  ``total / dt`` steps;
* a short velocity ramp caps dt at a third of the ramp and the steps land on the ramp end and
  on the end time.

It also covers what the stagger itself must refuse to do silently: continue from a nonfinite
explicit state, accept a thermal linear solve that did not converge, or restart with the
stepper's initial dt after the deformed mesh has cut it (a restart continues the uninterrupted
run exactly).
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

NZ = 3
RHO = 7850.0  # [kg/m^3]
E_YOUNG = 200.0e9  # [Pa]
# Largest stable Courant number of the free 1 x 1 x 3 bar (2 / omega_max over h / c is 0.7971),
# rounded down to 1/512. It is below cfl_factor / 0.9, so the bar steps at 0.9 of it.
STABLE_COURANT = 408 / 512
# [s], from 1.366e-7 s = 0.8 h / c of the 1 mm cube
DT_CFL = 1.3660370210419419e-07 * (0.9 * STABLE_COURANT / 0.8)

_PLASTIC = {
    "sigma0": 50.0e6,
    "eps0": 1.0e-3,
    "n": 0.3,
    "edot0": 1.0,
    "m": 0.02,
    "k": 0.0,
    "T_ref": 293.0,
    "T_melt": 1793.0,
}
_INERT_THERMAL = {
    "thermal_expansion": 0.0,
    "specific_heat": 460.0,
    "QT_factor": 0.0,
    "conductivity": 45.0,
}
_HEATING_THERMAL = dict(_INERT_THERMAL, QT_factor=0.9)
_THERMAL_SOLVER = {
    "type": "implicit",
    "linear_solver": "cg",
    "preconditioner": "diagonal",
    "rtol": 1e-13,
    "maxiter": 2000,
}
_HELD = {"field": "displacement", "region": "z0", "components": ["x", "y", "z"], "value": 0.0}
_STATE = ("Displacement", "Velocity", "Acceleration", "Stress", "PEEQ")


def _face_velocity(value):
    return {
        "dirichlet": [
            _HELD,
            {"field": "velocity", "region": "zN", "components": ["z"], "value": value},
        ]
    }


def _write_bar(path):
    nodes = [(i, j, k) for k in range(NZ + 1) for j in range(2) for i in range(2)]
    idx = {n: m + 1 for m, n in enumerate(nodes)}
    lines = ["*NODE"] + [f"{idx[n]}, {n[0]}.0, {n[1]}.0, {n[2]}.0" for n in nodes]
    lines.append("*ELEMENT, TYPE=C3D8")
    for e in range(NZ):
        conn = [(0, 0, e), (1, 0, e), (1, 1, e), (0, 1, e)]
        conn += [(0, 0, e + 1), (1, 0, e + 1), (1, 1, e + 1), (0, 1, e + 1)]
        lines.append(f"{e + 1}, " + ", ".join(str(idx[c]) for c in conn))
    lines += ["*ELSET, ELSET=0", ", ".join(str(e + 1) for e in range(NZ))]
    for name, ids in {
        "z0": [idx[n] for n in nodes if n[2] == 0],
        "zN": [idx[n] for n in nodes if n[2] == NZ],
    }.items():
        lines += [f"*NSET, NSET={name}", ", ".join(map(str, sorted(ids)))]
    path.write_text("\n".join(lines) + "\n")
    return path


def _manager(
    tmp_path,
    *,
    thermal,
    material,
    bcs,
    time,
    thermal_card=_INERT_THERMAL,
    thermal_solver=_THERMAL_SOLVER,
    restart=None,
):
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    tmp_path.mkdir(parents=True, exist_ok=True)
    card = {"type": "Elastic"} if material == "elastic" else {"type": "PowerLawModel"}
    if material != "elastic":
        card["Plastic"] = dict(_PLASTIC)
    card.update(Elastic={"E": E_YOUNG, "nu": 0.3, "rho": RHO}, Thermal=dict(thermal_card))
    physics = {
        "mechanics": {
            "enabled": True,
            "formulation": "total_lagrangian",
            "analysis_type": "explicit_dynamic",
        }
    }
    solver = {
        "time": dict(time, cfl_factor=0.8),
        "mechanical": {"type": "explicit_central_diff"},
    }
    if thermal:
        physics["thermal"] = {
            "enabled": True,
            "coupling": "staggered",
            "initial_temperature": 293.15,
        }
        solver["thermal"] = dict(thermal_solver)
    raw = {
        "name": "explicit_stagger_step_control",
        "mesh": {
            "file": str(_write_bar(tmp_path / "bar.inp")),
            "element_type": "hex8",
            "dim": 3,
            "scale_factor": 1e-3,
        },
        "physics": physics,
        "materials": [{"id": 0, "regions": [0], **card}],
        "boundary_conditions": deepcopy(bcs),
        "solver": solver,
        "output": {"directory": str(tmp_path / "out"), "frequency": 10_000_000, "fields": []},
        "optimization": {"ti_type": "f64"},
    }
    if restart is not None:
        raw["restart"] = restart
    manager = UnifiedSimManager(config=SimConfig(**raw))
    expected = "StaggeredMultiPhysicsStrategy" if thermal else "ExplicitDynamicStrategy"
    assert type(manager.strategy).__name__ == expected
    return manager


def _record_dts(strategy):
    dts = []
    advance = strategy._advance_execution_step

    def recorded(step):
        result = advance(step)
        dts.append(result.dt)
        return result

    strategy._advance_execution_step = recorded
    return dts


def _execute(manager):
    strategy = manager.strategy
    dts = _record_dts(strategy)
    strategy.execute()
    sim = strategy._get_sim()
    # An elastic bar has no PEEQ.
    state = {name: getattr(sim, name).to_numpy().copy() for name in _STATE if hasattr(sim, name)}
    return dts, strategy.time, state


def _assert_same_run(tmp_path, **case):
    plain_dts, plain_end, plain = _execute(_manager(tmp_path / "plain", thermal=False, **case))
    dts, end, stagger = _execute(_manager(tmp_path / "stagger", thermal=True, **case))
    total = case["time"]["total"]
    assert plain_end == total
    assert end == total
    assert dts == plain_dts
    assert stagger.keys() == plain.keys()
    for name in plain:
        assert np.isfinite(plain[name]).all(), name
        np.testing.assert_array_equal(stagger[name], plain[name], err_msg=name)
    return dts


@pytest.mark.bit_identity
def test_compression_cuts_dt_and_runs_to_the_end_time_like_plain_explicit(tmp_path):
    total = 1.0e-5
    dts = _assert_same_run(
        tmp_path,
        material="powerlaw",
        bcs=_face_velocity(-200.0),
        # A numeric dt above the CFL limit only caps the step.
        time={"total": total, "dt": 1.0e-6},
    )
    assert dts[0] == DT_CFL
    # The flattened top element cut dt well below the reference-mesh limit.
    assert min(dts) < 0.5 * DT_CFL
    # More steps than at the uncut limit, let alone total / solver.time.dt = 10.
    assert len(dts) > round(total / DT_CFL)


@pytest.mark.bit_identity
def test_short_velocity_ramp_lands_on_its_end_like_plain_explicit(tmp_path):
    ramp_end = 6.0e-8
    ramp = {"type": "ramp", "start": 0.0, "end": 20.0, "t_start": 0.0, "t_end": ramp_end}
    dts = _assert_same_run(
        tmp_path,
        material="elastic",
        bcs=_face_velocity(ramp),
        time={"total": 1.0e-6, "dt": "auto"},
    )
    # Three steps of a third of the ramp land on its end, then the CFL step resumes.
    np.testing.assert_allclose(dts[:3], ramp_end / 3.0, rtol=1e-12)
    assert sum(dts[:3]) == pytest.approx(ramp_end, rel=1e-12)
    assert dts[3] == DT_CFL


def test_nonfinite_explicit_state_stops_the_stagger(tmp_path):
    manager = _manager(
        tmp_path,
        thermal=True,
        material="elastic",
        bcs=_face_velocity(20.0),
        time={"total": 1.0e-6, "dt": "auto"},
    )
    strategy = manager.strategy
    strategy.initialize()
    for step in (1, 2):
        strategy._step_count = step
        strategy._time = strategy._step().time
    sim = strategy._get_sim()
    velocity = sim.Velocity.to_numpy()
    velocity[5, 0] = np.nan
    sim.Velocity.from_numpy(velocity)
    strategy._step_count = 3
    with pytest.raises(RuntimeError, match="nonfinite"):
        strategy._step()


def test_unconverged_thermal_solve_stops_the_run(tmp_path):
    # Taylor-Quinney heat from the plastic flow gives the thermal step a nonzero residual that
    # one CG iteration cannot reduce to rtol.
    ramp = {"type": "cosine_ramp", "start": 0.0, "end": 2.4e-5, "t_start": 0.0, "t_end": 4.0e-7}
    manager = _manager(
        tmp_path,
        thermal=True,
        material="powerlaw",
        bcs={
            "dirichlet": [
                _HELD,
                {"field": "displacement", "region": "zN", "components": ["z"], "value": ramp},
            ]
        },
        time={"total": 4.0e-7, "dt": 1.0e-8},
        thermal_card=_HEATING_THERMAL,
        thermal_solver=dict(_THERMAL_SOLVER, maxiter=1),
    )
    with pytest.raises(RuntimeError, match="Thermal backward-Euler linear solve failed"):
        manager.strategy.execute()


def test_restart_continues_the_uninterrupted_stagger(tmp_path):
    checkpoint_step = 15
    checkpoints = tmp_path / "checkpoints"
    case = {
        "thermal": True,
        "material": "powerlaw",
        "bcs": _face_velocity(-200.0),
        "time": {"total": 4.0e-6, "dt": "auto"},
        "thermal_card": _HEATING_THERMAL,
    }
    names = (*_STATE, "El_Temp", "Temperature")

    first = _manager(
        tmp_path / "first",
        restart={"checkpoint_frequency": checkpoint_step, "checkpoint_directory": str(checkpoints)},
        **case,
    ).strategy
    saved = {}
    save = first._checkpoint_save

    def recording_save(step):
        if step == checkpoint_step:
            sim = first._get_sim()
            saved.update({name: getattr(sim, name).to_numpy().copy() for name in names})
            saved["dt_base"] = first._mech_sub.explicit_stepper._dt_base
        save(step)

    first._checkpoint_save = recording_save
    first_dts = _record_dts(first)
    first.execute()
    sim = first._get_sim()
    uninterrupted = {name: getattr(sim, name).to_numpy().copy() for name in names}
    # The deformed-mesh CFL cut dt before the checkpoint, so the restart must carry the cut.
    assert saved["dt_base"] < DT_CFL
    assert first.time == case["time"]["total"]

    resumed = _manager(
        tmp_path / "resumed",
        restart={
            "restart_from": str(checkpoints),
            "restart_step": checkpoint_step,
            "checkpoint_directory": str(tmp_path / "checkpoints_b"),
        },
        **case,
    ).strategy
    restored = {}
    load = resumed._checkpoint_load

    def recording_load():
        result = load()
        sim = resumed._get_sim()
        restored.update({name: getattr(sim, name).to_numpy().copy() for name in names})
        restored["dt_base"] = resumed._mech_sub.explicit_stepper._dt_base
        return result

    resumed._checkpoint_load = recording_load
    resumed_dts = _record_dts(resumed)
    resumed.execute()

    assert restored["dt_base"] == saved["dt_base"]
    for name in names:
        np.testing.assert_array_equal(restored[name], saved[name], err_msg=f"restored {name}")
    assert resumed_dts == first_dts[checkpoint_step + 1 :]
    assert resumed.time == first.time
    sim = resumed._get_sim()
    for name in names:
        reference = uninterrupted[name]
        scale = max(float(np.abs(reference).max()), 1e-300)
        np.testing.assert_allclose(
            getattr(sim, name).to_numpy(), reference, rtol=0.0, atol=1e-10 * scale, err_msg=name
        )
