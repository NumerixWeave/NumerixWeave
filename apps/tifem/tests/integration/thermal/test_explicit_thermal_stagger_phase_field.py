"""Explicit phase-field damage on the thermo-mechanical stagger is the plain explicit phase-field run.

A 1 x 1 x 4 HEX8 bar (1 mm cubes), bottom face held, top face pulled at ``V_FACE``: a
Johnson-Cook steel with a Zhang spall phase field whose strength the pull exceeds within a few
steps. The thermal coupling is inert (no thermal expansion, no Taylor-Quinney heat, ``T_ref``
above every temperature so no thermal softening), and the stagger steps the mechanics with the
explicit phase-field strategy itself, so through ``execute()`` both routes take the same steps
and end in the same state (bitwise on arm64, to a few ulps of each field elsewhere):

* ``damage.erosion`` (history drive): the elements reach the threshold and erode on both routes;
  displacement, velocity, acceleration, stress, phase field, history, the erosion flags and the
  written phase-field outputs agree;
* ``solver.damage.max_stagger: 10`` (damage-solver drive, with an EOS so the drive state
  ``e_int_eos`` is allocated): the plain run repeats the mechanics on several steps, the stagger
  reports the same pass counts and the same unconverged-stagger count at the end of the run,
  and writes the same phase-field outputs, drive state included;
* a restart of the iterated stagger continues the uninterrupted run; an erosion run is refused a
  restart on both routes alike (its latch, mass and ledger are not in the checkpoint).
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest
import taichi as ti

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

NZ = 4
RHO = 7850.0  # [kg/m^3]
V_FACE = 25.0  # [m/s]
TOTAL = 3.0e-6  # [s]

_STATE = ("Displacement", "Velocity", "Acceleration", "Stress", "PEEQ", "Phi")
# Outputs that differ by construction: the plain route writes the Gauss-point El_Temp as
# ``temperature``, the stagger the nodal temperature, and the stagger resets El_Temp to the
# conducted temperature every step.
_THERMAL_OUTPUTS = {"temperature", "el_temp", "eprate"}

_CARD = {
    "id": 0,
    "regions": [0],
    "type": "JohnsonCook",
    "Elastic": {"E": 200.0e9, "nu": 0.3, "rho": RHO},
    "Plastic": {
        "A": 792.0e6,
        "B": 510.0e6,
        "n": 0.26,
        "C": 0.0,
        "m": 1.0,
        "edot0": 1.0,
        "T_ref": 3000.0,
        "T_melt": 4000.0,
    },
    "Thermal": {
        "thermal_expansion": 0.0,
        "specific_heat": 460.0,
        "QT_factor": 0.0,
        "conductivity": 45.0,
    },
    "PF_model": {
        "pf_type": "spall",
        "params": {
            "model": "zhang_spall_pfczm",
            "Gf": 50.0,
            "ft": 3.0e8,
            "b": 5.0e-4,
            "volumetric_tangent": "elastic_bulk",
            "kappa": 1.0e-8,
            "eta_d": 1.0e-6,
        },
    },
}
_GRUNEISEN = {"eos_type": "Gruneisen", "rho0": RHO, "C0": 4570.0, "S1": 1.49, "gamma0": 1.93}

CASES = {
    "erosion": {
        "approach": "history",
        "erosion": {"enabled": True, "phi_threshold": 0.9},
        "max_stagger": 1,
        "stagger_tol": 1.0e-4,
        "eos": False,
    },
    "iterated": {
        "approach": "damage_solver",
        "erosion": None,
        "max_stagger": 10,
        "stagger_tol": 1.0e-6,
        "eos": True,
    },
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


def _manager(tmp_path, case, *, thermal, restart=None):
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    spec = CASES[case]
    tmp_path.mkdir(parents=True, exist_ok=True)
    card = deepcopy(_CARD)
    if spec["eos"]:
        card["EOS"] = dict(_GRUNEISEN)
    damage = {
        "enabled": True,
        "model": "phase_field",
        "coupling": "staggered",
        "pf_type": "spall",
        "solver_approach": spec["approach"],
        "pf_viscosity": 0.0,
    }
    if spec["erosion"] is not None:
        damage["erosion"] = dict(spec["erosion"])
    physics = {
        "mechanics": {
            "enabled": True,
            "formulation": "total_lagrangian",
            "analysis_type": "explicit_dynamic",
        },
        "damage": damage,
    }
    solver = {
        "time": {"total": TOTAL, "dt": "auto", "cfl_factor": 0.8},
        "mechanical": {"type": "explicit_central_diff"},
        "damage": {
            "type": "staggered_iteration",
            "max_stagger": spec["max_stagger"],
            "stagger_tol": spec["stagger_tol"],
            "phi_solver": {
                "type": "fista",
                "rtol": 1.0e-10,
                "maxiter": 2000,
                "preconditioner": "diagonal",
            },
        },
    }
    if thermal:
        physics["thermal"] = {
            "enabled": True,
            "coupling": "staggered",
            "initial_temperature": 293.15,
        }
        solver["thermal"] = {
            "type": "implicit",
            "linear_solver": "cg",
            "preconditioner": "diagonal",
            "rtol": 1e-13,
            "maxiter": 2000,
        }
    raw = {
        "name": "explicit_thermal_stagger_phase_field",
        # the spall card is below the PF-CZM onset-convexity floor for its l_ch
        "allow_pfczm_nonconvex_onset": True,
        "mesh": {
            "file": str(_write_bar(tmp_path / "bar.inp")),
            "element_type": "hex8",
            "dim": 3,
            "scale_factor": 1e-3,
        },
        "physics": physics,
        "materials": [card],
        "boundary_conditions": {
            "dirichlet": [
                {
                    "field": "displacement",
                    "region": "z0",
                    "components": ["x", "y", "z"],
                    "value": 0.0,
                },
                {"field": "velocity", "region": "zN", "components": ["z"], "value": V_FACE},
            ]
        },
        "solver": solver,
        "output": {"directory": str(tmp_path / "out"), "frequency": 10_000_000, "fields": []},
        "optimization": {"ti_type": "f64"},
    }
    if restart is not None:
        raw["restart"] = restart
    manager = UnifiedSimManager(config=SimConfig(**raw))
    expected = "StaggeredMultiPhysicsStrategy" if thermal else "ExplicitDynamicPFFStrategy"
    assert type(manager.strategy).__name__ == expected
    return manager


def _phase_stepper(strategy):
    sub = getattr(strategy, "_mech_sub", None)
    return strategy if sub is None else sub.explicit_stepper


def _execute(manager):
    strategy = manager.strategy
    steps = []
    advance = strategy._advance_execution_step

    def recorded(step):
        result = advance(step)
        steps.append((result.dt, result.iterations))
        return result

    strategy._advance_execution_step = recorded
    strategy.execute()
    sim = strategy._get_sim()
    state = {name: getattr(sim, name).to_numpy().copy() for name in _STATE}
    if hasattr(sim, "History"):
        state["History"] = sim.History.to_numpy().copy()
    outputs = {
        name: np.array(value)
        for name, value in strategy._get_output_fields().items()
        if name not in _THERMAL_OUTPUTS
    }
    stepper = _phase_stepper(strategy)
    return {
        "steps": steps,
        "time": strategy.time,
        "state": state,
        "outputs": outputs,
        "stagger_failures": stepper._stagger_failures,
        "eroded": None
        if stepper._erosion is None
        else stepper._erosion.mech.erosion_state().copy(),
    }


def _assert_same_field(observed, reference, name, ulps=1024):
    """Compare one field of the two routes; return ``None`` or a message naming the miss.

    On arm64 the comparison is bitwise. Elsewhere the stagger and the plain run compile
    different kernels that the LLVM x64 and NVPTX backends contract and round differently
    (lesson L504), and the difference then travels through the time integration. On Linux
    x64 the primary fields miss by a few ulps of the field's largest magnitude
    (Displacement 4.5, PEEQ 17, Velocity 36.5). Fields computed from differences of those
    amplify the miss by cancellation (strain 256, Acceleration 265, Stress 160,
    psi_vol_eos_full 154). The budget is ``ulps`` = 1024 ulps of max|reference|, about
    2.3e-13 relative and roughly four times the largest measured miss. A real difference
    between the two routes would be many orders of magnitude larger.

    Integer fields (flags, counters) and empty arrays stay exact everywhere, and a bitwise
    mismatch raises at once. A float field over budget is returned as a message so the
    caller can report every missing field in one failure.
    """
    observed, reference = np.asarray(observed), np.asarray(reference)
    if (
        ti.lang.impl.current_cfg().arch == ti.arm64
        or not np.issubdtype(reference.dtype, np.floating)
        or reference.size == 0
    ):
        np.testing.assert_array_equal(observed, reference, err_msg=name)
        return None
    assert observed.shape == reference.shape, name
    unit = np.spacing(float(np.max(np.abs(reference))))
    diff = float(np.max(np.abs(observed - reference)))
    if diff <= ulps * unit:
        return None
    return (
        f"{name}: routes differ by {diff:.3e} = {diff / unit:.1f} ulps of max|field|, "
        f"budget {ulps} ulps"
    )


def _assert_same_run(plain, stagger):
    assert stagger["steps"] == plain["steps"]
    assert stagger["time"] == plain["time"] == TOTAL
    assert stagger["state"].keys() == plain["state"].keys()
    misses = []
    for name, reference in plain["state"].items():
        assert np.isfinite(reference).all(), name
        misses.append(_assert_same_field(stagger["state"][name], reference, name))
    assert stagger["outputs"].keys() == plain["outputs"].keys()
    for name, reference in plain["outputs"].items():
        misses.append(_assert_same_field(stagger["outputs"][name], reference, name))
    misses = [message for message in misses if message is not None]
    assert not misses, "\n".join(misses)
    assert stagger["stagger_failures"] == plain["stagger_failures"]


@pytest.mark.bit_identity
def test_erosion_on_the_stagger_erodes_like_plain_explicit(tmp_path):
    plain = _execute(_manager(tmp_path / "plain", "erosion", thermal=False))
    stagger = _execute(_manager(tmp_path / "stagger", "erosion", thermal=True))
    eroded = plain["eroded"]
    # Elements erode: a route without the erosion pass would erode none.
    assert np.count_nonzero(eroded) > 0
    np.testing.assert_array_equal(stagger["eroded"], eroded)
    np.testing.assert_array_equal(stagger["outputs"]["eroded"], eroded.astype(np.int8))
    _assert_same_run(plain, stagger)
    assert (tmp_path / "stagger" / "out" / "erosion_log.csv").is_file()


@pytest.mark.bit_identity
def test_iterated_phase_field_stagger_repeats_passes_like_plain_explicit(tmp_path):
    plain = _execute(_manager(tmp_path / "plain", "iterated", thermal=False))
    stagger = _execute(_manager(tmp_path / "stagger", "iterated", thermal=True))
    passes = [iterations for _dt, iterations in plain["steps"]]
    # Several steps repeat the mechanics, so the start-of-step restore is exercised.
    assert max(passes) > 1
    assert "e_int_eos" in plain["outputs"]
    _assert_same_run(plain, stagger)


def test_restart_continues_the_iterated_stagger(tmp_path):
    checkpoint_step = 6
    checkpoints = tmp_path / "checkpoints"
    first = _manager(
        tmp_path / "first",
        "iterated",
        thermal=True,
        restart={
            "checkpoint_frequency": checkpoint_step,
            "checkpoint_directory": str(checkpoints),
            # The default keeps the last three; the automatic step sets how many there are.
            "keep_last": 100,
        },
    )
    uninterrupted = _execute(first)
    resumed = _manager(
        tmp_path / "resumed",
        "iterated",
        thermal=True,
        restart={
            "restart_from": str(checkpoints),
            "restart_step": checkpoint_step,
            "checkpoint_directory": str(tmp_path / "checkpoints_b"),
        },
    )
    continued = _execute(resumed)
    assert continued["steps"] == uninterrupted["steps"][checkpoint_step + 1 :]
    assert continued["time"] == uninterrupted["time"]
    for name, reference in uninterrupted["state"].items():
        scale = max(float(np.abs(reference).max()), 1e-300)
        np.testing.assert_allclose(
            continued["state"][name], reference, rtol=0.0, atol=1e-10 * scale, err_msg=name
        )


@pytest.mark.parametrize("thermal", [False, True], ids=["plain", "stagger"])
def test_erosion_run_refuses_a_restart_on_both_routes(tmp_path, thermal):
    checkpoints = tmp_path / "checkpoints"
    with pytest.raises(Exception, match="erosion latch") as refused:
        manager = _manager(
            tmp_path / "resumed",
            "erosion",
            thermal=thermal,
            restart={
                "restart_from": str(checkpoints),
                "restart_step": 3,
                "checkpoint_directory": str(tmp_path / "checkpoints_b"),
            },
        )
        manager.strategy.execute()
    assert "reduced lumped mass and energy ledger" in str(refused.value)
