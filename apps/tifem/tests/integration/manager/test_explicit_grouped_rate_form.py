"""Bound the grouped explicit PowerLaw route against independent HEX8 references."""

from __future__ import annotations

import gc
import json
from copy import deepcopy

import numpy as np
import pytest
import taichi as ti
import yaml
from _helpers.powerlaw_reference import (
    advance_powerlaw,
    compare_history,
    initial_state,
    rate_factor,
)
from _helpers.tiny_hex8_mesh import hex8_box
from scipy.optimize import brentq
from taichi.lang import impl
from taichi.lang.field import ScalarField
from taichi.lang.matrix import MatrixField

from tifem.Sim_managers.config.loader import ConfigError
from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator
from tifem.Sim_managers.strategies.base import CutbackBudgetExhausted
from tifem.Sim_managers.unified_manager import UnifiedSimManager

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime")


@pytest.fixture
def fresh_taichi_cpu_runtime(taichi_initialized):
    # Independent models must not accumulate runtime trees; see lesson L20261111-xcsy.
    ti = taichi_initialized
    if ti is None:
        pytest.skip("Taichi not available")
    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    try:
        yield ti
    finally:
        gc.collect()
        ti.reset()
        ti.init(default_fp=ti.f64, arch=ti.cpu)


_E, _NU = 2.0e5, 0.3
_MU = _E / (2.0 * (1.0 + _NU))
_LAME = _E * _NU / ((1.0 + _NU) * (1.0 - 2.0 * _NU))
_RHO_SOFT, _RHO_HARD = 5000.0, 8000.0
_SOFT, _HARD = 160.0, 800.0
_CP, _QT, _T0 = 0.5, 0.9, 293.15
_EPS0, _HARDENING = 1e-3, 0.3
_DT, _CFL, _STRAIN, _TRACTION = 0.01, 0.8, 0.004, 0.01
_RTOL, _ATOL = 1e-10, 1e-12


def _model(
    tmp_path,
    first=7,
    *,
    formulation="small_strain",
    cutback=False,
    dt=_DT,
    total=_DT,
    permute=False,
    mode="global",
    restart=None,
    rate_exponents=None,
    hard_elastic=None,
    law="powerlaw",
    owners="layered",
    steps=1,
    overrides=None,
):
    tmp_path.mkdir(parents=True, exist_ok=True)
    mesh = hex8_box((1, 1, 3), (1.0, 1.0, 3.0), {"z0": "z-", "z3": "z+"})
    path = tmp_path / "column.inp"
    lines = ["*NODE"]
    lines.extend(f"{node}, {x}, {y}, {z}" for node, (x, y, z) in enumerate(mesh.XYZnp, 1))
    lines.append("*ELEMENT, TYPE=C3D8")
    for eid, nodes in enumerate(mesh.get_connectivity_per_type()[0], 1):
        lines.append(", ".join(map(str, (eid, *(nodes + 1)))))
    if owners == "single":
        lines.extend(("*ELSET, ELSET=7", "1, 2, 3"))
    else:
        lines.extend(("*ELSET, ELSET=7", "1, 3", "*ELSET, ELSET=101", "2"))
    for level in range(4):
        ids = np.flatnonzero(mesh.XYZnp[:, 2] == level) + 1
        lines.extend((f"*NSET, NSET=z{level}", ", ".join(map(str, ids))))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    soft = {
        "id": 7,
        "regions": [7],
        "type": "PowerLawModel",
        "Elastic": {"E": _E, "nu": _NU, "rho": _RHO_SOFT},
        "Plastic": {
            "sigma0": _SOFT,
            "eps0": _EPS0,
            "n": _HARDENING,
            "edot0": 1.0,
            "m": 0.02,
            "k": 0.0,
            "T_melt": 1800.0,
        },
        "Thermal": {"specific_heat": _CP, "QT_factor": _QT},
    }
    hard = deepcopy(soft)
    hard.update(id=101, regions=[101])
    hard["Elastic"]["rho"] = _RHO_HARD
    hard["Plastic"]["sigma0"] = _HARD
    if rate_exponents is not None:
        for card, exponent in zip((soft, hard), rate_exponents, strict=True):
            card["Plastic"].update(sigma0=_SOFT, m=exponent, edot0=1e-4)
    if hard_elastic is not None:
        hard["Elastic"].update(hard_elastic)
    if law == "johnson_cook":
        for card in (soft, hard):
            card.update(
                type="JohnsonCook",
                Physical={"rho": _RHO_SOFT, "cp": _CP, "taylor_quinney": _QT},
                Plastic={
                    "A": _SOFT,
                    "B": 400.0,
                    "n": 0.4,
                    "C": 0.02,
                    "m": 1.0,
                    "edot0": 1.0,
                    "T_ref": _T0,
                    "T_melt": 1800.0,
                },
            )
            card["Elastic"].pop("rho")
            card.pop("Thermal")
    if owners == "same":
        # Identical cards share one parameter row, so the copy differs in E by 1e-12 relative.
        hard = deepcopy(soft)
        hard.update(id=101, regions=[101])
        hard["Elastic"]["E"] *= 1 + 1e-12
    raw = {
        "name": "explicit_grouped_rate_form",
        "mesh": {"file": str(path), "element_type": "hex8", "integration": "full"},
        "physics": {"mechanics": {"analysis_type": "explicit_dynamic", "formulation": formulation}},
        "materials": (
            [soft] if owners == "single" else [soft, hard] if first == 7 else [hard, soft]
        ),
        "boundary_conditions": {
            "initial_velocity": [
                {"region": f"z{level}", "components": ["z"], "value": level * _STRAIN / _DT}
                for level in range(1, 4)
            ],
            "dirichlet": [
                {"field": "displacement", "region": "all", "components": ["y"], "value": 0.0},
                {"field": "displacement", "region": "z0", "components": ["z"], "value": 0.0},
                {
                    "field": "displacement",
                    "region": "z3",
                    "components": ["z"],
                    "value": {
                        "type": "ramp",
                        "start": 0.0,
                        "end": 3.0 * _STRAIN,
                        "t_start": 0.0,
                        "t_end": _DT,
                    },
                },
                {
                    "field": "velocity",
                    "region": "all",
                    "components": ["x"],
                    "value": {
                        "type": "ramp",
                        "start": 0.0,
                        "end": 0.3,
                        "t_start": 0.0,
                        "t_end": 3.0 * _DT,
                    },
                },
            ],
            "loads": [{"type": "traction", "region": "z1", "value": [0.0, 0.0, _TRACTION]}],
        },
        "solver": {
            "time": {
                "total": total,
                "dt": dt,
                "cfl_factor": _CFL,
                "cutback": {"enabled": cutback, "max_cuts": 1},
            },
            "mechanical": {"type": "explicit_central_diff"},
        },
        "optimization": {
            "field_allocation": mode,
            "enable_permutation": permute,
            "enable_morton_sort": True,
        },
        "output": {
            "directory": str(tmp_path / "out"),
            "format": "npz",
            "fields": ["displacement", "stress", "strain", "peeq", "temperature"],
        },
    }
    if restart is not None:
        raw["restart"] = restart
    if overrides is not None:
        overrides(raw)
    config_path = tmp_path / "column.yaml"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return UnifiedSimManager(config_path=config_path)


# The traction on the z1 nodes acts from t = 0, so the run starts from a_0 = f_ext / m on their
# axial DOF (the column is stress free); the first predictor moves them by dt^2 a_0 / 2.
_A0_Z1 = _TRACTION / ((_RHO_SOFT + _RHO_HARD) / 8.0)
_D0_Z1 = 0.5 * _DT**2 * _A0_Z1
# Axial strain of elements 0, 1, 2 after the first step: the z1 offset stretches element 0 and
# shortens element 1.
_ELEMENT_STRAIN = _STRAIN + np.array([_D0_Z1, -_D0_Z1, 0.0])


def _first_step_strain(seed):
    """The seed's strain with the axial component of each element after the first step."""
    strain = seed["Strain"].copy()
    strain[..., 2] = _ELEMENT_STRAIN[:, None]
    return strain


def _ignore_start_evaluation(strategy):
    """Return a predicate that is true while the strategy evaluates its start acceleration.

    The start evaluation runs the residual assembly once inside ``initialize``; tests that count
    or fault the step's assemblies skip that call.
    """
    state = {"active": False}
    evaluate = strategy._evaluate_start_force

    def marked():
        state["active"] = True
        try:
            evaluate()
        finally:
            state["active"] = False

    strategy._evaluate_start_force = marked
    return lambda: state["active"]


def _snapshot_state(strategy):
    return {
        name: field.to_numpy()
        for name, field in strategy._grouped_step_snapshot._registry.fields.items()
    }


@pytest.mark.parametrize(
    ("first", "mode"),
    [(7, "global"), (101, "global"), (7, "compact"), (101, "adaptive")],
)
def test_grouped_explicit_uses_owned_mass_and_one_constitutive_update(
    tmp_path, monkeypatch, first, mode
):
    sim = _model(tmp_path, first, mode=mode, permute=mode != "global")
    assert sim.fields.metadata.mode == ("global" if mode == "adaptive" else mode)
    if mode == "compact":
        assert sim.fields.gp_view("PEEQ").storage_rows.tolist() == [0, 2, 1]
    strategy = sim.strategy
    op = sim.components.fe_operators["mechanical"]
    assert isinstance(op, GroupedMechanicalOperator)
    assert {material_id for material_id, _ in op.explicit_failure_flags} == {7, 101}
    assert not hasattr(sim, "Ktangent")
    np.testing.assert_array_equal(
        [sim.config.materials[index].id for index in sim.domain_manager.mat_id_orig],
        [7, 101, 7],
    )
    assert len(sim.domain_bindings) == (3 if mode == "global" else 2)
    strategy.initialize()
    assert strategy.dt == pytest.approx(_DT, abs=_ATOL)

    z = sim.position.to_numpy()[:, 2].astype(int)
    levels = np.array([_RHO_SOFT, _RHO_SOFT + _RHO_HARD, _RHO_HARD + _RHO_SOFT, _RHO_SOFT])
    mass = levels[z] / 8.0
    np.testing.assert_allclose(sim.Mass.to_numpy(), mass, rtol=_RTOL, atol=_ATOL)
    np.testing.assert_allclose(strategy._lumped_mass, np.repeat(mass, 3), rtol=_RTOL, atol=_ATOL)
    wave_speed = np.sqrt((_LAME + 2.0 * _MU) / _RHO_SOFT)
    assert strategy._compute_cfl_dt() == pytest.approx(_CFL / wave_speed, rel=_RTOL)

    group_calls = []
    for sub in op.group_operators:
        execute = sub.integrator.Calc_Inner_Force
        owner = tuple(sub.integrator._group_elem_host.tolist())

        def mark_update(execute=execute, owner=owner):
            group_calls.extend(owner)
            execute()

        monkeypatch.setattr(sub.integrator, "Calc_Inner_Force", mark_update)
    load_calls = []
    load = op.bc_context.loads[0]
    assemble = load.assemble_fext

    def mark_load(*args, **kwargs):
        load_calls.append(True)
        assemble(*args, **kwargs)

    monkeypatch.setattr(load, "assemble_fext", mark_load)

    result = strategy._advance()
    assert result.converged
    assert result.time == _DT
    assert sorted(group_calls) == [0, 1, 2]
    assert len(load_calls) == 1

    trial_vm = 2.0 * _MU * _STRAIN
    peeq = brentq(
        lambda p: trial_vm - 3.0 * _MU * p - _SOFT * (1.0 + p / _EPS0) ** _HARDENING,
        0.0,
        trial_vm / (3.0 * _MU),
        xtol=1e-15,
    )
    assert peeq / _DT < 1.0
    # The library local solve stops at 1e-6 relative flow stress.
    output = strategy._get_output_fields()
    for field, alias in (("PEEQ", "peeq"), ("El_Temp", "temperature")):
        np.testing.assert_array_equal(output[alias], sim.fields.to_original_numpy(field))
    # The z1 start offset changes the element strains by ~1e-7 relative, inside this budget.
    np.testing.assert_allclose(output["peeq"][[0, 2]], peeq, rtol=2e-6)
    np.testing.assert_array_equal(output["peeq"][1], 0.0)
    vm = trial_vm - 3.0 * _MU * peeq
    heat = _QT * peeq * vm / (_CP * _RHO_SOFT)
    np.testing.assert_allclose(output["temperature"][[0, 2]] - _T0, heat, rtol=3e-6)
    np.testing.assert_array_equal(output["temperature"][1], _T0)
    axial = (_LAME + 2.0 * _MU) * _STRAIN - 2.0 * _MU * np.array([peeq, 0.0, peeq])
    stress_axial = sim.Stress.to_numpy()[..., 2]
    np.testing.assert_allclose(
        stress_axial, np.broadcast_to(axial[:, None], stress_axial.shape), rtol=2e-6
    )
    np.testing.assert_allclose(
        sim.Displacement.to_numpy()[:, 2], _STRAIN * z + _D0_Z1 * (z == 1), rtol=_RTOL, atol=_ATOL
    )

    stress = sim.Stress.to_numpy()[:, 0, 2]
    residual = np.array([-stress[0], stress[0] - stress[1], stress[1] - stress[2], stress[2]]) / 4.0
    residual[1] -= _TRACTION
    np.testing.assert_allclose(sim.Force.to_numpy()[:, 2], residual[z], rtol=_RTOL, atol=_ATOL)
    free = (z == 1) | (z == 2)
    acceleration = -residual[z[free]] / mass[free]
    np.testing.assert_allclose(sim.Acceleration.to_numpy()[free, 2], acceleration, rtol=_RTOL)
    a0 = _A0_Z1 * (z[free] == 1)
    velocity = _STRAIN * z[free] / _DT + 0.5 * _DT * (a0 + acceleration)
    np.testing.assert_allclose(sim.Velocity.to_numpy()[free, 2], velocity, rtol=_RTOL)


@pytest.mark.parametrize("first", [7, 101])
def test_grouped_explicit_applies_follower_pressure_with_owner_stress(tmp_path, first):
    """A free loaded top face: its force is the soft owner's stress plus the follower pressure.

    The top face carries a compressive pressure instead of a prescribed displacement. After one
    step the column has the uniform predictor strain, the soft owner of elements 0 and 2 has
    yielded and the hard owner of element 1 is elastic, so the top-face force, acceleration and
    velocity follow in closed form; the same column with the owners exchanged would not match.
    """
    pressure = 75.0

    def free_top_face(raw):
        bc = raw["boundary_conditions"]
        bc["dirichlet"] = [d for d in bc["dirichlet"] if d["region"] != "z3"]
        bc["loads"].append({"type": "pressure", "region": "z3", "value": pressure})

    sim = _model(tmp_path, first, overrides=free_top_face)
    op = sim.components.fe_operators["mechanical"]
    assert isinstance(op, GroupedMechanicalOperator)
    assert {material_id for material_id, _ in op.explicit_failure_flags} == {7, 101}
    strategy = sim.strategy
    strategy.initialize()
    assert strategy.dt == pytest.approx(_DT, abs=_ATOL)
    result = strategy._advance()
    assert result.converged and result.time == _DT

    z = sim.position.to_numpy()[:, 2].astype(int)

    def top_face(plastic):
        # The pressure acts from t = 0: the free top face starts from a_0 = -(p / 4) / m and
        # its first predictor shortens the top element by dt^2 a_0 / 2.
        mass = (_RHO_SOFT if plastic[2] else _RHO_HARD) / 8.0
        a0 = -pressure / 4.0 / mass
        strain = _STRAIN + 0.5 * _DT**2 * a0
        trial_vm = 2.0 * _MU * strain
        sigma0 = _SOFT if plastic[2] else _HARD
        peeq = 0.0
        if trial_vm > sigma0:
            peeq = brentq(
                lambda p: trial_vm - 3.0 * _MU * p - sigma0 * (1.0 + p / _EPS0) ** _HARDENING,
                0.0,
                trial_vm / (3.0 * _MU),
                xtol=1e-15,
            )
        axial = (_LAME + 2.0 * _MU) * strain - 2.0 * _MU * peeq
        force = axial / 4.0 + pressure / 4.0
        acceleration = -force / mass
        # Velocity increment over the step; the initial top-face velocity is 3 * strain / dt.
        return force, acceleration, 0.5 * _DT * (a0 + acceleration), 0.5 * _DT**2 * a0

    expected = top_face(np.array([1.0, 0.0, 1.0]))
    swapped = top_face(np.array([0.0, 1.0, 0.0]))
    offset = _D0_Z1 * (z == 1) + expected[3] * (z == 3)
    np.testing.assert_allclose(
        sim.Displacement.to_numpy()[:, 2], _STRAIN * z + offset, rtol=_RTOL, atol=_ATOL
    )
    expected, swapped = expected[:3], swapped[:3]
    top = z == 3
    actual = (
        sim.Force.to_numpy()[top, 2],
        sim.Acceleration.to_numpy()[top, 2],
        sim.Velocity.to_numpy()[top, 2] - 3.0 * _STRAIN / _DT,
    )
    # The library local solve stops at 1e-6 relative flow stress.
    for observed, reference, other in zip(actual, expected, swapped, strict=True):
        np.testing.assert_allclose(observed, reference, rtol=2e-6)
        assert np.all(np.abs(observed - other) > 1e-3 * abs(reference))
    # The assembled top-face force is the top element's stress plus the pressure share.
    top_stress = sim.Stress.to_numpy()[2, 0, 2]
    np.testing.assert_allclose(actual[0], top_stress / 4.0 + pressure / 4.0, rtol=_RTOL, atol=_ATOL)


def _without_traction(raw):
    """Drop the z1 traction: every element then takes the same axial strain each step."""
    raw["boundary_conditions"]["loads"] = []


def _assert_swapped_peeq(observed, expected, ulps=8):
    """The swapped run reproduces the original element's PEEQ: bitwise on arm64, else ``ulps``.

    The two runs compile different kernels (global versus compact layout, permuted owners), and
    off arm64 the LLVM x64 and NVPTX backends contract and round them differently (lesson L504).
    PEEQ is the plastic part of the elastic trial, so it carries the rounding of the trial
    equivalent strain ``q_trial / (3 mu) = 2/3 * _STRAIN``, not of PEEQ itself: the budget is
    ``ulps`` ulps of that anchor (misses of 2.5 and 3 ulps seen on Linux x64 and CUDA).
    """
    if impl.current_cfg().arch == ti.arm64:
        np.testing.assert_array_equal(observed, expected)
        return
    tol = ulps * np.spacing(2.0 / 3.0 * _STRAIN)
    diff = float(np.max(np.abs(np.asarray(observed) - np.asarray(expected))))
    assert diff <= tol, f"swapped PEEQ differs by {diff:.3e}, budget {tol:.3e}"


def test_grouped_explicit_uses_owner_rate_exponents(tmp_path):
    # Unloaded at t = 0, so the start acceleration is zero and the elements of both runs see the
    # same strain: the owner swap then exchanges the responses (to rounding off arm64).
    owners = (7, 101, 7)
    responses = []
    evidence = {}
    for label, first, mode, exponents in (
        ("original", 7, "global", (0.06, 0.10)),
        ("swapped", 101, "compact", (0.10, 0.06)),
    ):
        folder = tmp_path / label
        sim = _model(
            folder,
            first,
            mode=mode,
            permute=mode == "compact",
            rate_exponents=exponents,
            overrides=_without_traction,
        )
        cards = {card.id: card for card in sim.config.materials}
        assert {owner: cards[owner].Plastic.m for owner in (7, 101)} == dict(
            zip((7, 101), exponents, strict=True)
        )
        np.testing.assert_array_equal(
            [sim.config.materials[index].id for index in sim.domain_manager.mat_id_orig], owners
        )
        assert sim.fields.metadata.mode == mode
        sim.strategy.initialize()
        result = sim.strategy._advance()
        assert result.converged and result.time == _DT and result.dt == _DT

        shape = (sim.NELM, sim.element.nGP)
        seed = initial_state(np.zeros(shape), np.full(shape, _T0))
        strain = seed["Strain"].copy()
        strain[..., 2] = _STRAIN
        reference = advance_powerlaw(seed, strain, result.dt, cards, owners)
        actual = {name: sim.fields.to_original_numpy(name) for name in reference}
        factor_ranges = {}
        for owner in cards:
            owned = np.asarray(owners) == owner
            assert np.all(reference["PEEQ"][owned] > 0)
            factor = rate_factor(reference["EPrate"][owned], cards[owner].Plastic)
            assert np.all((factor > 1.1) & (factor < 10.0))
            factor_ranges[str(owner)] = [float(factor.min()), float(factor.max())]
        responses.append(actual["PEEQ"])
        evidence[label] = {
            "accepted_dt": result.dt,
            "rate_factor_ranges": factor_ranges,
            "max_abs_error": compare_history(actual, reference, seed, _E, result.dt),
        }

    assert np.min(responses[0][0] - responses[0][1]) > 1e-5
    assert np.min(responses[1][1] - responses[1][0]) > 1e-5
    _assert_swapped_peeq(responses[0][0], responses[1][1])
    _assert_swapped_peeq(responses[0][1], responses[1][0])
    (tmp_path / "active_rate_reference.json").write_text(json.dumps(evidence, indent=2) + "\n")


@pytest.mark.parametrize("cutback", [False, True], ids=["manual_retry", "exhausted_cutback"])
def test_second_group_failure_restores_bc_mirrors_and_retries_same_time(
    tmp_path, monkeypatch, cutback
):
    clean = _model(tmp_path / "clean")
    clean.strategy.initialize()
    clean_result = clean.strategy._advance()
    expected = _snapshot_state(clean.strategy)

    sim = _model(tmp_path / "fault", cutback=cutback)
    strategy = sim.strategy
    strategy.initialize()
    strategy.dt = 0.75 * _DT
    strategy._landing = None
    accepted = _snapshot_state(strategy)
    assert {"displacement_bc_previous_values", "velocity_bc_previous_values"} <= accepted.keys()
    op = sim.components.fe_operators["mechanical"]
    assert op.group_operators[0].integrator._constit is sim._materials[7]
    second = op.group_operators[1].integrator
    run_second = second.Calc_Inner_Force
    boundary_times = []
    update_bcs = strategy._update_bcs

    def mark_bcs(time):
        boundary_times.append(time)
        update_bcs(time)

    def fail_return_map():
        run_second()
        second._constit.simulation_failed_flag.fill(1)

    monkeypatch.setattr(strategy, "_update_bcs", mark_bcs)
    with monkeypatch.context() as failure:
        failure.setattr(second, "Calc_Inner_Force", fail_return_map)
        error = CutbackBudgetExhausted if cutback else RuntimeError
        with pytest.raises(error, match=r"return map failed for material ID 101"):
            strategy._advance()
    assert strategy.time == 0.0
    assert strategy._landing is None
    assert strategy.dt == 0.75 * _DT
    assert sim.dt_field[None] == strategy.dt
    for name, value in _snapshot_state(strategy).items():
        np.testing.assert_array_equal(value, accepted[name], err_msg=name)

    retry = strategy._advance()
    assert retry == clean_result
    assert boundary_times == ([_DT, 0.5 * _DT, _DT] if cutback else [_DT, _DT])
    for name, value in _snapshot_state(strategy).items():
        np.testing.assert_array_equal(value, expected[name], err_msg=name)


def test_grouped_explicit_uses_owner_elastic_moduli(tmp_path):
    owners = (7, 101, 7)
    sim = _model(tmp_path, rate_exponents=(0.06, 0.10), hard_elastic={"E": 3.1e5, "nu": 0.22})
    assert isinstance(sim.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    cards = {card.id: card for card in sim.config.materials}
    assert cards[7].Elastic.E != cards[101].Elastic.E
    sim.strategy.initialize()
    result = sim.strategy._advance()
    assert result.converged and result.dt == _DT
    shape = (sim.NELM, sim.element.nGP)
    seed = initial_state(np.zeros(shape), np.full(shape, _T0))
    strain = _first_step_strain(seed)
    reference = advance_powerlaw(seed, strain, result.dt, cards, owners)
    assert np.all(reference["PEEQ"] > 0)
    actual = {name: sim.fields.to_original_numpy(name) for name in reference}
    compare_history(actual, reference, seed, 3.1e5, result.dt)


def _final_state(sim, steps):
    strategy = sim.strategy
    strategy.initialize()
    for _ in range(steps):
        result = strategy._advance()
        assert result.converged
        strategy._time = result.time
    names = ("Displacement", "Velocity", "Stress", "Strain", "PEEQ", "El_Temp")
    return {name: sim.fields.to_original_numpy(name) for name in names}


@pytest.mark.parametrize(
    "options",
    [{"formulation": "total_lagrangian"}, {"law": "johnson_cook"}],
    ids=["total_lagrangian_powerlaw", "small_strain_johnson_cook"],
)
def test_identical_grouped_explicit_cards_match_one_card(tmp_path, options):
    single = _model(tmp_path / "single", owners="single", total=3 * _DT, **options)
    grouped = _model(tmp_path / "grouped", owners="same", total=3 * _DT, **options)
    assert not isinstance(single.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    assert isinstance(grouped.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    expected = _final_state(single, 3)
    observed = _final_state(grouped, 3)
    assert np.max(expected["PEEQ"]) > 0
    for name, value in expected.items():
        scale = max(np.abs(value).max(), 1e-30)
        np.testing.assert_allclose(
            observed[name] / scale, value / scale, rtol=1e-9, atol=1e-11, err_msg=name
        )


_ISOTROPIC_C = np.zeros((6, 6))
_ISOTROPIC_C[:3, :3] = _LAME
_ISOTROPIC_C[range(3), range(3)] += 2.0 * _MU
_ISOTROPIC_C[range(3, 6), range(3, 6)] = _MU


def _anisotropic_block(raw):
    raw["materials"][1]["Elastic"] = {
        "model": "anisotropic",
        "C_voigt": _ISOTROPIC_C.tolist(),
        "rho": _RHO_HARD,
    }


def _temperature_condition(raw):
    raw["boundary_conditions"]["dirichlet"].append(
        {"field": "temperature", "region": "z0", "value": 900.0}
    )


def _phase_condition(raw):
    raw["boundary_conditions"]["dirichlet"].append(
        {"field": "phase_field", "region": "z0", "value": 1.0}
    )


def test_grouped_explicit_refuses_anisotropic_elastic(tmp_path):
    with pytest.raises(RuntimeError, match="needs an isotropic Elastic block") as err:
        _model(tmp_path, formulation="total_lagrangian", overrides=_anisotropic_block)
    assert isinstance(err.value.__cause__, NotImplementedError)


@pytest.mark.parametrize(
    ("override", "reason"),
    [
        (_temperature_condition, "it is applied by the thermal solve only"),
        (_phase_condition, "it is applied by the phase-field solve only"),
    ],
    ids=["temperature_dirichlet", "phase_field_dirichlet"],
)
def test_grouped_explicit_unapplied_dirichlet_is_refused_at_schema(tmp_path, override, reason):
    with pytest.raises(ConfigError, match=reason):
        _model(tmp_path, formulation="total_lagrangian", overrides=override)


_JC_SOFT = {
    "type": "JohnsonCook",
    "Elastic": {"E": _E, "nu": _NU},
    "Physical": {"rho": _RHO_SOFT, "cp": 0.05, "taylor_quinney": 0.9},
    "Plastic": {
        "A": _SOFT,
        "B": 400.0,
        "n": 0.4,
        "C": 0.02,
        "m": 1.0,
        "edot0": 1.0,
        "T_ref": 250.0,
        "T_melt": 1800.0,
    },
}
_JC_HARD = {
    "type": "JohnsonCook",
    "Elastic": {"E": 3.1e5, "nu": 0.22},
    "Physical": {"rho": _RHO_HARD, "cp": 0.08, "taylor_quinney": 0.6},
    "Plastic": {
        "A": 260.0,
        "B": 150.0,
        "n": 0.25,
        "C": 0.05,
        "m": 0.6,
        "edot0": 0.5,
        "T_ref": 200.0,
        "T_melt": 1600.0,
    },
}
_POWERLAW_SOFT = {
    "type": "PowerLawModel",
    "Elastic": {"E": _E, "nu": _NU, "rho": _RHO_SOFT},
    "Plastic": {
        "sigma0": _SOFT,
        "eps0": _EPS0,
        "n": _HARDENING,
        "edot0": 1.0,
        "m": 0.02,
        "k": 0.3,
        "T_melt": 1800.0,
    },
    "Thermal": {"specific_heat": 0.05, "QT_factor": _QT},
}
_POWERLAW_HARD = {
    "type": "PowerLawModel",
    "Elastic": {"E": 3.1e5, "nu": 0.22, "rho": _RHO_HARD},
    "Plastic": {
        "sigma0": 300.0,
        "eps0": 2e-3,
        "n": 0.15,
        "edot0": 1e-3,
        "m": 0.05,
        "k": 0.1,
        "T_melt": 1600.0,
    },
    "Thermal": {"specific_heat": 0.08, "QT_factor": 0.6},
}
_OWNER_HISTORY = ("Stress", "Strain", "PEEQ", "EPrate", "El_Temp")


def _prescribed_column(directory, cards, owners, formulation):
    """Column whose every node follows a prescribed axial ramp, with lateral motion held.

    No DOF is free, so each element's state depends only on its own card and the imposed
    motion; a grouped run must match, element by element, the one-card run of its owner.
    """
    directory.mkdir(parents=True, exist_ok=True)
    mesh = hex8_box((1, 1, 3), (1.0, 1.0, 3.0), {})
    path = directory / "column.inp"
    lines = ["*NODE"]
    lines.extend(f"{node}, {x}, {y}, {z}" for node, (x, y, z) in enumerate(mesh.XYZnp, 1))
    lines.append("*ELEMENT, TYPE=C3D8")
    for eid, nodes in enumerate(mesh.get_connectivity_per_type()[0], 1):
        lines.append(", ".join(map(str, (eid, *(nodes + 1)))))
    for owner in dict.fromkeys(owners):
        members = (str(e) for e, actual in enumerate(owners, 1) if actual == owner)
        lines.extend((f"*ELSET, ELSET={owner}", ", ".join(members)))
    dirichlet = [{"field": "displacement", "region": "all", "components": ["x", "y"], "value": 0.0}]
    for level in range(4):
        ids = np.flatnonzero(mesh.XYZnp[:, 2] == level) + 1
        lines.extend((f"*NSET, NSET=z{level}", ", ".join(map(str, ids))))
        dirichlet.append(
            {
                "field": "displacement",
                "region": f"z{level}",
                "components": ["z"],
                "value": {
                    "type": "ramp",
                    "start": 0.0,
                    "end": 3.0 * _STRAIN * level,
                    "t_start": 0.0,
                    "t_end": 3.0 * _DT,
                },
            }
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    raw = {
        "name": "explicit_prescribed_column",
        "mesh": {"file": str(path), "element_type": "hex8", "integration": "full"},
        "physics": {"mechanics": {"analysis_type": "explicit_dynamic", "formulation": formulation}},
        "materials": [
            {**deepcopy(card), "id": owner, "regions": [owner]} for owner, card in cards.items()
        ],
        "boundary_conditions": {"dirichlet": dirichlet, "loads": []},
        "solver": {
            "time": {"total": 3 * _DT, "dt": _DT, "cfl_factor": _CFL},
            "mechanical": {"type": "explicit_central_diff"},
        },
        "optimization": {"field_allocation": "global", "enable_permutation": False},
        "output": {"directory": str(directory / "out"), "format": "npz", "fields": []},
    }
    config_path = directory / "column.yaml"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return UnifiedSimManager(config_path=config_path)


def _owner_history(sim):
    strategy = sim.strategy
    strategy.initialize()
    for step in range(1, 4):
        result = strategy._advance()
        assert result.converged and result.dt == pytest.approx(_DT, rel=1e-12)
        strategy._time = result.time
        assert strategy._time == pytest.approx(step * _DT)
    history = {name: sim.fields.to_original_numpy(name) for name in _OWNER_HISTORY}
    history["El_Temp"] = history["El_Temp"] - _T0
    return history


@pytest.mark.parametrize(
    ("first", "second", "formulation"),
    [
        (_JC_SOFT, _JC_HARD, "small_strain"),
        (_JC_SOFT, _JC_HARD, "total_lagrangian"),
        (_POWERLAW_SOFT, _POWERLAW_HARD, "total_lagrangian"),
        (_POWERLAW_SOFT, _JC_HARD, "small_strain"),
    ],
    ids=["johnson_cook", "johnson_cook_tl", "powerlaw_tl", "powerlaw_with_johnson_cook"],
)
def test_grouped_explicit_elements_match_their_owner_card(tmp_path, first, second, formulation):
    """Each element of two clearly different interleaved cards matches its owner's run.

    The cards differ in every hardening, rate and thermal parameter, in the elastic moduli and
    in the heat capacity, so a swapped or shared owner parameter changes the history by far
    more than the tolerance.
    """
    owners = (7, 101, 7)
    grouped = _prescribed_column(tmp_path / "grouped", {7: first, 101: second}, owners, formulation)
    assert isinstance(grouped.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    observed = _owner_history(grouped)
    singles = {}
    for owner, card in ((7, first), (101, second)):
        single = _prescribed_column(tmp_path / f"single_{owner}", {7: card}, (7, 7, 7), formulation)
        assert not isinstance(
            single.components.fe_operators["mechanical"], GroupedMechanicalOperator
        )
        singles[owner] = _owner_history(single)
    for name in _OWNER_HISTORY:
        soft, hard = singles[7][name], singles[101][name]
        scale = max(np.abs(soft).max(), np.abs(hard).max(), 1e-30)
        if name in ("PEEQ", "Stress", "El_Temp"):
            assert np.abs(soft - hard).max() > 1e-3 * scale, name
        expected = np.stack([singles[owner][name][e] for e, owner in enumerate(owners)])
        np.testing.assert_allclose(
            observed[name] / scale, expected / scale, rtol=0, atol=1e-10, err_msg=name
        )
    assert np.all(observed["PEEQ"] > 0) and np.all(observed["El_Temp"] > 0)


@pytest.mark.parametrize("mode", ["global", "compact"])
def test_grouped_explicit_cutback_replays_nonfinite_trial_and_reaches_end_time(
    tmp_path, monkeypatch, mode
):
    clean = _model(tmp_path / "clean", dt=0.5 * _DT, mode=mode, permute=True)
    clean.strategy.initialize()
    expected_result = clean.strategy._advance()
    expected = _snapshot_state(clean.strategy)

    sim = _model(tmp_path / "fault", cutback=True, mode=mode, permute=True)
    strategy = sim.strategy
    op = sim.components.fe_operators["mechanical"]
    assemble = op.assemble_residual
    attempts = []
    starting = _ignore_start_evaluation(strategy)

    def inject_once(*args, **kwargs):
        if starting():
            return assemble(*args, **kwargs)
        attempts.append(strategy._step_end_time())
        assemble(*args, **kwargs)
        if len(attempts) == 1:
            bad_field = sim.Force if mode == "global" else sim.PEEQ
            bad_field.fill(float("nan"))

    swap = strategy._swap_state
    accepted = []

    def archive():
        swap()
        accepted.append(_snapshot_state(strategy))

    monkeypatch.setattr(op, "assemble_residual", inject_once)
    monkeypatch.setattr(strategy, "_swap_state", archive)
    monkeypatch.setattr(strategy.output_manager, "should_write", lambda *_: False)
    strategy.execute()
    assert attempts == [_DT, expected_result.time, _DT]
    assert strategy.time == _DT
    assert len(accepted) == 2
    for name, value in expected.items():
        np.testing.assert_array_equal(accepted[0][name], value, err_msg=name)


@pytest.mark.parametrize("mode", ["global", "compact"])
def test_grouped_explicit_restart_replays_cutback_state_with_permuted_owners(
    tmp_path, monkeypatch, mode
):
    checkpoint_dir = tmp_path / "checkpoints"
    total = 3.5 * _DT
    first = _model(
        tmp_path / "first",
        total=total,
        cutback=True,
        mode=mode,
        restart={
            "checkpoint_frequency": 1,
            "checkpoint_directory": str(checkpoint_dir),
            "keep_last": 10,
        },
    )
    strategy = first.strategy
    operator = first.components.fe_operators["mechanical"]
    assemble = operator.assemble_residual
    attempts = []
    starting = _ignore_start_evaluation(strategy)

    def fail_second_attempt(*args, **kwargs):
        if starting():
            return assemble(*args, **kwargs)
        attempts.append(strategy._step_end_time())
        assemble(*args, **kwargs)
        if len(attempts) == 2:
            operator.explicit_failure_flags[-1][1].fill(1)

    with monkeypatch.context() as patch:
        patch.setattr(operator, "assemble_residual", fail_second_attempt)
        patch.setattr(strategy.output_manager, "should_write", lambda *_: False)
        first.run()

    resumed = _model(
        tmp_path / "resumed",
        first=101,
        total=total,
        cutback=True,
        permute=True,
        mode=mode,
        restart={"restart_from": str(checkpoint_dir), "restart_step": 1},
    )
    assert not np.array_equal(first.domain_manager.orig2perm, resumed.domain_manager.orig2perm)
    monkeypatch.setattr(resumed.strategy.output_manager, "should_write", lambda *_: False)
    resumed.run()

    assert attempts[:3] == pytest.approx([_DT, 2 * _DT, 1.5 * _DT])
    assert first.strategy.time == resumed.strategy.time == total
    for name in (
        "Displacement",
        "Velocity",
        "Acceleration",
        "Stress",
        "Strain",
        "PEEQ",
        "EPrate",
        "El_Temp",
    ):
        np.testing.assert_allclose(
            resumed.fields.to_original_numpy(name),
            first.fields.to_original_numpy(name),
            rtol=_RTOL,
            atol=_ATOL,
            err_msg=name,
        )


def test_warmed_grouped_explicit_reads_only_one_status_per_attempt(tmp_path, monkeypatch):
    sim = _model(tmp_path, total=3 * _DT, cutback=True)
    strategy = sim.strategy
    strategy.initialize()
    strategy._time = strategy._advance().time

    operator = sim.components.fe_operators["mechanical"]
    assemble = operator.assemble_residual
    attempts = []

    def inject_once(*args, **kwargs):
        attempts.append(strategy._step_end_time())
        assemble(*args, **kwargs)
        if len(attempts) == 1:
            operator.explicit_failure_flags[-1][1].fill(1)

    runtime = impl.get_runtime()
    trees_before = runtime.prog.get_snode_tree_size()
    read, write = ScalarField.__getitem__, ScalarField.__setitem__
    reads = []
    writes = []

    def observe_read(field, index):
        assert field is strategy._explicit_status
        reads.append(index)
        return read(field, index)

    def observe_write(field, index, value):
        assert field is sim.dt_field
        writes.append(index)
        return write(field, index, value)

    def reject_host_array_access(*args, **kwargs):
        pytest.fail("Grouped explicit trials must keep field arrays on the device")

    with monkeypatch.context() as patch:
        patch.setattr(operator, "assemble_residual", inject_once)
        patch.setattr(ScalarField, "__getitem__", observe_read)
        patch.setattr(ScalarField, "__setitem__", observe_write)
        patch.setattr(MatrixField, "__getitem__", reject_host_array_access)
        patch.setattr(MatrixField, "__setitem__", reject_host_array_access)
        patch.setattr(type(runtime), "sync", reject_host_array_access)
        for cls in (ScalarField, MatrixField):
            patch.setattr(cls, "to_numpy", reject_host_array_access)
            patch.setattr(cls, "from_numpy", reject_host_array_access)
        result = strategy._advance()

    assert attempts == pytest.approx([2 * _DT, 1.5 * _DT])
    assert reads == writes == [None, None]
    assert runtime.prog.get_snode_tree_size() == trees_before
    assert result.time == pytest.approx(1.5 * _DT)


def test_grouped_explicit_layouts_advance_the_same_original_gp_history(tmp_path):
    gp = np.arange(24, dtype=np.float64).reshape(3, 8)
    seeds = {"PEEQ": 1e-5 * gp, "El_Temp": _T0 + 0.2 * gp}
    state_names = ("Displacement", "Velocity", "Acceleration", "Stress", "Strain", *seeds)
    histories = {}
    for mode in ("global", "compact", "adaptive"):
        sim = _model(tmp_path / mode, mode=mode, permute=mode != "global", total=2 * _DT)
        strategy = sim.strategy
        strategy.initialize()
        for name, original in seeds.items():
            view = sim.fields.gp_view(name)
            native = original if view is None else view.from_original(original)
            sim.fields.get(name).from_numpy(native)

        history = []
        for _ in range(2):
            result = strategy._advance()
            assert result.converged
            strategy._time = result.time
            history.append({name: sim.fields.to_original_numpy(name) for name in state_names})
        assert strategy.time == 2 * _DT
        histories[mode] = history

    for mode in ("compact", "adaptive"):
        for observed, expected in zip(histories[mode], histories["global"], strict=True):
            for name in state_names:
                np.testing.assert_allclose(
                    observed[name], expected[name], rtol=_RTOL, atol=_ATOL, err_msg=name
                )
