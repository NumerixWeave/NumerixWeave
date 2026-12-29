"""Exercise owned classical Aravas GTN through the explicit manager."""

import hashlib
import json
import re
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import taichi as ti
import yaml
from _helpers.explicit_start import armed_after_start
from _helpers.gtn_aravas_reference import reference as _reference
from _helpers.gtn_aravas_reference import seed as _seed
from _helpers.tiny_hex8_mesh import hex8_box

from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator
from tifem.Sim_managers.strategies.base import CutbackBudgetExhausted
from tifem.Sim_managers.unified_manager import UnifiedSimManager

pytestmark = [
    pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test"),
    pytest.mark.no_cfg_optimization,
]

_OWNERS = (7, 101, 7)
_THIRD = 205
_DT, _AXIAL, _E, _NU = 0.01, 0.01, 2e5, 0.3
_TRACTION = 12.0
_FREE_AXIAL_TRACTION = 300.0
# Local-return tolerances of the free-axial test: the exact reference resolves each plastic
# onset step to round-off, so the laws' own residual (1e-6) and increment (1e-10) stops would
# dominate the first, small plastic increment of an element and the nodal accelerations it
# drives. Set on the law objects before the kernels compile; library defaults are untouched.
_TIGHT_TOL_RES, _TIGHT_TOL_INC = 1e-12, 1e-15
_RTOL, _ATOL = 2e-6, 1e-12
_GT_STATE = (
    "VolFrc",
    "Fstar",
    "Hydro",
    "SNUMX",
    "IsNuc",
    "Frac",
    "is_vanished",
    "ramp_counter",
    "Force_snapshot",
)


def _card(owner, density, f0, fc, ff, q1, q2):
    return {
        "id": owner,
        "regions": [owner],
        "type": "PowerLawModel",
        "Elastic": {"E": _E, "nu": _NU, "rho": density},
        "Plastic": {
            "sigma0": 300.0,
            "eps0": 0.2,
            "n": 1.0,
            "edot0": 1.0,
            "m": 0.0,
            "k": 0.0,
            "T_melt": 1793.0,
        },
        "Thermal": {"specific_heat": 0.5, "QT_factor": 0.9},
        "GTN": {
            "q1": q1,
            "q2": q2,
            "fc": fc,
            "ff": ff,
            "initial_void_fraction": f0,
            "f_N": 0.0,
            "update_flag": "implicit",
        },
    }


def _build(
    directory,
    *,
    reverse=False,
    permute=False,
    adaptive=False,
    cutback=False,
    dt=_DT,
    restart=None,
    deletion=False,
    axial_rate=_AXIAL / _DT,
    update_flag="implicit",
    single=False,
    with_load=True,
    total=3 * _DT,
    ramp_end=3 * _DT,
    adaptive_time=False,
    free_axial=False,
    hard_elastic=None,
    plastic=None,
    gtn=None,
    same=False,
    owner_plastic=None,
    single_owner=7,
    owner_gtn=None,
    uniform=False,
    owners=_OWNERS,
    elastic_owner=None,
    allocation=None,
):
    directory.mkdir(parents=True, exist_ok=True)
    mesh = hex8_box((1, 1, 3), (1.0, 1.0, 3.0), {"bottom": "z-", "top": "z+"})
    xyz, conn = mesh.XYZnp, mesh.get_connectivity_per_type()[0]
    path = directory / "column.inp"
    lines = ["*NODE"]
    lines.extend(f"{node}, {x}, {y}, {z}" for node, (x, y, z) in enumerate(xyz, 1))
    lines.append("*ELEMENT, TYPE=C3D8")
    for eid, nodes in enumerate(conn, 1):
        lines.append(", ".join(map(str, (eid, *(nodes + 1)))))
    if single:
        lines.extend(("*ELSET, ELSET=7", "1, 2, 3"))
    else:
        for owner in sorted(set(owners)):
            members = np.flatnonzero(np.asarray(owners) == owner) + 1
            lines.extend((f"*ELSET, ELSET={owner}", ", ".join(map(str, members))))
    lines.extend(("*NSET, NSET=all", ", ".join(map(str, range(1, mesh.Nnodes + 1)))))
    bcs = [{"field": "displacement", "region": "all", "components": ["x", "y"], "value": 0.0}]
    for level in range(4):
        nodes = np.flatnonzero(xyz[:, 2] == level) + 1
        lines.extend((f"*NSET, NSET=z{level}", ", ".join(map(str, nodes))))
        if free_axial and level != 0:
            continue
        bcs.append(
            {
                "field": "displacement",
                "region": f"z{level}",
                "components": ["z"],
                "value": {
                    "type": "ramp",
                    "start": 0.0,
                    "end": level * ramp_end * axial_rate,
                    "t_start": 0.0,
                    "t_end": ramp_end,
                },
            }
        )
    path.write_text("\n".join(lines) + "\n")
    cards = [
        _card(7, 7800.0, 0.01, 0.12, 0.25, 1.5, 1.0),
        _card(101, 8300.0, 0.2 if deletion else 0.04, 0.10, 0.21, 1.25, 1.2),
    ]
    cards[1]["GTN"]["update_flag"] = update_flag
    if _THIRD in owners or (single and single_owner == _THIRD):
        # A third card unlike both others in density, elasticity, hardening and every GTN
        # parameter.
        third = _card(_THIRD, 2700.0, 0.02, 0.09, 0.3, 1.8, 0.8)
        third["Elastic"].update(E=1.4e5, nu=0.33)
        cards.append(third)
    if uniform:
        # Both owners start from card 7, so only the per-owner overrides below differ.
        cards[1] = deepcopy(cards[0])
        cards[1].update(id=101, regions=[101])
    for card in cards:
        card["Plastic"].update(plastic or {})
        card["Plastic"].update((owner_plastic or {}).get(card["id"], {}))
        card["GTN"].update(gtn or {})
        card["GTN"].update(deepcopy((owner_gtn or {}).get(card["id"], {})))
    if hard_elastic is not None:
        cards[1]["Elastic"].update(hard_elastic)
    if same:
        # Identical cards share one parameter row, so the copy differs in E by 1e-12 relative.
        cards[1] = deepcopy(cards[0])
        cards[1].update(id=101, regions=[101])
        cards[1]["Elastic"]["E"] *= 1 + 1e-12
    if elastic_owner is not None:
        # Card 7 becomes an undamaged Elastic card; the GTN card keeps its parameters.
        cards[0] = deepcopy(elastic_owner)
    if single:
        # One card owns all three elements; ``single_owner`` picks whose parameters it has.
        chosen = next(card for card in cards if card["id"] == single_owner)
        cards = [{**chosen, "id": 7, "regions": [7]}]
    if reverse:
        cards.reverse()
    traction_region, traction = ("z3", _FREE_AXIAL_TRACTION) if free_axial else ("z1", _TRACTION)
    raw = {
        "name": "grouped_classical_aravas_gtn",
        "mesh": {"file": str(path), "element_type": "hex8", "integration": "full"},
        "physics": {
            "mechanics": {"analysis_type": "explicit_dynamic", "formulation": "total_lagrangian"},
            "damage": {"enabled": True, "model": "gtn", "ramp_window": 4},
        },
        "materials": cards,
        "boundary_conditions": {
            "dirichlet": bcs,
            "loads": (
                [{"type": "traction", "region": traction_region, "value": [0.0, 0.0, traction]}]
                if with_load
                else []
            ),
        },
        "solver": {
            "time": {
                "total": total,
                "dt": dt,
                "adaptive": adaptive_time,
                "cutback": {"enabled": cutback, "max_cuts": 1},
            },
            "mechanical": {"type": "explicit_central_diff"},
        },
        "optimization": {
            "field_allocation": allocation or ("adaptive" if adaptive else "global"),
            "enable_permutation": permute,
            "enable_morton_sort": False,
        },
        "output": {
            "directory": str(directory / "out"),
            "format": "npz",
            "fields": ["stress", "peeq", "triaxiality"],
        },
    }
    if restart is not None:
        raw["restart"] = restart
    config_path = directory / "column.yaml"
    config_path.write_text(yaml.safe_dump(raw))
    manager = UnifiedSimManager(config_path=config_path)
    normalized = manager.config.model_dump_json(indent=2)
    assert manager.config.model_validate_json(normalized).model_dump_json(indent=2) == normalized
    (directory / "normalized_config.json").write_text(normalized + "\n")
    return manager, xyz, conn


def _compare(actual, expected, scale=1.0):
    np.testing.assert_allclose(
        np.asarray(actual) / scale, np.asarray(expected) / scale, rtol=_RTOL, atol=_ATOL
    )


def _step(manager):
    result = manager.strategy._advance()
    assert result.converged
    manager.strategy._time = result.time
    manager.strategy._step_count = result.step
    manager.strategy._check_steps()
    return result


def _state(manager):
    return {
        name: field.to_numpy()
        for name, field in manager.strategy._grouped_step_snapshot._registry.fields.items()
    }


def _assembled_force(xyz, conn, stress, axial, *, traction_plane=1, traction=_TRACTION):
    nodal_force = np.zeros_like(xyz)
    stretches = 1 + np.broadcast_to(axial, (len(conn),))
    for element, nodes in enumerate(conn):
        corners = np.sign(xyz[nodes] - xyz[nodes].mean(axis=0))
        first_piola = np.array(stress[element][:3]) * [stretches[element], stretches[element], 1.0]
        nodal_force[nodes] += corners * first_piola / 4.0
    nodal_force[xyz[:, 2] == traction_plane, 2] -= traction
    return nodal_force


def _assert_step(manager, xyz, conn, cards, previous, old_axial, axial, dt):
    expected = [
        _reference(cards[owner], old, old_axial, axial, dt)
        for owner, old in zip(_OWNERS, previous, strict=True)
    ]
    for name in expected[0]:
        if name == "q":
            continue
        values = manager.fields.to_original_numpy(name)
        prediction = np.array([point[name] for point in expected])[:, None]
        scale = _E if name in ("Stress", "SNUMX", "Hydro") else 1.0
        if name == "El_Temp":
            values = values - 293.15
            prediction = prediction - 293.15
        _compare(values, np.broadcast_to(prediction, values.shape), scale)
    _compare(
        manager.Force.to_numpy(),
        _assembled_force(xyz, conn, [s["Stress"] for s in expected], axial),
        _E,
    )
    output = manager.strategy._get_output_fields()
    for name in ("VolFrc", "Fstar", "Hydro", "PEEQ"):
        np.testing.assert_array_equal(output[name.lower()], manager.fields.to_original_numpy(name))
    triaxiality = np.asarray([s["Hydro"] / s["q"] for s in expected])[:, None]
    _compare(output["triaxiality"], np.broadcast_to(triaxiality, output["triaxiality"].shape))
    return expected


@pytest.mark.parametrize("reverse", [False, True], ids=["original_order", "reversed_permuted"])
def test_grouped_explicit_gtn_matches_independent_aravas_and_tl_force(tmp_path, reverse):
    manager, xyz, conn = _build(tmp_path, reverse=reverse, permute=reverse, adaptive=reverse)
    cards = {card.id: card for card in manager.config.materials}
    assert [
        manager.config.materials[index].id for index in manager.domain_manager.mat_id_orig
    ] == list(_OWNERS)
    assert manager.fields.metadata.mode == "global"
    expected = [_seed(cards[owner]) for owner in _OWNERS]
    np.testing.assert_array_equal(
        manager.VolFrc.to_numpy(), np.repeat([[s["VolFrc"]] for s in expected], 8, axis=1)
    )
    operator = manager.components.fe_operators["mechanical"]
    for sub in operator.group_operators:
        law = sub.integrator._constit
        assert law._n_gtn_elements == 1
        assert (
            law
            is manager._materials[
                manager.config.materials[
                    manager.domain_manager.mat_id_orig[sub.integrator._group_elem_host[0]]
                ].id
            ]
        )
    strategy = manager.strategy
    strategy.initialize()
    mass = np.zeros(len(xyz))
    np.add.at(mass, conn.ravel(), np.repeat([cards[owner].Elastic.rho / 8 for owner in _OWNERS], 8))
    _compare(manager.Mass.to_numpy(), mass)
    wave_speed = np.sqrt(_E * (1 - _NU) / ((1 + _NU) * (1 - 2 * _NU) * 7800.0))
    assert strategy._compute_cfl_dt() == pytest.approx(
        manager.config.solver.time.cfl_factor / wave_speed, rel=1e-10
    )
    for step in range(1, 4):
        result = _step(manager)
        assert result.time == pytest.approx(step * _DT)
        expected = _assert_step(
            manager, xyz, conn, cards, expected, (step - 1) * _AXIAL, step * _AXIAL, result.dt
        )
    assert np.max(manager.Frac.to_numpy()) == 0


_GT_HISTORY = ("Displacement", "Stress", "PEEQ", "VolFrc", "Fstar", "Hydro", "SNUMX", "El_Temp")


def test_identical_grouped_gtn_cards_with_hardening_match_one_card(tmp_path):
    options = {"plastic": {"n": 0.3, "m": 0.02, "k": 0.5}}
    runs = {}
    for label, extra in (("single", {"single": True}), ("grouped", {"same": True})):
        manager, _, _ = _build(tmp_path / label, **options, **extra)
        grouped = isinstance(
            manager.components.fe_operators["mechanical"], GroupedMechanicalOperator
        )
        assert grouped == (label == "grouped")
        manager.strategy.initialize()
        for _ in range(3):
            _step(manager)
        runs[label] = {name: manager.fields.to_original_numpy(name) for name in _GT_HISTORY}
    single, grouped = runs["single"], runs["grouped"]
    assert np.max(single["PEEQ"]) > 0.0
    for name, value in single.items():
        scale = max(np.abs(value).max(), 1e-30)
        np.testing.assert_allclose(
            grouped[name] / scale, value / scale, rtol=1e-9, atol=1e-11, err_msg=name
        )


_OWNER_PLASTIC = {
    7: {"n": 0.3, "m": 0.02, "k": 0.5, "edot0": 1.0},
    101: {"sigma0": 360.0, "eps0": 0.1, "n": 0.5, "m": 0.05, "k": 0.2, "edot0": 1e-2},
    _THIRD: {"sigma0": 220.0, "eps0": 0.15, "n": 0.4, "m": 0.03, "k": 0.3, "edot0": 0.1},
}
_GT_OWNER_STATE = ("Stress", "PEEQ", "VolFrc", "Fstar", "Hydro", "SNUMX", "El_Temp")


@pytest.mark.parametrize(
    ("owners", "reverse"),
    [((_THIRD, 7, 101), False), ((_THIRD, 7, 101), True)],
    ids=["three_cards", "three_cards_reversed"],
)
def test_grouped_gtn_elements_match_their_owner_card(tmp_path, owners, reverse):
    """Each element of clearly different GTN cards matches the one-card run of its owner.

    Every node is prescribed, so an element's state depends only on its own card. The cards
    differ in elastic moduli, hardening, rate and thermal exponents and in all GTN
    parameters, so a swapped or shared owner parameter moves the state far outside the
    tolerance: every pair of owners' one-card runs differs by more than 1e-3 of the scale.
    """
    options = {
        "owner_plastic": _OWNER_PLASTIC,
        "hard_elastic": {"E": 2.6e5, "nu": 0.27},
        "owners": owners,
    }
    cards = sorted(set(owners))
    runs = {}
    for label, extra in (
        ("grouped", {"reverse": reverse}),
        *((f"single_{owner}", {"single": True, "single_owner": owner}) for owner in cards),
    ):
        manager, _, _ = _build(tmp_path / label, **options, **extra)
        grouped = isinstance(
            manager.components.fe_operators["mechanical"], GroupedMechanicalOperator
        )
        assert grouped == (label == "grouped")
        if grouped:
            operator = manager.components.fe_operators["mechanical"]
            assert len(operator.group_operators) == len(cards)
            ownership = [
                manager.config.materials[index].id for index in manager.domain_manager.mat_id_orig
            ]
            assert ownership == list(owners)
            assert [card.id for card in manager.config.materials] == (
                cards[::-1] if reverse else cards
            )
        manager.strategy.initialize()
        for _ in range(3):
            _step(manager)
        runs[label] = {name: manager.fields.to_original_numpy(name) for name in _GT_OWNER_STATE}
        runs[label]["El_Temp"] = runs[label]["El_Temp"] - 293.15
    singles = {owner: runs[f"single_{owner}"] for owner in cards}
    for name in _GT_OWNER_STATE:
        scale = max(max(np.abs(single[name]).max() for single in singles.values()), 1e-30)
        for index, first in enumerate(cards):
            for second in cards[index + 1 :]:
                gap = np.abs(singles[first][name] - singles[second][name]).max()
                assert gap > 1e-3 * scale, (name, first, second)
        expected = np.stack([singles[owner][name][e] for e, owner in enumerate(owners)])
        np.testing.assert_allclose(
            runs["grouped"][name] / scale, expected / scale, rtol=0, atol=1e-9, err_msg=name
        )
    assert np.all(runs["grouped"]["PEEQ"] > 0)


def _check_exact_state(observed, expected, *, exclude=()):
    assert observed.keys() == expected.keys()
    for name, value in expected.items():
        if name not in exclude:
            np.testing.assert_array_equal(observed[name], value, err_msg=name)


def _check_same_state(observed, expected, ulps=8):
    """Two separately built runs end in one state: bitwise on arm64, else ``ulps`` ulps per field.

    Unlike a rollback (one run restoring its own snapshot, checked exactly), the runs compile
    different kernels, and off arm64 the LLVM x64 and NVPTX backends contract and round them
    differently (lesson L504). Each float field gets ``ulps`` ulps of its own largest magnitude,
    which also covers entries that cancel to zero on one run only (Stress shear components);
    Linux x64 missed Stress by one ulp of max|Stress|. Integer fields stay exact everywhere.
    """
    if ti.lang.impl.current_cfg().arch == ti.arm64:
        _check_exact_state(observed, expected)
        return
    assert observed.keys() == expected.keys()
    for name, value in expected.items():
        value = np.asarray(value)
        if not np.issubdtype(value.dtype, np.floating) or value.size == 0:
            np.testing.assert_array_equal(observed[name], value, err_msg=name)
            continue
        assert np.shape(observed[name]) == value.shape, name
        tol = ulps * np.spacing(float(np.max(np.abs(value))))
        diff = float(np.max(np.abs(np.asarray(observed[name]) - value)))
        assert diff <= tol, f"{name}: runs differ by {diff:.3e}, budget {tol:.3e}"


def _find_law(manager, material_id):
    return next(
        sub.integrator._constit
        for sub in manager.components.fe_operators["mechanical"].group_operators
        if getattr(sub.integrator, "_constit", None) is manager._materials[material_id]
    )


@pytest.mark.parametrize(
    "owner_gtn", [None, "stress"], ids=["no_stress_nucleation", "stress_nucleation"]
)
@pytest.mark.bit_identity
def test_second_gtn_group_exhaustion_retries_and_rolls_back(tmp_path, monkeypatch, owner_gtn):
    # With stress nucleation the running maximum SNUMX is a law input, so a retry that kept
    # the rejected trial's maximum would change the accepted step.
    owner_gtn = _OWNER_STRESS_NUCLEATION if owner_gtn == "stress" else None
    manager, _, _ = _build(tmp_path / "retry", cutback=True, owner_gtn=owner_gtn)
    baseline, _, _ = _build(tmp_path / "baseline", dt=_DT / 2, owner_gtn=owner_gtn)
    strategy = manager.strategy

    # Exhaust the second owner's actual local return at the nominal step only.
    law = _find_law(manager, 101)
    actual_update = law.Stress_Update_substepped_elem
    armed = armed_after_start(strategy)

    @ti.func
    def limit_update(inp: ti.template(), element, max_substeps, cut_factor):
        if inp.dt > 0.75 * _DT and armed[None] == 1:
            inp.max_iter = -1
        return actual_update(inp, element, max_substeps, cut_factor)

    monkeypatch.setattr(law, "Stress_Update_substepped_elem", limit_update)
    strategy.initialize()
    baseline.strategy.initialize()
    before = _state(manager)
    assert set(_GT_STATE) <= before.keys()
    run = strategy._advance_explicit_trial
    observe = strategy._observe_explicit_status
    attempts, outcomes = [], []

    def attempted():
        attempts.append(strategy.dt)
        _check_exact_state(_state(manager), before, exclude=("dt_field",))
        return run()

    def observed():
        outcome = observe()
        outcomes.append(outcome)
        return outcome

    monkeypatch.setattr(strategy, "_advance_explicit_trial", attempted)
    monkeypatch.setattr(strategy, "_observe_explicit_status", observed)
    result = _step(manager)
    assert attempts == [_DT, _DT / 2]
    assert outcomes[0] is not None and "material ID 101" in outcomes[0]
    assert outcomes[1] is None
    assert result.time == result.dt == _DT / 2
    assert _step(baseline).time == result.time
    _check_same_state(_state(manager), _state(baseline))


def test_gtn_local_substeps_can_recover_with_sticky_library_flag(tmp_path, monkeypatch):
    manager, _, _ = _build(tmp_path)
    strategy = manager.strategy
    law = _find_law(manager, 101)
    actual_dispatch = law._stress_update_dispatch
    actual_substepped = law.Stress_Update_substepped_elem
    recovered = ti.field(ti.i32, shape=())
    armed = armed_after_start(strategy)

    @ti.func
    def limit_coarse(inp: ti.template(), parameters: ti.template()):
        if inp.dt > 0.75 * _DT and armed[None] == 1:
            inp.max_iter = -1
        return actual_dispatch(inp, parameters)

    @ti.func
    def record_substeps(inp: ti.template(), element, max_substeps, cut_factor):
        result, used = actual_substepped(inp, element, max_substeps, cut_factor)
        if result.converged == 1 and used > 1 and armed[None] == 1:
            ti.atomic_add(recovered[None], 1)
        return result, used

    monkeypatch.setattr(law, "_stress_update_dispatch", limit_coarse)
    monkeypatch.setattr(law, "Stress_Update_substepped_elem", record_substeps)
    strategy.initialize()
    assert _step(manager).time == _DT
    assert recovered[None] == 8
    assert law.simulation_failed_flag[None] == 1
    assert np.all(manager.PEEQ.to_numpy()[1] > 0)


def test_gtn_physical_latch_and_restart_preserve_force_ramp(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    config = {"checkpoint_frequency": 1, "checkpoint_directory": str(checkpoint)}
    manager, xyz, conn = _build(tmp_path / "source", restart=config, deletion=True)
    strategy = manager.strategy
    strategy.initialize()
    _step(manager)

    # Owner 101 begins in the physical freeze band. Its stress on the
    # transition step is elastic; the force snapshot then ramps from it.
    np.testing.assert_array_equal(manager.Frac.to_numpy(), [0, 8, 0])
    np.testing.assert_array_equal(manager.is_vanished.to_numpy()[:, 0], [0, 2, 0])
    np.testing.assert_array_equal(manager.ramp_counter.to_numpy()[:, 0], [0.0, 3.0, 0.0])
    np.testing.assert_array_equal(manager.PEEQ.to_numpy()[1], 0.0)
    assert manager.VolFrc.to_numpy()[1, 0] == 0.2
    mass = manager.Mass.to_numpy()
    stress = manager.Stress.to_numpy()[:, 0]
    ramped_stress = stress.copy()
    ramped_stress[1] *= 0.75
    _compare(manager.Force.to_numpy(), _assembled_force(xyz, conn, ramped_stress, _AXIAL), _E)
    first_ramp = manager.Force_snapshot.to_numpy()
    assert np.any(first_ramp[1] != 0.0)
    first_state = _state(manager)
    strategy._checkpoint_save(1)
    saved = checkpoint / "step_00000001"
    with np.load(saved / "fields.npz", allow_pickle=False) as archive:
        assert set(_GT_STATE) <= set(archive.files)

    target, _, _ = _build(
        tmp_path / "restarted",
        reverse=True,
        permute=True,
        adaptive=True,
        restart={"restart_from": str(checkpoint)},
        deletion=True,
    )
    target.strategy.initialize()
    assert target.domain_manager.perm2orig.tolist() == [0, 2, 1]
    assert target.strategy._checkpoint_load() == (1, _DT, _DT)
    restored = _state(target)
    for name in (*_GT_STATE, "Stress", "Stress0", "PEEQ", "El_Temp", "Displacement", "Velocity"):
        np.testing.assert_array_equal(restored[name], first_state[name], err_msg=name)
    target.strategy._time, target.strategy._step_count = _DT, 1
    target.strategy.dt = _DT
    assert _step(target).time == _step(manager).time == 2 * _DT
    for name in (
        *_GT_STATE,
        "Stress",
        "Stress0",
        "PEEQ",
        "El_Temp",
        "Displacement",
        "Velocity",
        "Force",
    ):
        np.testing.assert_array_equal(_state(target)[name], _state(manager)[name], err_msg=name)
    np.testing.assert_array_equal(manager.Mass.to_numpy(), mass)
    np.testing.assert_array_equal(manager.ramp_counter.to_numpy()[1], 2.0)
    np.testing.assert_array_equal(manager.VolFrc.to_numpy()[1], 0.21)
    _compare(manager.Force_snapshot.to_numpy()[1], first_ramp[1] * (2 / 3), _E)

    # A missing force snapshot would change the very next accepted step.
    archive_path = saved / "fields.npz"
    with np.load(archive_path, allow_pickle=False) as archive:
        reduced = {name: archive[name] for name in archive.files if name != "Force_snapshot"}
    np.savez(archive_path, **reduced)
    metadata_path = saved / "metadata.json"
    metadata = json.loads(metadata_path.read_bytes())
    metadata["field_names"] = sorted(reduced)
    metadata["n_fields"] = len(reduced)
    metadata_path.write_text(json.dumps(metadata))
    before_rejection = _state(target)
    with pytest.raises(ValueError, match="required fields"):
        target.strategy._checkpoint_load()
    _check_exact_state(_state(target), before_rejection)


def test_grouped_gtn_budget_exhaustion_preserves_the_accepted_state(tmp_path, monkeypatch):
    manager, _, _ = _build(tmp_path, cutback=True)
    strategy = manager.strategy
    law = _find_law(manager, 101)
    actual_update = law.Stress_Update_substepped_elem
    armed = armed_after_start(strategy)

    @ti.func
    def exhaust(inp: ti.template(), element, max_substeps, cut_factor):
        if armed[None] == 1:
            inp.max_iter = -1
        return actual_update(inp, element, max_substeps, cut_factor)

    monkeypatch.setattr(law, "Stress_Update_substepped_elem", exhaust)
    strategy.initialize()
    before = _state(manager)
    with pytest.raises(CutbackBudgetExhausted, match="material ID 101"):
        strategy._advance()
    assert strategy._time == 0.0 and strategy.dt == _DT
    _check_exact_state(_state(manager), before)


def test_grouped_gtn_start_failure_raises_and_restores_the_state(tmp_path, monkeypatch):
    """A return map that fails in the start-acceleration evaluation at t = 0 stops the run.

    The start state is stretched beyond yield, so the start evaluation runs the exhausted return
    map. The step would report the failed material group; the start reads the same status
    before its guard restores the state, so the error names the owner and every field is as
    before. Only the bottom face is prescribed along z: the start evaluation puts ``U(0) = 0``
    on displacement-prescribed nodes, so the stretch must be on free ones.
    """
    manager, _, _ = _build(tmp_path, cutback=True, free_axial=True)
    strategy = manager.strategy
    law = _find_law(manager, 101)
    actual_update = law.Stress_Update_substepped_elem

    @ti.func
    def exhaust(inp: ti.template(), element, max_substeps, cut_factor):
        inp.max_iter = -1
        return actual_update(inp, element, max_substeps, cut_factor)

    monkeypatch.setattr(law, "Stress_Update_substepped_elem", exhaust)
    # An unstressed start is elastic and never reaches the local iterations: stretch the start
    # state far beyond yield so the start evaluation runs the (exhausted) return map.
    u = manager.Displacement.to_numpy()
    u[:, 2] = 0.05 * manager.position.to_numpy()[:, 2]
    manager.Displacement.from_numpy(u)
    snapshots = []
    start = strategy._start_acceleration

    def observed_start():
        snapshots.append(_state(manager))
        start()

    monkeypatch.setattr(strategy, "_start_acceleration", observed_start)
    with pytest.raises(
        RuntimeError,
        match=r"start-acceleration evaluation at t = 0 failed \(.*material ID 101",
    ):
        strategy.initialize()
    assert len(snapshots) == 1
    _check_exact_state(_state(manager), snapshots[0])


def _single_gtn(directory, **options):
    """A run with one GTN card (three elements), and its law."""
    manager, _, _ = _build(directory, single=True, **options)
    operator = manager.components.fe_operators["mechanical"]
    assert not isinstance(operator, GroupedMechanicalOperator)
    return manager, operator.integrator._constit


def test_one_card_run_stops_at_a_return_no_sub_step_recovers(tmp_path, monkeypatch):
    """The error names the point and the reason; the point would otherwise keep its old stress."""
    manager, law = _single_gtn(tmp_path)
    strategy = manager.strategy
    actual_update = law.Stress_Update_substepped_elem
    armed = armed_after_start(strategy)

    @ti.func
    def exhaust(inp: ti.template(), element, max_substeps, cut_factor):
        if armed[None] == 1 and element == 1:
            inp.max_iter = -1
        return actual_update(inp, element, max_substeps, cut_factor)

    monkeypatch.setattr(law, "Stress_Update_substepped_elem", exhaust)
    strategy.initialize()
    with pytest.raises(
        RuntimeError,
        match=r"Explicit step at t=0\.01.*element 1 \(0-based.*Gauss point 7.*did not converge",
    ):
        _step(manager)


def test_the_host_reads_the_failed_returns_of_several_steps_at_once(tmp_path, monkeypatch):
    """A read in every step would leave the device idle. The error names the step that failed, and
    the flags are clear afterwards."""
    manager, law = _single_gtn(tmp_path, total=40 * _DT, ramp_end=40 * _DT)
    strategy = manager.strategy
    actual_update = law.Stress_Update_substepped_elem
    armed = ti.field(ti.i32, shape=())

    @ti.func
    def exhaust(inp: ti.template(), element, max_substeps, cut_factor):
        if armed[None] == 1 and element == 1:
            inp.max_iter = -1
        return actual_update(inp, element, max_substeps, cut_factor)

    monkeypatch.setattr(law, "Stress_Update_substepped_elem", exhaust)
    strategy.initialize()
    integrator = manager.components.fe_operators["mechanical"].integrator
    read = integrator.read_failed_return
    reads = []
    monkeypatch.setattr(integrator, "read_failed_return", lambda: reads.append(1) or read())
    for number, fails in ((1, 0), (2, 1), (3, 0)):
        armed[None] = fails
        strategy._step_count = number
        strategy._time = strategy._advance().time
    assert not reads
    with pytest.raises(
        RuntimeError,
        match=r"Explicit step at t=0\.02,.*element 1 .*\(found after the step to t=0\.03\)",
    ):
        strategy._check_steps()
    assert len(reads) == 1
    strategy._check_steps()
    assert len(reads) == 1 and not integrator.explicit_return_flags().to_numpy().any()

    # The kernel that measures the deformed mesh reduces the flags too, so a time-step refresh
    # without a failure has no read of its own.
    strategy._step_count = 9
    strategy._time = strategy._advance().time
    strategy._step_count = 10
    strategy._time = strategy._advance().time
    assert len(reads) == 1
    armed[None] = 1
    strategy._step_count = 19
    strategy._time = strategy._advance().time
    strategy._step_count = 20
    with pytest.raises(RuntimeError, match=r"Explicit step at t=.*element 1 "):
        strategy._advance()
    assert len(reads) == 2


def test_no_state_after_a_failed_return_is_written(tmp_path, monkeypatch):
    manager, law = _single_gtn(tmp_path)
    strategy = manager.strategy
    actual_update = law.Stress_Update_substepped_elem
    armed = armed_after_start(strategy)

    @ti.func
    def exhaust(inp: ti.template(), element, max_substeps, cut_factor):
        if armed[None] == 1:
            inp.max_iter = -1
        return actual_update(inp, element, max_substeps, cut_factor)

    monkeypatch.setattr(law, "Stress_Update_substepped_elem", exhaust)
    written = []
    monkeypatch.setattr(strategy._output_mgr, "write_step", lambda *args, **_: written.append(args))
    with pytest.raises(RuntimeError, match=r"Explicit step at t=0\.01, .*local GTN return failed"):
        manager.run()
    assert not written


def test_a_failed_return_stops_the_run_at_any_point_number(tmp_path):
    """The flag holds the point number in an i32. A number too large for it is not named, but the
    flag is still positive, so the run stops."""
    manager, _law = _single_gtn(tmp_path)
    integrator = manager.components.fe_operators["mechanical"].integrator

    @ti.kernel
    def fail(element: ti.i32, point: ti.i32):
        integrator._record_failed_return(element, point, 1, 0)

    for element, words in ((123, "element 123 .*Gauss point 5,"), (2**31 - 1, "or a later one")):
        fail(element, 5)
        assert integrator.explicit_return_flags()[0] > 0
        integrator._unread_updates = 1
        update, report = integrator.read_failed_return()
        assert update == 0
        assert re.search(words, report) and "no strength (at melt)" in report


def test_the_run_reports_the_returns_that_the_search_solved(tmp_path, caplog):
    """A yield stress of 1 MPa is small enough for the law to have the search. A stretch of 1 % in
    one step is more than Newton can do from there."""
    manager, law = _single_gtn(tmp_path, plastic={"sigma0": 1.0, "eps0": 1.0, "n": 0.1})
    assert law._has_equilibrium_search
    with caplog.at_level("INFO"):
        manager.run()
    searched, jumped = manager.components.fe_operators[
        "mechanical"
    ].integrator.return_search_counts()
    assert searched > 0 and jumped == 0
    assert f"a search found the state of {searched} local return(s)" in caplog.text


def test_one_card_run_stops_where_the_matrix_has_no_strength(tmp_path):
    """Above the melting temperature no sub-step has a yield surface to return to."""
    manager, _law = _single_gtn(tmp_path, plastic={"k": 1.0})
    manager.strategy.initialize()
    manager.El_Temp.fill(1800.0)
    with pytest.raises(RuntimeError, match=r"local GTN return failed.*no strength \(at melt\)"):
        _step(manager)


def test_one_card_run_reports_a_failed_return_at_the_start(tmp_path, monkeypatch):
    """The start evaluation reads the same flag, here on a start state stretched beyond yield."""
    manager, law = _single_gtn(tmp_path, free_axial=True)
    actual_update = law.Stress_Update_substepped_elem

    @ti.func
    def exhaust(inp: ti.template(), element, max_substeps, cut_factor):
        inp.max_iter = -1
        return actual_update(inp, element, max_substeps, cut_factor)

    monkeypatch.setattr(law, "Stress_Update_substepped_elem", exhaust)
    u = manager.Displacement.to_numpy()
    u[:, 2] = 0.05 * manager.position.to_numpy()[:, 2]
    manager.Displacement.from_numpy(u)
    with pytest.raises(
        RuntimeError,
        match=r"start-acceleration evaluation at t = 0 failed \(the local GTN return failed",
    ):
        manager.strategy.initialize()


@pytest.mark.parametrize("update_flag", ["implicit", "rate_tangent"])
def test_one_card_run_goes_on_after_sub_steps_recover(tmp_path, monkeypatch, update_flag):
    """An attempt that fails sets the flags of the law; the run reads the terminal status."""
    manager, law = _single_gtn(tmp_path, single_owner=101, update_flag=update_flag)
    strategy = manager.strategy
    actual_dispatch = law._stress_update_dispatch
    armed = armed_after_start(strategy)

    @ti.func
    def reject_coarse(inp: ti.template(), parameters: ti.template()):
        out = actual_dispatch(inp, parameters)
        if inp.dt > 0.75 * _DT and armed[None] == 1:
            ti.atomic_max(law.simulation_failed_flag[None], 1)
            ti.atomic_max(law.rate_tangent_nonconv_flag[None], 1)
            out.converged = 0
        return out

    monkeypatch.setattr(law, "_stress_update_dispatch", reject_coarse)
    strategy.initialize()
    assert _step(manager).time == _DT
    assert law.rate_tangent_nonconv_flag[None] == 1
    assert np.all(manager.PEEQ.to_numpy() > 0)


def test_one_card_run_goes_on_with_coalesced_points(tmp_path):
    """A point that starts coalesced is frozen, then vanishes; neither is a failed return."""
    manager, law = _single_gtn(tmp_path, single_owner=101, deletion=True)
    manager.strategy.initialize()
    for step in range(1, 4):
        assert _step(manager).step == step
    assert law.simulation_failed_flag[None] == 1
    np.testing.assert_array_equal(manager.Frac.to_numpy(), 8)
    np.testing.assert_array_equal(manager.is_vanished.to_numpy(), 2)


@pytest.mark.parametrize("grouped", [False, True], ids=["one_card", "grouped"])
def test_a_deleted_point_at_melt_does_not_stop_the_run(tmp_path, grouped):
    """Four of eight failed points delete an element, and with it four points that still carry load.

    One of these reaches the melting temperature, where the law has no state to return. The run
    goes on: the point keeps its history and its force goes to zero over the ramp. A live point
    without strength still stops it.
    """
    manager, _, _ = _build(tmp_path, single=not grouped, plastic={"k": 1.0})
    porosity = manager.VolFrc.to_numpy()
    failed = np.arange(8) < 4
    porosity[1, failed] = 0.95 * (0.21 if grouped else 0.25)
    manager.VolFrc.from_numpy(porosity)
    manager.strategy.initialize()
    _step(manager)
    np.testing.assert_array_equal(manager.Frac.to_numpy(), [0, 4, 0])
    np.testing.assert_array_equal(manager.is_vanished.to_numpy()[1], 2)
    temperature = manager.El_Temp.to_numpy()
    temperature[1, 7] = 1800.0
    manager.El_Temp.from_numpy(temperature)
    names = ("PEEQ", "El_Temp", "SNUMX")
    kept = {name: getattr(manager, name).to_numpy()[1] for name in names}
    ramp = manager.Force_snapshot.to_numpy()[1]
    assert np.abs(ramp[7]).max() > 1.0 and kept["PEEQ"][7] > 0.0
    for number, share in ((2, 2.0 / 3.0), (3, 0.5)):
        assert _step(manager).step == number
        for name, value in kept.items():
            np.testing.assert_array_equal(getattr(manager, name).to_numpy()[1], value, err_msg=name)
        ramp = ramp * share
        _compare(manager.Force_snapshot.to_numpy()[1], ramp, _E)
        np.testing.assert_array_equal(manager.Stress.to_numpy()[1], 0.0)
    assert (manager.PEEQ.to_numpy()[[0, 2]] > 0.0).all()

    temperature = manager.El_Temp.to_numpy()
    temperature[0, 5] = 1800.0
    manager.El_Temp.from_numpy(temperature)
    message = "material ID 7" if grouped else r"element 0 .*Gauss point 5.*no strength \(at melt\)"
    with pytest.raises(RuntimeError, match=message):
        _step(manager)


def test_grouped_gtn_refuses_inverted_trial(tmp_path):
    manager, _, _ = _build(tmp_path, axial_rate=-1.1 / _DT)
    strategy = manager.strategy
    strategy.initialize()
    before = _state(manager)
    with pytest.raises(RuntimeError, match="Grouped explicit step failed"):
        strategy._advance()
    assert strategy._time == 0.0 and strategy.dt == _DT
    _check_exact_state(_state(manager), before)


# Per-owner nucleation laws on otherwise identical cards: a shared, swapped or dropped
# nucleation parameter moves the porosity far outside the owner tolerance.
_OWNER_STRAIN_NUCLEATION = {
    7: {"f_N": 0.04, "nucleation_strain": 0.004, "gaussian_width": 0.004},
    101: {"f_N": 0.015, "nucleation_strain": 0.012, "gaussian_width": 0.008},
}
_OWNER_STRESS_NUCLEATION = {
    7: {"stress_nucleation": {"enabled": True, "f_N": 0.03, "s_N": 900.0, "sig_N": 2600.0}},
    101: {"stress_nucleation": {"enabled": True, "f_N": 0.012, "s_N": 500.0, "sig_N": 3800.0}},
}
_GT_NUCLEATION_STATE = ("Stress", "PEEQ", "VolFrc", "Fstar", "Hydro", "SNUMX", "IsNuc")


@pytest.mark.parametrize(
    "owner_gtn",
    [_OWNER_STRAIN_NUCLEATION, _OWNER_STRESS_NUCLEATION],
    ids=["strain_nucleation", "stress_nucleation"],
)
def test_grouped_gtn_nucleation_follows_the_owner_card(tmp_path, owner_gtn):
    """Each element of two cards that differ only in their nucleation law matches its owner.

    Every node is prescribed, so an element's state depends only on its own card. The
    grouped run is compared with the one-card run of each owner, and the same comparison
    with the owners exchanged must fail, so the check sees which card each element used.
    """
    runs = {}
    for label, extra in (
        ("grouped", {}),
        ("single_7", {"single": True, "single_owner": 7}),
        ("single_101", {"single": True, "single_owner": 101}),
    ):
        manager, _, _ = _build(tmp_path / label, uniform=True, owner_gtn=owner_gtn, **extra)
        grouped = isinstance(
            manager.components.fe_operators["mechanical"], GroupedMechanicalOperator
        )
        assert grouped == (label == "grouped")
        manager.strategy.initialize()
        for _ in range(3):
            _step(manager)
        runs[label] = {
            name: manager.fields.to_original_numpy(name).astype(float)
            for name in _GT_NUCLEATION_STATE
        }
    singles = {7: runs["single_7"], 101: runs["single_101"]}
    swapped_owners = [101 if owner == 7 else 7 for owner in _OWNERS]
    for name in _GT_NUCLEATION_STATE:
        scale = max(np.abs(singles[7][name]).max(), np.abs(singles[101][name]).max(), 1e-30)
        expected = np.stack([singles[owner][name][e] for e, owner in enumerate(_OWNERS)])
        np.testing.assert_allclose(
            runs["grouped"][name] / scale, expected / scale, rtol=0, atol=1e-9, err_msg=name
        )
    # Only the nucleation law differs, so porosity separates the owners.
    volfrc = {owner: single["VolFrc"] for owner, single in singles.items()}
    scale = max(np.abs(volfrc[7]).max(), np.abs(volfrc[101]).max())
    assert np.abs(volfrc[7] - volfrc[101]).max() > 1e-3 * scale
    swapped = np.stack([volfrc[owner][e] for e, owner in enumerate(swapped_owners)])
    assert np.abs(runs["grouped"]["VolFrc"] - swapped).max() > 1e3 * 1e-9 * scale


def test_grouped_gtn_rejects_untested_local_update_variant(tmp_path):
    with pytest.raises(RuntimeError, match="Distinct classical GTN cards"):
        _build(tmp_path, update_flag="rate_tangent")


@pytest.mark.parametrize("field", ["ramp_counter", "Force_snapshot"])
def test_grouped_gtn_rolls_back_nonfinite_ramp_state(tmp_path, monkeypatch, field):
    manager, _, _ = _build(tmp_path)
    strategy = manager.strategy
    strategy.initialize()
    assert _step(manager).time == _DT
    accepted = _state(manager)
    np.testing.assert_array_equal(accepted["is_vanished"], 0)
    operator = manager.components.fe_operators["mechanical"]
    second = next(
        sub.integrator
        for sub in operator.group_operators
        if sub.integrator._constit is manager._materials[101]
    )
    check = second._check_group_failure

    @ti.kernel
    def corrupt(value: ti.f64):
        if ti.static(field == "ramp_counter"):
            manager.ramp_counter[1, 0] = value
        else:
            manager.Force_snapshot[1, 0, 0, 0] = value

    def corrupt_after_check(stop, gtn_base):
        check(stop, gtn_base)
        corrupt(np.nan if field == "ramp_counter" else np.inf)

    with monkeypatch.context() as fault:
        fault.setattr(second, "_check_group_failure", corrupt_after_check)
        with pytest.raises(RuntimeError, match="GTN trial failed for material ID 101"):
            strategy._advance()
    assert strategy._time == _DT
    _check_exact_state(_state(manager), accepted)
    assert _step(manager).time == 2 * _DT


@pytest.mark.parametrize("dt,adaptive_time", [("auto", False), (_DT, True)])
def test_grouped_gtn_rejects_untested_time_control(tmp_path, dt, adaptive_time):
    with pytest.raises(RuntimeError, match="nominal step without adaptive control"):
        _build(tmp_path, dt=dt, adaptive_time=adaptive_time)


@pytest.mark.parametrize("reverse", [False], ids=["original_order"])
def test_grouped_explicit_gtn_free_axial_response_matches_nodal_recurrence(tmp_path, reverse):
    dt, steps = 0.03, 19
    manager, xyz, conn = _build(
        tmp_path,
        reverse=reverse,
        permute=reverse,
        adaptive=reverse,
        free_axial=True,
        dt=dt,
        total=steps * dt,
    )
    for owner in (7, 101):
        law = _find_law(manager, owner)
        law._tol_res_default, law._tol_inc_default = _TIGHT_TOL_RES, _TIGHT_TOL_INC
    manager.strategy.initialize()
    cards = {card.id: card for card in manager.config.materials}
    owner_ids = [manager.config.materials[index].id for index in manager.domain_manager.mat_id_orig]
    np.testing.assert_array_equal(owner_ids, _OWNERS)
    assert manager.fields.metadata.mode == "global"
    levels = xyz[:, 2].astype(int)
    free = levels > 0
    mass = np.zeros(len(xyz))
    densities = [cards[owner].Elastic.rho for owner in _OWNERS]
    np.add.at(mass, conn.ravel(), np.repeat(np.asarray(densities) / 8, 8))
    observed_mass = manager.Mass.to_numpy()
    mass_scale = float(np.max(mass))
    np.testing.assert_allclose(
        observed_mass / mass_scale, mass / mass_scale, rtol=1e-10, atol=1e-12
    )
    history = [_seed(cards[owner]) for owner in _OWNERS]
    u = np.zeros(4)
    v, a = u.copy(), u.copy()
    plane_mass = (
        np.array(
            [densities[0], densities[0] + densities[1], densities[1] + densities[2], densities[2]]
        )
        / 8
    )
    scales = {"Displacement": 1.0, "Velocity": 1.0 / dt, "Acceleration": 1.0 / dt**2}
    names = tuple(scales)
    # The traction acts from t = 0 on the stress-free column: the run starts at rest with
    # a_0 = f_ext / m on the loaded top plane.
    a[-1] = _FREE_AXIAL_TRACTION / plane_mass[-1]
    initial = {name: manager.fields.to_original_numpy(name) for name in names}
    for name in ("Displacement", "Velocity"):
        np.testing.assert_array_equal(initial[name], 0.0, err_msg=name)
    # The operator's assembled nodal mass carries round-off, as in the step checks below.
    expected = np.zeros_like(xyz)
    expected[:, 2] = a[levels]
    _compare(initial["Acceleration"], expected, scales["Acceleration"])

    prior_actual = initial
    observed_steps = []
    for number in range(1, steps + 1):
        u_next = u + dt * v + 0.5 * dt**2 * a
        strains = np.diff(u_next)
        history = [
            _reference(cards[owner], previous, old_axial, axial, dt)
            for owner, previous, old_axial, axial in zip(
                _OWNERS, history, np.diff(u), strains, strict=True
            )
        ]
        stress = [point["Stress"] for point in history]
        force = _assembled_force(
            xyz, conn, stress, strains, traction_plane=3, traction=_FREE_AXIAL_TRACTION
        )
        axial_stress = np.asarray(stress)[:, 2]
        plane_force = (
            np.r_[-axial_stress[0], axial_stress[:-1] - axial_stress[1:], axial_stress[-1]] / 4
        )
        plane_force[-1] -= _FREE_AXIAL_TRACTION
        np.testing.assert_allclose(force[:, 2], plane_force[levels], rtol=1e-10, atol=1e-12)
        a_next = -plane_force / plane_mass
        a_next[0] = 0.0
        v_next = v + 0.5 * dt * (a + a_next)
        u, v, a = u_next, v_next, a_next

        result = _step(manager)
        assert result.time == pytest.approx(number * dt) and result.dt == pytest.approx(dt)
        actual = {name: manager.fields.to_original_numpy(name) for name in names}
        errors = {}
        for name, reference in zip(names, (u, v, a), strict=True):
            values = actual[name]
            expected = np.zeros_like(xyz)
            expected[:, 2] = reference[levels]
            _compare(values, expected, scales[name])
            errors[name] = float(np.max(np.abs(values - expected)))
        actual_force = manager.Force.to_numpy()
        _compare(actual_force, force, _E)
        errors["Force"] = float(np.max(np.abs(actual_force - force)))
        for name in ("Stress", "Strain", "PEEQ", "EPrate", "VolFrc", "El_Temp", "Hydro"):
            values = manager.fields.to_original_numpy(name)
            expected = np.broadcast_to(
                np.asarray([point[name] for point in history])[:, None], values.shape
            )
            offset = 293.15 if name == "El_Temp" else 0.0
            scale = {"Stress": _E, "Hydro": _E, "EPrate": 1.0 / dt, "El_Temp": 300.0}.get(name, 1.0)
            _compare(values - offset, expected - offset, scale)
            errors[name] = float(np.max(np.abs(values - expected)))

        # Check the discrete identities on the observed free DOFs as well.
        u0, v0, a0 = (prior_actual[name][free, 2] for name in names)
        u1, v1, a1 = (actual[name][free, 2] for name in names)
        for observed, identity, scale in (
            (u1, u0 + dt * v0 + 0.5 * dt**2 * a0, scales["Displacement"]),
            (a1, -actual_force[free, 2] / observed_mass[free], scales["Acceleration"]),
            (v1, v0 + 0.5 * dt * (a0 + a1), scales["Velocity"]),
        ):
            np.testing.assert_allclose(observed / scale, identity / scale, rtol=1e-10, atol=1e-12)
        prior_actual = actual
        observed_steps.append({"time": result.time, "dt": result.dt, "max_abs_error": errors})

    assert min(point["PEEQ"] for point in history) > 2e-4
    assert np.max(np.abs(u[1:])) > 0.02
    np.testing.assert_array_equal(manager.Frac.to_numpy(), 0)
    config_file = tmp_path / "normalized_config.json"
    mesh = tmp_path / "column.inp"
    manifest = Path("source_manifest.json")
    evidence = {
        "config_sha256": hashlib.sha256(config_file.read_bytes()).hexdigest(),
        "mesh_sha256": hashlib.sha256(mesh.read_bytes()).hexdigest(),
        "external_ownership": owner_ids,
        "source_content_sha256": json.loads(manifest.read_bytes())["content_sha256"]
        if manifest.is_file()
        else None,
        "accepted": observed_steps,
    }
    (tmp_path / "free_axial_reference.json").write_text(json.dumps(evidence, indent=2) + "\n")


_EN_ELASTIC_ID = 7
_EN_E, _EN_NU, _EN_RHO = 1.1e5, 0.21, 6000.0
_EN_ELASTIC_CARD = {
    "id": _EN_ELASTIC_ID,
    "regions": [_EN_ELASTIC_ID],
    "type": "Elastic",
    "Elastic": {"E": _EN_E, "nu": _EN_NU, "rho": _EN_RHO},
}


def _build_elastic_neighbours(directory, layout, **kwargs):
    """Free-axial column with Elastic owners on elements 0 and 2 and GTN on element 1."""
    return _build(
        directory,
        free_axial=True,
        elastic_owner=_EN_ELASTIC_CARD,
        allocation="adaptive" if layout == "adaptive" else "global",
        **kwargs,
    )


def _svk_cauchy(card, axial):
    """Cauchy stress of a St.-Venant-Kirchhoff element under uniaxial stretch 1 + axial."""
    young, nu = card.Elastic.E, card.Elastic.nu
    lame = young * nu / ((1 + nu) * (1 - 2 * nu))
    shear = young / (2 * (1 + nu))
    stretch = 1 + axial
    green = 0.5 * (stretch**2 - 1)
    second_axial, second_lateral = (lame + 2 * shear) * green, lame * green
    # sigma = F S F^T / J with F = diag(1, 1, stretch) and J = stretch.
    return [second_lateral / stretch] * 2 + [stretch * second_axial, 0.0, 0.0, 0.0]


def _free_axial_recurrence(xyz, conn, cards, owners, dt, steps):
    """Yield the nodal central-difference recurrence of the free-axial column per step.

    GTN owners use ``_reference``; the Elastic owner uses the closed form. The internal force
    is built from the Cauchy stress through ``_assembled_force`` (P = J sigma F^-T), so the
    axial plane force is the Cauchy axial stress and the lateral one is scaled by the stretch.
    """
    levels = xyz[:, 2].astype(int)
    densities = [cards[owner].Elastic.rho for owner in owners]
    plane_mass = (
        np.array(
            [densities[0], densities[0] + densities[1], densities[1] + densities[2], densities[2]]
        )
        / 8
    )
    history = [None if o == _EN_ELASTIC_ID else _seed(cards[o]) for o in owners]
    u = np.zeros(4)
    v, a = u.copy(), u.copy()
    a[-1] = _FREE_AXIAL_TRACTION / plane_mass[-1]
    for _ in range(steps):
        u_next = u + dt * v + 0.5 * dt**2 * a
        strains = np.diff(u_next)
        history = [
            {"Stress": _svk_cauchy(cards[owner], axial)}
            if owner == _EN_ELASTIC_ID
            else _reference(cards[owner], previous, old_axial, axial, dt)
            for owner, previous, old_axial, axial in zip(
                owners, history, np.diff(u), strains, strict=True
            )
        ]
        stress = [point["Stress"] for point in history]
        force = _assembled_force(
            xyz, conn, stress, strains, traction_plane=3, traction=_FREE_AXIAL_TRACTION
        )
        axial_stress = np.asarray(stress)[:, 2]
        plane_force = (
            np.r_[-axial_stress[0], axial_stress[:-1] - axial_stress[1:], axial_stress[-1]] / 4
        )
        plane_force[-1] -= _FREE_AXIAL_TRACTION
        np.testing.assert_allclose(force[:, 2], plane_force[levels], rtol=1e-10, atol=1e-12)
        a_next = -plane_force / plane_mass
        a_next[0] = 0.0
        v_next = v + 0.5 * dt * (a + a_next)
        u, v, a = u_next, v_next, a_next
        yield u, v, a, force, history


@pytest.mark.parametrize("layout", ["adaptive"], ids=["partial_rows"])
def test_free_axial_response_with_elastic_neighbours_matches_nodal_recurrence(tmp_path, layout):
    dt, steps = 0.03, 19
    manager, xyz, conn = _build_elastic_neighbours(tmp_path, layout, dt=dt, total=steps * dt)
    law = _find_law(manager, 101)
    law._tol_res_default, law._tol_inc_default = _TIGHT_TOL_RES, _TIGHT_TOL_INC
    manager.strategy.initialize()
    cards = {card.id: card for card in manager.config.materials}
    owner_ids = [manager.config.materials[index].id for index in manager.domain_manager.mat_id_orig]
    np.testing.assert_array_equal(owner_ids, _OWNERS)
    assert manager.fields.metadata.mode == "compact"
    # Only the GTN element carries plastic and damage rows; the Elastic ones have none.
    assert manager.fields.VolFrc.shape == (1, 8)
    assert manager.fields.PEEQ.shape == (1, 8)
    levels = xyz[:, 2].astype(int)
    free = levels > 0
    densities = [cards[owner].Elastic.rho for owner in _OWNERS]
    mass = np.zeros(len(xyz))
    np.add.at(mass, conn.ravel(), np.repeat(np.asarray(densities) / 8, 8))
    observed_mass = manager.Mass.to_numpy()
    mass_scale = float(np.max(mass))
    np.testing.assert_allclose(
        observed_mass / mass_scale, mass / mass_scale, rtol=1e-10, atol=1e-12
    )
    scales = {"Displacement": 1.0, "Velocity": 1.0 / dt, "Acceleration": 1.0 / dt**2}
    names = tuple(scales)
    prior_actual = {name: manager.fields.to_original_numpy(name) for name in names}
    # The run starts at rest, so only the loaded top plane accelerates: a_0 = f_ext / m.
    plane_top = densities[-1] / 8
    expected = np.zeros_like(xyz)
    expected[levels == 3, 2] = _FREE_AXIAL_TRACTION / plane_top
    _compare(prior_actual["Acceleration"], expected, scales["Acceleration"])

    recurrence = _free_axial_recurrence(xyz, conn, cards, _OWNERS, dt, steps)
    displacements = []
    for number, (u, v, a, force, history) in enumerate(recurrence, 1):
        displacements.append(u)
        result = _step(manager)
        assert result.time == pytest.approx(number * dt) and result.dt == pytest.approx(dt)
        actual = {name: manager.fields.to_original_numpy(name) for name in names}
        for name, reference in zip(names, (u, v, a), strict=True):
            expected = np.zeros_like(xyz)
            expected[:, 2] = reference[levels]
            _compare(actual[name], expected, scales[name])
        _compare(manager.Force.to_numpy(), force, _E)
        # Stress is stored on every element in both layouts.
        stress = manager.fields.to_original_numpy("Stress")
        for element, point in enumerate(history):
            _compare(stress[element], np.broadcast_to(point["Stress"], stress[element].shape), _E)
        # Damage state exists only on the GTN element; the Elastic elements read exactly 0.
        for name in ("PEEQ", "VolFrc", "Hydro"):
            values = manager.fields.to_original_numpy(name)
            scale = _E if name == "Hydro" else 1.0
            _compare(values[1], np.full(values[1].shape, history[1][name]), scale)
        for name in ("PEEQ", "VolFrc"):
            values = manager.fields.to_original_numpy(name)
            np.testing.assert_array_equal(values[[0, 2]], 0.0, err_msg=name)

        u0, v0, a0 = (prior_actual[name][free, 2] for name in names)
        u1, v1, a1 = (actual[name][free, 2] for name in names)
        force_z = manager.Force.to_numpy()[free, 2]
        for observed, identity, scale in (
            (u1, u0 + dt * v0 + 0.5 * dt**2 * a0, scales["Displacement"]),
            (a1, -force_z / observed_mass[free], scales["Acceleration"]),
            (v1, v0 + 0.5 * dt * (a0 + a1), scales["Velocity"]),
        ):
            np.testing.assert_allclose(observed / scale, identity / scale, rtol=1e-10, atol=1e-12)
        prior_actual = actual

    assert history[1]["PEEQ"] > 0
    peeq = manager.fields.to_original_numpy("PEEQ")
    assert np.all(peeq[1] > 0)

    # Swapping the owners to (GTN, Elastic, GTN) must change the response measurably, so the
    # comparison above can tell which element carries which law.
    swapped = list(_free_axial_recurrence(xyz, conn, cards, (101, _EN_ELASTIC_ID, 101), dt, steps))
    difference = max(
        float(np.max(np.abs(mine - other[0])))
        for mine, other in zip(displacements, swapped, strict=True)
    )
    swap_margin = difference / max(float(np.max(np.abs(d))) for d in displacements)
    print("owner-swap margin", swap_margin)
    assert swap_margin > 1e-3


def test_grouped_gtn_stress_nucleation_restart_is_exact(tmp_path):
    """The running maximum is checkpointed: a restarted run continues bit for bit."""
    checkpoint = tmp_path / "checkpoint"
    config = {"checkpoint_frequency": 1, "checkpoint_directory": str(checkpoint)}
    source, _, _ = _build(tmp_path / "source", restart=config, owner_gtn=_OWNER_STRESS_NUCLEATION)
    source.strategy.initialize()
    for _ in range(2):
        _step(source)
    saved = _state(source)
    assert np.all(saved["SNUMX"] > 0.0)
    source.strategy._checkpoint_save(2)
    with np.load(checkpoint / "step_00000002" / "fields.npz", allow_pickle=False) as archive:
        assert {"SNUMX", "IsNuc", "VolFrc"} <= set(archive.files)

    target, _, _ = _build(
        tmp_path / "target",
        restart={"restart_from": str(checkpoint)},
        owner_gtn=_OWNER_STRESS_NUCLEATION,
    )
    target.strategy.initialize()
    assert target.strategy._checkpoint_load() == (2, 2 * _DT, _DT)
    _check_exact_state(_state(target), saved)
    target.strategy._time, target.strategy._step_count = 2 * _DT, 2
    target.strategy.dt = _DT
    _step(source)
    _step(target)
    _check_exact_state(_state(target), _state(source))
    assert np.any(source.VolFrc.to_numpy() != saved["VolFrc"])
