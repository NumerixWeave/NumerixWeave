"""Classical GTN on part of the mesh, beside Elastic and plastic cards without a damage law.

``damage.model: gtn`` runs the GTN cards on the grouped explicit GTN integrator and every
other card undamaged on its own integrator (constant elastic, rate-form plastic). The damage
update is launched over the GTN elements only, and with ``field_allocation: adaptive`` or
``compact`` the GTN state is stored on the GTN elements and the plastic state on the plastic
and GTN elements.

References:

* Columns whose every node follows a prescribed axial ramp: each element depends on its own
  card only, so it must match the one-card run of its card. The one-card histories differ by
  far more than the tolerance, so a swapped or shared owner fails.
* The global layout, for the state stored on part of the mesh.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pytest
import taichi as ti
from _helpers import hex20_reference as hex20
from _helpers.layered_column import column_levels, column_manager
from taichi.lang.field import ScalarField

from tifem.FE_integrators.FE_integrator_Disp_Elastic import (
    MechanicalIntegrator as ElasticIntegrator,
)
from tifem.FE_integrators.FE_integrator_Disp_GTN import GroupedExplicitGTNIntegrator
from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
    MechanicalIntegrator as PlasticIntegrator,
)
from tifem.Sim_managers.config.loader import ConfigError
from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

_DT, _STRAIN, _STEPS = 0.01, 0.004, 3
_T0 = 293.15
_E_ID, _P_ID, _G_ID, _G2_ID = 7, 101, 55, 31
_ELASTIC = {"type": "Elastic", "Elastic": {"E": 1.1e5, "nu": 0.21, "rho": 6000.0}}
_POWERLAW = {
    "type": "PowerLawModel",
    "Elastic": {"E": 2.4e5, "nu": 0.33, "rho": 5000.0},
    "Plastic": {
        "sigma0": 160.0,
        "eps0": 1e-3,
        "n": 0.3,
        "edot0": 1.0,
        "m": 0.02,
        "k": 0.3,
        "T_melt": 1800.0,
    },
    "Thermal": {"specific_heat": 0.05, "QT_factor": 0.9},
}
_JOHNSON_COOK = {
    "type": "JohnsonCook",
    "Elastic": {"E": 3.1e5, "nu": 0.22},
    "Physical": {"rho": 8000.0, "cp": 0.08, "taylor_quinney": 0.6},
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


def _gtn_card(young, nu, density, sigma0, f0, fc, ff, q1, q2):
    return {
        "type": "PowerLawModel",
        "Elastic": {"E": young, "nu": nu, "rho": density},
        "Plastic": {
            "sigma0": sigma0,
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


_GTN = _gtn_card(2.0e5, 0.3, 7800.0, 300.0, 0.01, 0.12, 0.25, 1.5, 1.0)
_GTN_2 = _gtn_card(2.6e5, 0.27, 8300.0, 420.0, 0.04, 0.10, 0.21, 1.25, 1.2)
# Starts inside the coalescence band, so its points vanish on the first step.
_GTN_FAILING = _gtn_card(2.0e5, 0.3, 7800.0, 300.0, 0.2, 0.10, 0.21, 1.25, 1.2)
_CARDS = {_E_ID: _ELASTIC, _P_ID: _POWERLAW, _G_ID: _GTN, _G2_ID: _GTN_2}

_SHARED = ("Stress", "Strain")
_PLASTIC_STATE = ("PEEQ", "El_Temp")
_GTN_STATE = ("VolFrc", "Fstar", "Hydro", "SNUMX")
_GTN_ROWS = ("IsNuc", "Frac", "is_vanished", "ramp_counter", "Force_snapshot")
_ALL_STATE = (*_SHARED, *_PLASTIC_STATE, "EPrate", *_GTN_STATE, *_GTN_ROWS)
_DAMAGE = {"enabled": True, "model": "gtn", "ramp_window": 4}


def _ramp(end, t_end):
    return {"type": "ramp", "start": 0.0, "end": end, "t_start": 0.0, "t_end": t_end}


def _column(
    directory, cards, owners, *, damage=_DAMAGE, layout="global", element="hex8", **options
):
    """A column whose every node follows the axial ramp of its height; lateral motion is held."""
    dirichlet = [{"field": "displacement", "region": "all", "components": ["x", "y"], "value": 0.0}]
    dirichlet += [
        {
            "field": "displacement",
            "region": name,
            "components": ["z"],
            "value": _ramp(_STEPS * _STRAIN * height, _STEPS * _DT),
        }
        for name, height in column_levels(owners, element)
    ]
    settings = {
        "element": element,
        "analysis": "explicit_dynamic",
        "formulation": "total_lagrangian",
        "dirichlet": dirichlet,
        "time": {"total": _STEPS * _DT, "dt": _DT},
        "damage": damage,
        "allocation": layout,
    }
    settings.update(options)
    return column_manager(directory, cards, owners, **settings)


def _step(sim):
    result = sim.strategy._advance()
    assert result.converged and result.dt == pytest.approx(_DT, rel=1e-12)
    sim.strategy._time = result.time
    sim.strategy._step_count = result.step
    return result


def _state(sim, names=_ALL_STATE):
    return {
        name: sim.fields.to_original_numpy(name) for name in names if sim.fields.has_field(name)
    }


def _history(sim, names=_ALL_STATE, steps=_STEPS):
    sim.strategy.initialize()
    for _ in range(steps):
        _step(sim)
    return _state(sim, names)


# One-card runs depend only on the card; reuse them across tests.
_SINGLE_RUNS: dict[tuple[int, str], dict[str, np.ndarray]] = {}


def _single(tmp_path, card_id, element="hex8"):
    key = (card_id, element)
    if key not in _SINGLE_RUNS:
        card = _CARDS.get(card_id, _JOHNSON_COOK)
        damage = _DAMAGE if "GTN" in card else None
        sim = _column(
            tmp_path / f"single_{card_id}_{element}",
            {1: card},
            (1, 1, 1),
            damage=damage,
            element=element,
        )
        assert not isinstance(sim.components.fe_operators["mechanical"], GroupedMechanicalOperator)
        _SINGLE_RUNS[key] = _history(sim)
    return _SINGLE_RUNS[key]


_JC_ID = 202
_MIXED_RUNS: dict[tuple, dict[str, np.ndarray]] = {}


def _mixed_cards(owners, reverse):
    cards = {owner: (_JOHNSON_COOK if owner == _JC_ID else _CARDS[owner]) for owner in owners}
    return dict(reversed(cards.items())) if reverse else cards


def _mixed(tmp_path, owners, reverse, layout, element="hex8"):
    key = (owners, reverse, layout, element)
    if key not in _MIXED_RUNS:
        sim = _column(
            tmp_path / f"mixed_{layout}_{element}",
            _mixed_cards(owners, reverse),
            owners,
            layout=layout,
            element=element,
        )
        _MIXED_RUNS[key] = (_history(sim), sim)
    return _MIXED_RUNS[key]


_OWNER_CASES = [
    ((_E_ID, _G_ID, _E_ID), False, "global", "hex8"),
    ((_E_ID, _G_ID, _E_ID), False, "adaptive", "hex8"),
    ((_P_ID, _G_ID, _P_ID), True, "global", "hex8"),
    ((_P_ID, _G_ID, _P_ID), True, "compact", "hex8"),
    ((_JC_ID, _G_ID, _JC_ID), False, "adaptive", "hex8"),
    ((_E_ID, _G_ID, _P_ID, _G2_ID), True, "global", "hex8"),
    ((_E_ID, _G_ID, _P_ID, _G2_ID), True, "adaptive", "hex8"),
    ((_E_ID, _G_ID, _E_ID), False, "global", "hex20"),
    ((_E_ID, _G_ID, _E_ID), False, "adaptive", "hex20"),
    ((_P_ID, _G_ID, _P_ID), True, "global", "hex20"),
    ((_P_ID, _G_ID, _P_ID), True, "compact", "hex20"),
    ((_E_ID, _G_ID, _JC_ID, _G2_ID), True, "global", "hex20"),
    ((_E_ID, _G_ID, _JC_ID, _G2_ID), True, "adaptive", "hex20"),
]
_OWNER_IDS = [
    "elastic_gtn_elastic",
    "elastic_gtn_elastic_partial_rows",
    "powerlaw_gtn_powerlaw_reversed",
    "powerlaw_gtn_powerlaw_reversed_partial_rows",
    "jc_gtn_jc_partial_rows",
    "elastic_gtn_powerlaw_gtn_reversed",
    "elastic_gtn_powerlaw_gtn_reversed_partial_rows",
    "hex20_elastic_gtn_elastic",
    "hex20_elastic_gtn_elastic_partial_rows",
    "hex20_powerlaw_gtn_powerlaw_reversed",
    "hex20_powerlaw_gtn_powerlaw_reversed_partial_rows",
    "hex20_elastic_gtn_jc_gtn_reversed",
    "hex20_elastic_gtn_jc_gtn_reversed_partial_rows",
]


def _is_gtn(owner):
    return owner in (_G_ID, _G2_ID)


def _is_plastic(owner):
    return owner in (_P_ID, _JC_ID)


@pytest.mark.parametrize(("owners", "reverse", "layout", "element"), _OWNER_CASES, ids=_OWNER_IDS)
def test_mixed_gtn_elements_match_their_owner_card(tmp_path, owners, reverse, layout, element):
    """Every element matches the one-card run of its card: GTN, plastic or Elastic.

    The GTN integrator runs on the GTN elements only; a card without a damage law keeps the
    integrator and the response it has in a run without damage. On HEX20 the state sits on
    the 2x2x2 stress points and the force snapshot has a row per node (20).
    """
    observed, sim = _mixed(tmp_path, owners, reverse, layout, element)
    nverts = 20 if element == "hex20" else 8
    assert sim.element.nGP == 8 and sim.element.nverts == nverts
    op = sim.components.fe_operators["mechanical"]
    assert isinstance(op, GroupedMechanicalOperator)
    material_ids = [sim.config.materials[i].id for i in sim.domain_manager.mat_id_orig]
    assert tuple(material_ids) == owners
    by_owner = {}
    for sub in op.group_operators:
        integrator = sub.integrator
        if isinstance(integrator, ElasticIntegrator):
            elements = integrator._group_elem.to_numpy()
        else:
            elements = integrator._group_elem_host
        (owner,) = {owners[element] for element in elements}
        np.testing.assert_array_equal(elements, np.flatnonzero(np.asarray(owners) == owner))
        by_owner[owner] = integrator
    for owner, integrator in by_owner.items():
        expected = (
            GroupedExplicitGTNIntegrator
            if _is_gtn(owner)
            else PlasticIntegrator
            if _is_plastic(owner)
            else ElasticIntegrator
        )
        assert type(integrator) is expected, owner
    # One status per integrator: GTN trial, plastic return map, Elastic TL kinematics.
    flags = {
        owner: label
        for (owner, _), label in zip(
            op.explicit_failure_flags, op.explicit_failure_labels, strict=True
        )
    }
    for owner in set(owners):
        if _is_gtn(owner):
            assert flags[owner] == "GTN trial failed"
        elif _is_plastic(owner):
            assert flags[owner] == "return map failed"
        else:
            assert flags[owner].startswith("invalid kinematics")
    assert len(op.explicit_failure_flags) == len(set(owners))

    owner_array = np.asarray(owners)
    gtn_rows = np.flatnonzero([_is_gtn(owner) for owner in owners])
    plastic_rows = np.flatnonzero([_is_gtn(owner) or _is_plastic(owner) for owner in owners])
    partial_rows = layout != "global"
    assert sim.fields.metadata.mode == ("compact" if partial_rows else "global")
    n = len(owners)
    assert sim.fields.Stress.shape == (n, 8)
    assert sim.fields.PEEQ.shape == ((len(plastic_rows) if partial_rows else n), 8)
    assert sim.fields.VolFrc.shape == ((len(gtn_rows) if partial_rows else n), 8)
    assert sim.fields.Frac.shape == ((len(gtn_rows) if partial_rows else n),)
    assert sim.fields.Force_snapshot.shape == (
        (len(gtn_rows) if partial_rows else n),
        8,
        nverts,
        3,
    )
    if partial_rows:
        for owner, integrator in by_owner.items():
            if _is_gtn(owner):
                assert integrator._gtn_group_rows and integrator._plastic_group_rows
            elif _is_plastic(owner):
                assert integrator._plastic_group_rows

    singles = {owner: _single(tmp_path, owner, element) for owner in set(owners)}
    if element == "hex20":
        # On the affine path every stress point of either element sees the same deformation
        # gradient, so the one-card HEX20 histories equal the HEX8 ones point for point.
        for owner in set(owners):
            hex8 = _single(tmp_path, owner)
            for name in (*_SHARED, *_PLASTIC_STATE, *_GTN_STATE):
                if name in hex8:
                    scale = max(np.abs(hex8[name]).max(), 1e-30)
                    np.testing.assert_allclose(
                        singles[owner][name] / scale,
                        hex8[name] / scale,
                        rtol=0,
                        atol=1e-9,
                        err_msg=f"{owner} {name}",
                    )
    margins = {}
    for name in _SHARED:
        scale = max(np.abs(singles[owner][name]).max() for owner in singles)
        if name == "Stress":
            # Owner-swap margin: every pair of cards is far apart.
            ids = sorted(singles)
            for i, first in enumerate(ids):
                for second in ids[i + 1 :]:
                    gap = np.abs(singles[first][name] - singles[second][name]).max() / scale
                    margins[(first, second)] = gap
                    assert gap > 1e-3, (first, second, gap)
        expected = np.stack([singles[owner][name][0] for owner in owners])
        np.testing.assert_allclose(
            observed[name] / scale, expected / scale, rtol=0, atol=1e-9, err_msg=name
        )
    print("owner-swap margins", {key: float(value) for key, value in margins.items()})
    for name, rows in ((_PLASTIC_STATE, plastic_rows), (_GTN_STATE, gtn_rows)):
        for field in name:
            offset = _T0 if field == "El_Temp" else 0.0
            expected = np.stack([singles[owners[row]][field][0] for row in rows]) - offset
            scale = max(np.abs(expected).max(), 1e-30)
            np.testing.assert_allclose(
                (observed[field][rows] - offset) / scale,
                expected / scale,
                rtol=0,
                atol=1e-9,
                err_msg=field,
            )
    assert np.all(observed["PEEQ"][plastic_rows] > 0)
    assert np.all(observed["VolFrc"][gtn_rows] > 0)

    # Outside its scope a field reads 0 and the mask says so.
    outside_plastic = np.setdiff1d(np.arange(n), plastic_rows)
    outside_gtn = np.setdiff1d(np.arange(n), gtn_rows)
    for field in ("PEEQ", "EPrate"):
        np.testing.assert_array_equal(observed[field][outside_plastic], 0, err_msg=field)
    # An element without plastic state reads its card's initial temperature.
    np.testing.assert_array_equal(observed["El_Temp"][outside_plastic], _T0)
    for field in (*_GTN_STATE, *_GTN_ROWS):
        np.testing.assert_array_equal(observed[field][outside_gtn], 0, err_msg=field)
    masks = sim.fields.owner_masks
    np.testing.assert_array_equal(masks["gtn_state_owner"], np.isin(owner_array, (_G_ID, _G2_ID)))
    if outside_plastic.size:
        expected_mask = np.zeros(n, dtype=np.int8)
        expected_mask[plastic_rows] = 1
        np.testing.assert_array_equal(masks["plastic_state_owner"], expected_mask)
    else:
        assert "plastic_state_owner" not in masks

    output = sim.strategy._collect_output_fields()
    np.testing.assert_array_equal(output["gtn_state_owner"], masks["gtn_state_owner"])
    np.testing.assert_array_equal(output["volfrc"], observed["VolFrc"])
    np.testing.assert_array_equal(output["peeq"], observed["PEEQ"])
    assert output["volfrc"].shape == (n, 8)


def _check_same_state(observed, expected, ulps=8):
    """Two layouts end in one state: bitwise on arm64, else ``ulps`` ulps of each float field's
    largest magnitude (separately compiled kernels round differently off arm64). Integer
    fields (latches, counts) are exact everywhere."""
    assert observed.keys() == expected.keys()
    exact = ti.lang.impl.current_cfg().arch == ti.arm64
    for name, value in expected.items():
        if exact or value.dtype.kind in "iu":
            np.testing.assert_array_equal(observed[name], value, err_msg=name)
        else:
            budget = ulps * np.spacing(np.abs(value).max())
            np.testing.assert_allclose(observed[name], value, rtol=0, atol=budget, err_msg=name)


@pytest.mark.parametrize(
    ("owners", "reverse", "layout", "element"),
    [case for case in _OWNER_CASES if case[2] != "global" and case[0][0] != _JC_ID],
    ids=[
        name
        for name, case in zip(_OWNER_IDS, _OWNER_CASES, strict=True)
        if case[2] != "global" and case[0][0] != _JC_ID
    ],
)
def test_partial_gtn_rows_match_the_global_layout(tmp_path, owners, reverse, layout, element):
    """State stored on its owners advances as the state stored on every element."""
    partial, _ = _mixed(tmp_path, owners, reverse, layout, element)
    reference, _ = _mixed(tmp_path, owners, reverse, "global", element)
    _check_same_state(partial, reference)


# ---------------------------------------------------------------------------------------------
# Deletion, rollback, restart
# ---------------------------------------------------------------------------------------------
_DELETION_OWNERS = (_E_ID, _G_ID, _E_ID)


def first_force_rows(sim):
    """Node rows of the per-point force snapshot kept for the deletion ramp."""
    return sim.fields.Force_snapshot.shape[2]


def _deletion_column(
    directory, layout, *, restart=None, reorder=False, cutback=False, element="hex8"
):
    cards = {_E_ID: _ELASTIC, _G_ID: _GTN_FAILING}
    return _column(
        directory,
        dict(reversed(cards.items())) if reorder else cards,
        _DELETION_OWNERS,
        layout=layout,
        element=element,
        restart=restart,
        permute=reorder,
        time={
            "total": 4 * _DT,
            "dt": _DT,
            "cutback": {"enabled": cutback, "max_cuts": 1},
        },
    )


@pytest.mark.parametrize(
    ("layout", "element"),
    [("global", "hex8"), ("adaptive", "hex8"), ("global", "hex20"), ("adaptive", "hex20")],
    ids=["global", "partial_rows", "hex20_global", "hex20_partial_rows"],
)
def test_deleted_gtn_element_beside_elastic_elements(tmp_path, layout, element):
    """A GTN element vanishes and its force ramps out; the Elastic elements beside it keep
    the response of an Elastic run, the nodal mass is kept, and a restart with the cards in
    the other order continues the ramp."""
    checkpoint = tmp_path / "checkpoint"
    sim = _deletion_column(
        tmp_path / "source",
        layout,
        restart={"checkpoint_frequency": 1, "checkpoint_directory": str(checkpoint)},
        element=element,
    )
    strategy = sim.strategy
    strategy.initialize()
    mass = sim.Mass.to_numpy().copy()
    assert np.all(mass > 0)
    if element == "hex20":
        # The explicit mass of HEX20 is the HRZ lump on the 27-point rule.
        density = [sim.config.materials[i].Elastic.rho for i in sim.domain_manager.mat_id_orig]
        expected = hex20.mass(sim.position.to_numpy(), sim.ICON.to_numpy(), np.array(density))
        np.testing.assert_allclose(mass, expected, rtol=1e-12)
        assert first_force_rows(sim) == 20
    _step(sim)
    first = _state(sim)
    np.testing.assert_array_equal(first["Frac"], [0, 8, 0])
    np.testing.assert_array_equal(first["is_vanished"][:, 0], [0, 2, 0])
    np.testing.assert_array_equal(first["ramp_counter"][:, 0], [0.0, 3.0, 0.0])
    assert np.any(first["Force_snapshot"][1] != 0.0)
    np.testing.assert_array_equal(first["Force_snapshot"][[0, 2]], 0.0)
    strategy._checkpoint_save(1)

    elastic = _single(tmp_path, _E_ID, element)
    _step(sim)
    _step(sim)
    final = _state(sim)
    # Every node is prescribed, so the Elastic elements see the deletion only through nodes
    # whose motion is given: they end exactly where an Elastic column ends.
    for name in _SHARED:
        scale = np.abs(elastic[name]).max()
        np.testing.assert_allclose(
            final[name][[0, 2]] / scale, elastic[name][[0, 2]] / scale, rtol=0, atol=1e-10
        )
    np.testing.assert_array_equal(final["Stress"][1], 0.0)
    np.testing.assert_array_equal(final["ramp_counter"][1], 1.0)
    np.testing.assert_allclose(
        final["Force_snapshot"][1], first["Force_snapshot"][1] / 3.0, rtol=1e-12, atol=0
    )
    np.testing.assert_array_equal(final["VolFrc"][1], _GTN_FAILING["GTN"]["ff"])
    np.testing.assert_array_equal(sim.Mass.to_numpy(), mass)

    target = _deletion_column(
        tmp_path / "restarted",
        layout,
        restart={"restart_from": str(checkpoint)},
        reorder=True,
        element=element,
    )
    assert [card.id for card in target.config.materials] == [_G_ID, _E_ID]
    target.strategy.initialize()
    assert target.strategy._checkpoint_load() == (1, _DT, _DT)
    restored = _state(target)
    for name, value in first.items():
        np.testing.assert_array_equal(restored[name], value, err_msg=name)
    target.strategy._time, target.strategy._step_count = _DT, 1
    target.strategy.dt = _DT
    _step(target)
    _step(target)
    for name, value in final.items():
        np.testing.assert_array_equal(_state(target)[name], value, err_msg=name)

    other = _deletion_column(
        tmp_path / "other_layout",
        "global" if layout != "global" else "adaptive",
        restart={"restart_from": str(checkpoint)},
        element=element,
    )
    other.strategy.initialize()
    with pytest.raises(ValueError, match="Checkpoint layout mismatch for storage"):
        other.strategy._checkpoint_load()


_RESTART_OWNERS = (_P_ID, _G_ID, _P_ID)


def _restart_column(directory, layout, *, restart=None, reorder=False):
    cards = {_P_ID: _POWERLAW, _G_ID: _GTN}
    return _column(
        directory,
        dict(reversed(cards.items())) if reorder else cards,
        _RESTART_OWNERS,
        layout=layout,
        restart=restart,
        permute=reorder,
    )


@pytest.mark.parametrize("layout", ["global", "adaptive"], ids=["global", "partial_rows"])
def test_restart_after_the_plastic_neighbour_yielded(tmp_path, layout):
    """A checkpoint written after the ordinary plastic elements have yielded restores their
    plastic state: the next stress increment of the restarted run, built with the cards in the
    other order and the domain permutation on, equals the uninterrupted one."""
    checkpoint = tmp_path / "checkpoint"
    sim = _restart_column(
        tmp_path / "source",
        layout,
        restart={"checkpoint_frequency": 1, "checkpoint_directory": str(checkpoint)},
    )
    sim.strategy.initialize()
    _step(sim)
    _step(sim)
    saved = _state(sim)
    assert saved["PEEQ"][[0, 2]].min() > 0
    sim.strategy._checkpoint_save(2)
    partial_rows = layout != "global"
    with np.load(checkpoint / "step_00000002" / "fields.npz", allow_pickle=False) as archive:
        assert archive["PEEQ"].shape == (3, 8)  # every element is in the plastic scope
        assert archive["VolFrc"].shape == ((1 if partial_rows else 3), 8)
        assert archive["Force_snapshot"].shape == ((1 if partial_rows else 3), 8, 8, 3)
    identity = json.loads((checkpoint / "step_00000002" / "metadata.json").read_text())["identity"]
    assert identity["storage"] == ("compact-gp" if partial_rows else "global-original")
    if partial_rows:
        assert set(identity["state_blocks"]) == {"gtn_damage", "plasticity"}
    _step(sim)
    final = _state(sim)
    increment = final["Stress"] - saved["Stress"]
    assert np.abs(increment[[0, 2]]).max() > 0

    target = _restart_column(
        tmp_path / "restarted", layout, restart={"restart_from": str(checkpoint)}, reorder=True
    )
    target.strategy.initialize()
    assert target.strategy._checkpoint_load() == (2, 2 * _DT, _DT)
    restored = _state(target)
    for name, value in saved.items():
        np.testing.assert_array_equal(restored[name], value, err_msg=name)
    target.strategy._time, target.strategy._step_count = 2 * _DT, 2
    target.strategy.dt = _DT
    _step(target)
    resumed = _state(target)
    np.testing.assert_array_equal(resumed["Stress"] - restored["Stress"], increment)
    for name, value in final.items():
        np.testing.assert_array_equal(resumed[name], value, err_msg=name)


@pytest.mark.parametrize("failing", ["gtn", "plastic"])
def test_rejected_mixed_trial_restores_every_scope(tmp_path, monkeypatch, failing):
    """A trial that one group fails is rejected with that group's own message, and the state
    of every scope returns to the accepted one, on the rows of its owners only."""
    sim = _restart_column(tmp_path, "adaptive")
    strategy = sim.strategy
    strategy.initialize()
    _step(sim)
    accepted = {
        name: field.to_numpy()
        for name, field in strategy._grouped_step_snapshot._registry.fields.items()
    }
    assert accepted["PEEQ"].shape == (3, 8) and accepted["VolFrc"].shape == (1, 8)
    op = sim.components.fe_operators["mechanical"]
    owner = _G_ID if failing == "gtn" else _P_ID
    group = next(
        sub
        for sub in op.group_operators
        if isinstance(sub.integrator, GroupedExplicitGTNIntegrator) == (failing == "gtn")
    )
    flag = dict(op.explicit_failure_flags)[owner]
    assemble = group.assemble_residual

    def fail(*args, **kwargs):
        assemble(*args, **kwargs)
        flag.fill(1)

    with monkeypatch.context() as fault:
        fault.setattr(group, "assemble_residual", fail)
        label = "GTN trial failed" if failing == "gtn" else "return map failed"
        with pytest.raises(RuntimeError, match=f"{label} for material ID {owner}"):
            strategy._advance()
    restored = {
        name: field.to_numpy()
        for name, field in strategy._grouped_step_snapshot._registry.fields.items()
    }
    assert restored.keys() == accepted.keys()
    for name, value in accepted.items():
        np.testing.assert_array_equal(restored[name], value, err_msg=name)
    assert _step(sim).time == pytest.approx(2 * _DT)


def test_mixed_trial_reads_one_status(tmp_path, monkeypatch):
    """However many groups report a status, an explicit attempt reads the device once."""
    sim = _column(
        tmp_path, _mixed_cards((_E_ID, _G_ID, _P_ID, _G2_ID), False), (_E_ID, _G_ID, _P_ID, _G2_ID)
    )
    strategy = sim.strategy
    strategy.initialize()
    _step(sim)
    assert len(strategy._explicit_material_flags) == 4
    read = ScalarField.__getitem__
    reads = []

    def observe_read(field, index):
        assert field is strategy._explicit_status
        reads.append(index)
        return read(field, index)

    with monkeypatch.context() as patch:
        patch.setattr(ScalarField, "__getitem__", observe_read)
        result = strategy._advance()
    assert result.converged
    assert reads == [None]


# ---------------------------------------------------------------------------------------------
# HEX20 with free nodes against a NumPy element
# ---------------------------------------------------------------------------------------------
_FREE_DT, _FREE_STEPS, _FREE_END = 0.03, 40, 0.03


def _svk_cauchy(card, gradient):
    """Cauchy stress tensors of a St.-Venant–Kirchhoff card for deformation gradients."""
    young, nu = card.Elastic.E, card.Elastic.nu
    lame = young * nu / ((1 + nu) * (1 - 2 * nu))
    shear = young / (2 * (1 + nu))
    green = 0.5 * (gradient.swapaxes(-1, -2) @ gradient - np.eye(3))
    second = 2.0 * shear * green + lame * np.trace(green, axis1=-2, axis2=-1)[
        ..., None, None
    ] * np.eye(3)
    jacobian = np.linalg.det(gradient)[..., None, None]
    return gradient @ second @ gradient.swapaxes(-1, -2) / jacobian


@pytest.mark.parametrize("layout", ["global", "adaptive"], ids=["global", "partial_rows"])
def test_hex20_free_nodes_match_numpy_element(tmp_path, layout):
    """Elastic, GTN and Elastic HEX20 elements share free nodes on the explicit TL route.

    The end planes are prescribed and every other node is free along the column, so the
    deformation is not uniform inside an element. At each accepted step a NumPy HEX20 element
    rebuilds the deformation gradient at the stress points from the nodal displacement, the
    St.-Venant–Kirchhoff stress of the Elastic elements from their card, the nodal force of
    the stored stress (P = J sigma F^-T) and, with the HRZ mass on the 27-point rule, the
    acceleration of the free nodes. The GTN element's own return is referenced on the affine
    columns above; here its stored stress enters the force.
    """
    owners = (_E_ID, _G_ID, _E_ID)
    total = _FREE_STEPS * _FREE_DT
    dirichlet = [
        {"field": "displacement", "region": "all", "components": ["x", "y"], "value": 0.0},
        {"field": "displacement", "region": "z0", "components": ["z"], "value": 0.0},
        {
            "field": "displacement",
            "region": "z3",
            "components": ["z"],
            "value": _ramp(_FREE_END, total),
        },
    ]
    sim = _column(
        tmp_path,
        {_E_ID: _ELASTIC, _G_ID: _GTN},
        owners,
        layout=layout,
        element="hex20",
        dirichlet=dirichlet,
        time={"total": total, "dt": _FREE_DT},
    )
    partial_rows = layout != "global"
    assert sim.fields.metadata.mode == ("compact" if partial_rows else "global")
    assert sim.fields.VolFrc.shape == ((1 if partial_rows else 3), 8)
    assert sim.fields.Force_snapshot.shape == ((1 if partial_rows else 3), 8, 20, 3)
    cards = {card.id: card for card in sim.config.materials}
    position = sim.position.to_numpy()
    connectivity = sim.ICON.to_numpy()
    points = sim.element.GPs.to_numpy()
    grads, det = hex20.gradients(position, connectivity, points[:, :3])
    weights = points[:, 3]

    sim.strategy.initialize()
    density = np.array([cards[owner].Elastic.rho for owner in owners])
    mass = hex20.mass(position, connectivity, density)
    np.testing.assert_allclose(sim.Mass.to_numpy(), mass, rtol=1e-12)

    z = position[:, 2]
    free = (z > 0.0) & (z < 3.0)
    elastic_rows = [0, 2]
    worst_swap = 0.0
    for _ in range(_FREE_STEPS):
        result = sim.strategy._advance()
        assert result.converged and result.dt == pytest.approx(_FREE_DT, rel=1e-12)
        sim.strategy._time = result.time
        sim.strategy._step_count = result.step
        displacement = sim.Displacement.to_numpy()
        gradient = hex20.deformation_gradient(displacement, connectivity, grads)
        stress = hex20.tensor(sim.fields.to_original_numpy("Stress"))
        scale = np.abs(stress).max()
        elastic = _svk_cauchy(cards[_E_ID], gradient[elastic_rows])
        np.testing.assert_allclose(
            stress[elastic_rows] / scale, elastic / scale, rtol=0, atol=1e-10
        )
        # The Elastic elements with the GTN card's moduli instead.
        swapped = _svk_cauchy(cards[_G_ID], gradient[elastic_rows])
        worst_swap = max(worst_swap, np.abs(swapped - elastic).max() / scale)

        jacobian = np.linalg.det(gradient)[..., None, None]
        first_piola = jacobian * stress @ np.linalg.inv(gradient).swapaxes(-1, -2)
        force = hex20.internal_force(len(position), connectivity, grads, det, weights, first_piola)
        force_scale = np.abs(force[:, 2]).max()
        np.testing.assert_allclose(
            sim.Force.to_numpy()[free, 2] / force_scale,
            force[free, 2] / force_scale,
            rtol=0,
            atol=1e-10,
        )
        acceleration = -force[free, 2] / mass[free]
        np.testing.assert_allclose(
            sim.Acceleration.to_numpy()[free, 2] / np.abs(acceleration).max(),
            acceleration / np.abs(acceleration).max(),
            rtol=0,
            atol=1e-10,
        )
    final = _state(sim)
    assert np.all(np.abs(sim.Displacement.to_numpy()[free, 2]) > 0.0)
    assert (
        final["PEEQ"][1].max() > 0.0
        and final["VolFrc"][1].max() > _GTN["GTN"]["initial_void_fraction"]
    )
    np.testing.assert_array_equal(final["PEEQ"][elastic_rows], 0.0)
    np.testing.assert_array_equal(final["VolFrc"][elastic_rows], 0.0)
    print("owner-swap margin", float(worst_swap))
    assert worst_swap > 1e-3


# ---------------------------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("element", ["hex8", "hex20"])
def test_stored_bytes_per_scope(tmp_path, element):
    """Measured payload of the GTN and plastic scopes and of the rollback copy, per element.

    A four-element column with one Elastic, one PowerLaw and two GTN elements: the global
    layout stores both scopes on four elements, the partial layout the GTN scope on two and
    the plastic scope on three. HEX20 keeps the same eight state points per element; only the
    force snapshot grows, to 20 node rows per point.
    """
    owners = (_E_ID, _G_ID, _P_ID, _G2_ID)
    nverts = 20 if element == "hex20" else 8
    measured = {}
    for layout in ("global", "adaptive"):
        sim = _column(
            tmp_path / layout,
            _mixed_cards(owners, False),
            owners,
            layout=layout,
            element=element,
        )
        sim.strategy.initialize()
        payload = sim.fields.payload_bytes()
        copies = sim.strategy._grouped_step_snapshot.payload_bytes
        measured[layout] = (payload, copies)
    plastic_element = 8 * 3 * 8  # PEEQ, EPrate, El_Temp per Gauss point
    gtn_element = 8 * (5 * 8 + 2) + 1 + 8 * nverts * 3 * 8
    for layout, n_plastic, n_gtn in (("global", 4, 4), ("adaptive", 3, 2)):
        payload, copies = measured[layout]
        assert payload["plasticity"] == n_plastic * plastic_element
        assert payload["gtn_damage"] == n_gtn * gtn_element
        gtn_copy = sum(
            copies[name]
            for name in ("VolFrc", "Fstar", "Hydro", "SNUMX", "IsNuc", "Frac", "is_vanished")
        ) + sum(copies[name] for name in ("ramp_counter", "Force_snapshot"))
        assert gtn_copy == n_gtn * gtn_element
        assert sum(copies[name] for name in ("PEEQ", "EPrate", "El_Temp")) == (
            n_plastic * plastic_element
        )
    for category in measured["global"][0].keys() - {"plasticity", "gtn_damage"}:
        assert measured["adaptive"][0][category] == measured["global"][0][category], category
    report = {
        layout: {
            "fields": payload,
            "rollback_copy_total": sum(copies.values()),
            "rollback_copy": copies,
        }
        for layout, (payload, copies) in measured.items()
    }
    (tmp_path / "stored_bytes.json").write_text(json.dumps(report, indent=2, sort_keys=True))
    print("stored bytes", element, json.dumps(report, sort_keys=True))


# ---------------------------------------------------------------------------------------------
# Setup log and refusals
# ---------------------------------------------------------------------------------------------
def test_setup_logs_each_card_law_and_damage_law(tmp_path, caplog):
    owners = (_E_ID, _G_ID, _P_ID, _G2_ID, _E_ID)
    with caplog.at_level(logging.INFO, logger="tifem.Sim_managers.config.material_traits"):
        _column(tmp_path, _mixed_cards(owners, False), owners)
    lines = [record.getMessage() for record in caplog.records if "damage law" in record.message]
    assert sorted(lines) == sorted(
        [
            "material ID 7: law Elastic, damage law none, 2 elements",
            "material ID 55: law PowerLawModel, damage law GTN, 1 elements",
            "material ID 101: law PowerLawModel, damage law none, 1 elements",
            "material ID 31: law PowerLawModel, damage law GTN, 1 elements",
        ]
    )


_PHASE_FIELD_ONLY = {
    **_ELASTIC,
    "PF_model": {
        "pf_type": "spall",
        "params": {
            "model": "canonical",
            "Gc": 2.7,
            "ell": 0.5,
            "kappa": 1e-6,
            "xi": 0.0,
            "m": 2.0,
            "a1": 2.0,
            "a2": -0.5,
            "a3": 0.0,
            "eta_d": 0.0,
            "c_alpha": 2.0,
        },
    },
}
_VOCE = {
    "type": "VoceHardening",
    "Elastic": {"E": 2.0e5, "nu": 0.3, "rho": 5000.0},
    "Plastic": {
        "sigma0": 160.0,
        "Q_inf": 90.0,
        "b": 10.0,
        "m": 0.0,
        "edot0": 1.0,
        "alpha": 0.0,
        "T_ref": 293.0,
    },
    "Thermal": {"specific_heat": 0.05, "QT_factor": 0.9},
}


@pytest.mark.parametrize(
    ("cards", "options", "match"),
    [
        (
            {_E_ID: _PHASE_FIELD_ONLY, _G_ID: _GTN},
            {},
            "damage.model='gtn' conflicts with its phase-field law",
        ),
        (
            {_E_ID: _ELASTIC, _G_ID: _POWERLAW},
            {},
            "requires a GTN law on at least one active bulk domain",
        ),
        (
            {_E_ID: _VOCE, _G_ID: _GTN},
            {},
            "Cards without a GTN law beside them must be isotropic Elastic, PowerLaw or",
        ),
        (
            {_E_ID: _VOCE, _G_ID: _GTN},
            {"layout": "compact"},
            "cannot store the .* state on part of the mesh",
        ),
    ],
    ids=[
        "phase_field_card_under_gtn",
        "no_gtn_card",
        "voce_neighbour",
        "voce_neighbour_compact",
    ],
)
def test_partial_gtn_refusals(tmp_path, cards, options, match):
    with pytest.raises((RuntimeError, NotImplementedError, ValueError), match=match):
        _column(tmp_path, cards, (_E_ID, _G_ID, _E_ID), **options)


def test_gtn_card_with_damage_model_none_is_refused_by_the_schema(tmp_path):
    """The schema refuses a GTN card whose ``physics.damage.model`` is not ``gtn``, before the
    route check of the domain materials can see it."""
    with pytest.raises(ConfigError, match=r"carry a GTN law .* physics\.damage\.model='none'"):
        _column(
            tmp_path,
            {_E_ID: _ELASTIC, _G_ID: _GTN},
            (_E_ID, _G_ID, _E_ID),
            damage={"enabled": True, "model": "none"},
        )


def test_hex20_gtn_cards_need_a_card_without_a_gtn_law_beside_them(tmp_path):
    """HEX20 is referenced for GTN beside undamaged cards; GTN cards alone stay on HEX8."""
    owners = (_G_ID, _G2_ID, _G_ID)
    cards = {_G_ID: _GTN, _G2_ID: _GTN_2}
    with pytest.raises((RuntimeError, NotImplementedError), match="Distinct classical GTN cards"):
        _column(tmp_path / "hex20", cards, owners, element="hex20")
    hex8 = _column(tmp_path / "hex8", cards, owners)
    assert isinstance(hex8.components.fe_operators["mechanical"], GroupedMechanicalOperator)
