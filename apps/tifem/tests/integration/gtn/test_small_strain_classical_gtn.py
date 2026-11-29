"""Classical GTN in small strain on explicit dynamics, beside Elastic and plastic cards.

The grouped GTN integrator drives the Aravas return with the strain increment of the step,
carries the stress without rotation and assembles ``B^T sigma``. References:

* columns whose every node follows a prescribed axial ramp: a GTN element against the
  independent NumPy Aravas return, an Elastic element against Hooke's law and a PowerLaw
  element against the NumPy PowerLaw point return, on HEX8 and HEX20, in the global layout and
  with the GTN and plastic state on their owners;
* a HEX8 column with free interior planes: the same point references driven by the observed
  plane displacements, then the nodal force, the lumped mass and the acceleration;
* a HEX20 column with free nodes: Hooke on the Elastic elements, then force, HRZ mass and
  acceleration from the stored stress through a NumPy HEX20 element.
"""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti
from _helpers import hex20_reference as hex20
from _helpers.gtn_aravas_reference import reference as aravas
from _helpers.gtn_aravas_reference import seed as aravas_seed
from _helpers.layered_column import column_levels, column_manager
from _helpers.powerlaw_reference import (
    CONSTITUTIVE_RTOL,
    advance_powerlaw,
    hex8_gradients,
    initial_state,
    small_strain,
)

from tifem.FE_integrators.FE_integrator_Disp_Elastic import (
    MechanicalIntegrator as ElasticIntegrator,
)
from tifem.FE_integrators.FE_integrator_Disp_GTN import GroupedExplicitGTNIntegrator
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
_DAMAGE = {"enabled": True, "model": "gtn", "ramp_window": 4}
_HELD = {"field": "displacement", "region": "all", "components": ["x", "y"], "value": 0.0}
_GTN_FIELDS = ("PEEQ", "EPrate", "VolFrc", "Fstar", "Hydro")


def _ramp(end, t_end):
    return {"type": "ramp", "start": 0.0, "end": end, "t_start": 0.0, "t_end": t_end}


def _column(directory, cards, owners, *, layout="global", element="hex8", **options):
    """A column whose every node follows the axial ramp of its height; lateral motion is held."""
    dirichlet = [_HELD] + [
        {
            "field": "displacement",
            "region": name,
            "components": ["z"],
            "value": _ramp(_STEPS * _STRAIN * height, _STEPS * _DT),
        }
        for name, height in column_levels(owners, element)
    ]
    settings = {
        "analysis": "explicit_dynamic",
        "formulation": "small_strain",
        "dirichlet": dirichlet,
        "time": {"total": _STEPS * _DT, "dt": _DT},
        "damage": _DAMAGE,
        "allocation": layout,
        "element": element,
    }
    settings.update(options)
    return column_manager(directory, cards, owners, **settings)


def _step(sim, dt=_DT):
    result = sim.strategy._advance()
    assert result.converged and result.dt == pytest.approx(dt, rel=1e-12)
    sim.strategy._time = result.time
    sim.strategy._step_count = result.step
    return result


def _hooke(card, strain):
    """Small-strain Hooke stress of tensorial Voigt strains."""
    young, nu = card.Elastic.E, card.Elastic.nu
    lame = young * nu / ((1 + nu) * (1 - 2 * nu))
    shear = young / (2 * (1 + nu))
    stress = 2.0 * shear * strain
    stress[..., :3] += lame * strain[..., :3].sum(axis=-1, keepdims=True)
    return stress


def _axial(value):
    strain = np.zeros(6)
    strain[2] = value
    return strain


class _PointReferences:
    """Independent point history of each element of a uniaxial-strain column, by owner law."""

    def __init__(self, cards, owners, dt):
        self.cards, self.owners, self.dt = cards, owners, dt
        self.axial = np.zeros(len(owners))
        self.state = [self._seed(owner) for owner in owners]

    def _seed(self, owner):
        card = self.cards[owner]
        if card.GTN is not None:
            return aravas_seed(card)
        if card.type == "Elastic":
            return None
        return initial_state(np.zeros((1, 1)), np.full((1, 1), _T0))

    def advance(self, axial):
        """Advance every element to the axial strains ``axial``; returns the stress rows."""
        stress = []
        for k, owner in enumerate(self.owners):
            card = self.cards[owner]
            if card.GTN is not None:
                self.state[k] = aravas(
                    card, self.state[k], self.axial[k], axial[k], self.dt, finite=False
                )
                stress.append(np.asarray(self.state[k]["Stress"]))
            elif card.type == "Elastic":
                stress.append(_hooke(card, _axial(axial[k])))
            else:
                strain = _axial(axial[k])[None, None, :]
                self.state[k] = advance_powerlaw(
                    self.state[k], strain, self.dt, self.cards, (owner,)
                )
                stress.append(self.state[k]["Stress"][0, 0])
        self.axial = np.array(axial, dtype=np.float64)
        return np.array(stress)

    def check_state(self, sim, rtol=CONSTITUTIVE_RTOL):
        """Compare the stored history of every element with its point reference."""
        observed = {
            name: sim.fields.to_original_numpy(name)
            for name in ("Stress", "Strain", "El_Temp", *_GTN_FIELDS)
        }
        for k, owner in enumerate(self.owners):
            card, state = self.cards[owner], self.state[k]
            np.testing.assert_allclose(
                observed["Strain"][k], np.broadcast_to(_axial(self.axial[k]), (8, 6)), atol=1e-14
            )
            if card.GTN is not None:
                for name in _GTN_FIELDS:
                    scale = max(abs(state[name]), 1e-30)
                    np.testing.assert_allclose(
                        observed[name][k] / scale, state[name] / scale, rtol=rtol, atol=1e-9
                    )
                np.testing.assert_allclose(
                    observed["El_Temp"][k] - _T0, state["El_Temp"] - _T0, rtol=10 * rtol, atol=1e-12
                )
            elif card.type == "Elastic":
                for name in ("PEEQ", "EPrate", "VolFrc", "Fstar", "Hydro"):
                    np.testing.assert_array_equal(observed[name][k], 0.0, err_msg=name)
                np.testing.assert_array_equal(observed["El_Temp"][k], _T0)
            else:
                np.testing.assert_allclose(
                    observed["PEEQ"][k], state["PEEQ"][0, 0], rtol=rtol, atol=1e-14
                )
                for name in ("VolFrc", "Fstar", "Hydro"):
                    np.testing.assert_array_equal(observed[name][k], 0.0, err_msg=name)
        return observed


_MIXED_RUNS: dict[tuple, dict[str, np.ndarray]] = {}
_OWNER_CASES = [
    ((_E_ID, _G_ID, _E_ID), "global", "hex8"),
    ((_E_ID, _G_ID, _E_ID), "adaptive", "hex8"),
    ((_P_ID, _G_ID, _P_ID), "global", "hex8"),
    ((_P_ID, _G_ID, _P_ID), "compact", "hex8"),
    ((_E_ID, _G_ID, _P_ID, _G2_ID), "global", "hex20"),
    ((_E_ID, _G_ID, _P_ID, _G2_ID), "adaptive", "hex20"),
]
_OWNER_IDS = [
    "elastic_gtn_elastic",
    "elastic_gtn_elastic_partial_rows",
    "powerlaw_gtn_powerlaw",
    "powerlaw_gtn_powerlaw_partial_rows",
    "hex20_elastic_gtn_powerlaw_gtn",
    "hex20_elastic_gtn_powerlaw_gtn_partial_rows",
]


def _mixed(tmp_path, owners, layout, element):
    """Run the prescribed column, checking every element against its point reference."""
    key = (owners, layout, element)
    if key in _MIXED_RUNS:
        return _MIXED_RUNS[key]
    cards = {owner: _CARDS[owner] for owner in dict.fromkeys(owners)}
    sim = _column(tmp_path / f"{layout}_{element}", cards, owners, layout=layout, element=element)
    op = sim.components.fe_operators["mechanical"]
    assert isinstance(op, GroupedMechanicalOperator)
    assert sim.element.nGP == 8 and sim.element.nverts == (20 if element == "hex20" else 8)
    for sub in op.group_operators:
        integrator = sub.integrator
        assert integrator._formulation == "small_strain"
        elements = (
            integrator._group_elem.to_numpy()
            if isinstance(integrator, ElasticIntegrator)
            else integrator._group_elem_host
        )
        (owner,) = {owners[e] for e in elements}
        assert isinstance(integrator, GroupedExplicitGTNIntegrator) is (owner in (_G_ID, _G2_ID))
    n_gtn = sum(owner in (_G_ID, _G2_ID) for owner in owners)
    n_plastic = sum(owner != _E_ID for owner in owners)
    partial = layout != "global"
    assert sim.fields.metadata.mode == ("compact" if partial else "global")
    assert sim.fields.VolFrc.shape == ((n_gtn if partial else len(owners)), 8)
    assert sim.fields.PEEQ.shape == ((n_plastic if partial else len(owners)), 8)

    config_cards = {card.id: card for card in sim.config.materials}
    references = _PointReferences(config_cards, owners, _DT)
    sim.strategy.initialize()
    margins = {}
    for step in range(1, _STEPS + 1):
        _step(sim)
        stress = references.advance(np.full(len(owners), _STRAIN * step))
        observed = references.check_state(sim)
        scale = np.abs(stress).max()
        np.testing.assert_allclose(
            observed["Stress"] / scale,
            np.broadcast_to(stress[:, None, :], observed["Stress"].shape) / scale,
            rtol=0,
            atol=CONSTITUTIVE_RTOL,
        )
        # Owner-swap margin: the point references of any two cards at the same strain.
        for i, first in enumerate(owners):
            for k, second in enumerate(owners):
                if first < second:
                    gap = float(np.abs(stress[i] - stress[k]).max() / scale)
                    margins[(first, second)] = max(margins.get((first, second), 0.0), gap)
    gtn_rows = [k for k, owner in enumerate(owners) if owner in (_G_ID, _G2_ID)]
    assert np.all(observed["PEEQ"][gtn_rows] > 0)
    assert np.all(
        observed["VolFrc"][gtn_rows].min(axis=1)
        > [config_cards[owners[k]].GTN.initial_void_fraction for k in gtn_rows]
    )
    assert margins and min(margins.values()) > 1e-3, margins
    state = {name: sim.fields.to_original_numpy(name) for name in ("Stress", "Strain", "El_Temp")}
    state.update({name: observed[name] for name in _GTN_FIELDS})
    _MIXED_RUNS[key] = (state, margins)
    return _MIXED_RUNS[key]


@pytest.mark.parametrize(("owners", "layout", "element"), _OWNER_CASES, ids=_OWNER_IDS)
def test_small_strain_elements_match_their_point_reference(
    tmp_path, record_property, owners, layout, element
):
    """GTN, Elastic and PowerLaw elements each follow the independent return of their card."""
    _state, margins = _mixed(tmp_path, owners, layout, element)
    record_property("swap_margin", min(margins.values()))
    print("owner-swap margins", margins)


@pytest.mark.parametrize(
    ("owners", "layout", "element"),
    [case for case in _OWNER_CASES if case[1] != "global"],
    ids=[name for name, case in zip(_OWNER_IDS, _OWNER_CASES, strict=True) if case[1] != "global"],
)
def test_small_strain_partial_rows_match_the_global_layout(tmp_path, owners, layout, element):
    """State stored on its owners advances as the state stored on every element."""
    partial, _ = _mixed(tmp_path, owners, layout, element)
    reference, _ = _mixed(tmp_path, owners, "global", element)
    exact = ti.lang.impl.current_cfg().arch == ti.arm64
    for name, value in reference.items():
        if exact:
            np.testing.assert_array_equal(partial[name], value, err_msg=name)
        else:
            budget = 8 * np.spacing(np.abs(value).max())
            np.testing.assert_allclose(partial[name], value, rtol=0, atol=budget, err_msg=name)


# ---------------------------------------------------------------------------------------------
# Free nodes
# ---------------------------------------------------------------------------------------------
_FREE_DT, _FREE_STEPS, _FREE_END = 0.03, 60, 0.03
_FREE_OWNERS = (_E_ID, _G_ID, _E_ID)


def _free_column(directory, layout, element):
    total = _FREE_STEPS * _FREE_DT
    dirichlet = [
        _HELD,
        {"field": "displacement", "region": "z0", "components": ["z"], "value": 0.0},
        {
            "field": "displacement",
            "region": "z3",
            "components": ["z"],
            "value": _ramp(_FREE_END, total),
        },
    ]
    return _column(
        directory,
        {_E_ID: _ELASTIC, _G_ID: _GTN},
        _FREE_OWNERS,
        layout=layout,
        element=element,
        dirichlet=dirichlet,
        time={"total": total, "dt": _FREE_DT},
    )


@pytest.mark.parametrize("layout", ["global", "adaptive"], ids=["global", "partial_rows"])
def test_free_planes_match_point_references_and_nodal_force(tmp_path, record_property, layout):
    """Elastic, GTN and Elastic HEX8 elements share free planes on the explicit route.

    Only the end planes are prescribed. The planes stay flat, so each element is in uniaxial
    strain given by its two planes: the GTN element follows the NumPy Aravas return and the
    Elastic ones Hooke's law at the observed strains, and the nodal force, the lumped mass and
    the acceleration of the free planes follow from those stresses.
    """
    sim = _free_column(tmp_path, layout, "hex8")
    # The reference resolves each plastic onset to round-off; the law's own stops (1e-6 on the
    # residual, 1e-10 on the increment) would dominate the first small plastic increments.
    # Set on the law object before its kernels compile; the library defaults are untouched.
    (law,) = (
        sub.integrator._constit
        for sub in sim.components.fe_operators["mechanical"].group_operators
        if isinstance(sub.integrator, GroupedExplicitGTNIntegrator)
    )
    law._tol_res_default, law._tol_inc_default = 1e-12, 1e-15
    assert sim.fields.metadata.mode == ("global" if layout == "global" else "compact")
    assert sim.fields.VolFrc.shape == ((3 if layout == "global" else 1), 8)
    cards = {card.id: card for card in sim.config.materials}
    position = sim.position.to_numpy()
    connectivity = sim.ICON.to_numpy()
    grads = hex8_gradients(position, connectivity)
    volume = np.full((3, 8), 1.0 / 8.0)
    sim.strategy.initialize()
    density = np.array([cards[owner].Elastic.rho for owner in _FREE_OWNERS])
    mass = np.zeros(len(position))
    np.add.at(mass, connectivity.ravel(), np.repeat(density / 8.0, 8))
    np.testing.assert_allclose(sim.Mass.to_numpy(), mass, rtol=1e-12)

    z = position[:, 2]
    free = (z > 0.0) & (z < 3.0)
    references = _PointReferences(cards, _FREE_OWNERS, _FREE_DT)
    worst_swap = 0.0
    for _ in range(_FREE_STEPS):
        _step(sim, _FREE_DT)
        displacement = sim.Displacement.to_numpy()
        strain = small_strain(displacement, connectivity, grads)
        axial = strain[:, 0, 2]
        # Flat planes: one axial strain per element and nothing else.
        expected_strain = np.zeros_like(strain)
        expected_strain[..., 2] = axial[:, None]
        np.testing.assert_allclose(strain, expected_strain, atol=1e-13)
        stress = references.advance(axial)
        observed = references.check_state(sim)
        scale = np.abs(stress).max()
        np.testing.assert_allclose(
            observed["Stress"] / scale,
            np.broadcast_to(stress[:, None, :], (3, 8, 6)) / scale,
            rtol=0,
            atol=CONSTITUTIVE_RTOL,
        )
        tensors = hex20.tensor(np.broadcast_to(stress[:, None, :], (3, 8, 6)))
        force = hex20.internal_force(
            len(position), connectivity, grads, volume, np.ones(8), tensors
        )
        force_scale = np.abs(force[:, 2]).max()
        np.testing.assert_allclose(
            sim.Force.to_numpy()[free, 2] / force_scale,
            force[free, 2] / force_scale,
            rtol=0,
            atol=2 * CONSTITUTIVE_RTOL,
        )
        acceleration = -force[free, 2] / mass[free]
        np.testing.assert_allclose(
            sim.Acceleration.to_numpy()[free, 2] / np.abs(acceleration).max(),
            acceleration / np.abs(acceleration).max(),
            rtol=0,
            atol=2 * CONSTITUTIVE_RTOL,
        )
        # The Elastic elements with the GTN card's moduli, and the GTN element as Elastic.
        other = np.array(
            [
                _hooke(cards[_G_ID], _axial(axial[0])),
                _hooke(cards[_E_ID], _axial(axial[1])),
                _hooke(cards[_G_ID], _axial(axial[2])),
            ]
        )
        worst_swap = max(worst_swap, float(np.abs(other - stress).max() / scale))
    assert references.state[1]["PEEQ"] > 0.0
    assert references.state[1]["VolFrc"] > cards[_G_ID].GTN.initial_void_fraction
    record_property("swap_margin", worst_swap)
    print("owner-swap margin", worst_swap)
    assert worst_swap > 1e-3


@pytest.mark.parametrize("layout", ["global", "adaptive"], ids=["global", "partial_rows"])
def test_hex20_free_nodes_match_numpy_element(tmp_path, record_property, layout):
    """Elastic, GTN and Elastic HEX20 elements share free nodes on the explicit route.

    The strain is not uniform inside an element here. A NumPy HEX20 element rebuilds the
    strain at the stress points from the nodal displacement, Hooke's stress of the Elastic
    elements, the nodal force of the stored stress and, with the HRZ mass on the 27-point
    rule, the acceleration of the free nodes. The GTN element's own return is referenced on
    the prescribed columns and on the HEX8 free column; here its stored stress enters the
    force.
    """
    sim = _free_column(tmp_path, layout, "hex20")
    partial = layout != "global"
    assert sim.fields.metadata.mode == ("compact" if partial else "global")
    assert sim.fields.Force_snapshot.shape == ((1 if partial else 3), 8, 20, 3)
    cards = {card.id: card for card in sim.config.materials}
    position = sim.position.to_numpy()
    connectivity = sim.ICON.to_numpy()
    points = sim.element.GPs.to_numpy()
    grads, det = hex20.gradients(position, connectivity, points[:, :3])
    sim.strategy.initialize()
    density = np.array([cards[owner].Elastic.rho for owner in _FREE_OWNERS])
    mass = hex20.mass(position, connectivity, density)
    np.testing.assert_allclose(sim.Mass.to_numpy(), mass, rtol=1e-12)

    z = position[:, 2]
    free = (z > 0.0) & (z < 3.0)
    elastic_rows = [0, 2]
    worst_swap = 0.0
    for _ in range(_FREE_STEPS):
        _step(sim, _FREE_DT)
        displacement = sim.Displacement.to_numpy()
        strain = hex20.small_strain(displacement, connectivity, grads)
        stress = sim.fields.to_original_numpy("Stress")
        np.testing.assert_allclose(sim.fields.to_original_numpy("Strain"), strain, atol=1e-13)
        scale = np.abs(stress).max()
        elastic = _hooke(cards[_E_ID], strain[elastic_rows])
        np.testing.assert_allclose(
            stress[elastic_rows] / scale, elastic / scale, rtol=0, atol=1e-10
        )
        # The Elastic elements with the GTN card's moduli instead.
        other = _hooke(cards[_G_ID], strain[elastic_rows])
        worst_swap = max(worst_swap, float(np.abs(other - elastic).max() / scale))
        force = hex20.internal_force(
            len(position), connectivity, grads, det, points[:, 3], hex20.tensor(stress)
        )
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
    assert sim.fields.to_original_numpy("PEEQ")[1].max() > 0.0
    record_property("swap_margin", worst_swap)
    print("owner-swap margin", worst_swap)
    assert worst_swap > 1e-3


# ---------------------------------------------------------------------------------------------
# Deletion and refusals
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("layout", "element"),
    [("global", "hex8"), ("adaptive", "hex8"), ("adaptive", "hex20")],
    ids=["global", "partial_rows", "hex20_partial_rows"],
)
def test_deleted_gtn_element_beside_elastic_elements(tmp_path, layout, element):
    """A GTN element vanishes and its force ramps out; the Elastic elements beside it keep
    Hooke's stress of their prescribed strain and the nodal mass is kept."""
    owners = (_E_ID, _G_ID, _E_ID)
    sim = _column(
        tmp_path,
        {_E_ID: _ELASTIC, _G_ID: _GTN_FAILING},
        owners,
        layout=layout,
        element=element,
        time={"total": 4 * _DT, "dt": _DT},
    )
    sim.strategy.initialize()
    mass = sim.Mass.to_numpy().copy()
    _step(sim)
    first = {
        name: sim.fields.to_original_numpy(name)
        for name in ("Frac", "is_vanished", "ramp_counter", "Force_snapshot")
    }
    np.testing.assert_array_equal(first["Frac"], [0, 8, 0])
    np.testing.assert_array_equal(first["is_vanished"][:, 0], [0, 2, 0])
    np.testing.assert_array_equal(first["ramp_counter"][:, 0], [0.0, 3.0, 0.0])
    assert np.any(first["Force_snapshot"][1] != 0.0)
    np.testing.assert_array_equal(first["Force_snapshot"][[0, 2]], 0.0)
    _step(sim)
    _step(sim)
    stress = sim.fields.to_original_numpy("Stress")
    elastic = _hooke(sim.config.materials[0], _axial(3 * _STRAIN))
    assert sim.config.materials[0].id == _E_ID
    np.testing.assert_allclose(
        stress[[0, 2]] / np.abs(elastic).max(),
        np.broadcast_to(elastic, (2, 8, 6)) / np.abs(elastic).max(),
        rtol=0,
        atol=1e-10,
    )
    np.testing.assert_array_equal(stress[1], 0.0)
    np.testing.assert_array_equal(sim.fields.to_original_numpy("ramp_counter")[1], 1.0)
    np.testing.assert_allclose(
        sim.fields.to_original_numpy("Force_snapshot")[1],
        first["Force_snapshot"][1] / 3.0,
        rtol=1e-12,
        atol=0,
    )
    np.testing.assert_array_equal(sim.Mass.to_numpy(), mass)


def test_small_strain_gtn_outside_the_grouped_routes_is_refused(tmp_path):
    """Small strain exists on the per-card GTN integrators of explicit and quasi-static runs."""
    message = r"requires physics\.mechanics\.formulation='total_lagrangian'"
    with pytest.raises((ConfigError, ValueError, RuntimeError), match=message):
        _column(tmp_path / "single", {1: _GTN}, (1, 1, 1))
    with pytest.raises((ConfigError, ValueError, RuntimeError), match=message):
        _column(
            tmp_path / "implicit_dynamic",
            {_E_ID: _ELASTIC, _G_ID: _GTN},
            (_E_ID, _G_ID, _E_ID),
            analysis="implicit_dynamic",
            damage={"enabled": True, "model": "gtn"},
            mechanical={"rtol": 1e-10, "atol": 1e-10, "load_predictor": "none"},
        )
