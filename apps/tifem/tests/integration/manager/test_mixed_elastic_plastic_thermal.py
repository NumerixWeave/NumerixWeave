"""Temperature in a grouped run of Elastic and plastic cards.

Two couplings, each on a column whose every node follows a prescribed axial ramp with the
lateral motion held, so every element is in uniaxial strain and depends on its own card:

* Thermal eigenstrain with the thermal PDE off. Each group expands with its own card's
  coefficient and stress-free temperature, driven by the adiabatic Gauss-point temperature.
  An Elastic element never heats, so its stress is Hooke's law of the mechanical strain at the
  initial temperature, checked in closed form; the plastic elements match the one-card run of
  their owner.
* Staggered thermal PDE without an eigenstrain. Heat conducts through every element with its
  owner's conductivity and capacity; only the plastic group produces heat, and its return map
  reads the conducted temperature (thermal softening). The nodal temperature of every step is
  checked against a backward-Euler, lumped-capacity solution of the 1-D column driven by the
  plastic work of the step.
* Both together: each group expands with its own card's coefficient, driven by the conducted
  nodal temperature. The temperature is checked against the same conduction column, the
  Elastic stress against Hooke's law at each Gauss point's conducted temperature, and the
  plastic stress against the independent PowerLaw point reference fed with the mechanical
  strain (total less the card's eigenstrain) and the conducted temperature.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest
from _helpers.layered_column import column_manager
from _helpers.powerlaw_reference import CONSTITUTIVE_RTOL, advance_powerlaw, initial_state

from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

_DT, _STRAIN, _T0 = 0.01, 0.004, 300.0
_E, _P = 7, 101
_ELASTIC = {
    "type": "Elastic",
    "Elastic": {"E": 1.1e5, "nu": 0.21, "rho": 6000.0},
    "Thermal": {
        "thermal_expansion": 2.0e-4,
        "stress_free_temperature": 250.0,
        "specific_heat": 0.04,
        "conductivity": 6.0e3,
    },
}
_POWERLAW = {
    "type": "PowerLawModel",
    "Elastic": {"E": 2.0e5, "nu": 0.3, "rho": 5000.0},
    "Plastic": {
        "sigma0": 160.0,
        "eps0": 1e-3,
        "n": 0.3,
        "edot0": 1.0,
        "m": 0.02,
        "k": 0.3,
        "T_melt": 1800.0,
    },
    "Thermal": {
        "thermal_expansion": 5.0e-5,
        "stress_free_temperature": 280.0,
        "specific_heat": 0.05,
        "QT_factor": 0.9,
        "conductivity": 2.5e4,
    },
}
_OWNERS = (_E, _P, _E)


def _without_expansion(card):
    card = deepcopy(card)
    card["Thermal"].pop("thermal_expansion")
    card["Thermal"].pop("stress_free_temperature")
    return card


def _column(directory, cards, owners, analysis, *, eigenstrain, thermal_pde):
    dirichlet = [{"field": "displacement", "region": "all", "components": ["x", "y"], "value": 0.0}]
    dirichlet += [
        {
            "field": "displacement",
            "region": f"z{level}",
            "components": ["z"],
            "value": {
                "type": "ramp",
                "start": 0.0,
                "end": 3.0 * _STRAIN * level,
                "t_start": 0.0,
                "t_end": 3 * _DT,
            },
        }
        for level in range(len(owners) + 1)
    ]
    time = {"total": 3 * _DT, "dt": _DT}
    mechanical = None
    solver = None
    if analysis == "explicit_dynamic":
        time["cfl_factor"] = 0.8
    else:
        mechanical = {"rtol": 1e-10, "atol": 1e-12, "load_predictor": "none"}
    thermal = {"enabled": thermal_pde, "initial_temperature": _T0}
    if thermal_pde:
        thermal["coupling"] = "staggered"
        mechanical["stagger_tol"] = 1e-10
        solver = {
            "thermal": {
                "type": "implicit",
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "rtol": 1e-13,
                "maxiter": 2000,
            },
            "damage": {"max_stagger": 30, "stagger_tol": 1e-12},
        }
    return column_manager(
        directory,
        cards,
        owners,
        analysis=analysis,
        formulation="small_strain",
        dirichlet=dirichlet,
        time=time,
        mechanical=mechanical,
        mechanics={"eigenstrains": ["thermal"]} if eigenstrain else None,
        thermal=thermal,
        solver=solver,
    )


def _advance(sim, check=None):
    strategy = sim.strategy
    strategy.initialize()
    for step in range(1, 4):
        result = strategy._advance()
        assert result.converged and result.dt == pytest.approx(_DT, rel=1e-12)
        strategy._time = result.time
        assert strategy._time == pytest.approx(step * _DT)
        if check is not None:
            check()


def _hooke(card, strain_zz, temperature=None):
    """Uniaxial-strain Cauchy stress (Voigt) of an isotropic card, less its free expansion."""
    young, nu = card["Elastic"]["E"], card["Elastic"]["nu"]
    shear = young / (2 * (1 + nu))
    lame = young * nu / ((1 + nu) * (1 - 2 * nu))
    bulk = lame + 2 * shear / 3
    thermal = 0.0
    if temperature is not None:
        expansion = card["Thermal"]
        thermal = (
            3
            * bulk
            * expansion["thermal_expansion"]
            * (temperature - expansion["stress_free_temperature"])
        )
    return np.array(
        [
            lame * strain_zz - thermal,
            lame * strain_zz - thermal,
            (lame + 2 * shear) * strain_zz - thermal,
        ]
        + [0.0] * 3
    )


@pytest.mark.parametrize("analysis", ["quasi_static", "explicit_dynamic"])
def test_each_group_expands_with_its_own_card(tmp_path, record_property, analysis):
    cards = {_E: _ELASTIC, _P: _POWERLAW}
    grouped = _column(
        tmp_path / "grouped", cards, _OWNERS, analysis, eigenstrain=True, thermal_pde=False
    )
    assert isinstance(grouped.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    start = grouped.fields.to_original_numpy("El_Temp")
    np.testing.assert_array_equal(start, _T0)
    _advance(grouped)
    names = ("Stress", "PEEQ", "El_Temp")
    observed = {name: grouped.fields.to_original_numpy(name) for name in names}

    single = _column(
        tmp_path / "single",
        {1: _POWERLAW},
        (1, 1, 1),
        analysis,
        eigenstrain=True,
        thermal_pde=False,
    )
    _advance(single)
    plastic = {name: single.fields.to_original_numpy(name) for name in names}

    strain = 3.0 * _STRAIN
    elastic = _hooke(_ELASTIC, strain, _T0)
    swapped = _hooke({"Elastic": _ELASTIC["Elastic"], "Thermal": _POWERLAW["Thermal"]}, strain, _T0)
    scale = np.abs(elastic).max()
    # owner-swap margin of the expansion parameters
    record_property("swap_margin", float(np.abs(elastic - swapped).max() / scale))
    assert np.abs(elastic - swapped).max() > 1e-3 * scale
    assert np.abs(elastic - _hooke(_ELASTIC, strain)).max() > 1e-3 * scale
    rows = {owner: np.flatnonzero(np.asarray(_OWNERS) == owner) for owner in (_E, _P)}
    np.testing.assert_allclose(
        observed["Stress"][rows[_E]] / scale,
        np.broadcast_to(elastic, observed["Stress"][rows[_E]].shape) / scale,
        rtol=0,
        atol=1e-10,
    )
    np.testing.assert_array_equal(observed["PEEQ"][rows[_E]], 0.0)
    np.testing.assert_array_equal(observed["El_Temp"][rows[_E]], _T0)
    for name in names:
        value = plastic[name][rows[_P]]
        reference_scale = max(np.abs(value).max(), 1e-30)
        np.testing.assert_allclose(
            observed[name][rows[_P]] / reference_scale,
            value / reference_scale,
            rtol=0,
            atol=1e-10,
            err_msg=name,
        )
    assert observed["PEEQ"][rows[_P]].min() > 0
    assert observed["El_Temp"][rows[_P]].min() > _T0
    stress_scale = max(np.abs(plastic["Stress"]).max(), scale)
    assert np.abs(plastic["Stress"][rows[_E]] - elastic).max() > 1e-3 * stress_scale


def _thermal_system(cards, owners):
    """Lumped capacity and backward-Euler matrix of the 1-D column, one DOF per level."""
    ndof = len(owners) + 1
    capacity = np.zeros(ndof)
    stiffness = np.zeros((ndof, ndof))
    for e, owner in enumerate(owners):
        card = cards[owner]
        rho = card["Elastic"]["rho"]
        rows = np.s_[e : e + 2]
        capacity[rows] += rho * card["Thermal"]["specific_heat"] / 2.0
        stiffness[rows, rows] += card["Thermal"]["conductivity"] * np.array([[1, -1], [-1, 1]])
    return capacity, np.diag(capacity) + _DT * stiffness


def _von_mises(s):
    sxx, syy, szz, s4, s5, s6 = (s[..., i] for i in range(6))
    return np.sqrt(
        0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2)
        + 3.0 * (s4**2 + s5**2 + s6**2)
    )


def test_heat_conducts_across_the_elastic_layers(tmp_path, record_property):
    """Conduction, plastic heating and thermal softening in one quasi-static stagger."""
    cards = {_E: _without_expansion(_ELASTIC), _P: _without_expansion(_POWERLAW)}
    sim = _column(
        tmp_path / "grouped", cards, _OWNERS, "quasi_static", eigenstrain=False, thermal_pde=True
    )
    assert isinstance(sim.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    assert set(sim.components.fe_operators) == {"mechanical", "thermal"}
    levels = np.rint(sim.position.to_numpy()[:, 2]).astype(int)
    fraction = 0.5 * (1.0 + sim.element.GPs.to_numpy()[:, 2])
    weight = sim.Vol0.to_numpy() * sim.element.GPs.to_numpy()[:, 3]
    capacity, effective = _thermal_system(cards, _OWNERS)
    swapped_capacity, swapped_effective = _thermal_system({_E: cards[_P], _P: cards[_E]}, _OWNERS)
    heating = np.array(
        [cards[o]["Thermal"].get("QT_factor", 0.0) if o == _P else 0.0 for o in _OWNERS]
    )[:, None]
    rows_e = np.flatnonzero(np.asarray(_OWNERS) == _E)
    state = {
        "T": np.full(4, _T0),
        "swap": np.full(4, _T0),
        "peeq": sim.PEEQ.to_numpy(),
        "margin": 0.0,
    }

    def check():
        peeq = sim.PEEQ.to_numpy()
        power = heating * _von_mises(sim.Stress.to_numpy()) * (peeq - state["peeq"]) / _DT
        source = sim.Heat_Source.to_numpy()
        np.testing.assert_array_equal(source[rows_e], 0.0)
        np.testing.assert_allclose(source, power, rtol=5e-8, atol=1e-9 * np.abs(power).max())
        load = np.zeros(4)
        for e, local in enumerate(power * weight):
            load[e] += np.dot(1.0 - fraction, local)
            load[e + 1] += np.dot(fraction, local)
        state["T"] = np.linalg.solve(effective, capacity * state["T"] + _DT * load)
        state["swap"] = np.linalg.solve(
            swapped_effective, swapped_capacity * state["swap"] + _DT * load
        )
        rise = np.abs(state["T"] - _T0).max()
        state["margin"] = max(state["margin"], np.abs(state["swap"] - state["T"]).max() / rise)
        np.testing.assert_allclose(
            sim.Temperature.to_numpy(), state["T"][levels], rtol=0, atol=1e-9 * rise
        )
        gp = np.stack(
            [(1.0 - fraction) * state["T"][e] + fraction * state["T"][e + 1] for e in range(3)]
        )
        for name in ("T_GP", "El_Temp", "El_Temp0"):
            np.testing.assert_allclose(
                sim.fields.to_original_numpy(name), gp, rtol=0, atol=1e-9 * rise, err_msg=name
            )
        state["peeq"] = peeq

    _advance(sim, check)
    record_property("swap_margin", state["margin"])
    assert state["margin"] > 1e-3
    # Heat reached the Elastic layers, which make none of their own.
    assert sim.Temperature.to_numpy()[levels == 0].min() > _T0
    peeq = sim.fields.to_original_numpy("PEEQ")
    assert peeq[1].min() > 0 and np.all(peeq[rows_e] == 0.0)
    elastic = _hooke(cards[_E], 3.0 * _STRAIN)
    stress = sim.fields.to_original_numpy("Stress")[rows_e]
    np.testing.assert_allclose(
        stress / np.abs(elastic).max(),
        np.broadcast_to(elastic, stress.shape) / np.abs(elastic).max(),
        rtol=0,
        atol=1e-10,
    )


def test_eigenstrains_follow_the_conducted_temperature(tmp_path, record_property):
    """Thermal eigenstrain in both kinds of group, driven by the staggered thermal PDE.

    Every mechanical pass reads the nodal temperature of the previous thermal pass; with the
    stagger converged to 1e-12 that is the step's conducted temperature. An Elastic element
    (total form) carries ``C (eps - alpha (T - T_sf))`` at its Gauss-point temperature. A
    plastic element (rate form) receives the eigenstrain increment ``alpha (T_n - T_{n-1})``,
    starting from its card's stress-free temperature, and softens with the start-of-step
    temperature.
    """
    cards = {_E: _ELASTIC, _P: _POWERLAW}
    sim = _column(
        tmp_path / "grouped", cards, _OWNERS, "quasi_static", eigenstrain=True, thermal_pde=True
    )
    assert isinstance(sim.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    assert set(sim.components.fe_operators) == {"mechanical", "thermal"}
    config_cards = {card.id: card for card in sim.config.materials}
    levels = np.rint(sim.position.to_numpy()[:, 2]).astype(int)
    fraction = 0.5 * (1.0 + sim.element.GPs.to_numpy()[:, 2])
    weight = sim.Vol0.to_numpy() * sim.element.GPs.to_numpy()[:, 3]
    capacity, effective = _thermal_system(cards, _OWNERS)
    swapped_capacity, swapped_effective = _thermal_system({_E: cards[_P], _P: cards[_E]}, _OWNERS)
    rows_e = np.flatnonzero(np.asarray(_OWNERS) == _E)
    row_p = int(np.flatnonzero(np.asarray(_OWNERS) == _P)[0])
    heating = np.where(np.asarray(_OWNERS) == _P, _POWERLAW["Thermal"]["QT_factor"], 0.0)[:, None]
    alpha_p = _POWERLAW["Thermal"]["thermal_expansion"]
    plastic_state = initial_state(np.zeros((1, 8)), np.full((1, 8), _T0))
    eig_start = np.full(8, _POWERLAW["Thermal"]["stress_free_temperature"])
    state = {
        "T": np.full(4, _T0),
        "swap": np.full(4, _T0),
        "peeq": sim.PEEQ.to_numpy(),
        "mechanical": np.zeros((1, 8, 6)),
        "step": 0,
        "margin_T": 0.0,
        "margin_stress": 0.0,
    }

    def check():
        nonlocal plastic_state, eig_start
        state["step"] += 1
        peeq = sim.PEEQ.to_numpy()
        stress = sim.Stress.to_numpy()
        power = heating * _von_mises(stress) * (peeq - state["peeq"]) / _DT
        np.testing.assert_array_equal(sim.Heat_Source.to_numpy()[rows_e], 0.0)
        load = np.zeros(4)
        for e, local in enumerate(power * weight):
            load[e] += np.dot(1.0 - fraction, local)
            load[e + 1] += np.dot(fraction, local)
        state["T"] = np.linalg.solve(effective, capacity * state["T"] + _DT * load)
        state["swap"] = np.linalg.solve(
            swapped_effective, swapped_capacity * state["swap"] + _DT * load
        )
        rise = np.abs(state["T"] - _T0).max()
        state["margin_T"] = max(state["margin_T"], np.abs(state["swap"] - state["T"]).max() / rise)
        np.testing.assert_allclose(
            sim.Temperature.to_numpy(), state["T"][levels], rtol=0, atol=1e-9 * rise
        )
        gp = np.stack(
            [(1.0 - fraction) * state["T"][e] + fraction * state["T"][e + 1] for e in range(3)]
        )
        strain = 3.0 * _STRAIN * state["step"] / 3
        original = sim.fields.to_original_numpy("Stress")

        # Elastic layers: Hooke's law at each Gauss point's conducted temperature.
        for row in rows_e:
            expected = np.stack([_hooke(_ELASTIC, strain, t) for t in gp[row]])
            swapped = np.stack(
                [
                    _hooke(
                        {"Elastic": _ELASTIC["Elastic"], "Thermal": _POWERLAW["Thermal"]}, strain, t
                    )
                    for t in gp[row]
                ]
            )
            scale = np.abs(expected).max()
            np.testing.assert_allclose(original[row] / scale, expected / scale, rtol=0, atol=1e-8)
            state["margin_stress"] = max(
                state["margin_stress"], np.abs(swapped - expected).max() / scale
            )

        # Plastic layer: point reference on the mechanical strain, softening at the start
        # temperature of the step.
        eig_increment = alpha_p * (gp[row_p] - eig_start)
        increment = np.zeros((1, 8, 6))
        increment[0, :, 2] = _STRAIN
        increment[0, :, :3] -= eig_increment[:, None]
        state["mechanical"] = state["mechanical"] + increment
        plastic_state = advance_powerlaw(
            plastic_state, state["mechanical"], _DT, config_cards, (_P,)
        )
        reference = plastic_state["Stress"][0]
        scale = np.abs(reference).max()
        np.testing.assert_allclose(
            original[row_p] / scale, reference / scale, rtol=0, atol=10 * CONSTITUTIVE_RTOL
        )
        np.testing.assert_allclose(
            sim.fields.to_original_numpy("PEEQ")[row_p],
            plastic_state["PEEQ"][0],
            rtol=CONSTITUTIVE_RTOL,
            atol=1e-14,
        )
        # The next step's return map softens with this step's conducted temperature.
        plastic_state["El_Temp"] = gp[row_p][None, :].copy()
        eig_start = gp[row_p].copy()
        state["peeq"] = peeq

    _advance(sim, check)
    assert sim.fields.to_original_numpy("PEEQ")[row_p].min() > 0
    assert sim.Temperature.to_numpy()[levels == 0].min() > _T0
    record_property("swap_margin_temperature", state["margin_T"])
    record_property("swap_margin_elastic_stress", state["margin_stress"])
    assert state["margin_T"] > 1e-3 and state["margin_stress"] > 1e-3
