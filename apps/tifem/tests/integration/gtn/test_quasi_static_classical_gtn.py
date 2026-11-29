"""Classical GTN on quasi-static Newton steps, beside Elastic and plastic cards.

Each GTN card runs the implicit residual of the GTN integrator over its own elements, read
from the committed state, in total Lagrangian or in small strain; a card without a damage
law runs its own integrator. Element deletion does not act on implicit steps. References:

* columns whose every node follows a prescribed axial ramp: a GTN element against the
  independent NumPy Aravas return, an Elastic element against the closed form of its law and
  a PowerLaw element against the one-card run of its card, on HEX8 and HEX20, in the global
  layout and with the GTN and plastic state on their owners;
* a series bar with free interior nodes, solved by the Newton iteration, against the series
  solution built from the same point references (equal axial stress in every layer);
* a failed GTN trial: the step is cut, the accepted state restored and the run completes on
  the series solution of the steps it actually took.
"""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti
from _helpers.gtn_aravas_reference import reference as aravas
from _helpers.gtn_aravas_reference import seed as aravas_seed
from _helpers.layered_column import column_levels, column_manager
from scipy.optimize import brentq

from tifem.FE_integrators.FE_integrator_Disp_Elastic import (
    MechanicalIntegrator as ElasticIntegrator,
)
from tifem.FE_integrators.FE_integrator_Disp_GTN import GroupedImplicitGTNIntegrator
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
_CARDS = {_E_ID: _ELASTIC, _P_ID: _POWERLAW, _G_ID: _GTN, _G2_ID: _GTN_2}
_DAMAGE = {"enabled": True, "model": "gtn"}
_HELD = {"field": "displacement", "region": "all", "components": ["x", "y"], "value": 0.0}
_NEWTON = {"rtol": 1e-10, "atol": 1e-10, "load_predictor": "none", "maxiter": 40}
_RTOL = 2e-6
_SHARED = ("Stress", "Strain")
_PLASTIC_STATE = ("PEEQ", "El_Temp")
_GTN_STATE = ("VolFrc", "Hydro")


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
        "analysis": "quasi_static",
        "formulation": "total_lagrangian",
        "dirichlet": dirichlet,
        "time": {"total": _STEPS * _DT, "dt": _DT},
        "mechanical": _NEWTON,
        "damage": _DAMAGE,
        "allocation": layout,
        "element": element,
    }
    settings.update(options)
    return column_manager(directory, cards, owners, **settings)


def _is_gtn(owner):
    return owner in (_G_ID, _G2_ID)


def _lame(card):
    young, nu = card.Elastic.E, card.Elastic.nu
    return young * nu / ((1 + nu) * (1 - 2 * nu)), young / (2 * (1 + nu))


_TL, _SS = "total_lagrangian", "small_strain"


def _elastic_stress(card, axial, formulation=_TL):
    """Stress of an Elastic card under uniaxial strain: Hooke in small strain, the Cauchy
    stress of St.-Venant–Kirchhoff under the stretch 1 + axial in total Lagrangian."""
    lame, shear = _lame(card)
    if formulation == _SS:
        return np.array([lame * axial, lame * axial, (lame + 2 * shear) * axial, 0.0, 0.0, 0.0])
    stretch = 1 + axial
    green = 0.5 * (stretch**2 - 1)
    lateral = lame * green / stretch
    return np.array([lateral, lateral, stretch * (lame + 2 * shear) * green, 0.0, 0.0, 0.0])


def _advance(sim, steps=1):
    for _ in range(steps):
        result = sim.strategy._advance()
        assert result.converged
        sim.strategy._time = result.time
        sim.strategy._step_count = result.step
    return result


def _state(sim):
    names = (*_SHARED, *_PLASTIC_STATE, "EPrate", *_GTN_STATE)
    return {name: sim.fields.to_original_numpy(name) for name in names}


# One-card runs of a card without a damage law, reused across tests.
_SINGLE_RUNS: dict[tuple[int, str, str], list[dict[str, np.ndarray]]] = {}


def _single(tmp_path, card_id, element, formulation):
    key = (card_id, element, formulation)
    if key not in _SINGLE_RUNS:
        sim = _column(
            tmp_path / f"single_{card_id}_{element}",
            {1: _CARDS[card_id]},
            (1, 1, 1),
            element=element,
            formulation=formulation,
            damage=None,
        )
        assert not isinstance(sim.components.fe_operators["mechanical"], GroupedMechanicalOperator)
        sim.strategy.initialize()
        history = []
        for _ in range(_STEPS):
            _advance(sim)
            history.append(
                {name: sim.fields.to_original_numpy(name) for name in (*_SHARED, *_PLASTIC_STATE)}
            )
        _SINGLE_RUNS[key] = history
    return _SINGLE_RUNS[key]


_MIXED_RUNS: dict[tuple, tuple] = {}
_OWNER_CASES = [
    ((_E_ID, _G_ID, _E_ID), "global", "hex8", _TL),
    ((_E_ID, _G_ID, _E_ID), "adaptive", "hex8", _TL),
    ((_P_ID, _G_ID, _P_ID), "global", "hex8", _TL),
    ((_P_ID, _G_ID, _P_ID), "compact", "hex8", _TL),
    ((_E_ID, _G_ID, _P_ID, _G2_ID), "global", "hex20", _TL),
    ((_E_ID, _G_ID, _P_ID, _G2_ID), "adaptive", "hex20", _TL),
    ((_E_ID, _G_ID, _E_ID), "global", "hex8", _SS),
    ((_E_ID, _G_ID, _E_ID), "adaptive", "hex8", _SS),
    ((_P_ID, _G_ID, _P_ID), "global", "hex8", _SS),
    ((_P_ID, _G_ID, _P_ID), "compact", "hex8", _SS),
    ((_E_ID, _G_ID, _P_ID, _G2_ID), "global", "hex20", _SS),
    ((_E_ID, _G_ID, _P_ID, _G2_ID), "adaptive", "hex20", _SS),
]
_OWNER_IDS = [
    "elastic_gtn_elastic",
    "elastic_gtn_elastic_partial_rows",
    "powerlaw_gtn_powerlaw",
    "powerlaw_gtn_powerlaw_partial_rows",
    "hex20_elastic_gtn_powerlaw_gtn",
    "hex20_elastic_gtn_powerlaw_gtn_partial_rows",
    "small_strain_elastic_gtn_elastic",
    "small_strain_elastic_gtn_elastic_partial_rows",
    "small_strain_powerlaw_gtn_powerlaw",
    "small_strain_powerlaw_gtn_powerlaw_partial_rows",
    "small_strain_hex20_elastic_gtn_powerlaw_gtn",
    "small_strain_hex20_elastic_gtn_powerlaw_gtn_partial_rows",
]


def _mixed(tmp_path, owners, layout, element, formulation):
    """Run the prescribed column, checking every element against its reference each step."""
    key = (owners, layout, element, formulation)
    finite = formulation == _TL
    if key in _MIXED_RUNS:
        return _MIXED_RUNS[key]
    cards = {owner: _CARDS[owner] for owner in dict.fromkeys(owners)}
    sim = _column(
        tmp_path / f"{layout}_{element}",
        cards,
        owners,
        layout=layout,
        element=element,
        formulation=formulation,
    )
    op = sim.components.fe_operators["mechanical"]
    assert isinstance(op, GroupedMechanicalOperator)
    assert sim.element.nGP == 8 and sim.element.nverts == (20 if element == "hex20" else 8)
    for sub in op.group_operators:
        integrator = sub.integrator
        assert integrator._formulation == formulation
        elements = (
            integrator._group_elem.to_numpy()
            if isinstance(integrator, ElasticIntegrator)
            else integrator._group_elem_host
        )
        (owner,) = {owners[e] for e in elements}
        assert isinstance(integrator, GroupedImplicitGTNIntegrator) is _is_gtn(owner)
    n = len(owners)
    gtn_rows = [k for k, owner in enumerate(owners) if _is_gtn(owner)]
    plastic_rows = [k for k, owner in enumerate(owners) if owner != _E_ID]
    partial = layout != "global"
    assert sim.fields.metadata.mode == ("compact" if partial else "global")
    for name in ("VolFrc", "VolFrc0"):
        assert getattr(sim.fields, name).shape == ((len(gtn_rows) if partial else n), 8), name
    for name in ("PEEQ", "PEEQ0", "El_Temp0"):
        assert getattr(sim.fields, name).shape == ((len(plastic_rows) if partial else n), 8), name
    np.testing.assert_array_equal(
        sim.fields.owner_masks["gtn_state_owner"], [_is_gtn(owner) for owner in owners]
    )

    config_cards = {card.id: card for card in sim.config.materials}
    dt = float(sim.dt_field[None]) if hasattr(sim, "dt_field") else _DT
    points = {k: aravas_seed(config_cards[owners[k]]) for k in gtn_rows}
    singles = {
        owner: _single(tmp_path, owner, element, formulation)
        for owner in set(owners)
        if owner == _P_ID
    }
    sim.strategy.initialize()
    margins = {}
    for step in range(1, _STEPS + 1):
        _advance(sim)
        dt = float(sim.dt_field[None])
        observed = _state(sim)
        axial, old_axial = _STRAIN * step, _STRAIN * (step - 1)
        expected = {}
        for k, owner in enumerate(owners):
            card = config_cards[owner]
            if _is_gtn(owner):
                points[k] = aravas(card, points[k], old_axial, axial, dt, finite=finite)
                expected[k] = np.asarray(points[k]["Stress"])
                for name in ("PEEQ", "VolFrc", "Hydro", "EPrate"):
                    scale = max(abs(points[k][name]), 1e-30)
                    np.testing.assert_allclose(
                        observed[name][k] / scale,
                        points[k][name] / scale,
                        rtol=_RTOL,
                        atol=1e-9,
                        err_msg=f"{owner} {name}",
                    )
                np.testing.assert_allclose(
                    observed["El_Temp"][k] - _T0,
                    points[k]["El_Temp"] - _T0,
                    rtol=10 * _RTOL,
                    atol=1e-12,
                )
                np.testing.assert_allclose(
                    observed["Strain"][k],
                    np.broadcast_to(points[k]["Strain"], (8, 6)),
                    atol=1e-13,
                )
            elif owner == _E_ID:
                expected[k] = _elastic_stress(card, axial, formulation)
                for name in ("PEEQ", "EPrate", "VolFrc", "Hydro"):
                    np.testing.assert_array_equal(observed[name][k], 0.0, err_msg=name)
                np.testing.assert_array_equal(observed["El_Temp"][k], _T0)
            else:
                single = singles[owner][step - 1]
                expected[k] = single["Stress"][0, 0]
                for name in _PLASTIC_STATE:
                    scale = max(np.abs(single[name]).max(), 1e-30)
                    np.testing.assert_allclose(
                        observed[name][k] / scale, single[name][0] / scale, rtol=0, atol=1e-10
                    )
                for name in _GTN_STATE:
                    np.testing.assert_array_equal(observed[name][k], 0.0, err_msg=name)
        scale = max(np.abs(value).max() for value in expected.values())
        for k, value in expected.items():
            np.testing.assert_allclose(
                observed["Stress"][k] / scale,
                np.broadcast_to(value, (8, 6)) / scale,
                rtol=0,
                atol=_RTOL,
                err_msg=f"element {k}",
            )
        for i, first in enumerate(owners):
            for k, second in enumerate(owners):
                if first < second:
                    gap = float(np.abs(expected[i] - expected[k]).max() / scale)
                    margins[(first, second)] = max(margins.get((first, second), 0.0), gap)
    assert np.all(observed["PEEQ"][gtn_rows] > 0)
    assert min(margins.values()) > 1e-3, margins
    _MIXED_RUNS[key] = (observed, margins)
    return _MIXED_RUNS[key]


@pytest.mark.parametrize(
    ("owners", "layout", "element", "formulation"), _OWNER_CASES, ids=_OWNER_IDS
)
def test_quasi_static_elements_match_their_reference(
    tmp_path, record_property, owners, layout, element, formulation
):
    """GTN, Elastic and PowerLaw elements each follow the reference of their own card."""
    _state_now, margins = _mixed(tmp_path, owners, layout, element, formulation)
    record_property("swap_margin", min(margins.values()))
    print("owner-swap margins", margins)


@pytest.mark.parametrize(
    ("owners", "layout", "element", "formulation"),
    [case for case in _OWNER_CASES if case[1] != "global"],
    ids=[name for name, case in zip(_OWNER_IDS, _OWNER_CASES, strict=True) if case[1] != "global"],
)
def test_quasi_static_partial_rows_match_the_global_layout(
    tmp_path, owners, layout, element, formulation
):
    """State stored on its owners advances as the state stored on every element."""
    partial, _ = _mixed(tmp_path, owners, layout, element, formulation)
    reference, _ = _mixed(tmp_path, owners, "global", element, formulation)
    exact = ti.lang.impl.current_cfg().arch == ti.arm64
    for name, value in reference.items():
        if exact:
            np.testing.assert_array_equal(partial[name], value, err_msg=name)
        else:
            budget = 8 * np.spacing(np.abs(value).max())
            np.testing.assert_allclose(partial[name], value, rtol=0, atol=budget, err_msg=name)


# ---------------------------------------------------------------------------------------------
# Series bar with free interior nodes
# ---------------------------------------------------------------------------------------------
# The bar stays on the rising branch of the GTN layer: past its stress peak the layer softens
# and a HEX20 element can localize between its two planes of stress points, which the
# uniform series solution does not describe.
_BAR_END, _BAR_STEPS = 0.018, 3
_BAR_OWNERS = (_E_ID, _G_ID, _E_ID)


def _series_step(cards, owners, state, old_gtn, end, dt, formulation=_TL):
    """One step of the uniaxial series bar: equal axial Cauchy stress in every layer (the
    lateral faces are held, so the axial first Piola–Kirchhoff stress is the Cauchy one) and
    layer stretches summing to the end displacement. Returns the layer strains and the GTN
    point state."""
    finite = formulation == _TL
    gtn_owner = next(owner for owner in owners if _is_gtn(owner))
    elastic_owner = next(owner for owner in owners if not _is_gtn(owner))
    n_gtn = owners.count(gtn_owner)
    n_elastic = len(owners) - n_gtn

    def elastic_strain(stress):
        return brentq(
            lambda eps: _elastic_stress(cards[elastic_owner], eps, formulation)[2] - stress,
            0.0,
            1.0,
            xtol=1e-16,
            rtol=1e-15,
        )

    def gap(eps):
        point = aravas(cards[gtn_owner], state, old_gtn, eps, dt, finite=finite)
        return n_gtn * eps + n_elastic * elastic_strain(point["Stress"][2]) - end

    eps_gtn = brentq(gap, old_gtn, end / n_gtn, xtol=1e-16, rtol=1e-15)
    point = aravas(cards[gtn_owner], state, old_gtn, eps_gtn, dt, finite=finite)
    eps_elastic = elastic_strain(point["Stress"][2])
    layers = np.array([eps_gtn if _is_gtn(owner) else eps_elastic for owner in owners])
    return layers, point, eps_gtn


def _bar(directory, layout, element, *, time=None, owners=_BAR_OWNERS, formulation=_TL):
    total = _BAR_STEPS * _DT
    dirichlet = [
        _HELD,
        {"field": "displacement", "region": "z0", "components": ["z"], "value": 0.0},
        {
            "field": "displacement",
            "region": f"z{len(owners)}",
            "components": ["z"],
            "value": _ramp(_BAR_END, total),
        },
    ]
    return _column(
        directory,
        {_E_ID: _ELASTIC, _G_ID: _GTN},
        owners,
        layout=layout,
        element=element,
        formulation=formulation,
        dirichlet=dirichlet,
        time={"total": total, "dt": _DT, "cutback": {"enabled": True}, **(time or {})},
    )


def _tighten(sim):
    """Converge the GTN return to round-off, so the Newton solution is compared at the
    tolerance of the equilibrium solve and not at the law's own 1e-6 residual stop. Set on the
    law object before its kernels compile; the library defaults are untouched."""
    (integrator,) = (
        sub.integrator
        for sub in sim.components.fe_operators["mechanical"].group_operators
        if isinstance(sub.integrator, GroupedImplicitGTNIntegrator)
    )
    integrator._constit._tol_res_default = 1e-12
    integrator._constit._tol_inc_default = 1e-15
    return integrator


def _check_bar(sim, cards, layers, point, formulation=_TL):
    z = sim.position.to_numpy()[:, 2]
    planes = np.concatenate(([0.0], np.cumsum(layers)))
    displacement = sim.Displacement.to_numpy()
    # Uniform in each layer, so a midside node sits halfway between its planes.
    np.testing.assert_allclose(
        displacement[:, 2] / _BAR_END,
        np.interp(z, np.arange(len(planes), dtype=float), planes) / _BAR_END,
        rtol=0,
        atol=1e-7,
    )
    np.testing.assert_allclose(displacement[:, :2], 0.0, atol=1e-14)
    observed = _state(sim)
    axial = point["Stress"][2]
    np.testing.assert_allclose(observed["Stress"][..., 2] / axial, 1.0, rtol=0, atol=1e-7)
    for name in ("PEEQ", "VolFrc", "Hydro"):
        np.testing.assert_allclose(
            observed[name][1], point[name], rtol=1e-6, atol=1e-12, err_msg=name
        )
    np.testing.assert_allclose(
        observed["Stress"][0],
        np.broadcast_to(_elastic_stress(cards[_E_ID], layers[0], formulation), (8, 6)),
        rtol=1e-7,
        atol=1e-9 * abs(axial),
    )
    return planes


@pytest.mark.parametrize(
    ("layout", "element", "formulation"),
    [
        ("global", "hex8", _TL),
        ("adaptive", "hex8", _TL),
        ("global", "hex20", _TL),
        ("adaptive", "hex20", _TL),
        ("global", "hex8", _SS),
        ("adaptive", "hex8", _SS),
        ("global", "hex20", _SS),
        ("adaptive", "hex20", _SS),
    ],
    ids=[
        "global",
        "partial_rows",
        "hex20_global",
        "hex20_partial_rows",
        "small_strain_global",
        "small_strain_partial_rows",
        "small_strain_hex20_global",
        "small_strain_hex20_partial_rows",
    ],
)
def test_series_bar_matches_independent_reference(
    tmp_path, record_property, layout, element, formulation
):
    """Elastic outer layers and a GTN middle layer share free interior nodes.

    Only the end planes are prescribed, so the Newton iteration finds the interface planes
    (and the midside nodes of HEX20) with the mixed tangent; the layer stretches, the common
    axial stress and the GTN state match the series solution, and the bar with the owners
    exchanged is far away from it.
    """
    sim = _bar(tmp_path, layout, element, formulation=formulation)
    _tighten(sim)
    assert sim.fields.metadata.mode == ("global" if layout == "global" else "compact")
    cards = {card.id: card for card in sim.config.materials}
    sim.strategy.initialize()
    state, swapped_state = aravas_seed(cards[_G_ID]), aravas_seed(cards[_G_ID])
    old_gtn = old_swapped = 0.0
    worst_swap = 0.0
    for step in range(1, _BAR_STEPS + 1):
        result = _advance(sim)
        assert result.time == pytest.approx(step * _DT)
        end = _BAR_END * step / _BAR_STEPS
        dt = float(sim.dt_field[None])
        layers, state, old_gtn = _series_step(
            cards, _BAR_OWNERS, state, old_gtn, end, dt, formulation
        )
        planes = _check_bar(sim, cards, layers, state, formulation)
        swapped_layers, swapped_state, old_swapped = _series_step(
            cards, (_G_ID, _E_ID, _G_ID), swapped_state, old_swapped, end, dt, formulation
        )
        swapped_planes = np.concatenate(([0.0], np.cumsum(swapped_layers)))
        worst_swap = max(worst_swap, float(np.abs(swapped_planes - planes).max() / _BAR_END))
    assert state["PEEQ"] > 0.0 and state["VolFrc"] > cards[_G_ID].GTN.initial_void_fraction
    record_property("swap_margin", worst_swap)
    print("owner-swap margin", worst_swap)
    assert worst_swap > 1e-3


@pytest.mark.parametrize("formulation", [_TL, _SS])
def test_failed_gtn_trial_cuts_the_step_and_restores_the_accepted_state(
    tmp_path, monkeypatch, formulation
):
    """A GTN trial that reports failure rejects the Newton step: the accepted state, the
    archives and the trial flags are restored, the step is cut, and the run ends on the
    series solution of the steps it actually took."""
    sim = _bar(
        tmp_path,
        "adaptive",
        "hex8",
        time={"cutback": {"enabled": True, "max_cuts": 3}},
        formulation=formulation,
    )
    integrator = _tighten(sim)
    cards = {card.id: card for card in sim.config.materials}
    sim.strategy.initialize()
    _advance(sim)
    state = aravas_seed(cards[_G_ID])
    layers, state, old_gtn = _series_step(
        cards,
        _BAR_OWNERS,
        state,
        0.0,
        _BAR_END / _BAR_STEPS,
        float(sim.dt_field[None]),
        formulation,
    )
    _check_bar(sim, cards, layers, state, formulation)
    accepted = {
        name: sim.fields.to_original_numpy(name)
        for name in ("Stress", "PEEQ", "VolFrc", "PEEQ0", "VolFrc0", "El_Temp0")
    } | {"Displacement": sim.Displacement.to_numpy()}

    launch = integrator._implicit_group_force
    seen = {"failed": 0, "restored": False}

    def fail_first_attempt(stop, plastic_base, gtn_base):
        launch(stop, plastic_base, gtn_base)
        if seen["failed"] < 1:
            seen["failed"] += 1
            integrator._gtn_trial_failure[None] = 1
        elif not seen["restored"]:
            # First launch of the retry: the archives are the accepted ones again.
            seen["restored"] = True
            for name in ("PEEQ0", "VolFrc0", "El_Temp0"):
                np.testing.assert_array_equal(
                    sim.fields.to_original_numpy(name), accepted[name], err_msg=name
                )

    monkeypatch.setattr(integrator, "_implicit_group_force", fail_first_attempt)
    result = _advance(sim)
    assert seen["failed"] == 1 and seen["restored"]
    assert integrator._gtn_trial_failure[None] == 0
    # The nominal step was cut once and completed in two halves.
    assert result.time == pytest.approx(2 * _DT)
    assert result.metadata["cutback"]["cuts"] == 1
    assert result.metadata["cutback"]["substeps"] == 2
    times = [1.5 * _DT, 2 * _DT]
    while times[-1] < _BAR_STEPS * _DT * (1 - 1e-12):
        later = _advance(sim)
        assert "cutback" not in later.metadata or later.metadata["cutback"]["cuts"] == 0
        times.append(later.time)
    assert times[-1] == pytest.approx(_BAR_STEPS * _DT)
    previous = _DT
    for time in times:
        end = _BAR_END * time / (_BAR_STEPS * _DT)
        layers, state, old_gtn = _series_step(
            cards, _BAR_OWNERS, state, old_gtn, end, time - previous, formulation
        )
        previous = time
    _check_bar(sim, cards, layers, state, formulation)


# ---------------------------------------------------------------------------------------------
# Refusals
# ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("options", "match"),
    [
        (
            {"damage": {**_DAMAGE, "ramp_window": 4}},
            "damage.ramp_window set GTN element deletion, which acts on explicit dynamics only",
        ),
        (
            {"damage": {**_DAMAGE, "gp_failure_fraction": 0.5}},
            "damage.gp_failure_fraction set GTN element deletion",
        ),
        ({"analysis": "implicit_dynamic"}, "Distinct classical GTN cards"),
        (
            {
                "mechanics": {"tl_tangent": "consistent"},
                "mechanical": {**_NEWTON, "linear_solver": "gmres"},
            },
            "Distinct classical GTN cards",
        ),
    ],
    ids=["ramp_window", "gp_failure_fraction", "implicit_dynamic", "consistent"],
)
def test_quasi_static_gtn_refusals(tmp_path, options, match):
    owners = (_E_ID, _G_ID, _E_ID)
    with pytest.raises((ConfigError, ValueError, RuntimeError, NotImplementedError), match=match):
        _column(tmp_path, {_E_ID: _ELASTIC, _G_ID: _GTN}, owners, **options)


def test_one_card_small_strain_gtn_stays_refused(tmp_path):
    """Small strain exists on the per-card integrators of a run with several cards only."""
    with pytest.raises(
        (ConfigError, ValueError, RuntimeError),
        match=r"requires physics\.mechanics\.formulation='total_lagrangian'",
    ):
        _column(tmp_path, {1: _GTN}, (1, 1, 1), formulation=_SS)
