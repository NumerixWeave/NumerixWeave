"""Elastic and plastic cards in one grouped run, each on its own integrator.

An Elastic card runs the constant elastic integrator (small-strain Hooke, St.-Venant–Kirchhoff
under total Lagrangian), a PowerLaw or Johnson–Cook card the rate-form plastic integrator. Two
kinds of reference check it:

* A column whose every node follows a prescribed axial ramp: each element depends on its own
  card only, so it must match the one-card run of its owner on the same mesh. The owners'
  one-card histories differ by far more than the tolerance, so a swapped or shared owner fails.
* A series bar with free interior levels against an independent NumPy solution, so the
  interface assembly and the tangent are exercised. The bar with the owners swapped must
  differ from it.

The plastic state (``PEEQ``, ``EPrate``, ``El_Temp``) belongs to the plastic elements only.
``field_allocation: adaptive`` (the default) and ``compact`` store it on those elements;
``global`` keeps a row per element and is the reference the compact layout is compared with.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import taichi as ti
import yaml
from _helpers.layered_column import column_manager, write_column
from _helpers.powerlaw_reference import CONSTITUTIVE_RTOL, advance_powerlaw, initial_state
from scipy.optimize import brentq

from tifem.FE_integrators.FE_integrator_Disp_Elastic import (
    MechanicalIntegrator as ElasticIntegrator,
)
from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
    MechanicalIntegrator as PlasticIntegrator,
)
from tifem.Sim_managers.config.loader import ConfigError
from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator
from tifem.Sim_managers.unified_manager import UnifiedSimManager

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

_DT, _STRAIN = 0.01, 0.004
# Initial Gauss-point temperature [K] when no thermal block sets one.
_T_INITIAL = 293.15
_ELASTIC_ID, _PLASTIC_ID = 7, 101
_ELASTIC = {"type": "Elastic", "Elastic": {"E": 1.1e5, "nu": 0.21, "rho": 6000.0}}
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
_PLASTIC_CARDS = {"powerlaw": _POWERLAW, "johnson_cook": _JOHNSON_COOK}
_SHARED = ("Stress", "Strain")
_PLASTIC_STATE = ("PEEQ", "EPrate", "El_Temp")


def _ramp(end, t_end):
    return {"type": "ramp", "start": 0.0, "end": end, "t_start": 0.0, "t_end": t_end}


def _prescribed(
    directory,
    cards,
    owners,
    analysis,
    formulation,
    *,
    time=None,
    restart=None,
    allocation="global",
    permute=False,
):
    """Every node follows the axial ramp of its level; lateral motion is held."""
    dirichlet = [{"field": "displacement", "region": "all", "components": ["x", "y"], "value": 0.0}]
    dirichlet += [
        {
            "field": "displacement",
            "region": f"z{level}",
            "components": ["z"],
            "value": _ramp(3.0 * _STRAIN * level, 3 * _DT),
        }
        for level in range(len(owners) + 1)
    ]
    time = {"total": 3 * _DT, "dt": _DT, **(time or {})}
    mechanical = None
    if analysis == "explicit_dynamic":
        time["cfl_factor"] = 0.8
    else:
        mechanical = {"rtol": 1e-10, "atol": 1e-12, "load_predictor": "none"}
    return column_manager(
        directory,
        cards,
        owners,
        analysis=analysis,
        formulation=formulation,
        dirichlet=dirichlet,
        time=time,
        mechanical=mechanical,
        restart=restart,
        allocation=allocation,
        permute=permute,
    )


def _history(sim, names):
    strategy = sim.strategy
    strategy.initialize()
    for step in range(1, 4):
        result = strategy._advance()
        assert result.converged and result.dt == pytest.approx(_DT, rel=1e-12)
        strategy._time = result.time
        assert strategy._time == pytest.approx(step * _DT)
    return {name: sim.fields.to_original_numpy(name) for name in names}


# One-card runs depend only on (card, analysis, formulation); reuse them across layouts.
_SINGLE_RUNS: dict[tuple[str, str, str], dict[str, np.ndarray]] = {}


def _single(tmp_path, name, card, analysis, formulation):
    key = (name, analysis, formulation)
    if key not in _SINGLE_RUNS:
        sim = _prescribed(tmp_path / f"single_{name}", {1: card}, (1, 1, 1), analysis, formulation)
        assert not isinstance(sim.components.fe_operators["mechanical"], GroupedMechanicalOperator)
        names = _SHARED if card["type"] == "Elastic" else _SHARED + _PLASTIC_STATE
        _SINGLE_RUNS[key] = _history(sim, names)
    return _SINGLE_RUNS[key]


_OWNER_CASES = [
    ("explicit_dynamic", "small_strain", "powerlaw", True, False, "global"),
    ("explicit_dynamic", "small_strain", "johnson_cook", False, True, "global"),
    ("explicit_dynamic", "total_lagrangian", "powerlaw", False, False, "global"),
    ("explicit_dynamic", "total_lagrangian", "johnson_cook", True, True, "global"),
    ("quasi_static", "small_strain", "powerlaw", False, True, "global"),
    ("quasi_static", "small_strain", "johnson_cook", True, False, "global"),
    ("quasi_static", "total_lagrangian", "powerlaw", True, True, "global"),
    ("quasi_static", "total_lagrangian", "johnson_cook", False, False, "global"),
    ("implicit_dynamic", "small_strain", "powerlaw", True, False, "global"),
    ("implicit_dynamic", "total_lagrangian", "johnson_cook", False, True, "global"),
    ("explicit_dynamic", "small_strain", "powerlaw", True, False, "adaptive"),
    ("explicit_dynamic", "total_lagrangian", "johnson_cook", True, True, "compact"),
    ("explicit_dynamic", "total_lagrangian", "powerlaw", False, False, "adaptive"),
    ("quasi_static", "small_strain", "johnson_cook", True, False, "adaptive"),
    ("quasi_static", "total_lagrangian", "powerlaw", True, True, "compact"),
    ("quasi_static", "total_lagrangian", "johnson_cook", False, False, "adaptive"),
    ("implicit_dynamic", "small_strain", "powerlaw", True, False, "adaptive"),
    ("implicit_dynamic", "total_lagrangian", "johnson_cook", False, True, "adaptive"),
]
_OWNER_IDS = [
    "explicit_powerlaw_EPE",
    "explicit_jc_PEP_reversed",
    "explicit_tl_powerlaw_PEP",
    "explicit_tl_jc_EPE_reversed",
    "quasi_static_powerlaw_PEP_reversed",
    "quasi_static_jc_EPE",
    "quasi_static_tl_powerlaw_EPE_reversed",
    "quasi_static_tl_jc_PEP",
    "implicit_dynamic_powerlaw_EPE",
    "implicit_dynamic_tl_jc_PEP_reversed",
    "explicit_powerlaw_EPE_partial_rows",
    "explicit_tl_jc_EPE_reversed_partial_rows",
    "explicit_tl_powerlaw_PEP_partial_rows",
    "quasi_static_jc_EPE_partial_rows",
    "quasi_static_tl_powerlaw_EPE_reversed_partial_rows",
    "quasi_static_tl_jc_PEP_partial_rows",
    "implicit_dynamic_powerlaw_EPE_partial_rows",
    "implicit_dynamic_tl_jc_PEP_reversed_partial_rows",
]
# Mixed-run histories by case, kept so a layout is compared with the other one of its case.
_GROUPED_RUNS: dict[tuple, dict[str, np.ndarray]] = {}


@pytest.mark.parametrize(
    ("analysis", "formulation", "plastic", "elastic_layers", "reverse", "layout"),
    _OWNER_CASES,
    ids=_OWNER_IDS,
)
@pytest.mark.bit_identity  # These histories also feed the exact layout comparison.
def test_mixed_elements_match_their_owner_card(
    tmp_path, record_property, analysis, formulation, plastic, elastic_layers, reverse, layout
):
    """Every element matches the one-card run of its owner, Elastic or plastic.

    ``elastic_layers`` puts the Elastic card on the outer layers (E, P, E), else on the middle
    one (P, E, P); ``reverse`` lists the plastic card first. ``layout`` is the requested
    ``field_allocation``: ``adaptive`` and ``compact`` store the plastic state on the plastic
    elements only, in rows the plastic group reads as ``base + k``.
    """
    e, p = _ELASTIC_ID, _PLASTIC_ID
    owners = (e, p, e) if elastic_layers else (p, e, p)
    cards = {e: _ELASTIC, p: _PLASTIC_CARDS[plastic]}
    if reverse:
        cards = dict(reversed(cards.items()))
    grouped = _prescribed(
        tmp_path / "grouped", cards, owners, analysis, formulation, allocation=layout
    )
    op = grouped.components.fe_operators["mechanical"]
    assert isinstance(op, GroupedMechanicalOperator)
    partial_rows = layout != "global"
    assert grouped.fields.metadata.mode == ("compact" if partial_rows else "global")
    n_plastic = owners.count(p)
    for name in (
        *_PLASTIC_STATE,
        *(("PEEQ0", "El_Temp0") if analysis != "explicit_dynamic" else ()),
    ):
        assert grouped.fields.get(name).shape == ((n_plastic if partial_rows else 3), 8), name
    assert grouped.fields.Stress.shape == (3, 8)
    material_ids = [grouped.config.materials[i].id for i in grouped.domain_manager.mat_id_orig]
    assert tuple(material_ids) == owners
    for sub in op.group_operators:
        integrator = sub.integrator
        if isinstance(integrator, ElasticIntegrator):
            elements = integrator._group_elem.to_numpy()
            assert integrator._group_constit is grouped._materials[e]
        else:
            assert isinstance(integrator, PlasticIntegrator)
            elements = integrator._group_elem_host
            assert integrator._constit is grouped._materials[p]
            # One plastic card: its rows start at 0 and are read without the device map.
            assert integrator._plastic_group_rows is partial_rows
            assert integrator._plastic_row_base == 0
        owner = e if isinstance(integrator, ElasticIntegrator) else p
        np.testing.assert_array_equal(elements, np.flatnonzero(np.asarray(owners) == owner))
    explicit = analysis == "explicit_dynamic"
    if explicit:
        flags = dict(op.explicit_failure_flags)
        assert flags[p] is grouped._materials[p].simulation_failed_flag
        assert (e in flags) is (formulation == "total_lagrangian")
    else:
        names = tuple(op.trial_state_fields())
        assert len(names) == 1 and names[0].startswith("material_failure_")
    start_temperature = grouped.fields.to_original_numpy("El_Temp")
    observed = _history(grouped, _SHARED + _PLASTIC_STATE)

    singles = {
        e: _single(tmp_path, "elastic", _ELASTIC, analysis, formulation),
        p: _single(tmp_path, plastic, _PLASTIC_CARDS[plastic], analysis, formulation),
    }
    for name in _SHARED:
        elastic, plastic_run = singles[e][name], singles[p][name]
        scale = max(np.abs(elastic).max(), np.abs(plastic_run).max(), 1e-30)
        if name == "Stress":
            # owner-swap margin
            record_property("swap_margin", float(np.abs(elastic - plastic_run).max() / scale))
            assert np.abs(elastic - plastic_run).max() > 1e-3 * scale, name
        expected = np.stack([singles[owner][name][k] for k, owner in enumerate(owners)])
        np.testing.assert_allclose(
            observed[name] / scale, expected / scale, rtol=0, atol=1e-10, err_msg=name
        )
    plastic_rows = np.flatnonzero(np.asarray(owners) == p)
    elastic_rows = np.flatnonzero(np.asarray(owners) == e)
    for name in _PLASTIC_STATE:
        reference = singles[p][name]
        scale = max(np.abs(reference).max(), 1e-30)
        np.testing.assert_allclose(
            observed[name][plastic_rows] / scale,
            reference[plastic_rows] / scale,
            rtol=0,
            atol=1e-10,
            err_msg=name,
        )
    assert np.all(observed["PEEQ"][plastic_rows] > 0)
    # Elastic elements are outside the plastic scope: the plastic strain and its rate read 0
    # there and the temperature reads the card's initial temperature, in both layouts; the
    # mask tells these from stored values.
    for name in ("PEEQ", "EPrate"):
        np.testing.assert_array_equal(observed[name][elastic_rows], 0.0, err_msg=name)
    np.testing.assert_array_equal(observed["El_Temp"][elastic_rows], _T_INITIAL)
    np.testing.assert_array_equal(
        grouped.fields.owner_masks["plastic_state_owner"], np.asarray(owners) == p
    )
    np.testing.assert_array_equal(start_temperature, _T_INITIAL)
    assert np.all(observed["El_Temp"][plastic_rows] > start_temperature[plastic_rows])
    _GROUPED_RUNS[(analysis, formulation, plastic, elastic_layers, reverse, layout)] = observed


def _check_same_state(observed, expected, ulps=8):
    """Two layouts end in one state: bitwise on arm64, else ``ulps`` ulps of each field's
    largest magnitude (separately compiled kernels round differently off arm64)."""
    assert observed.keys() == expected.keys()
    exact = ti.lang.impl.current_cfg().arch == ti.arm64
    for name, value in expected.items():
        if exact:
            np.testing.assert_array_equal(observed[name], value, err_msg=name)
        else:
            budget = ulps * np.spacing(np.abs(value).max())
            np.testing.assert_allclose(observed[name], value, rtol=0, atol=budget, err_msg=name)


@pytest.mark.parametrize(
    "case",
    [case for case in _OWNER_CASES if case[-1] != "global"],
    ids=[name for name, case in zip(_OWNER_IDS, _OWNER_CASES, strict=True) if case[-1] != "global"],
)
@pytest.mark.bit_identity
def test_partial_rows_match_the_global_layout(tmp_path, case):
    """The plastic state stored on its owners advances as the state stored on every element."""
    histories = {}
    for layout in (case[-1], "global"):
        key = (*case[:-1], layout)
        if key not in _GROUPED_RUNS:
            analysis, formulation, plastic, elastic_layers, reverse = case[:-1]
            e, p = _ELASTIC_ID, _PLASTIC_ID
            owners = (e, p, e) if elastic_layers else (p, e, p)
            cards = {e: _ELASTIC, p: _PLASTIC_CARDS[plastic]}
            if reverse:
                cards = dict(reversed(cards.items()))
            sim = _prescribed(
                tmp_path / layout, cards, owners, analysis, formulation, allocation=layout
            )
            _GROUPED_RUNS[key] = _history(sim, _SHARED + _PLASTIC_STATE)
        histories[layout] = _GROUPED_RUNS[key]
    _check_same_state(histories[case[-1]], histories["global"])


# ---------------------------------------------------------------------------------------------
# Series bar with free interior levels
# ---------------------------------------------------------------------------------------------
_BAR_END, _BAR_STEPS = 0.006, 3


def _bar(directory, owners, cards, allocation="global"):
    dirichlet = [
        {"field": "displacement", "region": "all", "components": ["x", "y"], "value": 0.0},
        {"field": "displacement", "region": "z0", "components": ["z"], "value": 0.0},
        {
            "field": "displacement",
            "region": f"z{len(owners)}",
            "components": ["z"],
            "value": _ramp(_BAR_END, _BAR_STEPS * _DT),
        },
    ]
    return column_manager(
        directory,
        cards,
        owners,
        analysis="quasi_static",
        formulation="small_strain",
        dirichlet=dirichlet,
        time={"total": _BAR_STEPS * _DT, "dt": _DT, "cutback": {"enabled": True}},
        mechanical={"rtol": 1e-10, "atol": 1e-9, "load_predictor": "none", "maxiter": 30},
        allocation=allocation,
    )


def _longitudinal(card):
    young, nu = card.Elastic.E, card.Elastic.nu
    return young * (1 - nu) / ((1 + nu) * (1 - 2 * nu))


def _bar_reference(cards, owners, temperature):
    """Uniaxial-strain series bar: equal axial stress in every layer, layer strains summing
    to the prescribed end displacement. Elastic layers carry ``M eps``; the plastic layer
    follows the independent PowerLaw point reference. Returns the level displacements and
    the plastic layer's accepted state per step.
    """
    plastic_owner = next(owner for owner in owners if cards[owner].type != "Elastic")
    elastic_owner = next(owner for owner in owners if cards[owner].type == "Elastic")
    modulus = _longitudinal(cards[elastic_owner])
    n_plastic = owners.count(plastic_owner)
    n_elastic = len(owners) - n_plastic
    state = initial_state(np.zeros((1, 8)), np.full((1, 8), temperature))
    history = []
    for step in range(1, _BAR_STEPS + 1):
        end = _BAR_END * step / _BAR_STEPS

        def trial(eps, state=state):
            strain = np.zeros((1, 8, 6))
            strain[..., 2] = eps
            # The quasi-static strategy evaluates the constitutive rate with dt = 1 s.
            return advance_powerlaw(state, strain, 1.0, cards, (plastic_owner,))

        def gap(eps, end=end, trial=trial):
            stress = trial(eps)["Stress"][0, 0, 2]
            return n_plastic * eps + n_elastic * stress / modulus - end

        eps_plastic = brentq(gap, 0.0, end / n_plastic, xtol=1e-16, rtol=1e-15)
        state = trial(eps_plastic)
        eps_elastic = state["Stress"][0, 0, 2] / modulus
        layer = np.where(np.asarray(owners) == plastic_owner, eps_plastic, eps_elastic)
        history.append((np.concatenate(([0.0], np.cumsum(layer))), state))
    return history


@pytest.mark.parametrize("layout", ["global", "adaptive"], ids=["global", "partial_rows"])
def test_series_bar_matches_independent_reference(tmp_path, monkeypatch, record_property, layout):
    """Elastic outer layers and a PowerLaw middle layer share free interior levels.

    The interior levels are found by the Newton solve, so the interface force assembly and
    the mixed tangent both enter; the layer strains and stresses match the series-bar
    solution and the bar with the owners swapped is far away from it.
    """
    e, p = _ELASTIC_ID, _PLASTIC_ID
    owners = (e, p, e)
    sim = _bar(tmp_path / "bar", owners, {e: _ELASTIC, p: _POWERLAW}, layout)
    assert isinstance(sim.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    assert sim.fields.metadata.mode == ("global" if layout == "global" else "compact")
    assert sim.fields.PEEQ.shape == ((3 if layout == "global" else 1), 8)
    cards = {card.id: card for card in sim.config.materials}
    # Elastic layers are outside the plastic scope and read their card's initial temperature.
    temperature = float(sim.fields.to_original_numpy("El_Temp")[1, 0])
    np.testing.assert_array_equal(sim.fields.to_original_numpy("El_Temp"), _T_INITIAL)
    reference = _bar_reference(cards, owners, temperature)
    swapped = _bar_reference(cards, (p, e, p), temperature)

    strategy = sim.strategy
    advance = strategy._advance
    observed = []

    def record():
        result = advance()
        assert result.converged
        observed.append(
            {
                name: sim.fields.to_original_numpy(name).copy()
                for name in ("Stress", "PEEQ", "El_Temp")
            }
            | {"Displacement": sim.Displacement.to_numpy().copy()}
        )
        return result

    monkeypatch.setattr(strategy, "_advance", record)
    monkeypatch.setattr(strategy.output_manager, "should_write", lambda *_: False)
    sim.run()
    assert len(observed) == _BAR_STEPS
    z = np.rint(sim.position.to_numpy()[:, 2]).astype(int)
    worst_swap = 0.0
    for state, (levels, plastic), (swap_levels, _) in zip(
        observed, reference, swapped, strict=True
    ):
        np.testing.assert_allclose(
            state["Displacement"][:, 2] / _BAR_END,
            levels[z] / _BAR_END,
            rtol=0,
            atol=1e-6,
        )
        np.testing.assert_allclose(state["Displacement"][:, :2], 0.0, atol=1e-14)
        axial = plastic["Stress"][0, 0, 2]
        np.testing.assert_allclose(
            state["Stress"][..., 2], axial, rtol=CONSTITUTIVE_RTOL, atol=1e-12 * abs(axial)
        )
        np.testing.assert_allclose(
            state["PEEQ"][1], plastic["PEEQ"][0], rtol=CONSTITUTIVE_RTOL, atol=1e-14
        )
        np.testing.assert_array_equal(state["PEEQ"][[0, 2]], 0.0)
        np.testing.assert_allclose(
            state["El_Temp"][1] - temperature,
            plastic["El_Temp"][0] - temperature,
            rtol=3e-6,
            atol=1e-12,
        )
        worst_swap = max(worst_swap, np.abs(swap_levels - levels).max() / _BAR_END)
    assert observed[-1]["PEEQ"][1].min() > 0
    record_property("swap_margin", float(worst_swap))
    assert worst_swap > 1e-3


_WAVE_DT, _WAVE_TOTAL, _WAVE_RAMP, _WAVE_END = 0.05, 1.0, 0.3, 4.5e-4


def _newmark_column(cards, owners, beta=0.25, gamma=0.5):
    """Linear average-acceleration history of the uniaxial-strain column, one DOF per level.

    Each unit element is a 1-D bar of longitudinal modulus lambda + 2 mu with lumped mass
    rho / 2 per level (the HEX8 row sum, rho V / 8 at each of four nodes). Level 0 is held,
    the top level follows the ramp and the interior levels are free. The scheme matches the
    manager: zero initial acceleration, Newmark predictor, corrected a and v on every DOF.
    """
    n = len(owners)
    stiffness = np.zeros((n + 1, n + 1))
    mass = np.zeros(n + 1)
    for element, owner in enumerate(owners):
        rows = np.s_[element : element + 2]
        stiffness[rows, rows] += _longitudinal(cards[owner]) * np.array([[1, -1], [-1, 1]])
        mass[rows] += cards[owner].Elastic.rho / 2
    free = np.arange(1, n)
    held = np.array([0, n])
    u, v, a = np.zeros(n + 1), np.zeros(n + 1), np.zeros(n + 1)
    history = []
    dt = _WAVE_DT
    for step in range(1, round(_WAVE_TOTAL / _WAVE_DT) + 1):
        top = _WAVE_END * min(step * dt / _WAVE_RAMP, 1.0)
        u_pred = u + dt * v + 0.5 * (1 - 2 * beta) * dt**2 * a
        v_pred = v + (1 - gamma) * dt * a
        new = u_pred.copy()
        new[held] = 0.0, top
        effective = stiffness + np.diag(mass) / (beta * dt**2)
        rhs = mass[free] * u_pred[free] / (beta * dt**2) - stiffness[np.ix_(free, held)] @ new[held]
        new[free] = np.linalg.solve(effective[np.ix_(free, free)], rhs)
        a = (new - u_pred) / (beta * dt**2)
        v = v_pred + gamma * dt * a
        u = new
        history.append((u.copy(), v.copy()))
    return history


def test_tl_implicit_dynamics_carries_inertia_across_free_interfaces(
    tmp_path, monkeypatch, record_property
):
    """Elastic outer layers and a PowerLaw middle layer with free interface levels.

    The top is ramped faster than the column's period, so the free interface levels move
    under inertia and both kinds of group feed their force and lumped mass into them. The
    amplitude keeps every layer elastic (the PowerLaw layer stays well below yield), so the
    reference is a linear lumped-mass Newmark column; the total-Lagrangian response departs
    from it only by the geometric nonlinearity, of the order of the strain (below 4e-4), which
    sets the tolerance. The column with the owners' cards swapped is far outside it.
    """
    e, p = _ELASTIC_ID, _PLASTIC_ID
    owners = (e, p, e)
    dirichlet = [
        {"field": "displacement", "region": "all", "components": ["x", "y"], "value": 0.0},
        {"field": "displacement", "region": "z0", "components": ["z"], "value": 0.0},
        {
            "field": "displacement",
            "region": f"z{len(owners)}",
            "components": ["z"],
            "value": _ramp(_WAVE_END, _WAVE_RAMP),
        },
    ]
    sim = column_manager(
        tmp_path / "wave",
        {e: _ELASTIC, p: _POWERLAW},
        owners,
        analysis="implicit_dynamic",
        formulation="total_lagrangian",
        dirichlet=dirichlet,
        time={"total": _WAVE_TOTAL, "dt": _WAVE_DT},
        mechanical={"rtol": 1e-10, "atol": 1e-12, "load_predictor": "none", "maxiter": 30},
    )
    operator = sim.components.fe_operators["mechanical"]
    assert isinstance(operator, GroupedMechanicalOperator)
    assert {type(sub.integrator) for sub in operator.group_operators} == {
        ElasticIntegrator,
        PlasticIntegrator,
    }
    cards = {card.id: card for card in sim.config.materials}
    reference = _newmark_column(cards, owners)
    swapped = _newmark_column(cards, (p, e, p))

    strategy = sim.strategy
    advance = strategy._advance
    observed = []

    def record():
        result = advance()
        assert result.converged
        observed.append(
            (
                sim.Displacement.to_numpy().copy(),
                sim.Velocity.to_numpy().copy(),
                sim.fields.to_original_numpy("PEEQ").copy(),
            )
        )
        return result

    monkeypatch.setattr(strategy, "_advance", record)
    monkeypatch.setattr(strategy.output_manager, "should_write", lambda *_: False)
    sim.run()
    assert len(observed) == len(reference)
    z = np.rint(sim.position.to_numpy()[:, 2]).astype(int)
    v_scale = max(np.abs(v).max() for _, v in reference)
    worst = worst_swap = 0.0
    for (u, v, peeq), (u_ref, v_ref), (u_swap, _) in zip(observed, reference, swapped, strict=True):
        np.testing.assert_allclose(u[:, :2], 0.0, atol=1e-14)
        np.testing.assert_allclose(u[:, 2] / _WAVE_END, u_ref[z] / _WAVE_END, rtol=0, atol=2e-3)
        np.testing.assert_allclose(v[:, 2] / v_scale, v_ref[z] / v_scale, rtol=0, atol=5e-3)
        assert peeq.max() < 1e-12
        worst = max(worst, np.abs(u[:, 2] - u_ref[z]).max() / _WAVE_END)
        worst_swap = max(worst_swap, np.abs(u_swap - u_ref).max() / _WAVE_END)
    # The interface levels moved away from the quasi-static (linear) interpolation.
    quasi = _WAVE_END * np.array([0, 1, 2, 3]) / 3
    assert max(np.abs(u_ref[1:3] - quasi[1:3]).max() for u_ref, _ in reference) > 0.05 * _WAVE_END
    record_property("max_error", float(worst))
    record_property("swap_margin", float(worst_swap))
    assert worst_swap > 10 * 2e-3


# ---------------------------------------------------------------------------------------------
# First explicit step with free interior levels
# ---------------------------------------------------------------------------------------------
# Plastic layers (101) around an Elastic layer (7). The plastic card has no thermal softening and
# a rate factor (1 + edot/edot0)^m with m = 0.02 at edot0 = 1, so the return map is the scalar
# equation solved in ``_fs_plastic_response`` with edot = p / dt. The Elastic card differs in
# modulus, Poisson ratio and density.
_FS_OWNERS = (_PLASTIC_ID, _ELASTIC_ID, _PLASTIC_ID)
_FS_E_ELASTIC, _FS_NU_ELASTIC, _FS_RHO_ELASTIC = 1.0e5, 0.25, 9000.0
_FS_E_PLASTIC, _FS_NU_PLASTIC, _FS_RHO_PLASTIC = 2.0e5, 0.3, 5000.0
_FS_SIGMA0, _FS_EPS0, _FS_HARDENING = 160.0, 1e-3, 0.3
_FS_EDOT0, _FS_RATE_M = 1.0, 0.02
_FS_CP, _FS_QT = 0.5, 0.9
_FS_CFL, _FS_TRACTION = 0.8, 0.01
_FS_RTOL, _FS_ATOL = 1e-10, 1e-12
_FS_CARDS = [
    {
        "id": _ELASTIC_ID,
        "regions": [_ELASTIC_ID],
        "type": "Elastic",
        "Elastic": {"E": _FS_E_ELASTIC, "nu": _FS_NU_ELASTIC, "rho": _FS_RHO_ELASTIC},
    },
    {
        "id": _PLASTIC_ID,
        "regions": [_PLASTIC_ID],
        "type": "PowerLawModel",
        "Elastic": {"E": _FS_E_PLASTIC, "nu": _FS_NU_PLASTIC, "rho": _FS_RHO_PLASTIC},
        "Plastic": {
            "sigma0": _FS_SIGMA0,
            "eps0": _FS_EPS0,
            "n": _FS_HARDENING,
            "edot0": _FS_EDOT0,
            "m": _FS_RATE_M,
            "k": 0.0,
            "T_melt": 1800.0,
        },
        "Thermal": {"specific_heat": _FS_CP, "QT_factor": _FS_QT},
    },
]


def _fs_moduli(young, nu):
    """Return the shear modulus and the axial (uniaxial-strain) modulus ``lambda + 2 mu``."""
    shear = young / (2.0 * (1.0 + nu))
    lame = young * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return shear, lame + 2.0 * shear


def _fs_plastic_response(strain):
    """Plastic strain, axial stress and temperature rise of the plastic card at axial ``strain``.

    The strain is uniaxial, so the elastic trial's von Mises stress is ``2 mu strain`` and the
    return map solves ``trial - 3 mu p - sigma0 (1 + p / eps0)^n (1 + p / (dt edot0))^m = 0``
    (one explicit step of length ``dt``, so the plastic strain rate is ``p / dt``). The axial
    stress loses ``2 mu p`` and the adiabatic rise is ``QT p sigma_vm / (cp rho)``.
    """
    shear, axial_modulus = _fs_moduli(_FS_E_PLASTIC, _FS_NU_PLASTIC)
    trial_vm = 2.0 * shear * strain
    peeq = brentq(
        lambda p: (
            trial_vm
            - 3.0 * shear * p
            - _FS_SIGMA0
            * (1.0 + p / _FS_EPS0) ** _FS_HARDENING
            * (1.0 + p / (_DT * _FS_EDOT0)) ** _FS_RATE_M
        ),
        0.0,
        trial_vm / (3.0 * shear),
        xtol=1e-15,
    )
    vm = trial_vm - 3.0 * shear * peeq
    rise = _FS_QT * peeq * vm / (_FS_CP * _FS_RHO_PLASTIC)
    return peeq, axial_modulus * strain - 2.0 * shear * peeq, rise


def _first_step_model(directory, layout):
    """Column (plastic, Elastic, plastic) with free levels z1 and z2 and a traction on z1.

    The base is lateral motion held, z0 fixed and the top level ramped to 3 * strain in one
    step; the interior levels start at the matching velocity and the traction acts from t = 0.
    """
    path = write_column(directory, _FS_OWNERS)
    raw = {
        "name": "mixed_explicit_first_step",
        "mesh": {"file": str(path), "element_type": "hex8", "integration": "full"},
        "physics": {
            "mechanics": {"analysis_type": "explicit_dynamic", "formulation": "small_strain"}
        },
        "materials": _FS_CARDS,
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
                    "value": _ramp(3.0 * _STRAIN, _DT),
                },
                {
                    "field": "velocity",
                    "region": "all",
                    "components": ["x"],
                    "value": _ramp(0.3, 3.0 * _DT),
                },
            ],
            "loads": [{"type": "traction", "region": "z1", "value": [0.0, 0.0, _FS_TRACTION]}],
        },
        "solver": {
            "time": {
                "total": _DT,
                "dt": _DT,
                "cfl_factor": _FS_CFL,
                "cutback": {"enabled": False, "max_cuts": 1},
            },
            "mechanical": {"type": "explicit_central_diff"},
        },
        "optimization": {
            "field_allocation": layout,
            "enable_permutation": False,
            "enable_morton_sort": True,
        },
        "output": {"directory": str(directory / "out"), "format": "npz", "fields": []},
    }
    config_path = directory / "column.yaml"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return UnifiedSimManager(config_path=config_path)


@pytest.mark.parametrize("layout", ["global", "adaptive"], ids=["global", "partial_rows"])
def test_explicit_first_step_with_free_levels_matches_closed_form(tmp_path, monkeypatch, layout):
    """One explicit step of a (plastic, Elastic, plastic) column with two free levels.

    Mass, time step, one update per group, plastic strain, temperature, stress, displacement,
    nodal force, acceleration and velocity match closed forms; the Elastic layer carries no
    plastic state, and giving it the plastic card's law would change its stress.
    """
    sim = _first_step_model(tmp_path, layout)
    op = sim.components.fe_operators["mechanical"]
    assert isinstance(op, GroupedMechanicalOperator)
    partial_rows = layout != "global"
    assert sim.fields.metadata.mode == ("compact" if partial_rows else "global")
    assert sim.fields.PEEQ.shape == ((2 if partial_rows else 3), 8)
    material_ids = [sim.config.materials[i].id for i in sim.domain_manager.mat_id_orig]
    assert tuple(material_ids) == _FS_OWNERS
    assert len(op.group_operators) == 2

    strategy = sim.strategy
    strategy.initialize()
    assert strategy.dt == pytest.approx(_DT, abs=_FS_ATOL)

    z = np.rint(sim.position.to_numpy()[:, 2]).astype(int)
    levels = np.array(
        [
            _FS_RHO_PLASTIC,
            _FS_RHO_PLASTIC + _FS_RHO_ELASTIC,
            _FS_RHO_ELASTIC + _FS_RHO_PLASTIC,
            _FS_RHO_PLASTIC,
        ]
    )
    mass = levels[z] / 8.0
    np.testing.assert_allclose(sim.Mass.to_numpy(), mass, rtol=_FS_RTOL, atol=_FS_ATOL)
    np.testing.assert_allclose(
        strategy._lumped_mass, np.repeat(mass, 3), rtol=_FS_RTOL, atol=_FS_ATOL
    )
    # The step is limited by the fastest card; the unit element length makes dt = cfl / c.
    _, axial_plastic = _fs_moduli(_FS_E_PLASTIC, _FS_NU_PLASTIC)
    _, axial_elastic = _fs_moduli(_FS_E_ELASTIC, _FS_NU_ELASTIC)
    speed_plastic = np.sqrt(axial_plastic / _FS_RHO_PLASTIC)
    speed_elastic = np.sqrt(axial_elastic / _FS_RHO_ELASTIC)
    assert speed_plastic > speed_elastic
    assert strategy._compute_cfl_dt() == pytest.approx(
        _FS_CFL / max(speed_plastic, speed_elastic), rel=_FS_RTOL
    )

    group_calls = []
    for sub in op.group_operators:
        integrator = sub.integrator
        if isinstance(integrator, ElasticIntegrator):
            owner = tuple(integrator._group_elem.to_numpy().tolist())
        else:
            assert isinstance(integrator, PlasticIntegrator)
            owner = tuple(integrator._group_elem_host.tolist())
        execute = integrator.Calc_Inner_Force

        def mark_update(execute=execute, owner=owner):
            group_calls.append(owner)
            execute()

        monkeypatch.setattr(integrator, "Calc_Inner_Force", mark_update)
    load_calls = []
    load = op.bc_context.loads[0]
    assemble = load.assemble_fext

    def mark_load(*args, **kwargs):
        load_calls.append(True)
        assemble(*args, **kwargs)

    monkeypatch.setattr(load, "assemble_fext", mark_load)

    start_temperature = sim.fields.to_original_numpy("El_Temp")
    plastic_rows = [0, 2]
    np.testing.assert_array_equal(start_temperature, _T_INITIAL)

    result = strategy._advance()
    assert result.converged
    assert result.time == _DT
    # One update per group, each element visited once.
    assert sorted(group_calls) == [(0, 2), (1,)]
    assert len(load_calls) == 1

    # The traction acts from t = 0, so z1 starts from a_0 = f_ext / m and its first predictor
    # moves it by dt^2 a_0 / 2: this stretches element 0 and shortens element 1.
    a0_z1 = _FS_TRACTION / mass[z == 1][0]
    d0_z1 = 0.5 * _DT**2 * a0_z1
    strain = _STRAIN + np.array([d0_z1, -d0_z1, 0.0])
    peeq, axial_plastic_stress, rise = (
        np.array(values) for values in zip(*(_fs_plastic_response(strain[k]) for k in (0, 2)))
    )
    axial = np.array([axial_plastic_stress[0], axial_elastic * strain[1], axial_plastic_stress[1]])

    # The library local solve stops at 1e-6 relative flow stress.
    peeq_all = sim.fields.to_original_numpy("PEEQ")
    np.testing.assert_allclose(
        peeq_all[plastic_rows], np.broadcast_to(peeq[:, None], (2, 8)), rtol=2e-6
    )
    np.testing.assert_array_equal(peeq_all[1], 0.0)
    temperature = sim.fields.to_original_numpy("El_Temp")
    np.testing.assert_allclose(
        temperature[plastic_rows] - start_temperature[plastic_rows],
        np.broadcast_to(rise[:, None], (2, 8)),
        rtol=3e-6,
    )
    # The Elastic element has no plastic state: its temperature stays the initial one.
    np.testing.assert_array_equal(temperature[1], _T_INITIAL)

    stress_axial = sim.Stress.to_numpy()[..., 2]
    np.testing.assert_allclose(
        stress_axial[plastic_rows], np.broadcast_to(axial[plastic_rows, None], (2, 8)), rtol=2e-6
    )
    np.testing.assert_allclose(stress_axial[1], axial[1], rtol=_FS_RTOL)
    # The Elastic layer would carry the plastic card's stress if the owners were exchanged.
    swapped_axial = _fs_plastic_response(strain[1])[1]
    swap_margin = abs(swapped_axial - axial[1]) / np.abs(axial).max()
    print("owner-swap margin", float(swap_margin))
    assert swap_margin > 1e-3

    np.testing.assert_allclose(
        sim.Displacement.to_numpy()[:, 2],
        _STRAIN * z + d0_z1 * (z == 1),
        rtol=_FS_RTOL,
        atol=_FS_ATOL,
    )
    # Nodal force: axial stress of the layer below minus that of the layer above, a quarter per
    # node, less the traction on z1. Acceleration and velocity follow for the free levels.
    stress = sim.Stress.to_numpy()[:, 0, 2]
    residual = np.array([-stress[0], stress[0] - stress[1], stress[1] - stress[2], stress[2]]) / 4.0
    residual[1] -= _FS_TRACTION
    np.testing.assert_allclose(
        sim.Force.to_numpy()[:, 2], residual[z], rtol=_FS_RTOL, atol=_FS_ATOL
    )
    free = (z == 1) | (z == 2)
    acceleration = -residual[z[free]] / mass[free]
    np.testing.assert_allclose(sim.Acceleration.to_numpy()[free, 2], acceleration, rtol=_FS_RTOL)
    a0 = a0_z1 * (z[free] == 1)
    velocity = _STRAIN * z[free] / _DT + 0.5 * _DT * (a0 + acceleration)
    np.testing.assert_allclose(sim.Velocity.to_numpy()[free, 2], velocity, rtol=_FS_RTOL)


# ---------------------------------------------------------------------------------------------
# Cutback and restart
# ---------------------------------------------------------------------------------------------
_RESTART_STATE = (
    "Displacement",
    "Velocity",
    "Acceleration",
    "Stress",
    "Strain",
    "PEEQ",
    "EPrate",
    "El_Temp",
)


def _restart_column(directory, restart, allocation="global", *, reorder=False):
    """``reorder`` lists the plastic card first and turns the domain permutation on."""
    e, p = _ELASTIC_ID, _PLASTIC_ID
    cards = {e: _ELASTIC, p: _POWERLAW}
    return _prescribed(
        directory,
        dict(reversed(cards.items())) if reorder else cards,
        (e, p, e),
        "explicit_dynamic",
        "total_lagrangian",
        time={"total": 3.5 * _DT, "cutback": {"enabled": True, "max_cuts": 1}},
        restart=restart,
        allocation=allocation,
        permute=reorder,
    )


@pytest.mark.parametrize("layout", ["global", "adaptive"], ids=["global", "partial_rows"])
def test_mixed_explicit_cutback_restores_and_restarts(tmp_path, monkeypatch, caplog, layout):
    """A rejected attempt flagged by the Elastic group's TL guard is cut and retried, and a
    run restarted from the checkpoint after the cut ends where the uninterrupted run ends.

    The checkpoint is written after the plastic element has yielded. The restart lists the
    cards in the other order with the domain permutation on, so its plastic increment after
    the restart starts from the saved rows of the plastic element. With partial rows the
    rollback copy and the checkpoint hold the plastic element only, and a restart into the
    other layout is refused.
    """
    e = _ELASTIC_ID
    partial_rows = layout != "global"
    checkpoints = tmp_path / "checkpoints"
    first = _restart_column(
        tmp_path / "first",
        {"checkpoint_frequency": 1, "checkpoint_directory": str(checkpoints), "keep_last": 10},
        layout,
    )
    assert first.fields.metadata.mode == ("compact" if partial_rows else "global")
    strategy = first.strategy
    operator = first.components.fe_operators["mechanical"]
    kinematic_flag = dict(operator.explicit_failure_flags)[e]
    assemble = operator.assemble_residual
    attempts = []

    def fail_at_two_dt(*args, **kwargs):
        end = strategy._step_end_time()
        assemble(*args, **kwargs)
        if end == pytest.approx(2 * _DT) and not any(t == pytest.approx(2 * _DT) for t in attempts):
            kinematic_flag.fill(1)
        attempts.append(end)

    with monkeypatch.context() as patch:
        patch.setattr(operator, "assemble_residual", fail_at_two_dt)
        patch.setattr(strategy.output_manager, "should_write", lambda *_: False)
        first.run()
    assert "invalid kinematics or nonfinite response of the TL trial for material ID 7" in (
        caplog.text
    )
    accepted = [t for t in attempts if t != pytest.approx(2 * _DT)]
    assert attempts.count(pytest.approx(2 * _DT)) == 1
    assert accepted[-3:] == pytest.approx([1.5 * _DT, 2.5 * _DT, 3.5 * _DT])
    assert first.strategy.time == pytest.approx(3.5 * _DT)
    final = {name: first.fields.to_original_numpy(name) for name in _RESTART_STATE}
    assert final["PEEQ"][1].min() > 0
    copies = strategy._grouped_step_snapshot.payload_bytes
    rows = 1 if partial_rows else 3
    for name in ("PEEQ", "EPrate", "El_Temp"):
        assert copies[name] == rows * 8 * 8, name
    assert copies["Stress"] == 3 * 8 * 6 * 8

    metadata = json.loads((checkpoints / "step_00000002" / "metadata.json").read_text())
    identity = metadata["identity"]
    assert identity["storage"] == ("compact-gp" if partial_rows else "global-original")
    with np.load(checkpoints / "step_00000002" / "fields.npz", allow_pickle=False) as saved:
        assert saved["PEEQ"].shape == (rows, 8)
        assert saved["PEEQ"][rows // 2].min() > 0  # the plastic element had yielded
        assert saved["Stress"].shape == (3, 8, 6)
    if partial_rows:
        assert identity["state_blocks"]["plasticity"]["field_names"] == [
            "EPrate",
            "El_Temp",
            "PEEQ",
        ]

    restart = {"restart_from": str(checkpoints), "restart_step": 2}
    resumed = _restart_column(tmp_path / "resumed", restart, layout, reorder=True)
    assert [card.id for card in resumed.config.materials] == [_PLASTIC_ID, e]
    monkeypatch.setattr(resumed.strategy.output_manager, "should_write", lambda *_: False)
    resumed.run()
    assert resumed.strategy.time == pytest.approx(3.5 * _DT)
    for name, value in final.items():
        np.testing.assert_allclose(
            resumed.fields.to_original_numpy(name), value, rtol=1e-10, atol=1e-12, err_msg=name
        )

    other = _restart_column(
        tmp_path / "other_layout", restart, "global" if partial_rows else "adaptive"
    )
    with pytest.raises(ValueError, match="Checkpoint layout mismatch for storage"):
        other.run()


# ---------------------------------------------------------------------------------------------
# What stays refused
# ---------------------------------------------------------------------------------------------
def _anisotropic(card):
    young, nu = card["Elastic"]["E"], card["Elastic"]["nu"]
    shear = young / (2 * (1 + nu))
    lame = young * nu / ((1 + nu) * (1 - 2 * nu))
    stiffness = np.zeros((6, 6))
    stiffness[:3, :3] = lame
    stiffness[range(3), range(3)] += 2 * shear
    stiffness[range(3, 6), range(3, 6)] = shear
    return {
        "type": "Elastic",
        "Elastic": {"model": "anisotropic", "C_voigt": stiffness.tolist(), "rho": 6000.0},
    }


@pytest.mark.parametrize(
    ("analysis", "formulation", "elastic", "options", "match"),
    [
        (
            "explicit_dynamic",
            "total_lagrangian",
            _anisotropic(_ELASTIC),
            {},
            "isotropic constant-stiffness Elastic card",
        ),
        (
            "quasi_static",
            "small_strain",
            _ELASTIC,
            {"mechanical": {"type": "lbfgs", "load_predictor": "none"}},
            "not available in tifem: it minimises an energy",
        ),
        (
            "implicit_dynamic",
            "small_strain",
            _ELASTIC,
            {"mechanical": {"type": "fr_ncg", "load_predictor": "none"}},
            "not available in tifem: it minimises an energy",
        ),
    ],
    ids=["anisotropic_elastic", "lbfgs", "fr_ncg"],
)
def test_mixed_elastic_plastic_refusals(tmp_path, analysis, formulation, elastic, options, match):
    e, p = _ELASTIC_ID, _PLASTIC_ID
    time = {"total": _DT, "dt": _DT, "cutback": {"enabled": True}}
    if analysis == "explicit_dynamic":
        time["cfl_factor"] = 0.8
    dirichlet = [
        {"field": "displacement", "region": "all", "components": ["x", "y"], "value": 0.0},
        {"field": "displacement", "region": "z0", "components": ["z"], "value": 0.0},
        {"field": "displacement", "region": "z3", "components": ["z"], "value": 1e-3},
    ]
    with pytest.raises((RuntimeError, NotImplementedError, ConfigError), match=match):
        column_manager(
            tmp_path,
            {e: elastic, p: _POWERLAW},
            (e, p, e),
            analysis=analysis,
            formulation=formulation,
            dirichlet=dirichlet,
            time=time,
            **options,
        )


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


def test_partial_rows_fall_back_or_refuse_outside_their_envelope(tmp_path):
    """A plastic card type outside the verified set keeps the global layout under
    ``adaptive`` and is refused under ``compact``, before any field is allocated."""
    e, p = _ELASTIC_ID, _PLASTIC_ID
    options = {
        "analysis": "quasi_static",
        "formulation": "small_strain",
        "dirichlet": [
            {"field": "displacement", "region": "all", "components": ["x", "y"], "value": 0.0},
            {"field": "displacement", "region": "z0", "components": ["z"], "value": 0.0},
            {"field": "displacement", "region": "z3", "components": ["z"], "value": 1e-3},
        ],
        "time": {"total": _DT, "dt": _DT},
    }
    cards = {e: _ELASTIC, p: _VOCE}
    adaptive = column_manager(
        tmp_path / "adaptive", cards, (e, p, e), allocation="adaptive", **options
    )
    assert adaptive.fields.metadata.mode == "global"
    assert adaptive.fields.PEEQ.shape == (3, 8)
    with pytest.raises(
        (RuntimeError, NotImplementedError),
        match=r"cannot store the plasticity state on part of the mesh: material ID 101 "
        r"\(VoceHardening\) is not an Elastic, PowerLawModel or JohnsonCook card",
    ):
        column_manager(tmp_path / "compact", cards, (e, p, e), allocation="compact", **options)
