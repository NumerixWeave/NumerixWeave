"""Elastic and plastic cards on one HEX20 column, with the plastic state on its owners.

The homogeneous HEX20 integrates stress and state on 2x2x2 points and lumps its mass (HRZ) on
27. Each test has a reference that does not come from the mixed run:

- every node on a prescribed affine path: each element matches the one-card run of its
  owner, in the global layout and with the plastic state on the plastic elements only;
- a quasi-static series bar with free interior nodes against the series-bar solution;
- an explicit run with free interior nodes against a NumPy HEX20 element (own shape
  functions, HRZ mass, strain, PowerLaw point return, nodal force).
"""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti
from _helpers import hex20_reference as hex20
from _helpers.layered_column import column_levels, column_manager
from _helpers.powerlaw_reference import CONSTITUTIVE_RTOL, advance_powerlaw, initial_state
from scipy.optimize import brentq

from tifem.FE_integrators.FE_integrator_Disp_Elastic import (
    MechanicalIntegrator as ElasticIntegrator,
)
from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator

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
_HELD = {"field": "displacement", "region": "all", "components": ["x", "y"], "value": 0.0}


def _ramp(end, t_end):
    return {"type": "ramp", "start": 0.0, "end": end, "t_start": 0.0, "t_end": t_end}


def _prescribed(directory, cards, owners, analysis, formulation, allocation="global"):
    """Every node, midside nodes included, follows the axial ramp of its height."""
    dirichlet = [_HELD]
    dirichlet += [
        {
            "field": "displacement",
            "region": name,
            "components": ["z"],
            "value": _ramp(3.0 * _STRAIN * height, 3 * _DT),
        }
        for name, height in column_levels(owners, "hex20")
    ]
    time = {"total": 3 * _DT, "dt": _DT}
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
        allocation=allocation,
        element="hex20",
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
# Mixed-run histories by case, kept so a layout is compared with the other one of its case.
_GROUPED_RUNS: dict[tuple, dict[str, np.ndarray]] = {}


def _single(tmp_path, name, card, analysis, formulation):
    key = (name, analysis, formulation)
    if key not in _SINGLE_RUNS:
        sim = _prescribed(tmp_path / f"single_{name}", {1: card}, (1, 1, 1), analysis, formulation)
        assert not isinstance(sim.components.fe_operators["mechanical"], GroupedMechanicalOperator)
        assert sim.element.nGP == 8 and sim.element.nverts == 20
        names = _SHARED if card["type"] == "Elastic" else _SHARED + _PLASTIC_STATE
        _SINGLE_RUNS[key] = _history(sim, names)
    return _SINGLE_RUNS[key]


def _mixed(tmp_path, case):
    if case not in _GROUPED_RUNS:
        analysis, formulation, plastic, elastic_layers, layout = case
        e, p = _ELASTIC_ID, _PLASTIC_ID
        owners = (e, p, e) if elastic_layers else (p, e, p)
        sim = _prescribed(
            tmp_path / f"mixed_{layout}",
            {e: _ELASTIC, p: _PLASTIC_CARDS[plastic]},
            owners,
            analysis,
            formulation,
            allocation=layout,
        )
        op = sim.components.fe_operators["mechanical"]
        assert isinstance(op, GroupedMechanicalOperator)
        partial = layout != "global"
        assert sim.fields.metadata.mode == ("compact" if partial else "global")
        n_plastic = owners.count(p)
        assert sim.fields.PEEQ.shape == ((n_plastic if partial else 3), 8)
        assert sim.fields.Stress.shape == (3, 8)
        assert sum(isinstance(sub.integrator, ElasticIntegrator) for sub in op.group_operators) == 1
        np.testing.assert_array_equal(
            sim.fields.owner_masks["plastic_state_owner"], np.asarray(owners) == p
        )
        _GROUPED_RUNS[case] = _history(sim, _SHARED + _PLASTIC_STATE)
    return _GROUPED_RUNS[case]


_OWNER_CASES = [
    ("explicit_dynamic", "small_strain", "powerlaw", True, "global"),
    ("explicit_dynamic", "small_strain", "powerlaw", True, "adaptive"),
    ("explicit_dynamic", "total_lagrangian", "johnson_cook", False, "global"),
    ("explicit_dynamic", "total_lagrangian", "johnson_cook", False, "compact"),
    ("quasi_static", "small_strain", "johnson_cook", True, "global"),
    ("quasi_static", "small_strain", "johnson_cook", True, "adaptive"),
    ("quasi_static", "total_lagrangian", "powerlaw", False, "global"),
    ("quasi_static", "total_lagrangian", "powerlaw", False, "compact"),
    ("implicit_dynamic", "small_strain", "powerlaw", True, "global"),
    ("implicit_dynamic", "small_strain", "powerlaw", True, "adaptive"),
    ("implicit_dynamic", "total_lagrangian", "johnson_cook", False, "global"),
    ("implicit_dynamic", "total_lagrangian", "johnson_cook", False, "adaptive"),
]
_SHORT = {"explicit_dynamic": "explicit", "quasi_static": "qs", "implicit_dynamic": "implicit"}
_OWNER_IDS = [
    f"{_SHORT[a]}_{'tl' if f == 'total_lagrangian' else 'ss'}_{p}_{'EPE' if el else 'PEP'}_{lay}"
    for a, f, p, el, lay in _OWNER_CASES
]


@pytest.mark.parametrize("case", _OWNER_CASES, ids=_OWNER_IDS)
@pytest.mark.bit_identity  # These histories also feed the exact layout comparison.
def test_hex20_elements_match_their_owner_card(tmp_path, record_property, case):
    """Every HEX20 element matches the one-card run of its owner, Elastic or plastic.

    The affine path makes each element's history a function of its own card only, and the
    two cards give clearly different stress on it, so an exchanged owner cannot pass.
    """
    analysis, formulation, plastic, elastic_layers, _layout = case
    e, p = _ELASTIC_ID, _PLASTIC_ID
    owners = np.asarray((e, p, e) if elastic_layers else (p, e, p))
    observed = _mixed(tmp_path, case)
    singles = {
        e: _single(tmp_path, "elastic", _ELASTIC, analysis, formulation),
        p: _single(tmp_path, plastic, _PLASTIC_CARDS[plastic], analysis, formulation),
    }
    for name in _SHARED:
        elastic, plastic_run = singles[e][name], singles[p][name]
        scale = max(np.abs(elastic).max(), np.abs(plastic_run).max(), 1e-30)
        if name == "Stress":
            margin = float(np.abs(elastic - plastic_run).max() / scale)
            record_property("swap_margin", margin)
            print("owner-swap margin", margin)
            assert margin > 1e-3
        expected = np.stack([singles[owner][name][k] for k, owner in enumerate(owners)])
        np.testing.assert_allclose(
            observed[name] / scale, expected / scale, rtol=0, atol=1e-10, err_msg=name
        )
    plastic_rows, elastic_rows = np.flatnonzero(owners == p), np.flatnonzero(owners == e)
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
    for name in ("PEEQ", "EPrate"):
        np.testing.assert_array_equal(observed[name][elastic_rows], 0.0, err_msg=name)
    np.testing.assert_array_equal(observed["El_Temp"][elastic_rows], _T_INITIAL)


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
def test_hex20_partial_rows_match_the_global_layout(tmp_path, case):
    """The plastic state stored on its owners advances as the state stored on every element."""
    partial = _mixed(tmp_path, case)
    _check_same_state(partial, _mixed(tmp_path, (*case[:-1], "global")))


# ---------------------------------------------------------------------------------------------
# Quasi-static series bar with free interior nodes
# ---------------------------------------------------------------------------------------------
_BAR_END, _BAR_STEPS = 0.006, 3


def _longitudinal(card):
    young, nu = card.Elastic.E, card.Elastic.nu
    return young * (1 - nu) / ((1 + nu) * (1 - 2 * nu))


def _bar_reference(cards, owners, temperature):
    """Uniaxial-strain series bar: equal axial stress in every layer, layer strains summing to
    the prescribed end displacement. Elastic layers carry ``M eps``; the plastic layer follows
    the independent PowerLaw point reference. Returns the height-to-displacement map of the
    layer planes and the plastic layer's accepted state per step.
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
def test_hex20_series_bar_matches_independent_reference(
    tmp_path, monkeypatch, record_property, layout
):
    """Elastic outer layers and a PowerLaw middle layer share free interior nodes.

    Only the end planes are prescribed, so the Newton solve finds the interface planes and the
    midside nodes; the strain is uniform in each layer (the element reproduces a linear
    displacement), and the layer stresses match the series-bar solution.
    """
    e, p = _ELASTIC_ID, _PLASTIC_ID
    owners = (e, p, e)
    dirichlet = [
        _HELD,
        {"field": "displacement", "region": "z0", "components": ["z"], "value": 0.0},
        {
            "field": "displacement",
            "region": "z3",
            "components": ["z"],
            "value": _ramp(_BAR_END, _BAR_STEPS * _DT),
        },
    ]
    sim = column_manager(
        tmp_path / "bar",
        {e: _ELASTIC, p: _POWERLAW},
        owners,
        analysis="quasi_static",
        formulation="small_strain",
        dirichlet=dirichlet,
        time={"total": _BAR_STEPS * _DT, "dt": _DT, "cutback": {"enabled": True}},
        mechanical={"rtol": 1e-10, "atol": 1e-9, "load_predictor": "none", "maxiter": 30},
        allocation=layout,
        element="hex20",
    )
    assert isinstance(sim.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    assert sim.fields.metadata.mode == ("global" if layout == "global" else "compact")
    assert sim.fields.PEEQ.shape == ((3 if layout == "global" else 1), 8)
    cards = {card.id: card for card in sim.config.materials}
    reference = _bar_reference(cards, owners, _T_INITIAL)
    swapped = _bar_reference(cards, (p, e, p), _T_INITIAL)

    strategy = sim.strategy
    advance = strategy._advance
    observed = []

    def record():
        result = advance()
        assert result.converged
        observed.append(
            {name: sim.fields.to_original_numpy(name).copy() for name in ("Stress", "PEEQ")}
            | {"Displacement": sim.Displacement.to_numpy().copy()}
        )
        return result

    monkeypatch.setattr(strategy, "_advance", record)
    monkeypatch.setattr(strategy.output_manager, "should_write", lambda *_: False)
    sim.run()
    assert len(observed) == _BAR_STEPS
    z = sim.position.to_numpy()[:, 2]
    planes = np.arange(len(owners) + 1.0)
    worst_swap = 0.0
    for state, (levels, plastic), (swap_levels, _) in zip(
        observed, reference, swapped, strict=True
    ):
        # Linear within each layer, so a midside node sits halfway between its planes.
        np.testing.assert_allclose(
            state["Displacement"][:, 2] / _BAR_END,
            np.interp(z, planes, levels) / _BAR_END,
            rtol=0,
            atol=1e-6,
        )
        axial = plastic["Stress"][0, 0, 2]
        np.testing.assert_allclose(
            state["Stress"][..., 2], axial, rtol=CONSTITUTIVE_RTOL, atol=1e-12 * abs(axial)
        )
        np.testing.assert_allclose(
            state["PEEQ"][1], plastic["PEEQ"][0], rtol=CONSTITUTIVE_RTOL, atol=1e-14
        )
        np.testing.assert_array_equal(state["PEEQ"][[0, 2]], 0.0)
        worst_swap = max(worst_swap, np.abs(swap_levels - levels).max() / _BAR_END)
    assert observed[-1]["PEEQ"][1].min() > 0
    record_property("swap_margin", float(worst_swap))
    print("owner-swap margin", float(worst_swap))
    assert worst_swap > 1e-3


# ---------------------------------------------------------------------------------------------
# Explicit run with free interior nodes against a NumPy HEX20 element
# ---------------------------------------------------------------------------------------------
# The stable step follows the half-edge node spacing of HEX20.
_FREE_DT, _FREE_STEPS, _FREE_END = 0.02, 45, 0.012


def _hooke(card, strain):
    young, nu = card.Elastic.E, card.Elastic.nu
    lame = young * nu / ((1 + nu) * (1 - 2 * nu))
    shear = young / (2 * (1 + nu))
    stress = 2.0 * shear * strain
    stress[..., :3] += lame * strain[..., :3].sum(axis=-1, keepdims=True)
    return stress


@pytest.mark.parametrize("layout", ["global", "adaptive"], ids=["global", "partial_rows"])
def test_hex20_explicit_free_nodes_match_numpy_element(tmp_path, record_property, layout):
    """Elastic and PowerLaw elements share free nodes on an explicit small-strain run.

    The end planes move apart and every other node is free along the column. At each accepted
    step the NumPy element rebuilds, from the nodal displacement alone, the strain at the
    stress points, the stress of each element from its own card (Hooke, or the PowerLaw point
    return with its own history), the nodal force and, with the HRZ mass on the 27-point
    rule, the acceleration of the free nodes. Exchanging the two cards moves the force far
    outside the tolerance.
    """
    e, p = _ELASTIC_ID, _PLASTIC_ID
    owners = (e, p)
    total = _FREE_STEPS * _FREE_DT
    dirichlet = [
        _HELD,
        {
            "field": "displacement",
            "region": "z0",
            "components": ["z"],
            "value": _ramp(-_FREE_END, total),
        },
        {
            "field": "displacement",
            "region": "z2",
            "components": ["z"],
            "value": _ramp(_FREE_END, total),
        },
    ]
    sim = column_manager(
        tmp_path / "free",
        {e: _ELASTIC, p: _POWERLAW},
        owners,
        analysis="explicit_dynamic",
        formulation="small_strain",
        dirichlet=dirichlet,
        time={"total": total, "dt": _FREE_DT, "cfl_factor": 0.8},
        allocation=layout,
        element="hex20",
    )
    assert isinstance(sim.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    assert sim.fields.metadata.mode == ("global" if layout == "global" else "compact")
    assert sim.fields.PEEQ.shape == ((2 if layout == "global" else 1), 8)
    cards = {card.id: card for card in sim.config.materials}
    position = sim.position.to_numpy()
    connectivity = sim.ICON.to_numpy()
    assert connectivity.shape == (2, 20)
    points = sim.element.GPs.to_numpy()
    assert points.shape == (8, 4)
    grads, det = hex20.gradients(position, connectivity, points[:, :3])
    weights = points[:, 3]

    strategy = sim.strategy
    strategy.initialize()
    # The explicit mass is the HRZ lump on the 27-point rule, not the 8-point stress rule.
    density = np.array([cards[owner].Elastic.rho for owner in owners])
    mass = hex20.mass(position, connectivity, density)
    np.testing.assert_allclose(sim.Mass.to_numpy(), mass, rtol=1e-12)
    assert mass.sum() == pytest.approx(density.sum(), rel=1e-12)

    z = position[:, 2]
    free = (z > 0.0) & (z < 2.0)
    state = initial_state(np.zeros((1, 8)), np.full((1, 8), _T_INITIAL))
    swapped_state = initial_state(np.zeros((1, 8)), np.full((1, 8), _T_INITIAL))
    worst_swap = 0.0
    for _ in range(_FREE_STEPS):
        result = strategy._advance()
        assert result.converged and result.dt == pytest.approx(_FREE_DT, rel=1e-12)
        strategy._time = result.time
        displacement = sim.Displacement.to_numpy()
        np.testing.assert_allclose(displacement[:, :2], 0.0, atol=1e-14)
        strain = hex20.small_strain(displacement, connectivity, grads)
        state = advance_powerlaw(state, strain[1:2], _FREE_DT, cards, (p,))
        stress = np.concatenate([_hooke(cards[e], strain[0:1]), state["Stress"]])
        observed = sim.fields.to_original_numpy("Stress")
        scale = np.abs(stress).max()
        np.testing.assert_allclose(observed[0] / scale, stress[0] / scale, rtol=0, atol=1e-10)
        np.testing.assert_allclose(
            observed[1] / scale, stress[1] / scale, rtol=0, atol=CONSTITUTIVE_RTOL
        )
        peeq = sim.fields.to_original_numpy("PEEQ")
        np.testing.assert_allclose(peeq[1], state["PEEQ"][0], rtol=CONSTITUTIVE_RTOL, atol=1e-12)
        np.testing.assert_array_equal(peeq[0], 0.0)

        force = hex20.internal_force(
            len(position), connectivity, grads, det, weights, hex20.tensor(stress)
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

        # The same displacement with the cards exchanged between the two elements.
        swapped_state = advance_powerlaw(swapped_state, strain[0:1], _FREE_DT, cards, (p,))
        swapped_stress = np.concatenate([swapped_state["Stress"], _hooke(cards[e], strain[1:2])])
        swapped_force = hex20.internal_force(
            len(position), connectivity, grads, det, weights, hex20.tensor(swapped_stress)
        )
        worst_swap = max(
            worst_swap, np.abs(swapped_force[free, 2] - force[free, 2]).max() / force_scale
        )
    # The wave has crossed the column: every free plane moves and the plastic element yields.
    assert np.all(np.abs(sim.Displacement.to_numpy()[free, 2]) > 0.0)
    assert state["PEEQ"].max() > 0.0
    record_property("swap_margin", float(worst_swap))
    print("owner-swap margin", float(worst_swap))
    assert worst_swap > 1e-3


# ---------------------------------------------------------------------------------------------
# What stays refused on HEX20
# ---------------------------------------------------------------------------------------------
_ZERILLI_ARMSTRONG = {
    "type": "ZerilliArmstrong",
    "Elastic": {"E": 2.6e5, "nu": 0.25},
    "Physical": {"rho": 6500.0, "cp": 0.06, "taylor_quinney": 0.8},
    "Plastic": {
        "C0": 90.0,
        "C1": 250.0,
        "C2": 0.0,
        "C3": 2.0e-3,
        "C4": 0.0,
        "C5": 900.0,
        "n": 1.0,
    },
}


def test_hex20_explicit_route_takes_the_verified_cards_only(tmp_path):
    """A card type without a HEX20 reference is refused on the explicit grouped route; the
    same cards run on HEX8."""
    e, p = _ELASTIC_ID, _PLASTIC_ID
    # A generated-law card runs beside plastic cards only.
    cards = {e: _POWERLAW, p: _ZERILLI_ARMSTRONG}
    with pytest.raises(
        (RuntimeError, NotImplementedError),
        match="on HEX20 the route is verified for Elastic, PowerLaw and Johnson–Cook cards only",
    ):
        _prescribed(tmp_path / "hex20", cards, (e, p, e), "explicit_dynamic", "small_strain")
    dirichlet = [_HELD] + [
        {
            "field": "displacement",
            "region": name,
            "components": ["z"],
            "value": _ramp(3.0 * _STRAIN * height, 3 * _DT),
        }
        for name, height in column_levels((e, p, e))
    ]
    hex8 = column_manager(
        tmp_path / "hex8",
        cards,
        (e, p, e),
        analysis="explicit_dynamic",
        formulation="small_strain",
        dirichlet=dirichlet,
        time={"total": 3 * _DT, "dt": _DT, "cfl_factor": 0.8},
    )
    assert isinstance(hex8.components.fe_operators["mechanical"], GroupedMechanicalOperator)
