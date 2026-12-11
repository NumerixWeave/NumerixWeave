"""``phase_field`` Dirichlet values on the phase-field routes, against the discrete 1-D equation.

A laterally held HEX8 column has every level's axial displacement prescribed (uniform strain
``EPS``), so the spall drive ``H`` is uniform and constant and the AT2 phase equation is linear:

    int [(Gc / ell) + 2 (1 - kappa) H] phi N + (Gc ell) phi' N' dV = int 2 (1 - kappa) H N dV

(``c_alpha = 2``, ``alpha = d^2``, ``omega = (1 - d)^2``). The phase is uniform across the
section, so the 3-D system reduces exactly to 1-D linear elements with consistent reaction
matrices, solved here with NumPy, the prescribed level held at ``max(phi_bar, Phi0)``. The
stress checks the degradation the elastic phase-field route applies at each Gauss point:
``sigma_zz = g(phi) (K + 4 mu / 3) eps`` with ``g = (1 - kappa)(1 - phi)^2 + kappa``. ``a1 = 2``,
``a2 = -1/2`` make the rational degradation ``omega = (1 - d)^2 / ((1 - d)^2 + a1 d P(d))`` equal
to ``(1 - d)^2``.
"""

from __future__ import annotations

import numpy as np
import pytest
import yaml
from _helpers.tiny_hex8_mesh import hex8_box

from tifem.Sim_managers.config.loader import ConfigError
from tifem.Sim_managers.unified_manager import UnifiedSimManager

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

EPS = 1.0e-3
_E, _NU = 2.0e5, 0.25
_K = _E / (3 * (1 - 2 * _NU))
_MU = _E / (2 * (1 + _NU))
_KAPPA = 1.0e-8
# id: (E, nu, Gc, ell); the column cards of the grouped partial-support case
_CARDS = {7: (2.0e5, 0.25, 0.5, 1.5), 101: (3.0e5, 0.3, 1.2, 0.8)}


def _write_column(directory, owners):
    """1 x 1 x n column of unit HEX8, one element set per owner id, node sets z0..zn."""
    mesh = hex8_box((1, 1, len(owners)), (1.0, 1.0, float(len(owners))), {})
    xyz = mesh.XYZnp
    lines = ["*NODE"]
    lines.extend(f"{i}, {x}, {y}, {z}" for i, (x, y, z) in enumerate(xyz, 1))
    lines.append("*ELEMENT, TYPE=C3D8")
    for i, conn in enumerate(mesh.get_connectivity_per_type()[0], 1):
        lines.append(", ".join(map(str, (i, *(conn + 1)))))
    for owner in sorted(set(owners)):
        members = np.flatnonzero(np.asarray(owners) == owner) + 1
        lines.extend((f"*ELSET, ELSET={owner}", ", ".join(map(str, members))))
    for level in range(len(owners) + 1):
        nodes = np.flatnonzero(np.isclose(xyz[:, 2], level)) + 1
        lines.extend((f"*NSET, NSET=z{level}", ", ".join(map(str, nodes))))
    path = directory / "column.inp"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _pf(gc, ell):
    params = {
        "model": "canonical",
        "Gc": gc,
        "ell": ell,
        "kappa": _KAPPA,
        "xi": 0.0,
        "m": 2.0,
        "a1": 2.0,
        "a2": -0.5,
        "a3": 0.0,
    }
    return {"pf_type": "spall", "params": {**params, "eta_d": 0.0, "c_alpha": 2.0}}


def _held_column(levels):
    """Lateral motion held; level k moves by k * EPS."""
    return [
        {"field": "displacement", "region": "all", "components": ["x", "y"], "value": 0.0},
        *(
            {"field": "displacement", "region": f"z{k}", "components": ["z"], "value": k * EPS}
            for k in range(levels + 1)
        ),
    ]


def _single_card_model(
    directory, approach, phase, n=8, gc=0.5, ell=2.0, after_ramp="hold", overrides=None
):
    directory.mkdir()
    damage_solver = (
        {
            "type": "staggered_iteration",
            "max_stagger": 10,
            "stagger_tol": 1e-10,
            "phi_solver": {"type": "cg", "rtol": 1e-13},
        }
        if approach == "history"
        else {
            "type": "staggered_iteration",
            "max_stagger": 10,
            "stagger_tol": 1e-10,
            "phi_solver": {"type": "pdas_cg", "rtol": 1e-12, "maxiter": 200},
        }
    )
    raw = {
        "name": "prescribed_phase",
        "mesh": {
            "file": str(_write_column(directory, (0,) * n)),
            "element_type": "hex8",
            "integration": "full",
        },
        "physics": {
            "mechanics": {"analysis_type": "quasi_static", "formulation": "small_strain"},
            "damage": {
                "enabled": True,
                "model": "phase_field",
                "pf_type": "spall",
                "solver_approach": approach,
            },
        },
        "materials": [
            {
                "id": 0,
                "regions": [0],
                "type": "Elastic",
                "Elastic": {"E": _E, "nu": _NU, "rho": 1.0},
                "PF_model": _pf(gc, ell),
            }
        ],
        "boundary_conditions": {
            "dirichlet": [
                *_held_column(n),
                {
                    "field": "phase_field",
                    "region": "z0",
                    "value": phase,
                    "after_ramp": after_ramp,
                },
            ]
        },
        "solver": {
            "time": {"total": 3.0, "dt": 1.0},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "load_predictor": "none",
                "atol": 1e-12,
                "rtol": 1e-12,
            },
            "damage": damage_solver,
        },
        "output": {"directory": str(directory / "out"), "format": "npz", "fields": []},
    }
    if overrides is not None:
        overrides(raw)
    path = directory / "model.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return UnifiedSimManager(config_path=path)


def _reference(cards, held, h_drive):
    """Nodal phase of the 1-D column with level 0 held at ``held``; ``cards`` per element.

    ``cards`` is a list of ``(gc, ell)``, ``h_drive`` the per-element drive ``H``. The last level
    has a natural boundary.
    """
    n = len(cards)
    k = np.zeros((n + 1, n + 1))
    f = np.zeros(n + 1)
    for e, ((gc, ell), h) in enumerate(zip(cards, h_drive, strict=True)):
        rows = np.s_[e : e + 2]
        reaction = gc / ell + 2.0 * (1.0 - _KAPPA) * h
        k[rows, rows] += gc * ell * np.array([[1, -1], [-1, 1]])
        k[rows, rows] += reaction * np.array([[2, 1], [1, 2]]) / 6.0
        f[rows] += 2.0 * (1.0 - _KAPPA) * h / 2.0
    phi = np.zeros(n + 1)
    phi[0] = held
    phi[1:] = np.linalg.solve(k[1:, 1:], f[1:] - k[1:, 0] * held)
    return phi


def _levels(sim):
    return np.rint(sim.position.to_numpy()[:, 2]).astype(int)


def _assert_degraded_stress(sim, phi_levels, bulk=_K, shear=_MU):
    """sigma_zz at each Gauss point: the undamaged uniaxial-strain stress times g(phi_gp).

    Element ``e`` spans levels ``e`` and ``e + 1``; four of its Gauss points sit at each of the
    two heights of the 2-point rule. The mechanics of a step reads the phase of the previous
    stagger pass, so call this after a step that left the profile unchanged.
    """
    lower, upper = phi_levels[:-1], phi_levels[1:]
    s = 0.5 - 0.5 / np.sqrt(3.0)
    phi_gp = np.stack(((1 - s) * lower + s * upper, s * lower + (1 - s) * upper), axis=1)
    g = (1.0 - _KAPPA) * (1.0 - phi_gp) ** 2 + _KAPPA
    expected = np.sort(g * (bulk + 4.0 * shear / 3.0) * EPS, axis=1)
    observed = np.sort(sim.fields.to_original_numpy("Stress")[..., 2], axis=1)
    np.testing.assert_allclose(observed[:, :4], np.repeat(expected[:, :1], 4, 1), rtol=1e-8)
    np.testing.assert_allclose(observed[:, 4:], np.repeat(expected[:, 1:], 4, 1), rtol=1e-8)


_PHASE_HISTORY = {"type": "tabular", "table": [[0.0, 0.6], [1.0, 0.6], [2.0, 0.9], [3.0, 0.2]]}


@pytest.mark.parametrize("approach", ["history", "damage_solver"])
def test_prescribed_phase_matches_the_discrete_column(tmp_path, approach):
    """The held end follows the prescribed history and never heals: at t = 3 the prescribed
    0.2 is below the committed 0.9, so 0.9 is held and the profile stays that of t = 2."""
    sim = _single_card_model(tmp_path / "model", approach, _PHASE_HISTORY)
    strategy = sim.strategy
    strategy.initialize()
    levels = _levels(sim)
    held_by_step = (0.6, 0.9, 0.9)
    for step, held in enumerate(held_by_step):
        result = strategy._advance()
        assert result.converged
        strategy._time, strategy._step_count = result.time, result.step
        h = sim.History.to_numpy() if approach == "history" else None
        drive = 0.5 * _K * EPS**2
        if h is not None:
            np.testing.assert_allclose(h, drive, rtol=1e-10)
        expected = _reference([(0.5, 2.0)] * 8, held, [drive] * 8)
        phi = sim.Phi.to_numpy()
        np.testing.assert_allclose(phi, expected[levels], rtol=0, atol=1e-9, err_msg=f"step {step}")
    _assert_degraded_stress(sim, expected)


@pytest.mark.parametrize("approach", ["history", "damage_solver"])
def test_first_tangent_is_assembled_at_the_held_values(tmp_path, approach):
    """The phase solve holds the prescribed level before it assembles its operator, so the
    first tangent and residual are formed at the values the solve keeps there."""
    sim = _single_card_model(tmp_path / "model", approach, 0.6)
    strategy = sim.strategy
    strategy.initialize()
    held = _levels(sim) == 0
    op = strategy._pf_op
    assembled_at = []
    update_operator = op.update_operator

    def spy(*args, **kwargs):
        assembled_at.append(sim.Phi.to_numpy()[held].copy())
        return update_operator(*args, **kwargs)

    op.update_operator = spy
    strategy._advance()
    assert assembled_at, "the phase operator was never assembled"
    np.testing.assert_array_equal(assembled_at[0], 0.6)


def test_released_phase_condition_frees_the_end(tmp_path):
    """after_ramp: release frees the prescribed level after the ramp: at t = 1 the bottom is held
    at 0.1, below the far field; at t = 2 the whole column relaxes to the uniform solution
    ``2 H / (Gc / ell + 2 H)``, kept at least at the committed phase (no healing). A held
    condition would keep the bottom at 0.1."""
    ramp = {"type": "ramp", "start": 0.0, "end": 0.1, "t_start": 0.0, "t_end": 1.0}
    sim = _single_card_model(tmp_path / "model", "history", ramp, after_ramp="release")
    strategy = sim.strategy
    strategy.initialize()
    levels = _levels(sim)
    drive = 0.5 * _K * EPS**2
    first = _reference([(0.5, 2.0)] * 8, 0.1, [drive] * 8)
    free = 2.0 * (1.0 - _KAPPA) * drive / (0.5 / 2.0 + 2.0 * (1.0 - _KAPPA) * drive)
    for expected in (first, np.maximum(first, free)):
        result = strategy._advance()
        assert result.converged
        strategy._time, strategy._step_count = result.time, result.step
        np.testing.assert_allclose(sim.Phi.to_numpy(), expected[levels], rtol=0, atol=1e-9)
    assert first[0] < free  # the release is visible at the bottom


def test_phase_value_outside_unit_interval_is_refused(tmp_path):
    with pytest.raises(ConfigError, match=r"its values must lie in \[0, 1\]"):
        _single_card_model(tmp_path / "model", "history", 1.5)


def _grouped_model(directory, owners, phase_region, phase):
    """Column with one card per owner id: ``_CARDS`` carry spall AT2, owner 0 is undamaged."""
    directory.mkdir()
    cards = []
    for owner in sorted(set(owners)):
        young, nu, *pf = _CARDS.get(owner, (_E, _NU))
        card = {
            "id": owner,
            "regions": [owner],
            "type": "Elastic",
            "Elastic": {"E": young, "nu": nu, "rho": 1.0},
        }
        if pf:
            card["PF_model"] = _pf(*pf)
        cards.append(card)
    raw = {
        "name": "prescribed_phase_grouped",
        "mesh": {
            "file": str(_write_column(directory, owners)),
            "element_type": "hex8",
            "integration": "full",
        },
        "physics": {
            "mechanics": {"analysis_type": "quasi_static", "formulation": "small_strain"},
            "damage": {
                "enabled": True,
                "model": "auto" if 0 in owners else "phase_field",
                "pf_type": "spall",
                "solver_approach": "history",
            },
        },
        "materials": cards,
        "boundary_conditions": {
            "dirichlet": [
                *_held_column(len(owners)),
                {"field": "phase_field", "region": phase_region, "value": phase},
            ]
        },
        "solver": {
            "time": {"total": 1.0, "dt": 1.0, "cutback": {"enabled": True, "max_cuts": 1}},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "load_predictor": "none",
                "atol": 1e-12,
                "rtol": 1e-12,
            },
            "damage": {
                "type": "staggered_iteration",
                "on_stagger_failure": "raise",
                "max_stagger": 20,
                "stagger_tol": 1e-11,
                "phi_solver": {"type": "cg", "preconditioner": "none", "rtol": 1e-13},
            },
        },
        "optimization": {"field_allocation": "global"},
        "output": {"directory": str(directory / "out"), "format": "npz", "fields": []},
    }
    path = directory / "model.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return UnifiedSimManager(config_path=path)


def _drive(owner):
    young, nu, *_ = _CARDS.get(owner, (_E, _NU))
    return 0.5 * young / (3 * (1 - 2 * nu)) * EPS**2


@pytest.mark.parametrize(
    ("owners", "region", "support"),
    [((7, 101, 7, 101), "z0", slice(0, 5)), ((0, 7, 101, 7), "z4", slice(1, 5))],
    ids=["grouped_full_support", "partial_support"],
)
def test_prescribed_phase_on_grouped_spall_routes(tmp_path, owners, region, support):
    """Distinct spall cards (and an undamaged owner on the partial route): the held phase and
    each element's own Gc, ell and drive against the discrete column; the column with the
    damaged owners exchanged must differ by more than 1e-3. On the partial route the phase lives
    on levels 1..4 (the undamaged element carries none) with a natural boundary at level 1."""
    held = 0.7
    sim = _grouped_model(tmp_path / "model", owners, region, held)
    strategy = sim.strategy
    strategy.initialize()
    result = strategy._advance()
    assert result.converged
    damaged = [owner for owner in owners if owner in _CARDS]
    swap = {7: 101, 101: 7}

    def column(cards_of):
        """Phase per support level; ``_reference`` holds its first level, so a held top is
        solved on the reversed column."""
        params = [_CARDS[o][2:] for o in cards_of]
        drives = [_drive(o) for o in cards_of]
        if region == "z0":
            return _reference(params, held, drives)
        return _reference(params[::-1], held, drives[::-1])[::-1]

    expected = column(damaged)
    swapped = column([swap[o] for o in damaged])
    levels = _levels(sim)
    support_dofs = getattr(sim.fields, "phase_support", None)
    node_levels = levels if support_dofs is None else levels[support_dofs.dofs.dof2node]
    assert set(node_levels) == set(range(support.start, support.stop))
    phi = sim.Phi.to_numpy()
    np.testing.assert_allclose(phi, expected[node_levels - support.start], rtol=0, atol=1e-9)
    assert np.abs(expected - swapped).max() > 1e-3


_ETA, _GC_FE, _ELL_FE = 2.0e-4, 0.5, 2.0  # [s], [J/m^2], [m]: forward-Euler column


def _forward_euler_model(directory, n=8):
    directory.mkdir()
    raw = {
        "name": "prescribed_phase_forward_euler",
        "mesh": {
            "file": str(_write_column(directory, (0,) * n)),
            "element_type": "hex8",
            "integration": "full",
        },
        "physics": {
            "mechanics": {"analysis_type": "explicit_dynamic", "formulation": "total_lagrangian"},
            "damage": {
                "enabled": True,
                "model": "phase_field",
                "pf_type": "spall",
                "solver_approach": "explicit",
                "pf_viscosity": _ETA,
            },
        },
        "materials": [
            {
                "id": 0,
                "regions": [0],
                "type": "JohnsonCook",
                "Physical": {"rho": 7850.0, "cp": 450.0, "taylor_quinney": 0.9},
                "Elastic": {"E": 210.0e9, "nu": 0.3},
                "Plastic": {
                    "A": 792.0e6,
                    "B": 510.0e6,
                    "n": 0.26,
                    "C": 0.014,
                    "m": 1.03,
                    "edot0": 1.0,
                    "T_ref": 293.0,
                    "T_melt": 1793.0,
                },
                "PF_model": _pf(_GC_FE, _ELL_FE),
            }
        ],
        "boundary_conditions": {
            "dirichlet": [
                {"field": "displacement", "region": "all", "value": 0.0},
                {"field": "phase_field", "region": "z0", "value": 0.8},
            ]
        },
        "solver": {
            "time": {"total": 1.0, "dt": "auto", "n_steps": 12, "cfl_factor": 0.5},
            "mechanical": {"type": "explicit_central_diff"},
        },
        "optimization": {"ti_type": "f64"},
        "output": {"directory": str(directory / "out"), "format": "npz", "fields": []},
    }
    path = directory / "model.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return UnifiedSimManager(config_path=path)


def test_prescribed_phase_on_the_forward_euler_sweep(tmp_path, monkeypatch):
    """Explicit forward-Euler phase at rest (no strain, so ``R = K phi``) with the bottom held.

    Each sweep is ``phi <- clip(max(phi - dt R(phi) / m, phi), 0, 1)`` with the lumped damage
    mass ``m = int eta Gc / (c_alpha ell) N`` per level, then the held level is set to
    ``max(0.8, phi)``; the reference repeats the strategy's sub-sweep count and step sizes.
    """
    sim = _forward_euler_model(tmp_path / "model")
    strategy = sim.strategy
    strategy.initialize()
    sweeps = []
    count = strategy._damage_substeps
    monkeypatch.setattr(
        strategy, "_damage_substeps", lambda tag: sweeps.append(count(tag)) or sweeps[-1]
    )
    levels = _levels(sim)
    n = 8
    stiffness = np.zeros((n + 1, n + 1))
    for e in range(n):
        rows = np.s_[e : e + 2]
        stiffness[rows, rows] += 2.0 * _GC_FE * _ELL_FE / 2.0 * np.array([[1, -1], [-1, 1]])
        stiffness[rows, rows] += _GC_FE / (2.0 * _ELL_FE) * 2.0 * np.array([[2, 1], [1, 2]]) / 6.0
    mass = np.full(n + 1, _ETA * _GC_FE / (2.0 * _ELL_FE))
    mass[[0, -1]] *= 0.5
    observed_mass = np.array([sim.Mass_phi.to_numpy()[levels == k].sum() for k in range(n + 1)])
    np.testing.assert_allclose(observed_mass, mass, rtol=1e-12)
    phi = np.zeros(n + 1)
    for _ in range(12):
        sweeps.clear()
        result = strategy._advance()
        assert result.converged
        strategy._time, strategy._step_count = result.time, result.step
        n_sub = sweeps[0] if sweeps else 1
        for _sweep in range(n_sub):
            trial = phi - (result.dt / n_sub) * (stiffness @ phi) / mass
            phi = np.clip(np.maximum(trial, phi), 0.0, 1.0)
            phi[0] = max(0.8, phi[0])
        np.testing.assert_allclose(sim.Phi.to_numpy(), phi[levels], rtol=0, atol=1e-12)
    assert phi[1] > 0.05  # the held value has spread into the column


_DT_EXPLICIT = 1.0e-4  # [s], below the column's wave-speed limit (unit cubes, rho = 1)


def _explicit_dynamic(raw):
    """Explicit central differences on the Johnson-Cook phase-field route, the column at rest.

    Every node is held at zero displacement, so the drive is zero and the phase equation is the
    homogeneous one: the held end decays into the column over ``ell``.
    """
    card = raw["materials"][0]
    card.update(
        type="JohnsonCook",
        Physical={"rho": 1.0, "cp": 450.0, "taylor_quinney": 0.0},
        Elastic={"E": _E, "nu": _NU},
        Plastic={
            "A": 1.0e12,
            "B": 0.0,
            "n": 1.0,
            "C": 0.0,
            "m": 1.0,
            "edot0": 1.0,
            "T_ref": 293.0,
            "T_melt": 1.0e12,
        },
    )
    raw["physics"]["mechanics"].update(
        analysis_type="explicit_dynamic", formulation="total_lagrangian"
    )
    phase = raw["boundary_conditions"]["dirichlet"][-1]
    raw["boundary_conditions"]["dirichlet"] = [
        {"field": "displacement", "region": "all", "value": 0.0},
        phase,
    ]
    raw["solver"]["time"] = {"total": 3 * _DT_EXPLICIT, "dt": _DT_EXPLICIT}
    raw["solver"]["mechanical"] = {"type": "explicit_central_diff"}
    raw["optimization"] = {"ti_type": "f64"}


def _staggered_thermal(raw):
    """Thermal PDE on: the run steps through the thermo-mechanical stagger.

    The coupling is inert (no expansion, no plastic heat, uniform initial temperature), so the
    phase solve sees the same drive as without the thermal PDE.
    """
    raw["physics"]["thermal"] = {
        "enabled": True,
        "coupling": "staggered",
        "initial_temperature": 293.15,
    }
    raw["solver"]["thermal"] = {
        "type": "implicit",
        "linear_solver": "cg",
        "preconditioner": "diagonal",
        "rtol": 1e-13,
        "maxiter": 2000,
    }
    raw["materials"][0]["Thermal"] = {
        "thermal_expansion": 0.0,
        "specific_heat": 460.0,
        "QT_factor": 0.0,
        "conductivity": 45.0,
    }


@pytest.mark.parametrize(
    ("overrides", "time_scale", "strategy_name", "strained"),
    [
        (_explicit_dynamic, _DT_EXPLICIT, "ExplicitDynamicPFFStrategy", False),
        (_staggered_thermal, 1.0, "StaggeredMultiPhysicsStrategy", True),
    ],
    ids=["explicit_pff", "staggered_thermal"],
)
def test_prescribed_phase_on_the_explicit_and_thermal_routes(
    tmp_path, overrides, time_scale, strategy_name, strained
):
    """The held end on the explicit phase-field route and on the thermo-mechanical stagger.

    Both solve the same phase equation as the quasi-static route once per step (the stagger at
    the uniform drive ``H = K eps^2 / 2``, the explicit column at rest with ``H = 0``); the
    prescribed history 0.6, 0.9, 0.2 is held at 0.6, 0.9 and then
    at the committed 0.9 (no healing), against the discrete column.
    """
    history = {
        "type": "tabular",
        "table": [[t * time_scale, v] for t, v in _PHASE_HISTORY["table"]],
    }
    sim = _single_card_model(tmp_path / "model", "history", history, overrides=overrides)
    strategy = sim.strategy
    assert type(strategy).__name__ == strategy_name
    strategy.initialize()
    levels = _levels(sim)
    drive = 0.5 * _K * EPS**2 if strained else 0.0
    for step, held in enumerate((0.6, 0.9, 0.9)):
        result = strategy._advance()
        assert result.converged
        strategy._time, strategy._step_count = result.time, result.step
        expected = _reference([(0.5, 2.0)] * 8, held, [drive] * 8)
        np.testing.assert_allclose(
            sim.Phi.to_numpy(), expected[levels], rtol=0, atol=1e-9, err_msg=f"step {step}"
        )


# Coupled run: (Gc, ell) per driver; both canonical AT2, distinct so the profiles differ.
_COUPLED_CARDS = {"spall": (0.5, 2.0), "asb": (1.5, 0.7)}
_SPALL_HISTORY = [[0.0, 0.6], [1.0, 0.6], [2.0, 0.9], [3.0, 0.2]]
_SHEAR_HISTORY = [[0.0, 0.3], [1.0, 0.3], [2.0, 0.5], [3.0, 0.1]]


def _coupled_explicit(raw):
    """The explicit column at rest with ``pf_type: coupled``: a spall and a shear driver."""
    _explicit_dynamic(raw)
    raw["physics"]["damage"]["pf_type"] = "coupled"
    params = {name: _pf(*card)["params"] for name, card in _COUPLED_CARDS.items()}
    raw["materials"][0]["PF_model"] = {"pf_type": "coupled", "params": params}
    raw["boundary_conditions"]["dirichlet"].append(
        {
            "field": "phase_field_shear",
            "region": "z0",
            "value": {
                "type": "tabular",
                "table": [[t * _DT_EXPLICIT, v] for t, v in _SHEAR_HISTORY],
            },
        }
    )


def test_prescribed_phase_on_both_coupled_fields(tmp_path):
    """``phase_field`` holds the spall field and ``phase_field_shear`` the shear field.

    Column at rest (zero drive on both drivers, so the cross-coupling does not enter): each
    field solves its own homogeneous equation with its own Gc and ell, held at its own history.
    The spall field is held at 0.6, 0.9, 0.9 and the shear field at 0.3, 0.5, 0.5: each field's
    floor is its own committed phase, so neither heals when its prescribed value drops.
    """
    from tifem.Sim_managers.strategies._prescribed_phase import prescribed_phase_of

    history = {"type": "tabular", "table": [[t * _DT_EXPLICIT, v] for t, v in _SPALL_HISTORY]}
    sim = _single_card_model(tmp_path / "model", "history", history, overrides=_coupled_explicit)
    operators = sim.components.fe_operators
    spall_hold = prescribed_phase_of(operators["phase_field"])
    shear_hold = prescribed_phase_of(operators["phase_field_shear"])
    assert spall_hold is not None and shear_hold is not None and spall_hold is not shear_hold
    strategy = sim.strategy
    strategy.initialize()
    levels = _levels(sim)
    for step, (spall, shear) in enumerate(((0.6, 0.3), (0.9, 0.5), (0.9, 0.5))):
        result = strategy._advance()
        assert result.converged
        strategy._time, strategy._step_count = result.time, result.step
        for field, held, card in (("Phi", spall, "spall"), ("Phi_shear", shear, "asb")):
            expected = _reference([_COUPLED_CARDS[card]] * 8, held, [0.0] * 8)
            np.testing.assert_allclose(
                getattr(sim, field).to_numpy(),
                expected[levels],
                rtol=0,
                atol=1e-9,
                err_msg=f"{field}, step {step}",
            )


def test_shear_phase_entry_needs_a_coupled_run(tmp_path):
    def shear_entry(raw):
        raw["boundary_conditions"]["dirichlet"][-1]["field"] = "phase_field_shear"

    with pytest.raises(ConfigError, match="only pf_type='coupled' has a shear phase field"):
        _single_card_model(tmp_path / "model", "history", 0.5, overrides=shear_entry)
