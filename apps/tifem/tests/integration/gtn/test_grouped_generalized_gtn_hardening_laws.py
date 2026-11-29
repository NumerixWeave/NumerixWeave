"""Grouped explicit generalized GTN with four distinct porous cards on one HEX8 column.

Each element owns one card: Voce with Hill48, PowerLawModel with Yld2004-18p, PowerLawSimp
with Yld2011-27p and Johnson-Cook with Hill48, each with its own elastic moduli and
density, rate sensitivity, thermal softening and adiabatic heating; two cards nucleate
voids by strain. Every node follows a prescribed affine path, so each element's history,
stress and nodal force are checked against the independent oracle of its own card, and
the oracle of a swapped owner misses by far more than the tolerance.
"""

import gc
import json
import os
from itertools import pairwise

import numpy as np
import pytest
import taichi as ti
import yaml
from _helpers.generalized_gtn_reference import (
    advance_reference,
    load_reference,
    seed_reference,
    yld_criterion_card,
)
from _helpers.tiny_hex8_mesh import hex8_box

from tifem.Sim_managers.config.predicates import uses_grouped_generalized_gtn
from tifem.Sim_managers.unified_manager import UnifiedSimManager

_DT = 0.01
_TRACTION = 40.0
_FRAMES = (
    np.eye(3),
    np.array([[1.004, 0.001, 0.0], [0.0, 0.999, 0.0003], [0.0, 0.0, 1.001]]),
    np.array([[1.007, 0.0014, 0.0002], [0.0, 0.9985, 0.0004], [0.0, 0.0, 1.0016]]),
    np.array([[1.0105, 0.0019, 0.0003], [0.0, 0.998, 0.0006], [0.0, 0.0, 1.0022]]),
)
_HILL = dict(zip("FGHLMN", (0.4, 0.55, 0.5, 1.4, 1.6, 1.5), strict=True))
# Specific heat in the stress units of the cards: rho cp ~ 0.8 MPa/K heats a few kelvin
# per step, enough for the thermal softening to move the stress well past the tolerance.
_CP = 1.0e-4
_OWNERS = (3, 5, 9, 11)


def _card(owner, law, plastic, criterion, elastic, f0, nucleation):
    gtn = {"q1": 1.5, "q2": 1.0, "fc": 0.15, "ff": 0.25, "initial_void_fraction": f0}
    if nucleation:
        gtn.update(f_N=0.04, nucleation_strain=0.005, gaussian_width=0.004)
    else:
        gtn["f_N"] = 0.0
    return {
        "id": owner,
        "regions": [owner],
        "type": law,
        "Elastic": elastic,
        "Thermal": {"specific_heat": _CP, "QT_factor": 0.9},
        "Plastic": plastic,
        "GTN": gtn,
        "Criterion": criterion,
        "Behaviour": {
            "model": "GeneralizedAnisotropicGTN",
            "options": {"mode": "explicit", "max_iter": 60, "rel_tol": 1e-12},
        },
    }


def _cards():
    hill = {"model": "hill48", "params": _HILL}
    return [
        _card(
            3,
            "VoceHardening",
            {
                "sigma0": 300.0,
                "Q_inf": 150.0,
                "b": 12.0,
                "edot0": 1e-3,
                "m": 0.03,
                "alpha": 1.5e-3,
                "T_ref": 293.0,
            },
            hill,
            {"E": 2.0e5, "nu": 0.3, "rho": 7800.0},
            0.03,
            True,
        ),
        _card(
            5,
            "PowerLawModel",
            {
                "sigma0": 320.0,
                "eps0": 0.01,
                "n": 0.15,
                "edot0": 2e-3,
                "m": 0.02,
                "k": 1.2,
                "T_melt": 1700.0,
            },
            yld_criterion_card("yld2004_18p"),
            {"E": 1.9e5, "nu": 0.31, "rho": 7700.0},
            0.02,
            False,
        ),
        _card(
            9,
            "PowerLawSimp",
            {"sigma0": 280.0, "K": 300.0, "n": 0.45},
            yld_criterion_card("yld2011_27p"),
            {"E": 2.1e5, "nu": 0.29, "rho": 7900.0},
            0.025,
            True,
        ),
        _card(
            11,
            "JohnsonCook",
            {
                "A": 310.0,
                "B": 250.0,
                "n": 0.35,
                "C": 0.025,
                "edot0": 1e-3,
                "m": 1.05,
                "T_ref": 293.0,
                "T_melt": 1750.0,
            },
            hill,
            {"E": 2.05e5, "nu": 0.28, "rho": 7850.0},
            0.02,
            False,
        ),
    ]


_RUNTIME = {"arch": ti.cpu, "default_fp": ti.f64}
# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE.
if not os.environ.get("TI_OFFLINE_CACHE"):
    _RUNTIME["offline_cache"] = False
# Four porous kernels, two of them Yld: with the CFG passes on, their CPU compile takes over
# three hours and ~44 GB; off, minutes (as ticonstit's generalized-GTN tests run). The passes
# stay off unless NW_TI_DEFAULT_PASSES=1 asks for Taichi's default runtime, which the
# cluster lane uses for this file.
if os.environ.get("NW_TI_DEFAULT_PASSES") != "1":
    _RUNTIME.update(cfg_optimization=False, advanced_optimization=False)


@pytest.fixture(autouse=True)
def cpu_runtime():
    # Keep independent fixtures in fresh runtimes. See lesson L20261111-xcsy.
    gc.collect()
    ti.init(**_RUNTIME)
    yield
    gc.collect()
    ti.init(**_RUNTIME)


def _input(tmp_path):
    mesh = hex8_box((1, 1, 4), (1.0, 1.0, 4.0), {"bottom": "z-", "top": "z+"})
    xyz, conn = mesh.XYZnp, mesh.get_connectivity_per_type()[0]
    lines = ["*NODE", *(f"{n}, {x}, {y}, {z}" for n, (x, y, z) in enumerate(xyz, 1))]
    lines.append("*ELEMENT, TYPE=C3D8")
    for e, nodes in enumerate(conn, 1):
        lines.append(", ".join(map(str, (e, *(nodes + 1)))))
    for e, owner in enumerate(_OWNERS, 1):
        lines.extend((f"*ELSET, ELSET={owner}", str(e)))
    lines.extend(("*NSET, NSET=top", ", ".join(map(str, np.flatnonzero(xyz[:, 2] == 4) + 1))))
    constraints = []
    for n, point in enumerate(xyz, 1):
        region = f"n{n}"
        lines.extend((f"*NSET, NSET={region}", str(n)))
        for i, axis in enumerate("xyz"):
            table = [[j * _DT, float(((F - np.eye(3)) @ point)[i])] for j, F in enumerate(_FRAMES)]
            constraints.append(
                {
                    "field": "displacement",
                    "region": region,
                    "components": [axis],
                    "value": {"type": "tabular", "table": table},
                }
            )
    mesh_path = tmp_path / "column.inp"
    mesh_path.write_text("\n".join(lines) + "\n")
    raw = {
        "name": "generalized_gtn_four_laws",
        "mesh": {"file": str(mesh_path), "element_type": "hex8", "integration": "full"},
        "physics": {
            "mechanics": {"analysis_type": "explicit_dynamic", "formulation": "total_lagrangian"},
            "damage": {"enabled": True, "model": "gtn", "ramp_window": 3},
        },
        "materials": _cards(),
        "boundary_conditions": {
            "dirichlet": constraints,
            "loads": [{"type": "traction", "region": "top", "value": [0.0, 0.0, _TRACTION]}],
        },
        "solver": {
            "time": {"total": (len(_FRAMES) - 1) * _DT, "dt": _DT},
            "mechanical": {"type": "explicit_central_diff"},
        },
        "optimization": {"field_allocation": "global", "enable_morton_sort": False},
        "output": {"directory": str(tmp_path / "out"), "format": "npz", "fields": ["stress"]},
    }
    path = tmp_path / "input.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path, xyz, conn


def _force(oracle, xyz, conn, stress, deformation):
    internal = np.zeros_like(xyz)
    for nodes, raw in zip(conn, stress, strict=True):
        P = np.linalg.det(deformation) * oracle.to_tensor(raw) @ np.linalg.inv(deformation).T
        signs = np.sign(xyz[nodes] - xyz[nodes].mean(axis=0))
        internal[nodes] += signs @ P.T / 4
    internal[xyz[:, 2] == 4, 2] -= _TRACTION
    return internal


def _tolerance(_card):
    # The tolerance of the existing grouped parity checks, for every criterion.
    return 2e-9


def test_four_hardening_laws_and_criteria_match_their_own_card_oracles(tmp_path):
    path, xyz, conn = _input(tmp_path)
    manager = UnifiedSimManager(config_path=path)
    config = manager.config
    assert uses_grouped_generalized_gtn(config)
    operator = manager.components.fe_operators["mechanical"]
    assert operator.grouped_generalized_gtn and len(operator.group_operators) == 4
    cards = {card.id: card for card in config.materials}
    dm = manager.domain_manager
    assert [config.materials[i].id for i in dm.mat_id_orig] == list(_OWNERS)
    for owner in _OWNERS:
        law = manager._materials[owner]
        assert law.heat_factor > 0.0
        assert (
            type(law.StressModel.plastic).__name__
            == {
                "VoceHardening": "VoceHardeningModel",
                "PowerLawModel": "PowerLawModel",
                "PowerLawSimp": "PowerLawSimp",
                "JohnsonCook": "JohnsonCook",
            }[cards[owner].type]
        )
    manager.strategy.initialize()
    fields = manager.fields
    oracle = load_reference()
    history = [seed_reference(oracle, cards[owner], 293.15) for owner in _OWNERS]
    frame = [np.eye(3) for _ in _OWNERS]
    tolerance = np.array([_tolerance(cards[owner]) for owner in _OWNERS])
    mass = np.zeros(len(xyz))
    np.add.at(mass, conn.ravel(), np.repeat([cards[o].Elastic.rho / 8 for o in _OWNERS], 8))
    np.testing.assert_allclose(manager.Mass.to_numpy(), mass, rtol=1e-12)
    report = {"accepted": [], "owner_swap_margin": {}}
    # Strain nucleation is visible: the same cards without it end with less porosity.
    plain = {
        owner: cards[owner].model_copy(
            update={"GTN": cards[owner].GTN.model_copy(update={"f_N": 0.0})}
        )
        for owner in (3, 9)
    }
    plain_history = {owner: history[_OWNERS.index(owner)] for owner in plain}
    for j, (F0, F) in enumerate(pairwise(_FRAMES), 1):
        strategy = manager.strategy
        result = strategy._advance()
        assert result.converged
        strategy._time, strategy._step_count = result.time, result.step
        assert result.time == pytest.approx(j * _DT) and result.dt == pytest.approx(_DT)
        previous, previous_frame = history, frame
        for owner, card in plain.items():
            e = _OWNERS.index(owner)
            plain_history[owner] = advance_reference(
                oracle, card, plain_history[owner], F0, F, previous_frame[e], np.eye(3), _DT
            )[0]
        steps = [
            advance_reference(oracle, cards[owner], state, F0, F, Q, np.eye(3), _DT)
            for owner, state, Q in zip(_OWNERS, history, frame, strict=True)
        ]
        history, frame, status = (list(x) for x in zip(*steps, strict=True))
        assert status == ["plastic"] * 4
        stress = np.asarray([state["sig"] for state in history])
        errors = {}
        for name in ("alpha", "f", "alphadot", "T", "W", "chi_max", "isnuc", "material_failed"):
            actual = fields.to_original_numpy(f"gtn_{name}")
            expected = np.asarray([state[name] for state in history], dtype=float)[:, None]
            for e in range(4):
                np.testing.assert_allclose(
                    actual[e],
                    np.broadcast_to(expected[e], actual[e].shape),
                    rtol=tolerance[e],
                    atol=1e-10,
                    err_msg=f"{name} element {e} step {j}",
                )
            errors[name] = float(np.max(np.abs(actual - expected)))
        actual = manager.Stress.to_numpy()
        for e in range(4):
            np.testing.assert_allclose(
                actual[e],
                np.broadcast_to(stress[e], actual[e].shape),
                rtol=tolerance[e],
                atol=1e-8,
                err_msg=f"Stress element {e} step {j}",
            )
        errors["Stress"] = float(np.max(np.abs(actual - stress[:, None])))
        np.testing.assert_allclose(
            manager.Force.to_numpy(),
            _force(oracle, xyz, conn, stress, F),
            rtol=tolerance.max(),
            atol=1e-8 * np.max(np.abs(stress)),
        )
        actual = fields.to_original_numpy("gtn_Q")
        np.testing.assert_allclose(
            actual, np.broadcast_to(np.asarray(frame)[:, None], actual.shape), rtol=0, atol=1e-12
        )
        # Owner swap: the next owner's card from the same old state and kinematics.
        for e, owner in enumerate(_OWNERS):
            other = _OWNERS[(e + 1) % 4]
            swapped, _, _ = advance_reference(
                oracle, cards[other], previous[e], F0, F, previous_frame[e], np.eye(3), _DT
            )
            miss = np.max(np.abs(swapped["sig"] - stress[e])) / np.max(np.abs(stress[e]))
            margin = float(miss / tolerance[e])
            key = f"{owner}->{other}"
            report["owner_swap_margin"][key] = min(
                margin, report["owner_swap_margin"].get(key, margin)
            )
            assert margin > 1e3, (key, j, miss)
        report["accepted"].append({"time": result.time, "max_abs_error": errors})
    temperature = fields.to_original_numpy("gtn_T")[:, 0]
    assert np.all(temperature > 293.15 + 1.0)
    porosity = fields.to_original_numpy("gtn_f")[:, 0]
    for owner, state in plain_history.items():
        assert porosity[_OWNERS.index(owner)] > state["f"] + 1e-4, owner
    (tmp_path / "four_laws_reference.json").write_text(json.dumps(report, indent=2) + "\n")
    print("\nfour-law owner-swap margins (miss / tolerance):", report["owner_swap_margin"])
