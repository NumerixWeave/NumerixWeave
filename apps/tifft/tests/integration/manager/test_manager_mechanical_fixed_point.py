"""``solver.mechanical.nonlinear_mode: anderson_fixed_point`` through ``UnifiedSimManager``.

The reference is the same deck on the default Krylov route (single linear CG solve, tight
``rtol``): on stateless elastic mechanics both routes solve the same equilibrium, so the
strain, stress and damage fields agree to the solver tolerances. The phase-field solve is
bounded FISTA in every test here.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from nw_capabilities.experimental import ExperimentalOptionWarning
from tifft.Sim_managers.config.schema import SimConfig
from tifft.Sim_managers.unified_manager import UnifiedSimManager

_VOIGT = ("eps_xx", "eps_yy", "eps_zz", "eps_xy", "eps_yz", "eps_zx")


def _deck(
    out: Path,
    *,
    fixed_point: bool,
    damage: bool,
    eps_xx: float,
    n_steps: int,
    tolerance: float = 1e-10,
) -> dict:
    # AT2 damages gradually from zero load; the AT1 threshold snaps a voxel to full damage.
    pf = [
        {"Gc": 1.0, "ell": 0.25, "model": "at2_miehe"},
        {"Gc": 0.5, "ell": 0.25, "model": "at2_miehe"},
    ]
    mechanical: dict[str, Any] = {"linear_solver": "cg", "rtol": 1e-11, "krylov_maxiter": 4000}
    if fixed_point:
        mechanical = {
            "nonlinear_mode": "anderson_fixed_point",
            "fixed_point": {
                "tolerance": tolerance,
                "anderson": {"max_iterations": 1000, "max_evaluations": 3000},
            },
        }
    deck: dict[str, Any] = {
        "name": "mechanical_fixed_point",
        "allow_experimental": fixed_point,
        "grid": {"dims": (8, 8, 8), "spacing": 0.125},
        "physics": {"damage": {"enabled": damage, "model": "phase_field" if damage else "none"}},
        "materials": [
            {
                "id": i,
                "type": "Elastic",
                "Elastic": {"K": (17.3e3, 5.8e3)[i], "G": (8.0e3, 1.0e3)[i]},
                **({"PF_model": {"pf_type": "spall", "params": pf[i]}} if damage else {}),
            }
            for i in (0, 1)
        ],
        "microstructure": {
            "type": "random_spheres",
            "params": {
                "nphases": 2,
                "volume_fraction": 0.2,
                "r_min": 1.0,
                "r_max": 2.0,
                "seed": 7,
            },
        },
        "loading": {
            "control": "strain",
            "components": [
                {
                    "field": f,
                    "value": (
                        {
                            "type": "ramp",
                            "start": 0.0,
                            "end": eps_xx,
                            "t_start": 0.0,
                            "t_end": float(n_steps),
                        }
                        if f == "eps_xx"
                        else 0.0
                    ),
                }
                for f in _VOIGT
            ],
        },
        "solver": {
            "time": {"total": float(n_steps), "n_steps": n_steps, "dt": 1.0},
            "mechanical": mechanical,
        },
        "output": {"directory": str(out), "format": "npz", "fields": ["stress"]},
    }
    if damage:
        deck["solver"]["damage"] = {
            "max_stagger": 8,
            "stagger_tol": 1e-8,
            "phi_solver": {"type": "fista", "rtol": 1e-10, "maxiter": 2000},
        }
    return deck


def _run(deck: dict) -> tuple[UnifiedSimManager, list]:
    manager = UnifiedSimManager(config=SimConfig.model_validate(deck))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ExperimentalOptionWarning)
        results = manager.run()
    return manager, results


def _fields(manager: UnifiedSimManager) -> dict[str, np.ndarray]:
    sd = manager._bridge.sim_data
    out = {"strain": sd.strain.to_numpy(), "stress": sd.stress.to_numpy()}
    if manager._bridge.damage_full is not None:
        out["damage"] = np.asarray(manager._bridge.damage_full.to_numpy())
    return out


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1e-300))


def test_elastic_fixed_point_reaches_the_krylov_root(tmp_path: Path) -> None:
    kw = {"damage": False, "eps_xx": 1e-3, "n_steps": 2}
    ref, _ = _run(_deck(tmp_path / "ref", fixed_point=False, **kw))
    fp, results = _run(_deck(tmp_path / "fp", fixed_point=True, **kw))
    for res in results:
        mech = res.diagnostics["mech"]
        assert mech["converged"]
        assert mech["mechanical_mode"] == "anderson_reference_fixed_point"
    assert fp._bridge.sim_manager.mechanical_mode == "fixed_point"
    a, b = _fields(fp), _fields(ref)
    assert _rel(a["strain"], b["strain"]) < 1e-8
    assert _rel(a["stress"], b["stress"]) < 1e-8
    manifest = json.loads((tmp_path / "fp" / "manifest.json").read_text())
    record = manifest["mechanical_fixed_point"]
    assert record["tolerance"] == pytest.approx(1e-10)
    assert record["work"]["subproblems"] >= 2
    assert record["work"]["residual_evaluations"] > record["work"]["subproblems"]
    assert "solver.mechanical.nonlinear_mode" in json.dumps(manifest["experimental_options"])


def test_damaged_fixed_point_run_matches_the_krylov_run(tmp_path: Path) -> None:
    kw = {"damage": True, "eps_xx": 8e-3, "n_steps": 3}
    ref, ref_results = _run(_deck(tmp_path / "ref", fixed_point=False, **kw))
    fp, results = _run(_deck(tmp_path / "fp", fixed_point=True, tolerance=1e-9, **kw))
    a, b = _fields(fp), _fields(ref)
    assert float(np.max(b["damage"])) > 0.1, "the reference deck must damage"
    assert _rel(a["damage"], b["damage"]) < 1e-7
    assert _rel(a["stress"], b["stress"]) < 1e-7
    assert [r.diagnostics["mech"]["converged"] for r in results] == [
        r.diagnostics["mech"]["converged"] for r in ref_results
    ]


def test_fixed_point_needs_the_opt_in_and_its_own_mode(tmp_path: Path) -> None:
    deck = _deck(tmp_path / "x", fixed_point=True, damage=False, eps_xx=1e-3, n_steps=1)
    deck["allow_experimental"] = False
    with pytest.raises(ValidationError, match="allow_experimental"):
        SimConfig.model_validate(deck)
    deck = _deck(tmp_path / "x", fixed_point=True, damage=False, eps_xx=1e-3, n_steps=1)
    deck["solver"]["mechanical"]["nonlinear_mode"] = "auto"
    with pytest.raises(ValidationError, match="applies only to"):
        SimConfig.model_validate(deck)
    deck = _deck(tmp_path / "x", fixed_point=True, damage=False, eps_xx=1e-3, n_steps=1)
    deck["solver"]["mechanical"]["preconditioner"] = "reference_green"
    with pytest.raises(ValidationError, match="runs no Krylov solve"):
        SimConfig.model_validate(deck)
    deck = _deck(tmp_path / "x", fixed_point=True, damage=False, eps_xx=1e-3, n_steps=1)
    deck["physics"]["mechanics"] = {"formulation": "finite_strain"}
    with pytest.raises(ValidationError, match="small_strain"):
        SimConfig.model_validate(deck)
