"""Solver and damage knobs set in the config reach the objects ``UnifiedSimManager`` builds.

Small 4^3 decks: per-axis phase-field length, smeared-cohesive a1 latch, frozen damage, the
staging-field stubs, GMRES restart, the reference-Green preconditioner, the Newton-Krylov
knobs, Anderson acceleration, the KKT gates (max and RMS), the energy line search and the
history-spectral phase-field preconditioner.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError
from yarn_cohesive_deck import phases as yarn_phases
from yarn_cohesive_deck import yarn_configs

from tifft.Sim_managers.config.schema import SimConfig
from tifft.Sim_managers.unified_manager import UnifiedSimManager

_VOIGT = ("eps_xx", "eps_yy", "eps_zz", "eps_xy", "eps_yz", "eps_zx")


def _deck(out: Path, *, damage: bool = False, n_steps: int = 1, eps_xx: float = 1e-3) -> dict:
    pf = [
        {"Gc": 1.0, "ell": 0.5, "xi": 1.0, "a1": 1.0, "a2": 0.0},
        {"Gc": 2.0, "ell": 0.25, "xi": 1.0, "a1": 1.0, "a2": 0.0},
    ]
    deck: dict[str, Any] = {
        "name": "knob_wiring",
        # canonical default a1 = 1 is below the AT1 onset floor m + a2 = 2
        "allow_pfczm_nonconvex_onset": True,
        # Several knobs here are experimental; the opt-in is silent when none is used.
        "allow_experimental": True,
        "grid": {"dims": (4, 4, 4), "spacing": 0.25},
        "physics": {"damage": {"enabled": damage, "model": "phase_field" if damage else "none"}},
        "materials": [
            {
                "id": i,
                "type": "Elastic",
                "Elastic": {"K": 17.3e3 + 2e3 * i, "G": 8.0e3 + 1e3 * i},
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
                "seed": 5,
            },
        },
        "loading": {
            "control": "strain",
            "components": [{"field": f, "value": eps_xx if f == "eps_xx" else 0.0} for f in _VOIGT],
        },
        "solver": {
            "time": {"total": float(n_steps), "n_steps": n_steps, "dt": 1.0},
            "mechanical": {"linear_solver": "cg", "rtol": 1e-9},
        },
        "output": {"directory": str(out), "format": "npz", "fields": ["stress"]},
    }
    if damage:
        deck["solver"]["damage"] = {"max_stagger": 3, "phi_solver": {"type": "fista"}}
    return deck


def _manager(deck: dict) -> UnifiedSimManager:
    return UnifiedSimManager(config=SimConfig.model_validate(deck))


def _mean_stress(manager: UnifiedSimManager) -> np.ndarray:
    return manager._bridge.sim_data.stress.to_numpy().mean(axis=(0, 1, 2))


# ---------------------------------------------------------------------------
# new config surface
# ---------------------------------------------------------------------------


def test_ell_axes_switch_on_the_anisotropic_phase_field_length(tmp_path: Path) -> None:
    deck = _deck(tmp_path / "out", damage=True)
    for material in deck["materials"]:
        ell = material["PF_model"]["params"]["ell"]
        material["PF_model"]["params"]["ell_axes"] = [ell, ell, 2.0 * ell]
    manager = _manager(deck)
    sd = manager._bridge.sim_data
    assert sd._pf_ell_enabled is True
    axes = sd.pf_ell_axes
    assert axes[0] == pytest.approx(axes[1])
    assert axes[2] / axes[0] == pytest.approx(2.0)
    results = manager.run()
    assert results[0].diagnostics["mech"]["converged"]


def test_ell_axes_with_disagreeing_ratios_are_refused(tmp_path: Path) -> None:
    deck = _deck(tmp_path / "out", damage=True)
    deck["materials"][0]["PF_model"]["params"]["ell_axes"] = [0.5, 0.5, 1.0]
    deck["materials"][1]["PF_model"]["params"]["ell_axes"] = [0.25, 0.25, 0.75]
    with pytest.raises(ValidationError, match="same for every phase-field material"):
        SimConfig.model_validate(deck)


def _yarn_deck(tmp_path: Path) -> dict:
    np.savez(tmp_path / "phases.npz", phase=yarn_phases())
    deck = _deck(tmp_path / "out", damage=True)
    deck["grid"] = {"dims": (4, 4, 4), "spacing": [1.0, 0.5, 2.0]}
    deck["materials"] = [m.model_dump(mode="json", exclude_none=True) for m in yarn_configs()]
    deck["microstructure"] = {
        "type": "voxel_file",
        "params": {"path": str(tmp_path / "phases.npz")},
    }
    return deck


def test_monotone_a1_latch_reaches_the_yarn_planes_and_the_manifest(tmp_path: Path) -> None:
    deck = _yarn_deck(tmp_path)
    deck["physics"]["damage"]["a1_latch"] = "monotone"
    manager = _manager(deck)
    domains = [d for d in manager._bridge._dm.domains if getattr(d, "yarn_cohesive", None)]
    assert domains
    assert {int(d.yarn_cohesive.a1_latch_mode) for d in domains} == {1}
    manager._write_manifest([])
    manifest = json.loads((manager.output_manager.directory / "manifest.json").read_text())
    assert manifest["a1_latch"]["mode"] == "monotone"
    assert manifest["a1_latch"]["material_change"] is True


def test_monotone_a1_latch_without_a_cohesive_carrier_is_refused(tmp_path: Path) -> None:
    deck = _deck(tmp_path / "out", damage=True)
    deck["physics"]["damage"]["a1_latch"] = "monotone"
    with pytest.raises(ValidationError, match="smeared-cohesive carrier"):
        SimConfig.model_validate(deck)


def test_frozen_damage_holds_the_seed_and_never_solves_the_phase_field(tmp_path: Path) -> None:
    seed = np.zeros((4, 4, 4))
    seed[:2] = 0.4
    np.savez(tmp_path / "seed.npz", damage=seed)
    deck = _deck(tmp_path / "out", damage=True, n_steps=2)
    del deck["solver"]["damage"]
    deck["physics"]["damage"]["frozen"] = True
    deck["physics"]["damage"]["initial_damage"] = [
        {"type": "voxel", "path": str(tmp_path / "seed.npz")}
    ]
    manager = _manager(deck)
    assert manager.pff_subsolver is None
    assert manager.strategy.damage_enabled is False
    results = manager.run()

    assert all("pff" not in r.diagnostics for r in results)
    np.testing.assert_allclose(manager._bridge.damage_full.to_numpy(), seed, rtol=0, atol=1e-15)
    manifest = json.loads((tmp_path / "out" / "manifest.json").read_text())
    assert manifest["damage_frozen"] is True

    deck["solver"]["damage"] = {"phi_solver": {"type": "fista"}}
    with pytest.raises(ValidationError, match=r"solver\.damage"):
        SimConfig.model_validate(deck)


def test_stub_dead_staging_fields_shrinks_the_staging_fields(tmp_path: Path) -> None:
    deck = _deck(tmp_path / "out")
    deck["optimization"] = {"stub_dead_staging_fields": True}
    manager = _manager(deck)
    sd = manager._bridge.sim_data
    assert sd.stub_dead_staging_fields is True
    assert sd.Dstrain.shape == (1,)
    assert manager.run()[0].diagnostics["mech"]["converged"]


def test_cache_cohesive_jump_inverses_reaches_simdata_and_needs_the_opt_in(
    tmp_path: Path,
) -> None:
    deck = _deck(tmp_path / "out")
    assert _manager(deck)._bridge.sim_data.cache_cohesive_jump_inverses is False
    deck["optimization"] = {"cache_cohesive_jump_inverses": True}
    sd = _manager(deck)._bridge.sim_data
    assert sd.cache_cohesive_jump_inverses is True
    # no cohesive domain in this deck: nothing is stored
    assert sd._cohesive_jump_inverses == {}
    deck["allow_experimental"] = False
    with pytest.raises(ValidationError, match="cache_cohesive_jump_inverses"):
        SimConfig.model_validate(deck)


def test_gmres_takes_krylov_restart_and_max_restart(tmp_path: Path) -> None:
    deck = _deck(tmp_path / "out")
    deck["solver"]["mechanical"] = {
        "linear_solver": "gmres",
        "krylov_restart": 12,
        "krylov_max_restart": 30,
        "rtol": 1e-9,
    }
    manager = _manager(deck)
    assert manager.mech_solver.solver.restart == 12
    assert manager.mech_solver.solver._max_restart == 30
    assert manager.run()[0].diagnostics["mech"]["converged"]


# ---------------------------------------------------------------------------
# wired knobs, now proven through the config
# ---------------------------------------------------------------------------


def test_reference_green_preconditioner_matches_the_plain_solve(tmp_path: Path) -> None:
    plain = _manager(_deck(tmp_path / "plain"))
    plain.run()
    deck = _deck(tmp_path / "green")
    deck["solver"]["mechanical"]["preconditioner"] = "reference_green"
    green = _manager(deck)
    results = green.run()
    assert results[0].diagnostics["mech"]["converged"]
    assert green._bridge._sim_manager.mechanical_preconditioner is not None
    np.testing.assert_allclose(_mean_stress(green), _mean_stress(plain), rtol=1e-6, atol=1e-6)


def test_newton_krylov_knobs_reach_the_sim_manager(tmp_path: Path) -> None:
    deck = _deck(tmp_path / "out")
    deck["solver"]["mechanical"] = {
        "type": "newton_krylov",
        "linear_solver": "gmres",
        "rtol": 1e-9,
        "nk_line_search": False,
        "nk_eta_choice": "eisenstat_walker",
        "nk_krylov_maxiter": 77,
    }
    manager = _manager(deck)
    results = manager.run()
    sim_manager = manager._bridge._sim_manager
    assert sim_manager.mechanical_mode == "newton"
    assert sim_manager.nk_line_search is False
    assert sim_manager.nk_eta_choice == "eisenstat_walker"
    assert sim_manager.nk_krylov_maxiter == 77
    assert results[0].diagnostics["mech"]["converged"]


def _bounded_damage_deck(tmp_path: Path, **damage: Any) -> dict:
    deck = _deck(tmp_path / "out", damage=True, eps_xx=1e-4)
    deck["solver"]["damage"] = {
        "max_stagger": 10,
        "phi_solver": {"type": "fista", "stop_units": "gradient"},
        "kkt_tol": 1e-3,
        **damage,
    }
    return deck


def test_kkt_tol_and_rms_gate_reach_the_phase_certificate(tmp_path: Path) -> None:
    manager = _manager(_bounded_damage_deck(tmp_path, kkt_rms_tol=1e-4))
    maps: list[dict] = []
    original = manager.pff_subsolver._natural_map

    def recording(*args, **kwargs):
        out = original(*args, **kwargs)
        maps.append(out)
        return out

    manager.pff_subsolver._natural_map = recording
    results = manager.run()
    pff = results[0].diagnostics["pff"]
    assert pff["stagger_criterion"] == "kkt"
    assert maps
    assert all(m["kkt_rms_tolerance"] == 1e-4 and m["kkt_max_tolerance"] == 1e-3 for m in maps)
    # RMS never exceeds the max (up to the rounding of sqrt(sum)/sqrt(n))
    assert all(m["kkt_rms_over_a0"] <= m["kkt_over_a0"] * (1 + 1e-9) + 1e-300 for m in maps)


def test_armijo_line_search_runs_through_the_manager(tmp_path: Path) -> None:
    manager = _manager(_bounded_damage_deck(tmp_path, line_search="armijo"))
    results = manager.run()
    pff = results[0].diagnostics["pff"]
    assert "line_search_failures" in pff


def test_anderson_acceleration_is_built_from_the_config(tmp_path: Path) -> None:
    manager = _manager(_bounded_damage_deck(tmp_path, anderson={"enabled": True, "depth": 2}))
    assert manager.strategy.anderson_controller is not None
    results = manager.run()
    assert "anderson" in results[0].diagnostics["pff"]


def test_history_spectral_preconditioner_drives_the_history_cg(tmp_path: Path) -> None:
    deck = _deck(tmp_path / "out", damage=True, eps_xx=2e-2)
    for material in deck["materials"]:
        params = material["PF_model"]["params"]
        for key in ("xi", "a1", "a2"):  # the preset derives them
            params.pop(key, None)
        params["model"] = "at2_miehe"
    deck["solver"]["damage"] = {
        "max_stagger": 2,
        "irreversibility": "history",
        "phi_solver": {"type": "cg", "preconditioner": "history_spectral", "rtol": 1e-8},
    }
    manager = _manager(deck)
    preconditioner = manager.phase_preconditioner
    assert preconditioner is not None
    results = manager.run()
    passes = results[0].diagnostics["pff"]["stagger_iterations"]
    assert preconditioner.builds >= passes >= 1
    assert preconditioner.applications > 0

    deck["solver"]["damage"]["phi_solver"]["reduction_mode"] = "pairwise"
    with pytest.raises(ValidationError, match="history_spectral"):
        SimConfig.model_validate(deck)
