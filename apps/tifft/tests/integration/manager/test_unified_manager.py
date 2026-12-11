"""``UnifiedSimManager``: end-to-end runs on a tiny deck and the wiring it builds from the config.

Runs write the manifest and per-step files, the J-FFT displacement path runs
standalone and inside the PFF transaction, and the damage config (max_stagger,
energy diagnostics, Duvaut–Lions viscosity) reaches the strategy and bridge.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from tifft.Sim_managers.config.schema import SimConfig
from tifft.Sim_managers.strategies import MacroStrainStrategy
from tifft.Sim_managers.unified_manager import UnifiedSimManager

REPO_ROOT = Path(__file__).resolve().parents[5]
DEMO01 = REPO_ROOT / "examples" / "fft" / "demos" / "01_elastic_pff_random_spheres" / "config.yaml"
DEMO02 = REPO_ROOT / "examples" / "fft" / "demos" / "02_constrained_damage" / "config.yaml"


def _base_config(output_dir: Path, *, damage: bool = False) -> dict:
    cfg: dict[str, Any] = {
        "version": "1.0",
        "name": "manager_run_smoke",
        # canonical default a1 = 1 is below the AT1 onset floor m + a2 = 2
        "allow_pfczm_nonconvex_onset": True,
        "grid": {"dims": (4, 4, 4), "spacing": 0.25, "periodic": True},
        "physics": {
            "mechanics": {"enabled": True, "analysis_type": "quasi_static"},
            "damage": {
                "enabled": damage,
                "model": "phase_field" if damage else "none",
            },
        },
        "materials": [
            {"id": 0, "type": "Elastic", "Elastic": {"K": 17.3e3, "G": 8.0e3}},
            # random_spheres(nphases=2) emits phase ids {0, 1}.
            {"id": 1, "type": "Elastic", "Elastic": {"K": 20.0e3, "G": 10.0e3}},
        ],
        "microstructure": {
            "type": "random_spheres",
            "params": {
                "nphases": 2,
                "volume_fraction": 0.10,
                "r_min": 1.0,
                "r_max": 2.0,
                "seed": 42,
            },
        },
        "loading": {
            "control": "strain",
            "components": [
                {"field": f, "value": 0.0}
                for f in ("eps_xx", "eps_yy", "eps_zz", "eps_xy", "eps_yz", "eps_zx")
            ],
        },
        "solver": {
            "time": {"total": 1.0, "n_steps": 2, "dt": 0.5},
            "fft": {"backend": "pytorch"},
            "mechanical": {"linear_solver": "cg"},
        },
        "output": {
            "directory": str(output_dir),
            "format": "npz",
            "fields": ["stress", "damage"],
            "frequency": 1,
            "mode": "step_count",
        },
    }
    if damage:
        cfg["solver"]["damage"] = {
            "stagger_tol": 1e-6,
            "max_stagger": 2,
            "phi_solver": {"type": "fista"},
        }
    return cfg


# ---------------------------------------------------------------------------
# run()
# ---------------------------------------------------------------------------


def test_two_step_run_writes_manifest_and_step_files(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    cfg = SimConfig.model_validate(_base_config(out_dir))
    manager = UnifiedSimManager(config=cfg)
    assert isinstance(manager.strategy, MacroStrainStrategy)
    assert manager.pff_subsolver is None

    results = manager.run()

    assert [r.step for r in results] == [0, 1]
    assert all(r.diagnostics["mech"]["converged"] for r in results)
    assert all("pff" not in r.diagnostics for r in results)

    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["config_name"] == cfg.name
    assert manifest["n_steps"] == cfg.solver.time.n_steps
    assert manifest["fft_backend"] == "pytorch"
    assert manifest["fft_backend_selection"] == "explicit"
    assert manifest["fft_backend_reason"] == "configured FFT backend"
    assert manifest["mechanical_backend"] == manifest["phase_backend"] == "legacy"
    assert manifest["grid_dims"] == [4, 4, 4]
    assert manifest["damage_model"] == "none"
    assert len(list(out_dir.glob(f"{cfg.name}_t*.npz"))) == cfg.solver.time.n_steps


def test_displacement_jfft_runs_through_unified_manager(tmp_path: Path) -> None:
    cfg_dict = _base_config(tmp_path / "out_jfft")
    del cfg_dict["solver"]["fft"]
    cfg_dict["solver"]["time"] = {"total": 1.0, "n_steps": 1, "dt": 1.0}
    cfg_dict["solver"]["mechanical"] = {
        "formulation": "displacement_jfft",
        "linear_solver": "cg",
        "preconditioner": "green",
        "rtol": 1.0e-8,
        "krylov_maxiter": 500,
    }
    cfg_dict["loading"]["components"][0] = {"field": "eps_xx", "value": 1.0e-3}
    manager = UnifiedSimManager(config=SimConfig.model_validate(cfg_dict))
    results = manager.run()

    assert manager.jfft_subsolver is not None
    assert manager.jfft_subsolver.layout.kind == "vector"
    manifest = json.loads((tmp_path / "out_jfft" / "manifest.json").read_text())
    if manifest["fft_backend"] == "pytorch":
        assert manifest["fft_backend_selection"] == "fallback"
        assert manifest["fft_backend_reason"]
    else:
        assert manifest["fft_backend"] == "cufft"
        assert manifest["fft_backend_selection"] == "default"
        assert manifest["mechanical_backend"] == "cufft_fields"
    diagnostics = results[0].diagnostics["mech"]
    assert diagnostics["converged"] is True
    assert diagnostics["true_residual"] <= diagnostics["residual_threshold"]
    mean_strain = manager._bridge.sim_data.strain.to_numpy().mean(axis=(0, 1, 2))
    assert np.linalg.norm(mean_strain - np.diag([1.0e-3, 0.0, 0.0])) < 1.0e-10


def test_displacement_jfft_runs_inside_pff_transaction(tmp_path: Path) -> None:
    cfg_dict = _base_config(tmp_path / "out_jfft_pff", damage=True)
    cfg_dict["solver"]["time"] = {"total": 1.0, "n_steps": 1, "dt": 1.0}
    cfg_dict["solver"]["mechanical"] = {
        "formulation": "displacement_jfft",
        "linear_solver": "cg",
        "preconditioner": "green_jacobi",
        "rtol": 1.0e-7,
        "krylov_maxiter": 500,
    }
    cfg_dict["solver"]["damage"] = {
        "stagger_tol": 1.0e-6,
        "max_stagger": 1,
        "phi_solver": {"type": "fista", "maxiter": 20},
    }
    cfg_dict["physics"]["damage"].update({"coupling": "staggered"})
    for material in cfg_dict["materials"]:
        material["PF_model"] = {
            "pf_type": "spall",
            "params": {"Gc": 4.0, "ell": 0.25, "xi": 1.0, "a1": 1.0, "a2": 0.0},
        }
    cfg_dict["loading"]["components"][0] = {"field": "eps_xx", "value": 1.0e-4}
    manager = UnifiedSimManager(config=SimConfig.model_validate(cfg_dict))
    results = manager.run()

    assert manager.jfft_subsolver is not None
    assert manager.pff_subsolver is not None
    assert results[0].diagnostics["mech"]["converged"] is True
    assert "pff" in results[0].diagnostics
    # Green-Jacobi diagonal assembled once at frozen damage; transaction closed.
    assert manager.jfft_subsolver.preconditioner.stats()["assemblies"] == 1
    assert manager.jfft_subsolver._transaction_snapshot is None
    assert np.linalg.norm(manager.jfft_subsolver.u.to_numpy()) > 0.0


def test_stub_control_raises_at_construction(tmp_path: Path) -> None:
    cfg_dict = _base_config(tmp_path / "out_stub")
    cfg_dict["loading"]["control"] = "stress"
    with pytest.raises(NotImplementedError, match=r"is not implemented"):
        UnifiedSimManager(config=SimConfig.model_validate(cfg_dict))


def test_debug_flag_forwarded_to_strategy(tmp_path: Path) -> None:
    manager = UnifiedSimManager(config=SimConfig.model_validate(_base_config(tmp_path / "out")))
    manager.run()
    assert manager.strategy.print_solver_diagnostics is False
    manager.debug.print_solver_diagnostics = True
    manager.run()
    assert manager.strategy.print_solver_diagnostics is True


def test_default_loading_fn_returns_per_step_increments(tmp_path: Path) -> None:
    cfg_dict = _base_config(tmp_path / "out_load")
    cfg_dict["loading"]["components"][0] = {
        "field": "eps_xx",
        "value": {"type": "ramp", "start": 0.0, "end": 0.01, "t_start": 0.0, "t_end": 1.0},
    }
    manager = UnifiedSimManager(config=SimConfig.model_validate(cfg_dict))
    # Increments Δε̄ = rate·dt telescope to the absolute ramp target.
    assert manager._default_loading_fn(0)[0, 0] == pytest.approx(0.005, rel=1e-12)
    assert manager._default_loading_fn(1)[0, 0] == pytest.approx(0.005, rel=1e-12)


# ---------------------------------------------------------------------------
# Damage wiring
# ---------------------------------------------------------------------------


def test_energy_diagnostics_provider_is_opt_in(tmp_path: Path) -> None:
    off_dict = _base_config(tmp_path / "out_energy_off", damage=True)
    manager_off = UnifiedSimManager(config=SimConfig.model_validate(off_dict))
    assert manager_off.strategy.energy_diagnostics_provider is None

    on_dict = _base_config(tmp_path / "out_energy_on", damage=True)
    on_dict["solver"]["damage"]["enable_energy_diagnostics"] = True
    manager_on = UnifiedSimManager(config=SimConfig.model_validate(on_dict))
    assert callable(manager_on.strategy.energy_diagnostics_provider)


def _evolving(raw: dict, phi_solver: str) -> dict:
    """Demo 01's deck with its frozen crack released: the phase field is solved again."""
    raw["physics"]["damage"]["frozen"] = False
    raw["solver"]["damage"] = {
        "type": "staggered_iteration",
        "max_stagger": 1,
        "stagger_tol": 1.0e-4,
        "phi_solver": {"type": phi_solver, "rtol": 1.0e-3, "maxiter": 50, "preconditioner": "none"},
    }
    return raw


def test_manager_preserves_the_declared_max_stagger(tmp_path: Path) -> None:
    """Issue #259: the manager must not clone the damage config with max_stagger=1."""
    raw = _evolving(yaml.safe_load(DEMO01.read_text(encoding="utf-8")), "fista")
    raw["output"]["directory"] = str(tmp_path / raw["name"])
    raw["solver"]["damage"]["max_stagger"] = 3  # >1 so a clamp to 1 is detectable
    cfg = SimConfig(**raw)
    manager = UnifiedSimManager(config=cfg)
    assert manager.pff_subsolver is not None
    assert manager.pff_subsolver.cfg.max_stagger == 3


def _demo02_config(tmp_path: Path, viscosity: dict | None) -> SimConfig:
    raw = yaml.safe_load(DEMO02.read_text(encoding="utf-8"))
    raw["output"]["directory"] = str(tmp_path / raw["name"])
    if viscosity is not None:
        raw["solver"]["damage"]["viscosity"] = viscosity
    return SimConfig(**raw)


def test_viscosity_block_wires_hooks_and_pre_integrates_the_path_arclength(tmp_path: Path):
    cfg = _demo02_config(tmp_path, {"tau": 3.0})
    manager = UnifiedSimManager(config=cfg)
    bridge = manager._bridge
    strategy = manager.strategy
    assert strategy.viscous_step_fn == bridge.set_viscous_load_step
    assert strategy.relaxation_increment_fn == bridge.relaxation_increment
    assert strategy.viscosity_diagnostics_fn == bridge.pff_viscosity_diagnostics
    assert bridge.viscosity_enabled
    # channel 0 bound with mu = 0 until the first load step sets it
    assert bridge.sim_data.pf_viscosity == (True, 0.0)

    expected_L = sum(
        float(np.linalg.norm(manager._default_loading_fn(i), ord="fro"))
        for i in range(cfg.solver.time.n_steps)
    )
    assert expected_L > 0.0
    assert bridge._visc_L_path == pytest.approx(expected_L, rel=1e-15)

    # First increment: dt = |dE_0| / L, the reference step is the step itself,
    # so mu = tau · a0 exactly.
    inc0 = manager._default_loading_fn(0)
    info = bridge.set_viscous_load_step(inc0)
    assert info["dt"] == pytest.approx(float(np.linalg.norm(inc0, ord="fro")) / expected_L)
    assert info["dt_ref"] == pytest.approx(info["dt"], rel=1e-15)
    a0 = bridge.sim_data.compute_pf_residual_scale()
    assert info["mu_primary"] == pytest.approx(3.0 * a0, rel=1e-14)


def test_unit_step_time_scale_needs_no_path_arclength(tmp_path: Path):
    manager = UnifiedSimManager(
        config=_demo02_config(tmp_path, {"tau": 1.0, "time_scale": "unit_step"})
    )
    bridge = manager._bridge
    assert bridge._visc_L_path is None
    assert manager.strategy.viscous_step_fn == bridge.set_viscous_load_step
    assert bridge.set_viscous_load_step(np.zeros((3, 3)))["dt"] == pytest.approx(1.0)


def test_without_the_viscosity_block_nothing_is_wired(tmp_path: Path):
    manager = UnifiedSimManager(config=_demo02_config(tmp_path, None))
    bridge = manager._bridge
    assert manager.strategy.viscous_step_fn is None
    assert manager.strategy.relaxation_increment_fn is None
    assert manager.strategy.viscosity_diagnostics_fn is None
    assert not bridge.viscosity_enabled
    assert bridge._visc_L_path is None
    assert bridge.sim_data.pf_viscosity == (False, 0.0)
    assert bridge.pff_viscosity_diagnostics() is None
