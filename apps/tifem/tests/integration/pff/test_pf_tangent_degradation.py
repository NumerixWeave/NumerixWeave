"""``MechanicalPFIntegrator`` element tangent against the non-PF tangent (demos 10 and 13).

With Phi = 0 it matches up to the kappa residual stiffness; with Phi = 0.5 every element has a
strictly smaller spectral norm.
"""

from __future__ import annotations

import gc
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
import yaml
from _helpers.demo_step1 import create_mock_hex8_mesh, patch_config_for_step1

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_REPO_ROOT = Path(__file__).resolve().parents[5]
_DEMOS_DIR = _REPO_ROOT / "examples" / "fem" / "demos"


def _load_and_patch_config(case_name: str, mesh_path: Path) -> dict:
    """Load a demo's config.yaml, patch mesh to mock mesh, force 1 step."""
    config_path = _DEMOS_DIR / case_name / "config.yaml"
    assert config_path.exists(), f"missing config: {config_path}"
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return patch_config_for_step1(raw, mesh_path)


def _build_manager(raw_config: dict):
    """Instantiate a UnifiedSimManager from a raw config dict (no run)."""
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    config = SimConfig(**raw_config)
    return UnifiedSimManager(config=config)


def _get_mechanical_integrator(manager):
    """Extract the mechanical integrator from a manager's component set."""
    return manager.components.fe_operators["mechanical"].integrator


def _compute_ktangent(manager) -> np.ndarray:
    """Call Calc_Element_Stiffness and return Ktangent as a numpy array."""
    manager.dt = manager.config.solver.time.dt
    integrator = _get_mechanical_integrator(manager)
    integrator.Calc_Element_Stiffness()
    return manager.Ktangent.to_numpy()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def mock_mesh_path():
    """Build a 2x2x2 HEX8 mock mesh shared across all tests in this module."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield create_mock_hex8_mesh(Path(tmpdir))


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.slow
class TestPFTangentDegradation:
    """Element tangent of MechanicalPFIntegrator vs damage level."""

    def test_pf_tangent_matches_mech_when_undamaged(self, mock_mesh_path):
        """With Phi=0 the PF tangent matches the non-PF tangent element-wise (rtol=1e-6, atol=1e-3; kappa=1e-8)."""
        import taichi as ti

        # --- PF manager (demo 13): MechanicalPFIntegrator with spall coupling ---
        gc.collect()
        ti.reset()
        ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)

        raw_pf = _load_and_patch_config("13_qs_tl_powerlaw_volumetric_pff", mock_mesh_path)
        mgr_pf = _build_manager(raw_pf)

        # Phi should be zero-initialized; verify
        phi_vals = mgr_pf.Phi.to_numpy()
        assert np.allclose(phi_vals, 0.0), "Phi field should be zero-initialized"

        K_pf = _compute_ktangent(mgr_pf)

        # --- Non-PF manager (demo 10 config, patched to match demo 13 material) ---
        gc.collect()
        ti.reset()
        ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)

        raw_nopf = _load_and_patch_config("10_qs_tl_powerlaw_plastic", mock_mesh_path)

        # Patch demo 10's material to match demo 13 exactly (E, nu, plasticity)
        mat = raw_nopf["materials"][0]
        mat["Elastic"]["E"] = 210.0e9
        mat["Elastic"]["nu"] = 0.30
        mat["Plastic"]["sigma0"] = 250.0e6
        mat["Plastic"]["K"] = 500.0e6
        mat["Plastic"]["n"] = 0.25

        mgr_nopf = _build_manager(raw_nopf)
        K_nopf = _compute_ktangent(mgr_nopf)

        # --- Compare element-by-element ---
        assert K_pf.shape == K_nopf.shape, (
            f"Ktangent shape mismatch: PF={K_pf.shape}, non-PF={K_nopf.shape}"
        )

        # In the elastic regime (zero stress, zero PEEQ), the tangent is
        # B^T * C_elastic * B * dV. With Phi=0:
        #   PF path:     degradation(0) = kappa + (1-kappa)*omega(0) ≈ 1.0 (kappa=1e-8)
        #   Non-PF path: no degradation factor (ws=wt=1.0 by default)
        # The spall-only degradation affects the volumetric-tensile part,
        # so with d_t=0 the stiffness should differ by at most O(kappa).
        for elem in range(K_pf.shape[0]):
            np.testing.assert_allclose(
                K_pf[elem],
                K_nopf[elem],
                rtol=1e-6,
                atol=1e-3,
                err_msg=f"Element {elem}: PF(Phi=0) Ktangent should match non-PF Ktangent",
            )

    def test_pf_tangent_decreases_under_damage(self, mock_mesh_path):
        """With Phi=0.5 every element's tangent spectral norm is strictly below its Phi=0 value."""
        import taichi as ti

        gc.collect()
        ti.reset()
        ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)

        raw = _load_and_patch_config("13_qs_tl_powerlaw_volumetric_pff", mock_mesh_path)
        mgr = _build_manager(raw)

        # --- Undamaged: Phi = 0 ---
        K_undamaged = _compute_ktangent(mgr)

        # --- Damaged: Phi = 0.5 ---
        nnodes = mgr.Nnodes
        phi_half = np.full(nnodes, 0.5)
        mgr.Phi.from_numpy(phi_half)

        K_damaged = _compute_ktangent(mgr)

        # Compare spectral norms element by element
        for elem in range(K_undamaged.shape[0]):
            norm_undamaged = np.linalg.norm(K_undamaged[elem], ord=2)
            norm_damaged = np.linalg.norm(K_damaged[elem], ord=2)

            assert norm_undamaged > 0.0, (
                f"Element {elem}: undamaged Ktangent has zero spectral norm"
            )
            assert norm_damaged < norm_undamaged, (
                f"Element {elem}: damaged spectral norm ({norm_damaged:.6e}) "
                f"should be < undamaged ({norm_undamaged:.6e}). "
                f"Ratio: {norm_damaged / norm_undamaged:.6f}"
            )

        # Also check aggregate: sum of all element norms decreases
        total_undamaged = sum(
            np.linalg.norm(K_undamaged[e], ord=2) for e in range(K_undamaged.shape[0])
        )
        total_damaged = sum(np.linalg.norm(K_damaged[e], ord=2) for e in range(K_damaged.shape[0]))
        assert total_damaged < total_undamaged, (
            f"Total damaged norm ({total_damaged:.6e}) should be < "
            f"undamaged ({total_undamaged:.6e})"
        )
