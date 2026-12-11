"""Full runs of the two binary Allen-Cahn demo configs against their analytic acceptance checks.

Only the output directory is redirected; grid, faces, dt and step count are the shipped
values, so a config whose dynamics freeze (mobility x dt far too small) or whose initial
condition contradicts its boundary values fails here.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from snode_reclaim import reclaim_snode_trees

_DEMOS = Path(__file__).resolve().parents[4] / "examples" / "pf" / "demos"


@pytest.fixture(scope="module", autouse=True)
def _reclaim_module_snode_trees():
    """see lesson L078"""
    with reclaim_snode_trees():
        yield


def _manager(rel: str, out_dir: Path):
    from tipf.Sim_managers.config.loader import load_sim_config
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    base = load_sim_config(_DEMOS / rel)
    data = base.model_dump(mode="python")
    data["output"] = {**data["output"], "directory": str(out_dir)}
    return UnifiedSimManager(config=type(base).model_validate(data))


class TestBinaryDemoAcceptance:
    """01a binary variant (Neumann box) and 05 (Dirichlet x, Neumann y/z)."""

    @pytest.mark.taichi
    def test_01a_binary_ac_relaxes_to_the_tanh_front(
        self, skip_if_no_taichi, taichi_initialized, tmp_path
    ):
        """Centred front with interface energy gamma and integral phi(1 - phi) = delta."""
        manager = _manager("01a_three_phase_liquid_layer_gb_2d/config_binary_ac.yaml", tmp_path)
        model = manager._legacy_model
        phi0 = model.phis.to_numpy()[..., 0].copy()
        manager.run()
        phi = model.phis.to_numpy()[..., 0]

        dx, delta, gamma = model.dx, model.delta, model.gamma
        x = np.arange(phi.shape[0]) * dx
        analytic = 0.5 * (1.0 + np.tanh((x - x[-1] / 2) / (2.0 * delta)))
        row = phi[:, phi.shape[1] // 2]

        assert np.abs(phi - phi0).max() > 1e-3, "the field did not evolve"
        np.testing.assert_array_equal(phi, np.broadcast_to(phi[:, :1], phi.shape))
        assert phi.min() >= 0.0 and phi.max() <= 1.0
        np.testing.assert_allclose(row.sum() * dx, phi0[:, 0].sum() * dx, rtol=1e-8)
        assert np.abs(row - analytic).max() < dx**2 / delta**2
        grad = np.gradient(row, dx)
        grad[[0, -1]] = 0.0  # homogeneous Neumann faces
        energy = (model.W * row**2 * (1 - row) ** 2 + 0.5 * model.kappa * grad**2).sum() * dx
        np.testing.assert_allclose(energy, gamma, rtol=0.02)
        np.testing.assert_allclose((row * (1 - row)).sum() * dx, delta, rtol=0.02)

    @pytest.mark.taichi
    def test_05_mixed_bc_reaches_the_symmetric_steady_front(
        self, skip_if_no_taichi, taichi_initialized, tmp_path
    ):
        """Exact faces, y/z invariance, monotone front with phi(x) = 1 - phi(L - x)."""
        manager = _manager("05_binary_allen_cahn_mixed_bc_3d/config.yaml", tmp_path)
        model = manager._legacy_model
        manager.run()
        phi = model.phis.to_numpy()[..., 0]
        row = phi[:, 0, 0]

        np.testing.assert_array_equal(phi[0], 0.0)
        np.testing.assert_array_equal(phi[-1], 1.0)
        assert np.abs(phi - phi[:, :1, :1]).max() <= 1e-14
        assert phi.min() >= 0.0 and phi.max() <= 1.0
        assert np.all(np.diff(row) > 0.0)
        np.testing.assert_allclose(row[row.size // 2], 0.5, rtol=0, atol=1e-8)
        np.testing.assert_allclose(row, 1.0 - row[::-1], rtol=0, atol=1e-12)
        # Steady state: one further step leaves the field unchanged to round-off.
        manager._strategy.step(manager.cfg.time.n_steps)
        np.testing.assert_allclose(model.phis.to_numpy()[..., 0], phi, rtol=0, atol=1e-12)
