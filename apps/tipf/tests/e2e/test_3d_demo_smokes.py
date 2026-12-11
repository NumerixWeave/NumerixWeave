"""Shortened runs of the real 3-D demo configs and the Binary strategy matrix.

Only grid extent, step count and output routing are overridden (in memory); the
demos' face policies are never mutated. Assertions are first-principles
invariants (simplex sum, species conservation, exact prescribed values, IMEX
state sync), not golden trajectories.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from snode_reclaim import reclaim_snode_trees


@pytest.fixture(scope="module", autouse=True)
def _reclaim_module_snode_trees():
    """see lesson L078"""
    with reclaim_snode_trees():
        yield


# ---------------------------------------------------------------------------
# Demo-config discovery + a shortened in-memory re-validation helper.
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[4]
_DEMOS = _REPO_ROOT / "examples" / "pf" / "demos"


def _demo_config(rel: str) -> Path:
    path = _DEMOS / rel
    assert path.is_file(), f"demo config not found: {path}"
    return path


def _uniform_neumann_bc(dims: int) -> dict:
    faces = ["x_min", "x_max", "y_min", "y_max"] + (["z_min", "z_max"] if dims == 3 else [])
    return {"fields": {"phis": {name: {"kind": "neumann"} for name in faces}}}


def _shortened_config(
    config_path: Path,
    *,
    out_dir: Path,
    n_steps: int,
    physical_domain: list[float] | None = None,
    dt: float | None = None,
    solver: dict | None = None,
    bc: dict | None = None,
):
    """Load a demo config and re-validate it with the given overrides (files untouched)."""
    from tipf.Sim_managers.config.loader import load_sim_config

    base = load_sim_config(config_path)
    data = base.model_dump(mode="python")
    if physical_domain is not None:
        data["grid"] = {**data["grid"], "physical_domain": physical_domain}
    time_over: dict[str, Any] = {"n_steps": n_steps}
    if dt is not None:
        time_over["dt"] = dt
    data["time"] = {**data["time"], **time_over}
    data["output"] = {**data["output"], "directory": str(out_dir), "frequency": max(n_steps, 1)}
    if solver is not None:
        data["solver"] = solver
    if bc is not None:
        data["bc"] = bc
    return type(base).model_validate(data)


# ---------------------------------------------------------------------------
# Shortened demo sizes: small enough for CI (seconds) but still 3-D and still
# touching every boundary face of the demo's policy.
# ---------------------------------------------------------------------------

# 01b native grid 60x30x16 @ dx=1e-9; shrink extent, keep dims=3 + z-periodic.
_01B_DOMAIN = [1.2e-8, 8.0e-9, 8.0e-9]
_02B_DOMAIN = [1.6e-8, 1.0e-8, 8.0e-9]
_SMOKE_STEPS = 5

# Binary strategy matrix: one shared dt, well below the explicit clamp
# (~3e9 for 01a, ~7e9 for 05), so every strategy advances at the same dt.
_C01A_BINARY = "01a_three_phase_liquid_layer_gb_2d/config_binary_ac.yaml"
_MATRIX_SHARED_DT = 5.0e7


class Test3DDemoSmokes:
    """Shortened 01b / 02b / 05 demo runs and the Binary strategy matrix."""

    @pytest.mark.taichi
    def test_01b_three_phase_liquid_layer_gb_3d_shortened_smoke(
        self, skip_if_no_taichi, taichi_initialized, tmp_path
    ):
        """01b conserves simplex and species mass; its handoffs equal the final state."""
        from tipf.Sim_managers.unified_manager import UnifiedSimManager

        cfg = _shortened_config(
            _demo_config("01b_three_phase_liquid_layer_gb_3d/config.yaml"),
            out_dir=tmp_path,
            n_steps=_SMOKE_STEPS,
            physical_domain=_01B_DOMAIN,
        )
        manager = UnifiedSimManager(config=cfg)
        model = manager._legacy_model
        c_total_initial = float(model.c.to_numpy().sum())

        manager.run()

        phis = model.phis.to_numpy()
        c = model.c.to_numpy()
        assert phis.shape[-1] == 3 and phis.ndim == 4  # genuine 3-D vector field
        assert np.all(np.isfinite(phis))
        assert np.all(np.isfinite(c))
        np.testing.assert_allclose(phis.sum(axis=-1), 1.0, atol=1e-12)
        # Species conservation under the conservative Neumann/periodic flux.
        np.testing.assert_allclose(float(c.sum()), c_total_initial, rtol=1e-10)

        # Handoff archives reconstruct the final state; a per-step snapshot is staged.
        out_dir = manager._output_dir
        with np.load(out_dir / "handoff_continuous.npz") as z:
            np.testing.assert_array_equal(z["phis"], phis)
            np.testing.assert_array_equal(z["c"], c)
            assert int(z["step"]) == cfg.time.n_steps - 1
        with np.load(out_dir / "handoff_label.npz") as z:
            assert z["phase"].size > 0
        snapshots = [f for f in os.listdir(out_dir) if f.endswith(".npz") and "handoff" not in f]
        assert snapshots, f"no per-step snapshot NPZ in {out_dir}"

    @pytest.mark.taichi
    def test_02b_three_phase_grooving_dihedral_3d_shortened_smoke(
        self, skip_if_no_taichi, taichi_initialized, tmp_path
    ):
        """02b (solid-solid energy 3x) conserves the simplex and species mass."""
        from tipf.Sim_managers.unified_manager import UnifiedSimManager

        cfg = _shortened_config(
            _demo_config("02b_three_phase_grooving_dihedral_3d/config.yaml"),
            out_dir=tmp_path,
            n_steps=_SMOKE_STEPS,
            physical_domain=_02B_DOMAIN,
        )
        manager = UnifiedSimManager(config=cfg)
        model = manager._legacy_model
        c_total_initial = float(model.c.to_numpy().sum())

        manager.run()

        phis = model.phis.to_numpy()
        c = model.c.to_numpy()
        assert phis.shape[-1] == 3 and phis.ndim == 4
        assert np.all(np.isfinite(phis))
        assert np.all(np.isfinite(c))
        np.testing.assert_allclose(phis.sum(axis=-1), 1.0, atol=1e-12)
        np.testing.assert_allclose(float(c.sum()), c_total_initial, rtol=1e-10)

    @pytest.mark.taichi
    def test_binary_mixed_bc_3d_smoke(self, skip_if_no_taichi, taichi_initialized, tmp_path):
        """05 (Dirichlet x, Neumann y/z) stays in [0, 1] and holds its Dirichlet faces exactly."""
        from tipf.Sim_managers.unified_manager import UnifiedSimManager

        cfg = _shortened_config(
            _demo_config("05_binary_allen_cahn_mixed_bc_3d/config.yaml"),
            out_dir=tmp_path,
            n_steps=10,
        )
        manager = UnifiedSimManager(config=cfg)
        model = manager._legacy_model

        # Exact prescribed faces read from the compiled/bound plan BEFORE the run.
        free_mask = model.boundary.free_mask("phis").to_numpy()
        prescribed = model.boundary.prescribed_field("phis").to_numpy()

        manager.run()

        phis = model.phis.to_numpy()  # shape (nx, ny, nz, 1) — single scalar OP
        assert phis.shape[-1] == 1 and phis.ndim == 4
        assert np.all(np.isfinite(phis))
        assert phis.min() >= 0.0 - 1e-12 and phis.max() <= 1.0 + 1e-12
        # Dirichlet x faces held exactly across the whole run: x_min==0, x_max==1.
        np.testing.assert_array_equal(phis[0, :, :, 0], 0.0)
        np.testing.assert_array_equal(phis[-1, :, :, 0], 1.0)
        # Every fixed (non-free) node equals its prescribed value exactly.
        prescribed_r = prescribed.reshape(phis.shape)
        np.testing.assert_array_equal(phis[free_mask == 0], prescribed_r[free_mask == 0])
        assert (free_mask == 0).sum() > 0  # the mixed policy really pins faces

    @pytest.mark.taichi
    def test_supported_strategy_matrix_explicit_implicit_binary_imex(
        self, skip_if_no_taichi, taichi_initialized, tmp_path
    ):
        """All strategies run 01a (2-D), IMEX runs 05 (3-D); IMEX keeps solve state == phis."""
        from tipf.Sim_managers.unified_manager import UnifiedSimManager

        n_steps = 5

        def _run(config_path: Path, kind: str, dims: int, tag: str):
            solver = (
                {"kind": "imex_fd", "imex": {"linear": "minres", "tol": 1.0e-10}}
                if kind == "imex_fd"
                else {"kind": kind}
            )
            cfg = _shortened_config(
                config_path,
                out_dir=tmp_path / tag,
                n_steps=n_steps,
                dt=_MATRIX_SHARED_DT,
                solver=solver,
                bc=_uniform_neumann_bc(dims),
            )
            manager = UnifiedSimManager(config=cfg)
            model = manager._legacy_model
            for step in range(n_steps):
                manager._strategy.step(step)
                if kind == "imex_fd":
                    # Post-step device sync: physical phis must equal the IMEX
                    # solve state exactly — no host round-trip, never stale.
                    np.testing.assert_array_equal(
                        model._imex_phi.to_numpy(), model.phis.to_numpy()[..., 0]
                    )
            phis = model.phis.to_numpy()
            assert np.all(np.isfinite(phis)), f"{tag} produced non-finite phis"
            # advance_phi has no [0, 1] clip: a finite-but-unstable step shows here.
            assert phis.min() >= -1e-12, f"{tag} phis underflowed [0,1]: {phis.min()}"
            assert phis.max() <= 1.0 + 1e-12, f"{tag} phis overflowed [0,1]: {phis.max()}"
            return manager

        # 2-D binary: full three-strategy matrix.
        c01a = _demo_config(_C01A_BINARY)
        for kind in ("explicit_fd", "implicit_fd", "imex_fd"):
            _run(c01a, kind, dims=2, tag=f"m2d_{kind}")

        # 3-D binary IMEX.
        c05 = _demo_config("05_binary_allen_cahn_mixed_bc_3d/config.yaml")
        _run(c05, "imex_fd", dims=3, tag="m3d_imex")
