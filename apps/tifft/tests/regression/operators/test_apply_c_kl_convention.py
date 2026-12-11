"""The elastic ``SimData.Apply_C_deps`` kernel is bit-identical for an increment and its transpose.

``Lame tr(t) I + 2 mu sym(t)`` is invariant under t -> t.T, so the kl and lk conventions coincide
exactly for isotropic elastic C; the output also matches numpy Hooke to 4 ULP.
"""

import numpy as np
import pytest


class TestApplyCKLConvention:
    @pytest.mark.bit_identity
    def test_kernel_lk_kl_bit_identical(self, tmp_path):
        import taichi as ti
        import torch

        from tifft.domains.material_domain_manager import MaterialDomainManager
        from tifft.Operators.GOps import GOps
        from tifft.Sim_managers.config.schema import (
            BulkShearElasticParams,
            MaterialConfig,
        )
        from tifft.Sim_managers.factories.material_factory import MaterialFactory
        from tifft.SimManager.SimData import SimData

        # --- build SimData (mirrors the elastic demo03/04 setup) ---
        dims = (4, 4, 4)
        ndim = 3
        dx = 1.0 / dims[0]
        K, G = 10.0, 4.0
        lam = K - 2.0 * G / 3.0
        mu = G
        gops = GOps(dims, 1, dx, freq="Standard", ndim=ndim, default_fp=ti.f64)
        cfgs = [MaterialConfig(id=0, type="Elastic", Elastic=BulkShearElasticParams(K=K, G=G))]
        phases = np.zeros(dims, dtype=np.int32)
        mgr = MaterialDomainManager(phases=phases, materials=cfgs)
        mgr.build_domains()
        mgr.build_pff_dof_map()
        mgr.build_plastic_dof_map()
        materials = MaterialFactory.create(cfgs, ti_type=ti.f64)
        sd = SimData(
            steps=1,
            dx=dx,
            ndim=ndim,
            dims=dims,
            Solver="Basic",
            domain_manager=mgr,
            materials=materials,
            GOps=gops,
            output_folder=str(tmp_path),
            sim_name="test_apply_c_kl",
            delete_files=True,
            default_fp=ti.f64,
        )

        # Non-symmetric 3×3 increment x: x[k,l] ≠ x[l,k] for multiple pairs.
        x_single = np.array(
            [
                [0.013, -0.027, 0.009],
                [0.031, 0.005, -0.018],
                [-0.011, 0.022, 0.017],
            ],
            dtype=np.float64,
        )
        # Verify non-symmetry (so the test exercises the convention distinction)
        assert not np.array_equal(x_single, x_single.T), (
            "Test input x happened to be symmetric; the lk vs kl distinction is not exercised."
        )

        # Match the torch res buffers to SimData's own device so they track the
        # Taichi arch (the tifft conftest inits ti.cpu); hardcoding a cuda device
        # would feed GPU tensors to CPU kernels on a CUDA host.
        device = sd.res1.device

        def _run_apply_c(x_3x3: np.ndarray) -> np.ndarray:
            """Broadcast x_3x3 to all voxels, run Apply_C_deps, return res1 numpy."""
            x_np = np.broadcast_to(x_3x3, (*dims, ndim, ndim)).copy()
            x_t = torch.from_numpy(x_np).to(device)
            res1 = torch.zeros((*dims, ndim, ndim), dtype=torch.float64, device=device)
            res2 = torch.zeros((*dims, ndim, ndim), dtype=torch.float64, device=device)
            sd.strain.fill(0.0)
            sd.Apply_C_deps(x_t, res1, res2)
            ti.sync()
            return res1.detach().cpu().numpy().copy()

        # Run the ACTUAL kernel with kl (x) and lk (x.T)
        out_kl = _run_apply_c(x_single)  # kernel sees x[I][k, l]
        out_lk = _run_apply_c(x_single.T)  # kernel sees x[I][l, k]

        # KERNEL-LEVEL EXACT BYTE-IDENTITY (not ULP-bounded — literally zero delta).
        # apply_C computes Lame·tr(t)·I + 2μ·sym(t): tr(x.T)==tr(x), sym(x.T)==sym(x)
        # → IDENTICAL FP ops in identical order → same bits.
        assert np.array_equal(out_kl, out_lk), (
            f"Kernel-level lk vs kl delta is NON-ZERO (max |diff| = "
            f"{np.max(np.abs(out_kl - out_lk)):.3e}). "
            "apply_C(x) and apply_C(x.T) MUST be bit-for-bit identical because "
            "tr(x.T)=tr(x) and sym(x.T)=sym(x) → same closed-form FP evaluation."
        )

        # Physics correctness: kernel output matches numpy Hooke to sub-ULP tolerance.
        # (numpy vs Taichi accumulation order may differ by ≤ 2 ULP — not zero.)
        x_sym = 0.5 * (x_single + x_single.T)
        sigma_np = lam * np.trace(x_single) * np.eye(3) + 2.0 * mu * x_sym
        sigma_np_bc = np.broadcast_to(sigma_np, (*dims, ndim, ndim))
        ULP_F64 = np.finfo(np.float64).eps
        max_val = max(np.max(np.abs(sigma_np)), 1.0)
        delta_physics = np.max(np.abs(out_kl - sigma_np_bc))
        assert delta_physics <= 4 * ULP_F64 * max_val, (
            f"Kernel vs numpy Hooke: max delta {delta_physics:.3e} exceeds 4 ULP "
            f"({4 * ULP_F64 * max_val:.3e}). Kernel may have wrong K/G or wrong formula."
        )
