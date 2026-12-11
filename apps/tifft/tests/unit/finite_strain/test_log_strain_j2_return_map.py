"""Log-strain J2 (``ticonstit.LogStrainJ2``) through SimData's cached plastic path.

One ``eval_pk1`` per voxel per Newton iterate fills (P, K4, be_new, ep_new); the
tangent is served from that cache and matches the ``constitutive_numpy`` twin and a
central finite difference of P.
"""

from __future__ import annotations

import gc
import os

import numpy as np
import pytest
import taichi as ti

_DIMS = (2, 2, 2)
_DX = 0.5
_NPHASES = 1


@pytest.fixture(scope="module", autouse=True)
def _init_taichi():
    """One f64 CPU runtime per module, in the accepted CFG lane.

    TI_CFG_OPTIMIZATION=0 is the accepted CFG lane for finite-strain R4 tangents
    (see lesson L126) and keeps the fused LogStrain compile
    bounded (#889). Taichi reads it at ``ti.init``, so it is set BEFORE the init
    (``_build_plastic_sim_data`` re-inits without the kwarg and inherits it) and
    restored afterwards (tifem's module fixture).
    """
    prev = os.environ.get("TI_CFG_OPTIMIZATION")
    os.environ["TI_CFG_OPTIMIZATION"] = "0"
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    yield
    if prev is None:
        os.environ.pop("TI_CFG_OPTIMIZATION", None)
    else:
        os.environ["TI_CFG_OPTIMIZATION"] = prev
    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)


# Material parameters (GooseFFT case-2 / elasto-plasticity matrix phase scale).
_K = 0.833
_MU = 0.386
_H = 0.004
_TAUY0 = 0.003


# ---------------------------------------------------------------------------
# Plastic-path SimData construction (direct seam — LIVE LogStrainJ2)
# ---------------------------------------------------------------------------
def _build_plastic_sim_data(K=_K, mu=_MU, H=_H, tauy0=_TAUY0):
    """Build a plastic-path SimData DIRECTLY with a LIVE LogStrainJ2 material."""
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    ti.set_logging_level("critical")

    from ticonstit.LogStrainJ2 import LogStrainJ2
    from tifft.domains.material_domain_manager import MaterialDomainManager
    from tifft.Sim_managers.config.schema import FFTSolverConfig, MaterialConfig
    from tifft.Sim_managers.factories.grid_factory import GridMetadata
    from tifft.Sim_managers.factories.operator_factory import OperatorFactory
    from tifft.SimManager.SimData import SimData

    mat_j2 = MaterialConfig(
        id=0,
        phase="matrix",
        type="J2FiniteStrain",
        Plastic={"K": K, "mu": mu, "H": H, "tauy0": tauy0},
    )

    phases_np = np.zeros(_DIMS, dtype=np.int32)  # all voxels J2FiniteStrain

    dm = MaterialDomainManager(phases=phases_np, materials=[mat_j2], ti_type=ti.f64)
    dm.build_domains()
    dm.build_pff_dof_map()
    dm.build_plastic_dof_map()
    assert dm.plastic_dof_map.ndof == 8

    fft_cfg = FFTSolverConfig(backend="pytorch", scheme="standard", laplacian_scheme="standard")
    grid = GridMetadata(dims=list(_DIMS), spacing=[_DX, _DX, _DX], periodic=True)
    gops = OperatorFactory.build(
        cfg=fft_cfg,
        grid=grid,
        nphases=_NPHASES,
        default_fp=ti.f64,
        formulation="finite_strain",
    )

    constit = LogStrainJ2(K=K, mu=mu, H=H, tauy0=tauy0, ti_type=ti.f64, stress_measure="pk1")

    sim_data = SimData(
        steps=1,
        dx=_DX,
        ndim=3,
        dims=_DIMS,
        Solver="Basic",
        domain_manager=dm,
        materials={0: constit},
        GOps=gops,
        default_fp=ti.f64,
    )
    return sim_data, constit


def _set_uniform_F(sim_data, F):
    """Set self.strain[I] = F (3x3) at every voxel."""
    Ffull = np.broadcast_to(np.asarray(F, dtype=np.float64), (*_DIMS, 3, 3)).copy()
    sim_data.strain.from_numpy(Ffull)


def _set_uniform_history(sim_data, F_t=None, be_t=None, ep_t=0.0):
    """Set the per-voxel start-of-increment history fields uniformly."""
    if F_t is None:
        F_t = np.eye(3)
    if be_t is None:
        be_t = np.eye(3)
    sim_data.F_t.from_numpy(np.broadcast_to(np.asarray(F_t, float), (*_DIMS, 3, 3)).copy())
    sim_data.be_t.from_numpy(np.broadcast_to(np.asarray(be_t, float), (*_DIMS, 3, 3)).copy())
    sim_data.ep_t.from_numpy(np.full(_DIMS, float(ep_t), dtype=np.float64))


def _run_eval_cache(sim_data):
    """Run the REAL cached plastic eval over every plastic voxel (one Newton iterate)."""
    for domain in sim_data.domain_manager.domains:
        cm = sim_data.materials[domain.mat_id]
        sim_data._eval_plastic_constitutive(domain.voxel_indices, cm)
    ti.sync()


def _P_cache_at(sim_data, idx=(0, 0, 0)):
    return sim_data.P_cache.to_numpy()[idx]


def _K4_cache_at(sim_data, idx=(0, 0, 0)):
    """Return the cached tangent as a (3,3,3,3) array dPdF[i,j,k,l] at one voxel."""
    K4_99 = sim_data.K4_cache.to_numpy()[idx]  # (9,9)
    out = np.zeros((3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for ll in range(3):
                    out[i, j, k, ll] = K4_99[i * 3 + j, k * 3 + ll]
    return out


class TestLogStrainJ2ReturnMap:
    """Log-strain J2 return map via the material factory."""

    def test_consistent_tangent_fd_consistency(self) -> None:
        """Cached K4 equals the central FD of the REAL cached P(F)."""
        sim_data, _ = _build_plastic_sim_data()
        rng = np.random.default_rng(20260616)

        # Non-symmetric, fully-coupled 3D F driving well above yield; id history.
        F = np.eye(3) + np.array([[0.07, 0.18, 0.05], [0.04, -0.06, 0.09], [0.03, 0.08, 0.02]])
        _set_uniform_history(sim_data, F_t=np.eye(3), be_t=np.eye(3), ep_t=0.0)

        idx = (0, 0, 0)

        # Cached analytic tangent from the single eval pass.
        _set_uniform_F(sim_data, F)
        _run_eval_cache(sim_data)
        K4 = _K4_cache_at(sim_data, idx)  # (3,3,3,3) ∂P_ij/∂F_kl

        # Sanity: this F actually yields (dgamma > 0) so we test the plastic arm.
        ep_new = sim_data.ep_new.to_numpy()[idx]
        assert ep_new > 1e-8, "test F must be above yield to exercise the plastic tangent"

        dF = rng.standard_normal((3, 3))
        dP_analytic = np.einsum("ijkl,kl->ij", K4, dF)

        # Central FD of P through the REAL cached path (history fixed at start state).
        eps = 1e-6
        _set_uniform_history(sim_data, F_t=np.eye(3), be_t=np.eye(3), ep_t=0.0)
        _set_uniform_F(sim_data, F + eps * dF)
        _run_eval_cache(sim_data)
        P_plus = _P_cache_at(sim_data, idx)

        _set_uniform_history(sim_data, F_t=np.eye(3), be_t=np.eye(3), ep_t=0.0)
        _set_uniform_F(sim_data, F - eps * dF)
        _run_eval_cache(sim_data)
        P_minus = _P_cache_at(sim_data, idx)

        dP_fd = (P_plus - P_minus) / (2.0 * eps)

        np.testing.assert_allclose(dP_analytic, dP_fd, rtol=1e-6, atol=1e-7)

        # NEGATIVE CONTROL: the TRANSPOSED last-pair contraction must NOT match FD.
        dP_transposed = np.einsum("ijkl,lk->ij", K4, dF)
        assert not np.allclose(dP_transposed, dP_fd, rtol=1e-3, atol=1e-5), (
            "transposed last-pair contraction unexpectedly matched FD — the test F "
            "is not exercising the k<->l asymmetry"
        )

    def test_below_yield_elastic_hencky_limit(self) -> None:
        """Below yield, the return map reduces to the elastic Hencky limit."""
        sim_data, constit = _build_plastic_sim_data(tauy0=0.5)

        # Generic full-3D F with well-separated be_s eigenvalues, kept below the
        # (wide) yield surface; fully-coupled eigenvectors → f64-accurate sym_eig.
        F = np.eye(3) + np.array([[0.06, 0.04, 0.03], [0.02, -0.05, 0.05], [0.03, 0.04, 0.02]])
        _set_uniform_history(sim_data, F_t=np.eye(3), be_t=np.eye(3), ep_t=0.0)
        _set_uniform_F(sim_data, F)
        _run_eval_cache(sim_data)

        idx = (0, 0, 0)
        P = _P_cache_at(sim_data, idx)
        K4 = _K4_cache_at(sim_data, idx)
        ep_new = sim_data.ep_new.to_numpy()[idx]
        be_new = sim_data.be_new.to_numpy()[idx]

        # No plastic flow below yield: ep unchanged, be == trial be_s.
        assert ep_new == pytest.approx(0.0, abs=1e-14), "ep must not advance below yield"

        # Independent oracle: the numpy twin (also computes the elastic-branch K4/2 path).
        P_ref, dPdF_ref, be_ref, ep_ref = constit.constitutive_numpy(F, np.eye(3), np.eye(3), 0.0)
        assert ep_ref == pytest.approx(0.0, abs=1e-14)
        np.testing.assert_allclose(P, P_ref, rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(K4, dPdF_ref, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(be_new, be_ref, rtol=1e-9, atol=1e-11)

    def test_above_yield_return_map_vs_golden_voxel_values(self) -> None:
        """Above yield, the cached (P, K4, be, ep) match constitutive_numpy."""
        sim_data, constit = _build_plastic_sim_data()

        # Generic, fully-coupled 3D multiplicative state driving above yield —
        # the f64 reference path (arm64 ti.sym_eig accurate to machine precision
        # on non-axis-aligned be_s; a decoupled-axis pure-shear F would hit the
        # documented arm64 sym_eig eigenvector cliff and is deliberately avoided).
        F = np.array([[1.12, 0.09, 0.04], [0.05, 0.91, 0.07], [0.03, 0.06, 1.03]])
        # Non-trivial GENERIC history (be_t != I, ep_t != 0) to stress threading.
        be_t = np.array([[1.05, 0.03, 0.02], [0.03, 0.97, 0.04], [0.02, 0.04, 1.01]])
        F_t = np.eye(3)
        ep_t = 0.01
        _set_uniform_history(sim_data, F_t=F_t, be_t=be_t, ep_t=ep_t)
        _set_uniform_F(sim_data, F)
        _run_eval_cache(sim_data)

        idx = (0, 0, 0)
        P = _P_cache_at(sim_data, idx)
        K4 = _K4_cache_at(sim_data, idx)
        ep_new = sim_data.ep_new.to_numpy()[idx]
        be_new = sim_data.be_new.to_numpy()[idx]

        P_ref, dPdF_ref, be_ref, ep_ref = constit.constitutive_numpy(F, F_t, be_t, ep_t)

        assert ep_ref > ep_t, "oracle must indicate plastic flow (above yield)"
        np.testing.assert_allclose(ep_new, ep_ref, rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(P, P_ref, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(be_new, be_ref, rtol=1e-8, atol=1e-10)
        # Consistent tangent (f64 reference path; within the documented arm64
        # sym_eig caveat — generic be_s keeps it at machine precision).
        np.testing.assert_allclose(K4, dPdF_ref, rtol=1e-6, atol=1e-8)

    def test_single_pass_no_rerun_call_count_probe(self) -> None:
        """One eval_pk1 per voxel per Newton iterate; K4 served from cache."""
        sim_data, _constit = _build_plastic_sim_data()

        # Instrument the bound eval_pk1 with a Python-side counter via a probe
        # wrapper kernel. Because eval_pk1 is a @ti.func (no Python-side hook),
        # we count KERNEL LAUNCHES of the eval kernel and assert one launch per
        # domain, plus assert the per-voxel single-eval structure of the kernel
        # body (one eval_pk1 call per loop iteration == one per voxel).
        launches = {"eval": 0, "apply": 0}
        orig_eval = sim_data._eval_plastic_constitutive
        orig_apply = sim_data._apply_C_deps_domain_finite_plastic

        def counting_eval(idx_list, cm):
            launches["eval"] += 1
            return orig_eval(idx_list, cm)

        def counting_apply(idx_list, x, r1, r2):
            launches["apply"] += 1
            return orig_apply(idx_list, x, r1, r2)

        sim_data._eval_plastic_constitutive = counting_eval
        sim_data._apply_C_deps_domain_finite_plastic = counting_apply

        F = np.array([[1.12, 0.09, 0.04], [0.05, 0.91, 0.07], [0.03, 0.06, 1.03]])
        _set_uniform_history(sim_data, F_t=np.eye(3), be_t=np.eye(3), ep_t=0.0)
        _set_uniform_F(sim_data, F)

        # ONE Newton iterate: Calc_Stress runs the eval ONCE per domain.
        sim_data.Calc_Stress(sim_data.res1, sim_data.res2)
        ti.sync()
        assert launches["eval"] == 1, (
            f"Calc_Stress must launch the eval kernel exactly once per domain "
            f"(single domain here); got {launches['eval']}"
        )

        # Snapshot the cached state after the single eval pass.
        be_after_eval = sim_data.be_new.to_numpy().copy()
        ep_after_eval = sim_data.ep_new.to_numpy().copy()
        K4 = _K4_cache_at(sim_data, (0, 0, 0))

        # Now the CG inner solve: MANY Apply_C_deps applies. None may re-run eval.
        import torch

        N_INNER = 5
        rng = np.random.default_rng(7)
        for _ in range(N_INNER):
            dF = rng.standard_normal((*_DIMS, 3, 3))
            x = torch.from_numpy(dF).to(sim_data.res1.device).to(sim_data.res1.dtype)
            sim_data.Apply_C_deps(x, sim_data.res1, sim_data.res2)
            ti.sync()

        # (a) the return map was NEVER re-run by the tangent path.
        assert launches["eval"] == 1, (
            f"Apply_C_deps must NOT re-run the return map; eval launches went to "
            f"{launches['eval']} after {N_INNER} applies (expected to stay 1)"
        )
        assert launches["apply"] == N_INNER

        # (b) the cache (be_new / ep_new) is frozen across the applies.
        np.testing.assert_array_equal(sim_data.be_new.to_numpy(), be_after_eval)
        np.testing.assert_array_equal(sim_data.ep_new.to_numpy(), ep_after_eval)

        # (c) Apply_C_deps serves the cached K4: result == K4 (cache) : dF, last pair.
        dF = rng.standard_normal((*_DIMS, 3, 3))
        import torch

        x = torch.from_numpy(dF).to(sim_data.res1.device).to(sim_data.res1.dtype)
        sim_data.Apply_C_deps(x, sim_data.res1, sim_data.res2)
        ti.sync()
        out = sim_data.res1.cpu().numpy()[(0, 0, 0)]
        expected = np.einsum("ijkl,kl->ij", K4, dF[(0, 0, 0)])
        np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-14)

    def test_history_threading_be_t_ep_t_in_be_new_ep_new_out_statelessness(
        self,
    ) -> None:
        """History threading is stateless (be_t/ep_t in, be_new/ep_new out)."""
        sim_data, _ = _build_plastic_sim_data()
        idx = (0, 0, 0)

        # Generic fully-coupled 3D F (above yield, f64-accurate arm64 sym_eig).
        F = np.array([[1.12, 0.07, 0.04], [0.05, 0.91, 0.06], [0.03, 0.05, 1.03]])

        # --- run A: be_t = I, ep_t = 0 ---
        be_t_A = np.eye(3)
        ep_t_A = 0.0
        _set_uniform_history(sim_data, F_t=np.eye(3), be_t=be_t_A, ep_t=ep_t_A)
        _set_uniform_F(sim_data, F)
        _run_eval_cache(sim_data)
        P_A = _P_cache_at(sim_data, idx).copy()
        K4_A = _K4_cache_at(sim_data, idx).copy()
        be_new_A = sim_data.be_new.to_numpy()[idx].copy()
        ep_new_A = float(sim_data.ep_new.to_numpy()[idx])

        # (2) inputs unchanged by the eval.
        np.testing.assert_array_equal(sim_data.be_t.to_numpy()[idx], be_t_A)
        assert float(sim_data.ep_t.to_numpy()[idx]) == ep_t_A

        # (1) determinism: re-run identical state -> identical outputs.
        _set_uniform_history(sim_data, F_t=np.eye(3), be_t=be_t_A, ep_t=ep_t_A)
        _set_uniform_F(sim_data, F)
        _run_eval_cache(sim_data)
        np.testing.assert_array_equal(_P_cache_at(sim_data, idx), P_A)
        np.testing.assert_array_equal(_K4_cache_at(sim_data, idx), K4_A)
        np.testing.assert_array_equal(sim_data.be_new.to_numpy()[idx], be_new_A)
        assert float(sim_data.ep_new.to_numpy()[idx]) == ep_new_A

        # --- run B: different history (be_t != I, ep_t > 0) under the SAME F ---
        be_t_B = np.array([[1.04, 0.02, 0.0], [0.02, 0.98, 0.0], [0.0, 0.0, 1.0]])
        ep_t_B = 0.05
        _set_uniform_history(sim_data, F_t=np.eye(3), be_t=be_t_B, ep_t=ep_t_B)
        _set_uniform_F(sim_data, F)
        _run_eval_cache(sim_data)
        be_new_B = sim_data.be_new.to_numpy()[idx]
        ep_new_B = float(sim_data.ep_new.to_numpy()[idx])

        # (3) history threads: different start state -> different update.
        assert not np.allclose(be_new_B, be_new_A, rtol=1e-6, atol=1e-8), (
            "different be_t must yield a different be_new (history must thread through)"
        )
        assert ep_new_B != pytest.approx(ep_new_A, abs=1e-10), (
            "different ep_t must yield a different ep_new"
        )

    def test_calc_stress_at_a_new_converged_f_refreshes_the_cache(self) -> None:
        """The post-convergence Calc_Stress re-run refreshes P_cache/be_new/ep_new."""
        sim_data, _ = _build_plastic_sim_data()
        _set_uniform_history(sim_data, F_t=np.eye(3), be_t=np.eye(3), ep_t=0.0)

        F_A = np.array([[1.10, 0.06, 0.02], [0.04, 0.93, 0.05], [0.01, 0.05, 1.02]])
        _set_uniform_F(sim_data, F_A)
        sim_data.Calc_Stress(sim_data.res1, sim_data.res2)
        ti.sync()
        be_A = sim_data.be_new.to_numpy().copy()
        ep_A = sim_data.ep_new.to_numpy().copy()
        P_A = sim_data.P_cache.to_numpy().copy()
        assert ep_A.mean() > 0.0, "F_A must be above yield"

        F_B = np.array([[1.16, 0.09, 0.03], [0.06, 0.89, 0.07], [0.02, 0.07, 1.03]])
        _set_uniform_F(sim_data, F_B)
        sim_data.Calc_Stress(sim_data.res1, sim_data.res2)
        ti.sync()
        assert not np.allclose(sim_data.P_cache.to_numpy(), P_A)
        assert not np.allclose(sim_data.be_new.to_numpy(), be_A)
        assert sim_data.ep_new.to_numpy().mean() > ep_A.mean()

    def test_failed_local_update_sets_the_local_failure_flag(self) -> None:
        """An inadmissible point (det F < 0) reports ``converged = 0`` through the cached path.

        SimManager rolls the step back on ``local_constitutive_failed``; before ``LogStrainJ2``
        had a converged-reporting entry this path called the flagless ``eval_pk1`` and kept
        the trial stress silently.
        """
        sim_data, _ = _build_plastic_sim_data()
        _set_uniform_history(sim_data, F_t=np.eye(3), be_t=np.eye(3), ep_t=0.0)
        _set_uniform_F(sim_data, np.diag([-1.0, 1.0, 1.0]))
        sim_data.local_constitutive_failed[None] = 0
        _run_eval_cache(sim_data)
        assert sim_data.local_constitutive_failed[None] == 1

        # An admissible plastic point leaves it clear.
        F = np.eye(3) + np.array([[0.07, 0.18, 0.05], [0.04, -0.06, 0.09], [0.03, 0.08, 0.02]])
        _set_uniform_F(sim_data, F)
        sim_data.local_constitutive_failed[None] = 0
        _run_eval_cache(sim_data)
        assert sim_data.local_constitutive_failed[None] == 0
