"""LogStrainJ2 (Hencky J2) over plastic trajectories against the GooseFFT oracle.

Covers the elastic-Hencky limit, oracle parity of (P, dP/dF, be, ep) with caller-owned
history, the coalescing-stretch guard, the PK2 material tangent and the numpy twin.
"""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers.goose_fs_ref import goose_logstrain_j2

from ticonstit.LogStrainJ2 import LogStrainJ2
from ticonstit.utils.tensor_spectral import II, I4s, _idx, spd_exp, spd_log

# GooseFFT demo material (hard phase: contrasting H, tauy0 vs the soft phase).
_K = 0.833
_MU = 0.386
_H = 0.008
_TAUY0 = 0.006

# Oracle parity floor for the full R4 tangent ``A`` on accumulated-history
# trajectory steps.  ``spd_log``/``spd_exp`` reconstruct via Σ f(λ) vₖ⊗vₖ, so the
# whole update inherits the arm64 ``ti.sym_eig`` eigenvector residual as plastic
# flow coalesces ``be``'s principal stretches.  Empirically (this trajectory):
# ``ep`` stays ≤ 1e-10 at every step (a norm — eigenvector-robust); ``P``/``be``
# stay ≤ 1e-10 while the relative eigenvalue gap stays ≳ 6% (steps 0-3); the
# eigenVECTOR-heavy tangent ``A`` floors at ~1e-9 there.  The first step (from
# the undeformed state, widest gaps) proves ``A`` EXACT to 1e-10.  All tighter on
# Linux/CUDA, where the eigensolver does not exhibit this cliff.
_A_TRAJ_TOL = 1e-8


@pytest.fixture(scope="module", autouse=True)
def init_taichi():
    """Initialize Taichi (CPU f64) and allocate the read-back fields."""
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    global _F_in, _Ft_in, _bet_in, _ept_in
    global _P_field, _A_field, _be_field, _ep_field, _Pel_field
    global _S_field, _Cv_field, _model
    _model = LogStrainJ2(K=_K, mu=_MU, H=_H, tauy0=_TAUY0)
    _F_in = ti.Matrix.field(3, 3, ti.f64, shape=())
    _Ft_in = ti.Matrix.field(3, 3, ti.f64, shape=())
    _bet_in = ti.Matrix.field(3, 3, ti.f64, shape=())
    _ept_in = ti.field(ti.f64, shape=())
    _P_field = ti.field(ti.f64, shape=(3, 3))
    _A_field = ti.field(ti.f64, shape=81)
    _be_field = ti.field(ti.f64, shape=(3, 3))
    _ep_field = ti.field(ti.f64, shape=())
    _Pel_field = ti.field(ti.f64, shape=(3, 3))
    _S_field = ti.field(ti.f64, shape=(3, 3))
    _Cv_field = ti.field(ti.f64, shape=(6, 6))
    yield
    gc.collect()
    ti.reset()


# Read-back fields, allocated in the init_taichi fixture (after ti.init()).
_F_in = None
_Ft_in = None
_bet_in = None
_ept_in = None
_P_field = None
_A_field = None
_be_field = None
_ep_field = None
_Pel_field = None
_S_field = None
_Cv_field = None

# Model instance, built in init_taichi after ti.init: it owns parameter fields.
_model = None


@ti.kernel
def _k_eval_pk1():
    """Run LogStrainJ2.eval_pk1 and stage (P, A, be, ep) to the read-back fields."""
    P, A, be, ep = _model.eval_pk1(_F_in[None], _Ft_in[None], _bet_in[None], _ept_in[None])
    for i, j in ti.ndrange(3, 3):
        _P_field[i, j] = P[i, j]
        _be_field[i, j] = be[i, j]
    for n in range(81):
        _A_field[n] = A[n]
    _ep_field[None] = ep


@ti.kernel
def _k_elastic_hencky():
    """Pure elastic-Hencky PK1 stress (the below-yield reduction), built from the
    SAME ``spd_log``/``C4e`` path as the model so the arm64 ``ti.sym_eig`` cliff
    cancels in the elastic-limit comparison.

    ``be_s = Fdelta·be_t·Fdeltaᵀ``,  ``τ = ½ C4e : log(be_s)``,  ``P = τ·F⁻ᵀ``.
    """
    F = _F_in[None]
    F_t = _Ft_in[None]
    be_t = _bet_in[None]
    C4e = _K * II() + 2.0 * _MU * (I4s() - (1.0 / 3.0) * II())
    Fdelta = F @ F_t.inverse()
    be_s = Fdelta @ be_t @ Fdelta.transpose()
    lnbe_s = spd_log(be_s)
    # τ = ½ C4e : lnbe_s  (last-pair contraction; lnbe_s symmetric).
    tau = ti.math.mat3(0.0)
    for i, j in ti.ndrange(3, 3):
        s = 0.0
        for k in ti.static(range(3)):
            for l in ti.static(range(3)):
                s += C4e[_idx(i, j, k, l)] * lnbe_s[k, l]
        tau[i, j] = 0.5 * s
    P = tau @ F.inverse().transpose()
    # Below yield the model sets lnbe = lnbe_s and be = exp(lnbe_s); reproduce
    # that exp∘log round-trip here so the (arm64) ``ti.sym_eig`` path is shared
    # and the comparison is exact (a raw ``be_s`` would differ by the round-trip).
    be = spd_exp(lnbe_s)
    for i, j in ti.ndrange(3, 3):
        _Pel_field[i, j] = P[i, j]
        _be_field[i, j] = be[i, j]


@ti.kernel
def _k_eval_pk2():
    """Run LogStrainJ2.eval_pk2 and stage (S, Cv 6×6) to the read-back fields.

    Exercises the PK2 convenience arm: ``S = F⁻¹·P`` and the material tangent
    ``ℂ = ∂S/∂E`` projected to a 6×6 Pattern-2 Voigt matrix (interface-conformant
    with ``StVenantKirchhoff.eval_pk2``)."""
    S, Cv, _be, ep = _model.eval_pk2(_F_in[None], _Ft_in[None], _bet_in[None], _ept_in[None])
    for i, j in ti.ndrange(3, 3):
        _S_field[i, j] = S[i, j]
    for a, b in ti.ndrange(6, 6):
        _Cv_field[a, b] = Cv[a, b]
    _ep_field[None] = ep


def _run_model(F, F_t, be_t, ep_t):
    """Invoke the model kernel and return (P, A[3,3,3,3], be, ep) as numpy."""
    _F_in[None] = F
    _Ft_in[None] = F_t
    _bet_in[None] = be_t
    _ept_in[None] = float(ep_t)
    _k_eval_pk1()
    return (
        _P_field.to_numpy(),
        _A_field.to_numpy().reshape(3, 3, 3, 3),
        _be_field.to_numpy(),
        _ep_field[None],
    )


def _run_model_pk2(F, F_t, be_t, ep_t):
    """Invoke the PK2 kernel and return (S[3,3], Cv[6,6], ep) as numpy."""
    _F_in[None] = F
    _Ft_in[None] = F_t
    _bet_in[None] = be_t
    _ept_in[None] = float(ep_t)
    _k_eval_pk2()
    return _S_field.to_numpy(), _Cv_field.to_numpy(), _ep_field[None]


def _dPdF_goose(F, F_t, be_t, ep_t):
    """Oracle ∂P/∂F in ticonstit layout (apply the [j,i,k,l] first-pair swap)."""
    P, K4, be, ep = goose_logstrain_j2(F, F_t, be_t, ep_t, _K, _MU, _H, _TAUY0)
    return P, np.einsum("jikl->ijkl", K4), be, ep


# --- Deformation gradients ---------------------------------------------------
_I = np.eye(3)

# Voigt order matching ``r4_to_voigt6`` / ``_VOIGT_INDICES``: xx, yy, zz, xy, xz, yz.
_VOIGT = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def _voigt6_to_r4_np(M):
    """numpy twin of ``tensor_spectral.voigt6_to_r4``: lift a 6×6 Pattern-2 Voigt
    matrix to a minor-symmetric ``R4`` (divide shear cols by 2, broadcast over
    both minor symmetries).  ``r4[i,j,k,l] = ∂S_ij/∂E_kl`` for the returned ℂ."""
    C = np.zeros((3, 3, 3, 3))
    for a, (i, j) in enumerate(_VOIGT):
        for b, (k, l) in enumerate(_VOIGT):
            weight = 1.0 if k == l else 2.0
            val = M[a, b] / weight
            C[i, j, k, l] = val
            C[j, i, k, l] = val
            C[i, j, l, k] = val
            C[j, i, l, k] = val
    return C


def _triaxial_F(lam, seed):
    """Fully triaxial F with shear in ALL three planes (so ``ti.sym_eig`` is
    accurate — no decoupled principal axis).  ``lam`` scales the deviatoric
    stretch to drive the trajectory above yield; ``seed`` varies the shear."""
    rng = np.random.default_rng(seed)
    F = np.diag([1.0 + lam, 1.0 - 0.6 * lam, 1.0 + 0.3 * lam]).astype(float)
    sh = rng.uniform(0.03, 0.09, size=3)
    F[0, 1] += sh[0]
    F[1, 2] += sh[1]
    F[0, 2] += sh[2]
    return F


class TestLogStrainJ2Trajectory:
    def test_below_yield_elastic_hencky_limit(self):
        """A sub-yield step returns the elastic Hencky response with ep unchanged."""
        # Small triaxial step: trial τ_eq stays below tauy0 = 0.006.
        F = np.diag([1.001, 0.9995, 1.0005]).astype(float)
        F[0, 1] = 0.0008
        F[1, 2] = 0.0005

        P, _A, be, ep = _run_model(F, _I, _I, 0.0)

        # Plastic flow inactive: ep unchanged.
        assert ep == pytest.approx(0.0, abs=1e-14)

        # Oracle agrees this step is below yield (dgamma=0 ⇒ ep stays 0).
        _, _, _be_g, ep_g = _dPdF_goose(F, _I, _I, 0.0)
        assert ep_g == pytest.approx(0.0, abs=1e-14)

        # (P, be) equal the pure elastic-Hencky response (same kernel path).
        _F_in[None] = F
        _Ft_in[None] = _I
        _bet_in[None] = _I
        _k_elastic_hencky()
        P_el = _Pel_field.to_numpy()
        be_el = _be_field.to_numpy()
        np.testing.assert_allclose(P, P_el, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(be, be_el, atol=1e-12, rtol=1e-12)

    def test_multistep_trajectory_vs_goose_oracle(self):
        """(P, A, be, ep) match goose_logstrain_j2 step by step; repeated calls are identical."""
        # Monotonically increasing deviatoric stretch → above yield from step 0.
        # Four steps keep the relative eigenvalue gap ≳ 6% (plastic flow coalesces
        # the stretches; a 5th step pushes ``be`` into the deep-coalescence band
        # where even ``P`` would floor at ~1e-8 — see the module platform note).
        lams = [0.04, 0.07, 0.10, 0.13]
        Fs = [_triaxial_F(lam, seed=100 + i) for i, lam in enumerate(lams)]

        # ticonstit state threaded through the model.
        be_t = _I.copy()
        ep_t = 0.0
        F_t = _I.copy()
        # GooseFFT oracle state threaded independently.
        be_g_t = _I.copy()
        ep_g_t = 0.0
        F_g_t = _I.copy()

        yielded_any = False
        for step, F in enumerate(Fs):
            P, A, be, ep = _run_model(F, F_t, be_t, ep_t)
            P_g, dPdF_g, be_g, ep_g = _dPdF_goose(F, F_g_t, be_g_t, ep_g_t)

            # P, be, ep depend only on (accurate) eigenVALUES → 1e-10 throughout.
            np.testing.assert_allclose(
                P, P_g, atol=1e-10, rtol=1e-10, err_msg=f"P mismatch at step {step}"
            )
            np.testing.assert_allclose(
                be, be_g, atol=1e-10, rtol=1e-10, err_msg=f"be mismatch at step {step}"
            )
            assert ep == pytest.approx(ep_g, abs=1e-10, rel=1e-10), f"ep mismatch at step {step}"
            # The full R4 tangent depends on eigenVECTORS via dlog_spd.  Step 0
            # (from be_t=I, widest gaps) proves the transcription EXACT at 1e-10;
            # later steps, where plastic flow has coalesced be's stretches, floor
            # at the arm64 ti.sym_eig reconstruction residual (_A_TRAJ_TOL).
            a_tol = 1e-10 if step == 0 else _A_TRAJ_TOL
            np.testing.assert_allclose(
                A, dPdF_g, atol=a_tol, rtol=a_tol, err_msg=f"A mismatch at step {step}"
            )
            if ep_g > ep_g_t + 1e-12:
                yielded_any = True

            # Re-running the same step gives identical output (stateless).
            P2, A2, be2, ep2 = _run_model(F, F_t, be_t, ep_t)
            np.testing.assert_array_equal(P, P2)
            np.testing.assert_array_equal(A, A2)
            np.testing.assert_array_equal(be, be2)
            assert ep == ep2

            # Advance history (the caller owns it — the model is stateless).
            F_t, be_t, ep_t = F.copy(), be.copy(), float(ep)
            F_g_t, be_g_t, ep_g_t = F.copy(), be_g.copy(), float(ep_g)

        # Sanity: the trajectory actually exercised the plastic return map.
        assert yielded_any, "trajectory never yielded — pick larger strain steps"
        assert ep_t > 0.0

    def test_near_degenerate_stretch_guard(self):
        """Coalescing principal stretches keep (P, A, be) finite and bounded."""
        # Two coalescing principal stretches: λ1 ≈ λ2, λ3 distinct, plus a small
        # shear (above yield via the third stretch).
        eps = 1e-9
        F = np.diag([1.10, 1.10 + eps, 0.90]).astype(float)
        F[0, 1] = 0.05
        F[0, 2] = 0.04

        P, A, be, ep = _run_model(F, _I, _I, 0.0)

        # Everything must be finite (the guard prevented NaN/Inf leakage).
        assert np.all(np.isfinite(P)), "P has NaN/Inf at near-degenerate stretch"
        assert np.all(np.isfinite(A)), "tangent has NaN/Inf at near-degenerate stretch"
        assert np.all(np.isfinite(be)), "be has NaN/Inf at near-degenerate stretch"
        assert np.isfinite(ep)
        # Bounded: stresses/tangent stay O(material moduli), not blown up.
        assert np.max(np.abs(P)) < 10.0
        assert np.max(np.abs(A)) < 100.0
        # be stays SPD-ish (positive definite, finite).
        assert np.all(np.linalg.eigvalsh(0.5 * (be + be.T)) > 0.0)

    def test_pk2_material_tangent_above_yield(self):
        """eval_pk2 returns S = F^-1 P and a 6x6 dS/dE consistent with dP/dF and with FD."""
        F = _triaxial_F(0.13, seed=7)

        # PK1 reference (golden-validated tangent) at the same state.
        P, dPdF, _, ep = _run_model(F, _I, _I, 0.0)
        assert ep > 1e-6, "step must be above yield"

        # PK2 convenience arm.
        S, Cv, ep2 = _run_model_pk2(F, _I, _I, 0.0)

        # Interface conformance: 6×6 Voigt tangent, S == F⁻¹·P, same history.
        assert Cv.shape == (6, 6), "PK2 tangent must be a 6×6 Voigt (interface)"
        Finv = np.linalg.inv(F)
        S_ref = Finv @ P
        np.testing.assert_allclose(S, S_ref, atol=1e-12, rtol=1e-12)
        assert ep2 == pytest.approx(ep, abs=1e-12)
        # S is symmetric (S = F⁻¹ τ F⁻ᵀ, τ symmetric).
        np.testing.assert_allclose(S, S.T, atol=1e-12)

        # Lift the returned Voigt back to ℂ_{MjlQ} = ∂S_Mj/∂E_lQ.
        C4 = _voigt6_to_r4_np(Cv)

        # Round-trip: 𝔸'_{ijkl} = δ_ik S_lj + F_iM F_kQ ℂ_MjlQ  ==  PK1 dPdF.
        A_rt = np.einsum("iM,kQ,MjlQ->ijkl", F, F, C4)
        for ii in range(3):
            for ll in range(3):
                for jj in range(3):
                    A_rt[ii, jj, ii, ll] += S[ll, jj]
        rt_res = float(np.max(np.abs(A_rt - dPdF)))
        np.testing.assert_allclose(
            A_rt,
            dPdF,
            atol=1e-10,
            rtol=1e-10,
            err_msg=f"round-trip 𝔸' vs PK1 dPdF residual={rt_res:.3e}",
        )

        # Direct FD: ∂S_Mj/∂F_kl == F_kQ · ℂ_MjlQ (central difference of S(F)).
        dSdF_analytic = np.einsum("kQ,MjlQ->Mjkl", F, C4)
        h = 1e-6
        dSdF_fd = np.zeros((3, 3, 3, 3))
        for k in range(3):
            for l in range(3):
                dF = np.zeros((3, 3))
                dF[k, l] = h
                S_plus, _, _ = _run_model_pk2(F + dF, _I, _I, 0.0)
                S_minus, _, _ = _run_model_pk2(F - dF, _I, _I, 0.0)
                dSdF_fd[:, :, k, l] = (S_plus - S_minus) / (2.0 * h)
        fd_res = float(np.max(np.abs(dSdF_analytic - dSdF_fd)))
        np.testing.assert_allclose(
            dSdF_analytic,
            dSdF_fd,
            atol=1e-6,
            rtol=1e-6,
            err_msg=f"direct-FD ∂S/∂F residual={fd_res:.3e}",
        )

    def test_taichi_matches_constitutive_numpy_above_yield(self):
        """The Taichi kernel matches the constitutive_numpy twin above yield."""
        F = _triaxial_F(0.13, seed=7)

        P, A, be, ep = _run_model(F, _I, _I, 0.0)
        assert ep > 1e-6, "step must be above yield"

        P_np, dPdF_np, be_np, ep_np = _model.constitutive_numpy(F, _I, _I, 0.0)

        np.testing.assert_allclose(P, P_np, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(be, be_np, atol=1e-10, rtol=1e-10)
        assert ep == pytest.approx(ep_np, abs=1e-10, rel=1e-10)
        np.testing.assert_allclose(A, dPdF_np, atol=1e-10, rtol=1e-10)
