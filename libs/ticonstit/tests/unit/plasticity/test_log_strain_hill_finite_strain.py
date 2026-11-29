"""Finite-strain LogStrainHill (Hill metric on the Kirchhoff stress in Hencky space).

Reduces to LogStrainJ2 for isotropic coefficients (also at H = 0 and through
``eval_pk2``), matches the numpy ``HillReferenceHencky`` oracle for anisotropic and
oriented coefficients, and stays finite at coalescing principal stretches.
"""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers.aniso_sym_ref import HillReferenceHencky, R_from_axis_angle

from ticonstit.LogStrainHill import LogStrainHill
from ticonstit.LogStrainJ2 import LogStrainJ2

# GooseFFT demo material (the same constants the LogStrainJ2 tests use).
_K = 0.833
_MU = 0.386
_H = 0.008
_TAUY0 = 0.006

# Isotropic (J2) Hill coefficients + a genuinely anisotropic set (as in the
# small-strain Hill tests).
_J2_COEFFS = (0.5, 0.5, 0.5, 1.5, 1.5, 1.5)
_ANISO_COEFFS = (0.7, 0.45, 0.6, 1.4, 1.2, 1.6)

# Orientation for the anisotropic oracle cross-check.
_R1 = R_from_axis_angle([0.3, 1.0, -0.6], 0.9)

# CPU-f64 reference parity floor.  The coupled Hill return map + algorithmic
# tangent route through a 7×7 (Newton) and a 6×6 (modulus) Gauss elimination that
# the J2 scalar radial return does not, so the converged stress/tangent carry a
# few extra ulp of round-off vs the closed-form J2 path.  1e-9 is comfortably
# above that round-off and far below any physical/transcription error (the
# observed residuals are ~1e-13). Tighter on Linux/CUDA.
_TOL = 1e-9

# Oracle parity floor for the eigenVECTOR-heavy R4 tangent on accumulated-history
# trajectory steps (the documented arm64 ``ti.sym_eig`` cliff, shared with
# LogStrainJ2).  ``P``/``be``/``ep`` depend only on (accurate) eigenVALUES and stay at
# ``_TOL`` throughout; the full tangent ``A`` floors at the reconstruction
# residual once plastic flow coalesces ``be_s``'s principal stretches (relative
# gap ≲ 6%).  The first step (be_t=I, widest gaps) proves ``A`` exact at ``_TOL``;
# later steps use this looser floor (the LogStrainJ2 tests use the same value).
# Tighter on Linux/CUDA, where the eigensolver does not exhibit this cliff.
_A_TRAJ_TOL = 1e-8

_I = np.eye(3)
_VOIGT = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


@pytest.fixture(scope="module", autouse=True)
def init_taichi():
    """Initialize Taichi (CPU f64) and allocate the read-back fields."""
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    global _F_in, _Ft_in, _bet_in, _ept_in
    global _P_field, _A_field, _be_field, _ep_field, _C6_field
    _F_in = ti.Matrix.field(3, 3, ti.f64, shape=())
    _Ft_in = ti.Matrix.field(3, 3, ti.f64, shape=())
    _bet_in = ti.Matrix.field(3, 3, ti.f64, shape=())
    _ept_in = ti.field(ti.f64, shape=())
    _P_field = ti.field(ti.f64, shape=(3, 3))
    _A_field = ti.field(ti.f64, shape=81)
    _be_field = ti.field(ti.f64, shape=(3, 3))
    _ep_field = ti.field(ti.f64, shape=())
    _C6_field = ti.field(ti.f64, shape=(6, 6))
    global _hill_j2, _hill_aniso, _hill_aniso_R1, _j2, _hill_j2_h0, _hill_aniso_h0, _j2_h0
    _hill_j2 = LogStrainHill(_K, _MU, _H, _TAUY0, _J2_COEFFS)
    _hill_aniso = LogStrainHill(_K, _MU, _H, _TAUY0, _ANISO_COEFFS)
    _hill_aniso_R1 = LogStrainHill(_K, _MU, _H, _TAUY0, _ANISO_COEFFS, R=_R1)
    _j2 = LogStrainJ2(K=_K, mu=_MU, H=_H, tauy0=_TAUY0)
    _hill_j2_h0 = LogStrainHill(_K, _MU, 0.0, _TAUY0, _J2_COEFFS)
    _hill_aniso_h0 = LogStrainHill(_K, _MU, 0.0, _TAUY0, _ANISO_COEFFS)
    _j2_h0 = LogStrainJ2(K=_K, mu=_MU, H=0.0, tauy0=_TAUY0)
    yield
    gc.collect()
    ti.reset()


# Read-back fields (allocated in init_taichi after ti.init()).
_F_in = None
_Ft_in = None
_bet_in = None
_ept_in = None
_P_field = None
_A_field = None
_be_field = None
_ep_field = None
_C6_field = None

# Models are built in init_taichi, after ti.init: they own parameter fields.
_hill_j2 = None
_hill_aniso = None
_hill_aniso_R1 = None
_j2 = None
_hill_j2_h0 = None
_hill_aniso_h0 = None
_j2_h0 = None

# One kernel per model instance (Taichi caches per closed-over model).
_HILL_KERNELS: dict = {}


def _hill_kernel(model):
    k = _HILL_KERNELS.get(id(model))
    if k is None:

        @ti.kernel
        def k():
            # One offloaded task: a top-level call of the block entry would split its inner loops
            # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
            for _ in range(1):
                P, A, be, ep = model.eval_pk1(
                    _F_in[None], _Ft_in[None], _bet_in[None], _ept_in[None]
                )
                for i, j in ti.ndrange(3, 3):
                    _P_field[i, j] = P[i, j]
                    _be_field[i, j] = be[i, j]
                for n in range(81):
                    _A_field[n] = A[n]
                _ep_field[None] = ep

        _HILL_KERNELS[id(model)] = k
    return k


@ti.kernel
def _k_j2():
    """Run the reference LogStrainJ2.eval_pk1 into the read-back fields."""
    # One offloaded task: a top-level call of the block entry would split its inner loops
    # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
    for _ in range(1):
        P, A, be, ep = _j2.eval_pk1(_F_in[None], _Ft_in[None], _bet_in[None], _ept_in[None])
        for i, j in ti.ndrange(3, 3):
            _P_field[i, j] = P[i, j]
            _be_field[i, j] = be[i, j]
        for n in range(81):
            _A_field[n] = A[n]
        _ep_field[None] = ep


# One kernel per LogStrainJ2 instance (mirrors _HILL_KERNELS) so additional
# reference models (e.g. the H=0 perfect-plasticity J2) get their own cached
# kernel without disturbing the module-level _j2 / _k_j2 path above.
_J2_KERNELS: dict = {}


def _j2_kernel(model):
    k = _J2_KERNELS.get(id(model))
    if k is None:

        @ti.kernel
        def k():
            # One offloaded task: a top-level call of the block entry would split its inner loops
            # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
            for _ in range(1):
                P, A, be, ep = model.eval_pk1(
                    _F_in[None], _Ft_in[None], _bet_in[None], _ept_in[None]
                )
                for i, j in ti.ndrange(3, 3):
                    _P_field[i, j] = P[i, j]
                    _be_field[i, j] = be[i, j]
                for n in range(81):
                    _A_field[n] = A[n]
                _ep_field[None] = ep

        _J2_KERNELS[id(model)] = k
    return k


def _set_inputs(F, F_t, be_t, ep_t):
    _F_in[None] = F
    _Ft_in[None] = F_t
    _bet_in[None] = be_t
    _ept_in[None] = float(ep_t)


def _run_hill(model, F, F_t, be_t, ep_t):
    """Run LogStrainHill and return (P, A[3,3,3,3], be, ep) as numpy."""
    _set_inputs(F, F_t, be_t, ep_t)
    _hill_kernel(model)()
    return (
        _P_field.to_numpy(),
        _A_field.to_numpy().reshape(3, 3, 3, 3),
        _be_field.to_numpy(),
        _ep_field[None],
    )


def _run_j2(F, F_t, be_t, ep_t):
    """Run the reference LogStrainJ2 and return (P, A[3,3,3,3], be, ep)."""
    _set_inputs(F, F_t, be_t, ep_t)
    _k_j2()
    return (
        _P_field.to_numpy(),
        _A_field.to_numpy().reshape(3, 3, 3, 3),
        _be_field.to_numpy(),
        _ep_field[None],
    )


def _run_j2_model(model, F, F_t, be_t, ep_t):
    """Run a given LogStrainJ2 instance and return (P, A[3,3,3,3], be, ep)."""
    _set_inputs(F, F_t, be_t, ep_t)
    _j2_kernel(model)()
    return (
        _P_field.to_numpy(),
        _A_field.to_numpy().reshape(3, 3, 3, 3),
        _be_field.to_numpy(),
        _ep_field[None],
    )


_PK2_KERNELS: dict = {}


def _pk2_kernel(model):
    """Cache one eval_pk2 kernel per model (LogStrainHill or LogStrainJ2 share the
    ``(S, ∂S/∂E 6×6 Voigt, be, ep)`` signature)."""
    k = _PK2_KERNELS.get(id(model))
    if k is None:

        @ti.kernel
        def k():
            # One offloaded task: a top-level call of the block entry would split its inner loops
            # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
            for _ in range(1):
                S, C6, be, ep = model.eval_pk2(
                    _F_in[None], _Ft_in[None], _bet_in[None], _ept_in[None]
                )
                for i, j in ti.ndrange(3, 3):
                    _P_field[i, j] = S[i, j]
                    _be_field[i, j] = be[i, j]
                for a, b in ti.ndrange(6, 6):
                    _C6_field[a, b] = C6[a, b]
                _ep_field[None] = ep

        _PK2_KERNELS[id(model)] = k
    return k


def _run_pk2(model, F, F_t, be_t, ep_t):
    """Run a LogStrainHill/LogStrainJ2 ``eval_pk2`` → ``(S, C6, be, ep)`` numpy."""
    _set_inputs(F, F_t, be_t, ep_t)
    _pk2_kernel(model)()
    return (
        _P_field.to_numpy(),
        _C6_field.to_numpy(),
        _be_field.to_numpy(),
        _ep_field[None],
    )


def _triaxial_F(lam, seed):
    """Fully triaxial F with shear in ALL three planes (so ``ti.sym_eig`` is
    accurate — no decoupled principal axis)."""
    rng = np.random.default_rng(seed)
    F = np.diag([1.0 + lam, 1.0 - 0.6 * lam, 1.0 + 0.3 * lam]).astype(float)
    sh = rng.uniform(0.03, 0.09, size=3)
    F[0, 1] += sh[0]
    F[1, 2] += sh[1]
    F[0, 2] += sh[2]
    return F


class TestLogStrainHillFiniteStrain:
    def test_hill_hencky_reduces_to_logstrainj2_isotropic(self):
        """Isotropic coefficients reproduce LogStrainJ2 (P, A, be, ep) over a plastic history."""
        lams = [0.04, 0.07, 0.10, 0.13]
        Fs = [_triaxial_F(lam, seed=100 + i) for i, lam in enumerate(lams)]

        be_h, ep_h, F_h = _I.copy(), 0.0, _I.copy()
        be_j, ep_j, F_j = _I.copy(), 0.0, _I.copy()

        yielded_any = False
        for step, F in enumerate(Fs):
            P_h, A_h, beh, eph = _run_hill(_hill_j2, F, F_h, be_h, ep_h)
            P_j, A_j, bej, epj = _run_j2(F, F_j, be_j, ep_j)

            scale = max(np.max(np.abs(P_j)), 1.0)
            np.testing.assert_allclose(
                P_h, P_j, atol=_TOL * scale, rtol=_TOL, err_msg=f"P step {step}"
            )
            np.testing.assert_allclose(beh, bej, atol=_TOL, rtol=_TOL, err_msg=f"be step {step}")
            assert eph == pytest.approx(epj, abs=_TOL, rel=_TOL), f"ep step {step}"
            # Step 0 (be_t=I, widest eigenvalue gaps) proves the tangent EXACT at
            # _TOL; later accumulated-history steps, where plastic flow has
            # coalesced be_s's principal stretches, floor the eigenVECTOR-heavy R4
            # tangent at the arm64 ti.sym_eig reconstruction residual (_A_TRAJ_TOL).
            a_tol = _TOL if step == 0 else _A_TRAJ_TOL
            a_scale = max(np.max(np.abs(A_j)), 1.0)
            np.testing.assert_allclose(
                A_h, A_j, atol=a_tol * a_scale, rtol=a_tol, err_msg=f"A step {step}"
            )
            if epj > ep_j + 1e-12:
                yielded_any = True

            F_h, be_h, ep_h = F.copy(), beh.copy(), float(eph)
            F_j, be_j, ep_j = F.copy(), bej.copy(), float(epj)

        assert yielded_any, "trajectory never yielded — pick larger strain steps"
        assert ep_h > 0.0

    def test_anisotropic_matches_independent_reference(self):
        """Anisotropic and oriented coefficients match HillReferenceHencky over a history."""
        n_checked = 0
        for model, R in ((_hill_aniso, None), (_hill_aniso_R1, _R1)):
            ref = HillReferenceHencky(_K, _MU, _H, _TAUY0, _ANISO_COEFFS, R=R)
            be_h, ep_h, F_h = _I.copy(), 0.0, _I.copy()
            be_r, ep_r, F_r = _I.copy(), 0.0, _I.copy()

            yielded_any = False
            for step, lam in enumerate([0.05, 0.09, 0.13]):
                F = _triaxial_F(lam, seed=200 + step)
                P_h, A_h, beh, eph = _run_hill(model, F, F_h, be_h, ep_h)
                P_r, A_r, ber, epr = ref.constitutive(F, F_r, be_r, ep_r)

                scale = max(np.max(np.abs(P_r)), 1.0)
                np.testing.assert_allclose(
                    P_h,
                    P_r,
                    atol=_TOL * scale,
                    rtol=_TOL,
                    err_msg=f"P R={R is not None} step {step}",
                )
                np.testing.assert_allclose(
                    beh,
                    ber,
                    atol=_TOL,
                    rtol=_TOL,
                    err_msg=f"be R={R is not None} step {step}",
                )
                assert eph == pytest.approx(epr, abs=_TOL, rel=_TOL), (
                    f"ep R={R is not None} step {step}"
                )
                # Step 0 proves the tangent exact at _TOL; later accumulated-
                # history steps floor the eigenVECTOR-heavy R4 tangent at the
                # arm64 ti.sym_eig residual (_A_TRAJ_TOL) as stretches coalesce.
                a_tol = _TOL if step == 0 else _A_TRAJ_TOL
                a_scale = max(np.max(np.abs(A_r)), 1.0)
                np.testing.assert_allclose(
                    A_h,
                    A_r,
                    atol=a_tol * a_scale,
                    rtol=a_tol,
                    err_msg=f"A R={R is not None} step {step}",
                )
                if epr > ep_r + 1e-12:
                    yielded_any = True

                F_h, be_h, ep_h = F.copy(), beh.copy(), float(eph)
                F_r, be_r, ep_r = F.copy(), ber.copy(), float(epr)
                n_checked += 1

            assert yielded_any, "anisotropic trajectory never yielded"

        # >=1 oriented case x multi-step, both orientations exercised plastically.
        assert n_checked >= 6

    def test_near_degenerate_stretch_cliff_finiteness(self):
        """Coalescing principal stretches keep (P, A, be) finite, bounded and repeatable."""
        eps = 1e-9
        F = np.diag([1.10, 1.10 + eps, 0.90]).astype(float)
        F[0, 1] = 0.05
        F[0, 2] = 0.04

        P, A, be, ep = _run_hill(_hill_aniso, F, _I, _I, 0.0)

        assert np.all(np.isfinite(P)), "P NaN/Inf at near-degenerate stretch"
        assert np.all(np.isfinite(A)), "tangent NaN/Inf at near-degenerate stretch"
        assert np.all(np.isfinite(be)), "be NaN/Inf at near-degenerate stretch"
        assert np.isfinite(ep)
        # Bounded: stresses/tangent stay O(material moduli), not blown up.
        assert np.max(np.abs(P)) < 10.0
        assert np.max(np.abs(A)) < 100.0
        # be stays SPD (finite, positive definite).
        assert np.all(np.linalg.eigvalsh(0.5 * (be + be.T)) > 0.0)

        # Statelessness: a second identical call reproduces the output exactly.
        P2, A2, be2, ep2 = _run_hill(_hill_aniso, F, _I, _I, 0.0)
        np.testing.assert_array_equal(P, P2)
        np.testing.assert_array_equal(A, A2)
        np.testing.assert_array_equal(be, be2)
        assert ep == ep2

    def test_perfect_plasticity_H0_reduces_to_logstrainj2(self):
        """At H = 0 isotropic coefficients reproduce LogStrainJ2 including the tangent."""
        F = _triaxial_F(0.13, seed=11)
        P_h, A_h, be_h, ep_h = _run_hill(_hill_j2_h0, F, _I, _I, 0.0)
        P_j, A_j, be_j, ep_j = _run_j2_model(_j2_h0, F, _I, _I, 0.0)

        assert ep_j > 1e-6, "step must be above yield for the H=0 reduction"

        scale = max(np.max(np.abs(P_j)), 1.0)
        np.testing.assert_allclose(P_h, P_j, atol=_TOL * scale, rtol=_TOL, err_msg="P")
        np.testing.assert_allclose(be_h, be_j, atol=_TOL, rtol=_TOL, err_msg="be")
        assert ep_h == pytest.approx(ep_j, abs=_TOL, rel=_TOL), "ep"
        a_scale = max(np.max(np.abs(A_j)), 1.0)
        np.testing.assert_allclose(
            A_h, A_j, atol=_TOL * a_scale, rtol=_TOL, err_msg="A (R4 tangent)"
        )

    def test_oracle_hencky_H0_tangent_finite_and_matches(self):
        """At H = 0 the oracle tangent is finite and equals the anisotropic production tangent."""
        F = _triaxial_F(0.13, seed=11)
        ref = HillReferenceHencky(_K, _MU, 0.0, _TAUY0, _ANISO_COEFFS)
        P_r, A_r, _be_r, ep_r = ref.constitutive(F, _I, _I, 0.0)
        assert ep_r > 1e-6, "step must be above yield to exercise the H=0 oracle tangent"
        assert np.all(np.isfinite(A_r)), (
            "oracle dPdF NaN/Inf at H=0 (regression: divide-by-h in the Hencky tangent)"
        )
        # The H-regular oracle tangent must equal the production H-regular tangent.
        P_h, A_h, _be_h, _ep_h = _run_hill(_hill_aniso_h0, F, _I, _I, 0.0)
        scale = max(np.max(np.abs(P_h)), 1.0)
        np.testing.assert_allclose(
            P_r,
            P_h,
            atol=_TOL * scale,
            rtol=_TOL,
            err_msg="P (oracle vs production, H=0)",
        )
        a_scale = max(np.max(np.abs(A_h)), 1.0)
        np.testing.assert_allclose(
            A_r,
            A_h,
            atol=_TOL * a_scale,
            rtol=_TOL,
            err_msg="dPdF (oracle vs production, H=0 perfect plasticity)",
        )

    def test_pk2_reduces_to_logstrainj2_isotropic(self):
        """eval_pk2 (S and dS/dE) reduces to LogStrainJ2.eval_pk2 for isotropic coefficients."""
        F = _triaxial_F(0.13, seed=11)
        S_h, C6_h, be_h, ep_h = _run_pk2(_hill_j2, F, _I, _I, 0.0)
        S_j, C6_j, be_j, ep_j = _run_pk2(_j2, F, _I, _I, 0.0)
        assert ep_h > 1e-6, "step must be above yield to exercise the plastic PK2 tangent"
        s_scale = max(np.max(np.abs(S_j)), 1.0)
        np.testing.assert_allclose(S_h, S_j, atol=_TOL * s_scale, rtol=_TOL, err_msg="S")
        c_scale = max(np.max(np.abs(C6_j)), 1.0)
        np.testing.assert_allclose(
            C6_h, C6_j, atol=_TOL * c_scale, rtol=_TOL, err_msg="dS/dE (6x6 Voigt)"
        )
        np.testing.assert_allclose(be_h, be_j, atol=_TOL, rtol=_TOL, err_msg="be")
        assert ep_h == pytest.approx(ep_j, abs=_TOL, rel=_TOL), "ep"
