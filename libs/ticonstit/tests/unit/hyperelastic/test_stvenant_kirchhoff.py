"""``StVenantKirchhoff``: PK1 tangent against its numpy twin and central FD, the
constant PK2 Pattern-2 tangent, and the verbatim GooseFFT ``constitutive(F)`` oracle."""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers.goose_fs_ref import goose_stvk

from ticonstit.HyperElastic import StVenantKirchhoff

# Material constants shared by the kernel harnesses (kernels capture them at
# trace time, so they must be module-level, not fixture-supplied).  These are
# the GooseFFT demo's soft phase (K=0.833, mu=0.386).
_K = 0.833
_MU = 0.386


@pytest.fixture(scope="module", autouse=True)
def init_taichi():
    """Initialize Taichi (CPU f64) and allocate the read-back fields."""
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    global _P_field, _A_field, _S_field, _Cv_field, _F_in
    _P_field = ti.field(ti.f64, shape=(3, 3))
    _A_field = ti.field(ti.f64, shape=81)
    _S_field = ti.field(ti.f64, shape=(3, 3))
    _Cv_field = ti.field(ti.f64, shape=(6, 6))
    _F_in = ti.Matrix.field(3, 3, ti.f64, shape=())
    yield
    gc.collect()
    ti.reset()


@pytest.fixture
def model():
    return StVenantKirchhoff(K=_K, mu=_MU)


def _make_F(seed=0, scale=0.05):
    """Generate a valid deformation gradient with positive Jacobian."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(3, 3)) * scale
    F = np.eye(3) + A
    if np.linalg.det(F) <= 0.2:
        F = np.eye(3) + 0.01 * A
    return F


def _shear_F():
    """A deformation gradient with a pronounced non-symmetric shear."""
    F = _make_F(seed=21, scale=0.03)
    F[0, 1] += 0.12
    return F


# Read-back fields, allocated in the init_taichi fixture (after ti.init()).
_P_field = None
_A_field = None
_S_field = None
_Cv_field = None
_F_in = None

# Model instances built lazily after ti.init so @ti.data_oriented kernels can
# capture them.  Module-level (kernels capture material constants at trace time).
# Soft + hard GooseFFT phases, each as its own kernel-captured instance, so the
# oracle cross-check exercises the Taichi path at BOTH material contrasts.
_K_HARD = 8.33
_MU_HARD = 3.86
_model_pk1 = StVenantKirchhoff(K=_K, mu=_MU, stress_measure="pk1")
_model_pk2 = StVenantKirchhoff(K=_K, mu=_MU, stress_measure="pk2")
_model_pk1_hard = StVenantKirchhoff(K=_K_HARD, mu=_MU_HARD, stress_measure="pk1")


@ti.kernel
def _k_eval_pk1():
    P, A = _model_pk1.eval_pk1(_F_in[None])
    for i, j in ti.ndrange(3, 3):
        _P_field[i, j] = P[i, j]
    for n in range(81):
        _A_field[n] = A[n]


@ti.kernel
def _k_eval_pk1_hard():
    P, A = _model_pk1_hard.eval_pk1(_F_in[None])
    for i, j in ti.ndrange(3, 3):
        _P_field[i, j] = P[i, j]
    for n in range(81):
        _A_field[n] = A[n]


@ti.kernel
def _k_eval_pk2():
    S, Cv = _model_pk2.eval_pk2(_F_in[None])
    for i, j in ti.ndrange(3, 3):
        _S_field[i, j] = S[i, j]
    for a, b in ti.ndrange(6, 6):
        _Cv_field[a, b] = Cv[a, b]


def _P_numpy(model, F):
    """First Piola P = F · S (numpy reference for the FD oracle)."""
    return model.P(F)


def _dP_dF_fd(model, F, h=1e-6):
    """Central finite difference of P = F·S w.r.t. each F_kl, as a dense
    3×3×3×3 array ``A_fd[i,j,k,l] = ∂P_ij/∂F_kl``.  Independent of the model's
    analytic tangent — the ground-truth FD oracle for ∂P/∂F."""
    A_fd = np.zeros((3, 3, 3, 3))
    for k in range(3):
        for l in range(3):
            dF = np.zeros((3, 3))
            dF[k, l] = h
            P_plus = _P_numpy(model, F + dF)
            P_minus = _P_numpy(model, F - dF)
            A_fd[:, :, k, l] = (P_plus - P_minus) / (2.0 * h)
    return A_fd


# Deformation gradients the PK1 ∂P/∂F is validated at: several distinct
# non-symmetric F (random seeds) plus a deliberately sheared F.
_TANGENT_TEST_FS = [
    ("seed7", _make_F(seed=7, scale=0.04)),
    ("shear01", _shear_F()),
]

# (K, mu) pairs from the GooseFFT demo: soft phase and hard phase.
_GOOSE_MATERIALS = [
    ("soft", 0.833, 0.386),
    ("hard", 8.33, 3.86),
]


# Oracle cross-check Fs, including the large shear F[0,1]=1.0 (GooseFFT DbarF).
def _large_shear_F():
    F = np.eye(3)
    F[0, 1] = 1.0
    return F


_ORACLE_TEST_FS = [
    ("shear01", _shear_F()),
    ("large_shear", _large_shear_F()),
]


def _isotropic_c4_voigt(K, mu):
    """Independently assembled isotropic 6×6 Voigt elasticity matrix (Pattern-2,
    ``is_eng=2``).  λ = K − 2μ/3; normal block (K+4/3μ on diag, K−2/3μ off-diag),
    shear diagonal 2μ.  Order xx, yy, zz, xy, xz, yz.

    Pattern-2 means shear COLUMNS are scaled by 2 relative to the tensorial C4,
    so the shear-diagonal entry is 2·(2μ·½)·… — concretely, C4_xyxy = μ (since
    C4 = ... + 2μ(I4s − ⅓II) gives the (0,1,0,1) entry = μ), and the Pattern-2
    column weight of 2 makes the (3,3) Voigt entry 2μ.
    """
    lam = K - 2.0 * mu / 3.0
    Cv = np.zeros((6, 6))
    # Normal-strain block.
    for a in range(3):
        for b in range(3):
            Cv[a, b] = lam + (2.0 * mu if a == b else 0.0)
    # Shear diagonal: C4_(ij)(ij) = μ for i≠j; Pattern-2 column weight 2 → 2μ.
    for a in range(3, 6):
        Cv[a, a] = 2.0 * mu
    return Cv


class TestStVenantKirchhoff:
    def test_zero_stress_at_identity(self, model):
        """numpy S, P and the Taichi P vanish at F = I."""
        I = np.eye(3)
        # numpy: E(I) = 0 ⇒ S = 0 ⇒ P = 0.
        np.testing.assert_allclose(model.stress(I), np.zeros((3, 3)), atol=1e-14)
        np.testing.assert_allclose(model.P(I), np.zeros((3, 3)), atol=1e-14)

        # Taichi kernel: P at F=I is 0.
        _F_in[None] = I
        _k_eval_pk1()
        np.testing.assert_allclose(_P_field.to_numpy(), np.zeros((3, 3)), atol=1e-14)

    @pytest.mark.parametrize("label, F", _TANGENT_TEST_FS)
    def test_pk1_tangent_vs_fd(self, model, label, F):
        """Taichi dP/dF, the numpy twin and central FD of P agree."""
        _F_in[None] = F
        _k_eval_pk1()
        P_ti = _P_field.to_numpy()
        A = _A_field.to_numpy().reshape(3, 3, 3, 3)  # A[i,j,k,l] = ∂P_ij/∂F_kl

        # The kernel's P must equal the numpy P = F·S.
        np.testing.assert_allclose(P_ti, _P_numpy(model, F), atol=1e-12)

        A_fd = _dP_dF_fd(model, F)  # central FD of P
        A_twin = model.dP_dF(F)  # numpy twin (closed form)

        # (a) Taichi eval_pk1 ∂P/∂F vs FD of P.
        np.testing.assert_allclose(A, A_fd, atol=1e-6, rtol=1e-6)
        # (b) numpy dP_dF twin vs FD of P — pins the twin itself.
        np.testing.assert_allclose(A_twin, A_fd, atol=1e-6, rtol=1e-6)
        # (c) Taichi eval_pk1 ∂P/∂F vs the numpy twin (analytic-vs-analytic).
        np.testing.assert_allclose(A, A_twin, atol=1e-10, rtol=1e-10)

    def test_pk2_equals_c4_voigt(self, model):
        """The F-independent 6x6 equals an independently assembled isotropic
        Pattern-2 matrix and satisfies the tensorial direct-multiplication contract."""
        F = _make_F(seed=9, scale=0.04)
        _F_in[None] = F
        _k_eval_pk2()
        Cv = _Cv_field.to_numpy()

        # (1) 6×6 matches the independently assembled isotropic Pattern-2 Voigt.
        Cv_ref = _isotropic_c4_voigt(_K, _MU)
        np.testing.assert_allclose(Cv, Cv_ref, rtol=1e-12, atol=1e-14)

        # (2) Direct-multiplication contract: Voigt · tensorial-δE == C4 : δE.
        C4 = model._C4_numpy()
        rng = np.random.default_rng(33)
        dE = rng.normal(size=(3, 3)) * 0.01
        dE = 0.5 * (dE + dE.T)  # symmetric increment
        expected = np.einsum("ijkl,kl->ij", C4, dE)
        dE_v = np.array([dE[0, 0], dE[1, 1], dE[2, 2], dE[0, 1], dE[0, 2], dE[1, 2]])
        actual_v = Cv @ dE_v
        actual = np.array(
            [
                [actual_v[0], actual_v[3], actual_v[4]],
                [actual_v[3], actual_v[1], actual_v[5]],
                [actual_v[4], actual_v[5], actual_v[2]],
            ]
        )
        np.testing.assert_allclose(actual, expected, atol=1e-12)

        # The tangent is constant — F=I gives the identical 6×6.
        _F_in[None] = np.eye(3)
        _k_eval_pk2()
        np.testing.assert_allclose(_Cv_field.to_numpy(), Cv, rtol=1e-12, atol=1e-14)

    @pytest.mark.parametrize("mat_label, K, mu", _GOOSE_MATERIALS)
    @pytest.mark.parametrize("f_label, F", _ORACLE_TEST_FS)
    def test_goose_fft_oracle_cross_check(self, mat_label, K, mu, f_label, F):
        """numpy twin and kernel match GooseFFT with dP_ij/dF_kl == K4[j,i,k,l];
        the large-shear case F[0,1] = 1 is what pins the index swap."""
        m_np = StVenantKirchhoff(K=K, mu=mu)

        P_goose, K4_goose = goose_stvk(F, K, mu)
        # ticonstit ∂P_ij/∂F_kl == K4_goose[j,i,k,l] (swap the first two axes).
        dPdF_goose = np.einsum("jikl->ijkl", K4_goose)

        # --- numpy twin vs oracle ---
        np.testing.assert_allclose(m_np.P(F), P_goose, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(m_np.dP_dF(F), dPdF_goose, atol=1e-10, rtol=1e-10)

        # --- Taichi kernel vs oracle ---
        # Kernels capture their material constants at trace time, so there is one
        # kernel per GooseFFT phase (soft = module _K/_MU, hard = _K_HARD/_MU_HARD).
        # Pick the kernel matching this parametrized (K, mu) so the kernel path is
        # validated at BOTH material contrasts.
        _F_in[None] = F
        if (K, mu) == (_K, _MU):
            _k_eval_pk1()
        else:
            _k_eval_pk1_hard()
        P_ti = _P_field.to_numpy()
        A_ti = _A_field.to_numpy().reshape(3, 3, 3, 3)
        np.testing.assert_allclose(P_ti, P_goose, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(A_ti, dPdF_goose, atol=1e-10, rtol=1e-10)
