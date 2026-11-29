"""``HyperElasticNeoHookean``: numpy energy / PK2 / tangent against central FD, the
Taichi ``eval_pk1`` / ``eval_pk2`` / ``eval`` measure switch, and the
``requires_history`` flag shared by the finite-strain laws (CPU f64)."""

import gc
import itertools

import numpy as np
import pytest
import taichi as ti

from ticonstit.HyperElastic import HyperElasticNeoHookean, StVenantKirchhoff

# Kernels capture the models at trace time, so the constants are module-level.
_MU = 10.0
_KAPPA = 100.0

_P_field = _A_field = _S_field = _Cv_field = _F_in = None


@pytest.fixture(scope="module", autouse=True)
def init_taichi():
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


@pytest.fixture(scope="module")
def model():
    return HyperElasticNeoHookean(mu=_MU, kappa=_KAPPA)


def _make_F(seed=0, scale=0.05):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(3, 3)) * scale
    F = np.eye(3) + A
    if np.linalg.det(F) <= 0.2:
        F = np.eye(3) + 0.01 * A
    return F


def _F_from_E(E):
    return np.linalg.cholesky(2.0 * E + np.eye(3)).T


def _sym_unit(i, j):
    dE = np.zeros((3, 3))
    if i == j:
        dE[i, j] = 1.0
    else:
        dE[i, j] = dE[j, i] = 0.5
    return dE


# ---------------------------------------------------------------------------
# numpy energy / stress / tangent
# ---------------------------------------------------------------------------
def test_zero_stress_at_identity(model):
    np.testing.assert_allclose(model.stress(np.eye(3)), np.zeros((3, 3)), atol=1e-12)


def test_energy_nonnegative_near_identity(model):
    for seed in range(3):
        assert model.energy(_make_F(seed=seed)) >= -1e-10


def test_pk2_matches_energy_derivative_fd(model):
    F = _make_F(seed=10, scale=0.02)
    E = 0.5 * (F.T @ F - np.eye(3))
    W0 = model.energy(F)
    h = 1e-6
    S_fd = np.zeros((3, 3))
    for i in range(3):
        for j in range(i, 3):
            dW = (model.energy(_F_from_E(E + h * _sym_unit(i, j))) - W0) / h
            S_fd[i, j] = S_fd[j, i] = dW
    np.testing.assert_allclose(model.stress(F), S_fd, atol=1e-5, rtol=1e-4)


def test_tangent_matches_pk2_derivative_fd(model):
    F = _make_F(seed=11, scale=0.02)
    E = 0.5 * (F.T @ F - np.eye(3))
    S0 = model.stress(F)
    h = 1e-6
    C_fd = np.zeros((3, 3, 3, 3))
    for i in range(3):
        for j in range(i, 3):
            dS = (model.stress(_F_from_E(E + h * _sym_unit(i, j))) - S0) / h
            C_fd[:, :, i, j] = C_fd[:, :, j, i] = dS
    np.testing.assert_allclose(model.tangent(F), C_fd, atol=1e-5, rtol=1e-4)


def test_tangent_voigt_times_tensorial_strain_equals_full_contraction(model):
    """Pattern-2 shear columns are scaled so ``C_v @ eps_v`` (tensorial eps_v)
    equals ``C_ijkl eps_kl``."""
    F = _make_F(seed=14, scale=0.02)
    rng = np.random.default_rng(15)
    dE = rng.normal(size=(3, 3)) * 0.005
    dE = 0.5 * (dE + dE.T)
    expected = np.einsum("ijkl,kl->ij", model.tangent(F), dE)
    dE_v = np.array([dE[0, 0], dE[1, 1], dE[2, 2], dE[0, 1], dE[0, 2], dE[1, 2]])
    a = model.tangent_voigt(F) @ dE_v
    actual = np.array([[a[0], a[3], a[4]], [a[3], a[1], a[5]], [a[4], a[5], a[2]]])
    np.testing.assert_allclose(actual, expected, atol=1e-12)


def test_uniaxial_stress_is_monotonic(model):
    S11 = [model.stress(np.diag([lam, 1.0, 1.0]))[0, 0] for lam in (1.0, 1.05, 1.1, 1.15)]
    assert all(x <= y for x, y in itertools.pairwise(S11))


def test_isotropic_stretch_gives_spherical_stress(model):
    S = model.stress(1.05 * np.eye(3))
    assert np.allclose(S, np.eye(3) * S[0, 0], atol=1e-10)


# ---------------------------------------------------------------------------
# Taichi eval_pk1 / eval_pk2 / eval
# ---------------------------------------------------------------------------
_model_pk1 = HyperElasticNeoHookean(mu=_MU, kappa=_KAPPA, stress_measure="pk1")
_model_pk2 = HyperElasticNeoHookean(mu=_MU, kappa=_KAPPA, stress_measure="pk2")


@ti.kernel
def _k_eval_pk1():
    P, A = _model_pk1.eval_pk1(_F_in[None])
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


@ti.kernel
def _k_eval_default_pk1():
    P, A = _model_pk1.eval(_F_in[None])
    for i, j in ti.ndrange(3, 3):
        _P_field[i, j] = P[i, j]
    for n in range(81):
        _A_field[n] = A[n]


@ti.kernel
def _k_eval_default_pk2():
    S, Cv = _model_pk2.eval(_F_in[None])
    for i, j in ti.ndrange(3, 3):
        _S_field[i, j] = S[i, j]
    for a, b in ti.ndrange(6, 6):
        _Cv_field[a, b] = Cv[a, b]


def _dP_dF_fd(model, F, h=1e-6):
    A_fd = np.zeros((3, 3, 3, 3))
    for k in range(3):
        for l in range(3):
            dF = np.zeros((3, 3))
            dF[k, l] = h
            P_plus = (F + dF) @ model.stress(F + dF)
            P_minus = (F - dF) @ model.stress(F - dF)
            A_fd[:, :, k, l] = (P_plus - P_minus) / (2.0 * h)
    return A_fd


def _shear_F():
    F = _make_F(seed=21, scale=0.03)
    F[0, 1] += 0.12  # pronounced non-symmetric shear
    return F


@pytest.mark.parametrize("F", [_make_F(seed=7, scale=0.04), _shear_F()], ids=["seed7", "shear"])
def test_eval_pk1_tangent_matches_numpy_dP_dF_and_fd(model, F):
    _F_in[None] = F
    _k_eval_pk1()
    P_ti = _P_field.to_numpy()
    A = _A_field.to_numpy().reshape(3, 3, 3, 3)
    np.testing.assert_allclose(P_ti, F @ model.stress(F), atol=1e-12)
    A_fd = _dP_dF_fd(model, F)
    A_np = model.dP_dF(F)
    np.testing.assert_allclose(A, A_fd, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(A_np, A_fd, atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(A, A_np, atol=1e-10, rtol=1e-10)


def test_stress_measure_switch_selects_pk1_or_pk2(model):
    assert HyperElasticNeoHookean(mu=_MU, kappa=_KAPPA).is_pk1 is True
    assert HyperElasticNeoHookean(mu=_MU, kappa=_KAPPA, stress_measure="pk2").is_pk1 is False
    with pytest.raises(ValueError):
        HyperElasticNeoHookean(mu=_MU, kappa=_KAPPA, stress_measure="cauchy")

    F = _make_F(seed=3, scale=0.03)
    _F_in[None] = F
    S_np = model.stress(F)

    _k_eval_default_pk1()
    P_eval = _P_field.to_numpy()
    np.testing.assert_allclose(P_eval, F @ S_np, atol=1e-12)
    assert not np.allclose(P_eval, S_np, atol=1e-6)

    _k_eval_default_pk2()
    np.testing.assert_allclose(_S_field.to_numpy(), S_np, atol=1e-12)
    np.testing.assert_allclose(_Cv_field.to_numpy(), model.tangent_voigt(F), atol=1e-12)

    _k_eval_pk2()
    np.testing.assert_allclose(_S_field.to_numpy(), S_np, atol=1e-12)
    np.testing.assert_allclose(_Cv_field.to_numpy(), model.tangent_voigt(F), atol=1e-12)


def test_requires_history_flag_matches_eval_arity():
    """Stateless ``eval(F)`` laws report False; ``LogStrainJ2``'s
    ``eval(F, F_t, be_t, ep_t)`` reports True (class attributes only, no kernel)."""
    from ticonstit.LogStrainJ2 import LogStrainJ2

    assert HyperElasticNeoHookean.requires_history is False
    assert StVenantKirchhoff.requires_history is False
    assert LogStrainJ2.requires_history is True
