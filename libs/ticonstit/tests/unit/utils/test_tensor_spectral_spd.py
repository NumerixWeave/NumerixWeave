"""SPD spectral functions of ``ticonstit.utils.tensor_spectral``: ``sym_eig3``,
``spd_log`` / ``spd_exp`` and the matrix-log tangent ``dlog_spd`` (CPU f64),
including the near-degenerate and wide-spectrum guards."""

import gc
import platform
from itertools import product

import numpy as np
import pytest
import taichi as ti

from ticonstit.utils.math_utils import R4_contract_R2
from ticonstit.utils.tensor_spectral import dlog_spd, spd_exp, spd_log, sym_eig3

# macOS-arm64 ``ti.sym_eig`` (Taichi 1.7.4) loses eigenvector accuracy inside the
# near-degenerate band (see the shared-band note in tensor_spectral.py).
_IS_ARM64_MACOS = platform.system() == "Darwin" and platform.machine() == "arm64"

_I3 = np.eye(3)
_Z3 = np.zeros((3, 3))


@pytest.fixture(scope="module", autouse=True)
def init_taichi():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    global _A, _dA, _M_out, _L, _E, _EV, _VEC, _R4
    _A = ti.Matrix.field(3, 3, ti.f64, shape=())
    _dA = ti.Matrix.field(3, 3, ti.f64, shape=())
    _M_out = ti.Matrix.field(3, 3, ti.f64, shape=())
    _L = ti.Matrix.field(3, 3, ti.f64, shape=())
    _E = ti.Matrix.field(3, 3, ti.f64, shape=())
    _EV = ti.Vector.field(3, ti.f64, shape=())
    _VEC = ti.Matrix.field(3, 3, ti.f64, shape=())
    _R4 = ti.field(ti.f64, shape=81)
    yield
    gc.collect()
    ti.reset()


# Module-level kernels compile once (the isotropic sweep calls them ~500 times).
@ti.kernel
def _k_eig():
    e, v = sym_eig3(_A[None])
    _EV[None] = e
    _VEC[None] = v


@ti.kernel
def _k_log():
    _M_out[None] = spd_log(_A[None])


@ti.kernel
def _k_exp():
    _M_out[None] = spd_exp(_A[None])


@ti.kernel
def _k_log_exp():
    lg = spd_log(_A[None])
    _L[None] = lg
    _E[None] = spd_exp(lg)


@ti.kernel
def _k_dlog():
    C = dlog_spd(_A[None])
    for idx in range(81):
        _R4[idx] = C[idx]


@ti.kernel
def _k_dlog_contract():
    _M_out[None] = R4_contract_R2(dlog_spd(_A[None]), _dA[None])


def _set(field, M):
    field[None] = [[float(M[i, j]) for j in range(3)] for i in range(3)]


def _spd_log(M):
    _set(_A, M)
    _k_log()
    return _M_out[None].to_numpy()


def _spd_exp(M):
    _set(_A, M)
    _k_exp()
    return _M_out[None].to_numpy()


def _log_then_exp(M):
    _set(_A, M)
    _k_log_exp()
    return _L[None].to_numpy(), _E[None].to_numpy()


def _eig(M):
    _set(_A, M)
    _k_eig()
    return _EV[None].to_numpy(), _VEC[None].to_numpy()


def _dlog(M):
    _set(_A, M)
    _k_dlog()
    return _R4.to_numpy().reshape(3, 3, 3, 3)


def _dlog_contract(M, dM):
    _set(_A, M)
    _set(_dA, dM)
    _k_dlog_contract()
    return _M_out[None].to_numpy()


# ---------------------------------------------------------------------------
# numpy oracles
# ---------------------------------------------------------------------------
def _np_spd_log(A):
    lam, V = np.linalg.eigh(A)
    return (V * np.log(lam)) @ V.T


def _np_spd_exp(A):
    lam, V = np.linalg.eigh(A)
    return (V * np.exp(lam)) @ V.T


def _np_dln2_d2(A, rtol=1e-6):
    """numpy transcription of GooseFFT ``dln2_d2`` with dlog_spd's pair-relative
    near-degenerate series limit ``gc -> 1/lambda_mid``."""
    lam, V = np.linalg.eigh(A)
    K4 = np.zeros((3, 3, 3, 3))
    for m, n in product(range(3), repeat=2):
        lam_m, lam_n = lam[m], lam[n]
        denom = lam_n - lam_m
        if abs(denom) < rtol * max(abs(lam_m), abs(lam_n)):
            gc = 1.0 / (0.5 * (lam_m + lam_n))
        else:
            gc = (np.log(lam_n) - np.log(lam_m)) / denom
        vmn = np.outer(V[:, m], V[:, n])
        K4 += gc * np.einsum("ij,kl->ijkl", vmn, vmn)
    return K4


def _sym(M):
    return 0.5 * (M + M.T)


# Dense Q diag Q^T samples (never pure diagonal: arm64 ti.sym_eig artefact).
_rng_seed = np.random.default_rng(42)
_Q1, _ = np.linalg.qr(_rng_seed.standard_normal((3, 3)))
_Q2, _ = np.linalg.qr(_rng_seed.standard_normal((3, 3)))
_Q3, _ = np.linalg.qr(_rng_seed.standard_normal((3, 3)))
_DENSE_SPD_A = _Q1 @ np.diag([1.5, 4.0, 7.0]) @ _Q1.T
_DENSE_SPD_B = _Q2 @ np.diag([0.5, 2.0, 6.0]) @ _Q2.T
_STRESS_LIKE = np.array(
    [
        [1.2e-3, 0.1e-3, 0.05e-3],
        [0.1e-3, 0.8e-3, -0.02e-3],
        [0.05e-3, -0.02e-3, 1.0e-3],
    ]
)
_Q4, _ = np.linalg.qr(np.random.default_rng(99).standard_normal((3, 3)))
_NEAR_SINGULAR = _Q4 @ np.diag([1e-15, 0.5, 2.0]) @ _Q4.T


# ---------------------------------------------------------------------------
# sym_eig3
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "diag",
    [
        # diagonal entries ~1 ulp apart: numerically isotropic, p2 != 0
        (3.58, np.nextafter(3.58, 4.0), 3.58),
        (1.0, np.nextafter(1.0, 2.0), np.nextafter(1.0, 0.0)),
        (1e5, np.nextafter(1e5, 2e5), 1e5),
    ],
)
def test_sym_eig3_finite_on_ulp_near_isotropic(diag):
    M = np.diag(np.array(diag, dtype=float))
    evals, V = _eig(M)
    assert np.all(np.isfinite(evals)) and np.all(np.isfinite(V))
    recon = V @ np.diag(evals) @ V.T
    assert np.abs(recon - M).max() < 1e-9 * np.abs(M).max()


@pytest.mark.parametrize(
    "spectrum",
    [
        (1e-6, 1.0, 1e6),  # cond 1e12
        (1e-8, 1.0, 1e4),  # cond 1e12, different placement
        (1e-4, 1.0, 1e4),  # cond 1e8
    ],
)
def test_sym_eig3_wide_spectrum_smallest_is_positive(spectrum):
    """SPD input keeps a positive, accurate smallest eigenvalue (det recovery)."""
    rng = np.random.default_rng(0)
    Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    M = Q @ np.diag(spectrum) @ Q.T
    evals, _V = _eig(M)
    assert np.all(np.isfinite(evals))
    assert evals.min() > 0.0
    true = np.sort(np.linalg.eigvalsh(M))
    got = np.sort(evals)
    cond = spectrum[2] / spectrum[0]
    tol = 1e-6 if cond <= 1e9 else 1e-1  # det recovery degrades past ~1e12
    assert abs(got[0] - true[0]) / abs(true[0]) < tol


def test_sym_eig3_random_spd_reconstruction():
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(400):
        d = rng.uniform(0.1, 5.0, 3)
        Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
        M = Q @ np.diag(d) @ Q.T
        evals, V = _eig(M)
        recon = V @ np.diag(evals) @ V.T
        worst = max(worst, np.abs(recon - M).max() / np.abs(M).max())
    assert worst < 1e-12


# ---------------------------------------------------------------------------
# spd_log / spd_exp
# ---------------------------------------------------------------------------
def test_log_exp_round_trip_random_spd():
    rng = np.random.default_rng(314159)
    for _trial in range(5):
        Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
        lams = np.array([rng.uniform(0.3, 0.9), rng.uniform(1.5, 3.0), rng.uniform(4.0, 7.0)])
        spd = Q @ np.diag(lams) @ Q.T
        np.testing.assert_allclose(_spd_log(_spd_exp(spd)), spd, rtol=0.0, atol=1e-12)


def test_isotropic_stretch_sweep_log_exp_is_finite():
    """``spd_exp(spd_log(s^2 I))`` is a finite identity round trip for s in [1, 6]."""
    for i in range(501):
        s = round(1.00 + 0.01 * i, 2)
        betr = s * s * np.eye(3)
        L, E = _log_then_exp(betr)
        assert np.all(np.isfinite(L)) and np.all(np.isfinite(E)), f"s={s}"
        assert np.abs(E - betr).max() < 1e-9 * betr.max(), f"s={s}"


def test_identity_fixed_points():
    np.testing.assert_allclose(_spd_log(_I3), _Z3, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(_spd_exp(_Z3), _I3, rtol=0.0, atol=1e-14)


def test_spd_log_exp_match_numpy_eigh_reference():
    for A in (_DENSE_SPD_A, _DENSE_SPD_B, _STRESS_LIKE):
        np.testing.assert_allclose(_spd_log(A), _np_spd_log(A), rtol=0.0, atol=1e-12)
    # spd_exp on well-separated log spectra only (stress_like's log eigenvalues
    # are ~3.5% apart, where ti.sym_eig loses ~1e-11)
    for A in (_DENSE_SPD_A, _DENSE_SPD_B):
        np_log = _np_spd_log(A)
        np.testing.assert_allclose(_spd_exp(np_log), _np_spd_exp(np_log), rtol=0.0, atol=1e-12)


def test_spd_log_near_singular_is_finite_and_symmetric():
    result = _spd_log(_NEAR_SINGULAR)
    assert np.all(np.isfinite(result))
    np.testing.assert_allclose(result, result.T, atol=1e-14)


# ---------------------------------------------------------------------------
# dlog_spd
# ---------------------------------------------------------------------------
def test_dlog_spd_matches_fd_of_independent_logm():
    h = 1e-6
    rng = np.random.default_rng(7)
    for A in (_DENSE_SPD_A, _DENSE_SPD_B):
        for _trial in range(3):
            D = _sym(rng.standard_normal((3, 3)))
            D /= np.linalg.norm(D)
            dA = h * D
            analytic = _dlog_contract(A, dA)
            fd = 0.5 * (_np_spd_log(A + dA) - _np_spd_log(A - dA))
            np.testing.assert_allclose(analytic, fd, rtol=0.0, atol=1e-9)


def test_dlog_spd_matches_numpy_dln2_d2():
    for A in (_DENSE_SPD_A, _DENSE_SPD_B):
        np.testing.assert_allclose(_dlog(A), _np_dln2_d2(A), rtol=0.0, atol=1e-10)


def test_dlog_spd_near_degenerate_pair_is_bounded():
    """Gap 2e-7 (inside the 1e-6 relative band): the series limit keeps every
    coefficient in [1/lambda_max, 1/lambda_min], so no 1/gap blow-up."""
    lam_min, lam_max = 2.0, 5.0
    A = _sym(_Q3 @ np.diag([lam_min, lam_min + 2.0e-7, lam_max]) @ _Q3.T)
    C = _dlog(A)
    assert np.all(np.isfinite(C))
    assert np.max(np.abs(C)) < 9.0 / lam_min


def test_dlog_spd_just_above_guard_band_matches_oracle():
    """Gap 1e-5 (rel 2e-6, divided-difference branch) agrees with the oracle to
    the arm64 eigenvector limit."""
    A = _sym(_Q3 @ np.diag([2.0, 2.0 + 1.0e-5, 5.0]) @ _Q3.T)
    C = _dlog(A)
    assert np.all(np.isfinite(C))
    np.testing.assert_allclose(C, _np_dln2_d2(A), rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("spectrum", [(1e-6, 1.0, 1e6), (1e-8, 1.0, 1e4)])
def test_dlog_spd_finite_on_wide_spectrum(spectrum):
    assert np.all(np.isfinite(_dlog(np.diag(spectrum))))


@pytest.mark.xfail(
    _IS_ARM64_MACOS,
    reason=(
        "ti.sym_eig eigenvector cliff (Taichi 1.7.4, macOS-arm64): the "
        "magnitude-spanning spectrum sits in the near-degenerate band where arm64 "
        "eigenvectors, and thus the R4 dyads, degrade; passes on x86/CUDA. See the "
        "shared-band note in tensor_spectral.py before removing."
    ),
    strict=False,
)
def test_dlog_spd_full_r4_magnitude_spanning():
    """A small, relatively well-separated pair (1e-10 vs 4e-10) under max 1.0 is
    treated as distinct by the pair-relative guard."""
    A = _sym(_Q3 @ np.diag([1.0, 1.0e-10, 4.0e-10]) @ _Q3.T)
    C = _dlog(A)
    assert np.all(np.isfinite(C))
    np.testing.assert_allclose(C, _np_dln2_d2(A), rtol=1e-4, atol=0.0)
