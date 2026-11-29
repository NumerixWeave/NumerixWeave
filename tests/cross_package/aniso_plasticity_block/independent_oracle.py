"""Independent material-point oracle (ticonstit-free).

Not a test module (no ``test_`` prefix, never collected). Both
``apps/tifem`` and ``apps/tifft`` ultimately call the SAME ``ticonstit``
stress-integration routines (``INV-IMP-4``), so neither app's own output --
nor a ``ticonstit`` numpy twin such as ``LogStrainJ2.constitutive_numpy``
(which shares the return-map equations with the Taichi kernel it certifies)
-- can serve as the reference. Everything below is written fresh
against textbook continuum-mechanics equations, using only ``numpy`` for
tensor algebra and ``scipy.optimize.root`` as a generic nonlinear solver.
It never imports ``ticonstit``, ``tifem``, or ``tifft``.

The one exception is
``libs/ticonstit/tests/_helpers/oracles/yld2004_reference.py``, an existing
independent oracle: a NumPy transcription of an externally supplied Yld2004
UMAT reference (hash-pinned), that
never runs on any production ``tifem``/``tifft`` code path. It is imported
here (not copied) for its equivalent-stress value and analytical gradient;
the return-map machinery that consumes them is entirely local to this
module -- but that provenance claim should not be read as broader
independence than it is. ``yld2004_reference._spectral_data`` +
``coordinate_analytical_gradient`` and production
``ticonstit/criteria/yld2004.py::_analytical_tensor_gradient_from_state``
are both Hellmann-Feynman spectral derivatives on an orthonormal ``eigh``
basis, with the same ``K=4`` normalisation and the same ``G_INVERSE`` shear
halving -- the SAME derivation, not merely a shared numeric value -- and the
reference file documents that its own FD step rule was changed to mirror
production's ``_stress_step``, so influence has flowed production -> oracle
at least once. Concretely: the Yld2004 lanes in these tests verify the
apps' Hencky kinematics, elastic predictor, return map, PK1<->Cauchy
push-forward, and FE/FFT assembly against an independent implementation, but
they do NOT independently verify the Yld2004 yield surface or its normal
itself -- that surface/normal is certified separately, against the UMAT
transcription, under ``libs/ticonstit/tests``. No such caveat applies to
J2 or Hill48: ``j2_equivalent_and_normal`` and ``hill48_equivalent_and_normal``
below are written from scratch in this module, sharing no code or derivation
with ``ticonstit``.

Physics pedigree
-----------------
* Small-strain associative J2 / Hill48 backward-Euler radial return:
  textbook formulation (e.g. Simo & Hughes, *Computational Inelasticity*,
  ch. 3; de Souza Neto, Peric & Owen, ch. 8-9).
* Finite-strain multiplicative (Hencky / log-strain) plasticity: standard
  formulation (Simo 1992; de Souza Neto et al., ch. 14/18) -- elastic
  predictor on ``e_e = 1/2 log(b_e)``, associative return map on the
  work-conjugate Kirchhoff stress using the SAME criterion/return-map core
  as the small-strain path, exponential map back to ``b_e``.

Both small- and finite-strain problems reduce, after the elastic predictor,
to the identical algebraic return-map system in a (stress, elastic-strain)
pair -- ``(sigma, eps)`` at small strain, ``(tau, e_e)`` in Hencky space --
so ``associative_return_map`` is the single core both callers use.

Voigt convention: tensorial (not engineering) shear, canonical order
``[xx, yy, zz, xy, xz, yz]``, the canonical order across the anisotropic blocks.
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy.optimize import root

_REPO_ROOT = Path(__file__).resolve().parents[3]
_TICONSTIT_TEST_HELPERS = _REPO_ROOT / "libs" / "ticonstit" / "tests" / "_helpers"
if str(_TICONSTIT_TEST_HELPERS) not in sys.path:
    # see lesson L140
    sys.path.insert(0, str(_TICONSTIT_TEST_HELPERS))

from oracles import yld2004_reference

VOIGT_ORDER = ("xx", "yy", "zz", "xy", "xz", "yz")


# ---------------------------------------------------------------------------
# Tensor <-> Voigt helpers (tensorial shear convention).
# ---------------------------------------------------------------------------
def voigt_from_tensor(t: np.ndarray) -> np.ndarray:
    t = np.asarray(t, dtype=np.float64)
    return np.array([t[0, 0], t[1, 1], t[2, 2], t[0, 1], t[0, 2], t[1, 2]], dtype=np.float64)


def tensor_from_voigt(v: np.ndarray) -> np.ndarray:
    xx, yy, zz, xy, xz, yz = np.asarray(v, dtype=np.float64)
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]], dtype=np.float64)


def isotropic_stiffness_voigt(K: float, G: float) -> np.ndarray:
    """Tensorial-Voigt isotropic elasticity: ``sigma = lambda*tr(eps)*I + 2G*eps``."""
    lame = K - 2.0 * G / 3.0
    C = np.zeros((6, 6), dtype=np.float64)
    C[:3, :3] = lame
    C[np.arange(3), np.arange(3)] += 2.0 * G
    C[3:, 3:] = 2.0 * G * np.eye(3)
    return C


def power_law_hardening(sigma0: float, K: float, n: float, p0: float) -> Callable:
    """``R(p) = sigma0 + K * ((p + p0)**n - p0**n)`` -- textbook Swift/Ludwik form."""

    def resistance(p: float) -> float:
        return sigma0 + K * ((p + p0) ** n - p0**n)

    return resistance


# ---------------------------------------------------------------------------
# Equivalent-stress + associative-normal callables: q(sigma), n(sigma) = dq/dsigma.
# ---------------------------------------------------------------------------
def j2_equivalent_and_normal(sigma_voigt: np.ndarray) -> tuple[float, np.ndarray]:
    """Von Mises equivalent stress and flow normal (raw tensorial Voigt).

    ``q = sqrt(1.5 * dev:dev)``.  The tensor gradient (the quantity this
    module's Voigt convention represents throughout -- entry ``i>=3`` IS the
    tensor component ``sigma_xy`` etc., not a doubled engineering value) is
    the textbook ``N = 1.5*dev/q`` UNIFORMLY across all six entries; see
    ``test_independent_oracle_hill_reduces_to_j2_at_isotropic_limit``, which
    checks this against ``hill48_equivalent_and_normal`` component-by-component.
    """
    sigma_voigt = np.asarray(sigma_voigt, dtype=np.float64)
    mean = np.mean(sigma_voigt[:3])
    dev = sigma_voigt.copy()
    dev[:3] -= mean
    q_sq = 1.5 * (np.dot(dev[:3], dev[:3]) + 2.0 * np.dot(dev[3:], dev[3:]))
    if q_sq <= 0.0:
        return 0.0, np.zeros(6)
    q = np.sqrt(q_sq)
    return q, 1.5 * dev / q


def hill48_equivalent_and_normal(
    sigma_voigt: np.ndarray, F: float, G: float, H: float, L: float, M: float, N: float
) -> tuple[float, np.ndarray]:
    """Hill (1948) quadratic equivalent stress and its analytic tensor gradient.

    ``q^2 = F(yy-zz)^2 + G(zz-xx)^2 + H(xx-yy)^2 + 2L*yz^2 + 2M*xz^2 + 2N*xy^2``
    (standard Hill48 form; reduces exactly to von Mises at
    ``F=G=H=1/2, L=M=N=3/2``, verified by
    ``test_independent_oracle_hill_reduces_to_j2_at_isotropic_limit``).

    The TENSOR gradient (matching this module's convention that Voigt entry
    ``i>=3`` IS the tensor component, not a doubled engineering value) is
    ``dq^2/d(raw normal component) / (2q)`` for the xx/yy/zz entries but
    ``dq^2/d(raw shear component) / (4q)`` for the xy/xz/yz entries -- the
    RAW partial derivative of ``q^2`` w.r.t. a shear Voigt entry picks up an
    extra factor of 2 that the deviatoric normal entries do not (the
    off-diagonal tensor component is summed twice inside ``s:s`` but is a
    single independent Voigt coordinate), so converting that raw derivative
    to the tensor gradient needs an extra 1/2. Caught by a self-check
    against ``j2_equivalent_and_normal`` at the isotropic limit, which first
    disagreed on exactly the shear entries by this factor of 2 -- see
    ``test_independent_oracle_hill_reduces_to_j2_at_isotropic_limit``.
    """
    xx, yy, zz, xy, xz, yz = np.asarray(sigma_voigt, dtype=np.float64)
    q_sq = (
        F * (yy - zz) ** 2
        + G * (zz - xx) ** 2
        + H * (xx - yy) ** 2
        + 2.0 * L * yz**2
        + 2.0 * M * xz**2
        + 2.0 * N * xy**2
    )
    if q_sq <= 0.0:
        return 0.0, np.zeros(6)
    q = np.sqrt(q_sq)
    d_xx = 2.0 * G * (xx - zz) + 2.0 * H * (xx - yy)
    d_yy = 2.0 * F * (yy - zz) + 2.0 * H * (yy - xx)
    d_zz = 2.0 * G * (zz - xx) - 2.0 * F * (yy - zz)
    d_xy = 4.0 * N * xy
    d_xz = 4.0 * M * xz
    d_yz = 4.0 * L * yz
    normal = np.array(
        [
            d_xx / (2.0 * q),
            d_yy / (2.0 * q),
            d_zz / (2.0 * q),
            d_xy / (4.0 * q),
            d_xz / (4.0 * q),
            d_yz / (4.0 * q),
        ],
        dtype=np.float64,
    )
    return q, normal


def yld2004_equivalent_and_normal(sigma_voigt: np.ndarray) -> tuple[float, np.ndarray]:
    """Yld2004-18p equivalent stress/normal from the independent UMAT oracle.

    Uses the FIXED ``yld2004_reference.SOURCE_COEFFICIENTS`` (the transcribed
    UMAT card) -- callers must configure the SUT material with the matching
    18 coefficients (``yld2004_reference.SOURCE_COEFFICIENTS.flatten()``) and
    exponent (``yld2004_reference.EXPONENT``).
    """
    sigma_voigt = np.asarray(sigma_voigt, dtype=np.float64)
    q = yld2004_reference.equivalent_stress(sigma_voigt)
    if q <= 0.0:
        return 0.0, np.zeros(6)
    n = yld2004_reference.analytical_gradient(sigma_voigt)
    return q, n


# ---------------------------------------------------------------------------
# Generic associative backward-Euler return map (small strain AND, via the
# (tau, e_e) substitution in finite_strain_hencky_step, finite strain).
# ---------------------------------------------------------------------------
def associative_return_map(
    stress_trial_voigt: np.ndarray,
    peeq_n: float,
    C_voigt: np.ndarray,
    hardening_fn: Callable[[float], float],
    equivalent_and_normal_fn: Callable[[np.ndarray], tuple[float, np.ndarray]],
) -> tuple[np.ndarray, float, float]:
    """Solve the coupled implicit return map for an associative, convex,
    homogeneous-degree-1 equivalent-stress criterion.

    Unknowns ``(stress_new[6], dgamma)`` satisfy
        stress_new = stress_trial - dgamma * C @ n(stress_new)
        q(stress_new) = R(peeq_n + dgamma)
    solved by ``scipy.optimize.root`` (a general-purpose nonlinear solver --
    no return-map machinery of its own, so this is NOT the mechanism any
    ``ticonstit`` brick uses).

    Returns ``(stress_new, peeq_new, dgamma)``.
    """
    stress_trial_voigt = np.asarray(stress_trial_voigt, dtype=np.float64)
    q_trial, _n_trial = equivalent_and_normal_fn(stress_trial_voigt)
    if q_trial <= hardening_fn(peeq_n):
        return stress_trial_voigt.copy(), peeq_n, 0.0

    def residual(x: np.ndarray) -> np.ndarray:
        stress = x[:6]
        dgamma = x[6]
        q, n = equivalent_and_normal_fn(stress)
        r = np.empty(7, dtype=np.float64)
        r[:6] = stress - stress_trial_voigt + dgamma * (C_voigt @ n)
        r[6] = q - hardening_fn(peeq_n + dgamma)
        return r

    x0 = np.concatenate([stress_trial_voigt, [1.0e-6]])
    sol = root(residual, x0, method="hybr", tol=1.0e-13)
    if not sol.success:
        sol = root(residual, x0, method="lm", tol=1.0e-13)
    if not sol.success:
        raise RuntimeError(f"independent oracle return map failed to converge: {sol.message}")
    stress_new = sol.x[:6]
    dgamma = float(sol.x[6])
    if dgamma < -1.0e-9:
        raise RuntimeError(f"independent oracle produced a negative dgamma={dgamma}")
    dgamma = max(dgamma, 0.0)
    return stress_new, peeq_n + dgamma, dgamma


# ---------------------------------------------------------------------------
# Finite-strain (Hencky / log-strain) wrapper around the same return-map core.
# ---------------------------------------------------------------------------
def _spectral_log(a: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eigh(0.5 * (a + a.T))
    return sum(np.log(vals[k]) * np.outer(vecs[:, k], vecs[:, k]) for k in range(3))


def _spectral_exp(a: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eigh(0.5 * (a + a.T))
    return sum(np.exp(vals[k]) * np.outer(vecs[:, k], vecs[:, k]) for k in range(3))


def finite_strain_hencky_step(
    F: np.ndarray,
    F_t: np.ndarray,
    be_t: np.ndarray,
    ep_t: float,
    K: float,
    mu: float,
    hardening_fn: Callable[[float], float],
    equivalent_and_normal_fn: Callable[[np.ndarray], tuple[float, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, float]:
    """Independent multiplicative (Hencky) associative plasticity step.

    Elastic predictor: ``F_delta = F F_t^-1``, ``be_trial = F_delta be_t
    F_delta^T``, ``e_e_trial = 1/2 log(be_trial)`` (elastic Hencky strain).
    The Kirchhoff stress ``tau = C : e_e`` is work-conjugate to ``e_e``, so
    the return map is the SAME ``associative_return_map`` core used at small
    strain with ``(tau, e_e)`` standing in for ``(sigma, eps)``.  Returns
    ``(P, be_new, ep_new)`` with ``P`` the first Piola-Kirchhoff stress.
    """
    F = np.asarray(F, dtype=np.float64)
    F_t = np.asarray(F_t, dtype=np.float64)
    be_t = np.asarray(be_t, dtype=np.float64)

    f_delta = F @ np.linalg.inv(F_t)
    be_trial = f_delta @ be_t @ f_delta.T
    ee_trial = 0.5 * _spectral_log(be_trial)
    C_voigt = isotropic_stiffness_voigt(K, mu)
    tau_trial_voigt = C_voigt @ voigt_from_tensor(ee_trial)

    tau_new_voigt, ep_new, dgamma = associative_return_map(
        tau_trial_voigt, ep_t, C_voigt, hardening_fn, equivalent_and_normal_fn
    )
    _, n_new = equivalent_and_normal_fn(tau_new_voigt)
    ee_new_voigt = voigt_from_tensor(ee_trial) - dgamma * n_new
    lnbe_new = 2.0 * tensor_from_voigt(ee_new_voigt)
    be_new = _spectral_exp(lnbe_new)

    tau_new = tensor_from_voigt(tau_new_voigt)
    f_inv = np.linalg.inv(F)
    P = tau_new @ f_inv.T
    return P, be_new, ep_new


def cauchy_from_pk1(P: np.ndarray, F: np.ndarray) -> np.ndarray:
    """``sigma = P F^T / det(F)`` -- the standard PK1 -> Cauchy push-forward."""
    F = np.asarray(F, dtype=np.float64)
    return (P @ F.T) / np.linalg.det(F)
