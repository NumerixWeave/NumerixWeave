"""Authoritative GooseFFT finite-strain parity oracle (pure numpy, NO Taichi).

This module is a **verbatim** single-tensor transcription of GooseFFT
``finite-strain/hyper-elasticity.py`` lines 14-29 (tensor-algebra einsum
lambdas + I4/I4rt/I4s/II definitions) and lines 63-68 (``constitutive(F)``),
collapsed from the ``...xyz`` grid layout to a single 3x3 ``F`` so the formulas
read line-for-line against the upstream source.

It is the golden reference for ticonstit's St.-Venant-Kirchhoff model
(``StVenantKirchhoff`` in ``ticonstit.HyperElastic``).  The index convention
linking the two is::

    ticonstit  ∂P_ij/∂F_kl  ==  K4_goose[j, i, k, l]

i.e. ticonstit's PK1 tangent is GooseFFT's operator-form ``K4`` with the first
index PAIR swapped (P-indices transposed; F-indices in order).  This follows
from GooseFFT's operator ``K_dF = trans2(ddot42(K4, trans2(δF)))``: working it
through gives ``δP_ij = K4_jikl δF_kl``.  The oracle cross-check asserts this
mapping to 1e-10, including at the large shear ``F[0,1]=1.0``.
"""

import numpy as np


# ---------------------------------------------------------------------------
# GooseFFT tensor-algebra lambdas (hyper-elasticity.py:14-20), single-tensor.
# The upstream versions carry a trailing ``xyz`` grid axis on every operand;
# here ``F`` is a single 3x3 so the grid axes are dropped.  The contraction
# index pattern (which pair contracts, and in what order) is preserved exactly.
# ---------------------------------------------------------------------------
def trans2(A2):
    return np.einsum("ij->ji", A2)


def ddot42(A4, B2):
    # GooseFFT: C_ij = A_ijkl B_lk  (contracts the LAST pair, transposed).
    return np.einsum("ijkl,lk->ij", A4, B2)


def ddot44(A4, B4):
    return np.einsum("ijkl,lkmn->ijmn", A4, B4)


def dot22(A2, B2):
    return np.einsum("ij,jk->ik", A2, B2)


def dot24(A2, B4):
    return np.einsum("ij,jkmn->ikmn", A2, B4)


def dot42(A4, B2):
    return np.einsum("ijkl,lm->ijkm", A4, B2)


def dyad22(A2, B2):
    return np.einsum("ij,kl->ijkl", A2, B2)


def ddot22(A2, B2):
    # GooseFFT: c = A_ij B_ji  (full double contraction -> scalar).
    return np.einsum("ij,ji->", A2, B2)


def dyad11(a1, b1):
    # GooseFFT: (a (x) b)_ij = a_i b_j  -> 3x3.
    return np.einsum("i,j->ij", a1, b1)


# ---------------------------------------------------------------------------
# GooseFFT spectral helpers (elasto-plasticity.py:33-70), single-tensor.
# eig2/ln2/exp2/inv2 collapsed to a single 3x3 ``A``.  ``np.linalg.eig`` returns
# eigenvectors as COLUMNS (``vecs[:, k]``), exactly the GooseFFT convention.
# ---------------------------------------------------------------------------
def eig2(A2):
    # Eigen-decomposition of a single 3x3 (mirrors GooseFFT eig2, grid dropped).
    vals, vecs = np.linalg.eig(A2)
    return vals, vecs


def ln2(A2):
    # log of an SPD 3x3 via spectral sum:  Σ_k ln(λ_k) v_k ⊗ v_k.
    vals, vecs = eig2(A2)
    return sum(np.log(vals[k]) * dyad11(vecs[:, k], vecs[:, k]) for k in range(3))


def exp2(A2):
    # exp of a symmetric 3x3 via spectral sum:  Σ_k exp(λ_k) v_k ⊗ v_k.
    vals, vecs = eig2(A2)
    return sum(np.exp(vals[k]) * dyad11(vecs[:, k], vecs[:, k]) for k in range(3))


def inv2(A2):
    # Inverse of a single 3x3 (GooseFFT inv2 is the per-voxel closed form).
    return np.linalg.inv(A2)


# ---------------------------------------------------------------------------
# GooseFFT identity tensors (hyper-elasticity.py:23-29), single-tensor.
#   I4_ijkl   = δ_il δ_jk    I4rt_ijkl = δ_ik δ_jl
#   I4s       = (I4 + I4rt)/2     II = dyad22(I, I)
# ---------------------------------------------------------------------------
_i = np.eye(3)
_I4 = np.einsum("il,jk->ijkl", _i, _i)
_I4rt = np.einsum("ik,jl->ijkl", _i, _i)
_I4s = (_I4 + _I4rt) / 2.0
_II = dyad22(_i, _i)


def goose_stvk(F, K, mu):
    """Single-tensor GooseFFT St.-Venant-Kirchhoff ``constitutive(F)``.

    Verbatim transcription of ``hyper-elasticity.py:63-68`` (lines 64-67) with
    the grid collapsed to a single 3x3 deformation gradient.

    Parameters
    ----------
    F : (3, 3) ndarray
        Deformation gradient.
    K, mu : float
        Bulk and shear moduli.

    Returns
    -------
    P : (3, 3) ndarray
        First Piola-Kirchhoff stress, GooseFFT layout.
    K4 : (3, 3, 3, 3) ndarray
        Operator-form tangent.  ticonstit's ``∂P_ij/∂F_kl == K4[j, i, k, l]``.
    """
    F = np.asarray(F, dtype=float)
    C4 = K * _II + 2.0 * mu * (_I4s - 1.0 / 3.0 * _II)
    S = ddot42(C4, 0.5 * (dot22(trans2(F), F) - _i))
    P = dot22(F, S)
    K4 = dot24(S, _I4) + ddot44(ddot44(_I4rt, dot42(dot24(F, C4), trans2(F))), _I4rt)
    return P, K4


def _dln2_d2(A2):
    """Linearization of the log of an SPD 3x3:  ``d log(A) / dA`` as 3x3x3x3.

    Verbatim single-tensor transcription of GooseFFT ``constitutive``'s nested
    ``dln2_d2`` (elasto-plasticity.py:128-135).  The divided difference

        gc_mn = (ln λ_n − ln λ_m) / (λ_n − λ_m)        (m ≠ n)
        gc_mm = 1 / λ_m                                (coincident limit)

    uses the upstream EXACT-equality mask (``λ_n == λ_m → 1/λ_m``); the test
    inputs keep eigenvalue gaps comfortably > 1e-6·max(λ) so this never trips
    on near-but-not-equal eigenvalues (ticonstit's ``dlog_spd`` uses a relative
    threshold instead — the two agree to f64 on well-separated spectra).
    """
    vals, vecs = eig2(A2)
    K4 = np.zeros([3, 3, 3, 3])
    for m in range(3):
        for n in range(3):
            if vals[n] == vals[m]:
                gc = 1.0 / vals[m]
            else:
                gc = (np.log(vals[n]) - np.log(vals[m])) / (vals[n] - vals[m])
            vmn = dyad11(vecs[:, m], vecs[:, n])
            K4 = K4 + gc * dyad22(vmn, vmn)
    return K4


def goose_logstrain_j2(F, F_t, be_t, ep_t, K, mu, H, tauy0):
    """Single-tensor GooseFFT log-strain (Hencky) J2 ``constitutive``.

    Verbatim transcription of ``finite-strain/elasto-plasticity.py:125-171``
    (the ``constitutive(F, F_t, be_t, ep_t)`` body and its nested ``dln2_d2``),
    collapsed from the ``...xyz`` grid layout to a single 3x3 deformation
    gradient so the formulas read line-for-line against upstream.

    Stateless: a pure function of ``(F, F_t, be_t, ep_t)`` and the material
    parameters; the caller owns the per-voxel ``be``/``ep`` history.

    Parameters
    ----------
    F, F_t : (3, 3) ndarray
        Current and previous deformation gradients.
    be_t : (3, 3) ndarray
        Previous elastic Finger tensor (SPD; ``I`` at the undeformed state).
    ep_t : float
        Previous accumulated equivalent plastic strain.
    K, mu, H, tauy0 : float
        Bulk modulus, shear modulus, hardening modulus, initial yield stress.

    Returns
    -------
    P : (3, 3) ndarray
        First Piola-Kirchhoff stress, GooseFFT layout.
    K4 : (3, 3, 3, 3) ndarray
        Operator-form consistent tangent.  ticonstit's
        ``∂P_ij/∂F_kl == K4[j, i, k, l]`` (same first-pair swap as ``goose_stvk``).
    be : (3, 3) ndarray
        Updated elastic Finger tensor.
    ep : float
        Updated accumulated equivalent plastic strain.
    """
    F = np.asarray(F, dtype=float)
    F_t = np.asarray(F_t, dtype=float)
    be_t = np.asarray(be_t, dtype=float)
    ep_t = float(ep_t)

    # elastic stiffness tensor (elasto-plasticity.py:138)
    C4e = K * _II + 2.0 * mu * (_I4s - 1.0 / 3.0 * _II)

    # trial state (elasto-plasticity.py:141-150)
    Fdelta = dot22(F, inv2(F_t))
    be_s = dot22(Fdelta, dot22(be_t, trans2(Fdelta)))
    lnbe_s = ln2(be_s)
    tau_s = ddot42(C4e, lnbe_s) / 2.0
    taum_s = ddot22(tau_s, _i) / 3.0
    taud_s = tau_s - taum_s * _i
    taueq_s = np.sqrt(3.0 / 2.0 * ddot22(taud_s, taud_s))
    # N_s is 0/0 when taueq_s == 0 (below yield, incl. F == I): upstream relies
    # on np.seterr(divide='ignore') + the phi_s<=0 elastic branch so dgamma*N_s
    # vanishes.  Guard here so no NaN leaks into tau/lnbe/the tangent.
    N_s = np.zeros((3, 3)) if taueq_s == 0.0 else 3.0 / 2.0 * taud_s / taueq_s
    phi_s = taueq_s - (tauy0 + H * ep_t)
    phi_s = 0.5 * (phi_s + np.abs(phi_s))  # Macaulay <phi_s>

    # return map (elasto-plasticity.py:153-158)
    dgamma = phi_s / (H + 3.0 * mu)
    ep = ep_t + dgamma
    tau = tau_s - 2.0 * dgamma * N_s * mu
    lnbe = lnbe_s - 2.0 * dgamma * N_s
    be = exp2(lnbe)
    P = dot22(tau, trans2(inv2(F)))

    # consistent tangent operator (elasto-plasticity.py:161-169)
    # a0 = dgamma*mu/taueq_s is also 0/0 below yield; it only multiplies terms
    # that are discarded by the phi_s<=0 elastic branch, but guard it anyway so
    # C4ep stays finite.
    a0 = 0.0 if taueq_s == 0.0 else dgamma * mu / taueq_s
    a1 = mu / (H + 3.0 * mu)
    C4ep = (
        ((K - 2.0 / 3.0 * mu) / 2.0 + a0 * mu) * _II
        + (1.0 - 3.0 * a0) * mu * _I4s
        + 2.0 * mu * (a0 - a1) * dyad22(N_s, N_s)
    )
    dlnbe4_s = _dln2_d2(be_s)
    dbe4_s = 2.0 * dot42(_I4s, be_s)
    K4 = (C4e / 2.0) if phi_s <= 0.0 else C4ep
    K4 = ddot44(K4, ddot44(dlnbe4_s, dbe4_s))
    K4 = dot42(-_I4rt, tau) + K4
    Finv = inv2(F)
    K4 = dot42(dot24(Finv, K4), trans2(Finv))

    return P, K4, be, ep
