"""Smeared mixed-mode cohesive phase field inside the composite boxel (physics only).

At frozen damage the interface is a secant stiffness, so the jump condenses in
closed form: ``C_box = C_L - eta X J^-1 X^T``, ``J = K_Gamma + eta A_L``. Also the
penalty stiffness, mixed-mode drive helpers (``B``, ``f_t``, ``G_c``, ``a1``), the
mode-mix history rule and a 1-D mode-I host oracle. Boxel selection, load steps and
PF assembly belong to tifft (``INV-IMP-4``).
"""

# No ``from __future__ import annotations``: ``@ti.func`` helpers feed ``ti.template()`` kernels.

from dataclasses import dataclass

import numpy as np
import taichi as ti

from .Cohesive import bk_fracture_energy, quadratic_onset_inverse_square
from .CompositeBoxel import (
    LinearLaminateOperators,
    LinearLaminateOperatorsBatch,
    _pattern2_batch,
)
from .PFF.UniPF_Frac import domega_host, omega_host
from .utils.elastic_tensor import tensor4_to_voigt_pattern2

__all__ = [
    "A1_LATCH_LIVE",
    "A1_LATCH_MODES",
    "A1_LATCH_MONOTONE",
    "CohesiveBoxelResult",
    "SnapbackFence",
    "a1_latch_mode_code",
    "cohesive_a1",
    "cohesive_boxel_jump",
    "cohesive_boxel_jump_ti",
    "cohesive_boxel_response",
    "cohesive_penalty_stiffness",
    "cohesive_penalty_stiffness_batch",
    "condense_cohesive_boxel",
    "condense_cohesive_boxel_batch",
    "decide_contact_and_jump",
    "decide_contact_and_jump_ti",
    "effective_penalty_stiffness",
    "gc_scale",
    "interface_energy_split_ti",
    "interface_residual_stiffness",
    "interface_secant_stiffness",
    "interface_traction_split",
    "interface_traction_split_ti",
    "latched_cohesive_a1",
    "mixed_mode_fracture_energy",
    "mixed_mode_strength",
    "mode_i_traction_separation",
    "mode_mix_energy_from_split",
    "mode_mix_from_split",
    "nucleation_drive",
    "snapback_fence",
    "snapback_margin",
    "update_mode_mix_history",
    "update_mode_mix_history_host",
]

#: Mode-mix division guard, representable in f32 on GPU backends.
_MIX_EPS = 1e-30


def _tangential_mean_stiffness(A_L: np.ndarray, n: np.ndarray) -> np.ndarray:
    """``½ tr[(I - n n^T) A_L (I - n n^T)]`` per boxel (broadcasts over a batch)."""
    P_t = np.eye(3, dtype=np.float64) - np.einsum("...i,...j->...ij", n, n)
    PAP = np.einsum("...ij,...jk,...kl->...il", P_t, A_L, P_t)
    return 0.5 * np.einsum("...ii->...", PAP)


def _require_unit_normal(normal_unit: np.ndarray) -> np.ndarray:
    """Check that ``n`` is a unit normal (the helpers below take it on trust)."""
    n = np.asarray(normal_unit, dtype=np.float64)
    if n.shape[-1] != 3 or not np.all(np.isfinite(n)):
        raise ValueError(f"normal_unit must be a finite 3-vector (or (N, 3)); got shape {n.shape}")
    norms = np.linalg.norm(n, axis=-1)
    if np.any(np.abs(norms - 1.0) > 1e-10):
        raise ValueError(
            "normal_unit must be a unit vector (|n| - 1 within 1e-10); a non-unit "
            "normal makes I - n n^T a non-projector and scales E_n,eff by |n|^2. "
            "Use LinearLaminateOperators.normal."
        )
    return n


def _require_spd_acoustic(A_L: np.ndarray) -> None:
    """Require ``A_L`` SPD: one negative eigenvalue makes ``J`` indefinite while projections stay positive."""
    A = np.asarray(A_L, dtype=np.float64)
    if not np.all(np.isfinite(A)):
        raise ValueError("acoustic_eff must be finite")
    if not np.allclose(
        A, np.swapaxes(A, -1, -2), rtol=0.0, atol=1e-10 * max(1.0, float(np.abs(A).max()))
    ):
        raise ValueError("acoustic_eff must be symmetric")
    eig_min = np.linalg.eigvalsh(A)[..., 0]
    if np.any(eig_min <= 0.0):
        raise ValueError(
            f"acoustic_eff is not positive definite (min eigenvalue {float(np.min(eig_min))!r})"
        )


def cohesive_penalty_stiffness(
    acoustic_eff: np.ndarray, normal_unit: np.ndarray, eta_Gamma: float, beta: float
) -> tuple[float, float]:
    """``(K_n, K_s) = beta * eta_Gamma * (n.A_L.n, 1/2 tr[P_t A_L P_t])``.

    ``beta`` is the single dimensionless penalty knob: the interface adds ``1/beta``
    of the bulk traction compliance ``(eta_Gamma A_L)^-1`` for any cut obliquity.
    Requires ``A_L`` SPD and ``n`` unit.
    """
    A_L = np.asarray(acoustic_eff, dtype=np.float64)
    n = _require_unit_normal(normal_unit)
    _require_spd_acoustic(A_L)
    beta = float(beta)
    eta = float(eta_Gamma)
    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError(f"beta must be finite and > 0; got {beta!r}")
    if not np.isfinite(eta) or eta <= 0.0:
        raise ValueError(f"eta_Gamma must be finite and > 0; got {eta!r}")
    E_n = float(n @ A_L @ n)
    G_s = float(_tangential_mean_stiffness(A_L, n))
    return beta * eta * E_n, beta * eta * G_s


def cohesive_penalty_stiffness_batch(
    acoustic_eff: np.ndarray, normal_unit: np.ndarray, eta_Gamma: np.ndarray, beta: float
) -> tuple[np.ndarray, np.ndarray]:
    """Batched :func:`cohesive_penalty_stiffness` over ``(N, 3, 3)``, ``(N, 3)``, ``(N,)``."""
    A_L = np.asarray(acoustic_eff, dtype=np.float64)
    eta = np.asarray(eta_Gamma, dtype=np.float64).reshape(-1)
    n = np.asarray(normal_unit, dtype=np.float64)
    beta = float(beta)
    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError(f"beta must be finite and > 0; got {beta!r}")
    if A_L.shape != (eta.shape[0], 3, 3) or n.shape != (eta.shape[0], 3):
        raise ValueError(
            f"shape mismatch: acoustic_eff {A_L.shape}, normal {n.shape}, eta_Gamma {eta.shape}"
        )
    if eta.size == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    n = _require_unit_normal(n)
    _require_spd_acoustic(A_L)
    if not np.all(np.isfinite(eta)) or np.any(eta <= 0.0):
        raise ValueError("eta_Gamma must be finite and > 0 for every boxel")
    E_n = np.einsum("bi,bij,bj->b", n, A_L, n)
    G_s = _tangential_mean_stiffness(A_L, n)
    return beta * eta * E_n, beta * eta * G_s


def snapback_margin(
    acoustic_eff: np.ndarray,
    normal_unit: np.ndarray,
    eta_Gamma: np.ndarray | float,
    G_c: float,
    sigma_n: float,
) -> np.ndarray:
    """``eta_Gamma E_n,eff / (sigma_n^2 / (2 G_c))`` per boxel; below 1 means snap-back.

    Under strain control the interface is in series with the bulk traction stiffness;
    the softening branch is single-valued only while that exceeds ``sigma_n^2/(2 G_c)``.
    """
    A_L = np.asarray(acoustic_eff, dtype=np.float64)
    n = np.asarray(normal_unit, dtype=np.float64)
    eta = np.asarray(eta_Gamma, dtype=np.float64)
    E_n = np.einsum("...i,...ij,...j->...", n, A_L, n)
    return eta * E_n * 2.0 * float(G_c) / (float(sigma_n) ** 2)


@dataclass(frozen=True)
class SnapbackFence:
    """Two-mode strain-control fence and admissible limits (scalar or per-boxel arrays).

    ``beta`` cancels when the penalty is calibrated from the same laminate stiffness.
    """

    margin_mode_i: np.ndarray
    margin_mode_ii: np.ndarray
    strength_max_mode_i: np.ndarray
    strength_max_mode_ii: np.ndarray
    toughness_min_mode_i: np.ndarray
    toughness_min_mode_ii: np.ndarray
    series_modulus_mode_i: np.ndarray
    series_modulus_mode_ii: np.ndarray


def snapback_fence(
    acoustic_eff: np.ndarray,
    normal_unit: np.ndarray,
    eta_Gamma: np.ndarray | float,
    G_Ic: float,
    sigma_n: float,
    G_IIc: float | None = None,
    sigma_s: float | None = None,
) -> SnapbackFence:
    """Return the mode-I/mode-II fence from the condensed-laminate acoustic tensor ``A_L``.

    Margins: ``2 eta E_n G_Ic / sigma_n**2`` and ``2 eta G_s G_IIc / sigma_s**2`` with
    ``E_n = n.A_L.n``, ``G_s = 1/2 tr(P_t A_L P_t)``.
    """
    A_L = np.asarray(acoustic_eff, dtype=np.float64)
    n = np.asarray(normal_unit, dtype=np.float64)
    eta = np.asarray(eta_Gamma, dtype=np.float64)
    n = _require_unit_normal(n)
    _require_spd_acoustic(A_L)
    if not np.all(np.isfinite(eta)) or np.any(eta <= 0.0):
        raise ValueError("eta_Gamma must be finite and > 0 for every boxel")
    G_i = float(G_Ic)
    G_ii = G_i if G_IIc is None else float(G_IIc)
    sig_i = float(sigma_n)
    sig_ii = sig_i if sigma_s is None else float(sigma_s)
    for name, value in (
        ("G_Ic", G_i),
        ("G_IIc", G_ii),
        ("sigma_n", sig_i),
        ("sigma_s", sig_ii),
    ):
        if not np.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and > 0; got {value!r}")
    E_n = np.einsum("...i,...ij,...j->...", n, A_L, n)
    G_s = _tangential_mean_stiffness(A_L, n)
    eta_E = eta * E_n
    eta_G = eta * G_s
    return SnapbackFence(
        margin_mode_i=2.0 * eta_E * G_i / sig_i**2,
        margin_mode_ii=2.0 * eta_G * G_ii / sig_ii**2,
        strength_max_mode_i=np.sqrt(2.0 * eta_E * G_i),
        strength_max_mode_ii=np.sqrt(2.0 * eta_G * G_ii),
        toughness_min_mode_i=sig_i**2 / (2.0 * eta_E),
        toughness_min_mode_ii=sig_ii**2 / (2.0 * eta_G),
        series_modulus_mode_i=np.asarray(E_n),
        series_modulus_mode_ii=np.asarray(G_s),
    )


def interface_residual_stiffness(kappa: float, beta: float) -> float:
    """``kappa_Gamma = kappa / beta``: residual measured against the bulk traction stiffness.

    This keeps the parked energy fraction beta-independent; ``kappa`` of ``K_n`` would not.
    """
    kappa = float(kappa)
    beta = float(beta)
    if not (0.0 <= kappa < 1.0):
        raise ValueError(f"kappa must lie in [0, 1); got {kappa!r}")
    if not np.isfinite(beta) or beta <= 0.0:
        raise ValueError(f"beta must be finite and > 0; got {beta!r}")
    return kappa / beta


def interface_secant_stiffness(
    normal_unit: np.ndarray, K_n: float, K_s: float, w: float, contact: bool
) -> np.ndarray:
    """``K_Gamma = K_n* n n^T + K_s w (I - n n^T)``; ``K_n* = K_n`` in contact, ``K_n w`` open."""
    n = _require_unit_normal(normal_unit)
    nn = np.outer(n, n)
    K_n_star = float(K_n) if contact else float(K_n) * float(w)
    return K_n_star * nn + float(K_s) * float(w) * (np.eye(3) - nn)


@dataclass(frozen=True)
class CohesiveBoxelResult:
    """Closed-form condensed boxel at frozen interface damage.

    ``delta = jump_operator : eps``, ``t_Gamma = traction_operator : eps``; ``J`` is
    ``None`` on the perfect-bond path, which returns ``C_eff`` bit-identically.
    """

    C_box_tensor: np.ndarray  # [3, 3, 3, 3]
    C_box_pattern2: np.ndarray  # [6, 6]
    J: np.ndarray | None  # [3, 3]
    jump_operator: np.ndarray  # [3, 3, 3]
    traction_operator: np.ndarray  # [3, 3, 3]


def _validate_K_Gamma(K_Gamma: np.ndarray) -> np.ndarray:
    """Symmetric, finite, PSD ``(3, 3)`` or ``(N, 3, 3)``; returns the symmetrized copy."""
    K = np.asarray(K_Gamma, dtype=np.float64)
    if K.shape[-2:] != (3, 3):
        raise ValueError(f"K_Gamma must have shape (3, 3) or (N, 3, 3), got {K.shape}")
    if not np.all(np.isfinite(K)):
        raise ValueError("K_Gamma must be finite")
    K_T = np.swapaxes(K, -1, -2)
    scale = np.maximum(1.0, np.abs(K).max(axis=(-1, -2), keepdims=True))
    asym = np.abs(K - K_T).max(axis=(-1, -2)) / scale[..., 0, 0]
    if np.any(asym > 1e-10):
        where = "" if asym.ndim == 0 else f" (first offending boxel {int(np.argmax(asym > 1e-10))})"
        raise ValueError(f"K_Gamma must be symmetric{where}")
    K_sym = 0.5 * (K + K_T)
    eig_min = np.linalg.eigvalsh(K_sym)[..., 0]
    if np.any(eig_min < -1e-10 * scale[..., 0, 0]):
        raise ValueError(
            f"K_Gamma must be positive semi-definite (min eigenvalue {float(np.min(eig_min))!r})"
        )
    return K_sym


def _solve_J(J: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Solve with SPD ``J`` by Cholesky, which fails exactly when ``J`` is not SPD.

    A conditioning check alone would accept a negative-definite ``J`` and a wrong jump.
    """
    if not np.all(np.isfinite(J)):
        raise ValueError("J must be finite")
    try:
        L = np.linalg.cholesky(J)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "J = K_Gamma + eta A_L is not symmetric positive definite; K_Gamma must "
            "be PSD and A_L SPD"
        ) from exc
    y = np.linalg.solve(L, rhs)
    return np.linalg.solve(np.swapaxes(L, -1, -2), y)


def condense_cohesive_boxel(
    ops: LinearLaminateOperators,
    *,
    eta_Gamma: float,
    K_Gamma: np.ndarray | None = None,
) -> CohesiveBoxelResult:
    """``C_box = C_L - eta_Gamma (C_L D_n) J^-1 H``, ``J = K_Gamma + eta_Gamma A_L``.

    ``K_Gamma=None`` is perfect bond: ``J`` is never formed and ``C_box`` is ``C_eff``.
    """
    eta = float(eta_Gamma)
    if not np.isfinite(eta) or eta <= 0.0:
        raise ValueError(f"eta_Gamma must be finite and > 0; got {eta!r}")
    C_L = np.asarray(ops.C_eff_tensor, dtype=np.float64)
    H = np.asarray(ops.H, dtype=np.float64)
    if K_Gamma is None:
        # Perfect bond is the K_Gamma -> inf limit: zero jump, traction H:eps.
        return CohesiveBoxelResult(
            C_box_tensor=C_L.copy(),
            C_box_pattern2=np.asarray(ops.C_eff_pattern2, dtype=np.float64).copy(),
            J=None,
            jump_operator=np.zeros((3, 3, 3), dtype=np.float64),
            traction_operator=H.copy(),
        )
    K = _validate_K_Gamma(K_Gamma)
    A_L = np.asarray(ops.acoustic_eff, dtype=np.float64)
    _require_spd_acoustic(A_L)
    J = K + eta * A_L
    # X_{ij,m} = (C_L)_{ijml} n_l
    X = np.einsum("ijml,l->ijm", C_L, ops.normal)
    jump = _solve_J(J, H.reshape(3, 9)).reshape(3, 3, 3)
    correction = eta * np.einsum("ijm,mkl->ijkl", X, jump)
    C_box = C_L - correction
    return CohesiveBoxelResult(
        C_box_tensor=C_box,
        C_box_pattern2=tensor4_to_voigt_pattern2(C_box),
        J=J,
        jump_operator=jump,
        traction_operator=np.einsum("im,mkl->ikl", K, jump),
    )


def cohesive_boxel_response(
    ops: LinearLaminateOperators,
    *,
    eta_Gamma: float,
    K_Gamma: np.ndarray,
    strain: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(sigma_bar, delta, t_Gamma)`` at one strain, in device-kernel operation order."""
    eps = np.asarray(strain, dtype=np.float64)
    eps = 0.5 * (eps + eps.T)
    eta = float(eta_Gamma)
    C_L = np.asarray(ops.C_eff_tensor, dtype=np.float64)
    n = np.asarray(ops.normal, dtype=np.float64)
    K = _validate_K_Gamma(K_Gamma)
    A_L = np.asarray(ops.acoustic_eff, dtype=np.float64)
    _require_spd_acoustic(A_L)
    sig_L = np.einsum("ijkl,kl->ij", C_L, eps)
    t_L = sig_L @ n
    J = K + eta * A_L
    delta = _solve_J(J, t_L)
    ds = 0.5 * (np.outer(delta, n) + np.outer(n, delta))
    sigma = sig_L - eta * np.einsum("ijkl,kl->ij", C_L, ds)
    return sigma, delta, K @ delta


def condense_cohesive_boxel_batch(
    ops: LinearLaminateOperatorsBatch,
    *,
    eta_Gamma: np.ndarray,
    K_Gamma: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Batched :func:`condense_cohesive_boxel` (always the finite-``K_Gamma`` route)."""
    eta = np.asarray(eta_Gamma, dtype=np.float64).reshape(-1)
    K_raw = np.asarray(K_Gamma, dtype=np.float64)
    C_L = np.asarray(ops.C_eff_tensor, dtype=np.float64)
    n_vox = int(eta.shape[0])
    if K_raw.shape != (n_vox, 3, 3) or C_L.shape[0] != n_vox:
        raise ValueError(
            f"shape mismatch: K_Gamma {K_raw.shape}, C_eff {C_L.shape}, eta_Gamma {eta.shape}"
        )
    if n_vox == 0:
        empty = np.empty((0, 3, 3, 3, 3), dtype=np.float64)
        return empty, np.empty((0, 6, 6), dtype=np.float64), np.empty((0, 3, 3), dtype=np.float64)
    if not np.all(np.isfinite(eta)) or np.any(eta <= 0.0):
        raise ValueError("eta_Gamma must be finite and > 0 for every boxel")
    K = _validate_K_Gamma(K_raw)
    A_L = np.asarray(ops.acoustic_eff, dtype=np.float64)
    _require_spd_acoustic(A_L)
    J = K + eta[:, None, None] * A_L
    X = np.einsum("bijml,bl->bijm", C_L, ops.normal)
    jump = _solve_J(J, np.asarray(ops.H).reshape(n_vox, 3, 9)).reshape(n_vox, 3, 3, 3)
    C_box = C_L - eta[:, None, None, None, None] * np.einsum("bijm,bmkl->bijkl", X, jump)
    return C_box, _pattern2_batch(C_box), J


def cohesive_boxel_jump(
    normal_unit: np.ndarray,
    acoustic_eff: np.ndarray,
    eta_Gamma: float,
    K_n: float,
    K_s: float,
    w: float,
    contact: bool,
    t_L: np.ndarray,
) -> np.ndarray:
    """Host twin of :func:`cohesive_boxel_jump_ti`: ``delta = J^-1 t_L``."""
    K = interface_secant_stiffness(normal_unit, K_n, K_s, w, contact)
    J = K + float(eta_Gamma) * np.asarray(acoustic_eff, dtype=np.float64)
    return _solve_J(J, np.asarray(t_L, dtype=np.float64))


@ti.func
def identity_like_normal_ti(n):
    """Identity in the precision of the finite, unit input normal."""
    result = n.outer_product(n) * 0.0
    for i in ti.static(range(3)):
        result[i, i] = 1.0
    return result


@ti.func
def cohesive_boxel_jump_ti(n, A_L, eta, K_n, K_s, w, contact, t_L):
    """``delta = (K_Gamma + eta A_L)^-1 t_L`` at frozen damage and contact (adjugate inverse).

    ``t_L = n.(C_L:eps)`` is the perfect-bond traction; ``contact`` is an ``i32`` flag.
    Precondition, validated on the host only: ``A_L`` SPD, ``eta, K_n, K_s, w > 0``.
    An indefinite ``J`` yields a finite, wrong jump with no NaN.
    """
    nn = n.outer_product(n)
    K_n_star = K_n * w
    if contact != 0:
        K_n_star = K_n
    J = K_n_star * nn + (K_s * w) * (identity_like_normal_ti(n) - nn) + eta * A_L
    return J.inverse() @ t_L


@ti.func
def decide_contact_and_jump_ti(n, A_L, eta, K_n, K_s, w, t_L):
    """Contact switch: ``(contact, delta)`` from an open-state trial.

    The open state is always solved first, so release is symmetric; only a negative
    open normal opening selects contact and re-solves with undegraded ``K_n``.
    """
    delta = cohesive_boxel_jump_ti(n, A_L, eta, K_n, K_s, w, 0, t_L)
    contact = 0
    if delta.dot(n) < 0.0:
        contact = 1
        delta = cohesive_boxel_jump_ti(n, A_L, eta, K_n, K_s, w, 1, t_L)
    return contact, delta


def decide_contact_and_jump(
    normal_unit: np.ndarray,
    acoustic_eff: np.ndarray,
    eta_Gamma: float,
    K_n: float,
    K_s: float,
    w: float,
    t_L: np.ndarray,
) -> tuple[int, np.ndarray]:
    """Host twin of :func:`decide_contact_and_jump_ti`."""
    delta = cohesive_boxel_jump(normal_unit, acoustic_eff, eta_Gamma, K_n, K_s, w, False, t_L)
    if float(delta @ np.asarray(normal_unit, dtype=np.float64)) < 0.0:
        return 1, cohesive_boxel_jump(normal_unit, acoustic_eff, eta_Gamma, K_n, K_s, w, True, t_L)
    return 0, delta


@ti.func
def acoustic_tensor_from_apply_C_ti(apply_C: ti.template(), n):
    """``A_L[p, r] = n_q C_pqrs n_s`` on the device from any ``apply_C`` (three calls)."""
    A = n.outer_product(n) * 0.0
    for r in ti.static(range(3)):
        e_r = n * 0.0
        e_r[r] = 1.0
        col = apply_C(e_r.outer_product(n)) @ n
        for p in ti.static(range(3)):
            A[p, r] = col[p]
    return A


@ti.func
def cohesive_penalty_stiffness_ti(A_L, n, eta, beta):
    """Device twin of :func:`cohesive_penalty_stiffness`; ``n`` must be unit."""
    nn = n.outer_product(n)
    P = identity_like_normal_ti(n) - nn
    E_n = n.dot(A_L @ n)
    G_s = 0.5 * (P @ A_L @ P).trace()
    return beta * eta * E_n, beta * eta * G_s


@ti.func
def interface_energy_split_ti(delta, n, K_n, K_s):
    """``(psi_n, psi_s) = (1/2 K_n <delta_n>_+^2, 1/2 K_s |delta_t|^2)``, undegraded."""
    d_n = delta.dot(n)
    d_t = delta - d_n * n
    d_n_pos = ti.max(d_n, 0.0)
    return 0.5 * K_n * d_n_pos * d_n_pos, 0.5 * K_s * d_t.dot(d_t)


@ti.func
def interface_traction_split_ti(delta, n, K_n, K_s, w, contact):
    """``(<t_n>_+, |t_s|, psi0)`` from the condensed jump; the drive is ``H = eta psi0``.

    ``contact`` must be the state decided for this jump: a stale ``contact = 1`` with
    ``delta_n > 0`` reports the undegraded normal traction and biases ``B`` to mode I.
    """
    d_n = delta.dot(n)
    d_t = delta - d_n * n
    d_s = d_t.norm()
    d_n_pos = ti.max(d_n, 0.0)
    K_n_star = K_n * w
    if contact != 0:
        K_n_star = K_n
    t_n_pos = ti.max(K_n_star * d_n, 0.0)
    t_s = K_s * w * d_s
    psi0 = 0.5 * (K_n * d_n_pos * d_n_pos + K_s * d_s * d_s)
    return t_n_pos, t_s, psi0


def interface_traction_split(
    delta: np.ndarray, normal_unit: np.ndarray, K_n: float, K_s: float, w: float, contact: bool
) -> tuple[float, float, float]:
    """Host twin of :func:`interface_traction_split_ti`."""
    delta = np.asarray(delta, dtype=np.float64)
    n = np.asarray(normal_unit, dtype=np.float64)
    d_n = float(delta @ n)
    d_t = delta - d_n * n
    d_s = float(np.linalg.norm(d_t))
    d_n_pos = max(d_n, 0.0)
    K_n_star = float(K_n) if contact else float(K_n) * float(w)
    t_n_pos = max(K_n_star * d_n, 0.0)
    t_s = float(K_s) * float(w) * d_s
    psi0 = 0.5 * (float(K_n) * d_n_pos * d_n_pos + float(K_s) * d_s * d_s)
    return t_n_pos, t_s, psi0


@ti.pyfunc
def mode_mix_from_split(t_n_pos, t_s):
    """Traction mixity ``B = t_s^2 / (<t_n>_+^2 + t_s^2)``; ``0`` when both vanish."""
    return (t_s * t_s) / (t_n_pos * t_n_pos + t_s * t_s + _MIX_EPS)


@ti.pyfunc
def mode_mix_energy_from_split(psi_n, psi_s):
    """Energy mixity ``B_e = psi_s / (psi_n + psi_s)``; ``0`` when both vanish.

    Differs from the traction mixity whenever ``K_n != K_s``; ``G_c`` currently uses
    the traction mixity.
    """
    return psi_s / (psi_n + psi_s + _MIX_EPS)


@ti.pyfunc
def mixed_mode_strength(B, sigma_n, sigma_s):
    """``f_t(B) = [(1-B)/sigma_n^2 + B/sigma_s^2]^-1/2`` (quadratic-stress initiation)."""
    return ti.sqrt(1.0 / (quadratic_onset_inverse_square(B, sigma_n, sigma_s) + _MIX_EPS))


@ti.pyfunc
def mixed_mode_fracture_energy(B, G_Ic, G_IIc, bk_eta):
    """``G_c(B)``: Benzeggagh-Kenane, as in ``Cohesive.py``."""
    return bk_fracture_energy(B, G_Ic, G_IIc, bk_eta)


@ti.pyfunc
def effective_penalty_stiffness(B, K_n, K_s):
    """``K_eff(B) = [(1-B)/K_n + B/K_s]^-1``."""
    return 1.0 / ((1.0 - B) / K_n + B / K_s)


@ti.pyfunc
def cohesive_a1(K_eff, G_c, f_t):
    """``a1 = 4 K_eff G_c / f_t^2``: Wu's coefficient with interface stiffness for ``E/(pi ell)``."""
    return 4.0 * K_eff * G_c / (f_t * f_t)


#: ``latched_cohesive_a1`` modes; integers because kernels cannot compare Python objects.
A1_LATCH_LIVE = 0
A1_LATCH_MONOTONE = 1

A1_LATCH_MODES = {"live": A1_LATCH_LIVE, "monotone": A1_LATCH_MONOTONE}


def a1_latch_mode_code(name) -> int:
    """Map ``'live'``/``'monotone'`` (or a resolved code) to the integer mode; fails closed."""
    if isinstance(name, bool):
        raise ValueError(f"unknown a1 latch mode {name!r}; expected 'live' or 'monotone'")
    if isinstance(name, int):
        if name in (A1_LATCH_LIVE, A1_LATCH_MONOTONE):
            return int(name)
        raise ValueError(f"unknown a1 latch mode code {name!r}; expected 0 (live) or 1 (monotone)")
    try:
        return A1_LATCH_MODES[str(name)]
    except KeyError:
        raise ValueError(
            f"unknown a1 latch mode {name!r}; expected one of {sorted(A1_LATCH_MODES)}"
        ) from None


@ti.pyfunc
def latched_cohesive_a1(a1_prev, a1_locked, a1_candidate, mode: int = A1_LATCH_LIVE):
    """Activation-aware update of the Wu coefficient ``a1``; ``a1_locked`` is the 0/1 latch.

    Before initiation ``a1`` is the mixed-mode initiation surface; after initiation
    (``H_env > 0``) or a physical seed it may only grow, since a falling ``a1`` would
    re-stiffen an existing crack at fixed ``phi``.
    ``A1_LATCH_LIVE`` (default): un-initiated ``a1`` tracks ``a1*(B)`` up and down.
    ``A1_LATCH_MONOTONE``: running max applies un-initiated too. This is a different
    constitutive model, not a solver knob: it lowers the pure-shear onset of a virgin
    plane from ``sigma_s`` to ``sigma_n sqrt(K_s/K_n)``, while ``H_env`` stays 0.
    ``a1_prev`` must be the accepted-substep anchor, never a previous stagger's value.
    """
    out = ti.max(a1_prev, a1_candidate)
    if mode == A1_LATCH_LIVE:
        if a1_locked == 0:
            out = a1_candidate
    return out


@ti.pyfunc
def gc_scale(eta_Gamma, ell, c_alpha, G_c, G_Ic):
    """``rho = Gc_pf / G_Ic = c_alpha ell eta_Gamma G_c(B) / G_Ic``."""
    return c_alpha * ell * eta_Gamma * G_c / G_Ic


@ti.pyfunc
def nucleation_drive(eta_Gamma, K_eff, f_t):
    """``H_th = eta_Gamma f_t^2 / (2 K_eff)``: the drive at initiation."""
    return eta_Gamma * f_t * f_t / (2.0 * K_eff)


@ti.pyfunc
def update_mode_mix_history(B_hist, H_env, B_live, H_live, H_th_live):
    """Irreversible mode-mix history, one call per stagger iteration.

    ``(B_hist, H_env)`` is the previous stagger's trial pair; commit/rollback are the
    caller's. ``H_env == 0`` means not initiated: ``B`` tracks the live ratio until
    ``H_live >= H_th(B_live)`` locks the envelope. Afterwards ``B`` only rises on the
    loading envelope ``H_live > H_env``. Requires ``H_th_live > 0``; scalar-only.
    Returns ``(B_hist_new, H_env_new)``.
    """
    B_new = B_hist
    H_new = H_env
    if H_env > 0.0:
        if H_live > H_env:
            B_new = ti.max(B_hist, B_live)
            H_new = H_live
    else:
        B_new = B_live
        H_new = 0.0
        if H_live >= H_th_live:
            H_new = H_live
    return B_new, H_new


def update_mode_mix_history_host(B_hist, H_env, B_live, H_live, H_th_live):
    """NumPy (vectorized) twin of :func:`update_mode_mix_history`, same rule."""
    B_hist = np.asarray(B_hist, dtype=np.float64)
    H_env = np.asarray(H_env, dtype=np.float64)
    B_live = np.asarray(B_live, dtype=np.float64)
    H_live = np.asarray(H_live, dtype=np.float64)
    H_th_live = np.asarray(H_th_live, dtype=np.float64)
    initiated = H_env > 0.0
    on_envelope = initiated & (H_live > H_env)
    initiates_now = ~initiated & (H_live >= H_th_live)
    B_new = np.where(initiated, np.where(on_envelope, np.maximum(B_hist, B_live), B_hist), B_live)
    H_new = np.where(
        initiated, np.where(on_envelope, H_live, H_env), np.where(initiates_now, H_live, 0.0)
    )
    return B_new, H_new


def mode_i_traction_separation(
    phi: np.ndarray,
    *,
    K_n: float,
    G_c: float,
    sigma_n: float,
    kappa_Gamma: float,
    m: float = 2.0,
    a2: float = -0.5,
    a3: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Parametric ``(delta(phi), t(phi))`` of the local mode-I boxel on the loading branch.

    ``delta^2 = 2 G_c alpha'(phi) / (K_n (-w'(phi)))``, ``t = K_n w(phi) delta`` with
    ``alpha = 2phi - phi^2``, ``a1 = 4 K_n G_c / sigma_n^2``. ``phi`` in the open
    interval ``(0, 1)``.
    """
    phi = np.asarray(phi, dtype=np.float64)
    if np.any(phi <= 0.0) or np.any(phi >= 1.0):
        raise ValueError("phi must lie strictly inside (0, 1)")
    K_n = float(K_n)
    G_c = float(G_c)
    sigma_n = float(sigma_n)
    kappa_Gamma = float(kappa_Gamma)
    a1 = cohesive_a1(K_n, G_c, sigma_n)
    dalpha = 2.0 * (1.0 - phi)
    w = kappa_Gamma + (1.0 - kappa_Gamma) * omega_host(phi, m, a1, a2, a3)
    minus_dw = -(1.0 - kappa_Gamma) * domega_host(phi, m, a1, a2, a3)
    delta = np.sqrt(2.0 * G_c * dalpha / (K_n * minus_dw))
    return delta, K_n * w * delta
