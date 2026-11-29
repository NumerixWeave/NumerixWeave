"""Two embedded cohesive planes in one voxel: the coupled condensation.

A pure-yarn voxel has bulk ``sigma = C : eps^r`` plus a transverse plane T and a
fiber-rupture plane F (``n_F = a``):
``eps_bar = eps^r + eta_T sym(delta_T (x) n_T) + eta_F sym(delta_F (x) n_F)``.
Damage and contact are frozen per call; contact is decided by exact enumeration of
the four states. ``X_{ij,m} = C_ijml n_l`` and ``law_F=None`` is the single-plane path.
"""

# No ``from __future__ import annotations``: Taichi functions below.

from dataclasses import dataclass

import numpy as np
import taichi as ti

from .CompositeBoxel import (
    LinearLaminateOperators,
    _acoustic,
    _unit_normal,
    _validate_constituent,
    traction_localization,
)
from .CompositeCohesive import (
    CohesiveBoxelResult,
    _solve_J,
    condense_cohesive_boxel,
    identity_like_normal_ti,
    interface_secant_stiffness,
)
from .utils.elastic_tensor import tensor4_to_voigt_pattern2

__all__ = [
    "PlaneLaw",
    "TwoPlaneOperators",
    "TwoPlaneResult",
    "condense_two_planes",
    "decide_two_plane_contact",
    "decide_two_plane_contact_ti",
    "fiber_nucleation_strain",
    "plane_energy_unilateral",
    "plane_secant_ti",
    "two_plane_energy",
    "two_plane_jump",
    "two_plane_jump_ti",
    "two_plane_operators",
    "two_plane_response",
    "two_plane_stress_ti",
]

# Ties on the switching surface resolve toward ``open``: the first consistent state wins.
CONTACT_STATES = ((0, 0), (1, 0), (0, 1), (1, 1))


@dataclass(frozen=True)
class TwoPlaneOperators:
    """Bulk stiffness plus the plane operators of both planes; ``A_FT = A_TF^T``."""

    C_tensor: np.ndarray  # [3, 3, 3, 3]
    normal_T: np.ndarray  # [3]
    normal_F: np.ndarray  # [3]
    H_T: np.ndarray  # [3, 3, 3]   t_T = H_T : eps
    H_F: np.ndarray  # [3, 3, 3]
    X_T: np.ndarray  # [3, 3, 3]   X_{ij,m} = C_ijml n_l  (= H^T)
    X_F: np.ndarray  # [3, 3, 3]
    A_TT: np.ndarray  # [3, 3]     n_T · C · n_T
    A_FF: np.ndarray  # [3, 3]     n_F · C · n_F
    A_TF: np.ndarray  # [3, 3]     (A_TF)_ik = n_T,j C_ijkl n_F,l

    @property
    def A_FT(self) -> np.ndarray:
        return self.A_TF.T

    def single_plane(self, which: str) -> LinearLaminateOperators:
        """The parent's single-plane record of one plane (``pure_voxel_operators`` layout)."""
        if which == "T":
            n, H, A = self.normal_T, self.H_T, self.A_TT
        elif which == "F":
            n, H, A = self.normal_F, self.H_F, self.A_FF
        else:
            raise ValueError(f"which must be 'T' or 'F'; got {which!r}")
        from .CompositeBoxel import _traction_localization_pattern2

        C = self.C_tensor
        return LinearLaminateOperators(
            C_eff_tensor=C.copy(),
            C_eff_pattern2=tensor4_to_voigt_pattern2(C),
            K_lam=A.copy(),
            H=H.copy(),
            H_pattern2=_traction_localization_pattern2(H),
            acoustic_eff=A.copy(),
            normal=n.copy(),
        )


def _X_operator(C: np.ndarray, n: np.ndarray) -> np.ndarray:
    """``X_{ij,m} = C_ijml n_l``."""
    return np.einsum("ijml,l->ijm", C, n)


def two_plane_operators(
    C4: np.ndarray, normal_T: np.ndarray, normal_F: np.ndarray
) -> TwoPlaneOperators:
    """Build the two-plane operator record from the bulk law and two unit normals."""
    C = _validate_constituent(C4, "C4")
    n_T = _unit_normal(normal_T)
    n_F = _unit_normal(normal_F)
    return TwoPlaneOperators(
        C_tensor=C.copy(),
        normal_T=n_T,
        normal_F=n_F,
        H_T=traction_localization(C, n_T),
        H_F=traction_localization(C, n_F),
        X_T=_X_operator(C, n_T),
        X_F=_X_operator(C, n_F),
        A_TT=_acoustic(C, n_T),
        A_FF=_acoustic(C, n_F),
        A_TF=np.einsum("j,ijkl,l->ik", n_T, C, n_F),
    )


@dataclass(frozen=True)
class PlaneLaw:
    """One plane at frozen damage ``w = w(phi)`` (``kappa_Gamma <= w <= 1``) and contact state."""

    K_n: float
    K_s: float
    w: float
    contact: bool = False

    def __post_init__(self) -> None:
        for name in ("K_n", "K_s", "w"):
            v = float(getattr(self, name))
            if not np.isfinite(v) or v <= 0.0:
                raise ValueError(f"PlaneLaw.{name} must be finite and > 0; got {v!r}")

    def secant(self, normal_unit: np.ndarray) -> np.ndarray:
        """``K_p = K_n* n(x)n + K_s w (I - n(x)n)``; ``K_n* = K_n`` in contact, ``K_n w`` open."""
        return interface_secant_stiffness(normal_unit, self.K_n, self.K_s, self.w, self.contact)

    def with_contact(self, contact: bool) -> "PlaneLaw":
        return PlaneLaw(self.K_n, self.K_s, self.w, bool(contact))


def plane_energy_unilateral(
    delta: np.ndarray, normal_unit: np.ndarray, K_n: float, K_s: float, w: float
) -> float:
    """``psi_p = 1/2 K_n <d_n>_-^2 + w [1/2 K_n <d_n>_+^2 + 1/2 K_s |d_t|^2]``; contact-flag free."""
    d = np.asarray(delta, dtype=np.float64)
    n = np.asarray(normal_unit, dtype=np.float64)
    d_n = float(d @ n)
    d_t = d - d_n * n
    d_neg = min(d_n, 0.0)
    d_pos = max(d_n, 0.0)
    return 0.5 * float(K_n) * d_neg * d_neg + float(w) * (
        0.5 * float(K_n) * d_pos * d_pos + 0.5 * float(K_s) * float(d_t @ d_t)
    )


def _check_eta(eta: float, name: str) -> float:
    e = float(eta)
    if not np.isfinite(e) or e <= 0.0:
        raise ValueError(f"{name} must be finite and > 0; got {e!r}")
    return e


@dataclass(frozen=True)
class TwoPlaneResult:
    """Condensed voxel at frozen damage and contact of both planes.

    ``delta_p = jump_operator_p : eps``, ``t_p = K_p delta_p``. On the single-plane
    path ``J_s`` is ``None`` and the fiber operators are zero / the bulk traction.
    """

    C_box_tensor: np.ndarray  # [3, 3, 3, 3]
    C_box_pattern2: np.ndarray  # [6, 6]
    J_s: np.ndarray | None  # [6, 6]
    jump_operator_T: np.ndarray  # [3, 3, 3]
    jump_operator_F: np.ndarray  # [3, 3, 3]
    traction_operator_T: np.ndarray  # [3, 3, 3]
    traction_operator_F: np.ndarray  # [3, 3, 3]


def _symmetrized_system(
    ops: TwoPlaneOperators, eta_T: float, eta_F: float, K_T: np.ndarray, K_F: np.ndarray
) -> np.ndarray:
    """``J_s`` of (0.8): ``[[B_T, c A_TF], [c A_FT, B_F]]``, ``c = sqrt(eta_T eta_F)``."""
    c = np.sqrt(eta_T * eta_F)
    J_s = np.empty((6, 6), dtype=np.float64)
    J_s[:3, :3] = K_T + eta_T * ops.A_TT
    J_s[3:, 3:] = K_F + eta_F * ops.A_FF
    J_s[:3, 3:] = c * ops.A_TF
    J_s[3:, :3] = c * ops.A_FT
    return J_s


def _from_single(single: CohesiveBoxelResult, plane: str) -> TwoPlaneResult:
    zero = np.zeros((3, 3, 3), dtype=np.float64)
    if plane == "T":
        return TwoPlaneResult(
            C_box_tensor=single.C_box_tensor,
            C_box_pattern2=single.C_box_pattern2,
            J_s=None,
            jump_operator_T=single.jump_operator,
            jump_operator_F=zero,
            traction_operator_T=single.traction_operator,
            traction_operator_F=zero.copy(),
        )
    return TwoPlaneResult(
        C_box_tensor=single.C_box_tensor,
        C_box_pattern2=single.C_box_pattern2,
        J_s=None,
        jump_operator_T=zero,
        jump_operator_F=single.jump_operator,
        traction_operator_T=zero.copy(),
        traction_operator_F=single.traction_operator,
    )


def condense_two_planes(
    ops: TwoPlaneOperators,
    *,
    eta_T: float,
    eta_F: float,
    law_T: PlaneLaw | None,
    law_F: PlaneLaw | None,
) -> TwoPlaneResult:
    """``C_box = C - B J_s^-1 B^T`` at frozen damage and contact.

    ``law_p=None`` means perfect bond on that plane; with F absent the result is
    bit-identical to :func:`condense_cohesive_boxel` on T.
    """
    eta_T = _check_eta(eta_T, "eta_T")
    eta_F = _check_eta(eta_F, "eta_F")
    if law_F is None:
        single = condense_cohesive_boxel(
            ops.single_plane("T"),
            eta_Gamma=eta_T,
            K_Gamma=None if law_T is None else law_T.secant(ops.normal_T),
        )
        return _from_single(single, "T")
    if law_T is None:
        single = condense_cohesive_boxel(
            ops.single_plane("F"), eta_Gamma=eta_F, K_Gamma=law_F.secant(ops.normal_F)
        )
        return _from_single(single, "F")
    K_T = law_T.secant(ops.normal_T)
    K_F = law_F.secant(ops.normal_F)
    J_s = _symmetrized_system(ops, eta_T, eta_F, K_T, K_F)
    rhs = np.empty((6, 9), dtype=np.float64)
    rhs[:3] = np.sqrt(eta_T) * ops.H_T.reshape(3, 9)
    rhs[3:] = np.sqrt(eta_F) * ops.H_F.reshape(3, 9)
    z_op = _solve_J(J_s, rhs)  # (6, 9)
    jump_T = (z_op[:3] / np.sqrt(eta_T)).reshape(3, 3, 3)
    jump_F = (z_op[3:] / np.sqrt(eta_F)).reshape(3, 3, 3)
    # C_box = C - sum_q eta_q X_q . jump_q  (== C - B J_s^-1 B^T)
    C_box = (
        ops.C_tensor
        - eta_T * np.einsum("ijm,mkl->ijkl", ops.X_T, jump_T)
        - eta_F * np.einsum("ijm,mkl->ijkl", ops.X_F, jump_F)
    )
    return TwoPlaneResult(
        C_box_tensor=C_box,
        C_box_pattern2=tensor4_to_voigt_pattern2(C_box),
        J_s=J_s,
        jump_operator_T=jump_T,
        jump_operator_F=jump_F,
        traction_operator_T=np.einsum("im,mkl->ikl", K_T, jump_T),
        traction_operator_F=np.einsum("im,mkl->ikl", K_F, jump_F),
    )


def two_plane_jump(
    ops: TwoPlaneOperators,
    *,
    eta_T: float,
    eta_F: float,
    law_T: PlaneLaw,
    law_F: PlaneLaw,
    t_T: np.ndarray,
    t_F: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Host block elimination ``(delta_T, delta_F)`` from ``t_p = H_p : eps_bar``; same order as the device twin."""
    eta_T = _check_eta(eta_T, "eta_T")
    eta_F = _check_eta(eta_F, "eta_F")
    K_T = law_T.secant(ops.normal_T)
    K_F = law_F.secant(ops.normal_F)
    c = np.sqrt(eta_T * eta_F)
    B_T = K_T + eta_T * ops.A_TT
    B_F = K_F + eta_F * ops.A_FF
    BT_inv = np.linalg.inv(B_T)
    S = B_F - (c * c) * ops.A_FT @ BT_inv @ ops.A_TF
    r_T = np.sqrt(eta_T) * np.asarray(t_T, dtype=np.float64)
    r_F = np.sqrt(eta_F) * np.asarray(t_F, dtype=np.float64)
    z_F = _solve_J(S, r_F - c * ops.A_FT @ (BT_inv @ r_T))
    z_T = BT_inv @ (r_T - c * ops.A_TF @ z_F)
    return z_T / np.sqrt(eta_T), z_F / np.sqrt(eta_F)


def _sym_outer(delta: np.ndarray, n: np.ndarray) -> np.ndarray:
    return 0.5 * (np.outer(delta, n) + np.outer(n, delta))


def two_plane_response(
    ops: TwoPlaneOperators,
    *,
    eta_T: float,
    eta_F: float,
    law_T: PlaneLaw,
    law_F: PlaneLaw,
    strain: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(sigma_bar, delta_T, delta_F, t_T, t_F)`` at one strain, without the assembled ``C_box``."""
    eps = np.asarray(strain, dtype=np.float64)
    eps = 0.5 * (eps + eps.T)
    sig = np.einsum("ijkl,kl->ij", ops.C_tensor, eps)
    d_T, d_F = two_plane_jump(
        ops,
        eta_T=eta_T,
        eta_F=eta_F,
        law_T=law_T,
        law_F=law_F,
        t_T=sig @ ops.normal_T,
        t_F=sig @ ops.normal_F,
    )
    ds = float(eta_T) * _sym_outer(d_T, ops.normal_T) + float(eta_F) * _sym_outer(d_F, ops.normal_F)
    sigma = sig - np.einsum("ijkl,kl->ij", ops.C_tensor, ds)
    return sigma, d_T, d_F, law_T.secant(ops.normal_T) @ d_T, law_F.secant(ops.normal_F) @ d_F


def two_plane_energy(
    ops: TwoPlaneOperators,
    *,
    eta_T: float,
    eta_F: float,
    law_T: PlaneLaw,
    law_F: PlaneLaw,
    strain: np.ndarray,
    delta_T: np.ndarray,
    delta_F: np.ndarray,
) -> float:
    """``W(eps; delta_T, delta_F)`` with unilateral plane energies; ``W = 1/2 eps:C_box:eps`` at the solution."""
    eps = np.asarray(strain, dtype=np.float64)
    eps = 0.5 * (eps + eps.T)
    d_T = np.asarray(delta_T, dtype=np.float64)
    d_F = np.asarray(delta_F, dtype=np.float64)
    eps_r = (
        eps
        - float(eta_T) * _sym_outer(d_T, ops.normal_T)
        - float(eta_F) * _sym_outer(d_F, ops.normal_F)
    )
    bulk = 0.5 * float(np.einsum("ij,ijkl,kl->", eps_r, ops.C_tensor, eps_r))
    psi_T = plane_energy_unilateral(d_T, ops.normal_T, law_T.K_n, law_T.K_s, law_T.w)
    psi_F = plane_energy_unilateral(d_F, ops.normal_F, law_F.K_n, law_F.K_s, law_F.w)
    return bulk + float(eta_T) * psi_T + float(eta_F) * psi_F


def decide_two_plane_contact(
    ops: TwoPlaneOperators,
    *,
    eta_T: float,
    eta_F: float,
    law_T: PlaneLaw,
    law_F: PlaneLaw,
    t_T: np.ndarray,
    t_F: np.ndarray,
) -> tuple[int, int, np.ndarray, np.ndarray]:
    """``(contact_T, contact_F, delta_T, delta_F)``: the consistent contact state.

    States are tried as (open, open), (closed, open), (open, closed), (closed, closed);
    the first consistent one wins (``open`` needs ``delta_n >= 0``), so ties go to open.
    Input contact flags are ignored. If roundoff leaves none, the least-energy state is
    returned.
    """
    best = None
    for c_T, c_F in CONTACT_STATES:
        lT = law_T.with_contact(bool(c_T))
        lF = law_F.with_contact(bool(c_F))
        d_T, d_F = two_plane_jump(
            ops, eta_T=eta_T, eta_F=eta_F, law_T=lT, law_F=lF, t_T=t_T, t_F=t_F
        )
        dn_T = float(d_T @ ops.normal_T)
        dn_F = float(d_F @ ops.normal_F)
        ok_T = dn_T >= 0.0 if c_T == 0 else dn_T <= 0.0
        ok_F = dn_F >= 0.0 if c_F == 0 else dn_F <= 0.0
        if ok_T and ok_F:
            return c_T, c_F, d_T, d_F
        # Roundoff fallback: compare states through the jumps at fixed bulk tractions.
        W = _state_energy_from_tractions(ops, eta_T, eta_F, lT, lF, d_T, d_F, t_T, t_F)
        if best is None or best[0] > W:
            best = (W, c_T, c_F, d_T, d_F)
    assert best is not None
    return best[1], best[2], best[3], best[4]


def _state_energy_from_tractions(ops, eta_T, eta_F, lT, lF, d_T, d_F, t_T, t_F) -> float:
    """``W(delta) - 1/2 eps:C:eps`` for jumps ``delta`` at bulk tractions ``t_p = H_p:eps``."""
    u = float(eta_T) * _sym_outer(d_T, ops.normal_T) + float(eta_F) * _sym_outer(d_F, ops.normal_F)
    val = 0.5 * float(np.einsum("ij,ijkl,kl->", u, ops.C_tensor, u))
    val -= float(eta_T) * float(np.asarray(t_T) @ d_T) + float(eta_F) * float(np.asarray(t_F) @ d_F)
    val += float(eta_T) * plane_energy_unilateral(d_T, ops.normal_T, lT.K_n, lT.K_s, lT.w)
    val += float(eta_F) * plane_energy_unilateral(d_F, ops.normal_F, lF.K_n, lF.K_s, lF.w)
    return val


def fiber_nucleation_strain(
    ops: TwoPlaneOperators,
    *,
    eta_T: float,
    eta_F: float,
    law_T: PlaneLaw,
    law_F: PlaneLaw,
    X_t: float,
) -> tuple[float, float]:
    """``(eps_crit, q_F)``: exact intact-system axial strain at which ``a.t_F = X_t``.

    Not the uncoupled estimate ``X_t / C_aaaa``; the caller passes intact ``w = 1``.
    """
    a = ops.normal_F
    _sig, _dT, _dF, _tT, t_F = two_plane_response(
        ops, eta_T=eta_T, eta_F=eta_F, law_T=law_T, law_F=law_F, strain=np.outer(a, a)
    )
    q_F = float(t_F @ a)
    if not np.isfinite(q_F) or q_F <= 0.0:
        raise ValueError(f"unit axial fiber traction must be > 0; got {q_F!r}")
    return float(X_t) / q_F, q_F


@ti.func
def cross_acoustic_tensor_from_apply_C_ti(apply_C: ti.template(), n, a):
    """``A_TF[i, k] = n_j C_ijkl a_l`` from any ``apply_C``; take ``A_FT`` as its transpose."""
    A = n.outer_product(n) * 0.0
    for k in ti.static(range(3)):
        e_k = n * 0.0
        e_k[k] = 1.0
        col = apply_C(e_k.outer_product(a)) @ n
        for i in ti.static(range(3)):
            A[i, k] = col[i]
    return A


@ti.func
def plane_secant_ti(n, K_n, K_s, w, contact):
    """``K_p`` on the device: ``K_n`` undegraded in contact, ``K_n w`` open."""
    nn = n.outer_product(n)
    K_n_star = K_n * w
    if contact != 0:
        K_n_star = K_n
    return K_n_star * nn + K_s * w * (identity_like_normal_ti(n) - nn)


@ti.func
def two_plane_jump_ti(
    n_T,
    n_F,
    A_TT,
    A_FF,
    A_TF,
    eta_T,
    eta_F,
    K_n_T,
    K_s_T,
    w_T,
    c_T,
    K_n_F,
    K_s_F,
    w_F,
    c_F,
    t_T,
    t_F,
):
    """Device block elimination ``(delta_T, delta_F)`` at frozen damage and contact."""
    K_T = plane_secant_ti(n_T, K_n_T, K_s_T, w_T, c_T)
    K_F = plane_secant_ti(n_F, K_n_F, K_s_F, w_F, c_F)
    A_FT = A_TF.transpose()
    c = ti.sqrt(eta_T * eta_F)
    B_T = K_T + eta_T * A_TT
    B_F = K_F + eta_F * A_FF
    BT_inv = B_T.inverse()
    S = B_F - (c * c) * (A_FT @ BT_inv @ A_TF)
    r_T = ti.sqrt(eta_T) * t_T
    r_F = ti.sqrt(eta_F) * t_F
    z_F = S.inverse() @ (r_F - c * (A_FT @ (BT_inv @ r_T)))
    z_T = BT_inv @ (r_T - c * (A_TF @ z_F))
    return z_T / ti.sqrt(eta_T), z_F / ti.sqrt(eta_F)


@ti.func
def decide_two_plane_contact_ti(
    n_T, n_F, A_TT, A_FF, A_TF, eta_T, eta_F, K_n_T, K_s_T, w_T, K_n_F, K_s_F, w_F, t_T, t_F
):
    """Device four-state contact enumeration, same order and tie rule as the host.

    If roundoff leaves no consistent state, (closed, closed) is returned.
    """
    best_cT = 1
    best_cF = 1
    best_dT = n_T * 0.0
    best_dF = n_F * 0.0
    found = 0
    for s in ti.static(range(4)):
        c_T = ti.static(CONTACT_STATES[s][0])
        c_F = ti.static(CONTACT_STATES[s][1])
        if found == 0:
            d_T, d_F = two_plane_jump_ti(
                n_T, n_F, A_TT, A_FF, A_TF, eta_T, eta_F,
                K_n_T, K_s_T, w_T, c_T, K_n_F, K_s_F, w_F, c_F, t_T, t_F,
            )  # fmt: skip
            dn_T = d_T.dot(n_T)
            dn_F = d_F.dot(n_F)
            # open requires dn >= 0, closed requires dn <= 0 (sign fixed per state)
            sgn_T = ti.static(1.0 if c_T == 0 else -1.0)
            sgn_F = ti.static(1.0 if c_F == 0 else -1.0)
            consistent = (sgn_T * dn_T >= 0.0) and (sgn_F * dn_F >= 0.0)
            if ti.static(s == 3):
                consistent = True
            if consistent:
                best_cT = c_T
                best_cF = c_F
                best_dT = d_T
                best_dF = d_F
                found = 1
    return best_cT, best_cF, best_dT, best_dF


@ti.func
def two_plane_stress_ti(apply_C: ti.template(), eps, n_T, n_F, eta_T, eta_F, d_T, d_F):
    """``sigma_bar = C : (eps - eta_T sym(d_T(x)n_T) - eta_F sym(d_F(x)n_F))``."""
    u = 0.5 * eta_T * (d_T.outer_product(n_T) + n_T.outer_product(d_T)) + 0.5 * eta_F * (
        d_F.outer_product(n_F) + n_F.outer_product(d_F)
    )
    return apply_C(eps - u)
