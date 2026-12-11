"""Jump-solve inverses of the smeared cohesive planes, formed once and applied many times.

At frozen damage and contact the jump systems of ``cohesive_boxel_jump_ti`` and
``two_plane_jump_ti`` have a constant matrix, so its inverse can be stored and reused
for every traction. The inverses are symmetric and are packed as six values in the
order ``xx, yy, zz, xy, xz, yz``. They carry the crack density, so the applying code
needs no ``eta``:

- one plane: ``P = eta (K_Gamma + eta A_L)^-1`` and ``eta delta = P t_L``;
- two planes: ``P_T = eta_T B_T^-1`` and ``P_F = eta_F S^-1``, with ``B_T`` and the Schur
  complement ``S`` of ``two_plane_jump_ti``, packed as twelve values ``(P_T, P_F)``.

Precondition, validated on the host only: the acoustic tensors are symmetric positive
definite and ``eta, K_n, K_s, w > 0``. The results agree with the jump functions to
rounding, not bitwise: the products are grouped differently.
"""

# No ``from __future__ import annotations``: Taichi functions below.

import taichi as ti

from .CompositeCohesiveTwoPlane import plane_secant_ti

__all__ = [
    "cohesive_boxel_scaled_inverse_ti",
    "sym3_pack_ti",
    "sym3_packed_matvec_ti",
    "two_plane_scaled_inverses_ti",
    "two_plane_scaled_jumps_ti",
]


@ti.func
def sym3_pack_ti(M):
    """Six values ``xx, yy, zz, xy, xz, yz`` of the symmetric part of a 3 by 3 matrix."""
    return ti.Vector(
        [
            M[0, 0],
            M[1, 1],
            M[2, 2],
            0.5 * (M[0, 1] + M[1, 0]),
            0.5 * (M[0, 2] + M[2, 0]),
            0.5 * (M[1, 2] + M[2, 1]),
        ]
    )


@ti.func
def sym3_packed_matvec_ti(p, offset: ti.template(), v):
    """``M v`` for the symmetric ``M`` packed at ``p[offset : offset + 6]``."""
    xx = p[ti.static(offset)]
    yy = p[ti.static(offset + 1)]
    zz = p[ti.static(offset + 2)]
    xy = p[ti.static(offset + 3)]
    xz = p[ti.static(offset + 4)]
    yz = p[ti.static(offset + 5)]
    return ti.Vector(
        [
            xx * v[0] + xy * v[1] + xz * v[2],
            xy * v[0] + yy * v[1] + yz * v[2],
            xz * v[0] + yz * v[1] + zz * v[2],
        ]
    )


@ti.func
def cohesive_boxel_scaled_inverse_ti(n, A_L, eta, K_n, K_s, w, contact):
    """Packed ``eta (K_Gamma + eta A_L)^-1`` of one plane at frozen ``(w, contact)``.

    ``sym3_packed_matvec_ti(P, 0, t_L)`` is ``eta`` times the jump of
    ``cohesive_boxel_jump_ti`` for the same arguments.
    """
    J = plane_secant_ti(n, K_n, K_s, w, contact) + eta * A_L
    return sym3_pack_ti(eta * J.inverse())


@ti.func
def two_plane_scaled_inverses_ti(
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
):
    """Packed ``(eta_T B_T^-1, eta_F S^-1)`` of the two-plane block elimination.

    Arguments are those of ``two_plane_jump_ti`` without the tractions; apply the
    result with :func:`two_plane_scaled_jumps_ti`.
    """
    B_T = plane_secant_ti(n_T, K_n_T, K_s_T, w_T, c_T) + eta_T * A_TT
    B_F = plane_secant_ti(n_F, K_n_F, K_s_F, w_F, c_F) + eta_F * A_FF
    BT_inv = B_T.inverse()
    S = B_F - (eta_T * eta_F) * (A_TF.transpose() @ BT_inv @ A_TF)
    P_T = sym3_pack_ti(eta_T * BT_inv)
    P_F = sym3_pack_ti(eta_F * S.inverse())
    return ti.Vector(
        [
            P_T[0], P_T[1], P_T[2], P_T[3], P_T[4], P_T[5],
            P_F[0], P_F[1], P_F[2], P_F[3], P_F[4], P_F[5],
        ]
    )  # fmt: skip


@ti.func
def two_plane_scaled_jumps_ti(P, A_TF, t_T, t_F):
    """``(eta_T delta_T, eta_F delta_F)`` from the packed pair of ``two_plane_scaled_inverses_ti``.

    ``A_TF`` and the tractions are those ``two_plane_jump_ti`` takes.
    """
    u_F = sym3_packed_matvec_ti(P, 6, t_F - A_TF.transpose() @ sym3_packed_matvec_ti(P, 0, t_T))
    u_T = sym3_packed_matvec_ti(P, 0, t_T - A_TF @ u_F)
    return u_T, u_F
