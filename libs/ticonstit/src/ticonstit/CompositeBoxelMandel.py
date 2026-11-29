"""Composite-boxel algebra in orthonormal Mandel 6x6 form, host and Taichi twins.

``N(n)[a, m] = s_a/2 (d_im n_j + d_jm n_i)`` (Voigt order, s = (1,1,1,√2,√2,√2)),
``C_box = C - eta X J^-1 X^T`` with ``X = C N``, ``J = K + eta N^T C N``; the laminate
``C_eff = c+C+ + c-C- - (dC N) K_lam^-1 (dC N)^T``, ``K_lam = N^T (C+/c+ + C-/c-) N``.
tifft per-boxel storage is Pattern-2: ``diag(1/s) C_M diag(s)``.
"""

# No ``from __future__ import annotations``: Taichi functions below.

import numpy as np
import taichi as ti

from .CompositeCohesive import identity_like_normal_ti, interface_secant_stiffness
from .utils.elastic_tensor import VOIGT_INDICES

__all__ = [
    "MANDEL_SCALE",
    "acoustic_mandel",
    "acoustic_mandel_ti",
    "bulk_modulus_mandel",
    "bulk_modulus_mandel_ti",
    "cohesive_condensed_stiffness_mandel",
    "cohesive_condensed_stiffness_mandel_ti",
    "laminate_condense_mandel",
    "laminate_condense_mandel_ti",
    "laminate_constituent_strains_mandel",
    "laminate_constituent_strains_mandel_ti",
    "mandel_basis",
    "mandel_basis_ti",
    "mandel_to_pattern2",
    "mandel_to_pattern2_ti",
    "mandel_to_sym_ti",
    "sym_to_mandel",
    "sym_to_mandel_ti",
]

MANDEL_SCALE = (1.0, 1.0, 1.0, 2.0**0.5, 2.0**0.5, 2.0**0.5)
_SQRT2 = 2.0**0.5


def mandel_basis(n: np.ndarray) -> np.ndarray:
    """``N(n)`` (6×3): Mandel vector of ``sym(v ⊗ n)`` is ``N v``."""
    n = np.asarray(n, dtype=np.float64).reshape(3)
    N = np.zeros((6, 3), dtype=np.float64)
    for a, (i, j) in enumerate(VOIGT_INDICES):
        for m in range(3):
            N[a, m] = MANDEL_SCALE[a] * 0.5 * ((i == m) * n[j] + (j == m) * n[i])
    return N


def sym_to_mandel(eps: np.ndarray) -> np.ndarray:
    eps = np.asarray(eps, dtype=np.float64)
    return np.array([MANDEL_SCALE[a] * eps[i, j] for a, (i, j) in enumerate(VOIGT_INDICES)])


def mandel_to_pattern2(C6: np.ndarray) -> np.ndarray:
    s = np.asarray(MANDEL_SCALE)
    return np.asarray(C6, dtype=np.float64) / s[:, None] * s[None, :]


def acoustic_mandel(C6: np.ndarray, n: np.ndarray) -> np.ndarray:
    N = mandel_basis(n)
    return N.T @ np.asarray(C6, dtype=np.float64) @ N


def bulk_modulus_mandel(C6: np.ndarray) -> float:
    """``(1/9) I:C:I`` — the normal-normal 3×3 block sum (Mandel == tensor there)."""
    return float(np.sum(np.asarray(C6, dtype=np.float64)[:3, :3])) / 9.0


def cohesive_condensed_stiffness_mandel(
    C6: np.ndarray, n: np.ndarray, eta: float, K_n: float, K_s: float, w: float, contact: bool
) -> np.ndarray:
    """``C_box = C - eta X J^-1 X^T`` with ``J = K_Gamma(w, contact) + eta A``."""
    C6 = np.asarray(C6, dtype=np.float64)
    N = mandel_basis(n)
    X = C6 @ N
    A = N.T @ C6 @ N
    K = interface_secant_stiffness(np.asarray(n, dtype=np.float64), K_n, K_s, w, contact)
    J = K + float(eta) * A
    return C6 - float(eta) * X @ np.linalg.solve(J, X.T)


def laminate_condense_mandel(
    C_p6: np.ndarray, C_m6: np.ndarray, c_plus: float, n: np.ndarray
) -> np.ndarray:
    """``C_eff`` of the perfect-bond laminate (CompositeBoxel.linear_composite_boxel) in Mandel form."""
    C_p6 = np.asarray(C_p6, dtype=np.float64)
    C_m6 = np.asarray(C_m6, dtype=np.float64)
    c_p = float(c_plus)
    if c_p >= 1.0:
        return C_p6.copy()
    if c_p <= 0.0:
        return C_m6.copy()
    c_m = 1.0 - c_p
    N = mandel_basis(n)
    dC = C_p6 - C_m6
    K_lam = N.T @ (C_p6 / c_p + C_m6 / c_m) @ N
    L = dC @ N
    return c_p * C_p6 + c_m * C_m6 - L @ np.linalg.solve(K_lam, L.T)


def laminate_constituent_strains_mandel(
    C_p6: np.ndarray, C_m6: np.ndarray, c_plus: float, n: np.ndarray, eps6: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(ε⁺, ε⁻, a)`` in Mandel form: ``a = −K_lam⁻¹ Nᵀ ΔC ε̄``, ``ε± = ε̄ ± N a / c±``."""
    C_p6 = np.asarray(C_p6, dtype=np.float64)
    C_m6 = np.asarray(C_m6, dtype=np.float64)
    eps6 = np.asarray(eps6, dtype=np.float64)
    c_p = float(c_plus)
    if c_p >= 1.0 or c_p <= 0.0:
        return eps6.copy(), eps6.copy(), np.zeros(3)
    c_m = 1.0 - c_p
    N = mandel_basis(n)
    K_lam = N.T @ (C_p6 / c_p + C_m6 / c_m) @ N
    a = -np.linalg.solve(K_lam, N.T @ ((C_p6 - C_m6) @ eps6))
    return eps6 + (N @ a) / c_p, eps6 - (N @ a) / c_m, a


@ti.func
def mandel_basis_ti(n):
    """``N(n)`` (6×3) on the device; Voigt order (00, 11, 22, 01, 02, 12)."""
    N = ti.Matrix([[n[0] * 0.0 for _ in range(3)] for _ in range(6)])
    for a in ti.static(range(6)):
        i = ti.static(VOIGT_INDICES[a][0])
        j = ti.static(VOIGT_INDICES[a][1])
        s = ti.static(MANDEL_SCALE[a])
        for m in ti.static(range(3)):
            val = 0.0
            if ti.static(i == m):
                val += n[j]
            if ti.static(j == m):
                val += n[i]
            N[a, m] = s * 0.5 * val
    return N


@ti.func
def sym_to_mandel_ti(eps):
    v = ti.Vector([eps[0, 0] * 0.0 for _ in range(6)])
    for a in ti.static(range(6)):
        i = ti.static(VOIGT_INDICES[a][0])
        j = ti.static(VOIGT_INDICES[a][1])
        v[a] = ti.static(MANDEL_SCALE[a]) * 0.5 * (eps[i, j] + eps[j, i])
    return v


@ti.func
def mandel_to_sym_ti(v):
    M = ti.Matrix([[v[0] * 0.0 for _ in range(3)] for _ in range(3)])
    for a in ti.static(range(6)):
        i = ti.static(VOIGT_INDICES[a][0])
        j = ti.static(VOIGT_INDICES[a][1])
        x = v[a] / ti.static(MANDEL_SCALE[a])
        M[i, j] = x
        M[j, i] = x
    return M


@ti.func
def mandel_to_pattern2_ti(C6):
    """``P2[a, b] = C_M[a, b] s_b / s_a`` — the tifft per-boxel storage convention."""
    P = C6 * 0.0
    for a in ti.static(range(6)):
        for b in ti.static(range(6)):
            P[a, b] = C6[a, b] * ti.static(MANDEL_SCALE[b] / MANDEL_SCALE[a])
    return P


@ti.func
def acoustic_mandel_ti(C6, n):
    N = mandel_basis_ti(n)
    return N.transpose() @ C6 @ N


@ti.func
def bulk_modulus_mandel_ti(C6):
    acc = 0.0
    for a in ti.static(range(3)):
        for b in ti.static(range(3)):
            acc += C6[a, b]
    return acc / 9.0


@ti.func
def cohesive_condensed_stiffness_mandel_ti(C6, n, eta, K_n, K_s, w, contact):
    """``C_box = C - eta X J^-1 X^T`` at frozen ``(w, contact)``, Mandel 6x6."""
    N = mandel_basis_ti(n)
    X = C6 @ N
    A = N.transpose() @ C6 @ N
    nn = n.outer_product(n)
    K_n_star = K_n * w
    if contact != 0:
        K_n_star = K_n
    K = K_n_star * nn + K_s * w * (identity_like_normal_ti(n) - nn)
    J = K + eta * A
    return C6 - eta * (X @ J.inverse() @ X.transpose())


@ti.func
def laminate_condense_mandel_ti(C_p6, C_m6, c_plus, n):
    """``C_eff`` of the perfect-bond laminate in Mandel form (exact limits at c⁺ ∈ {0, 1})."""
    out = C_p6
    if c_plus <= 0.0:
        out = C_m6
    elif c_plus < 1.0:
        c_m = 1.0 - c_plus
        N = mandel_basis_ti(n)
        dC = C_p6 - C_m6
        K_lam = N.transpose() @ (C_p6 / c_plus + C_m6 / c_m) @ N
        L = dC @ N
        out = c_plus * C_p6 + c_m * C_m6 - L @ K_lam.inverse() @ L.transpose()
    return out


@ti.func
def laminate_constituent_strains_mandel_ti(C_p6, C_m6, c_plus, n, eps6):
    """``(ε⁺, ε⁻)`` Mandel strains of the two constituents at average strain ``eps6``."""
    eps_p = eps6
    eps_m = eps6
    if c_plus > 0.0 and c_plus < 1.0:
        c_m = 1.0 - c_plus
        N = mandel_basis_ti(n)
        K_lam = N.transpose() @ (C_p6 / c_plus + C_m6 / c_m) @ N
        a = -(K_lam.inverse() @ (N.transpose() @ ((C_p6 - C_m6) @ eps6)))
        eps_p = eps6 + (N @ a) / c_plus
        eps_m = eps6 - (N @ a) / c_m
    return eps_p, eps_m
