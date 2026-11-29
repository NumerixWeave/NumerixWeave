"""Host precomputation for the stabilised one-point HEX8: mean-gradient baseline and hourglass factors.

Per element, from the reference coordinates X (8, 3) and the shear modulus mu:

* ``V0 = int dV`` and the mean gradients ``gbar_a = (1/V0) int grad N_a dV`` (2x2x2 Gauss,
  exact for both integrands on a trilinear cell);
* ``Q`` (24, 12), an orthonormal basis of the nodal fields orthogonal to every affine field
  ``u_a = c + L X_a``;
* ``A = sum_g D_g^T (M C_dev) D_g w_g det J_g`` with ``D_g = (B_g - Bbar) Q``,
  ``C_dev = 2 mu (I - m m^T / 3)`` in tensorial Voigt and ``M = diag(1, 1, 1, 2, 2, 2)``;
* the stabilisation stiffness ``K_h = Q A Q^T`` (24, 24), so ``f_h = K_h u``.

The integrator stores only the factors H (8, 4) and A (12, 12, packed upper triangle) and
applies or forms ``K_h`` per element in-kernel; ``hourglass_stiffness_matrix`` forms it on
the host for checks. Node-major dofs (3a + i) and tensorial-Voigt strain (xx, yy, zz, xy, xz, yz), as in
``Element_class_TL.get_B``. The formulation, its envelope and its tests are described in
docs/apps/tifem/workflows/hourglass-control.md. see lesson L489
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tifem.Ref_elements.HEX8 import hex8_gauss_rule, hex8_natural_gradients

VOIGT_METRIC = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
_VOIGT_IDENTITY = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
#: Tensorial-Voigt deviatoric projector: P_dev eps = dev(eps).
DEVIATORIC_PROJECTOR = np.eye(6) - np.outer(_VOIGT_IDENTITY, _VOIGT_IDENTITY) / 3.0

#: Smallest admissible eigenvalue ratio lambda_min(A) / lambda_max(A).
COERCIVITY_RTOL = 1.0e-8

_CHUNK = 2048


@dataclass(frozen=True)
class Hex8MeanGeometry:
    """Reference geometry on the 2x2x2 Gauss rule for ``n`` elements."""

    volume: np.ndarray  # (n,)
    mean_gradients: np.ndarray  # (n, 8, 3)
    point_gradients: np.ndarray  # (n, 8 points, 8 nodes, 3)
    point_weights: np.ndarray  # (n, 8 points): w_g det J_g
    point_detJ: np.ndarray  # (n, 8 points)


@dataclass(frozen=True)
class Hex8HourglassFactors:
    """Per-element stabilisation factors consumed by the elastic integrator; K_h = Q A Q^T, Q = H (x) I3."""

    basis: np.ndarray  # (n, 8, 4) H
    stabilisation: np.ndarray  # (n, 12, 12) A, symmetric, index 3k + i (mode k, component i)
    mean_gradients: np.ndarray  # (n, 8, 3)
    volume: np.ndarray  # (n,)
    coercivity: np.ndarray  # (n,) lambda_min(A) / lambda_max(A)


def strain_operator(grads: np.ndarray) -> np.ndarray:
    """Tensorial-Voigt strain operator (..., 6, 24) from shape-function gradients (..., 8, 3)."""
    grads = np.asarray(grads, dtype=np.float64)
    B = np.zeros((*grads.shape[:-2], 6, 24), dtype=np.float64)
    gx, gy, gz = grads[..., 0], grads[..., 1], grads[..., 2]
    B[..., 0, 0::3] = gx
    B[..., 1, 1::3] = gy
    B[..., 2, 2::3] = gz
    B[..., 3, 0::3] = 0.5 * gy
    B[..., 3, 1::3] = 0.5 * gx
    B[..., 4, 0::3] = 0.5 * gz
    B[..., 4, 2::3] = 0.5 * gx
    B[..., 5, 1::3] = 0.5 * gz
    B[..., 5, 2::3] = 0.5 * gy
    return B


def _as_batch(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 2:
        X = X[None]
    if X.ndim != 3 or X.shape[1:] != (8, 3):
        raise ValueError(f"expected HEX8 coordinates of shape (n, 8, 3), got {X.shape}")
    return X


def hex8_mean_geometry(X: np.ndarray, element_offset: int = 0) -> Hex8MeanGeometry:
    """Volume, mean gradients and the 2x2x2 point gradients of ``X`` (n, 8, 3) or (8, 3).

    Raises ``ValueError`` if det J <= 0 at any of the eight points (inverted or degenerate
    cell); ``element_offset`` only shifts the element ids reported.
    """
    X = _as_batch(X)
    pts, wts = hex8_gauss_rule(2)
    dN_dxi = hex8_natural_gradients(pts)  # (g, a, j)
    J = np.einsum("eai,gaj->egij", X, dN_dxi)  # dx_i / dxi_j
    detJ = np.linalg.det(J)
    scale = np.abs(X - X.mean(axis=1, keepdims=True)).max(axis=(1, 2)) ** 3
    bad = np.flatnonzero((detJ <= 1.0e-12 * scale[:, None]).any(axis=1))
    if bad.size:
        raise ValueError(
            "HEX8 element(s) with a non-positive Jacobian at a 2x2x2 point: "
            f"{(bad[:8] + element_offset).tolist()} (inverted or degenerate reference cells)"
        )
    grads = np.einsum("gaj,egjk->egak", dN_dxi, np.linalg.inv(J))
    w_det = wts[None, :] * detJ
    volume = w_det.sum(axis=1)
    mean_gradients = np.einsum("eg,egak->eak", w_det, grads) / volume[:, None, None]
    return Hex8MeanGeometry(volume, mean_gradients, grads, w_det, detJ)


def affine_complement_modes(X: np.ndarray) -> np.ndarray:
    """Orthonormal H (n, 8, 4) spanning ker(T^T), T = [1, X, Y, Z] on centred, scaled coordinates.

    Raises ``ValueError`` when T is rank deficient (degenerate nodes).
    """
    X = _as_batch(X)
    Xc = X - X.mean(axis=1, keepdims=True)
    scale = np.abs(Xc).max(axis=(1, 2))
    if np.any(scale <= 0.0):
        raise ValueError("HEX8 element with coincident nodes")
    T = np.concatenate([np.ones((*X.shape[:2], 1)), Xc / scale[:, None, None]], axis=2)
    U, s, _ = np.linalg.svd(T, full_matrices=True)
    bad = np.flatnonzero(s[:, 3] <= 1.0e-10 * s[:, 0])
    if bad.size:
        raise ValueError(f"HEX8 nodes do not span 3-D space in element(s) {bad[:8].tolist()}")
    return U[:, :, 4:]


def _kron_identity(H: np.ndarray) -> np.ndarray:
    return np.einsum("eak,ij->eaikj", H, np.eye(3)).reshape(H.shape[0], 24, 12)


def affine_complement_basis(X: np.ndarray) -> np.ndarray:
    """Orthonormal basis Q = H (x) I_3 (n, 24, 12) of the nodal fields orthogonal to the affine fields."""
    return _kron_identity(affine_complement_modes(X))


def hourglass_stiffness_matrix(basis: np.ndarray, stabilisation: np.ndarray) -> np.ndarray:
    """K_h = Q A Q^T (n, 24, 24) from the factors; host checks only (the integrator never stores it)."""
    Q = _kron_identity(np.asarray(basis, dtype=np.float64).reshape(-1, 8, 4))
    A = np.asarray(stabilisation, dtype=np.float64).reshape(-1, 12, 12)
    return np.einsum("eik,ekl,ejl->eij", Q, A, Q)


def pack_symmetric(A: np.ndarray) -> np.ndarray:
    """Upper triangle of (n, 12, 12) row by row, (n, 78): entry (r, c), r <= c, at r*12 - r(r-1)/2 + c - r."""
    rows, cols = np.triu_indices(12)
    return np.ascontiguousarray(np.asarray(A, dtype=np.float64)[:, rows, cols])


def _hourglass_chunk(X: np.ndarray, geom: Hex8MeanGeometry, shear_modulus: float):
    H = affine_complement_modes(X)
    Q = _kron_identity(H)
    B_g = strain_operator(geom.point_gradients)  # (n, g, 6, 24)
    B_bar = strain_operator(geom.mean_gradients)  # (n, 6, 24)
    D = np.einsum("egij,ejk->egik", B_g - B_bar[:, None], Q)  # (n, g, 6, 12)
    MC_dev = 2.0 * shear_modulus * (VOIGT_METRIC @ DEVIATORIC_PROJECTOR)
    A = np.einsum("eg,egik,il,eglm->ekm", geom.point_weights, D, MC_dev, D)
    A = 0.5 * (A + np.swapaxes(A, 1, 2))
    eig = np.linalg.eigvalsh(A)
    coercivity = eig[:, 0] / eig[:, -1]
    return H, A, coercivity


def hex8_hourglass_stiffness(X: np.ndarray, shear_modulus: float) -> Hex8HourglassFactors:
    """Mean-gradient baseline and stabilisation factors (H, A) for every element of ``X`` (n, 8, 3).

    Raises ``ValueError`` for a non-positive shear modulus, a non-positive Jacobian at any
    2x2x2 point (see ``hex8_mean_geometry``), or a stabilisation matrix A that is not
    positive definite
    (lambda_min / lambda_max <= ``COERCIVITY_RTOL``): such cells are outside the supported
    geometry, and no eigenvalue is lifted to admit them.
    """
    mu = float(shear_modulus)
    if not np.isfinite(mu) or mu <= 0.0:
        raise ValueError(f"hourglass control needs a positive shear modulus, got {mu!r}")
    X = _as_batch(X)
    n = X.shape[0]
    basis = np.empty((n, 8, 4), dtype=np.float64)
    stab = np.empty((n, 12, 12), dtype=np.float64)
    gbar = np.empty((n, 8, 3), dtype=np.float64)
    vol = np.empty(n, dtype=np.float64)
    coer = np.empty(n, dtype=np.float64)
    for start in range(0, n, _CHUNK):
        stop = min(start + _CHUNK, n)
        Xc = X[start:stop]
        geom = hex8_mean_geometry(Xc, element_offset=start)
        H, A, c = _hourglass_chunk(Xc, geom, mu)
        bad = np.flatnonzero(~(c > COERCIVITY_RTOL))
        if bad.size:
            raise ValueError(
                "hourglass stabilisation matrix is not positive definite in element(s) "
                f"{(bad[:8] + start).tolist()} (lambda_min/lambda_max = "
                f"{c[bad[:8]].tolist()}); the cell is outside the supported geometry"
            )
        basis[start:stop] = H
        stab[start:stop] = A
        gbar[start:stop] = geom.mean_gradients
        vol[start:stop] = geom.volume
        coer[start:stop] = c
    return Hex8HourglassFactors(basis, stab, gbar, vol, coer)


def hex8_stabilised_max_frequency_squared(
    X: np.ndarray, factors: Hex8HourglassFactors, stiffness_voigt: np.ndarray, density: float
) -> np.ndarray:
    """Per-element omega_max^2 = lambda_max(K_e) / m_e of the stabilised one-point HEX8, shape (n,).

    ``K_e = V0 Bbar^T M C Bbar + Q A Q^T`` at the reference state with ``stiffness_voigt`` the
    tensorial-Voigt C, and ``m_e = density |det J(0)|`` the nodal mass of the one-point HRZ
    lumping used by the integrators. By Irons' theorem the assembled lumped system's largest
    frequency is bounded by the largest element value, so ``2 / omega_max`` is a stable
    central-difference step.
    """
    X = _as_batch(X)
    C = np.asarray(stiffness_voigt, dtype=np.float64)
    dN0 = hex8_natural_gradients(np.zeros(3))[0]
    out = np.empty(X.shape[0], dtype=np.float64)
    for start in range(0, X.shape[0], _CHUNK):
        stop = min(start + _CHUNK, X.shape[0])
        Bbar = strain_operator(factors.mean_gradients[start:stop])
        K = np.einsum("e,eki,kl,elj->eij", factors.volume[start:stop], Bbar, VOIGT_METRIC @ C, Bbar)
        K += hourglass_stiffness_matrix(
            factors.basis[start:stop], factors.stabilisation[start:stop]
        )
        mass = float(density) * np.abs(np.linalg.det(np.einsum("eai,aj->eij", X[start:stop], dN0)))
        out[start:stop] = np.linalg.eigvalsh(0.5 * (K + np.swapaxes(K, 1, 2)))[:, -1] / mass
    return out
