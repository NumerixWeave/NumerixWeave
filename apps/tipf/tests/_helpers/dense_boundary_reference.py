"""First-principles NumPy references for boundary-condition tests.

Per-face neighbor folding (periodic wrap / Neumann clamp / Dirichlet inward
reflect), the dense Helmholtz ``H = I + coeff·(-∇²_h)`` from the axial
stencil, and hand-eliminated Dirichlet solves. Written independently of the
tipf runtime so references cannot inherit its bugs.
"""

from __future__ import annotations

from typing import Any

import numpy as np

FACE_NAMES_2D = ("x_min", "x_max", "y_min", "y_max")
FACE_NAMES_3D = (*FACE_NAMES_2D, "z_min", "z_max")
_AXIS_OF = {"x": 0, "y": 1, "z": 2}


def face_names(ndim: int) -> tuple[str, ...]:
    return FACE_NAMES_2D if ndim == 2 else FACE_NAMES_3D


def face_kinds(face_specs: dict[str, tuple[str, Any]]) -> dict[str, str]:
    """``{face: (kind, value)}`` -> ``{face: kind}``."""
    return {face: kind for face, (kind, _value) in face_specs.items()}


def fold(coord: int, n: int, kind_min: str, kind_max: str) -> int:
    """Fold an out-of-range index by the face rule (Dirichlet reflects inward)."""
    if coord < 0:
        if kind_min == "periodic":
            return n + coord
        if kind_min == "neumann":
            return 0
        return -coord
    if coord >= n:
        if kind_max == "periodic":
            return coord - n
        if kind_max == "neumann":
            return n - 1
        return 2 * (n - 1) - coord
    return coord


def assemble_dense_helmholtz(
    shape: tuple[int, ...],
    dx: float,
    coeff: float,
    face_kinds: dict[str, str],
) -> np.ndarray:
    """Dense ``H = I + coeff·(-∇²_h)``; a Neumann-clamped arm folds onto the diagonal."""
    ndim = len(shape)
    n_total = int(np.prod(shape))
    inv_dx2 = 1.0 / (dx * dx)
    a_mat = np.zeros((n_total, n_total), dtype=np.float64)
    kmin = [face_kinds[f"{ax}_min"] for ax in ("x", "y", "z")[:ndim]]
    kmax = [face_kinds[f"{ax}_max"] for ax in ("x", "y", "z")[:ndim]]
    for index in np.ndindex(*shape):
        p = int(np.ravel_multi_index(index, shape))
        a_mat[p, p] += 2.0 * ndim * inv_dx2
        for axis in range(ndim):
            for offset in (-1, 1):
                neighbor = list(index)
                neighbor[axis] = fold(index[axis] + offset, shape[axis], kmin[axis], kmax[axis])
                q = int(np.ravel_multi_index(tuple(neighbor), shape))
                a_mat[p, q] += -inv_dx2
    return np.eye(n_total, dtype=np.float64) + coeff * a_mat


def numpy_g_and_mask(
    shape: tuple[int, ...],
    components: int,
    face_specs: dict[str, tuple[str, Any]],
) -> tuple[np.ndarray, np.ndarray]:
    """Prescribed field ``g`` and free mask (1 = free) from face policies alone.

    Slabs are written in face order, so a corner shared by two Dirichlet faces
    takes the later face's value.
    """
    ndim = len(shape)
    free_mask = np.ones(shape, dtype=np.int32)
    g_full = np.zeros((*shape, components), dtype=np.float64)
    for face in face_names(ndim):
        kind, value = face_specs[face]
        if kind != "dirichlet":
            continue
        axis = _AXIS_OF[face[0]]
        slab: list[Any] = [slice(None)] * ndim
        slab[axis] = 0 if face.endswith("min") else shape[axis] - 1
        free_mask[tuple(slab)] = 0
        g_full[(*slab, slice(None))] = np.asarray(value, dtype=np.float64)
    return (g_full[..., 0] if components == 1 else g_full), free_mask


def dense_dirichlet_elimination(
    h_mat: np.ndarray,
    b_flat: np.ndarray,
    free_flat: np.ndarray,
    g_flat: np.ndarray,
    *,
    hg_sign: float = -1.0,
) -> np.ndarray:
    """Solve ``H φ = b`` with ``φ_C = g_C`` and ``H_FF φ_F = b_F + hg_sign·H_FC g_C``.

    ``hg_sign = -1`` is the correct elimination; ``+1`` is the wrong-sign
    discriminator.
    """
    free = free_flat == 1
    con = ~free
    rhs = b_flat[free] + hg_sign * (h_mat[np.ix_(free, con)] @ g_flat[con])
    phi = np.empty_like(b_flat)
    phi[free] = np.linalg.solve(h_mat[np.ix_(free, free)], rhs)
    phi[con] = g_flat[con]
    return phi
