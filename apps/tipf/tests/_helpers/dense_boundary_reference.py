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


def assemble_dense_variable_helmholtz(
    diffusivity: np.ndarray,
    dx: float,
    coeff: float,
    face_kinds: dict[str, str],
) -> np.ndarray:
    """Dense ``H = I - coeff·∇·(D ∇·)`` of the species update's conservative stencils.

    Every link of a cell to an axial or face-diagonal neighbour carries ``w·D_link``. In 2-D
    the weights are 2/3 (axial) and 1/6 (diagonal). A diagonal ``D_link`` is the mean ``Q`` of
    the four cells around the shared corner, an axial one ``(D_I + D_J + Q_1 + Q_2)/4`` with
    the two corners of the face. In 3-D the weights are 1/3 and 1/6 and ``D_link`` is the
    mean of the two cells.
    """
    shape = diffusivity.shape
    ndim = len(shape)
    axes = ("x", "y", "z")[:ndim]
    size = int(np.prod(shape))
    matrix = np.eye(size)

    def at(index: tuple[int, ...], offset: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(
            fold(index[d] + offset[d], shape[d], face_kinds[f"{a}_min"], face_kinds[f"{a}_max"])
            for d, a in enumerate(axes)
        )

    offsets = [o for o in np.ndindex(*(3,) * ndim) if sum(abs(v - 1) for v in o) in (1, 2)]
    for index in np.ndindex(*shape):
        row = int(np.ravel_multi_index(index, shape))
        for raw in offsets:
            offset = tuple(int(v) - 1 for v in raw)
            diagonal = sum(map(abs, offset)) == 2
            here, there = diffusivity[index], diffusivity[at(index, offset)]
            if ndim == 3:
                weight, link = (1 / 6 if diagonal else 1 / 3), 0.5 * (here + there)
            else:

                def corner(sx: int, sy: int, index: tuple[int, ...] = index) -> float:
                    cells = ((0, 0), (sx, 0), (0, sy), (sx, sy))
                    return float(np.mean([diffusivity[at(index, cell)] for cell in cells]))

                if diagonal:
                    weight, link = 1 / 6, corner(*offset)
                else:
                    ends = (1, -1)
                    if offset[0]:
                        corners = [corner(offset[0], end) for end in ends]
                    else:
                        corners = [corner(end, offset[1]) for end in ends]
                    weight, link = 2 / 3, 0.25 * (here + there + sum(corners))
            column = int(np.ravel_multi_index(at(index, offset), shape))
            value = coeff * weight * link / dx**2
            matrix[row, row] += value
            matrix[row, column] -= value
    return matrix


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
