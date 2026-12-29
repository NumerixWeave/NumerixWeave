"""Dense reference for the largest stable step of small HEX8, HEX20, TET4 and TET10 blocks."""

from __future__ import annotations

import itertools

import numpy as np

from _helpers.parallel_family import _CORNERS, _HEX_EDGES, _TET_EDGES


def block(family: str, cells, *, jitter: float = 0.0, seed: int = 0):
    """``(points, connectivity)`` of a block of unit cubes, corners moved by up to ``jitter``.

    Each cube is one HEX8 or HEX20 element, or six TET4 or TET10 elements around its main
    diagonal. Mid-side nodes stay at the middle of their edge.
    """
    index = {ijk: n for n, ijk in enumerate(itertools.product(*(range(n + 1) for n in cells)))}
    points = np.array(list(index), dtype=float)
    points += np.random.default_rng(seed).uniform(-jitter, jitter, points.shape)
    points = points.tolist()
    middle: dict[tuple[int, int], int] = {}

    def mid(a, b):
        key = (min(a, b), max(a, b))
        if key not in middle:
            middle[key] = len(points)
            points.append(((np.array(points[a]) + np.array(points[b])) / 2.0).tolist())
        return middle[key]

    rows = []
    for cell in itertools.product(*map(range, cells)):
        corner = [index[tuple(np.add(cell, c).tolist())] for c in _CORNERS]
        if family in ("hex8", "hex20"):
            edges = _HEX_EDGES if family == "hex20" else ()
            rows.append(corner + [mid(corner[a], corner[b]) for a, b in edges])
            continue
        for order in itertools.permutations(range(3)):
            step = [0, 0, 0]
            path = [(0, 0, 0)]
            for axis in order:
                step[axis] = 1
                path.append(tuple(step))
            tet = [corner[_CORNERS.index(p)] for p in path]
            x = np.array([points[n] for n in tet])
            if np.linalg.det(x[1:] - x[0]) < 0:
                tet[1], tet[2] = tet[2], tet[1]
            edges = _TET_EDGES if family == "tet10" else ()
            rows.append(tet + [mid(tet[a], tet[b]) for a, b in edges])
    return np.array(points), np.array(rows, dtype=np.int64)


# A parallelepiped that allows less than the cube: extents and the shears xy, xz, yz.
SHEARED_EXTENTS = (1.0, 0.75, 0.5)
SHEARED_MAP = np.diag(SHEARED_EXTENTS) @ np.array([[1, 0, 0], [-1, 1, 0], [-0.5, -1, 1.0]])


def scaled_stiffness(points, connectivity, dN, weights, mass, lame, mu, *, deformed=None):
    """Dense ``M^-1/2 K M^-1/2`` of the free isotropic block from the element's Gauss tables.

    ``dN`` is ``(ngp, nverts, 3)``; ``lame`` and ``mu`` are numbers or one value per element. The
    eigenvalues are the squared frequencies. With ``deformed`` positions the gradients are taken
    there; the weights stay those of ``points``.
    """
    n = len(points)
    eye = np.eye(3)
    volumetric = np.einsum("ij,kl->ijkl", eye, eye)
    shear = np.einsum("ik,jl->ijkl", eye, eye) + np.einsum("il,jk->ijkl", eye, eye)
    lame, mu = (np.broadcast_to(value, len(connectivity)) for value in (lame, mu))
    K = np.zeros((n, 3, n, 3))
    for e, row in enumerate(connectivity):
        C = lame[e] * volumetric + mu[e] * shear
        for grad, weight in zip(dN, weights, strict=True):
            J = points[row].T @ grad
            J_now = J if deformed is None else deformed[row].T @ grad
            G = grad @ np.linalg.inv(J_now)
            block_K = weight * abs(np.linalg.det(J)) * np.einsum("aj,ijkl,bl->aibk", G, C, G)
            for a, node in enumerate(row):
                K[node, :, row, :] += block_K[a].transpose(1, 0, 2)
    s = np.repeat(np.asarray(mass, dtype=float) ** -0.5, 3)
    A = K.reshape(3 * n, 3 * n) * np.outer(s, s)
    return 0.5 * (A + A.T)
