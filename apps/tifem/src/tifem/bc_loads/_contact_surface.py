"""Mechanical boundary of a HEX20 mesh with cached face adjacency."""

from __future__ import annotations

import numpy as np

# HEX20 faces in the tifem / VTK hexahedron20 node order, each listed as a FaceQuad8:
# corners 0-3, then the mid-edge nodes of edges (0-1), (1-2), (2-3), (3-0).
_HEX20_FACES = np.array(
    [
        [0, 4, 7, 3, 16, 15, 19, 11],
        [1, 2, 6, 5, 9, 18, 13, 17],
        [0, 1, 5, 4, 8, 17, 12, 16],
        [2, 3, 7, 6, 10, 19, 14, 18],
        [0, 3, 2, 1, 11, 10, 9, 8],
        [4, 5, 6, 7, 12, 13, 14, 15],
    ],
    dtype=np.int64,
)


class Hex20ContactSurface:
    """Cache neighbors once; update exposure only beside changed mechanical elements.

    Face IDs are ``6 * element + local_face``. Pressure-only elements remain present.
    Nonmanifold faces are rejected rather than silently classified as boundary faces.
    """

    def __init__(self, connectivity: np.ndarray):
        self.conn = np.asarray(connectivity, dtype=np.int64).copy()
        if self.conn.ndim != 2 or self.conn.shape[1] != 20:
            raise ValueError("HEX20 contact requires connectivity with shape (Ne, 20)")
        faces = self.conn[:, _HEX20_FACES].reshape(-1, 8)
        _, inverse, counts = np.unique(
            np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True
        )
        if np.any(counts > 2):
            raise ValueError("Nonmanifold HEX20 face has more than two owners")
        self.neighbor = np.full(len(faces), -1, dtype=np.int64)
        order = np.argsort(inverse, kind="stable")
        starts = np.r_[0, np.cumsum(counts)[:-1]]
        pairs = starts[counts == 2]
        a, b = order[pairs], order[pairs + 1]
        self.neighbor[a], self.neighbor[b] = b, a
        self.present = np.ones(len(self.conn), dtype=bool)
        self._exposed = set(np.flatnonzero(self.neighbor < 0).tolist())

    def exposed(self, state: np.ndarray, *, pressure_only: bool = False) -> np.ndarray:
        """Sorted surviving owner IDs; state 1 is present only in pressure-only mode."""
        state = np.asarray(state)
        if state.shape != self.present.shape or not np.isin(state, [0, 1, 2]).all():
            raise ValueError("Invalid HEX20 erosion state")
        present = state != 2 if pressure_only else state == 0
        changed = np.flatnonzero(present != self.present)
        own = (6 * changed[:, None] + np.arange(6)).ravel()
        adjacent = self.neighbor[own]
        affected = np.unique(np.r_[own, adjacent[adjacent >= 0]])
        for face in affected:
            neighbor = self.neighbor[face]
            exposed = present[face // 6] and (neighbor < 0 or not present[neighbor // 6])
            if exposed:
                self._exposed.add(int(face))
            else:
                self._exposed.discard(int(face))
        self.present = present.copy()
        return np.array(sorted(self._exposed), dtype=np.int64)

    def wall_faces(
        self,
        state: np.ndarray,
        geometry: np.ndarray,
        comp: int,
        normal_sign: float,
        *,
        pressure_only: bool = False,
        max_angle: float = 80.0,
    ) -> np.ndarray:
        """Wall-facing exposed faces, oriented outward using current element centroids.

        Eligibility is independent of gap. Classification occurs on erosion refreshes;
        continuous reclassification under large rotations is outside this axial-wall model.
        """
        ids = self.exposed(state, pressure_only=pressure_only)
        if not len(ids):
            return np.empty((0, 8), dtype=np.int64)
        faces = self.conn[(ids // 6)[:, None], _HEX20_FACES[ids % 6]]
        points = np.asarray(geometry)[faces]
        # Quad8 tangents at the face center depend on opposite mid-edge nodes.
        normal = np.cross(points[:, 5] - points[:, 7], points[:, 6] - points[:, 4])
        outward = points.mean(axis=1) - np.asarray(geometry)[self.conn[ids // 6]].mean(axis=1)
        normal *= np.where(np.einsum("ij,ij->i", normal, outward) < 0, -1, 1)[:, None]
        length = np.linalg.norm(normal, axis=1)
        facing = normal_sign * normal[:, comp] < -np.cos(np.deg2rad(max_angle)) * length
        return faces[facing].copy()
