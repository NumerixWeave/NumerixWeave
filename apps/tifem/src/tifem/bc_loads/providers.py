"""Structural ``SurfaceLoadProvider`` protocol for surface-integral loads."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class SurfaceLoadProvider(Protocol):
    """Face geometry, quadrature and traction source for a surface-integral load."""

    def n_faces(self) -> int:
        """Return the total number of surface faces managed by this provider."""
        ...

    def face_nodes(self, face_id: int) -> np.ndarray:
        """Return the global node IDs for *face_id* as a 1-D integer array."""
        ...

    def n_qp(self, face_id: int) -> int:
        """Return the number of quadrature points on *face_id*."""
        ...

    def qp_weight(self, face_id: int, q: int) -> float:
        """Return the quadrature weight for point *q* on *face_id*."""
        ...

    def shape_N(self, face_id: int, q: int, a: int) -> float:
        """Return shape-function value ``N_a`` at quadrature point *q* on *face_id*."""
        ...

    def traction(self, face_id: int, q: int, state: object) -> np.ndarray:
        """Return the traction vector (length = spatial dim) at point *q* on *face_id*."""
        ...
