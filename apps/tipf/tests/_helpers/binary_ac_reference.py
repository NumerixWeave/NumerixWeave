"""NumPy backward-Euler residual and Jacobian product of the binary Allen-Cahn model.

Written from the model equation and the stencil coefficients, without tipf stepping code.
Cells outside the grid are folded back by the face rule of
:func:`dense_boundary_reference.fold`; Dirichlet cells are lifted as ``phi = g + P w`` and
have identity rows. All arrays are whole global grids in f64.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from dense_boundary_reference import face_kinds, fold, numpy_g_and_mask


def fold_tables(shape: tuple[int, ...], kinds: dict[str, str]) -> list[dict[int, np.ndarray]]:
    """Per axis, the index of the neighbour at offset -1, 0 and +1 of every cell."""
    return [
        {
            offset: np.array(
                [fold(i + offset, n, kinds[f"{ax}_min"], kinds[f"{ax}_max"]) for i in range(n)]
            )
            for offset in (-1, 0, 1)
        }
        for ax, n in zip("xyz", shape, strict=False)
    ]


def laplacian(phi: np.ndarray, dx: float, tables: list[dict[int, np.ndarray]]) -> np.ndarray:
    """The model's isotropic Laplacian: 9 points in 2-D, 19 points in 3-D."""
    ndim = phi.ndim
    total = np.zeros_like(phi)
    # Weights of the axial and the face-diagonal neighbours, times dx**2.
    axial, diagonal = (2.0 / 3.0, 1.0 / 6.0) if ndim == 2 else (1.0 / 3.0, 1.0 / 6.0)
    for offsets in np.ndindex(*(3,) * ndim):
        step = tuple(o - 1 for o in offsets)
        distance = sum(map(abs, step))
        if distance not in (1, 2):
            continue
        weight = axial if distance == 1 else diagonal
        neighbour = phi[np.ix_(*(t[o] for t, o in zip(tables, step, strict=True)))]
        total = total + weight * (neighbour - phi)
    return total / dx**2


class BackwardEulerReference:
    """``F(w) = P[phi - phi_n - dt rate(phi)] + (I - P) w`` with ``phi = g + P w``."""

    def __init__(
        self,
        shape: tuple[int, ...],
        faces: dict[str, tuple[str, Any]],
        phi_n: np.ndarray,
        *,
        dt: float,
        dx: float,
        mobility: float,
        kappa: float,
        well: float,
    ) -> None:
        self.tables = fold_tables(shape, face_kinds(faces))
        self.g, free = numpy_g_and_mask(shape, 1, faces)
        self.free = free.astype(np.float64)
        self.phi_n = np.asarray(phi_n, dtype=np.float64)
        self.dt, self.dx = dt, dx
        self.mobility, self.kappa, self.well = mobility, kappa, well

    def rate(self, phi: np.ndarray) -> np.ndarray:
        g_prime = 2.0 * phi * (1.0 - phi) * (1.0 - 2.0 * phi)
        lap = laplacian(phi, self.dx, self.tables)
        return self.mobility * (self.kappa * lap - self.well * g_prime)

    def residual(self, w: np.ndarray) -> np.ndarray:
        phi = self.g + self.free * w
        return self.free * (phi - self.phi_n - self.dt * self.rate(phi)) + (1.0 - self.free) * w

    def jacobian_product(self, w: np.ndarray, v: np.ndarray) -> np.ndarray:
        """``dF/dw(w) v``, exact."""
        phi = self.g + self.free * w
        dphi = self.free * v
        curvature = 2.0 - 12.0 * phi + 12.0 * phi**2
        drate = self.mobility * (
            self.kappa * laplacian(dphi, self.dx, self.tables) - self.well * curvature * dphi
        )
        return self.free * (dphi - self.dt * drate) + (1.0 - self.free) * v


def face_policy(kinds: dict[str, Any], ndim: int) -> dict[str, tuple[str, Any]]:
    """``{face: (kind, value list or None)}`` of a scenario's ``{axis or face: kind}`` table."""
    policy: dict[str, tuple[str, Any]] = {}
    for axis in "xyz"[:ndim]:
        for side in ("min", "max"):
            kind = kinds.get(f"{axis}_{side}", kinds.get(axis, "periodic"))
            policy[f"{axis}_{side}"] = (
                (kind[0], [kind[1]]) if isinstance(kind, tuple) else (kind, None)
            )
    return policy


__all__ = ["BackwardEulerReference", "face_policy", "fold_tables", "laplacian"]
