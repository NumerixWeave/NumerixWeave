"""NumPy reference: weighted-orthonormal coordinates for a small projector.

Entry point: :func:`independent_compatible_basis`. CPU-reference only;
device routes keep the projector on the Taichi device.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class CompatibleCoordinateBasis:
    """Weighted-orthonormal basis of one compatible mechanical subspace."""

    vectors: npt.NDArray[np.float64]
    weights: npt.NDArray[np.float64]

    def __post_init__(self) -> None:
        q = np.asarray(self.vectors, dtype=np.float64)
        w = np.asarray(self.weights, dtype=np.float64)
        if q.ndim != 2 or w.shape != (q.shape[0],):
            raise ValueError("basis vectors and diagonal metric have incompatible shapes")
        if not np.all(np.isfinite(q)) or not np.all(np.isfinite(w)) or np.any(w <= 0.0):
            raise ValueError("basis and metric weights must be finite; weights must be positive")
        object.__setattr__(self, "vectors", np.ascontiguousarray(q))
        object.__setattr__(self, "weights", np.ascontiguousarray(w))

    @property
    def dimension(self) -> int:
        return int(self.vectors.shape[1])

    def lift(self, coordinates: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Map independent coordinates to the full compatible field."""
        a = np.asarray(coordinates, dtype=np.float64)
        if a.shape != (self.dimension,):
            raise ValueError("coordinate vector has the wrong dimension")
        return self.vectors @ a

    def restrict(self, full_gradient: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Apply the weighted adjoint ``Q^T W`` to a full-space gradient."""
        g = np.asarray(full_gradient, dtype=np.float64)
        if g.shape != (self.vectors.shape[0],):
            raise ValueError("full gradient has the wrong dimension")
        return self.vectors.T @ (self.weights * g)

    def project(self, value: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Apply ``Q Q^T W`` without forming another dense projector."""
        x = np.asarray(value, dtype=np.float64)
        if x.shape != (self.vectors.shape[0],):
            raise ValueError("full vector has the wrong dimension")
        return self.vectors @ self.restrict(x)


def independent_compatible_basis(
    projector: npt.ArrayLike,
    *,
    weights: npt.ArrayLike | None = None,
    atol: float = 1.0e-11,
) -> CompatibleCoordinateBasis:
    """Columns ``Q`` with ``Q^T W Q = I`` and ``Q Q^T W = projector`` (``W = diag(weights)``).

    Raises ``ValueError`` unless ``projector`` is idempotent and self-adjoint in ``W``.
    """
    p = np.asarray(projector, dtype=np.float64)
    if p.ndim != 2 or p.shape[0] != p.shape[1]:
        raise ValueError("projector must be a square matrix")
    if not np.isfinite(atol) or atol <= 0.0:
        raise ValueError("atol must be finite and positive")
    if not np.all(np.isfinite(p)):
        raise ValueError("projector must be finite")
    n = p.shape[0]
    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != (n,) or not np.all(np.isfinite(w)) or np.any(w <= 0.0):
        raise ValueError("weights must be a finite positive diagonal metric")
    scale = max(1.0, float(np.linalg.norm(p, ord=2)))
    if np.linalg.norm(p @ p - p, ord=2) > atol * scale:
        raise ValueError("projector is not idempotent")
    wp = w[:, None] * p
    if np.linalg.norm(wp - wp.T, ord=2) > atol * max(1.0, float(np.linalg.norm(wp, 2))):
        raise ValueError("projector is not self-adjoint in the supplied metric")

    root_w = np.sqrt(w)
    transformed = root_w[:, None] * p / root_w[None, :]
    transformed = 0.5 * (transformed + transformed.T)
    eigenvalues, eigenvectors = np.linalg.eigh(transformed)
    if np.any((eigenvalues > atol) & (eigenvalues < 1.0 - atol)):
        raise ValueError("projector spectrum contains a non-projector eigenvalue")
    keep = eigenvalues >= 0.5
    u = eigenvectors[:, keep]
    q = u / root_w[:, None]

    # Eigenvector signs are arbitrary; fix each by its largest-magnitude row.
    for column in range(q.shape[1]):
        pivot = int(np.argmax(np.abs(q[:, column])))
        if q[pivot, column] < 0.0:
            q[:, column] *= -1.0
    basis = CompatibleCoordinateBasis(q, w)
    reconstructed = basis.vectors @ (basis.vectors.T * w[None, :])
    if not np.allclose(reconstructed, p, rtol=0.0, atol=10.0 * atol):
        raise ValueError("independent basis does not reconstruct the projector")
    return basis
