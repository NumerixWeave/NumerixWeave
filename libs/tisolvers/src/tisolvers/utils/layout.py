import operator
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import taichi as ti

Kind = Literal["scalar", "vector", "matrix"]


def float_dtype(dtype: Any):
    """``ti.f32`` or ``ti.f64`` for a Taichi or NumPy single or double float type.

    Accepts ``ti.f32``, ``ti.f64``, ``np.float32``, ``np.float64`` and their
    ``np.dtype`` objects or names. Anything else raises: half precision, integers and
    complex types have no solver arithmetic here.

    Raises:
        TypeError: ``dtype`` is not a 32- or 64-bit float type.
    """
    if dtype is None:
        raise TypeError("expected a 32- or 64-bit float dtype, got None")
    if dtype == ti.f32:
        return ti.f32
    if dtype == ti.f64:
        return ti.f64
    try:
        np_dtype = np.dtype(dtype)
    except TypeError:
        np_dtype = None
    if np_dtype == np.float32:
        return ti.f32
    if np_dtype == np.float64:
        return ti.f64
    raise TypeError(f"expected a 32- or 64-bit float dtype, got {dtype!r}")


@dataclass
class Layout:
    """Grid layout of a solver unknown (scalar, vector or square-matrix per point)."""

    ndim: int  # 1, 2 or 3
    dims: tuple[int, ...]
    kind: Kind
    vec_dim: int = 1
    mat_dim: int = 1  # square: mat_dim x mat_dim

    @classmethod
    def scalar(
        cls, ndim: int, dims: tuple[int, ...], vec_dim: int = 1, mat_dim: int = 1
    ) -> "Layout":
        """Layout with ``kind="scalar"``."""
        return cls(ndim=ndim, dims=dims, kind="scalar", vec_dim=vec_dim, mat_dim=mat_dim)

    @classmethod
    def from_components(cls, dims: tuple[int, ...], components: tuple[int, ...]) -> "Layout":
        """Layout for a grid of shape ``dims`` with per-point component shape ``components``.

        ``()`` is a scalar, ``(n,)`` a vector of ``n`` and ``(n, n)`` a square matrix;
        every ``n`` must be at least 1. ``dims`` has 1 to 3 positive extents.

        Raises:
            ValueError: an unsupported component shape (rank 3 or more, a rectangular
                matrix, an extent below 1) or bad ``dims``.
        """
        dims = tuple(operator.index(d) for d in dims)
        if not 1 <= len(dims) <= 3 or any(d < 1 for d in dims):
            raise ValueError(f"dims must have 1 to 3 positive extents, got {dims}")
        comps = tuple(operator.index(c) for c in components)
        if any(c < 1 for c in comps):
            raise ValueError(f"component extents must be >= 1, got {comps}")
        if comps == ():
            return cls(ndim=len(dims), dims=dims, kind="scalar")
        if len(comps) == 1:
            return cls(ndim=len(dims), dims=dims, kind="vector", vec_dim=comps[0])
        if len(comps) == 2 and comps[0] == comps[1]:
            return cls(ndim=len(dims), dims=dims, kind="matrix", mat_dim=comps[0])
        raise ValueError(f"components must be (), (n,) or (n, n), got {comps}")

    def axes(self):
        """Return appropriate Taichi axes for this layout."""
        if self.ndim == 1:
            return ti.i
        elif self.ndim == 2:
            return ti.ij
        elif self.ndim == 3:
            return ti.ijk
        else:
            raise ValueError(f"Unsupported number of dimensions: {self.ndim}. Must be 1, 2, or 3.")

    def total_dof(self) -> int:
        """Total degrees of freedom: grid points times components per point."""
        spatial = 1
        for d in self.dims:
            spatial *= d

        if self.kind == "scalar":
            return spatial
        elif self.kind == "vector":
            return spatial * self.vec_dim
        elif self.kind == "matrix":
            return spatial * self.mat_dim * self.mat_dim
        else:
            raise ValueError(f"Unknown layout kind: {self.kind}")
