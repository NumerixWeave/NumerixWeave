from dataclasses import dataclass
from typing import Literal

import taichi as ti

Kind = Literal["scalar", "vector", "matrix"]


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
