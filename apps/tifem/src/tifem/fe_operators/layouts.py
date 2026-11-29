"""Nodal DOF layouts (:class:`LayoutSpec`, :class:`BlockLayout`) and gather/scatter kernels.

Fields are indexed by node/grid indices; kernels write into preallocated outputs.
"""

from dataclasses import dataclass

import taichi as ti


@ti.kernel
def gather_kernel(global_vec: ti.template(), offset: int, out_block: ti.template()):
    """Copy ``global_vec[offset:offset+n]`` into preallocated ``out_block``."""
    for i in range(out_block.shape[0]):
        out_block[i] = global_vec[offset + i]


@ti.kernel
def scatter_set_kernel(in_block: ti.template(), offset: int, global_vec: ti.template()):
    """Write ``in_block`` into ``global_vec`` starting at ``offset``."""
    for i in range(in_block.shape[0]):
        global_vec[offset + i] = in_block[i]


@ti.kernel
def scatter_add_kernel(in_block: ti.template(), offset: int, global_vec: ti.template()):
    """Add ``in_block`` into ``global_vec`` starting at ``offset``."""
    for i in range(in_block.shape[0]):
        global_vec[offset + i] += in_block[i]


@dataclass
class BlockLayout:
    """Per-field :class:`LayoutSpec` lookup for a coupled multi-field system."""

    fields: dict[str, "LayoutSpec"]

    @staticmethod
    def from_fields(fields: dict[str, "LayoutSpec"]) -> "BlockLayout":
        """Create a BlockLayout from per-field layout specs."""
        return BlockLayout(fields=dict(fields))

    def field_names(self) -> list[str]:
        """Get list of field names in order."""
        return list(self.fields.keys())

    def layout(self, name: str) -> "LayoutSpec":
        """Get layout spec for field."""
        return self.fields[name]

    def build_fields(self, dtype=ti.f64) -> dict[str, ti.Field]:
        """Allocate one Taichi field per layout spec."""
        return {name: spec.build_field(dtype=dtype) for name, spec in self.fields.items()}


@dataclass
class LayoutSpec:
    """Nodal layout descriptor; ``dims`` has ``ndim`` (1-3) index axes, ``kind`` is scalar/vector/matrix."""

    ndim: int
    dims: tuple[int, ...]
    kind: str
    vec_dim: int = 1
    mat_n: int = 1
    mat_m: int = 1

    def __post_init__(self) -> None:
        if self.ndim not in (1, 2, 3):
            raise ValueError("ndim must be 1, 2, or 3")
        if len(self.dims) != self.ndim:
            raise ValueError("dims length must match ndim")
        if self.kind not in ("scalar", "vector", "matrix"):
            raise ValueError("kind must be 'scalar', 'vector', or 'matrix'")
        if self.kind == "vector" and self.vec_dim < 1:
            raise ValueError("vec_dim must be >= 1 for vector fields")
        if self.kind == "matrix" and (self.mat_n < 1 or self.mat_m < 1):
            raise ValueError("mat_n and mat_m must be >= 1 for matrix fields")

    def axes(self):
        """Return Taichi axes for the layout."""
        if self.ndim == 3:
            return ti.ijk
        if self.ndim == 2:
            return ti.ij
        return ti.i

    def build_field(self, dtype=ti.f64) -> ti.Field:
        """Allocate a Taichi field matching this layout."""
        if self.kind == "scalar":
            return ti.field(dtype=dtype, shape=self.dims)
        if self.kind == "vector":
            return ti.Vector.field(self.vec_dim, dtype=dtype, shape=self.dims)
        return ti.Matrix.field(self.mat_n, self.mat_m, dtype=dtype, shape=self.dims)
