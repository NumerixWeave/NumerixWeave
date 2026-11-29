"""Nodal Dirichlet BC handling via precomputed masks (1 = constrained, 0 = free).

Entry point: :class:`BCHandler`; the kernels apply homogeneous or prescribed values.
"""

from collections.abc import Iterable, Sequence

import numpy as np
import taichi as ti

from .layouts import LayoutSpec


@ti.kernel
def apply_bc_kernel_scalar(vec: ti.template(), bc_mask: ti.template()):
    """Zero the constrained entries of a nodal scalar field."""
    for I in ti.grouped(vec):
        if bc_mask[I] == 1:
            vec[I] = 0.0


@ti.kernel
def apply_bc_kernel_vector(vec: ti.template(), bc_mask: ti.template(), vec_dim: int):
    """Zero the constrained entries of a nodal vector field."""
    for I in ti.grouped(vec):
        if bc_mask[I] == 1:
            for d in range(vec_dim):
                vec[I][d] = 0.0


@ti.kernel
def apply_bc_kernel_prescribed_scalar(
    vec: ti.template(), bc_mask: ti.template(), bc_values: ti.template()
):
    """Write prescribed values into the constrained entries of a nodal scalar field."""
    for I in ti.grouped(vec):
        if bc_mask[I] == 1:
            vec[I] = bc_values[I]


@ti.kernel
def apply_bc_kernel_prescribed_vector(
    vec: ti.template(), bc_mask: ti.template(), bc_values: ti.template()
):
    """Write prescribed values into the constrained entries of a nodal vector field."""
    for I in ti.grouped(vec):
        if bc_mask[I] == 1:
            vec[I] = bc_values[I]


@ti.kernel
def set_prescribed_values_kernel(
    bc_values: ti.template(),
    indices: ti.template(),
    values: ti.template(),
    count: ti.i32,
):
    """Write ``values[i]`` to ``bc_values[indices[i]]`` for the first ``count`` entries.

    ``indices`` holds ints for 1-D layouts or ND index vectors otherwise; element
    types of ``values`` and ``bc_values`` must match.
    """
    for i in range(count):
        bc_values[indices[i]] = values[i]


class BCHandler:
    """Boundary-condition handler owning the constraint mask and optional prescribed values."""

    def __init__(self, layout: LayoutSpec, bc_nodes: Iterable[int | Sequence[int]], dtype=ti.f64):
        """Build the BC mask for ``bc_nodes`` (ints, or index tuples for ND layouts)."""
        self.layout = layout
        self.bc_nodes = [self._normalize_index(idx) for idx in bc_nodes]
        self.dtype = dtype

        self.bc_mask = ti.field(dtype=ti.i32, shape=layout.dims)
        self._build_bc_mask()

        self.bc_values: ti.Field | None = None
        self._prescribed_indices: ti.Field | None = None
        self._prescribed_values: ti.Field | None = None
        self._prescribed_count: int = 0
        self._numpy_dtype = np.float64 if self.dtype == ti.f64 else np.float32

    def _normalize_index(self, idx: int | Sequence[int]) -> int | tuple[int, ...]:
        if self.layout.ndim == 1:
            if not isinstance(idx, int):
                raise ValueError("Expected integer node index for 1D layout")
            return idx
        if isinstance(idx, int):
            raise ValueError("Expected tuple index for multi-D layout")
        idx_tuple = tuple(idx)
        if len(idx_tuple) != self.layout.ndim:
            raise ValueError("Index dimension does not match layout ndim")
        return idx_tuple

    def _validate_index(self, idx: int | tuple[int, ...]) -> None:
        if self.layout.ndim == 1:
            if not (0 <= idx < self.layout.dims[0]):
                raise ValueError(f"BC node {idx} out of range [0, {self.layout.dims[0]})")
            return
        for axis, dim in zip(idx, self.layout.dims):
            if not (0 <= axis < dim):
                raise ValueError(f"BC node {idx} out of range for dims {self.layout.dims}")

    def _build_bc_mask(self):
        """Build BC mask from node list."""
        bc_mask_np = np.zeros(self.layout.dims, dtype=np.int32)

        for node_id in self.bc_nodes:
            self._validate_index(node_id)
            bc_mask_np[node_id] = 1

        self.bc_mask.from_numpy(bc_mask_np)

    def _ensure_prescribed_buffers(self, count: int) -> None:
        if count == self._prescribed_count and self._prescribed_indices is not None:
            return
        if self.layout.ndim == 1:
            self._prescribed_indices = ti.field(dtype=ti.i32, shape=(count,))
        else:
            self._prescribed_indices = ti.Vector.field(
                self.layout.ndim, dtype=ti.i32, shape=(count,)
            )

        if self.layout.kind == "scalar":
            self._prescribed_values = ti.field(dtype=self.dtype, shape=(count,))
        elif self.layout.kind == "vector":
            self._prescribed_values = ti.Vector.field(
                self.layout.vec_dim, dtype=self.dtype, shape=(count,)
            )
        else:
            raise ValueError("BCHandler only supports scalar or vector layouts")

        self._prescribed_count = count

    def apply_bc_state(self, vec: ti.Field):
        """Zero the constrained DOFs (for increments and search directions)."""
        if self.layout.kind == "scalar":
            apply_bc_kernel_scalar(vec, self.bc_mask)
        elif self.layout.kind == "vector":
            apply_bc_kernel_vector(vec, self.bc_mask, self.layout.vec_dim)
        else:
            raise ValueError("BCHandler only supports scalar or vector layouts")

    def set_prescribed_values(self, prescribed_dict: dict):
        """Set prescribed BC values from ``{node: value}`` (scalar or per-component list)."""
        if self.bc_values is None:
            if self.layout.kind == "scalar":
                self.bc_values = ti.field(dtype=self.dtype, shape=self.layout.dims)
                self.bc_values.fill(0.0)
            elif self.layout.kind == "vector":
                self.bc_values = ti.Vector.field(
                    self.layout.vec_dim, dtype=self.dtype, shape=self.layout.dims
                )
                self.bc_values.fill(0.0)
            else:
                raise ValueError("BCHandler only supports scalar or vector layouts")

        bc_nodes_set = set(self.bc_nodes)
        node_keys = []
        value_list = []

        for node_id, values in prescribed_dict.items():
            node_key = self._normalize_index(node_id)
            if node_key not in bc_nodes_set:
                continue
            if self.layout.kind == "vector":
                if len(values) != self.layout.vec_dim:
                    raise ValueError(
                        f"Prescribed values for {node_key} must have length {self.layout.vec_dim}"
                    )
            node_keys.append(node_key)
            value_list.append(values)

        count = len(node_keys)
        if count == 0:
            return

        if self.layout.ndim > 1:
            for nk in node_keys:
                if not isinstance(nk, Sequence) or isinstance(nk, (str, bytes)):
                    raise TypeError(
                        f"Invalid node index {nk!r} for {self.layout.ndim}D layout: "
                        "expected a sequence of indices (e.g. a tuple)."
                    )
                if len(nk) != self.layout.ndim:
                    raise ValueError(
                        f"Invalid node index {nk!r}: expected {self.layout.ndim} indices, "
                        f"got {len(nk)}."
                    )

        self._ensure_prescribed_buffers(count)

        if self.layout.ndim == 1:
            indices_np = np.array(node_keys, dtype=np.int32)
        else:
            indices_np = np.array(node_keys, dtype=np.int32).reshape(count, self.layout.ndim)

        if self.layout.kind == "scalar":
            values_np = np.array(value_list, dtype=self._numpy_dtype)
        else:
            values_np = np.array(value_list, dtype=self._numpy_dtype).reshape(
                count, self.layout.vec_dim
            )

        self._prescribed_indices.from_numpy(indices_np)
        self._prescribed_values.from_numpy(values_np)

        set_prescribed_values_kernel(
            self.bc_values, self._prescribed_indices, self._prescribed_values, count
        )

    def apply_bc_prescribed(self, vec: ti.Field):
        """Set constrained DOFs to their prescribed values; ``RuntimeError`` if none were set."""
        if self.bc_values is None:
            raise RuntimeError("Prescribed BC values not set. Call set_prescribed_values() first.")

        if self.layout.kind == "scalar":
            apply_bc_kernel_prescribed_scalar(vec, self.bc_mask, self.bc_values)
        elif self.layout.kind == "vector":
            apply_bc_kernel_prescribed_vector(vec, self.bc_mask, self.bc_values)
        else:
            raise ValueError("BCHandler only supports scalar or vector layouts")
