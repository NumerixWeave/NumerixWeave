"""Systems of several named fields: layout, vector and operator (experimental, f64).

* :class:`BlockField` / :class:`BlockLayout`: the fields of the system, each with its own grid
  shape and number of components, and their place in one flat vector of degrees of freedom.
* :class:`BlockVector`: one Taichi field per block.
* :class:`BlockOperator`: the residual, the product with each block of the tangent and, when
  the caller can assemble it, the CSR matrix of the whole system.

Nothing here knows an equation or a mesh. The caller supplies kernels on its own fields.
"""

# No `from __future__ import annotations`: Taichi reads kernel annotations at runtime.

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import taichi as ti

from ..linear import LayoutSpec, NpCSR, as_npcsr
from ..linear.sparse_direct import _point_index
from ..utils.snode_trees import finalize_tree

__all__ = ["BlockField", "BlockLayout", "BlockOperator", "BlockVector"]


@dataclass(frozen=True)
class BlockField:
    """One field of a block system.

    Args:
        name: key of the field in every mapping of the block classes.
        dims: grid shape, one to three axes.
        ncomp: components of a ``ti.Vector.field``; 0 for a scalar field.
    """

    name: str
    dims: tuple[int, ...]
    ncomp: int = 0

    def __post_init__(self):
        dims = tuple(int(d) for d in self.dims)
        if not 1 <= len(dims) <= 3 or min(dims) < 1:
            raise ValueError(f"BlockField {self.name!r}: dims must be 1 to 3 positive sizes")
        if int(self.ncomp) < 0:
            raise ValueError(f"BlockField {self.name!r}: ncomp must be >= 0")
        object.__setattr__(self, "dims", dims)
        object.__setattr__(self, "ncomp", int(self.ncomp))

    @property
    def components(self) -> int:
        """Values per grid point."""
        return max(self.ncomp, 1)

    @property
    def points(self) -> int:
        """Grid points."""
        return int(np.prod(self.dims))


class BlockLayout:
    """Order of the degrees of freedom of several fields in one flat vector.

    Component ``c`` at grid point ``p`` (row-major over the field's ``dims``) has the index
    ``offset + p * stride + c``.

    Args:
        fields: the fields, in block order; the names must differ.
        interleaved: ``False`` puts the fields one after the other. ``True`` groups the values
            of one point, as a finite element matrix with several values per node does; every
            field then needs the same number of points.
    """

    def __init__(self, fields: Sequence[BlockField], interleaved: bool = False):
        self.fields = {f.name: f for f in fields}
        if not fields or len(self.fields) != len(fields):
            raise ValueError("BlockLayout needs at least one field and distinct names")
        self.names = tuple(self.fields)
        self.interleaved = bool(interleaved)
        if self.interleaved and len({f.points for f in fields}) != 1:
            raise ValueError("BlockLayout: interleaved fields need the same number of points")
        width = sum(f.components for f in fields)
        self._offset, self._stride = {}, {}
        start = 0
        for f in fields:
            self._offset[f.name] = start
            self._stride[f.name] = width if self.interleaved else f.components
            start += f.components if self.interleaved else f.components * f.points
        self.size = sum(f.components * f.points for f in fields)

    def offset(self, name: str) -> int:
        """Flat index of the first value of ``name``."""
        return self._offset[name]

    def stride(self, name: str) -> int:
        """Distance in the flat vector between two consecutive points of ``name``."""
        return self._stride[name]

    def dofs(self, name: str) -> np.ndarray:
        """Flat indices of ``name``, shape ``(points, components)``."""
        f = self.fields[name]
        points = np.arange(f.points, dtype=np.int64)[:, None] * self._stride[name]
        return self._offset[name] + points + np.arange(f.components)[None, :]

    def flat_layout(self) -> LayoutSpec:
        """Layout of the flat vector, for the linear solvers."""
        return LayoutSpec(ndim=1, dims=(self.size,), kind="scalar")


@ti.kernel
def _pack(
    flat: ti.template(), f: ti.template(), offset: ti.i32, stride: ti.i32, ncomp: ti.template()
):
    for I in ti.grouped(f):
        k = offset + _point_index(I, ti.static(f.shape)) * stride
        if ti.static(ncomp == 0):
            flat[k] = f[I]
        else:
            for c in ti.static(range(ncomp)):
                flat[k + c] = f[I][c]


@ti.kernel
def _unpack(
    f: ti.template(), flat: ti.template(), offset: ti.i32, stride: ti.i32, ncomp: ti.template()
):
    for I in ti.grouped(f):
        k = offset + _point_index(I, ti.static(f.shape)) * stride
        if ti.static(ncomp == 0):
            f[I] = flat[k]
        else:
            for c in ti.static(range(ncomp)):
                f[I][c] = flat[k + c]


@ti.kernel
def _add_into(y: ti.template(), x: ti.template()):
    for I in ti.grouped(y):
        y[I] += x[I]


class BlockVector:
    """One Taichi field per block of a layout.

    Args:
        layout: the block layout.
        fields: existing fields by name, used in place. Omitted: new f64 fields.

    Raises:
        ValueError: ``fields`` misses a block, or a field has another shape or component count.
    """

    def __init__(self, layout: BlockLayout, fields: Mapping[str, object] | None = None):
        self.layout = layout
        if fields is None:
            fields = self._allocate(layout)
        elif set(fields) != set(layout.names):
            raise ValueError(f"BlockVector needs the fields {layout.names}, got {tuple(fields)}")
        self._fields = {name: fields[name] for name in layout.names}
        for name, f in self._fields.items():
            spec = layout.fields[name]
            ncomp = int(getattr(f, "n", 0) or 0)
            if tuple(f.shape) != spec.dims or ncomp != spec.ncomp:
                raise ValueError(
                    f"BlockVector: field {name!r} has shape {tuple(f.shape)} and {ncomp} "
                    f"components; the layout has {spec.dims} and {spec.ncomp}"
                )

    @staticmethod
    def _allocate(layout: BlockLayout) -> dict:
        builder = ti.FieldsBuilder()
        fields = {}
        for name, spec in layout.fields.items():
            f = ti.Vector.field(spec.ncomp, ti.f64) if spec.ncomp else ti.field(ti.f64)
            builder.dense(ti.axes(*range(len(spec.dims))), spec.dims).place(f)
            fields[name] = f
        finalize_tree(builder)
        return fields

    def __getitem__(self, name: str):
        return self._fields[name]

    def fill(self, value: float) -> None:
        """Set every value of every field."""
        for f in self._fields.values():
            f.fill(value)

    def to_flat(self, flat) -> None:
        """Copy every field into the flat scalar field ``flat``."""
        for name, f in self._fields.items():
            _pack(
                flat, f, self.layout.offset(name), self.layout.stride(name),
                self.layout.fields[name].ncomp,
            )  # fmt: skip

    def from_flat(self, flat) -> None:
        """Copy the flat scalar field ``flat`` into every field."""
        for name, f in self._fields.items():
            _unpack(
                f, flat, self.layout.offset(name), self.layout.stride(name),
                self.layout.fields[name].ncomp,
            )  # fmt: skip


class BlockOperator:
    """Residual and tangent of a system ``R(x) = 0`` over the fields of ``layout``.

    Args:
        layout: the block layout.
        residual: ``residual(R, x)`` writes the residual at ``x``; both are
            :class:`BlockVector`. It must change neither ``x`` nor the coefficients that
            ``linearize`` set, which may belong to another state.
        blocks: ``{(row, column): apply}``; ``apply(y, v)`` overwrites the field ``y`` of
            ``row`` with the block times the field ``v`` of ``column``. A missing pair is a
            zero block.
        linearize: ``linearize(x)`` updates the coefficients the blocks and the matrix use.
        csr: callable that returns the assembled matrix of the whole system, a CSR in the flat
            order of ``layout``, without constraints. Its pattern must not change; a zero value
            stays stored.
        device_source: the same matrix as a device source (see
            :meth:`~tisolvers.linear.SparseDirectSolver.set_device_source`), whose
            ``refresh()`` writes every value again.
    """

    def __init__(
        self,
        layout: BlockLayout,
        *,
        residual: Callable[[BlockVector, BlockVector], None],
        blocks: Mapping[tuple[str, str], Callable],
        linearize: Callable[[BlockVector], None] | None = None,
        csr: Callable[[], object] | None = None,
        device_source=None,
    ):
        unknown = {n for pair in blocks for n in pair} - set(layout.names)
        if unknown:
            raise ValueError(f"BlockOperator: unknown fields {sorted(unknown)} in blocks")
        self.layout = layout
        self.residual = residual
        self.linearize = linearize if linearize is not None else (lambda x: None)
        self.csr_provider = csr
        self.device_source = device_source
        self._blocks = dict(blocks)
        self._part = BlockVector(layout)

    def apply_block(self, row: str, column: str, y, v) -> None:
        """``y = K[row, column] v`` for the fields ``y`` and ``v``; zero for a missing block."""
        apply = self._blocks.get((row, column))
        if apply is None:
            y.fill(0.0)
        else:
            apply(y, v)

    def apply(self, y: BlockVector, v: BlockVector) -> None:
        """``y = K v``."""
        for row in self.layout.names:
            self.apply_block(row, row, y[row], v[row])
            for column in self.layout.names:
                if column != row and (row, column) in self._blocks:
                    self.apply_block(row, column, self._part[row], v[column])
                    _add_into(y[row], self._part[row])

    @property
    def has_matrix(self) -> bool:
        """Whether the whole matrix can be assembled."""
        return self.csr_provider is not None or self.device_source is not None

    def csr(self):
        """The assembled matrix of the last :attr:`linearize`, as a host CSR.

        Raises:
            RuntimeError: neither ``csr`` nor ``device_source`` was given.
        """
        if self.csr_provider is not None:
            return self.csr_provider()
        source = self.device_source
        if source is None:
            raise RuntimeError("BlockOperator: no assembled matrix; pass csr= or device_source=")
        source.refresh()
        return NpCSR(
            (source.values.to_numpy(), source.indices, source.indptr), shape=tuple(source.shape)
        )

    def diagonal_scales(self) -> dict[str, float]:
        """``1 / sqrt(mean |K_ii|)`` of each field at the last :attr:`linearize`.

        With these scales the diagonal blocks of the scaled matrix have a mean diagonal of one.

        Raises:
            ValueError: a field has a zero or nonfinite mean diagonal.
        """
        diagonal = np.abs(as_npcsr(self.csr()).diagonal())
        scales = {}
        for name in self.layout.names:
            mean = float(np.mean(diagonal[self.layout.dofs(name)]))
            if not (np.isfinite(mean) and mean > 0.0):
                raise ValueError(f"BlockOperator: field {name!r} has the mean diagonal {mean!r}")
            scales[name] = mean**-0.5
        return scales
