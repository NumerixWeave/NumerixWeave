"""Bounded copies of a slab field's owned planes to the host, for output.

``field.to_numpy()`` copies the whole storage of a field, and on a GPU Taichi first stages it
in a device temporary of the same size, which can exhaust device memory on a large slab. Output therefore never calls it on a
slab field. :class:`OwnedFieldExtractor` instead moves the owned planes in chunks through
the :mod:`tidist.pack` plane kernels into one host buffer of at most ``chunk_bytes`` (at
least one plane). Taichi passes a NumPy buffer to a kernel through a device temporary of
the buffer's size, so the buffer size bounds both the host and the device staging.

Two chunkings, matching the two file orders:

- :meth:`OwnedFieldExtractor.x_chunks` takes blocks of whole owned x planes: C order of the
  global array (x slowest), the order of NPZ shards and handoff archives;
- :meth:`OwnedFieldExtractor.last_axis_chunks` takes blocks of planes normal to the last
  spatial axis (z in 3-D, y in 2-D) and keeps their owned x rows: the order of VTI cell data,
  where x is fastest.

Every buffer the extractor allocates is recorded per purpose (``dump``, ``vti``,
``handoff``), with its shape, dtype and bytes; :meth:`OwnedFieldExtractor.plan` gives the
same numbers before anything is allocated, for the rank's allocation records.

A field may be storage-shaped (``grid.d_size``, owned planes after the ghost planes) or
owned-shaped (x extent other than ``grid.d_size[0]``, owned planes first); the transverse
extents must be the grid's.
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from tidist import pack

#: Default staging budget per buffer, 256 MiB (plan §6, bounded staging).
DEFAULT_CHUNK_BYTES = 256 * 2**20
#: Environment variable overriding :data:`DEFAULT_CHUNK_BYTES` (bytes, positive integer).
CHUNK_BYTES_ENV = "NW_TIPF_OUTPUT_CHUNK_BYTES"


def array_component_shape(field: Any) -> tuple[int, ...]:
    """The component axes of ``field.to_numpy()``: ``()``, ``(n,)`` or ``(n, m)``.

    Taichi's ``to_numpy`` drops the column axis of an ``n x 1`` matrix field (KKS ``c_i``
    with one species is ``(..., n_phases)``), so the serial archives have that shape; output
    shards and manifests follow it. The element order is the same either way.
    """
    shape = pack.component_shape(field)
    if len(shape) == 2 and shape[1] == 1:
        return (shape[0],)
    return shape


def chunk_bytes_from_environment() -> int:
    """The staging budget: :data:`CHUNK_BYTES_ENV` if set, else :data:`DEFAULT_CHUNK_BYTES`.

    Raises:
        ValueError: the variable is not a positive integer.
    """
    text = os.environ.get(CHUNK_BYTES_ENV)
    if text is None or not text.strip():
        return DEFAULT_CHUNK_BYTES
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value <= 0:
        raise ValueError(f"{CHUNK_BYTES_ENV} must be a positive integer of bytes, got {text!r}.")
    return value


@dataclass(frozen=True)
class StagingBuffer:
    """Shape, dtype and size of one staging buffer."""

    purpose: str
    field: str
    shape: tuple[int, ...]
    dtype: str

    @property
    def elements(self) -> int:
        return math.prod(self.shape)

    @property
    def bytes(self) -> int:
        return self.elements * np.dtype(self.dtype).itemsize

    def record(self) -> dict[str, Any]:
        return {
            "purpose": self.purpose,
            "field": self.field,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "elements": self.elements,
            "bytes": self.bytes,
        }


class OwnedFieldExtractor:
    """Moves a slab field's owned planes to the host in bounded chunks (see module docstring).

    Args:
        grid: the rank's :class:`~tipf.grid.slab_grid.SlabGrid`.
        chunk_bytes: staging budget per buffer; a buffer holds at least one plane, so a plane
            larger than the budget is staged whole.
    """

    def __init__(self, grid: Any, chunk_bytes: int) -> None:
        if int(chunk_bytes) <= 0:
            raise ValueError(f"chunk_bytes must be positive, got {chunk_bytes!r}.")
        self.grid = grid
        self.chunk_bytes = int(chunk_bytes)
        #: purpose -> the largest buffer allocated for it so far.
        self.largest: dict[str, StagingBuffer] = {}
        self.buffers_allocated = 0

    # ── geometry ──

    def x_offset(self, field: Any) -> int:
        """Storage index of the first owned x plane of ``field``.

        Raises:
            ValueError: the field's transverse extents are not the grid's, or it is too
                small to hold the owned planes.
        """
        grid = self.grid
        shape = tuple(int(n) for n in field.shape)
        if shape[1:] != tuple(grid.d_size[1:]):
            raise ValueError(
                f"field of shape {shape} does not match the slab's transverse extents "
                f"{tuple(grid.d_size[1:])}."
            )
        if shape[0] == grid.d_size[0]:
            return int(grid.owned_storage[0])
        if shape[0] < grid.owned_count:
            raise ValueError(
                f"field of x extent {shape[0]} cannot hold {grid.owned_count} owned planes."
            )
        return 0

    def owned_shape(self, field: Any) -> tuple[int, ...]:
        """``(owned_count, *transverse, *components)``: the field's owned block."""
        return (self.grid.owned_count, *self.grid.d_size[1:], *array_component_shape(field))

    def _planes(self, plane_elements: int, itemsize: int, available: int) -> int:
        per_plane = max(plane_elements * itemsize, 1)
        return max(1, min(available, self.chunk_bytes // per_plane))

    def plan(self, field: Any, *, axis: str, purpose: str, name: str = "") -> StagingBuffer:
        """The buffer :meth:`x_chunks` (``axis="x"``) or :meth:`last_axis_chunks`
        (``axis="last"``) would allocate for ``field``, without allocating it."""
        dtype = pack.field_dtype(field)
        components = math.prod(pack.component_shape(field))
        shape = tuple(int(n) for n in field.shape)
        if axis == "x":
            plane = math.prod(shape[1:]) * components
            planes = self._planes(plane, dtype.itemsize, self.grid.owned_count)
            buffer_shape: tuple[int, ...] = (planes, *shape[1:], *array_component_shape(field))
        elif axis == "last":
            plane = math.prod(shape[:-1]) * components
            planes = self._planes(plane, dtype.itemsize, shape[-1])
            buffer_shape = (*shape[:-1], planes, *array_component_shape(field))
        else:
            raise ValueError(f"axis must be 'x' or 'last', got {axis!r}.")
        return StagingBuffer(purpose, name, buffer_shape, dtype.name)

    def _allocate(self, buffer: StagingBuffer) -> np.ndarray:
        best = self.largest.get(buffer.purpose)
        if best is None or buffer.bytes > best.bytes:
            self.largest[buffer.purpose] = buffer
        self.buffers_allocated += 1
        return np.empty(buffer.elements, dtype=np.dtype(buffer.dtype))

    # ── chunk iterators ──

    def x_chunks(
        self, field: Any, *, purpose: str, name: str = ""
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Yield ``(first, block)``: owned planes ``[first, first + len(block))`` of ``field``.

        ``block`` has shape ``(planes, *transverse, *components)`` and is a view of the one
        reused buffer: consume it before taking the next chunk.
        """
        spec = self.plan(field, axis="x", purpose=purpose, name=name)
        buffer = self._allocate(spec)
        per_plane = spec.elements // spec.shape[0]
        begin = self.x_offset(field)
        owned = self.grid.owned_count
        for first in range(0, owned, spec.shape[0]):
            count = min(spec.shape[0], owned - first)
            pack.gather_planes(field, 0, begin + first, count, buffer, 0)
            yield first, buffer[: count * per_plane].reshape((count, *spec.shape[1:]))

    def last_axis_chunks(
        self, field: Any, *, purpose: str, name: str = ""
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Yield ``(first, block)``: planes ``[first, first + n)`` along the last spatial axis.

        ``block`` has shape ``(owned_count, ..., n, *components)``: the owned x rows of
        those planes, a view of the one reused buffer.
        """
        spec = self.plan(field, axis="last", purpose=purpose, name=name)
        buffer = self._allocate(spec)
        shape = tuple(int(n) for n in field.shape)
        axis = len(shape) - 1
        components = array_component_shape(field)
        per_plane = spec.elements // spec.shape[axis]
        begin = self.x_offset(field)
        owned = slice(begin, begin + self.grid.owned_count)
        for first in range(0, shape[axis], spec.shape[axis]):
            count = min(spec.shape[axis], shape[axis] - first)
            pack.gather_planes(field, axis, first, count, buffer, 0)
            block = buffer[: count * per_plane].reshape((*shape[:-1], count, *components))
            yield first, block[owned]

    def records(self) -> list[dict[str, Any]]:
        """The largest buffer allocated per purpose, as JSON-ready records."""
        return [self.largest[p].record() for p in sorted(self.largest)]


__all__ = [
    "CHUNK_BYTES_ENV",
    "DEFAULT_CHUNK_BYTES",
    "OwnedFieldExtractor",
    "StagingBuffer",
    "array_component_shape",
    "chunk_bytes_from_environment",
]
