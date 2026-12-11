"""Taichi kernels that move field rows and slab planes to and from flat exchange buffers.

The exchange schedules (:mod:`tidist.schedule`) call these; they hold no state and do no
communication. Every buffer is one-dimensional and holds elements of the field's dtype.

Component order
    A row of a scalar field is one element. A row of a vector field with ``n`` components is
    ``n`` consecutive elements ``v[0], ..., v[n-1]``. A row of an ``n x m`` matrix field is
    ``n*m`` consecutive elements in row-major order: component ``(a, b)`` is element
    ``a*m + b``. This is the layout of ``field.to_numpy()[row].reshape(-1)``, so a buffer
    filled here equals the NumPy gather ``values[rows].reshape(-1)`` element for element.

Row kernels
    ``rows[k]`` is the field row of the k-th listed row and ``positions[k]`` the buffer
    element where it starts. Positions are explicit so that a schedule can leave gaps between
    messages (the debug sequence word) and keep one staging buffer per direction.

Plane kernels
    A block of ``count`` planes starting at storage index ``begin`` along ``axis`` is copied in
    C order of the block, components last: the layout of
    ``values[(..., slice(begin, begin + count), ...)].reshape(-1)``.

Buffers and maps are ``ti.types.ndarray`` arguments, so a NumPy array (host staging), a Taichi
ndarray or, later, a Torch CUDA tensor all fit the same signatures. The fields are 1-D for the
row kernels and of any dimension for the plane kernels. Index maps are int32. The callers check
bounds once, when a schedule is built; the kernels do not.
"""

# No `from __future__ import annotations`: Taichi 1.7.4 reads kernel annotations at runtime
# and rejects string annotations.

import numpy as np
import taichi as ti
from taichi.lang.matrix import MatrixField
from taichi.lang.util import to_numpy_type

__all__ = [
    "add_rows_csr",
    "component_shape",
    "field_dtype",
    "gather_planes",
    "gather_rows",
    "scatter_planes",
    "scatter_rows",
]


def component_shape(field) -> tuple:
    """Per-row component shape of a Taichi field: ``()``, ``(n,)`` or ``(n, m)``."""
    if isinstance(field, MatrixField):
        if field.ndim == 1:
            return (int(field.n),)
        return (int(field.n), int(field.m))
    return ()


def field_dtype(field) -> np.dtype:
    """The NumPy dtype of a Taichi field's elements."""
    return np.dtype(to_numpy_type(field.dtype))


def _nm(field) -> tuple:
    """Static ``(n, m)`` kernel arguments: ``(0, 0)`` scalar, ``(n, 0)`` vector, ``(n, m)``."""
    shape = component_shape(field)
    return (*shape, 0, 0)[:2]


def gather_rows(field, rows, positions, buffer, count: int) -> None:
    """Copy ``field[rows[k]]`` to ``buffer[positions[k]:]`` for ``k < count``."""
    if count:
        n, m = _nm(field)
        _gather_rows(field, rows, positions, buffer, count, n, m)


def scatter_rows(field, rows, positions, buffer, count: int) -> None:
    """Overwrite ``field[rows[k]]`` from ``buffer[positions[k]:]`` for ``k < count``.

    ``rows[:count]`` must not repeat a row: each row has a single writer.
    """
    if count:
        n, m = _nm(field)
        _scatter_rows(field, rows, positions, buffer, count, n, m)


def add_rows_csr(field, targets, offsets, positions, buffer, count: int) -> None:
    """Add buffer rows into field rows through a CSR list, one writer per target row.

    For ``t < count``, row ``targets[t]`` receives the buffer rows starting at
    ``positions[offsets[t]]``, ..., ``positions[offsets[t+1] - 1]``, added in that order to
    the row's current value. ``targets[:count]`` must not repeat a row.

    The schedules list the contributions of a row in ascending peer rank. The result is
    deterministic, and the same kernel on the same list gives the same bits on every rank.
    It equals the serial sum (the row's value, then each peer's buffer in rank order) bit for
    bit only when Taichi runs with ``fast_math=False``. Under the default ``fast_math=True``
    the compiler may reassociate the inner loop: on x64 CPUs rows with 16 or more float64
    contributions (32 or more float32) were seen to differ in the last bits from the serial
    sum, while 2 to 8 matched.
    """
    if count:
        n, m = _nm(field)
        _add_rows_csr(field, targets, offsets, positions, buffer, count, n, m)


def gather_planes(field, axis: int, begin: int, count: int, buffer, offset: int) -> None:
    """Copy storage planes ``[begin, begin + count)`` along ``axis`` to ``buffer[offset:]``."""
    if count:
        n, m = _nm(field)
        inner = _inner_size(field, axis)
        _gather_planes(field, buffer, offset, begin, count, axis, inner, n, m)


def scatter_planes(field, axis: int, begin: int, count: int, buffer, offset: int) -> None:
    """Overwrite storage planes ``[begin, begin + count)`` along ``axis`` from ``buffer[offset:]``."""
    if count:
        n, m = _nm(field)
        inner = _inner_size(field, axis)
        _scatter_planes(field, buffer, offset, begin, count, axis, inner, n, m)


def _inner_size(field, axis: int) -> int:
    """Number of grid points in one plane normal to ``axis``."""
    size = 1
    for d, extent in enumerate(field.shape):
        if d != axis:
            size *= int(extent)
    return size


@ti.kernel
def _gather_rows(
    field: ti.template(),
    rows: ti.types.ndarray(dtype=ti.i32, ndim=1),
    positions: ti.types.ndarray(dtype=ti.i32, ndim=1),
    buffer: ti.types.ndarray(ndim=1),
    count: ti.i32,
    n: ti.template(),
    m: ti.template(),
):
    for k in range(count):
        r = rows[k]
        p = positions[k]
        if ti.static(n == 0):
            buffer[p] = field[r]
        elif ti.static(m == 0):
            for a in ti.static(range(n)):
                buffer[p + a] = field[r][a]
        else:
            for a, b in ti.static(ti.ndrange(n, m)):
                buffer[p + a * m + b] = field[r][a, b]


@ti.kernel
def _scatter_rows(
    field: ti.template(),
    rows: ti.types.ndarray(dtype=ti.i32, ndim=1),
    positions: ti.types.ndarray(dtype=ti.i32, ndim=1),
    buffer: ti.types.ndarray(ndim=1),
    count: ti.i32,
    n: ti.template(),
    m: ti.template(),
):
    for k in range(count):
        r = rows[k]
        p = positions[k]
        if ti.static(n == 0):
            field[r] = buffer[p]
        elif ti.static(m == 0):
            for a in ti.static(range(n)):
                field[r][a] = buffer[p + a]
        else:
            for a, b in ti.static(ti.ndrange(n, m)):
                field[r][a, b] = buffer[p + a * m + b]


@ti.kernel
def _add_rows_csr(
    field: ti.template(),
    targets: ti.types.ndarray(dtype=ti.i32, ndim=1),
    offsets: ti.types.ndarray(dtype=ti.i32, ndim=1),
    positions: ti.types.ndarray(dtype=ti.i32, ndim=1),
    buffer: ti.types.ndarray(ndim=1),
    count: ti.i32,
    n: ti.template(),
    m: ti.template(),
):
    # One thread per target row and a serial inner loop: no atomics and one writer per row.
    # The additions follow list order exactly only with fast_math=False (see add_rows_csr).
    for t in range(count):
        r = targets[t]
        acc = field[r]
        for j in range(offsets[t], offsets[t + 1]):
            p = positions[j]
            if ti.static(n == 0):
                acc += buffer[p]
            elif ti.static(m == 0):
                for a in ti.static(range(n)):
                    acc[a] += buffer[p + a]
            else:
                for a, b in ti.static(ti.ndrange(n, m)):
                    acc[a, b] += buffer[p + a * m + b]
        field[r] = acc


@ti.func
def _plane_index(k, begin, count, shape: ti.template(), axis: ti.template()):
    """Field index of the k-th point, in C order, of the plane block ``[begin, begin + count)``."""
    rem = k
    index = ti.Vector.zero(ti.i32, ti.static(len(shape)))
    for d in ti.static(range(len(shape) - 1, -1, -1)):
        if ti.static(d == axis):
            index[d] = rem % count + begin
            rem = rem // count
        else:
            index[d] = rem % shape[d]
            rem = rem // shape[d]
    return index


@ti.kernel
def _gather_planes(
    field: ti.template(),
    buffer: ti.types.ndarray(ndim=1),
    offset: ti.i32,
    begin: ti.i32,
    count: ti.i32,
    axis: ti.template(),
    inner: ti.template(),
    n: ti.template(),
    m: ti.template(),
):
    for k in range(count * inner):
        index = _plane_index(k, begin, count, ti.static(field.shape), axis)
        if ti.static(n == 0):
            buffer[offset + k] = field[index]
        elif ti.static(m == 0):
            for a in ti.static(range(n)):
                buffer[offset + k * n + a] = field[index][a]
        else:
            for a, b in ti.static(ti.ndrange(n, m)):
                buffer[offset + (k * n + a) * m + b] = field[index][a, b]


@ti.kernel
def _scatter_planes(
    field: ti.template(),
    buffer: ti.types.ndarray(ndim=1),
    offset: ti.i32,
    begin: ti.i32,
    count: ti.i32,
    axis: ti.template(),
    inner: ti.template(),
    n: ti.template(),
    m: ti.template(),
):
    for k in range(count * inner):
        index = _plane_index(k, begin, count, ti.static(field.shape), axis)
        if ti.static(n == 0):
            field[index] = buffer[offset + k]
        elif ti.static(m == 0):
            for a in ti.static(range(n)):
                field[index][a] = buffer[offset + k * n + a]
        else:
            for a, b in ti.static(ti.ndrange(n, m)):
                field[index][a, b] = buffer[offset + (k * n + a) * m + b]
