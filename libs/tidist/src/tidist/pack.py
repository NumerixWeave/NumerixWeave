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

Box kernels
    A box of a three-axis grid held in a scalar field of shape ``(lead, a, b, c, trail)``, whose
    storage axes hold the global axes ``order``. In the buffer the leading axis comes first, then
    the global axes in ascending order, then the trailing axis, whatever the storage order is.
    Each kernel loops in the order of the memory it writes. When the orders differ, neighbouring
    GPU threads then write whole cache lines and only the reads are strided; strided writes of 16
    bytes would leave every line partly filled.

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
    "copy_box",
    "field_dtype",
    "gather_box",
    "gather_planes",
    "gather_rows",
    "scatter_box",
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


def gather_box(
    field, order, shift, begin, extent, lead_begin: int, leads: int, trail: int, buffer, offset: int
) -> None:
    """Copy a global box of ``field`` to ``buffer[offset:]`` in wire order (see "Box kernels").

    Args:
        field: scalar field of shape ``(lead, a, b, c, trail)``.
        order: storage axis ``1 + k`` holds global axis ``order[k]``.
        shift: global index of the field's first point, by global axis.
        begin, extent: the global box, by global axis; every extent at least 1.
        lead_begin, leads: the leading entries ``[lead_begin, lead_begin + leads)``.
        trail: the trailing extent of the field.
    """
    _gather_box(field, buffer, offset, lead_begin, leads, *begin, *extent, *shift, *order, trail)


def scatter_box(
    field, order, shift, begin, extent, lead_begin: int, leads: int, trail: int, buffer, offset: int
) -> None:
    """Overwrite a global box of ``field`` from ``buffer[offset:]``; see :func:`gather_box`."""
    lower, extents = _storage_box(order, shift, begin, extent)
    points = extent[0] * extent[1] * extent[2]
    # Distance in the buffer, in grid points, of two neighbours along each global axis.
    step = (extent[1] * extent[2], extent[2], 1)
    steps = (step[a] for a in order)
    _scatter_box(field, buffer, offset, lead_begin, leads, *lower, *extents, points, *steps, trail)


def copy_box(
    src,
    src_order,
    src_shift,
    dst,
    dst_order,
    dst_shift,
    begin,
    extent,
    lead_begin: int,
    leads: int,
    trail: int,
) -> None:
    """Copy a global box from ``src`` to ``dst``, two fields that share no memory; the
    arguments are those of :func:`gather_box` for each field."""
    src_lower, _ = _storage_box(src_order, src_shift, begin, extent)
    dst_lower, extents = _storage_box(dst_order, dst_shift, begin, extent)
    # The storage axis of dst that holds the same global axis as each storage axis of src.
    axes = (tuple(dst_order).index(a) for a in src_order)
    _copy_box(src, dst, lead_begin, leads, *src_lower, *dst_lower, *extents, *axes, trail)


def _storage_box(order, shift, begin, extent) -> tuple:
    """First index and extent of a global box in a field, both by storage axis."""
    return tuple(begin[a] - shift[a] for a in order), tuple(extent[a] for a in order)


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


@ti.kernel
def _gather_box(
    field: ti.template(),
    buffer: ti.types.ndarray(ndim=1),
    offset: ti.i32,
    c0: ti.i32,
    nc: ti.i32,
    b0: ti.i32,
    b1: ti.i32,
    b2: ti.i32,
    n0: ti.i32,
    n1: ti.i32,
    n2: ti.i32,
    s0: ti.i32,
    s1: ti.i32,
    s2: ti.i32,
    o0: ti.template(),
    o1: ti.template(),
    o2: ti.template(),
    trail: ti.template(),
):
    for c, x, y, z in ti.ndrange(nc, n0, n1, n2):
        p = offset + (((c * n0 + x) * n1 + y) * n2 + z) * trail
        g = ti.Vector([b0 - s0 + x, b1 - s1 + y, b2 - s2 + z])
        for t in ti.static(range(trail)):
            buffer[p + t] = field[c0 + c, g[o0], g[o1], g[o2], t]


@ti.kernel
def _scatter_box(
    field: ti.template(),
    buffer: ti.types.ndarray(ndim=1),
    offset: ti.i32,
    c0: ti.i32,
    nc: ti.i32,
    b0: ti.i32,
    b1: ti.i32,
    b2: ti.i32,
    n0: ti.i32,
    n1: ti.i32,
    n2: ti.i32,
    points: ti.i32,
    d0: ti.i32,
    d1: ti.i32,
    d2: ti.i32,
    trail: ti.template(),
):
    # i, j, k run along the storage axes of the field.
    for c, i, j, k in ti.ndrange(nc, n0, n1, n2):
        p = offset + (c * points + i * d0 + j * d1 + k * d2) * trail
        for t in ti.static(range(trail)):
            field[c0 + c, b0 + i, b1 + j, b2 + k, t] = buffer[p + t]


@ti.kernel
def _copy_box(
    src: ti.template(),
    dst: ti.template(),
    c0: ti.i32,
    nc: ti.i32,
    a0: ti.i32,
    a1: ti.i32,
    a2: ti.i32,
    b0: ti.i32,
    b1: ti.i32,
    b2: ti.i32,
    n0: ti.i32,
    n1: ti.i32,
    n2: ti.i32,
    p0: ti.template(),
    p1: ti.template(),
    p2: ti.template(),
    trail: ti.template(),
):
    # g runs along the storage axes of dst.
    for c, i, j, k in ti.ndrange(nc, n0, n1, n2):
        g = ti.Vector([i, j, k])
        for t in ti.static(range(trail)):
            dst[c0 + c, b0 + i, b1 + j, b2 + k, t] = src[
                c0 + c, a0 + g[p0], a1 + g[p1], a2 + g[p2], t
            ]
