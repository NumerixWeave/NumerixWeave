"""Rank programs of the redistribution tests; run by :func:`tidist.testing.run_ranks`.

The value of every element is computed from its global index, so a result is compared with an
array no exchange touched.
"""

import numpy as np

from tidist.redistribution import BoxLayout, RedistributionError
from tidist.schedule import SequenceMismatch

CHANNELS = 3


def global_values(grid, trail, dtype, trial):
    """``(CHANNELS, *grid, trail)`` values, all different and different in every trial."""
    count = CHANNELS * int(np.prod(grid)) * trail
    values = np.arange(count, dtype=np.int64) + trial * count
    return values.reshape(CHANNELS, *grid, trail).astype(dtype)


def transpose_layouts(grid, size):
    """x slabs in natural order, and y slabs stored in the order (y, z, x)."""
    return (
        BoxLayout.slabs(grid, size, axis=0),
        BoxLayout.slabs(grid, size, axis=1, order=(1, 2, 0)),
    )


def expected(full, source, target, rank):
    """This rank's part of ``full`` in both storages."""
    (x0, x1), (y0, y1) = source.boxes[rank][0], target.boxes[rank][1]
    return full[:, x0:x1], full[:, :, y0:y1].transpose(0, 2, 3, 1, 4)


def move_numpy(ctx, grid, trail, dtype, limits, check):
    """Forward and inverse of NumPy storage for 1 and all channels, three trials each.

    Returns the failures, the bytes of every result, the counters and the round count.
    """
    dtype = np.dtype(dtype)
    source, target = transpose_layouts(grid, ctx.size)
    built = ctx.schedules.redistribution(
        source, target, lead=CHANNELS, trail=trail, dtype=dtype, check=check, **limits
    )
    a = np.zeros((CHANNELS, *source.storage_shape(ctx.rank), trail), dtype=dtype)
    b = np.zeros((CHANNELS, *target.storage_shape(ctx.rank), trail), dtype=dtype)
    bound = built.bind(a, b)
    buffers = [id(x) for x in built.staging()]
    failures, results = [], []
    for trial, used in enumerate((CHANNELS, 1, CHANNELS)):
        left, right = expected(global_values(grid, trail, dtype, trial), source, target, ctx.rank)
        a[:], b[:] = left, -7
        bound.forward(used)
        if not np.array_equal(b[:used], right[:used]):
            failures.append(f"trial {trial}: forward")
        if not (b[used:] == -7).all():
            failures.append(f"trial {trial}: forward wrote an unused channel")
        a[:], b[:] = -7, right
        bound.inverse(used)
        if not np.array_equal(a[:used], left[:used]):
            failures.append(f"trial {trial}: inverse")
        if not (a[used:] == -7).all():
            failures.append(f"trial {trial}: inverse wrote an unused channel")
        results.append(a.tobytes() + b.tobytes())
    if buffers != [id(x) for x in built.staging()]:
        failures.append("the staging buffers were replaced")
    return failures, results, bound.counters(), len(built.plan.rounds(CHANNELS))


def move_fields(ctx, grid, trail, dtype_name, limits):
    """The Taichi kernels against the NumPy path and the global index, uneven or empty ranks."""
    import taichi as ti

    dtype = np.dtype(dtype_name)
    ti_dtype = {"float64": ti.f64, "float32": ti.f32, "int32": ti.i32}[dtype_name]
    source, target = transpose_layouts(grid, ctx.size)

    def storage(layout):
        shape = (CHANNELS, *layout.storage_shape(ctx.rank), trail)
        return ti.field(ti_dtype, shape=shape) if np.prod(shape) else None

    a, b = storage(source), storage(target)
    built = ctx.schedules.redistribution(
        source, target, lead=CHANNELS, trail=trail, dtype=dtype, check=True, **limits
    )
    bound = built.bind(a, b)
    failures = []
    for trial, used in enumerate((CHANNELS, 1, CHANNELS)):
        left, right = expected(global_values(grid, trail, dtype, trial), source, target, ctx.rank)
        for direction, src, dst, put, want in (
            ("forward", a, b, left, right),
            ("inverse", b, a, right, left),
        ):
            if src is not None:
                src.from_numpy(np.ascontiguousarray(put))
            if dst is not None:
                dst.fill(-7)
            getattr(bound, direction)(used)
            if dst is None:
                continue
            got = dst.to_numpy()
            if got[:used].tobytes() != np.ascontiguousarray(want[:used]).tobytes():
                failures.append(f"trial {trial}: {direction}")
            if not (got[used:] == -7).all():
                failures.append(f"trial {trial}: {direction} wrote an unused channel")
    return failures, [a is None, b is None]


def box_kernels(ctx):
    """An inner box between a buffer and fields of three axis orders, against NumPy.

    Every start, extent, shift and offset is different, so a swapped axis changes the result. What
    lies outside the box must keep its value. Returns the failures.
    """
    import taichi as ti

    from tidist import pack

    lead, trail, offset = (1, 2), 2, 3
    shift, whole = (4, 1, 2), (6, 7, 8)
    begin, extent = (5, 3, 6), (3, 2, 4)
    values = np.arange(3 * np.prod(whole) * trail, dtype=np.float64).reshape(3, *whole, trail)
    lower = [b - s for b, s in zip(begin, shift, strict=True)]
    box = (slice(1, 3), *(slice(b, b + n) for b, n in zip(lower, extent, strict=True)))
    orders = ((0, 1, 2), (1, 2, 0), (2, 0, 1))
    failures = []

    def stored(array, order):
        return np.ascontiguousarray(array.transpose(0, *(1 + a for a in order), 4))

    def field(array):
        out = ti.field(ti.f64, shape=array.shape)
        out.from_numpy(array)
        return out

    only_box = np.full_like(values, -7)
    only_box[box] = values[box]
    wire = np.full(offset + values[box].size + 2, -7.0)
    wire[offset:-2] = values[box].reshape(-1)
    sources = {order: field(stored(values, order)) for order in orders}
    target = {order: field(stored(np.full_like(values, -7), order)) for order in orders}
    for order in orders:
        buffer = np.full_like(wire, -7)
        pack.gather_box(sources[order], order, shift, begin, extent, *lead, trail, buffer, offset)
        if not np.array_equal(buffer, wire):
            failures.append(f"gather {order}")
        pack.scatter_box(target[order], order, shift, begin, extent, *lead, trail, wire, offset)
        if not np.array_equal(target[order].to_numpy(), stored(only_box, order)):
            failures.append(f"scatter {order}")
        for other in orders:
            target[order].fill(-7)
            pack.copy_box(
                sources[other], other, shift, target[order], order, shift, begin, extent,
                *lead, trail,
            )  # fmt: skip
            if not np.array_equal(target[order].to_numpy(), stored(only_box, order)):
                failures.append(f"copy {other} to {order}")
    return failures


def wrong_order(ctx, grid):
    """The largest error against the right layout when the destination has another axis order of
    the same shape, relative to the largest value."""
    source, target = transpose_layouts(grid, ctx.size)
    # The grid has equal z and x extents, so nothing but the values can tell the orders apart.
    wrong = BoxLayout.slabs(grid, ctx.size, axis=1, order=(1, 0, 2))
    built = ctx.schedules.redistribution(source, wrong, lead=CHANNELS)
    left, right = expected(global_values(grid, 1, np.float64, 0), source, target, ctx.rank)
    a, b = np.array(left), np.zeros(right.shape)
    built.bind(a, b).forward()
    return float(np.abs(b - right).max() / np.abs(right).max())


def refused(ctx, where):
    """A problem on rank 1 alone; returns this rank's message and what it still holds."""
    grid = (7, 5, 4)
    source, target = transpose_layouts(grid, ctx.size)
    bad = ctx.rank == 1
    if where == "allocation" and bad:
        original, calls = ctx.transport.allocate_buffer, []

        def failing(count, dtype):
            calls.append(count)
            if len(calls) == 2:
                raise MemoryError("no room for the second buffer")
            return original(count, dtype)

        ctx.transport.allocate_buffer = failing
    try:
        if where == "order" and bad:
            target = BoxLayout.slabs(grid, ctx.size, axis=1, order=(1, 0, 2))
        lead = {"lead": 2 if bad else 3, "argument": 0 if bad else 3}.get(where, 3)
        built = ctx.schedules.redistribution(source, target, lead=lead)
        a = np.zeros((3, *source.storage_shape(ctx.rank), 1))
        b = np.zeros((3, *target.storage_shape(ctx.rank), 1))
        built.bind(a, b[:2] if bad else b)
        message = "no error"
    except RedistributionError as exc:
        message = str(exc)
    if where == "allocation" and bad:
        ctx.transport.allocate_buffer = original
    # The ranks are still in step: the next one works.
    failures, *_ = move_numpy(ctx, grid, 1, np.float64, {}, False)
    return message, failures


def skipped_call(ctx):
    """Rank 0 leaves out an inverse in which it would only receive.

    Rank 0 holds the whole source and rank 1 the whole destination, so no rank waits in vain;
    only the sequence word can tell. The abort is replaced to look at its cause.
    """
    grid = (2, 2, 2)
    whole, nothing = ((0, 2),) * 3, ((0, 0),) * 3
    source = BoxLayout(grid, (whole, nothing), (0, 1, 2))
    target = BoxLayout(grid, (nothing, whole), (0, 1, 2))
    built = ctx.schedules.redistribution(source, target, check=True)
    a = np.zeros((1, *source.storage_shape(ctx.rank), 1))
    b = np.zeros((1, *target.storage_shape(ctx.rank), 1))
    bound = built.bind(a, b)

    class Aborted(Exception):
        pass

    def abort(errorcode=1):
        raise Aborted

    ctx.transport.abort = abort
    bound.forward()
    if ctx.rank == 1:
        bound.inverse()
    message = "no error"
    try:
        bound.forward()
    except Aborted as exc:
        assert isinstance(exc.__context__, SequenceMismatch), repr(exc.__context__)
        message = str(exc.__context__)
    # Rank 1's inverse still sends to rank 0, so neither may leave first.
    ctx.transport.barrier()
    return message


def packing_failure(ctx, marker_dir):
    """Rank 1 raises while it packs its second call; the job must end."""
    from pathlib import Path

    from tidist import redistribution

    markers = Path(marker_dir)
    grid = (7, 5, 4)
    source, target = transpose_layouts(grid, ctx.size)
    built = ctx.schedules.redistribution(source, target)
    a = np.zeros((1, *source.storage_shape(ctx.rank), 1))
    b = np.zeros((1, *target.storage_shape(ctx.rank), 1))
    bound = built.bind(a, b)
    bound.forward()
    (markers / f"rank{ctx.rank}-first").touch()
    if ctx.rank == 1:

        def failing(*args):
            (markers / "injected").touch()
            raise RuntimeError("local failure while packing")

        redistribution._pack = failing
    bound.forward()
    (markers / f"rank{ctx.rank}-second").touch()


def move_torch_gloo(ctx, store, fields):
    """The device-transport code path with CPU tensors, several messages per peer."""
    from tidist.schedule import ScheduleFactory
    from tidist.transport import TorchTensorTransport

    transport = TorchTensorTransport(
        ctx.rank, ctx.size, device="cpu", init_method="file://" + store, timeout=60
    )

    class Context:
        rank, size, schedules = ctx.rank, ctx.size, ScheduleFactory(transport)

    limits = {"max_message_bytes": 64}
    try:
        if fields:
            failures, _ = move_fields(Context, (7, 5, 4), 2, "float64", limits)
        else:
            failures, *_ = move_numpy(Context, (7, 5, 4), 2, np.float64, limits, True)
        return failures, str(transport.name())
    finally:
        transport.close()
