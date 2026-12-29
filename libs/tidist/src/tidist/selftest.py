"""Self-test of the device transport against the host transport, on real ranks.

::

    torchrun --standalone --nproc_per_node=2 -m tidist.selftest [--mask permuted|isolated]
        [--fence stream|sync|both] [--suite exchange|allreduce|all] [--sizes 128,640,1280]
        [--repeat 20] [--out summary.json]

Every rank binds its GPU (:func:`tidist.device.bind_from_environment`), initialises Taichi on
CUDA, joins one process group and builds the host transport over gloo, which is the
reference, and the ``nccl`` transport once per fence mode. Then:

1. **Halo planes.** Slab fields of several shapes, dtypes and component counts, periodic and
   open, with and without the debug sequence word, are filled from global indices with every
   ghost plane poisoned, refreshed through each transport for several trials (new values
   each trial, the same buffers), and read back. Each result must equal the analytic ghost
   values bit for bit, poisoned planes included, and equal the host transport's result.
2. **Interface rows.** A row schedule with out-of-order rows is refreshed and assembled; the
   results must equal the host transport's bit for bit, and the refresh the analytic values.
3. **Ordering.** On one large slab, a Taichi kernel changes the owned planes, the schedule
   refreshes, and a second kernel adds the ghost planes into an accumulator, for many rounds
   without any host synchronisation in between. A transfer that read a send buffer before
   the pack kernel finished, or an unpack that ran before the transfer landed, leaves a
   wrong sum. This is the check of the ``stream`` fence mode.
4. **Redistribution.** A scalar field cut into x slabs is moved to y slabs stored in the axis
   order (y, z, x) and back (:mod:`tidist.redistribution`), with uneven slabs, all and some of
   the channels, one message per peer and several, and several rounds. Both results must equal
   the values computed from the global index and the host transport's result bit for bit.
5. **Timing.** For each plane size, the median and minimum seconds of one refresh (until the
   device is idle), per transport, and the per-phase breakdown of :mod:`tidist.profile`
   (``sync`` mode).

``--suite allreduce`` (or ``all``) runs the lane allreduce instead of (or after) the
exchange checks:

6. **Allreduce against the host fold.** For every op and dtype of the table, six lane
   counts from 1 to 128 (1, 2, 8, 34, 102, 128), and ``order`` ``rank`` and ``any``, each
   device transport reduces the same per-rank values as the host transport. ``rank`` must
   equal the host fold bit for bit and be identical on every rank; ``any`` must stay within
   a self-test threshold of ``rtol`` times the sum of the absolute contributions (1e-10 for
   float64, 1e-5 for float32; exact for integers and for ``min``/``max``), which holds for
   these finite values and small rank counts and is no general promise. The record gives
   the largest absolute and scaled difference and whether every rank read the same bytes.
   Signed zeros, infinities, NaN (with and without the sign bit), wrapping integer sums and
   ``or`` bits are compared byte for byte, rank order, on every rank and with the host.
7. **Allreduce ordering.** A Taichi kernel writes the lanes, the allreduce runs, a second
   kernel adds the result into an accumulator, for many rounds without a host
   synchronisation, alternating two lane counts so each gather scratch is reused; a fence
   that lets either kernel overlap the collective leaves a wrong sum. An allreduce issued
   while a ring exchange on other buffers is posted on every rank must complete with both
   results right. A refusal on rank 0 alone must raise the same error on every rank and
   leave the next allreduce correct; with one rank the refusal is the local ``ValueError``
   of the argument check, since there is no agreement to run.
8. **Allreduce timing.** Seconds per call for ``sum`` of float64 lanes, waited per call
   (``synced``) and as a run of back-to-back calls with one wait at the end (``pipelined``),
   per transport and order, beside the host route through ``CommReductions.reduce_lanes`` on
   a Taichi field (the path solvers take today). The calls are unchecked
   (``check=False``), so no agreement gather is timed.

With two ranks a float sum has one association only, so ``any`` cannot differ from ``rank``
there; the summary says so (``allreduce_limits``). Three or more ranks are needed for that.

Rank 0 prints one JSON summary (every rank's report) and writes it to ``--out`` if given,
once the reports are gathered and before the transports close, so a teardown that hangs
(an NCCL group that does not destroy) cannot lose a result. The exit status is 0 when every
check passed on every rank. ``--device cpu`` runs the same suite
with CPU tensors over gloo, without a GPU. ``--mask isolated`` narrows
``CUDA_VISIBLE_DEVICES`` to the rank's own GPU before binding (cgroup-style isolation);
``permuted`` (default) rotates the full list so the rank's GPU comes first.

The rendezvous is torchrun's ``env://``; ``--init-method`` (or ``NW_TIDIST_INIT_METHOD``)
gives another, for example ``file:///shared/dir/store``. Nothing here submits a job.
"""

# No `from __future__ import annotations`: Taichi 1.7.4 reads kernel annotations at runtime.

import argparse
import json
import os
import platform
import statistics
import sys
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import taichi as ti

from .device import bind_from_environment
from .partition import SlabPartition
from .profile import device_sync
from .redistribution import BoxLayout
from .reductions import CommReductions
from .schedule import ScheduleError, ScheduleFactory, _kernel_array, _read_host, _write_host
from .transport.allreduce import MAX_LANES

__all__ = ["main", "run"]

#: (name, transverse shape, components, dtype, periodic, check) of the halo-plane cases.
SLAB_CASES = (
    ("3d_f64_periodic", (6, 5), (), "float64", True, False),
    ("3d_vec3_f32_open_checked", (4, 3), (3,), "float32", False, True),
    ("2d_f64_open", (7,), (), "float64", False, False),
    ("3d_i32_periodic_checked", (5, 4), (), "int32", True, True),
    ("3d_mat2x2_f64_periodic", (3, 2), (2, 2), "float64", True, False),
    ("3d_f64_large_periodic", (192, 160), (), "float64", True, False),
)
#: (name, components, dtype, check) of the interface-row cases.
ROW_CASES = (
    ("rows_f64", (), "float64", False),
    ("rows_vec2_f32_checked", (2,), "float32", True),
)
#: (name, dtype, trailing extent, bytes per message, plan staging bound) of the redistribution
#: cases; ``None`` keeps the default.
REDISTRIBUTION_CASES = (
    ("redistribution_f64_pairs", "float64", 2, None, None),
    ("redistribution_f32_split_messages", "float32", 2, 64, None),
    ("redistribution_f64_rounds", "float64", 1, None, "few_channels"),
)
ORDER_PLANE = (256, 256)
ORDER_ROUNDS = 24
_MODULUS = 2_000_003
_TI_DTYPES = {"float64": ti.f64, "float32": ti.f32, "int32": ti.i32}


def _poison(dtype: np.dtype) -> Any:
    return np.nan if dtype.kind == "f" else np.iinfo(dtype).min


def _global_values(shape: tuple[int, ...], dtype: np.dtype, trial: int) -> np.ndarray:
    """A global array whose every element names its own global index and the trial."""
    index = np.arange(int(np.prod(shape)), dtype=np.int64).reshape(shape)
    values = (index * 7919 + trial * 104729) % _MODULUS
    if dtype.kind == "f":
        return (values.astype(np.float64) + 0.25).astype(dtype)
    return values.astype(dtype)


def _make_field(storage: tuple[int, ...], components: tuple[int, ...], dtype: str) -> Any:
    ti_dtype = _TI_DTYPES[dtype]
    if not components:
        return ti.field(ti_dtype, shape=storage)
    if len(components) == 1:
        return ti.Vector.field(components[0], ti_dtype, shape=storage)
    return ti.Matrix.field(components[0], components[1], ti_dtype, shape=storage)


def _storage_arrays(
    partition: SlabPartition, rank: int, components: tuple[int, ...], dtype: np.dtype, trial: int
) -> tuple[np.ndarray, np.ndarray]:
    """The initial storage (owned planes set, everything else poisoned) and the expected one
    after a refresh, as arrays of shape ``(*storage_shape, *components)``."""
    full = _global_values((*partition.shape, *components), dtype, trial)
    storage = np.full((*partition.storage_shape, *components), _poison(dtype), dtype=dtype)
    h = partition.halo
    start, stop = partition.owned_range(rank)
    storage[h : h + stop - start] = full[start:stop]
    expected = storage.copy()
    n = partition.extent
    for side, ghost in ((-1, slice(0, h)), (1, slice(h + stop - start, 2 * h + stop - start))):
        if partition.neighbor(rank, side) is None:
            continue
        planes = np.arange(start - h, start) if side < 0 else np.arange(stop, stop + h)
        expected[ghost] = full[planes % n]
    return storage, expected


def _check_slabs(factories: dict[str, ScheduleFactory], rank: int, size: int, trials: int) -> dict:
    out: dict[str, Any] = {}
    for name, transverse, components, dtype_name, periodic, check in SLAB_CASES:
        dtype = np.dtype(dtype_name)
        partition = SlabPartition((3 * size + 1, *transverse), size, periodic=periodic)
        field = _make_field(partition.storage_shape, components, dtype_name)
        failures: list[str] = []
        results: dict[str, list[bytes]] = {}
        for label, factory in factories.items():
            schedule = factory.slab(
                partition, components=components, dtype=dtype, check=check, label=name
            )
            results[label] = []
            try:
                for trial in range(trials):
                    initial, expected = _storage_arrays(partition, rank, components, dtype, trial)
                    field.from_numpy(initial)
                    schedule.refresh(field)
                    got = field.to_numpy()
                    results[label].append(got.tobytes())
                    if got.tobytes() != expected.tobytes():
                        failures.append(
                            f"{label}, trial {trial}: ghost planes differ from analytic"
                        )
            except ScheduleError as exc:
                failures.append(f"{label}: {type(exc).__name__}: {exc}")
        out[name] = _verdict(results, failures)
    return out


def _verdict(results: dict[str, list[bytes]], failures: list[str]) -> dict[str, Any]:
    """Compare every transport's results with the host transport's; the check's record.

    A sequence-word mismatch (``ScheduleError``) is raised after the exchange has completed on
    both ends, so the ranks stay in step and the next case can run.
    """
    host = results.pop("host")
    for label, values in results.items():
        if values != host:
            failures.append(f"{label}: differs from the host transport")
    return {"ok": not failures, "failures": failures[:8]}


def _row_layout(rank: int, size: int) -> dict[str, Any]:
    """Five owned rows per rank; rows 5, 6 ghost the next rank's rows 1, 0 (out of order)."""
    nxt, prev = (rank + 1) % size, (rank - 1) % size
    gids = [rank * 5 + i for i in range(5)] + [nxt * 5 + 1, nxt * 5 + 0]
    return {
        "gids": np.array(gids, dtype=np.int64),
        "owned": {prev: [1, 0]},
        "ghosts": {nxt: [5, 6]},
    }


def _check_rows(factories: dict[str, ScheduleFactory], rank: int, size: int, trials: int) -> dict:
    out: dict[str, Any] = {}
    if size < 2:
        return out
    layout = _row_layout(rank, size)
    gids = layout["gids"]
    for name, components, dtype_name, check in ROW_CASES:
        dtype = np.dtype(dtype_name)
        field = _make_field((len(gids),), components, dtype_name)
        failures: list[str] = []
        results: dict[str, list[bytes]] = {}
        for label, factory in factories.items():
            schedule = factory.rows(
                len(gids),
                layout["owned"],
                layout["ghosts"],
                global_ids=gids,
                components=components,
                dtype=dtype,
                check=check,
                label=name,
            )
            results[label] = []
            try:
                for trial in range(trials):
                    values = _global_values((5 * size, *components), dtype, trial)[gids]
                    start = values.copy()
                    start[5:] = _poison(dtype)
                    field.from_numpy(start)
                    schedule.refresh(field)
                    refreshed = field.to_numpy()
                    if refreshed.tobytes() != values.tobytes():
                        failures.append(f"{label}, trial {trial}: refreshed rows differ")
                    field.from_numpy(values)
                    schedule.assemble(field)
                    results[label].append(refreshed.tobytes() + field.to_numpy().tobytes())
            except ScheduleError as exc:
                failures.append(f"{label}: {type(exc).__name__}: {exc}")
        out[name] = _verdict(results, failures)
    return out


def _check_redistribution(
    factories: dict[str, ScheduleFactory], rank: int, size: int, trials: int
) -> dict:
    """x slabs to y slabs in the order (y, z, x) and back, against the global index."""
    grid, channels = (2 * size + 1, size + 2, 5), 3
    source = BoxLayout.slabs(grid, size, axis=0)
    target = BoxLayout.slabs(grid, size, axis=1, order=(1, 2, 0))
    (x0, x1), (y0, y1) = source.boxes[rank][0], target.boxes[rank][1]
    out: dict[str, Any] = {}
    for name, dtype_name, trail, message_bytes, staging in REDISTRIBUTION_CASES:
        dtype = np.dtype(dtype_name)
        limits: dict[str, int] = {}
        if message_bytes is not None:
            limits["max_message_bytes"] = message_bytes
        if staging is not None:  # at least one channel per round, not all of them
            limits["max_staging_elements"] = max(
                max(source.points(r), target.points(r)) * trail for r in range(size)
            )
        a = _make_field((channels, *source.storage_shape(rank), trail), (), dtype_name)
        b = _make_field((channels, *target.storage_shape(rank), trail), (), dtype_name)
        failures: list[str] = []
        results: dict[str, list[bytes]] = {}
        for label, factory in factories.items():
            built = factory.redistribution(
                source, target, lead=channels, trail=trail, dtype=dtype, label=name, **limits
            )
            bound = built.bind(a, b)
            results[label] = []
            for trial in range(trials):
                full = _global_values((channels, *grid, trail), dtype, trial)
                mine = full[:, x0:x1]
                want = full[:, :, y0:y1].transpose(0, 2, 3, 1, 4)
                used = 1 + trial % channels
                a.from_numpy(np.ascontiguousarray(mine))
                b.fill(-1)
                bound.forward(used)
                got = b.to_numpy()
                if got[:used].tobytes() != want[:used].tobytes() or (got[used:] != -1).any():
                    failures.append(f"{label}, trial {trial}: the forward move differs")
                b.from_numpy(np.ascontiguousarray(want))
                a.fill(-1)
                bound.inverse(used)
                back = a.to_numpy()
                if back[:used].tobytes() != mine[:used].tobytes() or (back[used:] != -1).any():
                    failures.append(f"{label}, trial {trial}: the inverse move differs")
                results[label].append(got.tobytes() + back.tobytes())
            built.close()
        out[name] = _verdict(results, failures)
    return out


@ti.kernel
def _bump_owned(field: ti.template(), lo: ti.i32, hi: ti.i32, delta: ti.f64):
    for I in ti.grouped(field):
        if I[0] >= lo and I[0] < hi:
            field[I] += delta


@ti.kernel
def _accumulate_outside(field: ti.template(), acc: ti.template(), lo: ti.i32, hi: ti.i32):
    for I in ti.grouped(field):
        if I[0] < lo or I[0] >= hi:
            acc[I] += field[I]


def _check_ordering(factories: dict[str, ScheduleFactory], rank: int, size: int) -> dict:
    """Bump, refresh, accumulate the ghosts, ``ORDER_ROUNDS`` times without a host sync."""
    partition = SlabPartition((4 * size, *ORDER_PLANE), size, periodic=True)
    dtype = np.dtype(np.float64)
    h = partition.halo
    start, stop = partition.owned_range(rank)
    lo, hi = h, h + stop - start
    field = _make_field(partition.storage_shape, (), "float64")
    acc = _make_field(partition.storage_shape, (), "float64")
    initial, expected_ghosts = _storage_arrays(partition, rank, (), dtype, 0)
    ghost = np.zeros(partition.storage_shape, dtype=bool)
    ghost[:lo] = True
    ghost[hi : hi + h] = True
    want = np.zeros(partition.storage_shape)
    for k in range(ORDER_ROUNDS):
        bumped = np.where(ghost, expected_ghosts + (k + 1) * (k + 2) / 2.0, 0.0)
        want = want + bumped
    out: dict[str, Any] = {}
    for label, factory in factories.items():
        schedule = factory.slab(partition, dtype=dtype, label="ordering")
        field.from_numpy(initial)
        acc.fill(0.0)
        ti.sync()
        for k in range(ORDER_ROUNDS):
            _bump_owned(field, lo, hi, float(k + 1))
            schedule.refresh(field)
            _accumulate_outside(field, acc, lo, hi)
        got = acc.to_numpy()
        ok = bool(np.array_equal(got[ghost], want[ghost]))
        out[label] = {"ok": ok, "rounds": ORDER_ROUNDS, "plane": list(ORDER_PLANE)}
    return out


def _time_refresh(
    factories: dict[str, ScheduleFactory],
    profiled: dict[str, ScheduleFactory],
    size: int,
    edges: tuple[int, ...],
    repeat: int,
) -> list[dict[str, Any]]:
    rows = []
    for edge in edges:
        partition = SlabPartition((4 * size, edge, edge), size, periodic=True)
        field = _make_field(partition.storage_shape, (), "float64")
        field.fill(1.0)
        plane_bytes = edge * edge * 8
        entry: dict[str, Any] = {"plane": [edge, edge], "bytes_per_message": plane_bytes}
        for label, factory in factories.items():
            schedule = factory.slab(partition, dtype=np.float64, label=f"timing_{edge}")
            for _ in range(3):
                schedule.refresh(field)
            device_sync()
            seconds = []
            for _ in range(repeat):
                begin = time.perf_counter()
                schedule.refresh(field)
                device_sync()
                seconds.append(time.perf_counter() - begin)
            breakdown = profiled[label].slab(partition, dtype=np.float64, label=f"profile_{edge}")
            for _ in range(repeat):
                breakdown.refresh(field)
            device_sync()
            median = statistics.median(seconds)
            moved = 2 * plane_bytes * (1 if size > 1 else 0)
            entry[label] = {
                "median_s": median,
                "min_s": min(seconds),
                "sent_GBps_median": (moved / median / 1e9) if moved else None,
                "phases_mean_s": breakdown.profile.as_dict()["mean_seconds"],
            }
        rows.append(entry)
    return rows


#: (op, dtype) pairs of the allreduce table, lane counts, rtol per float dtype.
ALLREDUCE_CASES = tuple(
    (op, dtype)
    for op in ("sum", "min", "max", "or")
    for dtype in ("float32", "float64", "int32", "int64")
    if not (op == "or" and dtype.startswith("float"))
)
ALLREDUCE_LANES = (1, 2, 8, 34, 102, MAX_LANES)
ALLREDUCE_RTOL = {"float32": 1e-5, "float64": 1e-10}
ALLREDUCE_ROUNDS = 32
ORDERING_SHORT = 34
ALLREDUCE_TIMING_LANES = (1, 34, MAX_LANES)
SUITES = ("exchange", "allreduce")


def _lane_values(rank: int, op: str, dtype: str, lanes: int) -> np.ndarray:
    """Rank ``rank``'s lanes: magnitudes spread over 12 decades (so a float sum depends on
    the order), integer sums that wrap, and spread bits for ``or``."""
    dt = np.dtype(dtype)
    i = np.arange(lanes, dtype=np.int64)
    seed = rank * 7919 + i * 104729
    if dt.kind == "f":
        return (((seed % 1999) - 999 + 0.125) * 10.0 ** ((i + 3 * rank) % 13 - 6)).astype(dt)
    if op == "or":
        return (np.int64(1) << ((rank * 5 + i * 3) % (dt.itemsize * 8 - 1))).astype(dt)
    if op == "sum":
        return ((np.int64(1) << (dt.itemsize * 8 - 2)) + seed * 977).astype(dt)
    return ((seed % 2001) - 1000).astype(dt)


def _allreduce_case(
    host: Any, transport: Any, rank: int, size: int, op: str, dtype: str, lanes: int, order: str
) -> dict[str, Any]:
    mine = _lane_values(rank, op, dtype, lanes)
    reference = np.zeros(MAX_LANES, dtype=dtype)
    reference[:lanes] = mine
    host.allreduce_device(reference, op, lanes=lanes)
    buffer = transport.allocate_buffer(MAX_LANES, dtype)
    _write_host(buffer, 0, mine)
    transport.allreduce_device(buffer, op, lanes=lanes, order=order)
    got = np.array(_read_host(buffer, 0, lanes))
    want = reference[:lanes]
    identical = len(set(host.allgather_object(got.tobytes()))) == 1
    magnitude = np.sum(
        [np.abs(_lane_values(r, op, dtype, lanes).astype(np.float64)) for r in range(size)],
        axis=0,
    )
    diff = np.abs(got.astype(np.float64) - want.astype(np.float64))
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled = np.where(magnitude > 0, diff / magnitude, diff)
    bitwise = got.tobytes() == want.tobytes()
    if order == "rank" or dtype not in ALLREDUCE_RTOL or op != "sum":
        ok = bitwise and (identical or order == "any")
    else:
        ok = bool(np.all(scaled <= ALLREDUCE_RTOL[dtype]))
    return {
        "ok": bool(ok),
        "bitwise": bitwise,
        "ranks_identical": identical,
        "max_abs_diff": float(diff.max(initial=0.0)),
        "max_scaled_diff": float(scaled.max(initial=0.0)),
    }


@ti.kernel
def _write_round(lanes: ti.types.ndarray(), rank: ti.i32, round_: ti.i32):
    for i in range(lanes.shape[0]):
        lanes[i] = ti.cast((rank + 1) * (i + 1) * (round_ + 1), ti.f64)


@ti.kernel
def _accumulate_lanes(lanes: ti.types.ndarray(), acc: ti.template()):
    for i in range(lanes.shape[0]):
        acc[i] += lanes[i]


def _allreduce_ordering(transport: Any, rank: int, size: int, order: str) -> dict[str, Any]:
    """Kernel writes, allreduce, kernel reads, ``ALLREDUCE_ROUNDS`` times without a sync.

    The rounds alternate between all lanes and the first ``ORDERING_SHORT`` lanes, so two
    gather scratch tensors are each reused while earlier rounds may still be queued; the
    lanes a short round leaves alone keep this rank's own values.
    """
    buffer = transport.allocate_buffer(MAX_LANES, "float64")
    acc = ti.field(ti.f64, shape=MAX_LANES)
    acc.fill(0.0)
    device_sync()
    i = np.arange(1, MAX_LANES + 1, dtype=np.float64)
    want = np.zeros(MAX_LANES)
    for k in range(ALLREDUCE_ROUNDS):
        lanes = MAX_LANES if k % 2 == 0 else ORDERING_SHORT
        _write_round(_kernel_array(buffer), rank, k)
        transport.allreduce_device(buffer, "sum", lanes=lanes, order=order, check=False)
        _accumulate_lanes(_kernel_array(buffer), acc)
        reduced = i * (size * (size + 1) / 2) * (k + 1)
        own = i * (rank + 1) * (k + 1)
        want += np.where(np.arange(MAX_LANES) < lanes, reduced, own)
    got = acc.to_numpy()
    return {"ok": bool(np.array_equal(got, want)), "rounds": ALLREDUCE_ROUNDS}


def _allreduce_with_pending_halo(
    transport: Any, rank: int, size: int, order: str
) -> dict[str, Any]:
    """An allreduce issued while a ring exchange on other buffers is posted on every rank."""
    from .transport import Message

    right, left = (rank + 1) % size, (rank - 1) % size
    send = transport.allocate_buffer(16, "float64")
    recv = transport.allocate_buffer(16, "float64")
    lanes = transport.allocate_buffer(8, "float64")
    _write_host(send, 0, np.full(16, float(rank)))
    _write_host(recv, 0, np.full(16, -1.0))
    _write_host(lanes, 0, np.arange(8, dtype=np.float64) * (rank + 1))
    pending = transport.post([Message(right, 7, send)], [Message(left, 7, recv)])
    transport.allreduce_device(lanes, "sum", order=order)
    transport.wait(pending)
    halo_ok = np.array_equal(np.array(_read_host(recv, 0, 16)), np.full(16, float(left)))
    want = np.arange(8, dtype=np.float64) * (size * (size + 1) / 2)
    lanes_ok = np.array_equal(np.array(_read_host(lanes, 0, 8)), want)
    return {"ok": bool(halo_ok and lanes_ok), "halo": bool(halo_ok), "lanes": bool(lanes_ok)}


def _special_rows(op: str, dtype: str, rank: int) -> np.ndarray:
    """Signed zeros, infinities and NaN (floats), wrapping sums and spread bits (integers)."""
    dt = np.dtype(dtype)
    if dt.kind == "f":
        table = (
            (0.0, -0.0, np.inf, np.nan, 1.0, -np.nan),
            (-0.0, 0.0, -np.inf, 2.0, np.nan, 3.0),
        )
        return np.array(table[rank % 2], dtype=dt)
    info = np.iinfo(dt)
    if op == "or":
        return np.array(
            [1 << (rank % 8), 0, info.max >> rank, 1 << (dt.itemsize * 8 - 2)], dtype=dt
        )
    return np.array([info.max, info.min, info.max - rank, -1, 0, rank], dtype=dt)


def _allreduce_special_values(host: Any, transport: Any, rank: int, size: int) -> dict[str, Any]:
    """Byte-for-byte comparison of special values, rank order, on every rank and vs host."""
    failures = []
    for op, dtype in ALLREDUCE_CASES:
        mine = _special_rows(op, dtype, rank)
        n = mine.size
        reference = mine.copy()
        host.allreduce_device(reference, op)
        buffer = transport.allocate_buffer(n, dtype)
        _write_host(buffer, 0, mine)
        transport.allreduce_device(buffer, op)
        got = np.array(_read_host(buffer, 0, n))
        same = len(set(host.allgather_object(got.tobytes()))) == 1
        if got.tobytes() != reference.tobytes() or not same:
            failures.append(f"{op}/{dtype}")
    return {"ok": not failures, "failures": failures}


def _allreduce_refusal_then_valid(transport: Any, rank: int, size: int) -> dict[str, Any]:
    """A refusal on rank 0 alone (lanes past its buffer) raises the same error everywhere;
    a valid allreduce right after it must still be correct.

    With several ranks the refusal is the collective ``TransportError`` of the agreement.
    With one rank there is no agreement: the local argument check raises its own
    ``ValueError``, as the transport documents.
    """
    from .transport import TransportError

    expected = TransportError if size > 1 else ValueError
    buffer = transport.allocate_buffer(2 if rank == 0 else 8, "int64")
    try:
        transport.allreduce_device(buffer, "sum", lanes=4)
        message = "no error"
    except expected as exc:
        message = f"{type(exc).__name__}: {exc}"
    messages = transport.allgather_object(message)
    _write_host(buffer, 0, np.array([rank + 1, 7], dtype=np.int64))
    transport.allreduce_device(buffer, "sum", lanes=2)
    got = np.array(_read_host(buffer, 0, 2)).tolist()
    refused = "refused" in message if size > 1 else "lanes must be in" in message
    ok = (
        len(set(messages)) == 1
        and message.startswith(expected.__name__ + ":")
        and refused
        and got == [size * (size + 1) // 2, 7 * size]
    )
    return {"ok": bool(ok), "message": message[:200]}


def _time_allreduce(transport: Any, order: str, lanes: int, repeat: int) -> dict[str, float]:
    buffer = transport.allocate_buffer(MAX_LANES, "float64")
    for _ in range(3):
        transport.allreduce_device(buffer, "sum", lanes=lanes, order=order, check=False)
    device_sync()
    synced = []
    for _ in range(repeat):
        begin = time.perf_counter()
        transport.allreduce_device(buffer, "sum", lanes=lanes, order=order, check=False)
        device_sync()
        synced.append(time.perf_counter() - begin)
    begin = time.perf_counter()
    for _ in range(repeat):
        transport.allreduce_device(buffer, "sum", lanes=lanes, order=order, check=False)
    device_sync()
    pipelined = (time.perf_counter() - begin) / repeat
    return {
        "synced_median_s": statistics.median(synced),
        "synced_min_s": min(synced),
        "pipelined_s": pipelined,
    }


def _time_reduce_lanes(host: Any, lanes: int, repeat: int) -> dict[str, float]:
    """The host route solvers take today: a Taichi field through ``reduce_lanes``."""
    reductions = CommReductions(host)
    field = ti.field(ti.f64, shape=MAX_LANES)
    field.fill(1.0)
    for _ in range(3):
        reductions.reduce_lanes(field, lanes, "sum")
    device_sync()
    synced = []
    for _ in range(repeat):
        begin = time.perf_counter()
        reductions.reduce_lanes(field, lanes, "sum")
        synced.append(time.perf_counter() - begin)
    return {"synced_median_s": statistics.median(synced), "synced_min_s": min(synced)}


def _check_allreduce(
    host: Any, devices: dict[str, Any], rank: int, size: int, repeat: int
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    checks: dict[str, Any] = {}
    for label, transport in devices.items():
        for order in ("rank", "any"):
            cases = {}
            for op, dtype in ALLREDUCE_CASES:
                for lanes in ALLREDUCE_LANES:
                    cases[f"{op}/{dtype}/{lanes}"] = _allreduce_case(
                        host, transport, rank, size, op, dtype, lanes, order
                    )
            failures = [k for k, v in cases.items() if not v["ok"]]
            checks[f"allreduce_{label}_{order}"] = {
                "ok": not failures,
                "failures": failures[:8],
                "route": {op: transport.allreduce_route(op, order) for op in ("sum", "or")},
                "max_abs_diff": max(v["max_abs_diff"] for v in cases.values()),
                "max_scaled_diff": max(v["max_scaled_diff"] for v in cases.values()),
                "ranks_identical": all(v["ranks_identical"] for v in cases.values()),
                "bitwise_with_host": all(v["bitwise"] for v in cases.values()),
            }
            checks[f"allreduce_ordering_{label}_{order}"] = _allreduce_ordering(
                transport, rank, size, order
            )
            checks[f"allreduce_pending_halo_{label}_{order}"] = _allreduce_with_pending_halo(
                transport, rank, size, order
            )
        checks[f"allreduce_special_{label}"] = _allreduce_special_values(
            host, transport, rank, size
        )
        checks[f"allreduce_refusal_{label}"] = _allreduce_refusal_then_valid(transport, rank, size)
    timing = []
    for lanes in ALLREDUCE_TIMING_LANES:
        entry: dict[str, Any] = {"lanes": lanes, "op": "sum", "dtype": "float64"}
        entry["host_reduce_lanes"] = _time_reduce_lanes(host, lanes, repeat)
        for label, transport in devices.items():
            for order in ("rank", "any"):
                entry[f"{label}_{order}"] = _time_allreduce(transport, order, lanes, repeat)
        timing.append(entry)
    return checks, timing


def _environment(device: str, *, native: bool = False) -> dict[str, Any]:

    info: dict[str, Any] = {
        "hostname": platform.node(),
        "python": platform.python_version(),
        "taichi": ".".join(map(str, ti.__version__)),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "nccl_env": {k: v for k, v in os.environ.items() if k.startswith("NCCL_")},
    }
    if native:
        from .device import cuda_device_identity

        info["device"] = cuda_device_identity()
        info["torch_loaded"] = "torch" in sys.modules
        return info
    import torch

    info["torch"] = torch.__version__
    if device == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["device"] = {"name": props.name, "uuid": str(getattr(props, "uuid", ""))}
        info["visible_device_count"] = torch.cuda.device_count()
        try:
            info["nccl_version"] = ".".join(map(str, torch.cuda.nccl.version()))
        except Exception as exc:  # recorded, not fatal
            info["nccl_version"] = f"unavailable: {exc}"
        if torch.cuda.device_count() > 1:
            info["peer_access_0_1"] = bool(torch.cuda.can_device_access_peer(0, 1))
    return info


def run(
    *,
    device: str = "cuda",
    fences: tuple[str, ...] = ("stream", "sync"),
    sizes: tuple[int, ...] = (128, 640),
    repeat: int = 10,
    trials: int = 3,
    init_method: str | None = None,
    timeout: float = 300.0,
    on_summary: Callable[[dict[str, Any]], None] | None = None,
    native: bool = False,
    suites: tuple[str, ...] = ("exchange",),
) -> dict[str, Any]:
    """Run the self-test on this rank and return the summary of every rank (collective).

    Taichi must be initialised already (``arch=ti.cuda`` for ``device="cuda"``) and, on CUDA,
    the device bound. Rank and size come from the launcher (``RANK``/``WORLD_SIZE``).
    ``on_summary`` is called on every rank with the summary once the reports are gathered and
    before the transports close, so its output survives a teardown that hangs. ``suites``
    picks ``exchange`` (checks 1 to 5), ``allreduce`` (6 to 8) or both.
    """
    unknown = set(suites) - set(SUITES)
    if unknown or not suites:
        raise ValueError(f"suites must be a non-empty subset of {SUITES}, got {suites!r}")
    from .context import rank_from_environment
    from .transport import GlooTransport, MpiTransport, NativeNcclTransport, TorchTensorTransport

    env = rank_from_environment()
    if native and device != "cuda":
        raise ValueError("native NCCL self-test needs CUDA")
    host = (
        MpiTransport(timeout)
        if native
        else GlooTransport(env.rank, env.size, timeout=timeout, init_method=init_method)
    )
    devices: dict[str, Any] = {}
    try:
        if native:
            devices["nccl_native"] = NativeNcclTransport(
                rank=env.rank, size=env.size, timeout=timeout
            )
        else:
            for fence in fences:
                label = f"{'nccl' if device == 'cuda' else 'torch_gloo'}_{fence}"
                devices[label] = TorchTensorTransport(
                    env.rank, env.size, device=device, fence=fence, timeout=timeout
                )
    except BaseException:
        # A refused device transport refuses on every rank alike; leave no groups behind.
        for transport in devices.values():
            transport.close()
        host.close()
        raise
    transports = {"host": host, **devices}
    report: dict[str, Any] = {"rank": env.rank, "size": env.size, "device": device}
    try:
        report["environment"] = (
            _environment(device, native=True) if native else _environment(device)
        )
        # Two factories on one transport hand out the same schedule IDs. Their exchanges never
        # overlap here, so the tags (and NCCL's issue order) cannot be confused.
        checks: dict[str, Any] = {}
        if "exchange" in suites:
            factories = {k: ScheduleFactory(t, profile="off") for k, t in transports.items()}
            profiled = {k: ScheduleFactory(t, profile="sync") for k, t in transports.items()}
            checks.update(_check_slabs(factories, env.rank, env.size, trials))
            checks.update(_check_rows(factories, env.rank, env.size, trials))
            checks.update(_check_redistribution(factories, env.rank, env.size, trials))
            ordering = _check_ordering(factories, env.rank, env.size)
            checks.update({f"ordering_{k}": v for k, v in ordering.items()})
            report["timing"] = _time_refresh(factories, profiled, env.size, tuple(sizes), repeat)
        if "allreduce" in suites:
            allreduce, timing = _check_allreduce(host, devices, env.rank, env.size, repeat)
            checks.update(allreduce)
            report["allreduce_timing"] = timing
            if env.size < 3:
                report["allreduce_limits"] = (
                    "with two ranks every association of a sum is the same; three or more "
                    "ranks are needed to tell order='any' from the rank-order fold"
                )
        report["checks"] = checks
        report["ok"] = all(c["ok"] for c in checks.values())
    except Exception as exc:
        report["ok"] = False
        report["error"] = f"{type(exc).__name__}: {exc}"
    try:
        gathered = host.allgather_object(report)
        summary = {"ok": all(r.get("ok") for r in gathered), "ranks": gathered}
        if on_summary is not None:
            on_summary(summary)
    finally:
        for transport in devices.values():
            transport.close()
        host.close()
    return summary


def _mask_isolated(local_rank: int) -> None:
    """Narrow ``CUDA_VISIBLE_DEVICES`` to this rank's own GPU, as cgroup isolation would."""
    from .device import _parse_mask, nvidia_smi_device_count

    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = (
        _parse_mask(mask)
        if mask is not None
        else tuple(str(i) for i in range(nvidia_smi_device_count()))
    )
    if local_rank < len(devices):
        os.environ["CUDA_VISIBLE_DEVICES"] = devices[local_rank]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tidist.selftest",
        description="Compare the nccl transport with the host transport bit for bit, and time "
        "both. Start one process per GPU (torchrun --nproc_per_node=N).",
    )
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--native", action="store_true", help="compare native NCCL with MPI host")
    parser.add_argument("--fence", choices=("stream", "sync", "both"), default="both")
    parser.add_argument(
        "--suite",
        choices=("exchange", "allreduce", "all"),
        default="exchange",
        help="halo and row exchanges (default), the lane allreduce, or both",
    )
    parser.add_argument("--mask", choices=("permuted", "isolated"), default="permuted")
    parser.add_argument("--sizes", default="128,640,1280", help="plane edges for the timing")
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--init-method", default=None)
    parser.add_argument("--out", default=None, help="rank 0 writes the JSON summary here")
    args = parser.parse_args(argv)
    from .context import rank_from_environment
    from .device import local_rank_from_environment

    if args.native and (args.device != "cuda" or args.init_method is not None):
        parser.error("--native requires CUDA and MPI launcher setup")

    if args.device == "cuda":
        local, _ = local_rank_from_environment()
        if args.mask == "isolated" and local is not None:
            _mask_isolated(local)
        bind_from_environment()
    ti.init(
        arch=ti.cuda if args.device == "cuda" else ti.cpu,
        offline_cache=False,
        enable_fallback=False,
    )
    fences = ("stream", "sync") if args.fence == "both" else (args.fence,)
    sizes = tuple(int(s) for s in args.sizes.split(",") if s.strip())
    from .transport import TransportUnavailable

    def publish(summary: dict[str, Any]) -> None:
        summary["mask"] = args.mask
        if rank_from_environment().rank == 0:
            text = json.dumps(summary, indent=2, default=str)
            print(text, flush=True)
            if args.out:
                with open(args.out, "w", encoding="utf-8") as handle:
                    handle.write(text + "\n")

    try:
        summary = run(
            device=args.device,
            fences=fences,
            sizes=sizes,
            repeat=args.repeat,
            trials=args.trials,
            init_method=args.init_method,
            timeout=args.timeout,
            on_summary=publish,
            native=args.native,
            suites=SUITES if args.suite == "all" else (args.suite,),
        )
    except TransportUnavailable as exc:  # raised on every rank alike
        summary = {"ok": False, "error": f"TransportUnavailable: {exc}", "ranks": []}
        publish(summary)
    return 0 if summary["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
