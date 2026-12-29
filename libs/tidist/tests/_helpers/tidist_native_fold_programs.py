"""Rank program for the ``nccl_native`` rank-order device fold on real GPUs.

Run under ``mpirun -n R python tidist_native_fold_programs.py CASE OUT_DIR`` (the
transport needs a genuine MPI world). Every rank binds its GPU, initialises Taichi on
CUDA, builds a ``NativeNcclTransport``, runs CASE and writes ``OUT_DIR/rank<r>.json``.
Driven by ``integration/transport/test_native_fold_gpu.py``.

No ``from __future__ import annotations`` here: Taichi reads kernel annotations at runtime
and refuses them as strings ("Invalid type annotation").

With ``TIDIST_TEST_SHARED_GPU=1`` (set by the test driver, read only under ``tests/``) the
ranks share one GPU: ``native_nccl.verify_rank_devices`` is replaced by a no-op here and the
driver sets ``NCCL_MULTI_RANK_GPU_ENABLE=1``. The transport itself has no such switch.
"""

import ctypes as ct
import json
import os
import pathlib
import struct
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from _helpers.tidist_allreduce_programs import CASES, LANES, expected, lane_values


def _fill(buffer, values):
    whole = buffer.kernel_array.to_numpy()
    whole[buffer.offset : buffer.offset + values.size] = values
    buffer.kernel_array.from_numpy(whole)


def _host(buffer):
    return buffer.kernel_array.to_numpy()[buffer.offset : buffer.offset + buffer.count].copy()


def nccl_write_then_fold(t, ti) -> dict:
    """An NCCL receive writes the buffer and the rank-order allreduce follows at once, with
    no host wait in between (``check=False``, the exchange waited only afterwards).

    A warm-up round first runs the same calls with other values, so the fold kernel and the
    fill and read kernels are compiled and the cached rows scratch holds the warm-up rows.
    Without it, the first fold's compilation on the host gave the all-gather time to finish
    and the test passed with either fence removed. In the measured round a 5 ms host function
    stalls the transport's stream just before the exchange is posted, so the receive and the
    all-gather queued behind it run late: only the gathered-event wait keeps the fold on
    Taichi's stream from reading the warm-up rows still in the scratch. (The ready-event wait
    is exercised by ``stalled_streams``, where a kernel writes the lanes.)"""
    from tidist.transport.allreduce import fold_in_work_dtype
    from tidist.transport.base import Message

    rank, size, lanes = t.rank(), t.size(), 128
    src = t.allocate_buffer(lanes, np.float64)
    dst = t.allocate_buffer(lanes, np.float64)
    stall = _host_func_stall(5000)  # 5 ms

    def one_round(trial, stalled):
        rows = np.stack([lane_values(r, "sum", "float64", lanes, trial) for r in range(size)])
        _fill(src, rows[rank])
        if stalled:
            stall(t._stream)
        pending = t.post([Message((rank + 1) % size, 0, src)], [Message((rank - 1) % size, 0, dst)])
        t.allreduce_device(dst, "sum", lanes=lanes, check=False)
        t.wait(pending)
        # Every rank folded what it had received: rank r's lanes are those of rank r - 1.
        return _host(dst), fold_in_work_dtype(np.roll(rows, 1, axis=0), "sum")

    _, warm_want = one_round(trial=0, stalled=False)
    got, want = one_round(trial=1, stalled=True)
    differs = want != warm_want  # lanes where a stale fold would show
    return {
        "route": t.allreduce_route("sum"),
        "equal": got.tobytes() == want.tobytes(),
        "lanes_that_can_show_a_stale_fold": int(differs.sum()),
        "stale_lanes": int(np.sum(differs & (got == warm_want))),
    }


def sweep(t, ti) -> dict:
    """Every (op, dtype) at every lane count, checked and unchecked, whole buffer and a view
    at offset 2: the reference's bits, entries past the lanes untouched."""
    rank, size = t.rank(), t.size()
    out = {"mismatch": [], "touched": [], "routes": {}}
    for op, dtype in CASES:
        out["routes"][f"{op}/{dtype}"] = t.allreduce_route(op, "rank")
        whole = t.allocate_buffer(132, dtype)
        for view_at in (0, 2):
            buffer = whole[view_at:] if view_at else whole
            for lanes in LANES:
                for check in (True, False):
                    _fill(whole, np.full(132, 7, dtype=dtype))
                    _fill(buffer, lane_values(rank, op, dtype, lanes))
                    t.allreduce_device(buffer, op, lanes=lanes, check=check)
                    got = _host(whole)
                    key = f"{op}/{dtype}/{lanes}/view{view_at}/check{check}"
                    want = expected(size, op, dtype, lanes)
                    if got[view_at : view_at + lanes].tobytes() != want.tobytes():
                        out["mismatch"].append(key)
                    rest = np.concatenate([got[:view_at], got[view_at + lanes :]])
                    if not np.all(rest == 7):
                        out["touched"].append(key)
    return out


def rounds(t, ti) -> dict:
    """A kernel writes the lanes, the allreduce runs unchecked, a kernel reads the result,
    for many rounds with no host synchronisation; the rows scratch is reused each round."""
    rank, size, lanes, count = t.rank(), t.size(), 64, 50
    buffer = t.allocate_buffer(lanes, np.float64)
    total = ti.ndarray(ti.f64, shape=lanes)
    total.fill(0)

    @ti.kernel
    def write(buf: ti.types.ndarray(), r: ti.i32, k: ti.i32):
        for i in range(lanes):
            buf[i] = (r + 1) * 1000.0 + k * 3.0 + i * 0.5

    @ti.kernel
    def read(buf: ti.types.ndarray(), acc: ti.types.ndarray()):
        for i in range(lanes):
            acc[i] += buf[i]

    for k in range(count):
        write(buffer.kernel_array, rank, k)
        t.allreduce_device(buffer, "sum", lanes=lanes, check=False)
        read(buffer.kernel_array, total)
    got = total.to_numpy()
    i = np.arange(lanes)
    want = sum(sum((r + 1) * 1000.0 + k * 3.0 + i * 0.5 for r in range(size)) for k in range(count))
    return {"equal": bool(np.array_equal(got, want)), "scratch": len(t._fold_scratch)}


def _f32_bits(value: float) -> int:
    """The float32 bit pattern of a normal value, packed by Python (no NumPy arithmetic)."""
    return struct.unpack("<I", struct.pack("<f", value))[0]


# Lane 4 of ``subnormal``: 2^-126 - (R - 1) 2^-127 = (3 - R) 2^-127, unflushed.
_LANE4_BITS = {2: 0x00400000, 3: 0x00000000, 4: 0x80400000}


def subnormal(t, ti) -> dict:
    """The exception of the contract on CUDA: float32 sums with subnormals, beside normal
    lanes in the same call.

    Inputs and expected values are uint32 bit patterns compared as integers: after
    ``ti.init`` an arm64 host flushes subnormals in NumPy too, so a NumPy reference would
    flush like the device and prove nothing. The expected values are the unflushed sums.

    - Lanes 0-2: normal inputs 1.5, -2.25 and 1024 times (r + 1), exact sums; they must keep
      the reference bits (the contract holds where no subnormal is involved).
    - Lane 3: every input is the subnormal with pattern r + 3, so the unflushed result is the
      subnormal whose pattern is the integer sum of (r + 3); shows subnormal inputs and a
      subnormal result (flushed, the lane is 0).
    - Lane 4: rank 0 adds the normal 2^-126 (0x00800000), every other rank the subnormal
      -2^-127 (0x80400000); unflushed result 0x00400000, 0 and 0x80400000 for 2, 3 and 4
      ranks. Shows that a lane with a normal operand and a subnormal or even zero result
      also changes when the subnormal inputs are flushed (flushed, the lane is 2^-126).
    """
    rank, size = t.rank(), t.size()
    if size not in _LANE4_BITS:
        raise ValueError(f"no lane-4 pattern for {size} ranks")
    scale = size * (size + 1) // 2  # sum of (r + 1)

    def contribution(r):
        normal = [_f32_bits(v * (r + 1)) for v in (1.5, -2.25, 1024.0)]
        odd = [r + 3, 0x00800000 if r == 0 else 0x80400000]
        return np.array(normal + odd, dtype=np.uint32)

    want = np.array(
        [_f32_bits(v * scale) for v in (1.5, -2.25, 1024.0)]
        + [sum(r + 3 for r in range(size)), _LANE4_BITS[size]],
        dtype=np.uint32,
    )
    mine = contribution(rank)
    buffer = t.allocate_buffer(mine.size, np.float32)
    _fill(buffer, mine.view(np.float32))
    intact = _host(buffer).view(np.uint32).tolist() == mine.tolist()
    t.allreduce_device(buffer, "sum", lanes=mine.size, check=False)
    got = _host(buffer).view(np.uint32)
    return {
        "inputs_intact": intact,  # the fill copied the subnormal patterns unchanged
        "normal_equal": got[:3].tolist() == want[:3].tolist(),
        "subnormal_equal": [int(got[i]) == int(want[i]) for i in (3, 4)],
        "got": [int(v) for v in got],
        "want": [int(v) for v in want],
    }


def _host_func_stall(microseconds: int):
    """``cuLaunchHostFunc`` with libc ``usleep`` as the host function and the duration as its
    user-data pointer: launched on a stream, it holds back everything queued there after it.

    A C function rather than a Python callback: the driver runs host functions on its own
    thread, and a Python callback would need the GIL there, which deadlocks if the main
    thread waits on that stream while holding it. ``usleep`` reads its first argument
    register as an unsigned int, which is where the user-data pointer is passed."""
    cuda = ct.CDLL("libcuda.so.1")
    usleep = ct.cast(ct.CDLL(None).usleep, ct.c_void_p)
    launch = cuda.cuLaunchHostFunc
    launch.argtypes = (ct.c_void_p, ct.c_void_p, ct.c_void_p)
    launch.restype = ct.c_int

    def stall(stream):
        handle = stream.value if isinstance(stream, ct.c_void_p) else stream
        status = launch(handle, usleep, ct.c_void_p(microseconds))
        if status:
            raise RuntimeError(f"cuLaunchHostFunc failed (status {status})")

    return stall


def stalled_streams(t, ti) -> dict:
    """Both fences under stalled streams, for 80 rounds, with no host wait in a round.

    Before each round's write a 5 ms host function stalls Taichi's stream, so the kernel that
    writes the lanes runs late: without the ready event the all-gather would send the
    previous round's lanes. Before each allreduce the same host function stalls the transport's
    stream, so the all-gather runs late: without the gathered event the fold would read rows
    from the previous round. Every round's lanes differ, so either missing fence shows as a
    wrong round, on one GPU or on separate GPUs. A kernel copies each result into its row of
    a history array, read once at the end."""
    rank, size, lanes, count = t.rank(), t.size(), 128, 80
    buffer = t.allocate_buffer(lanes, np.float64)
    history = ti.ndarray(ti.f64, shape=(count, lanes))
    stall = _host_func_stall(5000)  # 5 ms

    @ti.kernel
    def write(buf: ti.types.ndarray(), r: ti.i32, k: ti.i32):
        for i in range(lanes):
            buf[i] = (r + 1) * 4096.0 + k * 8.0 + i * 0.25

    @ti.kernel
    def keep(buf: ti.types.ndarray(), out: ti.types.ndarray(), k: ti.i32):
        for i in range(lanes):
            out[k, i] = buf[i]

    for k in range(count):
        stall(t._pack_stream)
        write(buffer.kernel_array, rank, k)
        stall(t._stream)
        t.allreduce_device(buffer, "sum", lanes=lanes, check=False)
        keep(buffer.kernel_array, history, k)
    got = history.to_numpy()
    i = np.arange(lanes)
    want = np.stack(
        [sum((r + 1) * 4096.0 + k * 8.0 + i * 0.25 for r in range(size)) for k in range(count)]
    )
    wrong = [k for k in range(count) if not np.array_equal(got[k], want[k])]
    return {"route": t.allreduce_route("sum"), "wrong_rounds": wrong}


def rank_order(t, ti) -> dict:
    """Order-sensitive values: rank 1 adds 2^60 to every lane, rank 2 subtracts it, every
    other rank adds a small value that differs per rank and lane (ulp(2^60) = 256 is larger
    than any of them). In ascending rank order 2^60 swallows rank 0's term and the result is
    the sum of ranks 3 and up; in descending order it swallows those and the result is rank
    0's term; so every lane's sum depends on the order (from 3 ranks; with 2 ranks a sum of
    two terms is the same in either order). Order rank must give ``fold_in_work_dtype``'s
    bits; order any may differ (recorded, not required)."""
    from tidist.transport.allreduce import fold_in_work_dtype

    rank, size, lanes = t.rank(), t.size(), 128
    big, i = 2.0**60, np.arange(lanes)

    def contribution(r, dtype):
        if r == 1:
            row = np.full(lanes, big)
        elif r == 2:
            row = np.full(lanes, -big)
        else:
            row = 1.0 + r * 0.5 + i * 0.25
        return row.astype(dtype)

    out = {}
    for dtype in ("float64", "float32"):
        rows = np.stack([contribution(r, dtype) for r in range(size)])
        want = fold_in_work_dtype(rows, "sum")
        reverse = fold_in_work_dtype(rows[::-1].copy(), "sum")
        buffer = t.allocate_buffer(lanes, dtype)
        _fill(buffer, rows[rank])
        t.allreduce_device(buffer, "sum", lanes=lanes, order="rank", check=False)
        got = _host(buffer)
        _fill(buffer, rows[rank])
        t.allreduce_device(buffer, "sum", lanes=lanes, order="any", check=False)
        any_order = _host(buffer)
        out[dtype] = {
            "route": t.allreduce_route("sum", "rank"),
            "rank_equal": got.tobytes() == want.tobytes(),
            # Every lane's reference differs from the reversed fold (from 3 ranks).
            "order_sensitive": bool(np.all(want != reverse)),
            "any_equal": any_order.tobytes() == want.tobytes(),
            "rank_bytes": got.tobytes().hex(),
        }
    return out


CASES_BY_NAME = {
    f.__name__: f
    for f in (nccl_write_then_fold, sweep, rounds, subnormal, stalled_streams, rank_order)
}
SHARED_GPU = "TIDIST_TEST_SHARED_GPU"


def main(case: str, out_dir: str) -> None:
    from tidist.context import rank_from_environment
    from tidist.device import bind_from_environment

    env = rank_from_environment()
    bind_from_environment()
    import taichi as ti

    ti.init(arch=ti.cuda, default_fp=ti.f64, log_level=ti.ERROR)
    from tidist.transport import NativeNcclTransport, native_nccl

    if os.environ.get(SHARED_GPU) == "1":
        # Tests only: several ranks on one GPU, which the transport otherwise refuses.
        native_nccl.verify_rank_devices = lambda *args, **kwargs: None

    t = NativeNcclTransport(rank=env.rank, size=env.size)
    try:
        result = CASES_BY_NAME[case](t, ti)
    finally:
        t.close()
    path = pathlib.Path(out_dir) / f"rank{env.rank}.json"
    path.write_text(json.dumps(result))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
