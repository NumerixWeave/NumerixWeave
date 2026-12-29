"""The rank-order device route of ``nccl_native``, with a fake driver and a stand-in fold.

The engine entry ``ti.nw.linalg.fold_ranks_into`` (capabilities version 42) is replaced by a
stand-in that implements :func:`tidist.transport.allreduce.fold_in_work_dtype`, and the
driver by a fake whose ``ncclAllGather`` copies the lanes of every rank into the rows
scratch through a table of device addresses. What is checked here: the gating on the
engine capability, the order of events, stream waits, the all-gather and the fold, the
scratch reuse, the view path, the result against the reference, and failures. The real
engine and NCCL run in ``integration/transport/test_native_fold_gpu.py``.
"""

import ctypes as ct
import itertools
from types import SimpleNamespace

import numpy as np
import pytest

from tidist.transport import native_nccl
from tidist.transport.allreduce import fold_in_work_dtype
from tidist.transport.base import BaseTransport, TransportError
from tidist.transport.native_nccl import (
    FOLD_CAPABILITY,
    CudaHaloBuffer,
    NativeNcclTransport,
    engine_fold,
)

PACK, NCCL = 0x77, 8


class _Array(np.ndarray):
    def to_numpy(self):
        return self.copy()

    def from_numpy(self, source):
        self[:] = source


class _Device:
    """Device memory of one rank: address -> host array, and the peers' lanes."""

    def __init__(self, peers):
        self.peers = peers  # rank -> array of that rank's buffer
        self.arrays = {}
        self.next = itertools.count(0x1000, 0x1000)

    def place(self, arr):
        ptr = next(self.next)
        self.arrays[ptr] = arr
        return ptr

    def at(self, ptr):
        for base, arr in self.arrays.items():
            if base <= ptr < base + arr.nbytes:
                return arr.reshape(-1), (ptr - base) // arr.itemsize
        raise KeyError(hex(ptr))


def _standin_fold(calls):
    def fold(out, rows, *, ranks, lanes, op):
        calls.append(("fold", out, rows, ranks, lanes, op))
        values = np.asarray(rows).reshape(ranks, -1)[:, :lanes]
        np.asarray(out).reshape(-1)[:lanes] = fold_in_work_dtype(values, op)

    return fold


def _transport(size=3, peers=None, rank=0):
    t = object.__new__(NativeNcclTransport)
    BaseTransport.__init__(t, rank, size, timeout=0.25)
    device = _Device(peers or {})
    t._device = device
    t._check_cuda = lambda: None
    t._comm = ct.c_void_p(5)
    t._stream = ct.c_void_p(NCCL)
    t._pack_stream = ct.c_void_p(PACK)
    t._token = object()
    t._pending = {}
    t._fold_scratch = {}
    t._broken = False
    t._abort_comm = lambda comm: 0
    t._event_destroy = lambda event: 0
    t._event_query = lambda event: 0
    t._async_error = lambda comm, err: 0
    t._ti = SimpleNamespace(
        f32="float32",
        f64="float64",
        i32="int32",
        i64="int64",
        ndarray=lambda dtype, shape: np.zeros(shape, dtype=dtype).view(_Array),
    )
    t._export = lambda arr, dtype: (device.place(arr), dtype.itemsize)
    calls = []

    def create(ptr, _flags):
        ct.cast(ptr, ct.POINTER(ct.c_void_p))[0] = 10 + len(calls)
        calls.append(("create",))
        return 0

    t._event_create = create
    for name in ("event_record", "stream_wait"):

        def log(*args, name=name):
            calls.append((name, *args))
            return 0

        setattr(t, f"_{name}", log)

    def all_gather(send, recv, count, dtype, comm, stream):
        calls.append(("all_gather", send, recv, count, dtype, comm, stream))
        src, i = device.at(send)
        dst, j = device.at(recv)
        for r in range(t._size):
            lanes = src[i : i + count] if r == t._rank else device.peers[r][:count]
            dst[j + r * count : j + (r + 1) * count] = lanes
        return 0

    def copy(dst, src, nbytes, stream):
        calls.append(("copy", dst, src, nbytes, stream))
        a, i = device.at(src)
        b, j = device.at(dst)
        n = nbytes // a.itemsize
        b[j : j + n] = a[i : i + n]
        return 0

    t._all_gather = all_gather
    t._copy = copy
    t._fold_ranks = _standin_fold(calls)
    return t, calls


def _buffer(t, values):
    arr = np.asarray(values).copy().view(_Array)
    return CudaHaloBuffer(arr, t._device.place(arr), arr.dtype, arr.size, t._token)


def _engine(version, *, entry=True, supported=True):
    fold = object()
    linalg = SimpleNamespace(fold_ranks_into=fold) if entry else SimpleNamespace()
    nw = SimpleNamespace(
        CAPABILITIES_VERSION=version,
        linalg=linalg,
        supports=lambda op, arch=None: supported or op != "linalg.fold_ranks_into",
    )
    return SimpleNamespace(nw=nw, cuda="cuda"), fold


@pytest.mark.parametrize(
    ("version", "entry", "supported", "offered"),
    [
        (20, True, True, False),  # this Mac's wheel
        (FOLD_CAPABILITY - 1, True, True, False),
        (FOLD_CAPABILITY, False, True, False),
        (FOLD_CAPABILITY, True, False, False),
        (FOLD_CAPABILITY, True, True, True),
        (FOLD_CAPABILITY + 5, True, True, True),
    ],
)
def test_the_device_rank_order_route_needs_the_engine_fold(version, entry, supported, offered):
    ti, fold = _engine(version, entry=entry, supported=supported)
    assert (engine_fold(ti) is fold) is offered
    assert engine_fold(SimpleNamespace(cuda="cuda")) is None  # stock Taichi
    t, _ = _transport()
    t._fold_ranks = engine_fold(ti)
    rank_route = "device" if offered else "host"
    for op in ("sum", "min", "max", "or"):
        assert t.allreduce_route(op, "rank") == rank_route
    assert t.allreduce_route("or", "any") == rank_route  # NCCL has no bitwise reduction
    for op in ("sum", "min", "max"):
        assert t.allreduce_route(op, "any") == "device"  # one ncclAllReduce, as before
    assert t.allreduce_route("prod", "rank") == "host"  # refused by the checks


def test_all_gather_then_a_stream_wait_then_the_fold_then_the_host_waits():
    peers = {1: np.array([10.0, 20.0, 30.0, 40.0]), 2: np.array([100.0, 200.0, 300.0, 400.0])}
    t, calls = _transport(peers=peers)
    buf = _buffer(t, [1.0, 2.0, 3.0, 4.0])
    t.allreduce_device(buf, "sum", lanes=3, check=False)
    names = [row[0] for row in calls]
    assert names == [
        "create",
        "create",
        "create",
        "event_record",  # lanes written: Taichi's stream
        "stream_wait",  # the transport stream waits for them
        "all_gather",
        "event_record",  # gathered: transport stream
        "stream_wait",  # Taichi's stream waits for the all-gather: the fence
        "fold",
        "event_record",  # folded: Taichi's stream; the host polls this one
    ]
    ready, gathered, done = (calls[i] for i in (3, 6, 9))
    assert ready[2].value == PACK and gathered[2].value == NCCL and done[2].value == PACK
    assert calls[4][1].value == NCCL and calls[4][2].value == ready[1].value
    assert calls[7][1].value == PACK and calls[7][2].value == gathered[1].value
    _, send, recv, count, dtype, comm, stream = calls[5]
    rows = t._fold_scratch[(np.dtype(np.float64), (3, 3), "rows")]
    assert (send, recv, count, dtype, comm.value, stream.value) == (
        buf.ptr,
        rows.ptr,
        3,
        8,
        5,
        NCCL,
    )
    _, out, rows_arg, ranks, lanes, op = calls[8]
    assert out is buf.kernel_array and rows_arg is rows.kernel_array
    assert (ranks, lanes, op) == (3, 3, "sum")
    assert buf.kernel_array.tolist() == [111.0, 222.0, 333.0, 4.0]  # entry 3 untouched
    assert t._pending == {}


def _lanes(rng, dtype, op, lanes):
    if dtype.kind == "f":
        values = rng.standard_normal(lanes) * 10.0 ** rng.integers(-6, 6, lanes)
        return values.astype(dtype)
    info = np.iinfo(dtype)
    values = rng.integers(info.min, info.max, lanes, dtype=dtype, endpoint=True)
    return np.abs(values // 2) if op == "or" else values


@pytest.mark.parametrize("check", [True, False], ids=["checked", "unchecked"])
@pytest.mark.parametrize("dtype", ["float32", "float64", "int32", "int64"])
@pytest.mark.parametrize("op", ["sum", "min", "max", "or"])
def test_the_device_rank_order_result_is_the_reference(op, dtype, check):
    dtype = np.dtype(dtype)
    if op == "or" and dtype.kind == "f":
        pytest.skip("or takes integer buffers only")
    rng = np.random.default_rng(11)
    size, lanes, length = 3, 34, 40
    rows = np.stack([_lanes(rng, dtype, op, length) for _ in range(size)])
    t, calls = _transport(size=size, peers={1: rows[1], 2: rows[2]})
    t._host = SimpleNamespace(allgather_object=lambda obj, timeout=None: [obj] * size)
    buf = _buffer(t, rows[0])
    t.allreduce_device(buf, op, lanes=lanes, check=check)
    want = rows[0].copy()
    want[:lanes] = fold_in_work_dtype(rows[:, :lanes], op)
    assert buf.kernel_array.tobytes() == want.tobytes()
    assert [row[0] for row in calls].count("fold") == 1


def test_a_view_is_folded_into_a_scratch_and_copied_in_place_on_the_same_stream():
    peers = {1: np.array([10.0, 20.0, 30.0]), 2: np.array([100.0, 200.0, 300.0])}
    t, calls = _transport(peers=peers)
    whole = _buffer(t, [-1.0, -2.0, 1.0, 2.0, 3.0, 9.0])
    view = whole[2:]
    t.allreduce_device(view, "max", lanes=2, check=False)
    assert whole.kernel_array.tolist() == [-1.0, -2.0, 100.0, 200.0, 3.0, 9.0]
    names = [row[0] for row in calls]
    assert names[names.index("fold") + 1] == "copy"
    _, dst, src, nbytes, stream = calls[names.index("copy")]
    out = t._fold_scratch[(np.dtype(np.float64), (2,), "out")]
    assert (dst, src, nbytes, stream.value) == (view.ptr, out.ptr, 16, PACK)


def test_scratch_is_kept_per_dtype_and_lane_count():
    peers = {1: np.arange(8.0), 2: np.arange(8.0)}
    t, _ = _transport(peers=peers)
    buf = _buffer(t, np.ones(8))
    for lanes in (4, 4, 2, 4):
        t.allreduce_device(buf, "sum", lanes=lanes, check=False)
    assert sorted(key[1] for key in t._fold_scratch) == [(3, 2), (3, 4)]


@pytest.mark.parametrize("failing", ["all_gather", "fold"])
def test_a_failure_in_the_gather_or_the_fold_closes_the_device_route(failing):
    t, _ = _transport(peers={1: np.zeros(4), 2: np.zeros(4)})
    aborted = []
    t._abort_comm = lambda comm: aborted.append(comm) or 0
    if failing == "all_gather":
        t._all_gather = lambda *args: 3
        match = "ncclAllGather failed"
    else:

        def fold(*args, **kwargs):
            raise RuntimeError("fold_ranks_into: bad operand")

        t._fold_ranks = fold
        match = "bad operand"
    with pytest.raises((TransportError, RuntimeError), match=match):
        t.allreduce_device(_buffer(t, np.ones(4)), "sum", lanes=2, check=False)
    assert t._broken and aborted
    # A checked call now refuses on every rank before anything is sent.
    t._host = SimpleNamespace(allgather_object=lambda obj, timeout=None: [obj] * 3)
    with pytest.raises(TransportError, match="communicator failed earlier"):
        t.allreduce_device(_buffer(t, np.ones(4)), "sum", lanes=2)


def test_an_old_engine_keeps_the_host_route_and_issues_nothing():
    t, calls = _transport(size=2, peers={1: np.array([1.0, 10.0, 100.0])})
    t._fold_ranks = None
    t._host = SimpleNamespace(
        allgather_object=lambda obj, timeout=None: [obj, (obj[0], np.array([1.0, 10.0]).tobytes())]
    )
    buf = _buffer(t, [2.0, 3.0, 4.0])
    t.allreduce_device(buf, "sum", lanes=2)
    assert buf.kernel_array.tolist() == [3.0, 13.0, 4.0]
    assert calls == []


def test_load_binds_the_all_gather_and_reads_the_engine_fold(monkeypatch):
    import sys
    from unittest.mock import Mock

    ti, fold = _engine(FOLD_CAPABILITY)
    impl = Mock()
    impl.current_cfg.return_value.arch = "cuda"
    ti.lang = SimpleNamespace(impl=impl)
    ti.nw.cuda_stream = lambda: 0
    monkeypatch.setitem(sys.modules, "taichi", ti)

    class _Lib:
        def __getattr__(self, name):
            def call(*args):
                if name == "cuCtxGetCurrent":
                    args[0]._obj.value = 3
                return 0

            fn = Mock(side_effect=call)
            setattr(self, name, fn)
            return fn

    monkeypatch.setattr(native_nccl.ct, "CDLL", lambda name: _Lib())
    t = object.__new__(NativeNcclTransport)
    t._load()
    assert t._fold_ranks is fold
    assert t._all_gather.argtypes[2] is ct.c_size_t
