"""Native halo protocol checks with a fake CUDA/NCCL driver; no Torch import."""

import ctypes as ct
import sys
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from tidist.schedule import _fill, _kernel_array, _length, _read_host, _write_host
from tidist.transport import native_nccl
from tidist.transport.base import (
    BaseTransport,
    Message,
    TransportError,
    TransportTimeout,
    TransportUnavailable,
)
from tidist.transport.native_nccl import CudaHaloBuffer, NativeNcclTransport


class _Array(np.ndarray):
    def to_numpy(self):
        return self.copy()

    def from_numpy(self, source):
        self[:] = source


@dataclass(frozen=True)
class _BufferInfo:
    contiguous: bool
    ptr: int = 0x1000
    strides: tuple = (16,)


@pytest.mark.parametrize("mode", ["supported", "strided", "unsupported", "missing"])
def test_allocate_buffer_uses_engine_or_legacy_pointer(mode):
    transport, _ = _transport()
    arr = Mock()
    nw = SimpleNamespace(supports=Mock(return_value=mode != "unsupported"))
    if mode != "missing":
        nw.device_buffer = Mock(return_value=_BufferInfo(mode != "strided"))
    transport._ti = SimpleNamespace(nw=nw, cuda="cuda", f64="f64", ndarray=Mock(return_value=arr))
    legacy = Mock(return_value=0x2000)
    transport._prog = SimpleNamespace(get_ndarray_data_ptr_as_int=legacy)
    if mode == "strided":
        with pytest.raises(ValueError, match="contiguous"):
            transport.allocate_buffer(8, np.float64)
        legacy.assert_not_called()
        return
    view = transport.allocate_buffer(8, np.float64)[1:][2:]
    if mode == "supported":
        nw.supports.assert_called_once_with("runtime.device_buffer", arch="cuda")
        nw.device_buffer.assert_called_once_with(arr)
        assert view.ptr == 0x1000 + 3 * 16
        legacy.assert_not_called()
    else:
        legacy.assert_called_once_with(arr.arr)
        assert view.ptr == 0x2000 + 3 * 8


class _FakeLibrary:
    """libcuda / libnccl where every call succeeds and a context is current."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)

        def call(*args):
            if name == "cuCtxGetCurrent":
                args[0]._obj.value = 3
            return 0

        fn = Mock(side_effect=call)
        setattr(self, name, fn)
        return fn


@pytest.mark.parametrize(
    ("engine", "stream"),
    [
        ("no_nw", 1),
        ("version_7", 1),
        ("version_8_default", 1),
        ("version_8_handle", 0x77),
        ("version_8_missing", None),
        ("version_8_unsupported", None),
    ],
)
def test_pack_event_and_self_copies_follow_the_kernel_stream(monkeypatch, engine, stream):
    impl = Mock()
    impl.current_cfg.return_value.arch = "cuda"
    ti = SimpleNamespace(cuda="cuda", lang=SimpleNamespace(impl=impl))
    if engine != "no_nw":
        ti.nw = SimpleNamespace(
            CAPABILITIES_VERSION=7 if engine == "version_7" else 8,
            supports=Mock(return_value=engine != "version_8_unsupported"),
        )
        if engine != "version_8_missing":
            ti.nw.cuda_stream = Mock(return_value=0x77 if engine == "version_8_handle" else 0)
    monkeypatch.setitem(sys.modules, "taichi", ti)
    libraries = Mock(side_effect=lambda name: _FakeLibrary())
    monkeypatch.setattr(native_nccl.ct, "CDLL", libraries)
    t, _ = _transport()
    if stream is None:
        with pytest.raises(TransportUnavailable, match=r"runtime\.cuda_stream"):
            t._load()
        libraries.assert_not_called()
        return
    t._load()
    if engine.startswith("version_8"):
        ti.nw.supports.assert_called_once_with("runtime.cuda_stream", arch="cuda")
        ti.nw.cuda_stream.assert_called_once_with()
    elif engine == "version_7":
        ti.nw.cuda_stream.assert_not_called()
    assert t._pack_stream.value == stream
    # The pack-ready event, before NCCL reads the send buffer.
    t.post([Message(1, 0, _buffer(t._token)[:2])], [])
    assert t._event_record.call_args_list[0].args[1].value == stream
    # A message to the rank itself is a device copy on the same stream.
    src, dst = _buffer(t._token), _buffer(t._token, ptr=0x2000)
    t.exchange([Message(0, 0, src[:2])], [Message(0, 0, dst[:2])])
    assert t._copy.call_args.args[3].value == stream


def _buffer(owner, count=8, ptr=0x1000, dtype=np.dtype(np.float64)):
    return CudaHaloBuffer(
        np.zeros(max(1, count), dtype=dtype).view(_Array), ptr, dtype, count, owner
    )


def _transport():
    t = object.__new__(NativeNcclTransport)
    BaseTransport.__init__(t, 0, 2, timeout=0.25)
    t._check_cuda = Mock()
    t._comm = ct.c_void_p(5)
    t._stream = ct.c_void_p(8)
    t._token = object()
    t._pending = {}
    t._broken = False
    t._abort_comm = Mock(return_value=0)
    t._event_destroy = Mock(return_value=0)
    t._copy = Mock(return_value=0)
    t._event_query = Mock(return_value=0)
    t._async_error = Mock(return_value=0)
    calls = []

    def create(ptr, _flags):
        ct.cast(ptr, ct.POINTER(ct.c_void_p))[0] = 10 + len(calls)
        calls.append(("create",))
        return 0

    t._event_create = create
    for name in ("event_record", "stream_wait", "group_start", "group_end", "send", "recv"):

        def log(*args, name=name):
            calls.append((name, *args))
            return 0

        setattr(t, f"_{name}", log)
    return t, calls


def test_views_preserve_pack_buffer_and_offsets():
    owner = object()
    buf = _buffer(owner)
    _write_host(buf, 2, np.array([3.0, 4.0]))
    v = buf[2:4]
    assert v.owner is owner
    assert v.ptr == buf.ptr + 16
    assert v.offset == 2 and v.numel() == 2
    assert _kernel_array(v) is buf.kernel_array
    np.testing.assert_array_equal(_read_host(buf, 2, 2), [3.0, 4.0])
    v[-1] = 7.0
    assert v[-1].item() == 7.0
    assert _length(buf) == 8
    with pytest.raises(ValueError, match="contiguous"):
        buf[::2]


def test_sorted_groups_record_pack_and_completion_and_keep_owner_alive():
    t, calls = _transport()
    send = _buffer(t._token)
    recv = _buffer(t._token, ptr=0x2000)
    p = t.post(
        [Message(1, 2, send[2:4]), Message(1, 1, send[:2]), Message(1, 3, send[:0])],
        [Message(1, 2, recv[2:4]), Message(1, 1, recv[:2])],
    )
    assert [row[0] for row in calls] == [
        "create",
        "create",
        "event_record",
        "stream_wait",
        "group_start",
        "recv",
        "recv",
        "send",
        "send",
        "group_end",
        "event_record",
    ]
    assert calls[2][-1].value == 1  # Taichi legacy stream
    assert calls[-1][-1].value == 8  # dedicated NCCL stream
    assert [(row[0], row[1], row[2], row[3]) for row in calls if row[0] in ("send", "recv")] == [
        ("recv", 0x2000, 2, 8),
        ("recv", 0x2010, 2, 8),
        ("send", 0x1000, 2, 8),
        ("send", 0x1010, 2, 8),
    ]
    assert all(v.owner is t._token for v in p._backend.buffers)
    t.wait(p)
    assert t._event_destroy.call_count == 2 and not t._pending
    with pytest.raises(TransportError, match="already been waited"):
        t.wait(p)


def test_self_wrap_uses_device_copy_and_no_nccl_group():
    t, calls = _transport()
    src = _buffer(t._token)
    dst = _buffer(t._token, ptr=0x2000)
    t.exchange([Message(0, 0, src[1:3])], [Message(0, 0, dst[2:4])])
    assert not calls
    d, s, n, stream = t._copy.call_args.args
    assert (d, s, n, stream.value) == (0x2010, 0x1008, 16, 1)
    with pytest.raises(TransportError, match="from this transport"):
        t.post([Message(1, 0, _buffer(object()))], [])


def test_timeout_aborts_communicator_and_does_not_copy_self_messages(monkeypatch):
    t, _ = _transport()
    buf = _buffer(t._token)
    t._event_query.return_value = 600
    times = iter([1.0, 2.0])
    monkeypatch.setattr("tidist.transport.native_nccl.time.monotonic", lambda: next(times))
    pending = t.post([Message(1, 0, buf[:2])], [])
    with pytest.raises(TransportTimeout, match="halo timed out"):
        t.wait(pending, 0.25)
    assert pending.waited and t._broken
    t._abort_comm.assert_called_once()
    t._copy.assert_not_called()


@pytest.mark.parametrize("done_at", [6.0e-4, 3.0e-3, 5.0e-2])
def test_a_wait_ends_soon_after_the_transfer(monkeypatch, done_at):
    # A clock that every query advances by 2 us and every sleep by its length.
    query_s = 2.0e-6
    clock, sleeps = [0.0], []

    def query(_event):
        clock[0] += query_s
        return 0 if clock[0] >= done_at else 600

    def sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(
        native_nccl, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=sleep)
    )
    t, _ = _transport()
    t._event_query = query
    t.wait(t.post([Message(1, 0, _buffer(t._token)[:2])], []), 10.0)
    assert clock[0] - done_at <= min(1.0e-3, 0.1 * done_at) + 2 * query_s
    assert bool(sleeps) == (done_at > 2.0e-3)


def test_zero_buffer_is_logical_empty_even_with_padded_storage():
    buf = _buffer(object(), 0)
    _fill(buf, -1.0)
    assert _length(buf) == buf[:].count == 0
    assert buf.kernel_array[0] == 0.0


def _reducing_transport():
    t, calls = _transport()

    def all_reduce(*args):
        calls.append(("all_reduce", *args))
        return 0

    t._all_reduce = all_reduce
    return t, calls


def test_allreduce_any_order_is_one_in_place_nccl_all_reduce_between_two_events():
    t, calls = _reducing_transport()
    t._pack_stream = ct.c_void_p(0x77)
    buf = _buffer(t._token, count=8)
    assert t.allreduce_route("sum", "any") == "device"
    t.allreduce_device(buf, "max", lanes=3, order="any", check=False)
    names = [row[0] for row in calls]
    assert names == [
        "create",
        "create",
        "event_record",
        "stream_wait",
        "all_reduce",
        "event_record",
    ]
    assert calls[2][2].value == 0x77  # ordered after the kernel that wrote the lanes
    _, send, recv, count, dtype, op, comm, stream = calls[4]
    assert (send, recv, count, dtype, op) == (buf.ptr, buf.ptr, 3, 8, 2)
    assert comm.value == 5 and stream.value == 8
    assert t._pending == {}


def test_allreduce_zero_lanes_issues_nothing():
    t, calls = _reducing_transport()
    t.allreduce_device(_buffer(t._token), "sum", lanes=0, order="any", check=False)
    assert calls == []


def test_allreduce_rank_order_and_or_take_the_host_route():
    t, calls = _reducing_transport()
    peer = np.array([1.0, 10.0, 100.0])
    t._host = SimpleNamespace(
        allgather_object=lambda obj, timeout=None: [obj, (obj[0], peer.tobytes())]
    )
    assert t.allreduce_route("sum") == "host" and t.allreduce_route("or", "any") == "host"
    buf = _buffer(t._token, count=4)
    buf.kernel_array[:] = [2.0, 3.0, 4.0, 5.0]
    t.allreduce_device(buf, "sum", lanes=3)
    assert buf.kernel_array.tolist() == [3.0, 13.0, 104.0, 5.0]
    assert calls == []


class _CountingArray(_Array):
    """A host stand-in for a Taichi ndarray that counts whole-array reads and writes."""

    def to_numpy(self):
        self.reads = getattr(self, "reads", 0) + 1
        return self.copy()

    def from_numpy(self, source):
        self.writes = getattr(self, "writes", 0) + 1
        self[:] = source


@pytest.mark.parametrize("offset", [0, 2], ids=["whole buffer", "view at 2"])
def test_host_route_reads_the_ndarray_once_and_leaves_entries_past_the_lanes(offset):
    t, calls = _reducing_transport()
    peer = np.array([1.0, 10.0, 100.0])
    t._host = SimpleNamespace(
        allgather_object=lambda obj, timeout=None: [obj, (obj[0], peer.tobytes())]
    )
    owner = np.arange(10.0).view(_CountingArray)
    whole = CudaHaloBuffer(owner, 0x1000, np.dtype(np.float64), 10, t._token)
    buf = whole[offset:]
    before = owner.copy()
    t.allreduce_device(buf, "sum", lanes=3)
    assert (owner.reads, owner.writes) == (1, 1)
    want = before.copy()
    want[offset : offset + 3] += peer
    # The lanes folded; every entry before the view and past the lanes as it was.
    assert owner.tobytes() == want.tobytes()
    assert t._host_copy is None and calls == []


def test_allreduce_timeout_aborts_the_communicator(monkeypatch):
    t, _ = _reducing_transport()
    t._event_query.return_value = 600
    times = iter([1.0, 2.0])
    monkeypatch.setattr("tidist.transport.native_nccl.time.monotonic", lambda: next(times))
    with pytest.raises(TransportTimeout):
        t.allreduce_device(
            _buffer(t._token), "sum", lanes=2, order="any", check=False, timeout=0.25
        )
    assert t._broken
    t._abort_comm.assert_called_once()


def test_allreduce_refuses_a_foreign_buffer():
    t, calls = _reducing_transport()
    # Unchecked: the refusal is local.
    with pytest.raises(TransportError, match="native CUDA halo buffer"):
        t.allreduce_device(_buffer(object()), "sum", order="any", check=False)
    # Checked: it goes through the agreement, so the peer raises the same error.
    t._host = SimpleNamespace(allgather_object=lambda obj, timeout=None: [obj, obj])
    with pytest.raises(TransportError, match=r"refused on some rank.*native CUDA halo buffer"):
        t.allreduce_device(_buffer(object()), "sum", order="any")
    assert calls == []


def test_mixed_routes_raise_the_same_error_from_one_record_format():
    # Rank 0 asks sum/rank (host route), rank 1 sum/any (device route): both send the same
    # (record, payload) pair, so each decodes the other and nothing reaches NCCL.
    from tidist.transport.allreduce import make_record

    t, calls = _reducing_transport()
    peer = make_record("", "sum", np.dtype(np.float64), 2, "any", "device", 0)
    t._host = SimpleNamespace(allgather_object=lambda obj, timeout=None: [obj, (peer, None)])
    buf = _buffer(t._token, count=4)
    with pytest.raises(TransportError, match=r"rank 1: sum float64 x 2, order any, route device"):
        t.allreduce_device(buf, "sum", lanes=2)
    assert calls == []


def test_checked_device_route_agrees_then_reduces_and_a_broken_communicator_refuses():
    t, calls = _reducing_transport()
    t._host = SimpleNamespace(allgather_object=lambda obj, timeout=None: [obj, obj])
    buf = _buffer(t._token, count=4)
    t.allreduce_device(buf, "min", lanes=2, order="any")
    assert [row[0] for row in calls].count("all_reduce") == 1
    t._broken = True
    with pytest.raises(TransportError, match=r"refused on some rank.*communicator failed"):
        t.allreduce_device(buf, "min", lanes=2, order="any")
    assert [row[0] for row in calls].count("all_reduce") == 1


def test_an_invalid_timeout_is_a_refusal_and_the_agreement_uses_the_default():
    t, calls = _reducing_transport()
    seen = []

    def gather(obj, timeout=None):
        seen.append(timeout)
        return [obj, obj]

    t._host = SimpleNamespace(allgather_object=gather)
    with pytest.raises(TransportError, match=r"refused on some rank.*ValueError: timeout"):
        t.allreduce_device(_buffer(t._token), "sum", order="any", timeout=-1)
    assert seen == [None] and calls == []


def test_preparation_failures_become_the_record_error():
    # A failed device-to-host read on the host route, and an engine query that raises on
    # the device route: both reach the agreement as this rank's refusal.
    t, calls = _reducing_transport()
    t._host = SimpleNamespace(allgather_object=lambda obj, timeout=None: [obj, obj])

    def bad_read(buffer, lanes):
        raise RuntimeError("CUDA error: device-side assert triggered")

    t._read_lanes = bad_read
    with pytest.raises(TransportError, match=r"refused on some rank.*RuntimeError: CUDA error"):
        t.allreduce_device(_buffer(t._token), "sum", lanes=2)

    def bad_query():
        raise RuntimeError("cuda_stream() failed")

    t._device_problem = bad_query
    with pytest.raises(TransportError, match=r"refused on some rank.*cuda_stream\(\) failed"):
        t.allreduce_device(_buffer(t._token), "sum", lanes=2, order="any")
    assert calls == []
