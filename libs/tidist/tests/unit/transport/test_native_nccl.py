"""Native halo protocol checks with a fake CUDA/NCCL driver; no Torch import."""

import ctypes as ct
from unittest.mock import Mock

import numpy as np
import pytest

from tidist.schedule import _fill, _kernel_array, _length, _read_host, _write_host
from tidist.transport.base import BaseTransport, Message, TransportError, TransportTimeout
from tidist.transport.native_nccl import CudaHaloBuffer, NativeNcclTransport


class _Array(np.ndarray):
    def to_numpy(self):
        return self.copy()

    def from_numpy(self, source):
        self[:] = source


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


def test_zero_buffer_is_logical_empty_even_with_padded_storage():
    buf = _buffer(object(), 0)
    _fill(buf, -1.0)
    assert _length(buf) == buf[:].count == 0
    assert buf.kernel_array[0] == 0.0
