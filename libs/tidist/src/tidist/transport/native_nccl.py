"""Experimental native NCCL point-to-point transport over Taichi CUDA ndarrays.

MPI is used only for setup, scalar/diagnostic collectives, and job abort. Halo payloads
stay on the GPU. A separate nonblocking CUDA stream orders NCCL after Taichi packing;
wait polls its completion event with a deadline before allowing unpacking.

The lane allreduce (:meth:`NativeNcclTransport.allreduce_device`) runs ``sum``, ``min`` and
``max`` with ``order="any"`` as one in-place ``ncclAllReduce`` on the same communicator and
stream, ordered and waited with the same two events as an exchange.

``order="rank"`` (and ``or``, which NCCL cannot reduce) runs on the device when the engine
has ``ti.nw.linalg.fold_ranks_into`` on CUDA (capabilities version
:data:`FOLD_CAPABILITY` or later, :func:`engine_fold`): one ``ncclAllGather`` of the K
lanes into an R x K ndarray on the transport's stream, then the engine's rank-order fold
of those rows into ``buffer[:K]``. The transport's stream is a non-blocking stream
(``cuStreamCreate`` flag 1), which does not synchronise implicitly with the legacy default
stream, and the fold launches on Taichi's stream; so an event recorded after the
all-gather is waited by Taichi's stream (``cuStreamWaitEvent``, no host wait) before the
fold is queued, and the call returns once an event after the fold completes. Older engines
keep the host route (read the lanes, gather over MPI, fold, write back).
"""

from __future__ import annotations

import ctypes as ct
import os
import time
from dataclasses import dataclass
from typing import Any, NoReturn

import numpy as np

from ..device import _cuda_entry, cuda_device_identity, verify_rank_devices
from .base import (
    SUPPORTED_DTYPES,
    BaseTransport,
    Message,
    TransportError,
    TransportTimeout,
    TransportUnavailable,
)
from .host import MpiTransport

_P = ct.c_void_p
_I = ct.c_int
_U = ct.c_uint
_ADDR = ct.c_uint64
_PPTR = ct.POINTER(_P)
_LEGACY = _P(1)
_CUDA_NOT_READY = 600
_NCCL_TYPES = {
    np.dtype(t): n
    for t, n in ((np.int8, 0), (np.int32, 2), (np.int64, 4), (np.float32, 7), (np.float64, 8))
}

_TI_TYPES = {
    np.dtype(np.float32): "f32",
    np.dtype(np.float64): "f64",
    np.dtype(np.int8): "i8",
    np.dtype(np.int32): "i32",
    np.dtype(np.int64): "i64",
}
_NCCL_OPS = {"sum": 0, "max": 2, "min": 3}  # ncclSum, ncclMax, ncclMin
_FOLD_OPS = ("sum", "min", "max", "or")

FOLD_CAPABILITY = 42
"""Engine capabilities version from which ``ti.nw.linalg.fold_ranks_into`` exists."""

_FOLD_OPERATION = "linalg.fold_ranks_into"

_POLL_SPIN_S = 2e-3
"""A wait does not sleep before it has lasted this long [s]; most exchanges are over by then."""
_POLL_SLEEP_MAX_S = 1e-3
"""Longest sleep between two queries of the completion event [s]."""


def engine_fold(ti):
    """``ti.nw.linalg.fold_ranks_into`` when the engine offers it on CUDA, else ``None``.

    Offered means capabilities version :data:`FOLD_CAPABILITY` or later, the entry present
    and ``ti.nw.supports("linalg.fold_ranks_into", arch=ti.cuda)``. The fold writes
    ``out[:lanes]`` with the rank-order fold of ``rows`` (R x lanes, row by row), the bits of
    :func:`tidist.transport.allreduce.fold_in_work_dtype` on lanes with no subnormal input,
    partial sum or result, and launches on Taichi's stream.
    """
    nw = getattr(ti, "nw", None)
    if getattr(nw, "CAPABILITIES_VERSION", 0) < FOLD_CAPABILITY:
        return None
    fold = getattr(getattr(nw, "linalg", None), "fold_ranks_into", None)
    supports = getattr(nw, "supports", None)
    if fold is None or supports is None or not supports(_FOLD_OPERATION, arch=ti.cuda):
        return None
    return fold


class _UniqueId(ct.Structure):
    _fields_ = [("internal", ct.c_char * 128)]


def _kernel_stream(ti):
    """The CUDA stream Taichi's kernels, the halo packing included, run on.

    Without ``ti.nw`` or below capabilities version 8 it is the legacy default stream. From
    version 8 the engine reports it through ``runtime.cuda_stream`` (read after
    ``ti.init``): 0 is the legacy default stream, anything else the stream's handle.
    Version 8 or later without that entry on CUDA is refused: the stream is then unknown.
    """
    nw = getattr(ti, "nw", None)
    if getattr(nw, "CAPABILITIES_VERSION", 0) < 8:
        return _LEGACY
    entry = _cuda_entry(ti, "cuda_stream")
    if entry is None:
        raise TransportUnavailable(
            "nccl_native needs the engine entry runtime.cuda_stream on CUDA (engine "
            f"capabilities version {nw.CAPABILITIES_VERSION})"
        )
    handle = int(entry())
    return _LEGACY if handle == 0 else _P(handle)


def _bind(lib, name, *argtypes):
    fn = getattr(lib, name)
    fn.argtypes = argtypes
    fn.restype = _I
    return fn


@dataclass
class CudaHaloBuffer:
    """A logical contiguous slice retaining its Taichi ndarray owner."""

    kernel_array: Any
    ptr: int
    dtype: np.dtype
    count: int
    owner: object
    offset: int = 0
    stride: int | None = None

    @property
    def device(self):
        return "cuda:0"

    def numel(self):
        return self.count

    def __getitem__(self, index):
        if isinstance(index, slice):
            start, end, step = index.indices(self.count)
            if step != 1:
                raise ValueError("halo views must be contiguous")
            return CudaHaloBuffer(
                self.kernel_array,
                self.ptr + start * (self.dtype.itemsize if self.stride is None else self.stride),
                self.dtype,
                max(0, end - start),
                self.owner,
                self.offset + start,
                self.stride,
            )
        i = self._index(index)
        return self.dtype.type(self.kernel_array[self.offset + i])

    def __setitem__(self, index, value):
        self.kernel_array[self.offset + self._index(index)] = value

    def _index(self, index):
        i = int(index)
        i = i + self.count if i < 0 else i
        if not 0 <= i < self.count:
            raise IndexError(index)
        return i

    def fill_(self, value):
        if self.offset or self.count != self.kernel_array.shape[0]:
            if self.count:
                raise ValueError("fill expects a complete halo buffer")
            return
        self.kernel_array.fill(value)


@dataclass
class _Exchange:
    ready: _P
    done: _P
    buffers: tuple[CudaHaloBuffer, ...]
    gathered: _P | None = None  # a rank-order allreduce: after the all-gather


class NativeNcclTransport(BaseTransport):
    """Opt-in device exchange requiring a genuine MPI launch and CUDA Taichi."""

    _NAME = "nccl_native"
    _pack_stream = _LEGACY  # replaced by _load
    _host_copy = None  # (ndarray, its host copy) between _read_lanes and _write_lanes
    _fold_ranks = None  # engine_fold(ti), set by _load; None keeps rank order on the host

    def __init__(self, *, rank, size, timeout=None, fence=None):
        if fence not in (None, "stream"):
            raise TransportUnavailable("nccl_native uses CUDA events, not the Torch fence knob")
        super().__init__(rank, size, timeout)
        self._host = MpiTransport(timeout)
        self._comm = _P()
        self._stream = _P()
        self._pending: dict[int, _Exchange] = {}
        self._fold_scratch: dict[tuple[np.dtype, tuple[int, ...], str], CudaHaloBuffer] = {}
        self._broken = False
        self._token = object()
        try:
            if (self._host.rank(), self._host.size()) != (rank, size):
                raise TransportUnavailable(
                    "nccl_native needs an MPI world matching the rank launcher"
                )
            error = None
            try:
                self._load()
            except (AttributeError, ImportError, OSError, RuntimeError) as exc:
                error = str(exc)
            errors = self._host.allgather_object(error)
            if any(errors):
                raise TransportUnavailable(f"native CUDA/NCCL prerequisites: {errors}")
            identity = cuda_device_identity()
            if not all(self._host.allgather_object(bool(identity and identity.get("uuid")))):
                raise TransportUnavailable("every native NCCL rank needs a CUDA device UUID")
            verify_rank_devices(self._host, None, identity)
            root_key = None
            if rank == 0:
                key = _UniqueId()
                try:
                    self._checked(self._unique(ct.byref(key)), "ncclGetUniqueId")
                    root_key = (bytes(key), None)
                except TransportError as exc:
                    root_key = (None, str(exc))
            key_bytes, error = self._host.allgather_object(root_key)[0]
            if error:
                raise TransportUnavailable(error)
            self._checked(
                self._init(ct.byref(self._comm), size, _UniqueId.from_buffer_copy(key_bytes), rank),
                "ncclCommInitRank",
            )
            self._checked(self._stream_create(ct.byref(self._stream), 1), "cuStreamCreate")
        except BaseException:
            self.close()
            raise

    def _load(self):
        import taichi as ti

        if ti.lang.impl.current_cfg().arch != ti.cuda:
            raise TransportUnavailable("initialize Taichi CUDA before nccl_native")
        self._ti = ti
        self._prog = ti.lang.impl.get_runtime().prog
        # The pack-ready event and self-message copies go on this stream (_kernel_stream).
        self._pack_stream = _kernel_stream(ti)
        cuda = ct.CDLL("libcuda.so.1")
        nccl = ct.CDLL(os.environ.get("NW_TIDIST_NCCL_LIB", "libnccl.so.2"))
        self._unique = _bind(nccl, "ncclGetUniqueId", ct.POINTER(_UniqueId))
        self._init = _bind(nccl, "ncclCommInitRank", _PPTR, _I, _UniqueId, _I)
        self._abort_comm = _bind(nccl, "ncclCommAbort", _P)
        self._destroy_comm = _bind(nccl, "ncclCommDestroy", _P)
        self._async_error = _bind(nccl, "ncclCommGetAsyncError", _P, ct.POINTER(_I))
        self._group_start = _bind(nccl, "ncclGroupStart")
        self._group_end = _bind(nccl, "ncclGroupEnd")
        self._send = _bind(nccl, "ncclSend", _P, ct.c_size_t, _I, _I, _P, _P)
        self._recv = _bind(nccl, "ncclRecv", _P, ct.c_size_t, _I, _I, _P, _P)
        self._all_reduce = _bind(nccl, "ncclAllReduce", _P, _P, ct.c_size_t, _I, _I, _P, _P)
        self._all_gather = _bind(nccl, "ncclAllGather", _P, _P, ct.c_size_t, _I, _P, _P)
        self._fold_ranks = engine_fold(ti)
        self._stream_create = _bind(cuda, "cuStreamCreate", _PPTR, _U)
        self._stream_destroy = _bind(cuda, "cuStreamDestroy_v2", _P)
        self._stream_wait = _bind(cuda, "cuStreamWaitEvent", _P, _P, _U)
        self._event_create = _bind(cuda, "cuEventCreate", _PPTR, _U)
        self._event_record = _bind(cuda, "cuEventRecord", _P, _P)
        self._event_query = _bind(cuda, "cuEventQuery", _P)
        self._event_destroy = _bind(cuda, "cuEventDestroy_v2", _P)
        self._copy = _bind(cuda, "cuMemcpyDtoDAsync_v2", _ADDR, _ADDR, ct.c_size_t, _P)
        self._current = _bind(cuda, "cuCtxGetCurrent", _PPTR)
        self._ctx = _P()
        self._checked(self._current(ct.byref(self._ctx)), "cuCtxGetCurrent")
        if not self._ctx.value:
            raise TransportUnavailable("Taichi CUDA context is not current")

    @staticmethod
    def _checked(status, operation):
        if status:
            raise TransportError(f"{operation} failed (status {status})")

    def _check_cuda(self):
        self._check_open()
        if self._broken:
            raise TransportError("native NCCL communicator failed; abort the job")
        active = _P()
        self._checked(self._current(ct.byref(active)), "cuCtxGetCurrent")
        if active.value != self._ctx.value or self._ti.lang.impl.get_runtime().prog != self._prog:
            raise TransportError("native NCCL must use the owning Taichi CUDA context before reset")

    def allocate_buffer(self, count, dtype):
        self._check_cuda()
        dtype = np.dtype(dtype)
        if dtype not in SUPPORTED_DTYPES or count < 0:
            raise ValueError(f"invalid native NCCL buffer: {count} elements of {dtype}")
        arr = self._ti.ndarray(getattr(self._ti, _TI_TYPES[dtype]), shape=max(1, count))
        arr.fill(0)
        pointer, stride = self._export(arr, dtype)
        return CudaHaloBuffer(arr, pointer, dtype, count, self._token, stride=stride)

    def _export(self, arr, dtype):
        """``(device address, stride of the first axis)`` of a contiguous Taichi ndarray."""
        entry = _cuda_entry(self._ti, "device_buffer")
        stride = dtype.itemsize
        if entry is None:
            pointer = int(self._prog.get_ndarray_data_ptr_as_int(arr.arr))
        else:
            buf = entry(arr)
            if not buf.contiguous:
                raise ValueError("halo views must be contiguous")
            pointer, stride = buf.ptr, buf.strides[0]
        if pointer <= 0:
            raise TransportError("Taichi did not export a CUDA ndarray address")
        return pointer, stride

    def _check_buffer(self, buffer, *, writeable, what):
        if not isinstance(buffer, CudaHaloBuffer) or buffer.owner is not self._token:
            raise TransportError(f"{what}: expected a native CUDA halo buffer from this transport")
        return buffer

    def _buffer_layout(self, buffer):
        return buffer.dtype.str, buffer.count

    def _buffer_shape(self, buffer):
        return (buffer.count,), buffer.dtype

    def _read_lanes(self, buffer, lanes):
        # The host route reads the whole ndarray once (a Taichi ndarray has no partial
        # read or write) and keeps it for _write_lanes, which puts the folded lanes into
        # it and writes it back: one read instead of two. Every other entry of the ndarray,
        # past the lanes and in other views of it, is written back as read here, so no
        # device work may write them between this read and the write-back (an exchange
        # receiving into another view of the same ndarray, still pending); writing the
        # whole array back had that requirement before, from a later read.
        whole = buffer.kernel_array.to_numpy()
        self._host_copy = (buffer.kernel_array, whole)
        return whole[buffer.offset : buffer.offset + lanes].copy()

    def _write_lanes(self, buffer, values):
        held, self._host_copy = self._host_copy, None
        if not values.size:
            return
        if held is not None and held[0] is buffer.kernel_array:
            whole = held[1]
        else:
            whole = buffer.kernel_array.to_numpy()
        whole[buffer.offset : buffer.offset + values.size] = values
        buffer.kernel_array.from_numpy(whole)

    def allreduce_route(self, op, order="rank"):
        """``device`` for ``sum``/``min``/``max`` with ``order="any"``, and for every op in
        rank order when the engine has the rank fold (:func:`engine_fold`); else ``host``."""
        if order == "any" and op in _NCCL_OPS:
            return "device"
        return "device" if self._fold_ranks is not None and op in _FOLD_OPS else "host"

    def _device_problem(self):
        return f"rank {self._rank}: native NCCL communicator failed earlier" if self._broken else ""

    def _allreduce(self, buffer, dtype, lanes, op, order, timeout):
        if lanes == 0:
            return
        self._check_cuda()
        seconds = self._timeout if timeout is None else timeout
        if order != "any" or op not in _NCCL_OPS:
            self._gather_and_fold(buffer, dtype, lanes, op, seconds)
            return
        state = _Exchange(_P(), _P(), (buffer,))
        self._pending[id(state)] = state
        try:
            for event in (state.ready, state.done):
                self._checked(self._event_create(ct.byref(event), 2), "cuEventCreate")
            self._checked(
                self._event_record(state.ready, self._pack_stream), "cuEventRecord(lanes)"
            )
            self._checked(self._stream_wait(self._stream, state.ready, 0), "cuStreamWaitEvent")
            self._checked(
                self._all_reduce(
                    buffer.ptr,
                    buffer.ptr,
                    lanes,
                    _NCCL_TYPES[dtype],
                    _NCCL_OPS[op],
                    self._comm,
                    self._stream,
                ),
                "ncclAllReduce",
            )
            self._checked(self._event_record(state.done, self._stream), "cuEventRecord(reduce)")
        except BaseException:
            self._mark_broken()
            raise
        self._wait_remote(state, seconds)

    def _gather_and_fold(self, buffer, dtype, lanes, op, seconds):
        """Rank order on the device: all-gather the lanes, then the engine fold.

        Streams: the all-gather runs on the transport's stream after the lanes' writer
        (event on Taichi's stream); Taichi's stream waits for an event recorded after the
        all-gather, then the fold is queued on it; the host waits for an event after the
        fold. The rows scratch is reused per (dtype, lanes): the next all-gather into it is
        ordered after this fold by the next call's first event.
        """
        rows = self._scratch(dtype, (self._size, lanes), "rows")
        state = _Exchange(_P(), _P(), (buffer, rows), gathered=_P())
        self._pending[id(state)] = state
        try:
            for event in (state.ready, state.gathered, state.done):
                self._checked(self._event_create(ct.byref(event), 2), "cuEventCreate")
            self._checked(
                self._event_record(state.ready, self._pack_stream), "cuEventRecord(lanes)"
            )
            self._checked(self._stream_wait(self._stream, state.ready, 0), "cuStreamWaitEvent")
            self._checked(
                self._all_gather(
                    buffer.ptr, rows.ptr, lanes, _NCCL_TYPES[dtype], self._comm, self._stream
                ),
                "ncclAllGather",
            )
            self._checked(self._event_record(state.gathered, self._stream), "cuEventRecord(gather)")
            # The fence: the fold launches on Taichi's stream, which does not wait for the
            # non-blocking transport stream by itself.
            self._checked(
                self._stream_wait(self._pack_stream, state.gathered, 0), "cuStreamWaitEvent(fold)"
            )
            self._fold_into(buffer, rows, dtype, lanes, op)
            self._checked(self._event_record(state.done, self._pack_stream), "cuEventRecord(fold)")
        except BaseException:
            self._mark_broken()
            raise
        self._wait_remote(state, seconds)

    def _fold_into(self, buffer, rows, dtype, lanes, op):
        """Queue the engine fold of ``rows`` into ``buffer[:lanes]`` on Taichi's stream.

        The fold writes ``out[:lanes]`` of whole operands, so a view that does not start
        at its ndarray's first entry is folded into a scratch of ``lanes`` entries and
        copied into place on the same stream.
        """
        if buffer.offset == 0:
            self._fold_ranks(
                buffer.kernel_array, rows.kernel_array, ranks=self._size, lanes=lanes, op=op
            )
            return
        out = self._scratch(dtype, (lanes,), "out")
        self._fold_ranks(out.kernel_array, rows.kernel_array, ranks=self._size, lanes=lanes, op=op)
        self._checked(
            self._copy(buffer.ptr, out.ptr, lanes * dtype.itemsize, self._pack_stream),
            "cuMemcpyDtoDAsync(fold)",
        )

    def _scratch(self, dtype, shape, role):
        """A device ndarray of ``shape`` for the rank-order allreduce, kept per role and size."""
        key = (dtype, shape, role)
        held = self._fold_scratch.get(key)
        if held is None:
            arr = self._ti.ndarray(getattr(self._ti, _TI_TYPES[dtype]), shape=shape)
            pointer, _ = self._export(arr, dtype)
            held = CudaHaloBuffer(arr, pointer, dtype, int(np.prod(shape)), self._token)
            self._fold_scratch[key] = held
        return held

    def _copy_local(self, src, dst):
        if src.count and src.ptr != dst.ptr:
            self._checked(
                self._copy(dst.ptr, src.ptr, src.count * src.dtype.itemsize, self._pack_stream),
                "cuMemcpyDtoDAsync",
            )

    def _post_remote(self, sends: list[Message], recvs: list[Message]):
        self._check_cuda()
        sends = [m for m in sends if m.buffer.count]
        recvs = [m for m in recvs if m.buffer.count]
        if not sends and not recvs:
            return None
        state = _Exchange(_P(), _P(), tuple(m.buffer for m in sends + recvs))
        self._pending[id(state)] = state
        try:
            for event in (state.ready, state.done):
                self._checked(self._event_create(ct.byref(event), 2), "cuEventCreate")
            self._checked(self._event_record(state.ready, self._pack_stream), "cuEventRecord(pack)")
            self._checked(self._stream_wait(self._stream, state.ready, 0), "cuStreamWaitEvent")
            self._checked(self._group_start(), "ncclGroupStart")
            try:
                for operation, messages in ((self._recv, recvs), (self._send, sends)):
                    for m in messages:
                        buf = m.buffer
                        self._checked(
                            operation(
                                buf.ptr,
                                buf.count,
                                _NCCL_TYPES[buf.dtype],
                                m.peer,
                                self._comm,
                                self._stream,
                            ),
                            "ncclRecv/ncclSend",
                        )
            finally:
                self._checked(self._group_end(), "ncclGroupEnd")
            self._checked(self._event_record(state.done, self._stream), "cuEventRecord(halo)")
        except BaseException:
            self._mark_broken()
            raise
        return state

    def _wait_remote(self, backend, timeout):
        self._check_cuda()
        if backend is None:
            return
        start = time.monotonic()
        try:
            while True:
                status = self._event_query(backend.done)
                if status != _CUDA_NOT_READY:
                    self._checked(status, "cuEventQuery(halo)")
                    break
                error = _I()
                self._checked(
                    self._async_error(self._comm, ct.byref(error)), "ncclCommGetAsyncError"
                )
                self._checked(error.value, "asynchronous NCCL exchange")
                waited = time.monotonic() - start
                if waited >= timeout:
                    raise TransportTimeout(f"rank {self._rank}: native NCCL halo timed out")
                # The GPU idles from the end of the transfer to the end of the sleep, because the
                # next kernel is not queued before this call returns.
                if waited >= _POLL_SPIN_S:
                    time.sleep(min(_POLL_SLEEP_MAX_S, 0.1 * waited))
        except BaseException:
            self._mark_broken()
            raise
        self._drop_events(backend)

    def _drop_events(self, state):
        for event in (state.ready, state.gathered, state.done):
            if event is not None and event.value:
                self._event_destroy(event)
        self._pending.pop(id(state), None)

    def _mark_broken(self):
        self._broken = True
        if self._comm.value:
            self._abort_comm(self._comm)
            self._comm = _P()

    def allgather_object(self, obj, timeout=None):
        self._check_open()
        return self._host.allgather_object(obj, timeout)

    def barrier(self, timeout=None):
        self._check_open()
        self._host.barrier(timeout)

    def abort(self, errorcode=1) -> NoReturn:
        self._mark_broken()
        self._host.abort(errorcode)

    def _close(self):
        if self._pending:
            self._mark_broken()
        elif self._comm.value:
            self._destroy_comm(self._comm)
            self._comm = _P()
        for state in tuple(self._pending.values()):
            self._drop_events(state)
        if self._stream.value:
            self._stream_destroy(self._stream)
        self._fold_scratch = {}
        self._host.close()
