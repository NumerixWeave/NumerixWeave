"""Experimental native NCCL point-to-point transport over Taichi CUDA ndarrays.

MPI is used only for setup, scalar/diagnostic collectives, and job abort. Halo payloads
stay on the GPU. A separate nonblocking CUDA stream orders NCCL after Taichi packing;
wait polls its completion event with a deadline before allowing unpacking.
"""

from __future__ import annotations

import ctypes as ct
import os
import time
from dataclasses import dataclass
from typing import Any, NoReturn

import numpy as np

from ..device import cuda_device_identity, verify_rank_devices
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


class _UniqueId(ct.Structure):
    _fields_ = [("internal", ct.c_char * 128)]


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
                self.ptr + start * self.dtype.itemsize,
                self.dtype,
                max(0, end - start),
                self.owner,
                self.offset + start,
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


class NativeNcclTransport(BaseTransport):
    """Opt-in device exchange requiring a genuine MPI launch and CUDA Taichi."""

    _NAME = "nccl_native"

    def __init__(self, *, rank, size, timeout=None, fence=None):
        if fence not in (None, "stream"):
            raise TransportUnavailable("nccl_native uses CUDA events, not the Torch fence knob")
        super().__init__(rank, size, timeout)
        self._host = MpiTransport(timeout)
        self._comm = _P()
        self._stream = _P()
        self._pending: dict[int, _Exchange] = {}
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
        self._ptr = self._prog.get_ndarray_data_ptr_as_int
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
        arr = self._ti.ndarray(
            getattr(
                self._ti,
                {
                    np.dtype(np.float32): "f32",
                    np.dtype(np.float64): "f64",
                    np.dtype(np.int8): "i8",
                    np.dtype(np.int32): "i32",
                    np.dtype(np.int64): "i64",
                }[dtype],
            ),
            shape=max(1, count),
        )
        arr.fill(0)
        pointer = int(self._ptr(arr.arr))
        if pointer <= 0:
            raise TransportError("Taichi did not export a CUDA ndarray address")
        return CudaHaloBuffer(arr, pointer, dtype, count, self._token)

    def _check_buffer(self, buffer, *, writeable, what):
        if not isinstance(buffer, CudaHaloBuffer) or buffer.owner is not self._token:
            raise TransportError(f"{what}: expected a native CUDA halo buffer from this transport")
        return buffer

    def _buffer_layout(self, buffer):
        return buffer.dtype.str, buffer.count

    def _copy_local(self, src, dst):
        if src.count and src.ptr != dst.ptr:
            self._checked(
                self._copy(dst.ptr, src.ptr, src.count * src.dtype.itemsize, _LEGACY),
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
            self._checked(self._event_record(state.ready, _LEGACY), "cuEventRecord(pack)")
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
        deadline = time.monotonic() + timeout
        delay = 0.0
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
                if time.monotonic() >= deadline:
                    raise TransportTimeout(f"rank {self._rank}: native NCCL halo timed out")
                if delay:
                    time.sleep(delay)
                delay = min(1e-3, max(1e-5, 2 * delay))
        except BaseException:
            self._mark_broken()
            raise
        self._drop_events(backend)

    def _drop_events(self, state):
        for event in (state.ready, state.done):
            if event.value:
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
        self._host.close()
