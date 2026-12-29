"""Local transforms of the slab-distributed FFT on the GPU: cuFFT on Taichi fields.

:class:`CufftSlabTransforms` is the CUDA backend of
:class:`tifft.Math.distributed_fft.DistributedFFT`::

    fft = DistributedFFT(context, dims, channels=3, transforms=CufftSlabTransforms)

It needs Taichi on CUDA, a cuFFT library and an engine that reports the address of a field
(``runtime.device_buffer``). There is no other backend behind it: a rank without one of these
raises, and :class:`~tifft.Math.distributed_fft.DistributedFFT` reports that on every rank. A rank
that quietly used another transform would leave the others with different work and buffers.
"""

# No `from __future__ import annotations`: Taichi reads kernel annotations at runtime.

import ctypes as c
from typing import Any

import numpy as np
import taichi as ti

from tidist.layout import INT32_MAX, LayoutLimitError
from tifft.Math.cufft_fields import (
    _CUFFT_C2R,
    _CUFFT_D2Z,
    _CUFFT_R2C,
    _CUFFT_Z2D,
    _I,
    _IP,
    _P,
    CudaFieldPlans,
    _bind,
    _engine_device_buffer,
    _log_fence,
    check_cufft_libraries,
)
from tifft.Math.distributed_fft import SlabSpectrum, SlabTransforms

__all__ = ["CufftSlabTransforms", "check_cufft_slabs"]

_CUFFT_C2C = 0x29
_CUFFT_Z2Z = 0x69
_KINDS = {
    np.dtype(np.float32): (ti.f32, 4, _CUFFT_R2C, _CUFFT_C2R, _CUFFT_C2C, ("R2C", "C2R", "C2C")),
    np.dtype(np.float64): (ti.f64, 8, _CUFFT_D2Z, _CUFFT_Z2D, _CUFFT_Z2Z, ("D2Z", "Z2D", "Z2Z")),
}
"""Per dtype: the Taichi type, its bytes, the cuFFT types and the ends of the cuFFT calls."""
_FORWARD, _INVERSE = -1, 1
_SIZE_P = c.POINTER(c.c_size_t)


def _require_cuda_buffers() -> Any:
    """The engine's address query, or an error that names what is missing."""
    if ti.lang.impl.current_cfg().arch != ti.cuda:
        raise RuntimeError("the cuFFT slab transform needs Taichi initialised with arch=ti.cuda")
    entry = _engine_device_buffer()
    if entry is None:
        raise RuntimeError(
            "the cuFFT slab transform needs an engine with runtime.device_buffer, which this "
            "Taichi build does not have"
        )
    return entry


def check_cufft_slabs() -> None:
    """Raise when this process cannot build :class:`CufftSlabTransforms`. Allocates nothing.

    Raises:
        RuntimeError: Taichi is not on CUDA, the engine reports no field addresses, or cuFFT is
            missing.
        OSError: the CUDA driver library is missing.
    """
    _require_cuda_buffers()
    check_cufft_libraries()


@ti.kernel
def _fill_channels(field: ti.template(), channels: ti.i32, value: ti.f64):
    for I in ti.grouped(field):
        if I[0] < channels:
            field[I] = ti.cast(value, field.dtype)


class CufftSlabTransforms(CudaFieldPlans, SlabTransforms):
    """Batched cuFFT plans on three scalar Taichi fields with the exact extents of the slab.

    ``forward_yz`` and ``inverse_yz`` are 2-D real transforms over (y, z), one per x plane and
    channel. ``forward_x`` and ``inverse_x`` are 1-D complex transforms over x, in place. The
    scale is left to the caller. cuFFT destroys the input of ``inverse_yz``.

    Plans are kept per number of channels. Those for one and for all channels are made here;
    another count is planned at its first use, where a failure on several ranks ends the job
    because the exchange may have started. All plans share one work area, since they never run
    at the same time.

    A storage without points is ``None``, because a Taichi field cannot be empty, and such a rank
    makes no plan for it.

    The object belongs to the thread, the Taichi program and the CUDA context it was made in.
    Close it before ``ti.reset()``.

    Args:
        geometry: the slab of this rank.
        channels: channels to allocate.
        dtype: float32 or float64.

    Raises:
        RuntimeError: Taichi is not on CUDA, cuFFT or the engine's address query is missing, or
            a cuFFT call failed.
        OSError: the CUDA driver library is missing.
        LayoutLimitError: a storage or the work area is beyond the int32 range of its indices.
    """

    name = "cufft"

    def __init__(self, geometry: SlabSpectrum, channels: int, dtype: Any) -> None:
        geometry.check_limits(channels)
        kinds = _KINDS[np.dtype(dtype)]
        self.dtype, self.real_width = kinds[:2]
        self._types, names = kinds[2:5], kinds[5]
        self._geometry = geometry
        self._plans: dict[tuple[str, int], c.c_int] = {}
        self._work: Any = None
        self.work_bytes = 0
        self.real = self.mixed = self.spectrum = None
        self._device_buffer = _require_cuda_buffers()
        self._open_libraries()
        self._exec_forward = _bind(self.fft, f"cufftExec{names[0]}", _I, _P, _P)
        self._exec_inverse = _bind(self.fft, f"cufftExec{names[1]}", _I, _P, _P)
        self._exec_complex = _bind(self.fft, f"cufftExec{names[2]}", _I, _P, _P, _I)
        self._create = _bind(self.fft, "cufftCreate", _IP)
        self._auto_allocation = _bind(self.fft, "cufftSetAutoAllocation", _I, _I)
        self._make_plan = _bind(
            self.fft, "cufftMakePlanMany", _I, _I, _IP, _IP, _I, _I, _IP, _I, _I, _I, _I, _SIZE_P
        )
        self._set_work_area = _bind(self.fft, "cufftSetWorkArea", _I, _P)
        self._set_stream = _bind(self.fft, "cufftSetStream", _I, _P)
        try:
            self._retain_context()
            self.real, self._real_ptr = self._storage(geometry.real_shape(channels))
            self.mixed, self._mixed_ptr = self._storage(geometry.mixed_shape(channels))
            self.spectrum, self._spectrum_ptr = self._storage(geometry.spectral_shape(channels))
            self._prepare(1, channels)
            self.ready = True
            _log_fence(self.fence_mode, self.fence_reason)
        except BaseException:
            self.close()
            raise

    # -- construction -----------------------------------------------------------------------------

    def _storage(self, shape: tuple[int, ...]) -> tuple[Any, int | None]:
        """A field in a tree of its own, so that it is dense and aligned, and its address."""
        count = int(np.prod(shape, dtype=np.int64))
        if count == 0:
            return None, None
        field = ti.field(self.dtype)
        builder = ti.FieldsBuilder()
        builder.dense(ti.axes(*range(len(shape))), shape).place(field)
        self.trees.append(builder.finalize())
        return field, self._pointer(field, count)

    def _prepare(self, *counts: int) -> None:
        """Make the plans for these channel counts and give every plan the work area."""
        nx, ny, nz = self._geometry.dims
        nh = self._geometry.nh
        planes = self._geometry.x_range[1] - self._geometry.x_range[0]
        modes = self._geometry.y_range[1] - self._geometry.y_range[0]
        forward, inverse, complex_ = self._types
        sizes = []
        for channels in dict.fromkeys(counts):
            wanted = {}
            if planes:
                real, half, batch = (ny, nz), (ny, nh), channels * planes
                wanted["forward_yz"] = (real, real, half, forward, batch)
                wanted["inverse_yz"] = (real, half, real, inverse, batch)
            if modes:
                wanted["x"] = ((nx,), (nx,), (nx,), complex_, channels * modes * nh)
            for kind, arguments in wanted.items():
                self._plans[kind, channels], size = self._plan(*arguments)
                sizes.append(size)
        if sizes:
            self._share_work_area(max(sizes))

    def _plan(
        self, dims: tuple, source: tuple, target: tuple, kind: int, batch: int
    ) -> tuple[Any, int]:
        """A plan of ``batch`` packed transforms without a work area, and the bytes it needs."""
        handle = _I()
        self._create(c.byref(handle))
        self.handles.append(handle)
        self._auto_allocation(handle, 0)
        rank = len(dims)
        size = c.c_size_t()
        self._make_plan(
            handle,
            rank,
            (_I * rank)(*dims),
            (_I * rank)(*source),
            1,
            int(np.prod(source)),
            (_I * rank)(*target),
            1,
            int(np.prod(target)),
            kind,
            batch,
            c.byref(size),
        )
        self._set_stream(handle, self.stream)
        return handle, int(size.value)

    def _share_work_area(self, needed: int) -> None:
        if self._work is None or needed > self.work_bytes:
            count = max(1, -(-needed // self.real_width))
            if count > INT32_MAX:
                raise LayoutLimitError("flat_elements", count, "the cuFFT work area")
            work = ti.ndarray(self.dtype, shape=count)
            pointer = self._pointer(work, count)
            if self._work is not None:
                # A transform that is still running uses the old area.
                ti.sync()
                self.wait(self.stream)
            self._work, self._work_ptr = work, pointer
            self.work_bytes = count * self.real_width
        for handle in self.handles:
            self._set_work_area(handle, self._work_ptr)

    # -- transforms -------------------------------------------------------------------------------

    def _run(self, kind: str, channels: int, call: Any, source: int, target: int, *sign: int):
        if not self.ready:
            raise RuntimeError("the cuFFT slab transform is closed or failed to plan")
        self._check_context()
        if (kind, channels) not in self._plans:
            self.ready = False  # stays so if this fails: a plan without a work area must not run
            self._prepare(channels)
            self.ready = True
        self._transform(call, self._plans[kind, channels], source, target, *sign)
        self.calls += 1

    def forward_yz(self, channels: int) -> None:
        if self.real is not None:
            self._run("forward_yz", channels, self._exec_forward, self._real_ptr, self._mixed_ptr)

    def forward_x(self, channels: int) -> None:
        if self.spectrum is not None:
            pointer = self._spectrum_ptr
            self._run("x", channels, self._exec_complex, pointer, pointer, _FORWARD)

    def inverse_x(self, channels: int) -> None:
        if self.spectrum is not None:
            pointer = self._spectrum_ptr
            self._run("x", channels, self._exec_complex, pointer, pointer, _INVERSE)

    def inverse_yz(self, channels: int) -> None:
        if self.real is not None:
            self._run("inverse_yz", channels, self._exec_inverse, self._mixed_ptr, self._real_ptr)

    def poison(self, storage: str, channels: int) -> None:
        field = getattr(self, storage)
        if field is not None:
            _fill_channels(field, channels, float("nan"))

    def close(self) -> None:
        """Destroy the plans, then the fields and the work area. Idempotent."""
        super().close()
        self._plans.clear()
        self._work = self.real = self.mixed = self.spectrum = None
