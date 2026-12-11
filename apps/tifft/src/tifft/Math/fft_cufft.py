"""Direct CUDA cuFFT for existing CUDA tensor consumers; no torch.fft or host fallback."""

import ctypes as c
import math
import threading

import torch

from tifft.Math.cufft_fields import _I, _IP, _LEGACY_STREAM, _P, _bind, _open_cufft
from tifft.Math.fft_pytorch import FFT3D_PyTorch


class FFT3D_CuFFT(FFT3D_PyTorch):
    """Natural-order, batched C2C/Z2Z transforms on the owning CUDA stream.

    This adapter keeps existing tensor layouts. The separate field backend bypasses
    these tensors where a Taichi-owned producer and consumer are already qualified.
    """

    def __init__(self, dims, device, dtype):
        super().__init__(tuple(dims), device=device, dtype=dtype)
        if self.device.type != "cuda" or dtype not in (torch.float32, torch.float64):
            raise ValueError("Direct cuFFT requires CUDA tensors with float32 or float64 precision")
        if len(self.dims) != 3 or min(self.dims) <= 0:
            raise ValueError("Direct cuFFT requires a positive 3D grid")
        self.complex_dtype = torch.complex64 if dtype == torch.float32 else torch.complex128
        self._n = math.prod(self.dims)
        self._plans = {}
        self._owner = None
        self._stream = None
        self.calls = 0
        self._f64_aux = None
        self._driver = c.CDLL("libcuda.so.1")
        self._lib = _open_cufft()
        self._current = _bind(self._driver, "cuCtxGetCurrent", c.POINTER(_P))
        self._plan_many = _bind(
            self._lib, "cufftPlanMany", _IP, _I, _IP, _IP, _I, _I, _IP, _I, _I, _I, _I
        )
        self._bind_stream = _bind(self._lib, "cufftSetStream", _I, _P)
        self._destroy = _bind(self._lib, "cufftDestroy", _I)
        self._exec = _bind(
            self._lib, "cufftExecC2C" if dtype == torch.float32 else "cufftExecZ2Z", _I, _P, _P, _I
        )

    def _workspace(self, value):
        self._check_input(value)
        context = _P()
        self._current(c.byref(context))
        stream = torch.cuda.current_stream(value.device)
        if not context.value or torch.cuda.current_device() != value.device.index:
            raise RuntimeError("cuFFT requires the tensor's CUDA device context to be current")
        who = threading.get_ident(), context.value, value.device.index, stream.cuda_stream
        if self._owner is None:
            self._owner, self._stream = who, stream
        elif who != self._owner:
            raise RuntimeError(
                "cuFFT backend instances are bound to one thread, context and stream"
            )
        batch = math.prod(value.shape[3:])
        if not 0 < self._n * batch < (1 << 31):
            raise ValueError("cuFFT grid and batch must fit int32")
        if batch not in self._plans:
            data = torch.empty((batch, *self.dims), dtype=self.complex_dtype, device=value.device)
            h = _I()
            dims = (_I * 3)(*self.dims)
            self._plan_many(
                c.byref(h),
                3,
                dims,
                dims,
                1,
                self._n,
                dims,
                1,
                self._n,
                0x29 if self.dtype == torch.float32 else 0x69,
                batch,
            )
            try:
                self._bind_stream(
                    h, _P(stream.cuda_stream) if stream.cuda_stream else _LEGACY_STREAM
                )
            except BaseException:
                self._destroy(h)
                raise
            self._plans[batch] = h, data
        return self._plans[batch]

    def _check_input(self, value):
        if (
            not value.is_cuda
            or tuple(value.shape[:3]) != self.dims
            or (self.device.index is not None and value.device.index != self.device.index)
        ):
            raise ValueError(
                "cuFFT input must be a CUDA tensor on the configured 3D grid and device"
            )

    def _execute(self, handle, packed, inverse):
        if inverse not in (-1, 1):
            raise ValueError("cuFFT inverse flag must be -1 or 1")
        self._exec(handle, packed.data_ptr(), packed.data_ptr(), inverse)
        if inverse == 1:
            packed.div_(self._n)
        self.calls += 1

    def _do_fft(self, real, imag, inverse):
        self._check_input(imag)
        if (
            real.dtype != self.dtype
            or imag.dtype != self.dtype
            or real.shape != imag.shape
            or real.device != imag.device
        ):
            raise ValueError("cuFFT split components must have matching shapes, dtype and device")
        h, packed = self._workspace(real)
        packed.real.copy_(real.reshape(*self.dims, -1).movedim(-1, 0))
        packed.imag.copy_(imag.reshape(*self.dims, -1).movedim(-1, 0))
        self._execute(h, packed, inverse)
        return packed.movedim(0, -1).reshape(real.shape)

    def transform_complex(self, value, *, inverse=False):
        """Return a new transformed tensor without exposing the persistent FFT workspace."""
        if value.dtype not in (self.dtype, self.complex_dtype):
            raise ValueError("cuFFT input must use the configured real or complex precision")
        h, packed = self._workspace(value)
        packed.copy_(value.reshape(*self.dims, -1).movedim(-1, 0))
        self._execute(h, packed, 1 if inverse else -1)
        return packed.movedim(0, -1).reshape(value.shape).clone()

    def host_precision_backend(self):
        """Retain FP64 for bridge calculations whose established inputs live on the host."""
        if self.dtype == torch.float64:
            return self
        if self._f64_aux is None:
            self._f64_aux = FFT3D_CuFFT(self.dims, self.device, torch.float64)
        return self._f64_aux

    def close(self):
        if self._f64_aux is not None:
            self._f64_aux.close()
            self._f64_aux = None
        if not self._plans:
            return
        context = _P()
        self._current(c.byref(context))
        if (threading.get_ident(), context.value) != self._owner[:2]:
            raise RuntimeError("cuFFT plans must be closed by their owning thread and CUDA context")
        self._stream.synchronize()
        for batch in tuple(self._plans):
            self._destroy(self._plans[batch][0])
            del self._plans[batch]
        self._owner = self._stream = None
