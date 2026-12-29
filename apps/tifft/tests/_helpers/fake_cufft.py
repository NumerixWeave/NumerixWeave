"""A cuFFT stand-in for tests without a GPU: it runs each plan in NumPy from the plan's own
arguments, on Taichi CPU fields.

It finds wrong strides, distances, batches, buffers and signs, plans run without a work area, and
code that relies on the input of a complex-to-real transform. It says nothing about the real
library, CUDA pointers or the order of work on a stream.
"""

import ctypes
from types import SimpleNamespace

import numpy as np

CONTEXT = 7
WORK_BYTES_PER_BATCH = 48

_REAL_TO_COMPLEX = (0x2A, 0x6A)
_COMPLEX_TO_REAL = (0x2C, 0x6C)


class FakeCufft:
    """Stands in for libcufft, libcuda and the engine's address query.

    ``events`` lists plan destructions and the release of the context. ``fail_plan`` makes the
    plan with that number (from 1) fail.
    """

    def __init__(self, fail_plan=None):
        self.buffers = {}
        self.plans = {}
        self.executed = []
        self.events = []
        self.retained = 0
        self.fail_plan = fail_plan
        self._made = 0

    def install(self, setter=setattr):
        """Replace the library access of the cuFFT modules; ``setter`` can be a monkeypatch's."""
        from tifft.Math import cufft_fields, cufft_slabs

        library = SimpleNamespace(
            byref=ctypes.byref, POINTER=ctypes.POINTER, CDLL=lambda name: object()
        )
        setter(cufft_fields, "c", library)
        setter(cufft_fields, "_open_cufft", object)
        setter(cufft_fields, "_engine_stream", lambda: ("unfenced", "stand-in"))
        setter(cufft_slabs, "_require_cuda_buffers", lambda: self.device_buffer)
        for module in (cufft_fields, cufft_slabs):
            setter(module, "_bind", self.bind)
        return self

    def device_buffer(self, storage):
        """The engine's record of a field or an ndarray, with an invented address."""
        ptr = next((p for p, held in self.buffers.items() if held is storage), None)
        if ptr is None:
            ptr = 4096 * (len(self.buffers) + 1)
            self.buffers[ptr] = storage
        values = storage.to_numpy()
        return SimpleNamespace(
            ptr=ptr, contiguous=True, strides=values.strides, nbytes=values.nbytes, context=CONTEXT
        )

    def bind(self, _library, name, *_types):
        if name.startswith("cufftExec"):
            return self._execute
        return getattr(self, f"_{name}")

    # -- driver ---------------------------------------------------------------------------------

    def _cuCtxGetCurrent(self, out):
        out._obj.value = CONTEXT

    def _cuCtxGetDevice(self, out):
        out._obj.value = 0

    def _cuDevicePrimaryCtxRetain(self, out, _device):
        out._obj.value = CONTEXT
        self.retained += 1

    def _cuDevicePrimaryCtxRelease_v2(self, _device):
        self.retained -= 1
        self.events.append("release")

    def _cuStreamSynchronize(self, _stream):
        pass

    # -- plans ----------------------------------------------------------------------------------

    def _cufftCreate(self, out):
        self._made += 1
        out._obj.value = self._made
        self.plans[self._made] = SimpleNamespace(auto=True, stream=False, work=None)

    def _cufftSetAutoAllocation(self, handle, on):
        self.plans[handle.value].auto = bool(on)

    def _cufftMakePlanMany(
        self, handle, rank, n, inembed, istride, idist, onembed, ostride, odist, kind, batch, size
    ):
        if handle.value == self.fail_plan:
            raise RuntimeError("cufftMakePlanMany failed (status 2)")
        assert (istride, ostride) == (1, 1)
        plan = self.plans[handle.value]
        plan.dims, plan.source, plan.target = (tuple(v[:rank]) for v in (n, inembed, onembed))
        plan.idist, plan.odist, plan.kind, plan.batch = idist, odist, kind, batch
        size._obj.value = plan.size = WORK_BYTES_PER_BATCH * batch

    def _cufftSetStream(self, handle, _stream):
        self.plans[handle.value].stream = True

    def _cufftSetWorkArea(self, handle, pointer):
        self.plans[handle.value].work = pointer

    def _cufftDestroy(self, handle):
        del self.plans[handle.value]
        self.events.append("destroy")

    def _execute(self, handle, source, target, sign=None):
        plan = self.plans[handle.value]
        assert plan.stream and not plan.auto
        assert self.buffers[plan.work].to_numpy().nbytes >= plan.size
        assert plan.work not in (source, target)
        self.executed.append((handle.value, sign))
        values = self.buffers[source].to_numpy().reshape(-1)
        complex_type = np.complex64 if values.dtype == np.float32 else np.complex128
        if plan.kind not in _REAL_TO_COMPLEX:
            values = values.view(complex_type)
        out = values if source == target else self.buffers[target].to_numpy().reshape(-1)
        if source != target and plan.kind not in _COMPLEX_TO_REAL:
            out = out.view(complex_type)
        count = np.prod(plan.dims)
        for b in range(plan.batch):
            start = b * plan.idist
            block = values[start : start + np.prod(plan.source)].reshape(plan.source)
            if plan.kind in _REAL_TO_COMPLEX:
                result = np.fft.rfftn(block)
            elif plan.kind in _COMPLEX_TO_REAL:
                axes = tuple(range(len(plan.dims)))
                result = np.fft.irfftn(block, s=plan.dims, axes=axes) * count
                block[...] = complex(np.nan, np.nan)  # the library overwrites this input
            else:
                result = np.fft.fftn(block) if sign == -1 else np.fft.ifftn(block) * count
            assert result.shape == plan.target
            start = b * plan.odist
            out[start : start + np.prod(plan.target)] = result.reshape(-1)
        for pointer, flat in ((source, values), (target, out)):
            storage = self.buffers[pointer]
            real = np.float32 if complex_type is np.complex64 else np.float64
            storage.from_numpy(flat.view(real).reshape(storage.shape))
