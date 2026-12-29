"""FP64 CUDA FFT projection on Taichi-owned fields."""

import ctypes as c
import logging
import math
import os
import threading
import warnings

import taichi as ti

from tifft.Operators.Frequencies import standard_gradient_wave

_logger = logging.getLogger(__name__)
_logged_fences = set()
_log_lock = threading.Lock()

_P = c.c_void_p
_I = c.c_int
_IP = c.POINTER(_I)
_LEGACY_STREAM = _P(1)
_CUFFT_R2C = 0x2A
_CUFFT_C2R = 0x2C
_CUFFT_D2Z = 0x6A
_CUFFT_Z2D = 0x6C


def _bind(lib, name, *args):
    call = getattr(lib, name)
    call.argtypes = args
    call.restype = _I

    def checked(*values):
        code = call(*values)
        if code:
            raise RuntimeError(f"{name} failed (status {code})")

    return checked


def _open_cufft():
    override = os.environ.get("NW_TIFFT_CUFFT_LIB")
    candidates = (override,) if override else ("libcufft.so.12", "libcufft.so.11", "libcufft.so")
    for name in candidates:
        try:
            return c.CDLL(name)
        except OSError:
            pass
    raise RuntimeError("Unable to load cuFFT; set NW_TIFFT_CUFFT_LIB to its shared library")


def check_cufft_libraries():
    """Raise when either library required by the direct CUDA transforms cannot load."""
    c.CDLL("libcuda.so.1")
    _open_cufft()


def _engine_device_buffer():
    nw = getattr(ti, "nw", None)
    entry = getattr(nw, "device_buffer", None)
    if (
        entry is not None
        and getattr(nw, "supports", None)
        and nw.supports("runtime.device_buffer", arch=ti.cuda)
    ):
        return entry
    return None


def _engine_stream():
    override = os.environ.get("NW_TIFFT_CUFFT_FENCE")
    if override not in (None, "0", "1"):
        raise ValueError("NW_TIFFT_CUFFT_FENCE must be 0, 1, or unset")
    if override == "1":
        return "fenced", "forced=1"
    nw = getattr(ti, "nw", None)
    if getattr(nw, "CAPABILITIES_VERSION", 0) >= 8 and nw.supports(
        "runtime.cuda_stream", arch=ti.cuda
    ):
        if int(nw.cuda_stream()) == 0:
            return "unfenced", "forced=0" if override == "0" else "capability"
        if override is None:
            return "fenced", "stream not default"
    if override == "0":
        warnings.warn(
            "Forcing unfenced cuFFT on the legacy stream without an engine ordering "
            "guarantee. Use only for measurement.",
            RuntimeWarning,
            stacklevel=2,
        )
        return "unfenced", "forced=0"
    return "fenced", "no capability"


def _log_fence(mode, reason):
    with _log_lock:
        if (mode, reason) in _logged_fences:
            return
        _logged_fences.add((mode, reason))
    _logger.info("cuFFT fields fence_mode=%s fence_reason=%s", mode, reason)


class CudaFieldPlans:
    """The CUDA context, engine stream, cuFFT plans and Taichi field trees of one workspace.

    A subclass appends its plans to ``handles`` and its field trees to ``trees`` as soon as they
    exist, so that :meth:`close` also cleans up after a failed construction. ``dtype`` and
    ``real_width`` belong to the subclass, and so does ``_device_buffer``, the engine's address
    query. A subclass that sets it to ``None`` provides ``_sampled_pointer``.
    """

    def _open_libraries(self):
        self.thread = threading.get_ident()
        self.program = ti.lang.impl.get_runtime().prog
        self.handles = []
        self.trees = []
        self.ctx = _P()
        self.device = _I()
        self.retained = False
        self.stream = _LEGACY_STREAM
        self.fenced = True
        self.waits = 0
        self.calls = 0
        self.ready = False
        self.driver = c.CDLL("libcuda.so.1")
        self.fft = _open_cufft()
        self.current = _bind(self.driver, "cuCtxGetCurrent", c.POINTER(_P))
        self.wait = _bind(self.driver, "cuStreamSynchronize", _P)
        self.destroy = _bind(self.fft, "cufftDestroy", _I)
        self.release = _bind(self.driver, "cuDevicePrimaryCtxRelease_v2", _I)

    def _retain_context(self):
        """Hold Taichi's primary CUDA context and choose the fence mode."""
        active = _P()
        self.current(c.byref(active))
        if not active.value:
            raise RuntimeError("Taichi's CUDA context is not current")
        _bind(self.driver, "cuCtxGetDevice", _IP)(c.byref(self.device))
        _bind(self.driver, "cuDevicePrimaryCtxRetain", c.POINTER(_P), _I)(
            c.byref(self.ctx), self.device
        )
        self.retained = True
        self._check_context()
        self.fence_mode, self.fence_reason = _engine_stream()
        self.fenced = self.fence_mode == "fenced"

    def _check_context(self):
        if threading.get_ident() != self.thread or ti.lang.impl.get_runtime().prog != self.program:
            raise RuntimeError(
                "cuFFT projector must be used on its owning thread before ti.reset()"
            )
        active = _P()
        self.current(c.byref(active))
        if not active.value or active.value != self.ctx.value:
            raise RuntimeError("The owning Taichi CUDA primary context is not current")

    def _pointer(self, field, count):
        if self._device_buffer is not None:
            try:
                buf = self._device_buffer(field)
            except TypeError as exc:
                raise RuntimeError(f"Taichi FFT buffer is not contiguous: {exc}") from exc
            if not buf.contiguous:
                raise RuntimeError(
                    f"Taichi FFT buffer is not contiguous: byte strides {buf.strides}"
                )
            if buf.nbytes != count * self.real_width:
                raise RuntimeError(
                    f"Taichi FFT buffer is not contiguous: expected {count * self.real_width} bytes, got {buf.nbytes}"
                )
            if buf.context != self.ctx.value:
                raise RuntimeError("Taichi FFT buffer belongs to a different CUDA context")
            return self._aligned_pointer(buf.ptr)
        return self._sampled_pointer(field, count)

    @staticmethod
    def _aligned_pointer(ptr):
        if not ptr or ptr % 16:
            raise RuntimeError("cuFFT requires a non-null aligned Taichi allocation")
        return ptr

    def _transform(self, call, plan, source, target, *direction):
        if self.fenced:
            ti.sync()
            self.waits += 1
        call(plan, source, target, *direction)
        if self.fenced:
            self.wait(self.stream)
            self.waits += 1

    def close(self):
        if not self.retained and not self.trees:
            return
        self.ready = False
        if self.handles or self.trees:
            self._check_context()
            ti.sync()
            self.wait(self.stream)
            while self.handles:
                self.destroy(self.handles[-1])
                self.handles.pop()
            while self.trees:
                self.trees[-1].destroy()
                self.trees.pop()
        if self.retained:
            self.release(self.device)
            self.retained = False


@ti.data_oriented
class MechanicalFieldProjector(CudaFieldPlans):
    """Persistent real/packed complex arrays and plans for the strain projection."""

    def __init__(self, sd, *, scalar_phase=False, phase_flux=False, vector_green=False, dtype=None):
        if getattr(sd, "slab", None) is not None:
            # sd.dims is the slab, and transforming it alone would give wrong numbers, not an error.
            raise NotImplementedError("the serial cuFFT projection is not available on x slabs")
        self.dtype = getattr(sd, "default_fp", ti.f64) if dtype is None else dtype
        if self.dtype not in (ti.f32, ti.f64):
            raise ValueError("cuFFT field projection requires f32 or f64")
        self.real_width = 8 if self.dtype == ti.f64 else 4
        self.forward_type = _CUFFT_D2Z if self.dtype == ti.f64 else _CUFFT_R2C
        self.inverse_type = _CUFFT_Z2D if self.dtype == ti.f64 else _CUFFT_C2R
        self.sd = sd
        self.nx, self.ny, self.nz = map(int, sd.dims)
        self.nh = self.nz // 2 + 1
        if phase_flux and not scalar_phase:
            raise ValueError("Phase flux requires a scalar-input workspace")
        if scalar_phase and vector_green:
            raise ValueError("Scalar phase and vector Green need distinct workspaces")
        self.channels = 3 if phase_flux or vector_green else 1 if scalar_phase else 9
        self.scalar_phase = scalar_phase
        self.vector_green = vector_green
        self.phase_flux = phase_flux
        self.n_real = self.nx * self.ny * self.nz
        self.n_spec = self.nx * self.ny * self.nh
        if not 0 < max(self.channels * self.n_real, 2 * self.channels * self.n_spec) < (1 << 31):
            raise ValueError("cuFFT field projection requires packed buffer indices within int32")
        self._open_libraries()
        self.forward = _bind(
            self.fft, "cufftExecD2Z" if self.dtype == ti.f64 else "cufftExecR2C", _I, _P, _P
        )
        self.inverse = _bind(
            self.fft, "cufftExecZ2D" if self.dtype == ti.f64 else "cufftExecC2R", _I, _P, _P
        )
        try:
            self._retain_context()
            self._device_buffer = _engine_device_buffer()
            builder = (
                ti.FieldsBuilder() if not vector_green or self._device_buffer is None else None
            )
            if not vector_green:
                self.stress = (
                    ti.field(self.dtype) if scalar_phase else ti.Matrix.field(3, 3, self.dtype)
                )
                builder.dense(ti.ijk, sd.dims).place(self.stress)
            if self._device_buffer is None:
                self.addresses = ti.field(ti.u64)
                builder.dense(ti.ij, (2, 128)).place(self.addresses)
            if phase_flux:
                self._phase_gradient_vector = ti.Vector.field(3, self.dtype)
                builder.dense(ti.ijk, sd.dims).place(self._phase_gradient_vector)
                self._phase_grad_square = ti.field(self.dtype)
                self._phase_corr_spectrum = ti.Vector.field(2, self.dtype)
                builder.dense(ti.ijk, sd.dims).place(self._phase_grad_square)
                builder.dense(ti.ijk, (self.nx, self.ny, self.nh)).place(self._phase_corr_spectrum)
            if builder is not None:
                self.trees.append(builder.finalize())
            self.real = ti.field(self.dtype)
            self.spec = ti.field(self.dtype)
            for shape, field in (
                ((self.channels, self.nx, self.ny, self.nz), self.real),
                ((self.channels, self.nx, self.ny, self.nh, 2), self.spec),
            ):
                # An independently allocated leaf keeps the packed complex base aligned.
                builder = ti.FieldsBuilder()
                builder.dense(ti.axes(*range(len(shape))), shape).place(field)
                self.trees.append(builder.finalize())
            if self._device_buffer is None:
                self._sample_addresses()
            self.real_ptr = self._pointer(self.real, self.channels * self.n_real)
            self.spec_ptr = self._pointer(self.spec, 2 * self.channels * self.n_spec)
            if (
                self.real_ptr < self.spec_ptr + 2 * self.real_width * self.channels * self.n_spec
                and self.spec_ptr < self.real_ptr + self.real_width * self.channels * self.n_real
            ):
                raise RuntimeError("Taichi real and complex FFT buffers overlap")
            self._plan(True)
            self._plan(False)
            if phase_flux:
                self._plan(True, channels=1)
                self._plan(False, channels=1)
            self.ready = True
            _log_fence(self.fence_mode, self.fence_reason)
        except BaseException:
            self.close()
            raise

    @ti.kernel
    def _sample_addresses(self):
        for k in range(128):
            rr = ti.cast(k, ti.i64) * (self.channels * self.n_real - 1) // 127
            cc = ti.cast(k, ti.i64) * (2 * self.channels * self.n_spec - 1) // 127
            x, y = self.ny, self.nz
            self.addresses[0, k] = ti.get_addr(
                self.real,
                (
                    ti.cast(rr // self.n_real, ti.i32),
                    ti.cast(rr // (x * y) % self.nx, ti.i32),
                    ti.cast(rr // y % x, ti.i32),
                    ti.cast(rr % y, ti.i32),
                ),
            )
            self.addresses[1, k] = ti.get_addr(
                self.spec,
                (
                    ti.cast(cc // (2 * self.n_spec), ti.i32),
                    ti.cast(cc // (2 * x * self.nh) % self.nx, ti.i32),
                    ti.cast(cc // (2 * self.nh) % x, ti.i32),
                    ti.cast(cc // 2 % self.nh, ti.i32),
                    ti.cast(cc % 2, ti.i32),
                ),
            )

    def _sampled_pointer(self, field, count):
        addresses = self.addresses.to_numpy()[int(field is self.spec)]
        ptr = self._aligned_pointer(int(addresses[0]))
        if any(
            int(addr) != ptr + self.real_width * (i * (count - 1) // 127)
            for i, addr in enumerate(addresses)
        ):
            raise RuntimeError("The Taichi FFT buffer is not dense in declared component order")
        get_attr = _bind(self.driver, "cuPointerGetAttribute", _P, _I, c.c_uint64)
        base, extent, device, memory_type = c.c_uint64(), c.c_size_t(), _I(), c.c_uint()
        owner = _P()
        for attr, val in ((11, base), (12, extent), (9, device), (2, memory_type), (1, owner)):
            get_attr(c.byref(val), attr, ptr)
        if (
            (owner.value and owner.value != self.ctx.value)
            or device.value != self.device.value
            or memory_type.value != 2
            or not base.value <= ptr < ptr + self.real_width * count <= base.value + extent.value
        ):
            raise RuntimeError("Unexpected Taichi CUDA allocation for cuFFT")
        return ptr

    def _plan(self, forward, *, channels=None):
        channels = self.channels if channels is None else channels
        handle = _I()
        dims = (_I * 3)(self.nx, self.ny, self.nz)
        packed = (_I * 3)(self.nx, self.ny, self.nh)
        plan = _bind(self.fft, "cufftPlanMany", _IP, _I, _IP, _IP, _I, _I, _IP, _I, _I, _I, _I)
        if forward:
            plan(
                c.byref(handle),
                3,
                dims,
                dims,
                1,
                self.n_real,
                packed,
                1,
                self.n_spec,
                self.forward_type,
                channels,
            )
        else:
            plan(
                c.byref(handle),
                3,
                dims,
                packed,
                1,
                self.n_spec,
                dims,
                1,
                self.n_real,
                self.inverse_type,
                channels,
            )
        self.handles.append(handle)
        _bind(self.fft, "cufftSetStream", _I, _P)(handle, self.stream)

    @ti.kernel
    def _pack(self, vector: ti.template()):
        for x, y, z in vector:
            a = vector[x, y, z]
            for i, j in ti.static(ti.ndrange(3, 3)):
                self.real[3 * i + j, x, y, z] = a[i, j]

    @ti.kernel
    def _green(self, use_reference: ti.template(), reference: ti.template()):
        for x, y, z in ti.ndrange(self.nx, self.ny, self.nh):
            r = ti.Matrix.zero(self.dtype, 3, 3)
            q = ti.Matrix.zero(self.dtype, 3, 3)
            for i, j in ti.static(ti.ndrange(3, 3)):
                r[i, j] = self.spec[3 * i + j, x, y, z, 0]
                q[i, j] = self.spec[3 * i + j, x, y, z, 1]
            if ti.static(use_reference):
                r, q = reference._gamma_mode(ti.Vector([x, y, z]), r, q)
            else:
                xi = self.sd.Xis[x, y, z]
                if ti.static(self.sd.xi_flag):
                    r, q = self.sd.GOps.apply_green(xi, self.sd.vec3(0.0), r, q)
                else:
                    r, q = self.sd.GOps.apply_green(xi, self.sd.Xis_imag[x, y, z], r, q)
            for i, j in ti.static(ti.ndrange(3, 3)):
                self.spec[3 * i + j, x, y, z, 0] = r[i, j]
                self.spec[3 * i + j, x, y, z, 1] = q[i, j]

    @ti.kernel
    def _unpack(self, out: ti.template(), scale: ti.f64):
        for x, y, z in out:
            a = ti.Matrix.zero(self.dtype, 3, 3)
            for i, j in ti.static(ti.ndrange(3, 3)):
                a[i, j] = scale * self.real[3 * i + j, x, y, z]
            out[x, y, z] = a

    @ti.kernel
    def stress_norm_squared(self) -> ti.f64:
        total = 0.0
        for I in ti.grouped(self.stress):
            total += self.stress[I].norm_sqr()
        return total

    def apply(self, out, *, sign=1.0):
        self._apply(out, self.stress, None, sign)

    def apply_green_field(self, out, vector):
        """Apply the residual Green projection directly to field input."""
        self._apply(out, vector, None, 1.0)

    def local_probe_workspace(self):
        """One lazily allocated local tangent input, owned by the projector."""
        if self.scalar_phase or self.vector_green or not self.ready:
            raise RuntimeError("Tangent probe requires an open mechanical FFT workspace")
        if getattr(self, "_mechanical_probe", None) is None:
            probe = ti.Matrix.field(3, 3, self.dtype)
            builder = ti.FieldsBuilder()
            builder.dense(ti.ijk, self.sd.dims).place(probe)
            self.trees.append(builder.finalize())
            self._mechanical_probe = probe
        return self._mechanical_probe

    def apply_reference(self, out, vector, reference):
        """Apply a pinned reference Green operator using the same FFT workspace."""
        if reference.sd is not self.sd or not reference.ready:
            raise ValueError(
                "cuFFT reference Green expects an assembled reference for this lattice"
            )
        self._apply(out, vector, reference, 1.0)

    def apply_compatible(self, out, vector, symbol):
        """Apply the variational compatible-strain symbol with field-owned FFTs."""
        if symbol.sd is not self.sd:
            raise ValueError("cuFFT compatible projector expects the symbol for this lattice")
        self._apply(out, vector, symbol, 1.0, compatible=True)

    def _apply(self, out, vector, reference, sign, *, compatible=False):
        if not self.ready:
            raise RuntimeError("cuFFT projector is closed")
        self._check_context()
        for f in (out, vector):
            if (tuple(f.shape), f.n, f.m, f.dtype) != (tuple(self.sd.dims), 3, 3, self.dtype):
                raise ValueError(
                    "cuFFT projector expects matching 3x3 fields at its configured precision"
                )
        self._pack(vector)
        self._transform(self.forward, self.handles[0], self.real_ptr, self.spec_ptr)
        if compatible:
            reference._project_packed_fourier(self.spec, self.nx, self.ny, self.nh)
        else:
            self._green(reference is not None, reference)
        self._transform(self.inverse, self.handles[1], self.spec_ptr, self.real_ptr)
        self._unpack(out, sign / self.n_real)
        self.calls += 1

    @ti.kernel
    def _pack_scalar(self, vector: ti.template()):
        for x, y, z in vector:
            self.real[0, x, y, z] = vector[x, y, z]

    @ti.kernel
    def _phase_lap(self):
        for x, y, z in ti.ndrange(self.nx, self.ny, self.nh):
            r, i = self.sd.GOps.phase_frequency(x, y, z)
            factor = r.norm_sqr() + i.norm_sqr()
            self.spec[0, x, y, z, 0] *= factor
            self.spec[0, x, y, z, 1] *= factor

    @ti.kernel
    def _phase_inverse_symbol(
        self,
        mass: ti.f64,
        gradient: ti.f64,
        floor: ti.f64,
        legacy_q: ti.template(),
    ):
        for x, y, z in ti.ndrange(self.nx, self.ny, self.nh):
            q2 = ti.cast(0.0, ti.f64)
            if ti.static(legacy_q):
                q2 = self.sd.Xis_imag[x, y, z][3]
            else:
                qr, qi = self.sd.GOps.phase_frequency(x, y, z)
                q2 = qr.norm_sqr() + qi.norm_sqr()
            divisor = ti.max(mass + gradient * q2, floor)
            self.spec[0, x, y, z, 0] /= divisor
            self.spec[0, x, y, z, 1] /= divisor

    @ti.kernel
    def _unpack_scalar(self, scale: ti.f64):
        for x, y, z in self.stress:
            self.stress[x, y, z] = scale * self.real[0, x, y, z]

    def phase_laplacian(self, vector):
        """Return the positive phase Laplacian in a persistent Taichi scalar field."""
        return self._phase_scalar_action(vector, self._phase_lap)

    def phase_inverse(self, vector, mass, gradient, floor, *, legacy_q):
        """Apply a scalar spectral preconditioner without tensor staging."""
        return self._phase_scalar_action(
            vector, lambda: self._phase_inverse_symbol(mass, gradient, floor, legacy_q)
        )

    def _phase_scalar_action(self, vector, multiplier):
        if not self.scalar_phase or not self.ready:
            raise RuntimeError("Scalar phase operator requires an open cuFFT workspace")
        self._check_context()
        if tuple(vector.shape) != tuple(self.sd.dims) or vector.dtype != self.dtype:
            raise ValueError("Phase cuFFT expects a scalar field matching its grid and precision")
        self._pack_scalar(vector)
        self._transform(self.forward, self.handles[-2], self.real_ptr, self.spec_ptr)
        multiplier()
        self._transform(self.inverse, self.handles[-1], self.spec_ptr, self.real_ptr)
        self._unpack_scalar(1.0 / self.n_real)
        self.calls += 1
        return self.stress

    @ti.kernel
    def _phase_gradient_spectrum(self):
        for x, y, z in ti.ndrange(self.nx, self.ny, self.nh):
            q_re, q_im = self.sd.GOps.phase_gradient_frequency(x, y, z)
            r = self.spec[0, x, y, z, 0]
            i = self.spec[0, x, y, z, 1]
            for a in ti.static(range(3)):
                self.spec[a, x, y, z, 0] = r * q_re[a] - i * q_im[a]
                self.spec[a, x, y, z, 1] = r * q_im[a] + i * q_re[a]

    @ti.kernel
    def _standard_gradient_spectrum(self, sx: ti.f64, sy: ti.f64, sz: ti.f64, plane: ti.template()):
        for x, y, z in ti.ndrange(self.nx, self.ny, self.nh):
            q = standard_gradient_wave(x, y, z, self.nx, self.ny, self.nz, sx, sy, sz, plane)
            r, i = self.spec[0, x, y, z, 0], self.spec[0, x, y, z, 1]
            for a in ti.static(range(3)):
                self.spec[a, x, y, z, 0] = -i * q[a]
                self.spec[a, x, y, z, 1] = r * q[a]

    @ti.kernel
    def _phase_weight_flux(self, coefficient: ti.template(), scale: ti.f64):
        for I in ti.grouped(coefficient):
            for a in ti.static(range(3)):
                self.real[a, I[0], I[1], I[2]] *= coefficient[I] * scale

    @ti.kernel
    def _phase_divergence_spectrum(self):
        for x, y, z in ti.ndrange(self.nx, self.ny, self.nh):
            q_re, q_im = self.sd.GOps.phase_divergence_frequency(x, y, z)
            r, i = ti.cast(0.0, ti.f64), ti.cast(0.0, ti.f64)
            for a in ti.static(range(3)):
                fr, fi = self.spec[a, x, y, z, 0], self.spec[a, x, y, z, 1]
                r += fr * q_re[a] - fi * q_im[a]
                i += fr * q_im[a] + fi * q_re[a]
            self.spec[0, x, y, z, 0] = r
            self.spec[0, x, y, z, 1] = i

    @ti.kernel
    def _unpack_phase_gradient(self, scale: ti.f64):
        for x, y, z in self._phase_gradient_vector:
            self._phase_gradient_vector[x, y, z] = ti.Vector(
                [
                    scale * self.real[0, x, y, z],
                    scale * self.real[1, x, y, z],
                    scale * self.real[2, x, y, z],
                ]
            )

    def phase_gradient(self, vector):
        """Return the physical Fourier gradient in a persistent vector field."""
        if vector.dtype != self.dtype:
            raise ValueError("Phase cuFFT expects a field matching its workspace precision")
        return self._gradient_action(vector, self._phase_gradient_spectrum)

    def standard_phase_gradient(self, vector, spacing, *, nyquist_plane):
        """Diagnostic/closure Fourier gradient, preserving the FP64 host reference symbol."""
        if self.dtype != ti.f64 or vector.dtype not in (ti.f32, ti.f64):
            raise ValueError("Standard phase gradient requires a floating field and FP64 FFT")
        scales = tuple(math.tau / (n * h) for n, h in zip(self.sd.dims, spacing, strict=True))
        return self._gradient_action(
            vector, lambda: self._standard_gradient_spectrum(*scales, nyquist_plane)
        )

    def _gradient_action(self, vector, multiplier):
        if not self.phase_flux or not self.ready:
            raise RuntimeError("Phase gradient requires an open flux workspace")
        self._check_context()
        if tuple(vector.shape) != tuple(self.sd.dims):
            raise ValueError("Phase cuFFT expects a scalar field matching its grid")
        self._pack_scalar(vector)
        self._transform(self.forward, self.handles[2], self.real_ptr, self.spec_ptr)
        multiplier()
        self._transform(self.inverse, self.handles[1], self.spec_ptr, self.real_ptr)
        self._unpack_phase_gradient(1.0 / self.n_real)
        self.calls += 1
        return self._phase_gradient_vector

    def phase_gradient_form(self, vector, coefficient):
        """Return D* diag(coefficient) D vector in a persistent scalar field."""
        if not self.phase_flux or not self.ready:
            raise RuntimeError("Phase gradient form requires an open flux workspace")
        self._check_context()
        if tuple(vector.shape) != tuple(self.sd.dims) or vector.dtype != self.dtype:
            raise ValueError("Phase cuFFT expects a scalar field matching its grid and precision")
        if tuple(coefficient.shape) != tuple(self.sd.dims) or coefficient.dtype not in (
            self.dtype,
            ti.f64,
        ):
            raise ValueError("Phase cuFFT expects a floating-point coefficient on its grid")
        self._pack_scalar(vector)
        self._transform(self.forward, self.handles[2], self.real_ptr, self.spec_ptr)
        self._phase_gradient_spectrum()
        self._transform(self.inverse, self.handles[1], self.spec_ptr, self.real_ptr)
        self._phase_weight_flux(coefficient, 1.0 / self.n_real)
        self._transform(self.forward, self.handles[0], self.real_ptr, self.spec_ptr)
        self._phase_divergence_spectrum()
        self._transform(self.inverse, self.handles[3], self.spec_ptr, self.real_ptr)
        self._unpack_scalar(1.0 / self.n_real)
        self.calls += 1
        return self.stress

    @ti.kernel
    def _square_phase_gradient(self, scale: ti.f64):
        for x, y, z in self._phase_grad_square:
            total = ti.cast(0.0, ti.f64)
            for a in ti.static(range(3)):
                v = scale * self.real[a, x, y, z]
                total += v * v
            self._phase_grad_square[x, y, z] = total

    @ti.kernel
    def _save_phase_coefficient_spectrum(self):
        for x, y, z in self._phase_corr_spectrum:
            self._phase_corr_spectrum[x, y, z] = ti.Vector(
                [self.spec[0, x, y, z, 0], self.spec[0, x, y, z, 1]]
            )

    @ti.kernel
    def _correlate_phase_spectra(self):
        for x, y, z in self._phase_corr_spectrum:
            k = self._phase_corr_spectrum[x, y, z]
            wr, wi = self.spec[0, x, y, z, 0], self.spec[0, x, y, z, 1]
            self.spec[0, x, y, z, 0] = k[0] * wr + k[1] * wi
            self.spec[0, x, y, z, 1] = k[1] * wr - k[0] * wi

    def phase_gradient_diagonal(self, delta, coefficient):
        """Sum the three circular correlations using one scalar weight field."""
        if not self.phase_flux or not self.ready:
            raise RuntimeError("Phase gradient diagonal requires an open flux workspace")
        self._check_context()
        if tuple(delta.shape) != tuple(self.sd.dims) or delta.dtype != self.dtype:
            raise ValueError("Phase cuFFT expects a scalar field matching its grid and precision")
        if tuple(coefficient.shape) != tuple(self.sd.dims) or coefficient.dtype not in (
            self.dtype,
            ti.f64,
        ):
            raise ValueError("Phase cuFFT expects a floating-point coefficient on its grid")

        def forward_one(field):
            self._pack_scalar(field)
            self._transform(self.forward, self.handles[2], self.real_ptr, self.spec_ptr)

        forward_one(delta)
        self._phase_gradient_spectrum()
        self._transform(self.inverse, self.handles[1], self.spec_ptr, self.real_ptr)
        self._square_phase_gradient(1.0 / self.n_real)
        forward_one(coefficient)
        self._save_phase_coefficient_spectrum()
        forward_one(self._phase_grad_square)
        self._correlate_phase_spectra()
        self._transform(self.inverse, self.handles[3], self.spec_ptr, self.real_ptr)
        self._unpack_scalar(1.0 / self.n_real)
        self.calls += 1
        return self.stress

    @ti.kernel
    def _pack_vector(self, source: ti.template()):
        for x, y, z in source:
            for a in ti.static(range(3)):
                self.real[a, x, y, z] = source[x, y, z][a]

    @ti.kernel
    def _apply_inverse_green(self, real: ti.template(), imag: ti.template()):
        for x, y, z in ti.ndrange(self.nx, self.ny, self.nh):
            u, v = ti.Vector.zero(self.dtype, 3), ti.Vector.zero(self.dtype, 3)
            for a in ti.static(range(3)):
                u[a] = self.spec[a, x, y, z, 0]
                v[a] = self.spec[a, x, y, z, 1]
            gr, gi = real[x, y, z], imag[x, y, z]
            wr, wi = gr @ u - gi @ v, gr @ v + gi @ u
            for a in ti.static(range(3)):
                self.spec[a, x, y, z, 0] = wr[a]
                self.spec[a, x, y, z, 1] = wi[a]

    @ti.kernel
    def _unpack_vector(self, output: ti.template(), scale: ti.f64):
        for x, y, z in output:
            v = ti.Vector.zero(self.dtype, 3)
            for a in ti.static(range(3)):
                v[a] = scale * self.real[a, x, y, z]
            output[x, y, z] = v

    def apply_vector_green(self, out, source, symbol_real, symbol_imag):
        if not self.ready or not self.vector_green:
            raise RuntimeError("Displacement Green requires an open vector cuFFT workspace")
        self._check_context()
        for field in (out, source):
            if (
                tuple(field.shape) != tuple(self.sd.dims)
                or field.n != 3
                or field.dtype != self.dtype
            ):
                raise ValueError(
                    "Displacement cuFFT expects 3-vector fields matching its grid and precision"
                )
        self._pack_vector(source)
        self._transform(self.forward, self.handles[0], self.real_ptr, self.spec_ptr)
        self._apply_inverse_green(symbol_real, symbol_imag)
        self._transform(self.inverse, self.handles[1], self.spec_ptr, self.real_ptr)
        self._unpack_vector(out, 1.0 / self.n_real)
        self.calls += 1
