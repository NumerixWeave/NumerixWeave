"""The spectral phase-field operators on x slabs.

The counterpart of the phase actions of :class:`tifft.Math.cufft_fields.MechanicalFieldProjector`
for a grid shared by several ranks, with the phase symbol ``D(q)`` of the run's ``GOps``: the
Laplacian ``F^-1[|D|^2 F]``, its shifted inverse, the gradient ``D x``, the variable-coefficient form
``D* diag(k) D x`` and the diagonal of that form.

Every phase symbol gives a real field, also behind cuFFT, which takes only the spectrum of one: the
Nyquist wavenumber of an even axis is pinned to zero for the phase symbols under each Nyquist rule,
so ``D(-q)`` is the conjugate of ``D(q)`` on the self-paired planes too.
"""

# No `from __future__ import annotations`: Taichi reads kernel annotations at runtime.

import math

import numpy as np
import taichi as ti

from tifft.Math.slab_green import check_slab_transform
from tifft.Operators.Frequencies import standard_gradient_wave

__all__ = ["SlabPhaseOperator"]


@ti.data_oriented
class SlabPhaseOperator:
    """Applies the phase operators to scalar fields of one slab.

    Every action is a collective and returns a field of this object, which the next action of the
    same kind overwrites. The gradient field and the spectrum that the diagonal needs are allocated
    at their first use.

    Args:
        sd: a ``SimData`` built with ``slab``.
        fft: a :class:`tifft.Math.distributed_fft.DistributedFFT` with three or more channels on
            Taichi fields. It stays the caller's: the mechanical projection can share it.

    Raises:
        ValueError: ``fft`` does not fit ``sd``.
    """

    def __init__(self, sd, fft):
        check_slab_transform(
            fft, sd.slab.geometry, np.float32 if sd.default_fp == ti.f32 else np.float64
        )
        self.sd = sd
        self.fft = fft
        self.dtype = sd.default_fp
        self.nx, self.ny, self.nz = map(int, sd.global_dims)
        self.calls = 0
        self._trees = []
        self.result = self._place(ti.field(self.dtype), sd.dims)
        self._gradient = None
        self._coefficient_spectrum = None

    def _place(self, field, shape):
        builder = ti.FieldsBuilder()
        builder.dense(ti.ijk, shape).place(field)
        self._trees.append(builder.finalize())
        return field

    def _open_gradient(self):
        if self._gradient is None:
            self._gradient = self.sd.slab.build(
                "the phase gradient field",
                lambda: self._place(ti.Vector.field(3, self.dtype), self.sd.dims),
            )
        return self._gradient

    def _open_coefficient_spectrum(self):
        if self._coefficient_spectrum is None:
            self._coefficient_spectrum = self.sd.slab.build(
                "the spectrum of the phase coefficient",
                lambda: self._place(ti.Vector.field(2, self.dtype), self.sd.slab.spectral_dims),
            )
        return self._coefficient_spectrum

    def _check(self, field, *dtypes):
        # Called inside the action: a rank that raised before it would leave the others waiting.
        if (
            not isinstance(field, ti.ScalarField)
            or tuple(field.shape) != tuple(self.sd.dims)
            or field.dtype not in dtypes
        ):
            raise ValueError(
                "the slab phase operator expects scalar fields of the slab's extents "
                f"{tuple(self.sd.dims)} and precision"
            )

    # -- kernels --------------------------------------------------------------------------------

    @ti.kernel
    def _pack(self, real: ti.template(), source: ti.template()):
        for x, y, z in source:
            real[0, x, y, z] = source[x, y, z]

    @ti.kernel
    def _unpack(self, out: ti.template(), real: ti.template(), scale: ti.f64):
        for x, y, z in out:
            out[x, y, z] = scale * real[0, x, y, z]

    @ti.kernel
    def _unpack_gradient(self, out: ti.template(), real: ti.template(), scale: ti.f64):
        for x, y, z in out:
            value = ti.Vector.zero(self.dtype, 3)
            for i in ti.static(range(3)):
                value[i] = scale * real[i, x, y, z]
            out[x, y, z] = value

    @ti.kernel
    def _laplacian_spectrum(self, spec: ti.template()):
        for a, b, c in self.sd.Xis:
            x, y, z = self.sd.spectral_modes.mode(a, b, c)
            re, im = self.sd.GOps.phase_frequency(x, y, z)
            factor = re.norm_sqr() + im.norm_sqr()
            spec[0, a, b, c, 0] *= factor
            spec[0, a, b, c, 1] *= factor

    @ti.kernel
    def _inverse_spectrum(
        self,
        spec: ti.template(),
        mass: ti.f64,
        gradient: ti.f64,
        floor: ti.f64,
        mechanical_q: ti.template(),
    ):
        for a, b, c in self.sd.Xis:
            q2 = ti.f64(0.0)
            if ti.static(mechanical_q):
                q2 = self.sd.Xis_imag[a, b, c][3]
            else:
                x, y, z = self.sd.spectral_modes.mode(a, b, c)
                re, im = self.sd.GOps.phase_frequency(x, y, z)
                q2 = re.norm_sqr() + im.norm_sqr()
            divisor = ti.max(mass + gradient * q2, floor)
            spec[0, a, b, c, 0] /= divisor
            spec[0, a, b, c, 1] /= divisor

    @ti.kernel
    def _gradient_spectrum(self, spec: ti.template()):
        for a, b, c in self.sd.Xis:
            x, y, z = self.sd.spectral_modes.mode(a, b, c)
            q_re, q_im = self.sd.GOps.phase_gradient_frequency(x, y, z)
            re, im = spec[0, a, b, c, 0], spec[0, a, b, c, 1]
            for i in ti.static(range(3)):
                spec[i, a, b, c, 0] = re * q_re[i] - im * q_im[i]
                spec[i, a, b, c, 1] = re * q_im[i] + im * q_re[i]

    @ti.kernel
    def _standard_gradient_spectrum(
        self, spec: ti.template(), sx: ti.f64, sy: ti.f64, sz: ti.f64, plane: ti.template()
    ):
        for a, b, c in self.sd.Xis:
            x, y, z = self.sd.spectral_modes.mode(a, b, c)
            q = standard_gradient_wave(x, y, z, self.nx, self.ny, self.nz, sx, sy, sz, plane)
            re, im = spec[0, a, b, c, 0], spec[0, a, b, c, 1]
            for i in ti.static(range(3)):
                spec[i, a, b, c, 0] = -im * q[i]
                spec[i, a, b, c, 1] = re * q[i]

    @ti.kernel
    def _divergence_spectrum(self, spec: ti.template()):
        for a, b, c in self.sd.Xis:
            x, y, z = self.sd.spectral_modes.mode(a, b, c)
            q_re, q_im = self.sd.GOps.phase_divergence_frequency(x, y, z)
            re, im = ti.f64(0.0), ti.f64(0.0)
            for i in ti.static(range(3)):
                fr, fi = spec[i, a, b, c, 0], spec[i, a, b, c, 1]
                re += fr * q_re[i] - fi * q_im[i]
                im += fr * q_im[i] + fi * q_re[i]
            spec[0, a, b, c, 0] = re
            spec[0, a, b, c, 1] = im

    @ti.kernel
    def _weigh_flux(self, real: ti.template(), coefficient: ti.template(), scale: ti.f64):
        for x, y, z in coefficient:
            weight = coefficient[x, y, z] * scale
            for i in ti.static(range(3)):
                real[i, x, y, z] *= weight

    @ti.kernel
    def _square_gradient(self, real: ti.template(), scale: ti.f64):
        """Channel 0 becomes ``sum_i (scale real_i)^2``."""
        for x, y, z in self.result:
            total = ti.f64(0.0)
            for i in ti.static(range(3)):
                value = scale * real[i, x, y, z]
                total += value * value
            real[0, x, y, z] = total

    @ti.kernel
    def _save_spectrum(self, out: ti.template(), spec: ti.template()):
        for a, b, c in out:
            out[a, b, c] = ti.Vector([spec[0, a, b, c, 0], spec[0, a, b, c, 1]])

    @ti.kernel
    def _correlate(self, spec: ti.template(), coefficient: ti.template()):
        for a, b, c in coefficient:
            k = coefficient[a, b, c]
            wr, wi = spec[0, a, b, c, 0], spec[0, a, b, c, 1]
            spec[0, a, b, c, 0] = k[0] * wr + k[1] * wi
            spec[0, a, b, c, 1] = k[1] * wr - k[0] * wi

    # -- actions --------------------------------------------------------------------------------

    def _scalar_action(self, vector, multiply):
        fft = self.fft
        with fft.action():
            self._check(vector, self.dtype)
            self._pack(fft.real, vector)
            fft.forward(1)
            multiply(fft.spectrum)
            fft.inverse(1)
        self._unpack(self.result, fft.real, fft.inverse_scale)
        self.calls += 1
        return self.result

    def phase_laplacian(self, vector):
        """``F^-1[|D|^2 F[vector]]``, the positive Laplacian."""
        return self._scalar_action(vector, self._laplacian_spectrum)

    def phase_inverse(self, vector, mass, gradient, floor, *, legacy_q):
        """``F^-1[F[vector] / max(mass + gradient |q|^2, floor)]``.

        ``mass`` and ``gradient`` are means over the whole grid. ``legacy_q`` takes ``|q|^2`` from
        the mechanical symbol of the state instead of the phase symbol.
        """
        return self._scalar_action(
            vector, lambda spec: self._inverse_spectrum(spec, mass, gradient, floor, legacy_q)
        )

    def _gradient_action(self, vector, multiply, *dtypes):
        out = self._open_gradient()
        fft = self.fft
        with fft.action():
            self._check(vector, *dtypes)
            self._pack(fft.real, vector)
            fft.forward(1)
            multiply(fft.spectrum)
            fft.inverse(3)
        self._unpack_gradient(out, fft.real, fft.inverse_scale)
        self.calls += 1
        return out

    def phase_gradient(self, vector):
        """``D vector`` with the phase symbol of the run, as a vector field."""
        return self._gradient_action(vector, self._gradient_spectrum, self.dtype)

    def standard_phase_gradient(self, vector, spacing, *, nyquist_plane):
        """The Fourier gradient ``i q`` whatever the phase scheme of the run is; f64 only."""
        if self.dtype != ti.f64:
            raise ValueError("the standard phase gradient on x slabs needs f64 state")
        scales = tuple(
            math.tau / (n * h) for n, h in zip((self.nx, self.ny, self.nz), spacing, strict=True)
        )
        return self._gradient_action(
            vector,
            lambda spec: self._standard_gradient_spectrum(spec, *scales, nyquist_plane),
            ti.f32,
            ti.f64,
        )

    def phase_gradient_form(self, vector, coefficient):
        """``D* diag(coefficient) D vector``."""
        fft = self.fft
        with fft.action():
            self._check(vector, self.dtype)
            self._check(coefficient, self.dtype, ti.f64)
            self._pack(fft.real, vector)
            fft.forward(1)
            self._gradient_spectrum(fft.spectrum)
            fft.inverse(3)
            self._weigh_flux(fft.real, coefficient, fft.inverse_scale)
            fft.forward(3)
            self._divergence_spectrum(fft.spectrum)
            fft.inverse(1)
        self._unpack(self.result, fft.real, fft.inverse_scale)
        self.calls += 1
        return self.result

    def phase_gradient_diagonal(self, delta, coefficient):
        """The diagonal of :meth:`phase_gradient_form`: the circular correlation of
        ``coefficient`` with ``|D delta|^2``.

        ``delta`` is one at the voxel ``(0, 0, 0)`` of the whole grid and zero elsewhere, so only
        the rank that owns this voxel holds a nonzero entry.
        """
        saved = self._open_coefficient_spectrum()
        fft = self.fft
        with fft.action():
            self._check(delta, self.dtype)
            self._check(coefficient, self.dtype, ti.f64)
            self._pack(fft.real, coefficient)
            fft.forward(1)
            self._save_spectrum(saved, fft.spectrum)
            self._pack(fft.real, delta)
            fft.forward(1)
            self._gradient_spectrum(fft.spectrum)
            fft.inverse(3)
            self._square_gradient(fft.real, fft.inverse_scale)
            fft.forward(1)
            self._correlate(fft.spectrum, saved)
            fft.inverse(1)
        self._unpack(self.result, fft.real, fft.inverse_scale)
        self.calls += 1
        return self.result

    def close(self):
        """Free the fields; the transform stays open. Idempotent."""
        while self._trees:
            self._trees.pop().destroy()
        self.result = self._gradient = self._coefficient_spectrum = None
