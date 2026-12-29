"""Frozen homogeneous spectral inverse ``1 / (mean(A 1) + G_L |q|^2)`` for the AT2 history operator.

``mean(A 1)`` is measured once per frozen solve; PCG itself stays in tisolvers. On x slabs both
means are those of the whole grid, and ``prepare`` and ``apply`` are collectives.
see lesson L254 (phase-symbol regression)
"""

import math

import taichi as ti


@ti.data_oriented
class HistorySpectralPreconditioner:
    COLLECTIVE_APPLY = True

    def __init__(self, sim_data, prototype):
        self.sd = sim_data
        self._slab = getattr(sim_data, "slab", None)
        self._grid = tuple(prototype.shape) if self._slab is None else self._slab.dims
        # Own FieldsBuilder: it is built after other kernels have run (see lesson L235).
        self.ones = ti.field(dtype=prototype.dtype)
        self.mass = ti.field(dtype=prototype.dtype)
        self.reference_mass = ti.field(dtype=prototype.dtype)
        builder = ti.FieldsBuilder()
        builder.dense(ti.axes(*range(len(prototype.shape))), prototype.shape).place(
            self.ones, self.mass
        )
        builder.place(self.reference_mass)
        builder.finalize()
        self.ones.fill(1)
        self.applications = 0
        self.builds = 0
        self.ready = False
        self.gradient: float | None = None
        self._mass = math.nan
        # On slabs the mean is a collective, which a constructor must not enter; prepare takes it.
        if self._slab is None:
            self._read_gradient_mean()

    def _read_gradient_mean(self):
        self.sd.get_Coeff_avg()
        self.gradient = float(self.sd.G_times_L[None])
        if not math.isfinite(self.gradient) or self.gradient < 0:
            raise ValueError("Invalid homogeneous AT2 gradient coefficient")

    @ti.kernel
    def _mean_mass(self):
        nx, ny, nz = ti.static(self._grid[0], self._grid[1], self._grid[2])
        self.reference_mass[None] = 0
        for I in ti.grouped(self.mass):
            self.reference_mass[None] += self.mass[I] / nx / ny / nz

    def prepare(self, apply_operator):
        self.ready = False
        if self.gradient is None:
            self._read_gradient_mean()
        apply_operator(self.mass, self.ones)
        self._mean_mass()
        value = float(self.reference_mass[None])
        if self._slab is not None:
            (value,) = self._slab.sum(value)
        if not math.isfinite(value) or value <= 0:
            raise ValueError("AT2 spectral inverse requires positive finite mean(A 1)")
        self.reference_mass[None] = value
        # Kept on the host too, so that an application, one per PCG iteration, reads no field.
        self._mass = float(self.reference_mass[None])
        self.builds += 1
        self.ready = True

    @ti.kernel
    def _divide(self, real: ti.types.ndarray(element_dim=2), imag: ti.types.ndarray(element_dim=2)):
        for I in ti.grouped(self.sd.Xis):
            q_real, q_imag = self.sd.GOps.phase_frequency(I[0], I[1], I[2])
            q_squared = q_real.norm_sqr() + q_imag.norm_sqr()
            denominator = self.reference_mass[None] + self.gradient * q_squared
            real[I][0, 0] /= denominator
            imag[I][0, 0] /= denominator

    def __call__(self, residual, output):
        if not self.ready:
            raise RuntimeError("prepare must freeze the reference before PCG")
        sd = self.sd
        if getattr(sd, "_phase_field_fft_enabled", False):
            sd.apply_phase_inverse_field(output, residual, self._mass, self.gradient)
            self.applications += 1
            return
        sd.Copy_r(residual, sd.res1, sd.res2)
        sd.fft.fft3d(sd.res1, sd.res2, component=(0, 0))
        self._divide(sd.res1, sd.res2)
        sd.fft.fft3d(sd.res1, sd.res2, inverse=1, component=(0, 0))
        sd.Copy_to_z(output, sd.res1)
        self.applications += 1

    def apply(self, output, residual):
        """tisolvers preconditioner protocol: write output = M^-1 residual."""
        self(residual, output)
