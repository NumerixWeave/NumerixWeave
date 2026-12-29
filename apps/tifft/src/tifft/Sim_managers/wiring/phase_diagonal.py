"""Exact diagonal of the matrix-free phase-field operator, as a tisolvers Jacobi preconditioner.

The channel-0 phase operator is ``A = diag(m) + G`` with a local tangent mass ``m`` (history,
degradation, viscosity and cohesive terms all live here) and a gradient part ``G`` that
annihilates constants (``G 1 = 0``). So:

* ``m = A 1`` (one operator application);
* heterogeneous assembly, ``G = sum_a D_a* diag(k_a) D_a`` with circulant spectral derivatives
  ``D_a``: ``diag(G)_i = sum_a sum_j k_a(j) |d_a(j - i)|^2``, a circular correlation of the
  per-voxel coefficient ``k_a`` (probed through ``SimData.Mult_Q``) with ``|d_a|^2``, where
  ``d_a = D_a e_0`` (probed through ``SimData.PF_Grad_Het``); evaluated with one FFT pair;
* homogeneous assembly, ``G = diag(c) L`` with the circulant Laplacian ``L``:
  ``diag(G)_i = c_i L_00``. ``L_00`` is ``(L e_0)_0``; ``c`` is recovered exactly from one
  Fourier mode ``u = cos``, ``v = sin`` (``L u = lambda u``, ``u^2 + v^2 = 1``):
  ``c = ((A u - m u) u + (A v - m v) v) / lambda``.

Every quantity comes from the same kernels the operator uses, so the diagonal follows any change
to them. ``prepare(apply_A)`` must run after each operator build (the coefficients change with
the linearization); the preconditioner itself is tisolvers' ``DiagonalPreconditioner``.

On x slabs ``prepare`` is a collective. ``e_0`` is one at the voxel ``(0, 0, 0)`` of the whole grid,
which rank 0 holds, the Fourier mode has the length and the index of the whole grid, and the two
values read at the origin are those of rank 0 on every rank.
"""

# No ``from __future__ import annotations``: Taichi reads kernel annotations as live objects.
import math

import taichi as ti
import torch

from tisolvers.linear.base import DiagonalPreconditioner


@ti.data_oriented
class PhaseFieldJacobi(DiagonalPreconditioner):
    """Jacobi preconditioner ``M = diag(A)`` for the unconstrained ``cg`` phase-field solve."""

    POINTWISE_APPLY = True

    def __init__(self, sim_data, prototype, assembly: str, layout):
        if assembly not in ("hom", "het"):
            raise ValueError(f"unknown phase-field assembly {assembly!r}; expected 'hom' or 'het'")
        self.sd = sim_data
        self.assembly = assembly
        shape = tuple(int(n) for n in prototype.shape)
        self._shape = shape
        self._slab = getattr(sim_data, "slab", None)
        # The extents and the first x plane of this process in the whole grid.
        grid, x_begin = shape, 0
        if self._slab is not None:
            grid, x_begin = self._slab.dims, self._slab.geometry.x_range[0]
        self._holds_origin = x_begin == 0
        dtype = prototype.dtype
        self.diag_field = ti.field(dtype)
        self.ones = ti.field(dtype)
        self.mass = ti.field(dtype)
        self.delta = ti.field(dtype)
        fields = [self.diag_field, self.ones, self.mass, self.delta]
        if assembly == "hom":
            self.mode_u = ti.field(dtype)
            self.mode_v = ti.field(dtype)
            self.out_u = ti.field(dtype)
            self.out_v = ti.field(dtype)
            fields += [self.mode_u, self.mode_v, self.out_u, self.out_v]
        # Own FieldsBuilder: built after other kernels have run (see lesson L235).
        builder = ti.FieldsBuilder()
        builder.dense(ti.axes(*range(len(shape))), shape).place(*fields)
        builder.finalize()
        self.ones.fill(1.0)
        self.delta.fill(0.0)
        if self._holds_origin:
            self.delta[(0,) * len(shape)] = 1.0
        if assembly == "hom":
            axis = next((a for a, n in enumerate(grid) if n >= 2), None)
            if axis is None:
                raise ValueError("PhaseFieldJacobi needs at least one grid axis with 2+ voxels")
            self._fill_mode(axis, float(grid[axis]), x_begin if axis == 0 else 0)
        super().__init__(layout, self.diag_field)
        self.builds = 0

    @ti.kernel
    def _fill_mode(self, axis: ti.i32, n: ti.f64, begin: ti.i32):
        for I in ti.grouped(self.mode_u):
            phase = 2.0 * math.pi * ti.cast(begin + I[axis], ti.f64) / n
            self.mode_u[I] = ti.cos(phase)
            self.mode_v[I] = ti.sin(phase)

    @ti.kernel
    def _combine(self, gradient_diag: ti.types.ndarray()):
        for I in ti.grouped(self.diag_field):
            self.diag_field[I] = self.mass[I] + gradient_diag[I]

    @ti.kernel
    def _combine_field(self, gradient_diag: ti.template()):
        for I in ti.grouped(self.diag_field):
            self.diag_field[I] = self.mass[I] + gradient_diag[I]

    @ti.kernel
    def _assemble_hom_diag(self, lam: ti.f64, l00: ti.f64):
        for I in ti.grouped(self.mass):
            m = self.mass[I]
            gu = self.out_u[I] - m * self.mode_u[I]
            gv = self.out_v[I] - m * self.mode_v[I]
            c = (gu * self.mode_u[I] + gv * self.mode_v[I]) / lam
            self.diag_field[I] = m + c * l00

    @ti.kernel
    def _hom_coefficient(self, lam: ti.f64, l00: ti.f64, out: ti.types.ndarray()):
        for I in ti.grouped(self.mass):
            m = self.mass[I]
            gu = self.out_u[I] - m * self.mode_u[I]
            gv = self.out_v[I] - m * self.mode_v[I]
            c = (gu * self.mode_u[I] + gv * self.mode_v[I]) / lam
            out[I] = c * l00

    def _laplacian_of(self, x) -> torch.Tensor:
        """``L x`` (real part) through the homogeneous assembly's own Laplacian kernels."""
        sd = self.sd
        sd.Copy_PF(x, sd.res1, sd.res2)
        ti.sync()
        sd.fft.fft3d(sd.res1, sd.res2, component=(0, 0))
        sd.Apply_lap(sd.res1, sd.res2)
        ti.sync()
        sd.fft.fft3d(sd.res1, sd.res2, inverse=1, component=(0, 0))
        ti.sync()
        return sd.res1[..., 0, 0].clone()

    def _het_gradient_diagonal(self) -> torch.Tensor:
        sd = self.sd
        dims = tuple(range(len(self._shape)))
        sd.res1.zero_()
        sd.res2.zero_()
        sd.res1[..., 0, 0:3] = 1.0
        ti.sync()
        sd.Mult_Q(sd.res1, sd.res2)
        ti.sync()
        k = sd.res1[..., 0, 0:3].clone()
        sd.PF_Grad_Het(self.delta)
        ti.sync()
        w = sd.res1[..., 0, 0:3] ** 2 + sd.res2[..., 0, 0:3] ** 2
        direct = getattr(sd.fft, "transform_complex", None)
        if direct is not None:
            spectrum = direct(k) * torch.conj(direct(w))
            return direct(spectrum, inverse=True).real.sum(dim=-1).contiguous()
        spectrum = torch.fft.fftn(k, dim=dims) * torch.conj(torch.fft.fftn(w, dim=dims))
        return torch.fft.ifftn(spectrum, dim=dims).real.sum(dim=-1).contiguous()

    def _hom_gradient_diagonal(self, apply_A) -> torch.Tensor:
        l00 = float(self._laplacian_of(self.delta)[(0,) * len(self._shape)])
        lam = float(self._laplacian_of(self.mode_u)[(0,) * len(self._shape)])
        if not (math.isfinite(lam) and lam > 0.0):
            raise ValueError(f"phase-field Laplacian symbol must be positive; got {lam!r}")
        apply_A(self.out_u, self.mode_u)
        apply_A(self.out_v, self.mode_v)
        out = torch.empty(self._shape, dtype=self.sd.res1.dtype, device=self.sd.res1.device)
        self._hom_coefficient(lam, l00, out)
        ti.sync()
        return out

    def _at_origin(self, field) -> float:
        """The value of ``field`` at the origin of the whole grid, on every rank."""
        value = float(field[(0,) * len(self._shape)]) if self._holds_origin else 0.0
        return value if self._slab is None else self._slab.sum(value)[0]

    def _prepare_hom_diagonal(self, apply_A):
        l00 = self._at_origin(self.sd.phase_laplacian_field(self.delta))
        lam = self._at_origin(self.sd.phase_laplacian_field(self.mode_u))
        if not (math.isfinite(lam) and lam > 0.0):
            raise ValueError(f"phase-field Laplacian symbol must be positive; got {lam!r}")
        apply_A(self.out_u, self.mode_u)
        apply_A(self.out_v, self.mode_v)
        self._assemble_hom_diag(lam, l00)

    def prepare(self, apply_A) -> None:
        """Assemble ``diag(A)`` for the operator just built."""
        apply_A(self.mass, self.ones)
        if self.assembly == "het":
            if getattr(self.sd, "_phase_field_fft_enabled", False):
                self._combine_field(self.sd.phase_gradient_diagonal_field(self.delta))
            else:
                self._combine(self._het_gradient_diagonal())
        elif getattr(self.sd, "_phase_field_fft_enabled", False):
            self._prepare_hom_diagonal(apply_A)
        else:
            self._combine(self._hom_gradient_diagonal(apply_A))
        ti.sync()
        self.builds += 1


__all__ = ["PhaseFieldJacobi"]
