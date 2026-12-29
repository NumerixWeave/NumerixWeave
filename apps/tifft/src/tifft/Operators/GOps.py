# %%
import os
import sys
from math import pi

import numpy as np
import taichi as ti

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from Operators.Frequencies import Frequencies


# %%
@ti.data_oriented
class GOps:
    def __init__(
        self,
        dims,
        nphases,
        dx,
        freq,
        Lap_freq=None,
        ndim=3,
        default_fp=ti.f64,
        nyquist="component",
        formulation="small_strain",
    ):
        self.default_fp = default_fp
        self.dims = dims
        self.ndim = ndim
        # scalar or (dx, dy, dz), forwarded to Frequencies unchanged
        self.dx = dx
        self.nphases = nphases
        self.freq_type = freq
        # phase-field symbol defaults to Standard, independent of the mechanical scheme
        self.laplacian_scheme = Lap_freq if Lap_freq is not None else "Standard"
        self.conjugate = -1  # -1: contract with conj(xi_l)
        self.TwoPi = 2.0 * pi
        self.Pi = pi
        self.vec6 = ti.types.vector(6, self.default_fp)
        self.vec3 = ti.types.vector(3, self.default_fp)
        self.mat3 = ti.types.matrix(3, 3, self.default_fp)
        self.mat6 = ti.types.matrix(6, 6, self.default_fp)
        self.mat9 = ti.types.matrix(9, 9, self.default_fp)
        self.Freq = Frequencies(
            self.dims,
            self.nphases,
            self.dx,
            freq,
            freq2=self.laplacian_scheme,
            ndim=self.ndim,
            default_fp=self.default_fp,
            nyquist=nyquist,
        )

        # |xi|^2 floor for "mathematically zero" modes. Under nyquist='native' a null mode's Rotated
        # symbol is zero only through cos(pi/2), which leaves ~(eps * 2/h)^2: about 1e-12 in f32, above
        # the f64 floor 1e-14, so the guard widens with eps (f64 stays at 1e-14).
        self.zero_guard = self._dtype_zero_guard()
        # mechanics follows ``freq``; phase field follows ``freq2``; divergence is D* of the gradient
        self.mechanical_frequency = self.Freq.get_mechanical_frequency
        self.phase_frequency = self.Freq.get_phase_frequency
        self.phase_gradient_frequency = self.Freq.phase_gradient_frequency
        self.phase_divergence_frequency = self.Freq.phase_divergence_frequency
        self.fill_Xi = self.fill_Xi_complex

        # small_strain -> Apply_Glocal (symmetric strain); finite_strain -> Apply_Glocal2 (full 3x3 F)
        if formulation not in ("small_strain", "finite_strain"):
            raise ValueError(
                f"GOps: unknown formulation {formulation!r}; "
                "expected 'small_strain' or 'finite_strain'."
            )
        self.formulation = formulation
        if formulation == "finite_strain":
            self.apply_green = self.Apply_Glocal2
        else:
            self.apply_green = self.Apply_Glocal

    _ZERO_GUARD_LEGACY = 1.0e-14
    _ZERO_GUARD_SAFETY = 64.0

    def _dtype_zero_guard(self) -> float:
        """``|xi|^2`` zero floor: ``max(1e-14, (SAFETY * eps * 2 / min(h))^2)``; only widens for f32."""
        eps = float(np.finfo(np.float32 if self.default_fp == ti.f32 else np.float64).eps)
        spacing = [float(self.Freq.dx), float(self.Freq.dy), float(self.Freq.dz)]
        h_min = min(h for h in spacing if h > 0.0)
        xi_max = 2.0 / h_min
        return max(self._ZERO_GUARD_LEGACY, (self._ZERO_GUARD_SAFETY * eps * xi_max) ** 2)

    @ti.kernel
    def fill_Xi_complex(self, Xi_real: ti.template(), Xi_imag: ti.template()):
        """Fill ``Xi_real``/``Xi_imag`` with ``[xi, 1/|xi|^2]``/``[xi, |xi|^2]`` per bin (complex symbols).

        Projection follows arXiv:2105.03297; DC and null modes get ``1/|xi|^2 = 0``.
        """
        for I in ti.grouped(Xi_real):
            x, y, z = I
            self._write_symbol(Xi_real, Xi_imag, I, x, y, z)

    @ti.kernel
    def fill_Xi_modes(self, Xi_real: ti.template(), Xi_imag: ti.template(), modes: ti.template()):
        """:meth:`fill_Xi_complex` for storage in another order; ``modes`` is a ``SpectralModes``."""
        for I in ti.grouped(Xi_real):
            x, y, z = modes.mode(I[0], I[1], I[2])
            self._write_symbol(Xi_real, Xi_imag, I, x, y, z)

    @ti.func
    def _write_symbol(self, Xi_real: ti.template(), Xi_imag: ti.template(), I, x, y, z):
        """Store the mechanical symbol of the global mode ``(x, y, z)`` in entry ``I``."""
        xr, xim = self.mechanical_frequency(x, y, z)
        xi_dot_xi = xr.norm_sqr() + xim.norm_sqr()
        is_nyquist = x == 0 and y == 0 and z == 0
        is_zero = ti.abs(xi_dot_xi) < self.zero_guard
        cond = is_nyquist or is_zero
        mask = ti.select(cond, 0.0, 1.0)

        Xi_real[I][0] = xr[0] * mask
        Xi_real[I][1] = xr[1] * mask
        Xi_real[I][2] = xr[2] * mask
        Xi_real[I][3] = ti.select(is_zero, 0.0, 1.0 / xi_dot_xi)
        Xi_imag[I][0] = xim[0] * mask
        Xi_imag[I][1] = xim[1] * mask
        Xi_imag[I][2] = xim[2] * mask
        Xi_imag[I][3] = ti.select(is_zero, 0.0, xi_dot_xi)

    @ti.kernel
    def fill_Xi_real(self, Xi_real: ti.template()):
        """Fill ``Xi_real`` for purely real symbols."""
        for I in ti.grouped(Xi_real):
            x, y, z = I
            xr, _xim = self.mechanical_frequency(x, y, z)
            xi_dot_xi = xr.norm_sqr()
            cond = ti.abs(xi_dot_xi) > self.zero_guard and x != 0 and y != 0 and z != 0
            mask = ti.select(cond, 1.0, 0.0)
            Xi_real[I][0] = xr[0] * mask
            Xi_real[I][1] = xr[1] * mask
            Xi_real[I][2] = xr[2] * mask
            Xi_real[I][3] = ti.select(cond, 1.0 / xi_dot_xi, 0.0)

    @ti.func
    def Apply_Glocal(self, xi_real, xi_imag, B_real, B_imag):
        """Small-strain Green action ``T_ij = (xi_j / |xi|^2) sum_l conj(xi_l) B_il``.

        ``G_ijlm = delta_im xi_j conj(xi_l) / |xi|^2`` (0 at q = 0); ``xi_real[3]`` holds ``1/|xi|^2``.
        """
        Btemp_r = self.mat3(0.0)
        Btemp_i = self.mat3(0.0)
        R_l_r = self.vec3(0.0)
        R_l_i = self.vec3(0.0)
        for i in ti.static(range(3)):
            sum_l_real = 0.0
            sum_l_imag = 0.0
            for l in ti.static(range(3)):
                sum_l_real += xi_real[l] * B_real[i, l] - self.conjugate * xi_imag[l] * B_imag[i, l]
                sum_l_imag += xi_real[l] * B_imag[i, l] + self.conjugate * xi_imag[l] * B_real[i, l]
            R_l_r[i] = sum_l_real
            R_l_i[i] = sum_l_imag
        for i, j in ti.static(ti.ndrange(3, 3)):
            Btemp_r[i, j] = xi_real[j] * xi_real[3] * R_l_r[i] - xi_imag[j] * xi_real[3] * R_l_i[i]
            Btemp_i[i, j] = xi_real[j] * xi_real[3] * R_l_i[i] + xi_imag[j] * xi_real[3] * R_l_r[i]

        # Not symmetric in (i, j): symmetrizing breaks idempotency; symmetrize at the call site.

        return Btemp_r, Btemp_i

    @ti.func
    def Apply_Glocal2(self, xi_real, xi_imag, B_real, B_imag):
        """Finite-strain Green action on a full 3x3 F/P tensor (GooseFFT ``Ghat4``).

        ``T_ij = (xi_j / |xi|^2) sum_l conj(xi_l) B_il``. The summation leg is conjugated so
        ``sum_l conj(xi_l) xi_l / |xi|^2 = 1`` keeps the operator idempotent on complex symbols;
        the output leg is not. ``xi_real[3]`` stores ``1/|xi|^2`` (multiply, never divide).
        """
        Btemp_r = self.mat3(0.0)
        Btemp_i = self.mat3(0.0)
        R_l_r = self.vec3(0.0)
        R_l_i = self.vec3(0.0)
        # R_i = sum_l conj(xi_l) B_il (conjugate = -1)
        for i in ti.static(range(3)):
            sum_l_real = 0.0
            sum_l_imag = 0.0
            for l in ti.static(range(3)):
                sum_l_real += xi_real[l] * B_real[i, l] - self.conjugate * xi_imag[l] * B_imag[i, l]
                sum_l_imag += xi_real[l] * B_imag[i, l] + self.conjugate * xi_imag[l] * B_real[i, l]
            R_l_r[i] = sum_l_real
            R_l_i[i] = sum_l_imag
        # T_ij = xi_j * xi_real[3] * R_i (complex product; xi_j not conjugated)
        for i, j in ti.static(ti.ndrange(3, 3)):
            Btemp_r[i, j] = xi_real[j] * xi_real[3] * R_l_r[i] - xi_imag[j] * xi_real[3] * R_l_i[i]
            Btemp_i[i, j] = xi_real[j] * xi_real[3] * R_l_i[i] + xi_imag[j] * xi_real[3] * R_l_r[i]

        return Btemp_r, Btemp_i

    @ti.func
    def Lap_F(self, x, y, z):
        """Return ``(|xi|^2, ~0)`` for the phase symbol; the minus sign of the Laplacian is applied by callers."""
        D_r, D_i = self.phase_frequency(x, y, z)
        lap_r, lap_i = self.Freq.complex_dot_conj(D_r, D_i, D_r, D_i)
        return lap_r, lap_i


# %%
