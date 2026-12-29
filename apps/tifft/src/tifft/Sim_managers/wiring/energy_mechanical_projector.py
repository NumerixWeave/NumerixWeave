"""Orthogonal compatible-strain projector ``D (D*D)^-1 D*`` with ``D u = sym(u ⊗ xi)``.

Used by the variational energy route (symmetric strain, Frobenius pairing), unlike the
full-gradient Green projector of the residual route; runs on the live FFT workspaces.
"""

# No postponed annotations: Taichi needs concrete ndarray/template annotations at compile time.

import taichi as ti


@ti.data_oriented
class SymmetricCompatibleProjector:
    """Device projector onto periodic, symmetric, zero-mean compatible strain."""

    def __init__(self, sim_data) -> None:
        if sim_data.GOps.formulation != "small_strain":
            raise ValueError("variational symmetric-strain projection requires small_strain")
        self.sd = sim_data

    @ti.func
    def _gamma_mode(self, index, b_real, b_imag):
        xi_real = self.sd.Xis[index]
        xi_imag = self.sd.Xis_imag[index]
        if ti.static(self.sd.xi_flag):
            xi_imag = ti.Vector.zero(self.sd.default_fp, 4)
        inv_norm_sq = xi_real[3]
        projected_real = ti.Matrix.zero(self.sd.default_fp, 3, 3)
        projected_imag = ti.Matrix.zero(self.sd.default_fp, 3, 3)
        if inv_norm_sq > 0.0:
            # Symmetrize so antisymmetric roundoff is projected out rather than entering D*.
            value_real = 0.5 * (b_real + b_real.transpose())
            value_imag = 0.5 * (b_imag + b_imag.transpose())

            # v = D* B = B conj(xi)
            v_real = ti.Vector.zero(self.sd.default_fp, 3)
            v_imag = ti.Vector.zero(self.sd.default_fp, 3)
            for i, j in ti.static(ti.ndrange(3, 3)):
                v_real[i] += value_real[i, j] * xi_real[j] + value_imag[i, j] * xi_imag[j]
                v_imag[i] += value_imag[i, j] * xi_real[j] - value_real[i, j] * xi_imag[j]

            # (D*D)^-1 = 2/|xi|^2 I - xi xi^H/|xi|^4.
            scalar_real = 0.0
            scalar_imag = 0.0
            for i in ti.static(range(3)):
                scalar_real += xi_real[i] * v_real[i] + xi_imag[i] * v_imag[i]
                scalar_imag += xi_real[i] * v_imag[i] - xi_imag[i] * v_real[i]
            displacement_real = ti.Vector.zero(self.sd.default_fp, 3)
            displacement_imag = ti.Vector.zero(self.sd.default_fp, 3)
            inv_norm_fourth = inv_norm_sq * inv_norm_sq
            for i in ti.static(range(3)):
                xi_scalar_real = xi_real[i] * scalar_real - xi_imag[i] * scalar_imag
                xi_scalar_imag = xi_real[i] * scalar_imag + xi_imag[i] * scalar_real
                displacement_real[i] = (
                    2.0 * inv_norm_sq * v_real[i] - inv_norm_fourth * xi_scalar_real
                )
                displacement_imag[i] = (
                    2.0 * inv_norm_sq * v_imag[i] - inv_norm_fourth * xi_scalar_imag
                )

            # D u = sym(u tensor xi), with no conjugation on D.
            for i, j in ti.static(ti.ndrange(3, 3)):
                left_real = displacement_real[i] * xi_real[j] - displacement_imag[i] * xi_imag[j]
                left_imag = displacement_real[i] * xi_imag[j] + displacement_imag[i] * xi_real[j]
                right_real = xi_real[i] * displacement_real[j] - xi_imag[i] * displacement_imag[j]
                right_imag = xi_real[i] * displacement_imag[j] + xi_imag[i] * displacement_real[j]
                projected_real[i, j] = 0.5 * (left_real + right_real)
                projected_imag[i, j] = 0.5 * (left_imag + right_imag)
        return projected_real, projected_imag

    @ti.func
    def displacement_mode(self, index, v_real, v_imag):
        """``u = (D*D)^-1 v`` at one mode, for ``v = D* B``."""
        xr, xi = self.sd.Xis[index], self.sd.Xis_imag[index]
        xi_real = ti.Vector([xr[0], xr[1], xr[2]])
        xi_imag = ti.Vector([xi[0], xi[1], xi[2]])
        inv_norm_sq = xr[3]  # 0 at the null modes
        scalar_real = xi_real.dot(v_real) + xi_imag.dot(v_imag)
        scalar_imag = xi_real.dot(v_imag) - xi_imag.dot(v_real)
        inv_norm_fourth = inv_norm_sq * inv_norm_sq
        u_real = ti.f64(2.0) * inv_norm_sq * v_real - inv_norm_fourth * (
            scalar_real * xi_real - scalar_imag * xi_imag
        )
        u_imag = ti.f64(2.0) * inv_norm_sq * v_imag - inv_norm_fourth * (
            scalar_imag * xi_real + scalar_real * xi_imag
        )
        return u_real, u_imag

    @ti.kernel
    def _project_fourier(
        self,
        real: ti.types.ndarray(element_dim=2),
        imag: ti.types.ndarray(element_dim=2),
    ):
        for index in ti.grouped(self.sd.Xis):
            real[index], imag[index] = self._gamma_mode(index, real[index], imag[index])

    @ti.kernel
    def _project_packed_fourier(self, spec: ti.template(), nx: ti.i32, ny: ti.i32, nh: ti.i32):
        for x, y, z in ti.ndrange(nx, ny, nh):
            real = ti.Matrix.zero(self.sd.default_fp, 3, 3)
            imag = ti.Matrix.zero(self.sd.default_fp, 3, 3)
            for i, j in ti.static(ti.ndrange(3, 3)):
                real[i, j] = spec[3 * i + j, x, y, z, 0]
                imag[i, j] = spec[3 * i + j, x, y, z, 1]
            projected_real, projected_imag = self._gamma_mode(ti.Vector([x, y, z]), real, imag)
            for i, j in ti.static(ti.ndrange(3, 3)):
                spec[3 * i + j, x, y, z, 0] = projected_real[i, j]
                spec[3 * i + j, x, y, z, 1] = projected_imag[i, j]

    def project(self, out, vector) -> None:
        """Apply the projector using the live device FFT workspaces. Collective on x slabs."""
        from tifft.Sim_managers.wiring.sim_data_bridge import (
            _copy_field_to_torch_kernel,
            _copy_torch_to_field_kernel,
        )

        sd = self.sd
        if getattr(sd, "slab", None) is not None:
            sd._mechanical_field_projector().apply_compatible(out, vector, self)
            return
        if getattr(sd, "_energy_field_fft_enabled", False):
            sd._mechanical_field_projector().apply_compatible(out, vector, self)
            sd.energy_cufft_calls += 2
            return
        _copy_field_to_torch_kernel(sd.res1, vector)
        sd.res2.zero_()
        sd.fft.fft_tensor(sd.res1, sd.res2)
        self._project_fourier(sd.res1, sd.res2)
        sd.fft.ifft_tensor(sd.res1, sd.res2)
        _copy_torch_to_field_kernel(out, sd.res1)
