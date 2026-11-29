# %%
import math

import taichi as ti
import taichi.math as tm


# %%
@ti.data_oriented
class FFT3D:
    def __init__(self, dims):
        self.dims = dims
        self.Inorm = 1.0 / (self.dims[0] * self.dims[1] * self.dims[2])

    @ti.func
    def bit_reverse(self, index: int, n: int) -> int:
        # log2 via float +0.5 rounding: a bare int() can truncate 2.999... for power-of-two n.
        bits = int(tm.log2(float(n)) + 0.5)
        reversed_index = 0
        for k in range(bits):
            reversed_index = (reversed_index << 1) | ((index >> k) & 1)
        return reversed_index

    @ti.kernel
    def shift(self, data_real: ti.template(), data_imag: ti.template()):
        n2x = self.dims[0] // 2
        n2y = self.dims[1] // 2
        n2z = self.dims[2] // 2

        # Only process half the points to avoid double-swapping
        for i, j, k in ti.ndrange(n2x, self.dims[1], self.dims[2]):
            i_shift = i + n2x
            j_shift = (j + n2y) % self.dims[1]
            k_shift = (k + n2z) % self.dims[2]

            temp_r, temp_i = data_real[i, j, k], data_imag[i, j, k]

            data_real[i, j, k] = data_real[i_shift, j_shift, k_shift]
            data_imag[i, j, k] = data_imag[i_shift, j_shift, k_shift]

            data_real[i_shift, j_shift, k_shift] = temp_r
            data_imag[i_shift, j_shift, k_shift] = temp_i

    @ti.kernel
    def Normalize(self, data_real: ti.template(), data_imag: ti.template()):
        for i, j, k in ti.ndrange(self.dims[0], self.dims[1], self.dims[2]):
            data_real[i, j, k] *= self.Inorm
            data_imag[i, j, k] *= self.Inorm

    @ti.kernel
    def sign_modulate(self, data_real: ti.template(), data_imag: ti.template()):
        for i, j, k in ti.ndrange(self.dims[0], self.dims[1], self.dims[2]):
            sign = 1 if (i + j + k) % 2 == 0 else -1
            data_real[i, j, k] *= sign
            data_imag[i, j, k] *= sign

    @ti.kernel
    def Normalize_and_modulate(self, data_real: ti.template(), data_imag: ti.template()):
        for i, j, k in ti.ndrange(self.dims[0], self.dims[1], self.dims[2]):
            sign = 1 if (i + j + k) % 2 == 0 else -1
            data_real[i, j, k] *= sign * self.Inorm
            data_imag[i, j, k] *= sign * self.Inorm

    @ti.kernel
    def fft_1d_x(self, data_real: ti.template(), data_imag: ti.template(), inverse: ti.i32):
        for y, z in ti.ndrange(self.dims[1], self.dims[2]):
            for x in range(self.dims[0]):
                rev_x = self.bit_reverse(x, self.dims[0])
                if x < rev_x:
                    data_real[x, y, z], data_real[rev_x, y, z] = (
                        data_real[rev_x, y, z],
                        data_real[x, y, z],
                    )
                    data_imag[x, y, z], data_imag[rev_x, y, z] = (
                        data_imag[rev_x, y, z],
                        data_imag[x, y, z],
                    )
            step = 2
            while step <= self.dims[0]:
                half_step = step // 2
                angle = inverse * 2 * math.pi / step
                for i in range(self.dims[0] // step):
                    base = i * step
                    for j in range(half_step):
                        u = tm.vec2(data_real[base + j, y, z], data_imag[base + j, y, z])
                        d_complex = tm.vec2(
                            data_real[base + j + half_step, y, z],
                            data_imag[base + j + half_step, y, z],
                        )
                        v = tm.cmul(tm.cexp(tm.vec2(0, angle * j)), d_complex)
                        data_real[base + j, y, z], data_imag[base + j, y, z] = (
                            u[0] + v[0],
                            u[1] + v[1],
                        )
                        (
                            data_real[base + j + half_step, y, z],
                            data_imag[base + j + half_step, y, z],
                        ) = u[0] - v[0], u[1] - v[1]
                step *= 2

    @ti.kernel
    def fft_1d_y(self, data_real: ti.template(), data_imag: ti.template(), inverse: ti.i32):
        for x, z in ti.ndrange(self.dims[0], self.dims[2]):
            for y in range(self.dims[1]):
                rev_y = self.bit_reverse(y, self.dims[1])
                if y < rev_y:
                    data_real[x, y, z], data_real[x, rev_y, z] = (
                        data_real[x, rev_y, z],
                        data_real[x, y, z],
                    )
                    data_imag[x, y, z], data_imag[x, rev_y, z] = (
                        data_imag[x, rev_y, z],
                        data_imag[x, y, z],
                    )

            step = 2
            while step <= self.dims[1]:
                half_step = step // 2
                angle = inverse * 2 * math.pi / step
                for i in range(self.dims[1] // step):
                    base = i * step
                    for j in range(half_step):
                        u = tm.vec2(data_real[x, base + j, z], data_imag[x, base + j, z])
                        d_complex = tm.vec2(
                            data_real[x, base + j + half_step, z],
                            data_imag[x, base + j + half_step, z],
                        )
                        v = tm.cmul(tm.cexp(tm.vec2(0, angle * j)), d_complex)
                        data_real[x, base + j, z], data_imag[x, base + j, z] = (
                            u[0] + v[0],
                            u[1] + v[1],
                        )
                        (
                            data_real[x, base + j + half_step, z],
                            data_imag[x, base + j + half_step, z],
                        ) = u[0] - v[0], u[1] - v[1]
                step *= 2

    @ti.kernel
    def fft_1d_z(self, data_real: ti.template(), data_imag: ti.template(), inverse: ti.i32):
        for x, y in ti.ndrange(self.dims[0], self.dims[1]):
            for z in range(self.dims[2]):
                rev_z = self.bit_reverse(z, self.dims[2])
                if z < rev_z:
                    data_real[x, y, z], data_real[x, y, rev_z] = (
                        data_real[x, y, rev_z],
                        data_real[x, y, z],
                    )
                    data_imag[x, y, z], data_imag[x, y, rev_z] = (
                        data_imag[x, y, rev_z],
                        data_imag[x, y, z],
                    )
            step = 2
            while step <= self.dims[2]:
                half_step = step // 2
                angle = inverse * 2 * math.pi / step
                for i in range(self.dims[2] // step):
                    base = i * step
                    for j in range(half_step):
                        u = tm.vec2(data_real[x, y, base + j], data_imag[x, y, base + j])
                        d_complex = tm.vec2(
                            data_real[x, y, base + j + half_step],
                            data_imag[x, y, base + j + half_step],
                        )
                        v = tm.cmul(tm.cexp(tm.vec2(0, angle * j)), d_complex)
                        data_real[x, y, base + j], data_imag[x, y, base + j] = (
                            u[0] + v[0],
                            u[1] + v[1],
                        )
                        (
                            data_real[x, y, base + j + half_step],
                            data_imag[x, y, base + j + half_step],
                        ) = u[0] - v[0], u[1] - v[1]
                step *= 2

    def fft3d(self, data_real: ti.template(), data_imag: ti.template(), inverse: ti.i32):
        self.shift(data_real, data_imag)
        self.fft_1d_x(data_real, data_imag, inverse)
        self.fft_1d_y(data_real, data_imag, inverse)
        self.fft_1d_z(data_real, data_imag, inverse)
        self.shift(data_real, data_imag)
        if inverse == 1:
            self.Normalize(data_real, data_imag)

    def fft_tensor(self, Tensor_real: ti.template(), Tensor_imag: ti.template()):
        """Forward FFT of each component of a ``[x,y,z][3,3]`` field (radix-2: power-of-two dims, fftshift-centered)."""

        for i, j in ti.ndrange(3, 3):
            data_real = Tensor_real.get_scalar_field(i, j)
            data_imag = Tensor_imag.get_scalar_field(i, j)
            self.fft3d(data_real, data_imag, -1)

            ti.sync()

    def ifft_tensor(self, Tensor_real: ti.template(), Tensor_imag: ti.template()):
        """Inverse FFT, normalized by 1/N, of each component; see ``fft_tensor``."""

        for i, j in ti.ndrange(3, 3):
            data_real = Tensor_real.get_scalar_field(i, j)
            data_imag = Tensor_imag.get_scalar_field(i, j)
            self.fft3d(data_real, data_imag, 1)

            ti.sync()


@ti.data_oriented
class FFT3D_specialized:
    """FFT3D variant with explicit fft3d/ifft3d and a cos/sin twiddle butterfly."""

    def __init__(self, dims):
        self.dims = dims
        self.Inorm = 1.0 / (self.dims[0] * self.dims[1] * self.dims[2])

    @ti.func
    def bit_reverse(self, index: int, n: int) -> int:
        # log2 via float +0.5 rounding: a bare int() can truncate 2.999... for power-of-two n.
        bits = int(tm.log2(float(n)) + 0.5)
        reversed_index = 0
        for k in range(bits):
            reversed_index = (reversed_index << 1) | ((index >> k) & 1)
        return reversed_index

    @ti.kernel
    def shift(self, data_real: ti.template(), data_imag: ti.template()):
        n2x = self.dims[0] // 2
        n2y = self.dims[1] // 2
        n2z = self.dims[2] // 2

        # Only process half the points to avoid double-swapping
        for i, j, k in ti.ndrange(n2x, self.dims[1], self.dims[2]):
            i_shift = i + n2x
            j_shift = (j + n2y) % self.dims[1]
            k_shift = (k + n2z) % self.dims[2]

            temp_r, temp_i = data_real[i, j, k], data_imag[i, j, k]

            data_real[i, j, k] = data_real[i_shift, j_shift, k_shift]
            data_imag[i, j, k] = data_imag[i_shift, j_shift, k_shift]

            data_real[i_shift, j_shift, k_shift] = temp_r
            data_imag[i_shift, j_shift, k_shift] = temp_i

    @ti.kernel
    def Normalize(self, data_real: ti.template(), data_imag: ti.template()):
        for i, j, k in ti.ndrange(self.dims[0], self.dims[1], self.dims[2]):
            data_real[i, j, k] *= self.Inorm
            data_imag[i, j, k] *= self.Inorm

    @ti.kernel
    def sign_modulate(self, data_real: ti.template(), data_imag: ti.template()):
        for i, j, k in ti.ndrange(self.dims[0], self.dims[1], self.dims[2]):
            sign = 1 if (i + j + k) % 2 == 0 else -1
            data_real[i, j, k] *= sign
            data_imag[i, j, k] *= sign

    @ti.kernel
    def Normalize_and_modulate(self, data_real: ti.template(), data_imag: ti.template()):
        for i, j, k in ti.ndrange(self.dims[0], self.dims[1], self.dims[2]):
            sign = 1 if (i + j + k) % 2 == 0 else -1
            data_real[i, j, k] *= sign * self.Inorm
            data_imag[i, j, k] *= sign * self.Inorm

    @ti.kernel
    def fft_1d_x(self, data_real: ti.template(), data_imag: ti.template(), inverse: ti.i32):
        for y, z in ti.ndrange(self.dims[1], self.dims[2]):
            for x in range(self.dims[0]):
                rev_x = self.bit_reverse(x, self.dims[0])
                if x < rev_x:
                    data_real[x, y, z], data_real[rev_x, y, z] = (
                        data_real[rev_x, y, z],
                        data_real[x, y, z],
                    )
                    data_imag[x, y, z], data_imag[rev_x, y, z] = (
                        data_imag[rev_x, y, z],
                        data_imag[x, y, z],
                    )
            step = 2
            while step <= self.dims[0]:
                half_step = step // 2
                angle = inverse * 2 * math.pi / step
                for i in range(self.dims[0] // step):
                    base = i * step
                    for j in range(half_step):
                        u_r = data_real[base + j, y, z]
                        u_i = data_imag[base + j, y, z]

                        v_r = data_real[base + j + half_step, y, z] * tm.cos(angle * j) - data_imag[
                            base + j + half_step, y, z
                        ] * tm.sin(angle * j)
                        v_i = data_real[base + j + half_step, y, z] * tm.sin(angle * j) + data_imag[
                            base + j + half_step, y, z
                        ] * tm.cos(angle * j)

                        data_real[base + j, y, z] = u_r + v_r
                        data_imag[base + j, y, z] = u_i + v_i

                        data_real[base + j + half_step, y, z] = u_r - v_r
                        data_imag[base + j + half_step, y, z] = u_i - v_i
                step *= 2

    @ti.kernel
    def fft_1d_y(self, data_real: ti.template(), data_imag: ti.template(), inverse: ti.i32):
        for x, z in ti.ndrange(self.dims[0], self.dims[2]):
            for y in range(self.dims[1]):
                rev_y = self.bit_reverse(y, self.dims[1])
                if y < rev_y:
                    data_real[x, y, z], data_real[x, rev_y, z] = (
                        data_real[x, rev_y, z],
                        data_real[x, y, z],
                    )
                    data_imag[x, y, z], data_imag[x, rev_y, z] = (
                        data_imag[x, rev_y, z],
                        data_imag[x, y, z],
                    )

            step = 2
            while step <= self.dims[1]:
                half_step = step // 2
                angle = inverse * 2 * math.pi / step
                for i in range(self.dims[1] // step):
                    base = i * step
                    for j in range(half_step):
                        u_r = data_real[x, base + j, z]
                        u_i = data_imag[x, base + j, z]

                        v_r = data_real[x, base + j + half_step, z] * tm.cos(angle * j) - data_imag[
                            x, base + j + half_step, z
                        ] * tm.sin(angle * j)
                        v_i = data_real[x, base + j + half_step, z] * tm.sin(angle * j) + data_imag[
                            x, base + j + half_step, z
                        ] * tm.cos(angle * j)

                        data_real[x, base + j, z] = u_r + v_r
                        data_imag[x, base + j, z] = u_i + v_i

                        data_real[x, base + j + half_step, z] = u_r - v_r
                        data_imag[x, base + j + half_step, z] = u_i - v_i
                step *= 2

    @ti.kernel
    def fft_1d_z(self, data_real: ti.template(), data_imag: ti.template(), inverse: ti.i32):
        for x, y in ti.ndrange(self.dims[0], self.dims[1]):
            for z in range(self.dims[2]):
                rev_z = self.bit_reverse(z, self.dims[2])
                if z < rev_z:
                    data_real[x, y, z], data_real[x, y, rev_z] = (
                        data_real[x, y, rev_z],
                        data_real[x, y, z],
                    )
                    data_imag[x, y, z], data_imag[x, y, rev_z] = (
                        data_imag[x, y, rev_z],
                        data_imag[x, y, z],
                    )
            step = 2
            while step <= self.dims[2]:
                half_step = step // 2
                angle = inverse * 2 * math.pi / step
                for i in range(self.dims[2] // step):
                    base = i * step
                    for j in range(half_step):
                        u_r = data_real[x, y, base + j]
                        u_i = data_imag[x, y, base + j]

                        v_r = data_real[x, y, base + j + half_step] * tm.cos(angle * j) - data_imag[
                            x, y, base + j + half_step
                        ] * tm.sin(angle * j)
                        v_i = data_real[x, y, base + j + half_step] * tm.sin(angle * j) + data_imag[
                            x, y, base + j + half_step
                        ] * tm.cos(angle * j)

                        data_real[x, y, base + j] = u_r + v_r
                        data_imag[x, y, base + j] = u_i + v_i

                        data_real[x, y, base + j + half_step] = u_r - v_r
                        data_imag[x, y, base + j + half_step] = u_i - v_i

                step *= 2

    def fft3d(self, data_real: ti.template(), data_imag: ti.template()):
        self.shift(data_real, data_imag)
        self.fft_1d_x(data_real, data_imag, -1)
        self.fft_1d_y(data_real, data_imag, -1)
        self.fft_1d_z(data_real, data_imag, -1)
        self.shift(data_real, data_imag)

    def ifft3d(self, data_real: ti.template(), data_imag: ti.template()):
        self.shift(data_real, data_imag)
        self.fft_1d_x(data_real, data_imag, 1)
        self.fft_1d_y(data_real, data_imag, 1)
        self.fft_1d_z(data_real, data_imag, 1)
        self.shift(data_real, data_imag)
        ti.sync()

        self.Normalize(data_real, data_imag)
