import math

import taichi as ti
import taichi.math as tm


@ti.data_oriented
class FFT3D_R4Stockham:
    """3-D complex FFT with radix-4 Stockham stages (radix-2 peel when N = 2*4^m).

    Power-of-two dims; complex values stored as ``ti.Vector(2)`` ``[re, im]``. The X
    stage writes (z, y, x) and the last Y stage writes back to (x, y, z), so no
    standalone transpose kernels run.
    """

    def __init__(
        self,
        dims,
        dtype=ti.f64,
        tile=32,
        block_dim=128,
        shared_stage_threshold=64,
        dc_centered=False,
    ):
        self.nx, self.ny, self.nz = dims
        for n in (self.nx, self.ny, self.nz):
            assert (n & (n - 1)) == 0 and n > 0, "Power-of-two sizes required."

        self.dtype = dtype
        self.tile = int(tile)
        self.block_dim = int(block_dim)
        self.shared_stage_threshold = int(shared_stage_threshold)
        self.dc_centered = dc_centered

        self.InvN = 1.0 / (self.nx * self.ny * self.nz)

        cplx = ti.types.vector(2, dtype)
        self.data = ti.field(dtype=cplx, shape=(self.nx, self.ny, self.nz))
        self.buf = ti.field(dtype=cplx, shape=(self.nx, self.ny, self.nz))
        self.buf2 = ti.field(dtype=cplx, shape=(self.nx, self.ny, self.nz))

        self.twiddle_cos_x = ti.field(dtype=self.dtype, shape=self.nx // 2)
        self.twiddle_sin_x = ti.field(dtype=self.dtype, shape=self.nx // 2)
        self.twiddle_cos_y = ti.field(dtype=self.dtype, shape=self.ny // 2)
        self.twiddle_sin_y = ti.field(dtype=self.dtype, shape=self.ny // 2)
        self.twiddle_cos_z = ti.field(dtype=self.dtype, shape=self.nz // 2)
        self.twiddle_sin_z = ti.field(dtype=self.dtype, shape=self.nz // 2)
        self._init_axis_twiddles()
        self.lg2x = int(math.log2(self.nx))
        self.r4x = self.lg2x // 2
        self.has_r2_x = self.lg2x & 1
        self.lg2y = int(math.log2(self.ny))
        self.r4y = self.lg2y // 2
        self.has_r2_y = self.lg2y & 1
        self.lg2z = int(math.log2(self.nz))
        self.r4z = self.lg2z // 2
        self.has_r2_z = self.lg2z & 1

    @ti.func
    def _use_shared(self, step: int) -> ti.i32:
        return 1 if step <= self.shared_stage_threshold else 0

    @ti.func
    def _cmul(self, a, b):
        return ti.Vector([a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]])

    @ti.func
    def _mul_by_mi(self, a):
        # (-i)(x + iy) = y - ix
        return ti.Vector([a[1], -a[0]])

    @ti.func
    def _mul_by_i(self, a):
        # i(x + iy) = -y + ix
        return ti.Vector([-a[1], a[0]])

    @ti.kernel
    def _init_axis_twiddles(self):
        for i in range(self.nx // 2):
            ang = -2.0 * tm.pi * ti.cast(i, self.dtype) / self.nx
            self.twiddle_cos_x[i] = tm.cos(ang)
            self.twiddle_sin_x[i] = tm.sin(ang)
        for i in range(self.ny // 2):
            ang = -2.0 * tm.pi * ti.cast(i, self.dtype) / self.ny
            self.twiddle_cos_y[i] = tm.cos(ang)
            self.twiddle_sin_y[i] = tm.sin(ang)
        for i in range(self.nz // 2):
            ang = -2.0 * tm.pi * ti.cast(i, self.dtype) / self.nz
            self.twiddle_cos_z[i] = tm.cos(ang)
            self.twiddle_sin_z[i] = tm.sin(ang)

    @ti.kernel
    def sign_modulate_vec(self, fld: ti.template()):
        for i, j, k in ti.ndrange(self.nx, self.ny, self.nz):
            s = 1 - (((i + j + k) & 1) * 2)
            fld[i, j, k] *= ti.cast(s, self.dtype)

    @ti.kernel
    def normalize_and_modulate_vec(self, fld: ti.template(), invN: ti.f64):
        for i, j, k in ti.ndrange(self.nx, self.ny, self.nz):
            s = 1 - (((i + j + k) & 1) * 2)
            fld[i, j, k] *= ti.cast(s, self.dtype) * invN

    @ti.kernel
    def _transpose_xz_tiled(self, src: ti.template(), dst: ti.template()):
        T = ti.static(self.tile)
        Gx = (self.nx + T - 1) // T
        Gz = (self.nz + T - 1) // T
        for j in range(self.ny):
            for bx, bz in ti.ndrange((0, Gx), (0, Gz)):
                x0 = bx * T
                z0 = bz * T
                ti.block_local(src)
                for i, k in ti.ndrange(T, T):
                    xi = x0 + i
                    zk = z0 + k
                    if xi < self.nx and zk < self.nz:
                        dst[zk, j, xi] = src[xi, j, zk]

    @ti.kernel
    def _transpose_yz_tiled(self, src: ti.template(), dst: ti.template()):
        T = ti.static(self.tile)
        Gy = (self.ny + T - 1) // T
        Gz = (self.nz + T - 1) // T
        for i in range(self.nx):
            for by, bz in ti.ndrange((0, Gy), (0, Gz)):
                y0 = by * T
                z0 = bz * T
                ti.block_local(src)
                for j, k in ti.ndrange(T, T):
                    yj = y0 + j
                    zk = z0 + k
                    if yj < self.ny and zk < self.nz:
                        dst[i, zk, yj] = src[i, yj, zk]

    @ti.kernel
    def _stockham_stage_x_r2(self, src: ti.template(), dst: ti.template(), step: int, inverse: int):
        half = step // 2
        sign = ti.cast(inverse, self.dtype)
        for y, z in ti.ndrange(self.ny, self.nz):
            for g in range(self.nx // step):
                base = g * step
                for k in range(half):
                    i0 = base + k
                    i1 = i0 + half
                    a = src[i0, y, z]
                    b = src[i1, y, z]
                    W = self.nx // step
                    idx = (k * W) % (self.nx // 2)
                    wc = self.twiddle_cos_x[idx]
                    ws = self.twiddle_sin_x[idx] * sign
                    b = ti.Vector([b[0] * wc - b[1] * ws, b[0] * ws + b[1] * wc])
                    dst[i0, y, z] = a + b
                    dst[i1, y, z] = a - b

    @ti.kernel
    def _stockham_stage_y_r2(self, src: ti.template(), dst: ti.template(), step: int, inverse: int):
        half = step // 2
        sign = ti.cast(inverse, self.dtype)
        for x, z in ti.ndrange(self.nx, self.nz):
            for g in range(self.ny // step):
                base = g * step
                for k in range(half):
                    i0 = base + k
                    i1 = i0 + half
                    a = src[x, i0, z]
                    b = src[x, i1, z]
                    W = self.ny // step
                    idx = (k * W) % (self.ny // 2)
                    wc = self.twiddle_cos_y[idx]
                    ws = self.twiddle_sin_y[idx] * sign
                    b = ti.Vector([b[0] * wc - b[1] * ws, b[0] * ws + b[1] * wc])
                    dst[x, i0, z] = a + b
                    dst[x, i1, z] = a - b

    @ti.kernel
    def _stockham_stage_z_r2(self, src: ti.template(), dst: ti.template(), step: int, inverse: int):
        half = step // 2
        sign = ti.cast(inverse, self.dtype)
        for x, y in ti.ndrange(self.nx, self.ny):
            for g in range(self.nz // step):
                base = g * step
                for k in range(half):
                    i0 = base + k
                    i1 = i0 + half
                    a = src[x, y, i0]
                    b = src[x, y, i1]
                    W = self.nz // step
                    idx = (k * W) % (self.nz // 2)
                    wc = self.twiddle_cos_z[idx]
                    ws = self.twiddle_sin_z[idx] * sign
                    b = ti.Vector([b[0] * wc - b[1] * ws, b[0] * ws + b[1] * wc])
                    dst[x, y, i0] = a + b
                    dst[x, y, i1] = a - b

    @ti.kernel
    def _stockham_stage_x_r4(self, src: ti.template(), dst: ti.template(), step: int, inverse: int):
        q = step // 4
        sign = ti.cast(inverse, self.dtype)
        ti.loop_config(block_dim=self.block_dim)
        for y, z in ti.ndrange(self.ny, self.nz):
            for g in range(self.nx // step):
                base = g * step
                for k in range(q):
                    i0 = base + k
                    i1 = i0 + q
                    i2 = i1 + q
                    i3 = i2 + q
                    W = self.nx // step
                    w1 = (k * W) % (self.nx // 2)
                    w2 = (2 * k * W) % (self.nx // 2)
                    w3 = (3 * k * W) % (self.nx // 2)
                    a = src[i0, y, z]
                    b = src[i1, y, z]
                    c = src[i2, y, z]
                    d = src[i3, y, z]
                    b = ti.Vector(
                        [
                            b[0] * self.twiddle_cos_x[w1] - b[1] * self.twiddle_sin_x[w1] * sign,
                            b[0] * self.twiddle_sin_x[w1] * sign + b[1] * self.twiddle_cos_x[w1],
                        ]
                    )
                    c = ti.Vector(
                        [
                            c[0] * self.twiddle_cos_x[w2] - c[1] * self.twiddle_sin_x[w2] * sign,
                            c[0] * self.twiddle_sin_x[w2] * sign + c[1] * self.twiddle_cos_x[w2],
                        ]
                    )
                    d = ti.Vector(
                        [
                            d[0] * self.twiddle_cos_x[w3] - d[1] * self.twiddle_sin_x[w3] * sign,
                            d[0] * self.twiddle_sin_x[w3] * sign + d[1] * self.twiddle_cos_x[w3],
                        ]
                    )
                    t0 = a + c
                    t1 = a - c
                    t2 = b + d
                    t3 = self._mul_by_mi((b - d) * (-sign))  # sign = -1 forward, +1 inverse
                    dst[i0, y, z] = t0 + t2
                    dst[i1, y, z] = t1 + t3
                    dst[i2, y, z] = t0 - t2
                    dst[i3, y, z] = t1 - t3

    @ti.kernel
    def _stockham_stage_y_r4(self, src: ti.template(), dst: ti.template(), step: int, inverse: int):
        q = step // 4
        sign = ti.cast(inverse, self.dtype)
        ti.loop_config(block_dim=self.block_dim)
        for x, z in ti.ndrange(self.nx, self.nz):
            for g in range(self.ny // step):
                base = g * step
                for k in range(q):
                    i0 = base + k
                    i1 = i0 + q
                    i2 = i1 + q
                    i3 = i2 + q
                    W = self.ny // step
                    w1 = (k * W) % (self.ny // 2)
                    w2 = (2 * k * W) % (self.ny // 2)
                    w3 = (3 * k * W) % (self.ny // 2)
                    a = src[x, i0, z]
                    b = src[x, i1, z]
                    c = src[x, i2, z]
                    d = src[x, i3, z]
                    b = ti.Vector(
                        [
                            b[0] * self.twiddle_cos_y[w1] - b[1] * self.twiddle_sin_y[w1] * sign,
                            b[0] * self.twiddle_sin_y[w1] * sign + b[1] * self.twiddle_cos_y[w1],
                        ]
                    )
                    c = ti.Vector(
                        [
                            c[0] * self.twiddle_cos_y[w2] - c[1] * self.twiddle_sin_y[w2] * sign,
                            c[0] * self.twiddle_sin_y[w2] * sign + c[1] * self.twiddle_cos_y[w2],
                        ]
                    )
                    d = ti.Vector(
                        [
                            d[0] * self.twiddle_cos_y[w3] - d[1] * self.twiddle_sin_y[w3] * sign,
                            d[0] * self.twiddle_sin_y[w3] * sign + d[1] * self.twiddle_cos_y[w3],
                        ]
                    )
                    t0 = a + c
                    t1 = a - c
                    t2 = b + d
                    t3 = self._mul_by_mi((b - d) * (-sign))  # sign = -1 forward, +1 inverse
                    dst[x, i0, z] = t0 + t2
                    dst[x, i1, z] = t1 + t3
                    dst[x, i2, z] = t0 - t2
                    dst[x, i3, z] = t1 - t3

    @ti.kernel
    def _stockham_stage_z_r4(self, src: ti.template(), dst: ti.template(), step: int, inverse: int):
        q = step // 4
        sign = ti.cast(inverse, self.dtype)
        ti.loop_config(block_dim=self.block_dim)
        for x, y in ti.ndrange(self.nx, self.ny):
            for g in range(self.nz // step):
                base = g * step
                ti.block_local(src)
                for k in range(q):
                    i0 = base + k
                    i1 = i0 + q
                    i2 = i1 + q
                    i3 = i2 + q
                    W = self.nz // step
                    w1 = (k * W) % (self.nz // 2)
                    w2 = (2 * k * W) % (self.nz // 2)
                    w3 = (3 * k * W) % (self.nz // 2)
                    a = src[x, y, i0]
                    b = src[x, y, i1]
                    c = src[x, y, i2]
                    d = src[x, y, i3]
                    b = ti.Vector(
                        [
                            b[0] * self.twiddle_cos_z[w1] - b[1] * self.twiddle_sin_z[w1] * sign,
                            b[0] * self.twiddle_sin_z[w1] * sign + b[1] * self.twiddle_cos_z[w1],
                        ]
                    )
                    c = ti.Vector(
                        [
                            c[0] * self.twiddle_cos_z[w2] - c[1] * self.twiddle_sin_z[w2] * sign,
                            c[0] * self.twiddle_sin_z[w2] * sign + c[1] * self.twiddle_cos_z[w2],
                        ]
                    )
                    d = ti.Vector(
                        [
                            d[0] * self.twiddle_cos_z[w3] - d[1] * self.twiddle_sin_z[w3] * sign,
                            d[0] * self.twiddle_sin_z[w3] * sign + d[1] * self.twiddle_cos_z[w3],
                        ]
                    )
                    t0 = a + c
                    t1 = a - c
                    t2 = b + d
                    t3 = self._mul_by_mi((b - d) * (-sign))  # sign = -1 forward, +1 inverse
                    dst[x, y, i0] = t0 + t2
                    dst[x, y, i1] = t1 + t3
                    dst[x, y, i2] = t0 - t2
                    dst[x, y, i3] = t1 - t3

    @ti.kernel
    def _stockham_stage_x_r4_write_xz(
        self, src: ti.template(), dst_xz: ti.template(), step: int, inverse: int
    ):
        """X radix-4 stage reading (x, y, z) and writing transposed (z, y, x)."""
        q = step // 4
        sign = ti.cast(inverse, self.dtype)
        ti.loop_config(block_dim=self.block_dim)
        for y, z in ti.ndrange(self.ny, self.nz):
            for g in range(self.nx // step):
                base = g * step
                for k in range(q):
                    i0 = base + k
                    i1 = i0 + q
                    i2 = i1 + q
                    i3 = i2 + q

                    W = self.nx // step
                    w1 = (k * W) % (self.nx // 2)
                    w2 = (2 * k * W) % (self.nx // 2)
                    w3 = (3 * k * W) % (self.nx // 2)

                    a = src[i0, y, z]
                    b = src[i1, y, z]
                    c = src[i2, y, z]
                    d = src[i3, y, z]

                    b = ti.Vector(
                        [
                            b[0] * self.twiddle_cos_x[w1] - b[1] * self.twiddle_sin_x[w1] * sign,
                            b[0] * self.twiddle_sin_x[w1] * sign + b[1] * self.twiddle_cos_x[w1],
                        ]
                    )
                    c = ti.Vector(
                        [
                            c[0] * self.twiddle_cos_x[w2] - c[1] * self.twiddle_sin_x[w2] * sign,
                            c[0] * self.twiddle_sin_x[w2] * sign + c[1] * self.twiddle_cos_x[w2],
                        ]
                    )
                    d = ti.Vector(
                        [
                            d[0] * self.twiddle_cos_x[w3] - d[1] * self.twiddle_sin_x[w3] * sign,
                            d[0] * self.twiddle_sin_x[w3] * sign + d[1] * self.twiddle_cos_x[w3],
                        ]
                    )

                    t0 = a + c
                    t1 = a - c
                    t2 = b + d
                    t3 = self._mul_by_mi((b - d) * (-sign))  # sign = -1 forward, +1 inverse

                    dst_xz[z, y, i0] = t0 + t2
                    dst_xz[z, y, i1] = t1 + t3
                    dst_xz[z, y, i2] = t0 - t2
                    dst_xz[z, y, i3] = t1 - t3

    @ti.kernel
    def _stockham_stage_y_r4_read_xz(
        self, src_xz: ti.template(), dst: ti.template(), step: int, inverse: int
    ):
        """Y radix-4 stage on the transposed (z, y, x) layout."""
        q = step // 4
        sign = ti.cast(inverse, self.dtype)

        ti.loop_config(block_dim=self.block_dim)
        for z, x in ti.ndrange(self.nz, self.nx):
            for g in range(self.ny // step):
                base = g * step
                for k in range(q):
                    i0 = base + k
                    i1 = i0 + q
                    i2 = i1 + q
                    i3 = i2 + q

                    W = self.ny // step
                    w1 = (k * W) % (self.ny // 2)
                    w2 = (2 * k * W) % (self.ny // 2)
                    w3 = (3 * k * W) % (self.ny // 2)

                    a = src_xz[z, i0, x]
                    b = src_xz[z, i1, x]
                    c = src_xz[z, i2, x]
                    d = src_xz[z, i3, x]

                    b = ti.Vector(
                        [
                            b[0] * self.twiddle_cos_y[w1] - b[1] * self.twiddle_sin_y[w1] * sign,
                            b[0] * self.twiddle_sin_y[w1] * sign + b[1] * self.twiddle_cos_y[w1],
                        ]
                    )
                    c = ti.Vector(
                        [
                            c[0] * self.twiddle_cos_y[w2] - c[1] * self.twiddle_sin_y[w2] * sign,
                            c[0] * self.twiddle_sin_y[w2] * sign + c[1] * self.twiddle_cos_y[w2],
                        ]
                    )
                    d = ti.Vector(
                        [
                            d[0] * self.twiddle_cos_y[w3] - d[1] * self.twiddle_sin_y[w3] * sign,
                            d[0] * self.twiddle_sin_y[w3] * sign + d[1] * self.twiddle_cos_y[w3],
                        ]
                    )

                    t0 = a + c
                    t1 = a - c
                    t2 = b + d
                    t3 = self._mul_by_mi((b - d) * (-sign))  # sign = -1 forward, +1 inverse

                    dst[z, i0, x] = t0 + t2
                    dst[z, i1, x] = t1 + t3
                    dst[z, i2, x] = t0 - t2
                    dst[z, i3, x] = t1 - t3

    @ti.kernel
    def _stockham_stage_y_r2_read_xz(
        self, src_xz: ti.template(), dst: ti.template(), step: int, inverse: int
    ):
        """Y radix-2 stage on the transposed (z, y, x) layout."""
        half = step // 2
        sign = ti.cast(inverse, self.dtype)
        for z, x in ti.ndrange(self.nz, self.nx):
            for g in range(self.ny // step):
                base = g * step
                for k in range(half):
                    i0 = base + k
                    i1 = i0 + half
                    a = src_xz[z, i0, x]
                    b = src_xz[z, i1, x]
                    W = self.ny // step
                    idx = (k * W) % (self.ny // 2)
                    wc = self.twiddle_cos_y[idx]
                    ws = self.twiddle_sin_y[idx] * sign
                    b = ti.Vector([b[0] * wc - b[1] * ws, b[0] * ws + b[1] * wc])
                    dst[z, i0, x] = a + b
                    dst[z, i1, x] = a - b

    @ti.kernel
    def _transpose_xz_tiled_final(self, src_xz: ti.template(), dst: ti.template()):
        """Transpose (z, y, x) back to (x, y, z)."""
        T = ti.static(self.tile)
        Gx = (self.nx + T - 1) // T
        Gz = (self.nz + T - 1) // T

        for j in range(self.ny):
            for bx, bz in ti.ndrange((0, Gx), (0, Gz)):
                x0 = bx * T
                z0 = bz * T
                ti.block_local(src_xz)
                for i, k in ti.ndrange(T, T):
                    xi = x0 + i
                    zk = z0 + k
                    if xi < self.nx and zk < self.nz:
                        dst[xi, j, zk] = src_xz[zk, j, xi]

    @ti.kernel
    def _stockham_stage_y_r4_xz_to_normal_LAST(
        self,
        src_xz: ti.template(),
        dst: ti.template(),
        step: int,
        inverse: int,
    ):
        """Last Y radix-4 stage: reads (z, y, x), writes (x, y, z)."""

        q = step // 4
        sign = ti.cast(inverse, self.dtype)
        ti.loop_config(block_dim=self.block_dim)
        for z, x in ti.ndrange(self.nz, self.nx):
            for g in range(self.ny // step):
                base = g * step
                for k in range(q):
                    i0 = base + k
                    i1 = i0 + q
                    i2 = i1 + q
                    i3 = i2 + q

                    W = self.ny // step
                    w1 = (k * W) % (self.ny // 2)
                    w2 = (2 * k * W) % (self.ny // 2)
                    w3 = (3 * k * W) % (self.ny // 2)

                    a = src_xz[z, i0, x]
                    b = src_xz[z, i1, x]
                    c = src_xz[z, i2, x]
                    d = src_xz[z, i3, x]

                    b = ti.Vector(
                        [
                            b[0] * self.twiddle_cos_y[w1] - b[1] * self.twiddle_sin_y[w1] * sign,
                            b[0] * self.twiddle_sin_y[w1] * sign + b[1] * self.twiddle_cos_y[w1],
                        ]
                    )
                    c = ti.Vector(
                        [
                            c[0] * self.twiddle_cos_y[w2] - c[1] * self.twiddle_sin_y[w2] * sign,
                            c[0] * self.twiddle_sin_y[w2] * sign + c[1] * self.twiddle_cos_y[w2],
                        ]
                    )
                    d = ti.Vector(
                        [
                            d[0] * self.twiddle_cos_y[w3] - d[1] * self.twiddle_sin_y[w3] * sign,
                            d[0] * self.twiddle_sin_y[w3] * sign + d[1] * self.twiddle_cos_y[w3],
                        ]
                    )

                    t0 = a + c
                    t1 = a - c
                    t2 = b + d
                    t3 = self._mul_by_mi((b - d) * (-sign))  # sign = -1 forward, +1 inverse

                    dst[x, i0, z] = t0 + t2
                    dst[x, i1, z] = t1 + t3
                    dst[x, i2, z] = t0 - t2
                    dst[x, i3, z] = t1 - t3

    def _axis_stockham_r4_old(self, axis: str, src, dst, inverse: int):
        """Run the Stockham stages along one axis; return the buffer holding the result."""
        if axis == "x":
            N = self.nx
            r2 = self._stockham_stage_x_r2
            r4 = self._stockham_stage_x_r4
        elif axis == "y":
            N = self.ny
            r2 = self._stockham_stage_y_r2
            r4 = self._stockham_stage_y_r4
        else:
            N = self.nz
            r2 = self._stockham_stage_z_r2
            r4 = self._stockham_stage_z_r4

        s, d = src, dst
        n = N
        if (n & 3) == 2:
            r2(s, d, 2, inverse)
            s, d = d, s
            n >>= 1

        step = 4
        while step <= N:
            r4(s, d, step, inverse)
            s, d = d, s
            step <<= 2
        return s

    def _axis_stockham_r4(self, axis: str, src, dst, inverse: int, write_transposed: bool = False):
        """Run the Stockham stages along one axis; ``write_transposed`` makes the last stage emit XZ layout."""
        if axis == "x":
            N = self.nx
            r2 = self._stockham_stage_x_r2
            r4 = self._stockham_stage_x_r4
            r4_trans = self._stockham_stage_x_r4_write_xz
        elif axis == "y":
            N = self.ny
            r2 = self._stockham_stage_y_r2
            r4 = self._stockham_stage_y_r4
            r4_trans = None
        else:
            N = self.nz
            r2 = self._stockham_stage_z_r2
            r4 = self._stockham_stage_z_r4
            r4_trans = None

        s, d = src, dst
        n = N

        if (n & 3) == 2:
            r2(s, d, 2, inverse)
            s, d = d, s
            n >>= 1

        step = 4
        stage_count = 0
        while step <= N:
            stage_count += 1
            is_last_stage = step == N

            if is_last_stage and write_transposed and r4_trans is not None:
                r4_trans(s, d, step, inverse)
                s, d = d, s
            else:
                r4(s, d, step, inverse)
                s, d = d, s

            step <<= 2

        # Only the radix-2 peel ran (N == 2): its result is in s, transpose it into d.
        if write_transposed and stage_count == 0 and (N & 3) == 2:
            self._transpose_xz_tiled(s, d)
            return d

        return s

    def _axis_stockham_r4_y_with_writeback(self, src_xz, dst_normal, inverse):
        """Y stages in XZ layout whose last stage writes the normal layout."""
        N = self.ny
        has_r2 = (N & 3) == 2

        # ping-pong buffers, both in XZ layout
        s, d = src_xz, self.buf

        if has_r2:
            self._stockham_stage_y_r2_read_xz(s, d, 2, inverse)
            s, d = d, s

        step = 4
        stage_num = 0
        while step <= N:
            stage_num += 1
            is_last = step == N

            if is_last:
                self._stockham_stage_y_r4_xz_to_normal_LAST(s, dst_normal, step, inverse)
            else:
                self._stockham_stage_y_r4_read_xz(s, d, step, inverse)
                s, d = d, s

            step <<= 2

        # ny == 2: only the radix-2 peel ran; transpose its XZ result back.
        if has_r2 and stage_num == 0:
            self._transpose_xz_tiled_final(s, dst_normal)

    @ti.kernel
    def _axis_z_all_r4(self, src: ti.template(), out: ti.template(), inverse: int):
        ti.loop_config(block_dim=self.block_dim)

        N = self.nz
        sign = ti.cast(inverse, self.dtype)

        if ti.static(self.has_r2_z):
            step2 = 2
            half = 1
            for x, y in ti.ndrange(self.nx, self.ny):
                for g in range(N // step2):
                    i0 = g * step2 + 0
                    i1 = g * step2 + half
                    a = src[x, y, i0]
                    b = src[x, y, i1]
                    wc = self.twiddle_cos_z[0]
                    ws = self.twiddle_sin_z[0] * sign
                    b = ti.Vector([b[0] * wc - b[1] * ws, b[0] * ws + b[1] * wc])
                    self.buf[x, y, i0] = a + b
                    self.buf[x, y, i1] = a - b

        s = 0
        step = 4
        read_buf = self.has_r2_z == 1
        while s < self.r4z:
            q = step // 4
            last = s == self.r4z - 1
            use_sm = self._use_shared(step)

            for x, y in ti.ndrange(self.nx, self.ny):
                if use_sm:
                    ti.block_local(src)
                    ti.block_local(self.buf)
                for g in range(N // step):
                    base = g * step
                    for k in range(q):
                        i0 = base + k
                        i1 = i0 + q
                        i2 = i1 + q
                        i3 = i2 + q

                        W = N // step
                        w1 = (k * W) % (N // 2)
                        w2 = (2 * k * W) % (N // 2)
                        w3 = (3 * k * W) % (N // 2)

                        A0 = self.buf[x, y, i0] if read_buf else src[x, y, i0]
                        A1 = self.buf[x, y, i1] if read_buf else src[x, y, i1]
                        A2 = self.buf[x, y, i2] if read_buf else src[x, y, i2]
                        A3 = self.buf[x, y, i3] if read_buf else src[x, y, i3]

                        w1c = self.twiddle_cos_z[w1]
                        w1s = self.twiddle_sin_z[w1] * sign
                        w2c = self.twiddle_cos_z[w2]
                        w2s = self.twiddle_sin_z[w2] * sign
                        w3c = self.twiddle_cos_z[w3]
                        w3s = self.twiddle_sin_z[w3] * sign

                        B1 = ti.Vector([A1[0] * w1c - A1[1] * w1s, A1[0] * w1s + A1[1] * w1c])
                        B2 = ti.Vector([A2[0] * w2c - A2[1] * w2s, A2[0] * w2s + A2[1] * w2c])
                        B3 = ti.Vector([A3[0] * w3c - A3[1] * w3s, A3[0] * w3s + A3[1] * w3c])

                        t0 = A0 + B2
                        t1 = A0 - B2
                        t2 = B1 + B3
                        t3 = self._mul_by_mi((B1 - B3) * (-sign))  # sign = -1 forward, +1 inverse

                        if last:
                            out[x, y, i0] = t0 + t2
                            out[x, y, i1] = t1 + t3
                            out[x, y, i2] = t0 - t2
                            out[x, y, i3] = t1 - t3
                        else:
                            if read_buf:
                                src[x, y, i0] = t0 + t2
                                src[x, y, i1] = t1 + t3
                                src[x, y, i2] = t0 - t2
                                src[x, y, i3] = t1 - t3
                            else:
                                self.buf[x, y, i0] = t0 + t2
                                self.buf[x, y, i1] = t1 + t3
                                self.buf[x, y, i2] = t0 - t2
                                self.buf[x, y, i3] = t1 - t3

            read_buf = not read_buf
            step <<= 2
            s += 1

    @ti.kernel
    def _axis_x_all_r4_write_xz(self, src: ti.template(), out_xz: ti.template(), inverse: int):
        ti.loop_config(block_dim=self.block_dim)

        N = self.nx
        sign = ti.cast(inverse, self.dtype)

        if ti.static(self.has_r2_x):
            step2 = 2
            half = 1
            for y, z in ti.ndrange(self.ny, self.nz):
                for g in range(N // step2):
                    i0 = g * step2 + 0
                    i1 = g * step2 + half
                    a = src[i0, y, z]
                    b = src[i1, y, z]
                    wc = self.twiddle_cos_x[0]
                    ws = self.twiddle_sin_x[0] * sign
                    b = ti.Vector([b[0] * wc - b[1] * ws, b[0] * ws + b[1] * wc])
                    self.buf[i0, y, z] = a + b
                    self.buf[i1, y, z] = a - b

        # nx == 2: only the radix-2 peel ran; transpose it straight into out_xz.
        if ti.static(self.has_r2_x and self.r4x == 0):
            for y, z in ti.ndrange(self.ny, self.nz):
                for i in range(N):
                    out_xz[z, y, i] = self.buf[i, y, z]

        s = 0
        step = 4
        read_buf = self.has_r2_x == 1
        ZV = ti.static(4)  # z-strip width for coalesced loads; tune {2, 4, 8}
        Gz = (self.nz + ZV - 1) // ZV
        while s < self.r4x:
            q = step // 4
            last = s == self.r4x - 1
            use_sm = self._use_shared(step)

            for y in range(self.ny):
                if use_sm:
                    ti.block_local(src)
                    ti.block_local(self.buf)
                for g in range(N // step):
                    base = g * step
                    for k in range(q):
                        i0 = base + k
                        i1 = i0 + q
                        i2 = i1 + q
                        i3 = i2 + q

                        W = N // step
                        w1 = (k * W) % (N // 2)
                        w2 = (2 * k * W) % (N // 2)
                        w3 = (3 * k * W) % (N // 2)

                        w1c = self.twiddle_cos_x[w1]
                        w1s = self.twiddle_sin_x[w1] * sign
                        w2c = self.twiddle_cos_x[w2]
                        w2s = self.twiddle_sin_x[w2] * sign
                        w3c = self.twiddle_cos_x[w3]
                        w3s = self.twiddle_sin_x[w3] * sign

                        for zblk in range(Gz):
                            z0 = zblk * ZV
                            for dz in range(ZV):
                                z = z0 + dz
                                if z < self.nz:
                                    A0 = self.buf[i0, y, z] if read_buf else src[i0, y, z]
                                    A1 = self.buf[i1, y, z] if read_buf else src[i1, y, z]
                                    A2 = self.buf[i2, y, z] if read_buf else src[i2, y, z]
                                    A3 = self.buf[i3, y, z] if read_buf else src[i3, y, z]

                                    B1 = ti.Vector(
                                        [
                                            A1[0] * w1c - A1[1] * w1s,
                                            A1[0] * w1s + A1[1] * w1c,
                                        ]
                                    )
                                    B2 = ti.Vector(
                                        [
                                            A2[0] * w2c - A2[1] * w2s,
                                            A2[0] * w2s + A2[1] * w2c,
                                        ]
                                    )
                                    B3 = ti.Vector(
                                        [
                                            A3[0] * w3c - A3[1] * w3s,
                                            A3[0] * w3s + A3[1] * w3c,
                                        ]
                                    )

                                    t0 = A0 + B2
                                    t1 = A0 - B2
                                    t2 = B1 + B3
                                    t3 = self._mul_by_mi(
                                        (B1 - B3) * (-sign)
                                    )  # sign = -1 forward, +1 inverse

                                    if last:
                                        # (z, y, x) store: contiguous along x
                                        out_xz[z, y, i0] = t0 + t2
                                        out_xz[z, y, i1] = t1 + t3
                                        out_xz[z, y, i2] = t0 - t2
                                        out_xz[z, y, i3] = t1 - t3
                                    else:
                                        if read_buf:
                                            src[i0, y, z] = t0 + t2
                                            src[i1, y, z] = t1 + t3
                                            src[i2, y, z] = t0 - t2
                                            src[i3, y, z] = t1 - t3
                                        else:
                                            self.buf[i0, y, z] = t0 + t2
                                            self.buf[i1, y, z] = t1 + t3
                                            self.buf[i2, y, z] = t0 - t2
                                            self.buf[i3, y, z] = t1 - t3

            read_buf = not read_buf
            step <<= 2
            s += 1

    @ti.kernel
    def _axis_y_all_r4_read_xz_writeback(
        self, src_xz: ti.template(), out: ti.template(), inverse: int
    ):
        ti.loop_config(block_dim=self.block_dim)

        N = self.ny
        sign = ti.cast(inverse, self.dtype)

        read_buf2 = False
        if ti.static(self.has_r2_y):
            step2 = 2
            half = 1
            for z, x in ti.ndrange(self.nz, self.nx):
                for g in range(N // step2):
                    i0 = g * step2 + 0
                    i1 = g * step2 + half
                    a = src_xz[z, i0, x]
                    b = src_xz[z, i1, x]
                    wc = self.twiddle_cos_y[0]
                    ws = self.twiddle_sin_y[0] * sign
                    b = ti.Vector([b[0] * wc - b[1] * ws, b[0] * ws + b[1] * wc])
                    self.buf2[z, i0, x] = a + b
                    self.buf2[z, i1, x] = a - b
            read_buf2 = True

        # ny == 2: only the radix-2 peel ran; transpose XZ -> normal into out.
        if ti.static(self.has_r2_y and self.r4y == 0):
            for x in range(self.nx):
                for i in range(N):
                    for z in range(self.nz):
                        out[x, i, z] = self.buf2[z, i, x]

        s = 0
        step = 4
        while s < self.r4y:
            q = step // 4
            last = s == self.r4y - 1
            use_sm = self._use_shared(step)

            if not last:
                for z, x in ti.ndrange(self.nz, self.nx):
                    if use_sm:
                        ti.block_local(src_xz)
                        ti.block_local(self.buf2)
                    for g in range(N // step):
                        base = g * step
                        for k in range(q):
                            i0 = base + k
                            i1 = i0 + q
                            i2 = i1 + q
                            i3 = i2 + q

                            W = N // step
                            w1 = (k * W) % (N // 2)
                            w2 = (2 * k * W) % (N // 2)
                            w3 = (3 * k * W) % (N // 2)
                            w1c = self.twiddle_cos_y[w1]
                            w1s = self.twiddle_sin_y[w1] * sign
                            w2c = self.twiddle_cos_y[w2]
                            w2s = self.twiddle_sin_y[w2] * sign
                            w3c = self.twiddle_cos_y[w3]
                            w3s = self.twiddle_sin_y[w3] * sign

                            A0 = self.buf2[z, i0, x] if read_buf2 else src_xz[z, i0, x]
                            A1 = self.buf2[z, i1, x] if read_buf2 else src_xz[z, i1, x]
                            A2 = self.buf2[z, i2, x] if read_buf2 else src_xz[z, i2, x]
                            A3 = self.buf2[z, i3, x] if read_buf2 else src_xz[z, i3, x]

                            B1 = ti.Vector([A1[0] * w1c - A1[1] * w1s, A1[0] * w1s + A1[1] * w1c])
                            B2 = ti.Vector([A2[0] * w2c - A2[1] * w2s, A2[0] * w2s + A2[1] * w2c])
                            B3 = ti.Vector([A3[0] * w3c - A3[1] * w3s, A3[0] * w3s + A3[1] * w3c])

                            t0 = A0 + B2
                            t1 = A0 - B2
                            t2 = B1 + B3
                            t3 = self._mul_by_mi(
                                (B1 - B3) * (-sign)
                            )  # sign = -1 forward, +1 inverse

                            if read_buf2:
                                src_xz[z, i0, x] = t0 + t2
                                src_xz[z, i1, x] = t1 + t3
                                src_xz[z, i2, x] = t0 - t2
                                src_xz[z, i3, x] = t1 - t3
                            else:
                                self.buf2[z, i0, x] = t0 + t2
                                self.buf2[z, i1, x] = t1 + t3
                                self.buf2[z, i2, x] = t0 - t2
                                self.buf2[z, i3, x] = t1 - t3
            else:
                # last stage: z innermost for contiguous (x, y, z) stores
                for x in range(self.nx):
                    for g in range(N // step):
                        base = g * step
                        for k in range(q):
                            i0 = base + k
                            i1 = i0 + q
                            i2 = i1 + q
                            i3 = i2 + q

                            W = N // step
                            w1 = (k * W) % (N // 2)
                            w2 = (2 * k * W) % (N // 2)
                            w3 = (3 * k * W) % (N // 2)
                            w1c = self.twiddle_cos_y[w1]
                            w1s = self.twiddle_sin_y[w1] * sign
                            w2c = self.twiddle_cos_y[w2]
                            w2s = self.twiddle_sin_y[w2] * sign
                            w3c = self.twiddle_cos_y[w3]
                            w3s = self.twiddle_sin_y[w3] * sign

                            for z in range(self.nz):
                                A0 = self.buf2[z, i0, x] if read_buf2 else src_xz[z, i0, x]
                                A1 = self.buf2[z, i1, x] if read_buf2 else src_xz[z, i1, x]
                                A2 = self.buf2[z, i2, x] if read_buf2 else src_xz[z, i2, x]
                                A3 = self.buf2[z, i3, x] if read_buf2 else src_xz[z, i3, x]

                                B1 = ti.Vector(
                                    [
                                        A1[0] * w1c - A1[1] * w1s,
                                        A1[0] * w1s + A1[1] * w1c,
                                    ]
                                )
                                B2 = ti.Vector(
                                    [
                                        A2[0] * w2c - A2[1] * w2s,
                                        A2[0] * w2s + A2[1] * w2c,
                                    ]
                                )
                                B3 = ti.Vector(
                                    [
                                        A3[0] * w3c - A3[1] * w3s,
                                        A3[0] * w3s + A3[1] * w3c,
                                    ]
                                )

                                t0 = A0 + B2
                                t1 = A0 - B2
                                t2 = B1 + B3
                                t3 = self._mul_by_mi(
                                    (B1 - B3) * (-sign)
                                )  # sign = -1 forward, +1 inverse

                                out[x, i0, z] = t0 + t2
                                out[x, i1, z] = t1 + t3
                                out[x, i2, z] = t0 - t2
                                out[x, i3, z] = t1 - t3

            read_buf2 = not read_buf2
            step <<= 2
            s += 1

    def fft3d(self, fld: ti.template()):
        """Forward FFT in place: Z (x,y,z), X writing (z,y,x), Y writing back (x,y,z); optional (-1)^(i+j+k) modulation."""
        if self.dc_centered:
            self.sign_modulate_vec(fld)

        self._axis_z_all_r4(fld, self.buf, inverse=-1)

        self._axis_x_all_r4_write_xz(self.buf, self.buf2, inverse=-1)
        self._axis_y_all_r4_read_xz_writeback(self.buf2, fld, inverse=-1)

        if self.dc_centered:
            self.sign_modulate_vec(fld)

    def ifft3d(self, fld: ti.template()):
        """Inverse FFT in place (normalized by 1/N)."""
        if self.dc_centered:
            self.sign_modulate_vec(fld)

        self._axis_z_all_r4(fld, self.buf, inverse=+1)
        self._axis_x_all_r4_write_xz(self.buf, self.buf2, inverse=+1)
        self._axis_y_all_r4_read_xz_writeback(self.buf2, fld, inverse=+1)

        self.normalize_and_modulate_vec(fld, self.InvN)

    def rfft3d(self, real_src: ti.template(), out_complex: ti.template()):
        """Real-to-complex FFT through the full complex path (no Hermitian packing)."""
        self.real_to_complex(real_src, out_complex)
        self.fft3d(out_complex)

    def irfft3d(self, complex_src: ti.template(), out_real: ti.template()):
        """Complex-to-real inverse FFT: full complex inverse, then the real part."""
        self.ifft3d(complex_src)
        self.complex_to_real(complex_src, out_real)

    @ti.kernel
    def real_to_complex(self, r: ti.template(), c: ti.template()):
        for I in ti.grouped(c):
            c[I] = ti.Vector([ti.cast(r[I], self.dtype), ti.cast(0.0, self.dtype)])

    @ti.kernel
    def complex_to_real(self, c: ti.template(), r: ti.template()):
        for I in ti.grouped(c):
            r[I] = ti.cast(c[I][0], r.dtype)
