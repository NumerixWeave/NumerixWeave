# %%
import math

import taichi as ti
import taichi.math as tm


@ti.data_oriented
class RFFT3D:
    """Real-to-complex 3-D FFT, half spectrum along z: ``(nx, ny, nz) <-> (nx, ny, nz//2+1)``.

    Unshifted indexing; power-of-two dims; precomputed bit-reversal and twiddle tables.
    """

    def __init__(self, dims, default_fp=ti.f32, internal_fp=ti.f32):
        self.dims = tuple(dims)
        self.nx, self.ny, self.nz = self.dims
        self.nz_h = self.nz // 2 + 1
        self.dtype = default_fp
        self.idtype = internal_fp
        self.Inorm = 1.0 / (self.nx * self.ny * self.nz)

        self.rev_x = ti.field(dtype=ti.i32, shape=self.nx)
        self.rev_y = ti.field(dtype=ti.i32, shape=self.ny)
        self.rev_z = ti.field(dtype=ti.i32, shape=self.nz)

        # twiddles exp(-i 2 pi k / N), k < N/2
        self.tw_x = ti.Vector.field(2, dtype=self.idtype, shape=self.nx // 2)
        self.tw_y = ti.Vector.field(2, dtype=self.idtype, shape=self.ny // 2)
        self.tw_z = ti.Vector.field(2, dtype=self.idtype, shape=self.nz // 2)

        # two flat buffers so non-cubic transposes work
        self.total_size = self.nx * self.ny * self.nz
        self.buf1_r = ti.field(dtype=self.idtype, shape=self.total_size)
        self.buf1_i = ti.field(dtype=self.idtype, shape=self.total_size)
        self.buf2_r = ti.field(dtype=self.idtype, shape=self.total_size)
        self.buf2_i = ti.field(dtype=self.idtype, shape=self.total_size)

        self.lg_nx = self.nx.bit_length() - 1
        self.lg_ny = self.ny.bit_length() - 1
        self.lg_nz = self.nz.bit_length() - 1

        assert (1 << self.lg_nx) == self.nx, "nx must be a power of 2"
        assert (1 << self.lg_ny) == self.ny, "ny must be a power of 2"
        assert (1 << self.lg_nz) == self.nz, "nz must be a power of 2"

        self._init_tables()

    @ti.func
    def _compute_bit_reverse(self, index: int, n: int) -> int:
        bits = int(tm.log2(n))
        r = 0
        for k in range(bits):
            r = (r << 1) | ((index >> k) & 1)
        return r

    @ti.kernel
    def _init_tables(self):
        for i in range(self.nx):
            self.rev_x[i] = self._compute_bit_reverse(i, self.nx)
        for i in range(self.ny):
            self.rev_y[i] = self._compute_bit_reverse(i, self.ny)
        for i in range(self.nz):
            self.rev_z[i] = self._compute_bit_reverse(i, self.nz)

        pi = math.pi

        for k in range(self.nx // 2):
            ang = -2.0 * pi * ti.cast(k, self.idtype) / self.nx
            self.tw_x[k] = ti.Vector([tm.cos(ang), tm.sin(ang)])

        for k in range(self.ny // 2):
            ang = -2.0 * pi * ti.cast(k, self.idtype) / self.ny
            self.tw_y[k] = ti.Vector([tm.cos(ang), tm.sin(ang)])

        for k in range(self.nz // 2):
            ang = -2.0 * pi * ti.cast(k, self.idtype) / self.nz
            self.tw_z[k] = ti.Vector([tm.cos(ang), tm.sin(ang)])

    @ti.kernel
    def _transpose_cycle(
        self,
        src_r: ti.template(),
        src_i: ti.template(),
        dst_r: ti.template(),
        dst_i: ti.template(),
        d1: int,
        d2: int,
        d3: int,
        lg_d1: int,
        lg_d2: int,
        lg_d3: int,
    ):
        # (d1, d2, d3) -> (d2, d3, d1) by bit shifts (power-of-two dims)

        mask_d3 = d3 - 1
        mask_d2 = d2 - 1

        for I in range(self.total_size):
            # I = i*d2*d3 + j*d3 + k
            k = I & mask_d3
            tmp = I >> lg_d3
            j = tmp & mask_d2
            i = tmp >> lg_d2

            # new_I = j*d3*d1 + k*d1 + i
            new_I = (j << (lg_d3 + lg_d1)) + (k << lg_d1) + i

            dst_r[new_I] = src_r[I]
            dst_i[new_I] = src_i[I]

    @ti.kernel
    def _normalize_linear(self, data_r: ti.template(), data_i: ti.template()):
        for I in range(self.total_size):
            data_r[I] *= self.Inorm
            data_i[I] *= self.Inorm

    @ti.kernel
    def _fft_linear(
        self,
        data_r: ti.template(),
        data_i: ti.template(),
        N: int,
        num_lines: int,
        rev: ti.template(),
        tw: ti.template(),
        inverse: ti.i32,
    ):
        # num_lines independent FFTs of length N, each contiguous in the flat buffer

        for line in range(num_lines):
            offset = line * N

            for i in range(N):
                ri = rev[i]
                if i < ri:
                    idx1 = offset + i
                    idx2 = offset + ri
                    data_r[idx1], data_r[idx2] = data_r[idx2], data_r[idx1]
                    data_i[idx1], data_i[idx2] = data_i[idx2], data_i[idx1]

            step = 2
            while step <= N:
                hs = step // 2
                for i0 in range(N // step):
                    base = i0 * step
                    for j in range(hs):
                        k = j * (N // step)
                        tw_val = tw[k]
                        cr = ti.cast(tw_val[0], self.idtype)
                        sr = ti.cast(tw_val[1], self.idtype) * ti.cast(-inverse, self.idtype)

                        idx_u = offset + base + j
                        idx_b = offset + base + j + hs

                        u_r = data_r[idx_u]
                        u_i = data_i[idx_u]
                        b_r = data_r[idx_b]
                        b_i = data_i[idx_b]

                        v_r = b_r * cr - b_i * sr
                        v_i = b_r * sr + b_i * cr

                        data_r[idx_u] = u_r + v_r
                        data_i[idx_u] = u_i + v_i
                        data_r[idx_b] = u_r - v_r
                        data_i[idx_b] = u_i - v_i

                step *= 2

    @ti.kernel
    def _copy_3d_to_flat(self, src: ti.template(), dst_r: ti.template(), dst_i: ti.template()):
        for i, j, k in ti.ndrange(self.nx, self.ny, self.nz):
            idx = i * (self.ny * self.nz) + j * self.nz + k
            dst_r[idx] = ti.cast(src[i, j, k], self.idtype)
            dst_i[idx] = ti.cast(0.0, self.idtype)

    @ti.kernel
    def _pack_flat_to_half(
        self,
        src_r: ti.template(),
        src_i: ti.template(),
        dst_r: ti.template(),
        dst_i: ti.template(),
    ):
        # src (z, x, y) flat -> dst (x, y, z)
        for x, y, z in ti.ndrange(self.nx, self.ny, self.nz_h):
            src_idx = z * (self.nx * self.ny) + x * self.ny + y
            dst_r[x, y, z] = ti.cast(src_r[src_idx], self.dtype)
            dst_i[x, y, z] = ti.cast(src_i[src_idx], self.dtype)

    @ti.kernel
    def _unpack_half_to_flat_yzx(
        self,
        half_r: ti.template(),
        half_i: ti.template(),
        dst_r: ti.template(),
        dst_i: ti.template(),
    ):
        # half (x, y, z) -> flat full (y, z, x), upper z by Hermitian symmetry
        for x, y, z in ti.ndrange(self.nx, self.ny, self.nz):
            dst_idx = y * (self.nz * self.nx) + z * self.nx + x

            if z <= self.nz // 2:
                dst_r[dst_idx] = ti.cast(half_r[x, y, z], self.idtype)
                dst_i[dst_idx] = ti.cast(half_i[x, y, z], self.idtype)
            else:
                z_m = self.nz - z
                x_m = (self.nx - x) % self.nx
                y_m = (self.ny - y) % self.ny
                dst_r[dst_idx] = ti.cast(half_r[x_m, y_m, z_m], self.idtype)
                dst_i[dst_idx] = ti.cast(-half_i[x_m, y_m, z_m], self.idtype)

    @ti.kernel
    def _copy_flat_to_3d(self, src_r: ti.template(), dst: ti.template()):
        # flat (x, y, z) -> (x, y, z) field
        for i, j, k in ti.ndrange(self.nx, self.ny, self.nz):
            idx = i * (self.ny * self.nz) + j * self.nz + k
            dst[i, j, k] = ti.cast(src_r[idx], dst.dtype)

    @ti.kernel
    def clamp_self_conj(self, Hr: ti.template(), Hi: ti.template()):
        for kx, ky, kz in ti.ndrange(self.nx, self.ny, self.nz_h):
            c0 = (kx == 0) or (self.nx % 2 == 0 and kx == self.nx // 2)
            c1 = (ky == 0) or (self.ny % 2 == 0 and ky == self.ny // 2)
            c2 = (kz == 0) or (self.nz % 2 == 0 and kz == self.nz // 2)
            if c0 and c1 and c2:
                Hi[kx, ky, kz] = ti.cast(0.0, self.dtype)

    def rfftn_scalar(self, real_in: ti.template(), half_r: ti.template(), half_i: ti.template()):
        """Forward RFFT; stages z -> transpose (y,z,x) -> x -> transpose (z,x,y) -> y -> pack."""
        self._copy_3d_to_flat(real_in, self.buf1_r, self.buf1_i)

        self._fft_linear(
            self.buf1_r,
            self.buf1_i,
            self.nz,
            self.nx * self.ny,
            self.rev_z,
            self.tw_z,
            -1,
        )

        self._transpose_cycle(
            self.buf1_r,
            self.buf1_i,
            self.buf2_r,
            self.buf2_i,
            self.nx,
            self.ny,
            self.nz,
            self.lg_nx,
            self.lg_ny,
            self.lg_nz,
        )

        self._fft_linear(
            self.buf2_r,
            self.buf2_i,
            self.nx,
            self.ny * self.nz,
            self.rev_x,
            self.tw_x,
            -1,
        )

        self._transpose_cycle(
            self.buf2_r,
            self.buf2_i,
            self.buf1_r,
            self.buf1_i,
            self.ny,
            self.nz,
            self.nx,
            self.lg_ny,
            self.lg_nz,
            self.lg_nx,
        )

        self._fft_linear(
            self.buf1_r,
            self.buf1_i,
            self.ny,
            self.nz * self.nx,
            self.rev_y,
            self.tw_y,
            -1,
        )

        self._pack_flat_to_half(self.buf1_r, self.buf1_i, half_r, half_i)
        ti.sync()

    def irfftn_scalar(self, half_r: ti.template(), half_i: ti.template(), real_out: ti.template()):
        """Inverse RFFT (normalized by 1/N); stages mirror ``rfftn_scalar``."""
        self._unpack_half_to_flat_yzx(half_r, half_i, self.buf1_r, self.buf1_i)

        self._fft_linear(
            self.buf1_r,
            self.buf1_i,
            self.nx,
            self.ny * self.nz,
            self.rev_x,
            self.tw_x,
            1,
        )

        self._transpose_cycle(
            self.buf1_r,
            self.buf1_i,
            self.buf2_r,
            self.buf2_i,
            self.ny,
            self.nz,
            self.nx,
            self.lg_ny,
            self.lg_nz,
            self.lg_nx,
        )

        self._fft_linear(
            self.buf2_r,
            self.buf2_i,
            self.ny,
            self.nz * self.nx,
            self.rev_y,
            self.tw_y,
            1,
        )

        self._transpose_cycle(
            self.buf2_r,
            self.buf2_i,
            self.buf1_r,
            self.buf1_i,
            self.nz,
            self.nx,
            self.ny,
            self.lg_nz,
            self.lg_nx,
            self.lg_ny,
        )

        self._fft_linear(
            self.buf1_r,
            self.buf1_i,
            self.nz,
            self.nx * self.ny,
            self.rev_z,
            self.tw_z,
            1,
        )

        self._normalize_linear(self.buf1_r, self.buf1_i)

        self._copy_flat_to_3d(self.buf1_r, real_out)
        ti.sync()

    def rfftn_tensor(
        self, Tensor_real: ti.template(), Half_r: ti.template(), Half_i: ti.template()
    ):
        """Forward RFFT of each component of a 3x3 matrix field."""
        for i, j in ti.ndrange(3, 3):
            comp_r = Tensor_real.get_scalar_field(i, j)
            Fr = Half_r.get_scalar_field(i, j)
            Fi = Half_i.get_scalar_field(i, j)
            self.rfftn_scalar(comp_r, Fr, Fi)
            ti.sync()

    def irfftn_tensor(
        self,
        Half_r: ti.template(),
        Half_i: ti.template(),
        Tensor_real_out: ti.template(),
    ):
        """Inverse RFFT of each component; self-conjugate bins are forced real first."""
        for i, j in ti.ndrange(3, 3):
            Fr = Half_r.get_scalar_field(i, j)
            Fi = Half_i.get_scalar_field(i, j)
            self.clamp_self_conj(Fr, Fi)
            out_r = Tensor_real_out.get_scalar_field(i, j)
            self.irfftn_scalar(Fr, Fi, out_r)
            ti.sync()
