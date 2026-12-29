"""The mechanical Green projections on x slabs.

The counterpart of :class:`tifft.Math.cufft_fields.MechanicalFieldProjector` for a grid shared by
several ranks: ``T = F^-1[S : F[B]]`` with one of three symbols ``S``. The ordinary projection has
the Green action of the run's ``GOps``: the small-strain one, or the one on the full 3x3 tensor for
finite strain. The reference action inverts the acoustic tensor of a reference medium
(:mod:`tifft.Sim_managers.wiring.reference_green`), and the compatible projection returns symmetric
strain (:mod:`tifft.Sim_managers.wiring.energy_mechanical_projector`).
"""

# No `from __future__ import annotations`: Taichi reads kernel annotations at runtime.

import numpy as np
import taichi as ti

__all__ = ["SlabGreenProjector", "check_slab_transform"]


def check_slab_transform(fft, geometry, dtype) -> None:
    """Raise ``ValueError`` unless ``fft`` transforms three channels of ``dtype`` on Taichi fields
    of ``geometry``."""
    dtype = np.dtype(dtype)
    if fft.geometry != geometry or fft.dtype != dtype or fft.channels < 3:
        raise ValueError(
            f"the slab projection needs 3 channels of {dtype} on {geometry.dims}; "
            f"the transform has {fft.channels} of {fft.dtype} on {fft.geometry.dims}"
        )
    if isinstance(fft.spectrum, np.ndarray):
        raise ValueError(
            f"the slab projection needs Taichi fields; the {fft.backend!r} transforms hold "
            "NumPy arrays"
        )


@ti.data_oriented
class SlabGreenProjector:
    """Applies the Green projections to 3x3 fields of one slab, one tensor row at a time.

    Three channels are enough, which holds a third of the memory of nine:

    - The ordinary projection is ``T_ij = xi_j / |xi|^2 sum_l conj(xi_l) B_il``. Row ``i`` of the
      result reads row ``i`` of the input only, so each row makes its round trip alone.
    - The reference and the compatible projection mix the rows. Both read the input only through
      one vector per mode, ``v = B conj(xi)``, with ``B`` symmetrised first for the compatible
      one. All three rows are transformed and added into ``v`` before the first row of the result
      is written. The two complex vectors of each mode are allocated at the first such call.

    Every method that transforms or reduces is a collective.

    Args:
        sd: a ``SimData`` built with ``slab``. Its symbol fields hold the modes in the order of
            ``fft.spectrum``.
        fft: a :class:`tifft.Math.distributed_fft.DistributedFFT` with three or more channels on
            Taichi fields. It stays the caller's: other actions of the run can share it.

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
        self.calls = 0
        self.stress = ti.Matrix.field(3, 3, self.dtype)
        builder = ti.FieldsBuilder()
        # One block per tensor row. _pack_row reads one row of every voxel; with the nine components
        # of a voxel side by side it would load twice the memory it uses.
        for row in range(3):
            builder.dense(ti.ijk, sd.dims).place(
                *(self.stress.get_scalar_field(row, j) for j in range(3))
            )
        self._trees = [builder.finalize()]
        self._mode_vectors = None

    @ti.kernel
    def _pack_row(self, real: ti.template(), tensor: ti.template(), row: ti.template()):
        for x, y, z in tensor:
            value = tensor[x, y, z]
            for j in ti.static(range(3)):
                real[j, x, y, z] = value[row, j]

    @ti.kernel
    def _green_row(self, spec: ti.template()):
        # The rows do not mix, so the current one goes through the tensor function as row 0.
        for a, b, c in self.sd.Xis:
            re = ti.Matrix.zero(self.dtype, 3, 3)
            im = ti.Matrix.zero(self.dtype, 3, 3)
            for j in ti.static(range(3)):
                re[0, j] = spec[j, a, b, c, 0]
                im[0, j] = spec[j, a, b, c, 1]
            re, im = self.sd.GOps.apply_green(
                self.sd.Xis[a, b, c], self.sd.Xis_imag[a, b, c], re, im
            )
            for j in ti.static(range(3)):
                spec[j, a, b, c, 0] = re[0, j]
                spec[j, a, b, c, 1] = im[0, j]

    @ti.kernel
    def _unpack_row(
        self, out: ti.template(), real: ti.template(), row: ti.template(), scale: ti.f64
    ):
        for x, y, z in out:
            for j in ti.static(range(3)):
                out[x, y, z][row, j] = scale * real[j, x, y, z]

    def apply(self, out, *, sign=1.0):
        """``out = sign * F^-1[G : F[stress]]`` for the tensor in :attr:`stress`."""
        self._apply(out, self.stress, sign)

    def apply_green_field(self, out, vector):
        """``out = F^-1[G : F[vector]]``; ``out`` may be ``vector``."""
        self._apply(out, vector, 1.0)

    def _check_fields(self, *fields):
        # Called inside the action: a rank that raised before it would leave the others waiting.
        for f in fields:
            if (tuple(f.shape), f.n, f.m, f.dtype) != (self.sd.dims, 3, 3, self.dtype):
                raise ValueError(
                    "the slab projection expects 3x3 fields of the slab's extents "
                    f"{self.sd.dims} and precision"
                )

    def _apply(self, out, vector, sign):
        fft = self.fft
        with fft.action():
            self._check_fields(out, vector)
            for row in range(3):
                self._pack_row(fft.real, vector, row)
                fft.forward(3)
                self._green_row(fft.spectrum)
                fft.inverse(3)
                self._unpack_row(out, fft.real, row, sign * fft.inverse_scale)
        self.calls += 1

    @ti.kernel
    def _stress_square(self) -> ti.f64:
        total = ti.f64(0.0)
        for I in ti.grouped(self.stress):
            total += self.stress[I].norm_sqr()
        return total

    def stress_norm_squared(self) -> float:
        """Squared Frobenius norm of :attr:`stress` over the whole grid."""
        return self.sd.slab.sum(self._stress_square())[0]

    @ti.func
    def _symbol(self, a, b, c):
        xr, xi = self.sd.Xis[a, b, c], self.sd.Xis_imag[a, b, c]
        return ti.Vector([xr[0], xr[1], xr[2]]), ti.Vector([xi[0], xi[1], xi[2]])

    @ti.kernel
    def _gather_row(
        self,
        v_real: ti.template(),
        v_imag: ti.template(),
        spec: ti.template(),
        row: ti.template(),
        symmetric: ti.template(),
    ):
        """Add input row ``row`` to ``v = B conj(xi)``; row 0 starts the sum."""
        for a, b, c in v_real:
            xr, xi = self._symbol(a, b, c)
            br, bi = ti.Vector.zero(self.dtype, 3), ti.Vector.zero(self.dtype, 3)
            for j in ti.static(range(3)):
                br[j] = spec[j, a, b, c, 0]
                bi[j] = spec[j, a, b, c, 1]
            vr, vi = ti.Vector.zero(self.dtype, 3), ti.Vector.zero(self.dtype, 3)
            if ti.static(row > 0):
                vr = v_real[a, b, c]
                vi = v_imag[a, b, c]
            dot_r = br.dot(xr) + bi.dot(xi)
            dot_i = bi.dot(xr) - br.dot(xi)
            if ti.static(symmetric):
                # Half of B_mj conj(xi_j) goes to v_m, half of B_mj conj(xi_m) to v_j.
                vr[row] += ti.f64(0.5) * dot_r
                vi[row] += ti.f64(0.5) * dot_i
                for j in ti.static(range(3)):
                    vr[j] += ti.f64(0.5) * (br[j] * xr[row] + bi[j] * xi[row])
                    vi[j] += ti.f64(0.5) * (bi[j] * xr[row] - br[j] * xi[row])
            else:
                vr[row] += dot_r
                vi[row] += dot_i
            v_real[a, b, c] = vr
            v_imag[a, b, c] = vi

    @ti.kernel
    def _solve_modes(self, v_real: ti.template(), v_imag: ti.template(), symbol: ti.template()):
        """``v`` becomes the displacement of its mode, through the symbol's dense 3x3 action."""
        for I in ti.grouped(v_real):
            ur, ui = symbol.displacement_mode(I, v_real[I], v_imag[I])
            v_real[I] = ur
            v_imag[I] = ui

    @ti.kernel
    def _expand_row(
        self,
        spec: ti.template(),
        u_real: ti.template(),
        u_imag: ti.template(),
        row: ti.template(),
        symmetric: ti.template(),
    ):
        """Row ``row`` of ``u (x) xi``, or of its symmetric part."""
        for a, b, c in u_real:
            xr, xi = self._symbol(a, b, c)
            ur, ui = u_real[a, b, c], u_imag[a, b, c]
            for j in ti.static(range(3)):
                re = ur[row] * xr[j] - ui[row] * xi[j]
                im = ur[row] * xi[j] + ui[row] * xr[j]
                if ti.static(symmetric):
                    re = ti.f64(0.5) * (re + ur[j] * xr[row] - ui[j] * xi[row])
                    im = ti.f64(0.5) * (im + ur[j] * xi[row] + ui[j] * xr[row])
                spec[j, a, b, c, 0] = re
                spec[j, a, b, c, 1] = im

    def _open_mode_vectors(self):
        """Two real 3-vectors per mode. Collective at the first call, so all ranks have room."""
        if self._mode_vectors is None:

            def allocate():
                vectors = [ti.Vector.field(3, self.dtype) for _ in range(2)]
                builder = ti.FieldsBuilder()
                builder.dense(ti.ijk, self.sd.Xis.shape).place(*vectors)
                self._trees.append(builder.finalize())
                return vectors

            self._mode_vectors = self.sd.slab.build(
                "the mode vectors of the slab projection", allocate
            )
        return self._mode_vectors

    def _apply_mixed_rows(self, out, vector, symbol, symmetric):
        real, imag = self._open_mode_vectors()
        fft = self.fft
        with fft.action():
            self._check_fields(out, vector)
            if symbol.sd is not self.sd:
                raise ValueError("the slab projection expects a symbol for its own state")
            for row in range(3):
                self._pack_row(fft.real, vector, row)
                fft.forward(3)
                self._gather_row(real, imag, fft.spectrum, row, symmetric)
            self._solve_modes(real, imag, symbol)
            for row in range(3):
                self._expand_row(fft.spectrum, real, imag, row, symmetric)
                fft.inverse(3)
                self._unpack_row(out, fft.real, row, fft.inverse_scale)
        self.calls += 1

    def apply_reference(self, out, vector, reference):
        """``out = Gamma0(C_ref) vector`` for an assembled reference medium of this state.

        ``out`` may be ``vector``.
        """
        self._apply_mixed_rows(out, vector, reference, False)

    def apply_compatible(self, out, vector, symbol):
        """The symmetric, zero-mean, compatible part of ``vector``; ``out`` may be ``vector``."""
        self._apply_mixed_rows(out, vector, symbol, True)

    def local_probe_workspace(self):
        """Refused: its consumers take rank-local means."""
        raise NotImplementedError("the tangent probe is not available on x slabs")

    def close(self):
        """Free the fields of the projection; the transform stays open. Idempotent."""
        while self._trees:
            self._trees.pop().destroy()
        self.stress = self._mode_vectors = None
