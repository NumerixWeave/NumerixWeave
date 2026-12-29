"""The displacement Green preconditioners on x slabs.

The actions of :class:`~tifft.PreCond.Eps_hom.HomogeneousElasticGreenPreconditioner` and
:class:`~tifft.PreCond.Eps_hom_damage.DamageAwareJFFTPreconditioner` for a displacement field whose
grid is shared by several ranks. The displacement operator they belong to has no form on slabs,
because its differences read the neighbouring planes, so the caller gives what the serial classes
take from it: the stiffness and the diagonal. No solver accepts these classes on several ranks.
"""

# No `from __future__ import annotations`: Taichi reads kernel annotations at runtime.

import math

import numpy as np
import taichi as ti
import torch

from tifft.Math.slab_green import check_slab_transform
from tifft.Operators.DisplacementElastic import forward_difference_symbols
from tifft.PreCond.Eps_hom import checked_reference_stiffness, invert_homogeneous_symbol
from tisolvers.linear.base import PreconditionerBase

__all__ = ["SlabElasticGreenPreconditioner", "SlabGreenJacobiPreconditioner"]


def _check_vectors(dims, dtype, *fields):
    # Call it inside the action: a rank that raised before it would leave the others waiting.
    for f in fields:
        if (tuple(f.shape), f.n, f.m, f.dtype) != (dims, 3, 1, dtype):
            raise ValueError(
                f"the slab preconditioner expects 3-vector fields of the slab's extents {dims} "
                "and precision"
            )


@ti.data_oriented
class SlabElasticGreenPreconditioner(PreconditionerBase):
    """``z = K_0^+ r`` with ``K_0 = D^T C_0 D``, inverted mode by mode; the mean of ``z`` is zero.

    ``D`` is the forward difference. The construction, :meth:`rebuild` and :meth:`apply` are
    collectives.

    Args:
        slab: the :class:`~tifft.domains.slab_state.SlabState`.
        fft: a :class:`~tifft.Math.distributed_fft.DistributedFFT` with three or more channels on
            Taichi fields. It stays the caller's.
        spacing: grid spacing along x, y and z.
        C_ref_p2: the reference stiffness in Pattern-2 form, the same on every rank. Use
            :meth:`from_stiffness` for a mean: that of one slab is another reference.
        relative_regularization: as in the serial class.

    Raises:
        SlabStateError: on every rank, when any rank cannot build or the references differ.
    """

    def __init__(self, slab, fft, spacing, C_ref_p2, *, relative_regularization=1.0e-12):
        self.slab = slab
        self.fft = fft
        self.dims = slab.local_dims
        self.spacing = tuple(float(h) for h in spacing)
        self.relative_regularization = float(relative_regularization)
        self.dtype = ti.f32 if fft.dtype == np.float32 else ti.f64
        self.apply_calls = 0
        self._tree = None

        def allocate():
            check_slab_transform(fft, slab.geometry, fft.dtype)
            if len(self.spacing) != 3 or not all(0.0 < h < math.inf for h in self.spacing):
                raise ValueError(f"spacing must be three finite positive values, got {spacing!r}")
            if not 0.0 <= self.relative_regularization < math.inf:
                raise ValueError("relative_regularization must be finite and non-negative")
            self._symbol_real = ti.Matrix.field(3, 3, self.dtype)
            self._symbol_imag = ti.Matrix.field(3, 3, self.dtype)
            builder = ti.FieldsBuilder()
            builder.dense(ti.ijk, slab.spectral_dims).place(self._symbol_real, self._symbol_imag)
            self._tree = builder.finalize()

        slab.build(
            "the fields of the Green preconditioner",
            allocate,
            same=(self.spacing, self.relative_regularization),
        )
        self.rebuild(C_ref_p2)

    @classmethod
    def from_stiffness(cls, slab, fft, spacing, stiffness_p2, *, damage_scale=None, **options):
        """The reference is the mean of ``g C`` over the whole grid. Collective.

        Args:
            stiffness_p2: this rank's voxels, ``(*slab.local_dims, 6, 6)``.
            damage_scale: ``g``, ``slab.local_dims``; ``None`` takes the intact mean.
        """

        def local_sum():
            C = np.asarray(stiffness_p2, dtype=np.float64)
            if C.shape != (*slab.local_dims, 6, 6):
                raise ValueError(f"the stiffness has the shape {C.shape} on {slab.local_dims}")
            if damage_scale is None:
                return C.sum(axis=(0, 1, 2)).ravel()
            g = np.asarray(damage_scale, dtype=np.float64)
            if g.shape != slab.local_dims:
                raise ValueError(f"the damage scale has the shape {g.shape} on {slab.local_dims}")
            return np.einsum("xyz,xyzij->ij", g, C).ravel()

        total = slab.sum(*slab.build("the mean stiffness", local_sum))
        mean = np.array(total).reshape(6, 6) / math.prod(slab.dims)
        return cls(slab, fft, spacing, mean, **options)

    def rebuild(self, C_ref_p2) -> None:
        """Invert the operator of another reference stiffness. Collective.

        When it raises, every rank keeps the operator it had.
        """
        reference = np.array(C_ref_p2, dtype=np.float64)
        real, imag = self.slab.build(
            "the reference Green symbol",
            lambda: self._invert(reference),
            same=reference.tolist(),
        )
        # Only after the ranks have agreed: symbols of two references do not form one operator.
        self._symbol_real.from_numpy(real)
        self._symbol_imag.from_numpy(imag)
        self.reference_p2 = reference

    def _invert(self, C_ref_p2):
        """Real and imaginary part of the inverse at this rank's modes, as host arrays."""
        C, _ = checked_reference_stiffness(C_ref_p2)
        geometry = self.slab.geometry
        real_dtype = torch.float32 if self.dtype == ti.f32 else torch.float64
        x, y, z = forward_difference_symbols(geometry.dims, self.spacing, dtype=real_dtype)
        # The stored order of the modes is (y, z, x).
        modes = self.slab.spectral_dims
        D = torch.stack(
            (
                x[None, None, :].expand(modes),
                y[slice(*geometry.y_range)][:, None, None].expand(modes),
                z[: geometry.nh][None, :, None].expand(modes),
            ),
            dim=-1,
        )
        green_hat = torch.empty((*modes, 3, 3), dtype=D.dtype)
        invert_homogeneous_symbol(
            green_hat, D, C, relative_regularization=self.relative_regularization
        )
        return green_hat.real.contiguous().numpy(), green_hat.imag.contiguous().numpy()

    @ti.kernel
    def _pack(self, real: ti.template(), source: ti.template()):
        for x, y, z in source:
            value = source[x, y, z]
            for i in ti.static(range(3)):
                real[i, x, y, z] = value[i]

    @ti.kernel
    def _multiply(self, spec: ti.template()):
        for a, b, c in self._symbol_real:
            u, v = ti.Vector.zero(self.dtype, 3), ti.Vector.zero(self.dtype, 3)
            for i in ti.static(range(3)):
                u[i] = spec[i, a, b, c, 0]
                v[i] = spec[i, a, b, c, 1]
            gr, gi = self._symbol_real[a, b, c], self._symbol_imag[a, b, c]
            wr, wi = gr @ u - gi @ v, gr @ v + gi @ u
            for i in ti.static(range(3)):
                spec[i, a, b, c, 0] = wr[i]
                spec[i, a, b, c, 1] = wi[i]

    @ti.kernel
    def _unpack(self, out: ti.template(), real: ti.template(), scale: ti.f64):
        for x, y, z in out:
            value = ti.Vector.zero(self.dtype, 3)
            for i in ti.static(range(3)):
                value[i] = scale * real[i, x, y, z]
            out[x, y, z] = value

    def apply(self, z, r) -> None:
        """``z = K_0^+ r``; ``z`` may be ``r``."""
        with self.fft.action():
            _check_vectors(self.dims, self.dtype, z, r)
            self._solve(z, r)

    def _solve(self, z, r) -> None:
        """:meth:`apply` for checked vectors, inside an action of the transform."""
        fft = self.fft
        self._pack(fft.real, r)
        fft.forward(3)
        self._multiply(fft.spectrum)
        fft.inverse(3)
        self._unpack(z, fft.real, fft.inverse_scale)
        self.apply_calls += 1

    def close(self) -> None:
        """Free the symbol; the transform stays open. Idempotent."""
        tree, self._tree = self._tree, None
        if tree is not None:
            tree.destroy()


@ti.data_oriented
class SlabGreenJacobiPreconditioner(PreconditionerBase):
    """``z = J^-1/2 K_0^+ J^-1/2 r`` without its mean over the whole grid.

    :meth:`set_diagonal` gives ``J``, the diagonal of the damaged operator, and has to be called
    after each change of the damage. Every method is a collective.

    Args:
        green: the :class:`SlabElasticGreenPreconditioner` for ``K_0^+``. It stays the caller's.
        diag_floor_relative, diag_floor_absolute, strict_positive: as in the serial class; the
            relative floor refers to the largest entry of the whole grid.
    """

    def __init__(
        self, green, *, diag_floor_relative=1.0e-12, diag_floor_absolute=0.0, strict_positive=True
    ):
        self.green = green
        self.slab = green.slab
        self.dims = green.dims
        self.dtype = green.dtype
        self.diag_floor_relative = float(diag_floor_relative)
        self.diag_floor_absolute = float(diag_floor_absolute)
        self.strict_positive = bool(strict_positive)
        self.floor_value = math.nan
        self.floored_entries = 0
        self.apply_calls = 0
        self.ready = False
        self._tree = None

        def allocate():
            for floor in (self.diag_floor_relative, self.diag_floor_absolute):
                if not 0.0 <= floor < math.inf:
                    raise ValueError("Jacobi floors must be finite and non-negative")
            self._scale, self._work = (ti.Vector.field(3, self.dtype) for _ in range(2))
            builder = ti.FieldsBuilder()
            builder.dense(ti.ijk, self.dims).place(self._scale, self._work)
            self._tree = builder.finalize()

        self.slab.build(
            "the fields of the Green-Jacobi preconditioner",
            allocate,
            same=(self.diag_floor_relative, self.diag_floor_absolute, self.strict_positive),
        )

    def set_diagonal(self, diagonal) -> None:
        """Take ``J`` for this rank's voxels, ``(*slab.local_dims, 3)``. Collective.

        Raises:
            RuntimeError: on every rank, when an entry of any rank is not finite, the largest one
                is not positive, or, with ``strict_positive``, any one is not.
        """
        self.ready = False
        width = np.float32 if self.dtype == ti.f32 else np.float64

        def inspect():
            values = np.asarray(diagonal, dtype=width)
            if values.shape != (*self.dims, 3):
                raise ValueError(f"the diagonal has the shape {values.shape} on {self.dims}")
            finite = np.isfinite(values)
            known = values[finite]
            bounds = (known.max(), -known.min()) if known.size else (-math.inf, -math.inf)
            return values, (np.count_nonzero(~finite), np.count_nonzero(known <= 0.0)), bounds

        values, counts, bounds = self.slab.build("the Jacobi diagonal", inspect)
        invalid, nonpositive = map(int, self.slab.sum(*counts))
        largest, negative_smallest = self.slab.max(*bounds)
        if invalid:
            raise RuntimeError("J-FFT diagonal contains NaN/Inf")
        if (self.strict_positive and nonpositive) or largest <= 0.0:
            raise RuntimeError(
                f"J-FFT diagonal is not positive: min={-negative_smallest:.6e}, max={largest:.6e}"
            )
        floor = max(self.diag_floor_absolute, self.diag_floor_relative * largest)
        if floor <= 0.0:
            floor = float(np.finfo(width).tiny)
        scale = 1.0 / np.sqrt(np.maximum(values, width(floor)))
        self._scale.from_numpy(scale.astype(width))
        self.floor_value = floor
        self.floored_entries = int(self.slab.sum(np.count_nonzero(values < width(floor)))[0])
        self.ready = True

    @ti.kernel
    def _multiply(self, out: ti.template(), source: ti.template()):
        for I in ti.grouped(out):
            out[I] = self._scale[I] * source[I]

    @ti.kernel
    def _sum(self, vector: ti.template()) -> ti.types.vector(3, ti.f64):
        total = ti.Vector.zero(ti.f64, 3)
        for I in ti.grouped(vector):
            total += ti.cast(vector[I], ti.f64)
        return total

    @ti.kernel
    def _subtract(self, vector: ti.template(), x: ti.f64, y: ti.f64, z: ti.f64):
        for I in ti.grouped(vector):
            vector[I] -= ti.Vector([x, y, z])

    def apply(self, z, r) -> None:
        """``z = M^-1 r``; ``z`` may be ``r``."""
        if not self.ready:
            raise RuntimeError(
                "give the Green-Jacobi preconditioner its diagonal before applying it"
            )
        with self.green.fft.action():
            _check_vectors(self.dims, self.dtype, z, r)
            self._multiply(self._work, r)
            self.green._solve(self._work, self._work)
            self._multiply(z, self._work)
        total = self._sum(z)
        voxels = math.prod(self.slab.dims)
        self._subtract(z, *(s / voxels for s in self.slab.sum(*(total[i] for i in range(3)))))
        self.apply_calls += 1

    def close(self) -> None:
        """Free the fields; the Green preconditioner stays open. Idempotent."""
        tree, self._tree = self._tree, None
        self.ready = False
        if tree is not None:
            tree.destroy()
