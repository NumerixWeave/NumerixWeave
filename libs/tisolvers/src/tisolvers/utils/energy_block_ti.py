"""Device-resident mixed mechanics/damage vectors for energy optimizers.

Entry point: :class:`TaichiEnergyBlockVector`. Only scalar reductions reach
the host; the compatible-strain projector is injected by the application.
"""

# No ``from __future__ import annotations``: Taichi 1.7.4 rejects
# stringified ``ti.template()`` annotations.

import math
from collections.abc import Callable

import taichi as ti

from .backend import coefficient_kernel, is_cpu_arch, resolve_reduce_dtype
from .collective import CollectiveSpace, admit_space, agree_solve_options
from .energy_block import EnergyBlockNorms, EnergyBlockVector, EnergyVectorSpace
from .layout import Layout
from .reductions import fast_math_enabled, finite_as, fold_block_count, kahan_fold_into

_MIN_PARTIALS = 64
_MAX_PARTIALS = 4096
_TARGET_CHUNK = 1024
_CPU_STRIDE = 16


@ti.data_oriented
class TaichiEnergyBlockVector(EnergyBlockVector):
    """Persistent symmetric-tensor/scalar mixed vector over existing device fields.

    Operations are allocation-free after construction. ``projector(out, inp)``
    receives distinct 3x3 matrix fields and must not copy them to the host.

    ``collective`` is a :class:`~tisolvers.utils.collective.CollectiveSpace` of the scalar grid
    layout with the fields' dtype. The weights, products, maxima, finite tests and bound tests
    then cover owned entries only, and the weighted sums and the total weight are each summed over
    the ranks before the division. On several ranks the constructor makes no collective call: the
    first reduction of a vector compares the metric between the ranks and sums the weights, which
    are read once. A rank may own no entry, or only entries of weight zero. The projector is the
    caller's collective. Entries that a rank does not own are updated from what it stored there.
    """

    #: See :class:`~tisolvers.damage.base.ConstrainedDamageBase`.
    ROUTES_COLLECTIVE_SPACE = True

    def __init__(
        self,
        mechanical,
        damage,
        weights,
        *,
        space: EnergyVectorSpace,
        projector: Callable[[object, object], None],
        collective: CollectiveSpace | None = None,
    ) -> None:
        shape = tuple(int(v) for v in mechanical.shape)
        if not shape or tuple(int(v) for v in damage.shape) != shape:
            raise ValueError("mechanical and damage fields must share a nonempty grid shape")
        if tuple(int(v) for v in weights.shape) != shape:
            raise ValueError("voxel weights must share the mixed-vector grid shape")
        if getattr(mechanical, "m", None) != 3 or getattr(mechanical, "n", None) != 3:
            raise ValueError("mechanical field must contain 3x3 tensors")
        if mechanical.dtype != damage.dtype or damage.dtype != weights.dtype:
            raise ValueError("mechanical, damage, and weight fields must share a dtype")
        if space.tensor_convention != "symmetric_tensor_3x3":
            raise ValueError("TaichiEnergyBlockVector requires symmetric_tensor_3x3 storage")
        if not callable(projector):
            raise TypeError("projector must be callable")

        self.mechanical = mechanical
        self.damage = damage
        self.weights = weights
        self.space = space
        self._projector = projector
        self._dtype = damage.dtype
        self._reduce_dtype = resolve_reduce_dtype(self._dtype)
        self._shape = shape
        self._ndim = len(shape)
        if self._ndim > 3:
            raise ValueError("energy vectors currently support one to three grid dimensions")
        reductions, self._deferred_error = admit_space(
            self, Layout.scalar(self._ndim, shape), self._dtype, None, collective
        )
        self.collective = collective
        self._distributed = reductions.world_size() > 1
        # The ownership test only where it changes a result; else the kernels are the serial ones.
        self._owned_only = collective is not None and (
            self._distributed or collective.excludes_entries
        )
        self._dims3 = (*shape, 1, 1, 1)[:3]
        self._total_elements = math.prod(shape)

        partials = _MIN_PARTIALS
        while partials < _MAX_PARTIALS and self._total_elements // partials > _TARGET_CHUNK:
            partials *= 2
        self._num_partials = partials
        self._partial_chunk = max(1, (self._total_elements + partials - 1) // partials)
        self._partial_map_cpu = is_cpu_arch()
        self._partial_stride = _CPU_STRIDE if self._partial_map_cpu else 1
        # Guard the Kahan fold under fast math (lesson L396).
        self._fold_guarded = fast_math_enabled()

        self._mechanical_scratch = ti.Matrix.field(3, 3, self._dtype, shape=shape)
        self._partials = ti.field(
            self._reduce_dtype,
            shape=(3, self._num_partials * self._partial_stride),
        )
        self._fold_blocks = ti.field(
            self._reduce_dtype, shape=(2, fold_block_count(self._num_partials))
        )
        self._scalar = ti.field(self._reduce_dtype, shape=())
        self._compensation = ti.field(self._reduce_dtype, shape=())
        self._invalid = ti.field(ti.i32, shape=())
        self._total_weight = None
        if not self._distributed:
            self._weigh()

    def _admit(self) -> None:
        """Before the first reduction on several ranks: compare the metric, sum the weights."""
        if self._total_weight is not None:
            return
        agree_solve_options(
            self.collective,
            type(self).__name__,
            self._reduce_dtype,
            self._deferred_error,
            {
                "metric_id": self.space.metric_id,
                "strain_scale": self.space.strain_scale,
                "energy_density_scale": self.space.energy_density_scale,
            },
            what=type(self).__name__,
        )
        self._weigh()

    def _weigh(self) -> None:
        self._accumulate_weight_partials()
        self._fold_sum(0)
        self._sum_over_ranks()
        total = float(self._scalar[None])
        if not math.isfinite(total) or total <= 0.0:
            raise ValueError("voxel weights must be finite, nonnegative, and have positive sum")
        self._validate_weights()
        self._total_weight = total

    def _sum_over_ranks(self) -> None:
        if self._distributed:
            self.collective.sum_scalars((self._scalar,))

    def _any_invalid(self) -> bool:
        """Whether the last test failed, on several ranks on any of them."""
        if not self._distributed:
            return int(self._invalid[None]) != 0
        self._flag_to_scalar()
        self.collective.max_scalars((self._scalar,))
        return float(self._scalar[None]) > 0.0

    @ti.kernel
    def _flag_to_scalar(self):
        self._scalar[None] = self._invalid[None]

    @ti.func
    def _skips(self, index) -> ti.i32:
        """1 for an entry that this rank stores but does not own."""
        skip = 0
        if ti.static(self._owned_only):
            skip = 1 - self.collective._is_owned(index)
        return skip

    @ti.func
    def _linear_index(self, index) -> ti.i32:
        linear = 0
        if ti.static(self._ndim == 1):
            linear = index[0]
        elif ti.static(self._ndim == 2):
            linear = index[0] * ti.static(self._dims3[1]) + index[1]
        else:
            linear = (index[0] * ti.static(self._dims3[1]) + index[1]) * ti.static(
                self._dims3[2]
            ) + index[2]
        return linear

    @ti.func
    def _partial_slot(self, linear: ti.i32) -> ti.i32:
        slot = 0
        if ti.static(self._partial_map_cpu):
            slot = (linear // ti.static(self._partial_chunk)) * ti.static(self._partial_stride)
        else:
            slot = (linear % ti.static(self._num_partials)) * ti.static(self._partial_stride)
        return slot

    @ti.kernel
    def _accumulate_weight_partials(self):
        for p in range(ti.static(self._num_partials)):
            self._partials[0, p * ti.static(self._partial_stride)] = 0.0
        for index in ti.grouped(self.weights):
            if self._skips(index):
                continue
            value = ti.cast(self.weights[index], self._reduce_dtype)
            ti.atomic_add(
                self._partials[0, self._partial_slot(self._linear_index(index))],
                value,
            )

    @ti.kernel
    def _fold_sum(self, lane: ti.i32):
        kahan_fold_into(
            self._scalar,
            self._compensation,
            self._partials,
            lane,
            ti.static(self._num_partials),
            ti.static(self._partial_stride),
            lane,
            ti.static(self._fold_guarded),
            self._reduce_dtype,
            self._fold_blocks,
        )

    @ti.kernel
    def _fold_max(self, out: ti.template(), lane: ti.i32):
        out[None] = 0.0
        ti.loop_config(serialize=True)
        for p in range(ti.static(self._num_partials)):
            out[None] = ti.max(
                out[None],
                self._partials[lane, p * ti.static(self._partial_stride)],
            )

    @ti.kernel
    def _validate_weights_kernel(self):
        self._invalid[None] = 0
        for index in ti.grouped(self.weights):
            if self._skips(index):
                continue
            value = self.weights[index]
            if value < 0.0 or not finite_as(value, self._dtype):
                self._invalid[None] = 1

    def _validate_weights(self) -> None:
        self._validate_weights_kernel()
        if self._any_invalid():
            raise ValueError("voxel weights must be finite and nonnegative")

    @ti.kernel
    def _copy_kernel(self, mechanical: ti.template(), damage: ti.template()):
        for index in ti.grouped(self.mechanical):
            self.mechanical[index] = mechanical[index]
            self.damage[index] = damage[index]

    def copy_from(self, other: EnergyBlockVector) -> None:
        self.require_compatible(other)
        self._copy_kernel(other.mechanical, other.damage)

    @ti.kernel
    def _zero_kernel(self):
        for index in ti.grouped(self.mechanical):
            self.mechanical[index] = ti.Matrix.zero(self._dtype, 3, 3)
            self.damage[index] = 0.0

    def zero(self) -> None:
        self._zero_kernel()

    @coefficient_kernel(dtype=lambda self: self._dtype)
    def _axpy_kernel(
        self,
        alpha: float,
        mechanical: ti.template(),
        damage: ti.template(),
    ):
        for index in ti.grouped(self.mechanical):
            self.mechanical[index] += alpha * mechanical[index]
            self.damage[index] += alpha * damage[index]

    def axpy(self, alpha: float, other: EnergyBlockVector) -> None:
        self.require_compatible(other)
        if not math.isfinite(alpha):
            raise ValueError("axpy coefficient must be finite")
        self._axpy_kernel(float(alpha), other.mechanical, other.damage)

    @coefficient_kernel(dtype=lambda self: self._dtype)
    def _scale_kernel(self, alpha: float):
        for index in ti.grouped(self.mechanical):
            self.mechanical[index] *= alpha
            self.damage[index] *= alpha

    def scale(self, alpha: float) -> None:
        if not math.isfinite(alpha):
            raise ValueError("scale coefficient must be finite")
        self._scale_kernel(float(alpha))

    @ti.kernel
    def _dot_partials(self, mechanical: ti.template(), damage: ti.template()):
        for p in range(ti.static(self._num_partials)):
            self._partials[0, p * ti.static(self._partial_stride)] = 0.0
        for index in ti.grouped(self.mechanical):
            if self._skips(index):
                continue
            mechanical_dot = ti.cast(0.0, self._reduce_dtype)
            for i, j in ti.static(ti.ndrange(3, 3)):
                mechanical_dot += ti.cast(
                    self.mechanical[index][i, j] * mechanical[index][i, j],
                    self._reduce_dtype,
                )
            local = ti.cast(self.weights[index], self._reduce_dtype) * (
                mechanical_dot + ti.cast(self.damage[index] * damage[index], self._reduce_dtype)
            )
            ti.atomic_add(
                self._partials[0, self._partial_slot(self._linear_index(index))],
                local,
            )

    def dot(self, other: EnergyBlockVector) -> float:
        self.require_compatible(other)
        self._admit()
        self._dot_partials(other.mechanical, other.damage)
        self._fold_sum(0)
        self._sum_over_ranks()
        return float(self._scalar[None]) / self._total_weight

    def rms_norm(self) -> float:
        squared = self.dot(self)
        if not math.isfinite(squared) or squared < 0.0:
            return float("nan")
        return math.sqrt(squared)

    @ti.kernel
    def _max_partials(self):
        for lane, p in ti.ndrange(2, ti.static(self._num_partials)):
            self._partials[lane, p * ti.static(self._partial_stride)] = 0.0
        for index in ti.grouped(self.mechanical):
            if self._skips(index):
                continue
            mechanical_max = ti.cast(0.0, self._reduce_dtype)
            for i, j in ti.static(ti.ndrange(3, 3)):
                mechanical_max = ti.max(
                    mechanical_max,
                    ti.cast(ti.abs(self.mechanical[index][i, j]), self._reduce_dtype),
                )
            slot = self._partial_slot(self._linear_index(index))
            ti.atomic_max(self._partials[0, slot], mechanical_max)
            ti.atomic_max(
                self._partials[1, slot],
                ti.cast(ti.abs(self.damage[index]), self._reduce_dtype),
            )

    def block_max_norms(self) -> EnergyBlockNorms:
        self._admit()
        largest = (self._scalar, self._compensation)
        self._max_partials()
        for lane, out in enumerate(largest):
            self._fold_max(out, lane)
        if self._distributed:
            self.collective.max_scalars(largest)
        return EnergyBlockNorms(*(float(out[None]) for out in largest))

    @ti.func
    def _entry_finite(self, index):
        ok = finite_as(self.damage[index], self._dtype)
        for i, j in ti.static(ti.ndrange(3, 3)):
            ok = ok and finite_as(self.mechanical[index][i, j], self._dtype)
        return ok

    @ti.kernel
    def _all_finite_kernel(self):
        self._invalid[None] = 0
        for index in ti.grouped(self.mechanical):
            if not self._skips(index) and not self._entry_finite(index):
                self._invalid[None] = 1

    def all_finite(self) -> bool:
        self._admit()
        self._all_finite_kernel()
        return not self._any_invalid()

    @ti.kernel
    def _copy_projected_mechanics(self):
        for index in ti.grouped(self.mechanical):
            self.mechanical[index] = self._mechanical_scratch[index]

    def project_mechanics(self) -> None:
        self._projector(self._mechanical_scratch, self.mechanical)
        self._copy_projected_mechanics()

    @ti.kernel
    def _project_damage_checked(
        self,
        lower: ti.template(),
        upper: ti.template(),
        check: ti.template(),
        clip: ti.template(),
    ) -> ti.i32:
        """Test the owned damage and bounds, and clip where the test passed; each on request."""
        self._invalid[None] = 0
        if ti.static(check):
            for index in ti.grouped(self.damage):
                if self._skips(index):
                    continue
                value = self.damage[index]
                lo = lower[index]
                hi = upper[index]
                if (
                    not finite_as(value, self._dtype)
                    or not finite_as(lo, lower.dtype)
                    or not finite_as(hi, upper.dtype)
                    or lo > hi
                ):
                    self._invalid[None] = 1

        if ti.static(clip):
            for index in ti.grouped(self.damage):
                if self._invalid[None] == 0:
                    self.damage[index] = ti.min(
                        upper[index], ti.max(lower[index], self.damage[index])
                    )
        return self._invalid[None]

    def project_damage(self, lower, upper) -> None:
        misfit = (
            tuple(int(v) for v in lower.shape) != self._shape
            or tuple(int(v) for v in upper.shape) != self._shape
        )
        if self._distributed:
            # No rank clips unless the test passes on all of them.
            self._admit()
            if misfit:
                self._invalid[None] = 1
            else:
                self._project_damage_checked(lower, upper, True, False)
            invalid = self._any_invalid()
        elif not misfit:
            invalid = self._project_damage_checked(lower, upper, True, True)
        if misfit:
            raise ValueError("damage bounds must share the mixed-vector grid shape")
        if invalid:
            raise ValueError("damage or bounds are nonfinite, or lower exceeds upper")
        if self._distributed:
            self._project_damage_checked(lower, upper, False, True)

    @ti.kernel
    def _apply_damage_mask_kernel(self, mask: ti.template()):
        for index in ti.grouped(self.damage):
            if not mask[index]:
                self.damage[index] = 0.0

    def apply_damage_mask(self, mask) -> None:
        if tuple(int(v) for v in mask.shape) != self._shape:
            raise ValueError("damage mask must share the mixed-vector grid shape")
        self._apply_damage_mask_kernel(mask)
