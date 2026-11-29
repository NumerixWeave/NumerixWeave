"""Device-resident mixed mechanics/damage vectors for energy optimizers.

Entry point: :class:`TaichiEnergyBlockVector`. Only scalar reductions reach
the host; the compatible-strain projector is injected by the application.
"""

# No ``from __future__ import annotations``: Taichi 1.7.4 rejects
# stringified ``ti.template()`` annotations.

import math
from collections.abc import Callable

import taichi as ti

from .backend import is_cpu_arch, resolve_reduce_dtype
from .energy_block import EnergyBlockNorms, EnergyBlockVector, EnergyVectorSpace
from .reductions import fast_math_enabled, kahan_fold_into

_MIN_PARTIALS = 64
_MAX_PARTIALS = 4096
_TARGET_CHUNK = 1024
_CPU_STRIDE = 16


@ti.data_oriented
class TaichiEnergyBlockVector(EnergyBlockVector):
    """Persistent symmetric-tensor/scalar mixed vector over existing device fields.

    Operations are allocation-free after construction. ``projector(out, inp)``
    receives distinct 3x3 matrix fields and must not copy them to the host.
    """

    def __init__(
        self,
        mechanical,
        damage,
        weights,
        *,
        space: EnergyVectorSpace,
        projector: Callable[[object, object], None],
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
        self._scalar = ti.field(self._reduce_dtype, shape=())
        self._compensation = ti.field(self._reduce_dtype, shape=())
        self._invalid = ti.field(ti.i32, shape=())
        self._accumulate_weight_partials()
        self._fold_sum(0)
        self._total_weight = float(self._scalar[None])
        if not math.isfinite(self._total_weight) or self._total_weight <= 0.0:
            raise ValueError("voxel weights must be finite, nonnegative, and have positive sum")
        self._validate_weights()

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
        )

    @ti.kernel
    def _fold_max(self, lane: ti.i32):
        self._scalar[None] = 0.0
        ti.loop_config(serialize=True)
        for p in range(ti.static(self._num_partials)):
            self._scalar[None] = ti.max(
                self._scalar[None],
                self._partials[lane, p * ti.static(self._partial_stride)],
            )

    @ti.kernel
    def _validate_weights_kernel(self):
        self._invalid[None] = 0
        for index in ti.grouped(self.weights):
            value = self.weights[index]
            if value < 0.0 or ti.math.isnan(value) or ti.math.isinf(value):
                self._invalid[None] = 1

    def _validate_weights(self) -> None:
        self._validate_weights_kernel()
        if int(self._invalid[None]) != 0:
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

    @ti.kernel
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

    @ti.kernel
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
        self._dot_partials(other.mechanical, other.damage)
        self._fold_sum(0)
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
        self._max_partials()
        self._fold_max(0)
        mechanical_max = float(self._scalar[None])
        self._fold_max(1)
        return EnergyBlockNorms(mechanical_max, float(self._scalar[None]))

    @ti.kernel
    def _all_finite_kernel(self):
        self._invalid[None] = 0
        for index in ti.grouped(self.mechanical):
            for i, j in ti.static(ti.ndrange(3, 3)):
                value = self.mechanical[index][i, j]
                if ti.math.isnan(value) or ti.math.isinf(value):
                    self._invalid[None] = 1
            value = self.damage[index]
            if ti.math.isnan(value) or ti.math.isinf(value):
                self._invalid[None] = 1

    def all_finite(self) -> bool:
        self._all_finite_kernel()
        return int(self._invalid[None]) == 0

    @ti.kernel
    def _copy_projected_mechanics(self):
        for index in ti.grouped(self.mechanical):
            self.mechanical[index] = self._mechanical_scratch[index]

    def project_mechanics(self) -> None:
        self._projector(self._mechanical_scratch, self.mechanical)
        self._copy_projected_mechanics()

    @ti.kernel
    def _validate_damage_projection(
        self,
        lower: ti.template(),
        upper: ti.template(),
    ):
        self._invalid[None] = 0
        for index in ti.grouped(self.damage):
            value = self.damage[index]
            lo = lower[index]
            hi = upper[index]
            if (
                ti.math.isnan(value)
                or ti.math.isinf(value)
                or ti.math.isnan(lo)
                or ti.math.isinf(lo)
                or ti.math.isnan(hi)
                or ti.math.isinf(hi)
                or lo > hi
            ):
                self._invalid[None] = 1

    @ti.kernel
    def _project_damage_kernel(
        self,
        lower: ti.template(),
        upper: ti.template(),
    ):
        for index in ti.grouped(self.damage):
            self.damage[index] = ti.min(upper[index], ti.max(lower[index], self.damage[index]))

    def project_damage(self, lower, upper) -> None:
        if (
            tuple(int(v) for v in lower.shape) != self._shape
            or tuple(int(v) for v in upper.shape) != self._shape
        ):
            raise ValueError("damage bounds must share the mixed-vector grid shape")
        self._validate_damage_projection(lower, upper)
        if int(self._invalid[None]) != 0:
            raise ValueError("damage or bounds are nonfinite, or lower exceeds upper")
        self._project_damage_kernel(lower, upper)

    @ti.kernel
    def _apply_damage_mask_kernel(self, mask: ti.template()):
        for index in ti.grouped(self.damage):
            if not mask[index]:
                self.damage[index] = 0.0

    def apply_damage_mask(self, mask) -> None:
        if tuple(int(v) for v in mask.shape) != self._shape:
            raise ValueError("damage mask must share the mixed-vector grid shape")
        self._apply_damage_mask_kernel(mask)
