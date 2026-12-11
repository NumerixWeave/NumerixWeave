"""Two-phase reduction workspace shared by every tisolvers solver base.

Entry point: :class:`TwoPhasePartialsMixin`. Phase 1 scatters atomics into
``P`` partial slots (CPU: chunk mapping, one 128 B line per slot; GPU: modulo
mapping, unpadded); phase 2 folds the slots on device with Kahan compensation.
Error is ``O((n/P + P) eps)``; atomic order within a slot is nondeterministic.
"""

# No ``from __future__ import annotations``: Taichi rejects stringified
# ``ti.i32`` / ``ti.template()`` annotations at kernel compile time.

import taichi as ti

from .backend import is_cpu_arch
from .reductions import (
    fast_math_enabled,
    fold_block_count,
    kahan_add_as,
    kahan_fold_into,
    opaque_zero,
)

#: Target number of elements absorbed by one partial accumulator. Sets P.
_TARGET_CHUNK = 1024
_MIN_PARTIALS = 64
_MAX_PARTIALS = 4096
# f64 slots per padded CPU stride: 16 * 8 B = 128 B (Apple-silicon line).
_CPU_STRIDE = 16


class InvalidResidual(RuntimeError):
    """A device status flag invalidated the residual observation."""

    def __init__(self, flag_index: int):
        self.flag_index = flag_index
        super().__init__(f"Residual rejected by device status flag {flag_index}")


@ti.kernel
def _tag_invalid_norm(squared_norm: ti.template(), flags: ti.template()):
    failed = 0
    for index, flag in ti.static(enumerate(flags)):
        if failed == 0 and flag[None] != 0:
            failed = index + 1
    if failed != 0:
        squared_norm[None] = -failed


class TwoPhasePartialsMixin:
    """Padded partial-accumulator bank + the compensated fold that consumes it."""

    def norm2_checked(self, x, flags: tuple) -> float:
        """Read the norm or raise for the first nonzero device flag using one scalar read."""
        if not flags:
            return self.norm2(x)
        if self.reduction_mode == "pairwise":
            self._dot_pairwise(self.dot_acc, x, x)
        else:
            self._dot_two_phase(self.dot_acc, x, x)
        _tag_invalid_norm(self.dot_acc, flags)
        squared = float(self.dot_acc[None])
        # A squared norm cannot be negative, even when every DOF is constrained.
        if squared < 0.0:
            raise InvalidResidual(int(-squared) - 1)
        return squared**0.5

    def _partials_lanes_needed(self) -> int:
        """Lanes to allocate: the most scalars any one fused kernel of the solver produces."""
        return 2

    def _init_partials(self, builder, lanes: int = 2) -> None:
        """Allocate the partial bank on ``builder`` (still open) and fix the arch-shaped mapping."""
        # Pad dims to 3 so kernels index d1/d2 as compile-time constants when ndim < 3.
        self._dims3 = (*self.layout.dims, 1, 1, 1)[:3]

        cpu = is_cpu_arch()
        self._partial_map = "chunk" if cpu else "modulo"
        self._partial_stride = _CPU_STRIDE if cpu else 1
        self._partial_lanes = int(lanes)
        # Guarded Kahan step under fast math (lesson L396).
        self._fold_guarded = fast_math_enabled()

        # Power-of-two P keeps the GPU modulo a mask.
        p = _MIN_PARTIALS
        while p < _MAX_PARTIALS and self._total_elements // p > _TARGET_CHUNK:
            p *= 2
        self._num_partials = p
        self._partial_chunk = max(1, (self._total_elements + p - 1) // p)

        # Matrix width for the Frobenius dot; the damage base defines no ``_mdim``.
        self._partials_mdim = int(getattr(self, "_mdim", 1) or 1)

        self.acc_partials = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_acc_partials")
        builder.dense(ti.ij, (self._partial_lanes, p * self._partial_stride)).place(
            self.acc_partials
        )

        self._fold_blocks = ti.field(dtype=self._reduce_dtype, name=f"{self.name}_fold_blocks")
        builder.dense(ti.ij, (2, fold_block_count(p))).place(self._fold_blocks)

    @ti.func
    def _lin_index(self, I) -> ti.i32:
        """Row-major linear index of a grouped grid index (compile-time ndim)."""
        lin = 0
        if ti.static(self.layout.ndim == 1):
            lin = I[0]
        elif ti.static(self.layout.ndim == 2):
            lin = I[0] * ti.static(self._dims3[1]) + I[1]
        else:
            lin = (I[0] * ti.static(self._dims3[1]) + I[1]) * ti.static(self._dims3[2]) + I[2]
        return lin

    @ti.func
    def _partial_slot(self, lin: ti.i32) -> ti.i32:
        """Column of ``acc_partials`` this element accumulates into."""
        col = 0
        if ti.static(self._partial_map == "chunk"):
            col = (lin // ti.static(self._partial_chunk)) * ti.static(self._partial_stride)
        else:
            col = (lin % ti.static(self._num_partials)) * ti.static(self._partial_stride)
        return col

    @ti.kernel
    def _zero_lanes(self, lanes: ti.i32):
        """Zero lanes ``[0, lanes)``, for callers that cannot zero inline in their kernel."""
        for lane, c in ti.ndrange(lanes, ti.static(self._num_partials)):
            self.acc_partials[lane, c * ti.static(self._partial_stride)] = 0.0

    @ti.kernel
    def _dot_partials(self, x: ti.template(), y: ti.template()):
        """Phase 1 of ``<x, y>`` into lane 0: one parallel pass scattering into the bank.

        A per-slot serial-chunk dot leaves most GPU lanes idle; this shape does not
        (see lesson L209).
        """
        for c in range(ti.static(self._num_partials)):
            self.acc_partials[0, c * ti.static(self._partial_stride)] = 0.0

        ti.loop_config(block_dim=256)
        for I in ti.grouped(x):
            s = 0.0
            if ti.static(self._kind == "scalar"):
                s = x[I] * y[I]
            elif ti.static(self._kind == "vector"):
                for p in ti.static(range(self._vdim)):
                    s += x[I][p] * y[I][p]
            else:
                for p in ti.static(range(self._partials_mdim)):
                    for q in ti.static(range(self._partials_mdim)):
                        s += x[I][p, q] * y[I][p, q]
            ti.atomic_add(self.acc_partials[0, self._partial_slot(self._lin_index(I))], s)

    def _dot_two_phase(self, out, x, y) -> None:
        """``out[None] = <x, y>`` via the two-phase partitioned reduction."""
        self._dot_partials(x, y)
        self._reduce_lane(out, self.dot_comp, 0)

    def _reduce_lanes_into(self, out, n: int) -> None:
        """Fold lanes ``[0, n)`` into ``out[i]`` in one launch, lanes in parallel."""
        self._reduce_lanes_kernel(out, n, 0)

    @ti.kernel
    def _reduce_lanes_kernel(self, out: ti.template(), n: ti.i32, guard_source: ti.i32):
        """:meth:`_reduce_lanes_into`; ``guard_source`` is always 0 and feeds only the guard.

        The guard's zero must not come from ``n``: inside ``for lane in range(n)``
        the compiler may prove ``n > 0`` and fold the zero to a constant, which
        removes the guard (see :func:`~tisolvers.utils.reductions.opaque_zero`).
        """
        for lane in range(n):
            zero = opaque_zero(guard_source)
            acc = 0.0
            comp = 0.0
            for i in range(ti.static(self._num_partials)):
                acc, comp = kahan_add_as(
                    acc,
                    comp,
                    self.acc_partials[lane, i * ti.static(self._partial_stride)],
                    zero,
                    ti.static(self._fold_guarded),
                    self._reduce_dtype,
                )
            out[lane] = acc

    @ti.kernel
    def _zero_lane(self, lane: ti.i32):
        """Zero one lane, e.g. a running ``atomic_max`` lane kept across launches."""
        for c in range(ti.static(self._num_partials)):
            self.acc_partials[lane, c * ti.static(self._partial_stride)] = 0.0

    @ti.kernel
    def _reduce_lane_max(self, out: ti.template(), lane: ti.i32):
        """Phase 2 for an ``atomic_max`` lane; identity 0, so lanes must hold non-negative values."""
        out[None] = 0.0
        ti.loop_config(serialize=True)
        for i in range(ti.static(self._num_partials)):
            out[None] = ti.max(
                out[None], self.acc_partials[lane, i * ti.static(self._partial_stride)]
            )

    @ti.func
    def _fold_lane_into(self, out: ti.template(), comp: ti.template(), lane, nonnegative):
        """Shared phase-2 fold of one lane; ``nonnegative`` is a runtime arg ``>= 0`` (guard source)."""
        kahan_fold_into(
            out,
            comp,
            self.acc_partials,
            lane,
            ti.static(self._num_partials),
            ti.static(self._partial_stride),
            nonnegative,
            ti.static(self._fold_guarded),
            self._reduce_dtype,
            self._fold_blocks,
        )

    @ti.kernel
    def _reduce_lane(self, out: ti.template(), comp: ti.template(), lane: ti.i32):
        """Phase 2: Kahan-compensated on-device fold of one lane into ``out``."""
        self._fold_lane_into(out, comp, lane, lane)
