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
    finite_as,
    fold_block_count,
    isnan_as,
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
            # Typed by its first value: a bare literal would be default_fp and round the product.
            s = ti.cast(0.0, self._reduce_dtype)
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
            # Locals in the reduction dtype: a bare 0.0 would take default_fp, and with
            # f32 default_fp and f64 partials every step would round (or overflow) to f32.
            acc = ti.cast(0.0, self._reduce_dtype)
            comp = ti.cast(0.0, self._reduce_dtype)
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


class OwnedPartialsMixin(TwoPhasePartialsMixin):
    """Partial-bank kernels that count only the entries this rank owns.

    A subclass sets, before compiling any of these kernels:

    * ``_owned_mode``: ``"all"`` (every stored entry), ``"box"`` (a half-open index box
      ``_owned_lo[a] <= I[a] < _owned_hi[a]`` per axis) or ``"mask"`` (entries where the
      integer field ``_owned_mask`` is nonzero);
    * ``_gram_cap``, the Gram lanes, and ``_gram_buf``, a 1-D field of the reduction dtype
      with ``_gram_cap + GRAM_SIGNATURE_LANES`` entries.

    Every accumulator is typed with the reduction dtype (``_reduce_dtype``), and operands
    are cast to it before they are multiplied, so ``default_fp`` never narrows a partial
    sum. Entries map to partial slots by their position in the local storage, as in
    :class:`TwoPhasePartialsMixin`.
    """

    @ti.func
    def _is_owned(self, I) -> ti.i32:
        owned = 1
        if ti.static(self._owned_mode == "box"):
            for a in ti.static(range(self.layout.ndim)):
                if I[a] < ti.static(self._owned_lo[a]) or I[a] >= ti.static(self._owned_hi[a]):
                    owned = 0
        elif ti.static(self._owned_mode == "mask"):
            owned = ti.cast(self._owned_mask[I] != 0, ti.i32)
        return owned

    @ti.func
    def _entry_dot(self, x: ti.template(), y: ti.template(), I):
        """``x[I] : y[I]`` over every component, in the reduction dtype."""
        s = ti.cast(0.0, self._reduce_dtype)
        if ti.static(self._kind == "scalar"):
            s = ti.cast(x[I], self._reduce_dtype) * ti.cast(y[I], self._reduce_dtype)
        elif ti.static(self._kind == "vector"):
            for p in ti.static(range(self._vdim)):
                s += ti.cast(x[I][p], self._reduce_dtype) * ti.cast(y[I][p], self._reduce_dtype)
        else:
            for p in ti.static(range(self._partials_mdim)):
                for q in ti.static(range(self._partials_mdim)):
                    s += ti.cast(x[I][p, q], self._reduce_dtype) * ti.cast(
                        y[I][p, q], self._reduce_dtype
                    )
        return s

    @ti.kernel
    def _dot_partials_owned(self, x: ti.template(), y: ti.template()):
        """Phase 1 of the owned ``<x, y>`` into lane 0."""
        for c in range(ti.static(self._num_partials)):
            self.acc_partials[0, c * ti.static(self._partial_stride)] = 0.0

        ti.loop_config(block_dim=256)
        for I in ti.grouped(x):
            if self._is_owned(I):
                ti.atomic_add(
                    self.acc_partials[0, self._partial_slot(self._lin_index(I))],
                    self._entry_dot(x, y, I),
                )

    @ti.kernel
    def _gram_partials_owned(self, x0: ti.template(), X: ti.template(), Y: ti.template()):
        """Phase 1 of every owned ``<X[i], Y[j]>`` in one pass, into lane ``i * len(Y) + j``.

        ``x0`` is ``X[0]``; it only sets the iteration space.
        """
        for lane, c in ti.ndrange(ti.static(len(X) * len(Y)), ti.static(self._num_partials)):
            self.acc_partials[lane, c * ti.static(self._partial_stride)] = 0.0

        ti.loop_config(block_dim=256)
        for I in ti.grouped(x0):
            if self._is_owned(I):
                col = self._partial_slot(self._lin_index(I))
                for i, xi in ti.static(enumerate(X)):
                    for j, yj in ti.static(enumerate(Y)):
                        ti.atomic_add(
                            self.acc_partials[ti.static(i * len(Y) + j), col],
                            self._entry_dot(xi, yj, I),
                        )

    @ti.kernel
    def _fold_gram(
        self,
        count: ti.i32,
        rows: ti.i32,
        cols: ti.i32,
        comps: ti.i32,
        out_code: ti.i32,
        error: ti.i32,
        guard_source: ti.i32,
    ):
        """Fold lanes ``[0, count)`` into ``_gram_buf``, zero the rest, write the signature.

        Lanes ``count .. _gram_cap`` are zero so every rank sends the same number of
        lanes. The signature lanes after them hold ``rows, cols, comps, out_code``, their
        squares and ``error``; see :data:`GRAM_SIGNATURE_LANES`. ``guard_source`` is always 0 (see
        ``_reduce_lanes_kernel``).
        """
        for lane in range(ti.static(self._gram_cap)):
            zero = opaque_zero(guard_source)
            acc = ti.cast(0.0, self._reduce_dtype)
            comp = ti.cast(0.0, self._reduce_dtype)
            if lane < count:
                for i in range(ti.static(self._num_partials)):
                    acc, comp = kahan_add_as(
                        acc,
                        comp,
                        self.acc_partials[lane, i * ti.static(self._partial_stride)],
                        zero,
                        ti.static(self._fold_guarded),
                        self._reduce_dtype,
                    )
            self._gram_buf[lane] = acc
        cap = ti.static(self._gram_cap)
        self._gram_buf[cap + 0] = ti.cast(rows, self._reduce_dtype)
        self._gram_buf[cap + 1] = ti.cast(cols, self._reduce_dtype)
        self._gram_buf[cap + 2] = ti.cast(comps, self._reduce_dtype)
        self._gram_buf[cap + 3] = ti.cast(out_code, self._reduce_dtype)
        self._gram_buf[cap + 4] = ti.cast(rows * rows, self._reduce_dtype)
        self._gram_buf[cap + 5] = ti.cast(cols * cols, self._reduce_dtype)
        self._gram_buf[cap + 6] = ti.cast(comps * comps, self._reduce_dtype)
        self._gram_buf[cap + 7] = ti.cast(out_code * out_code, self._reduce_dtype)
        self._gram_buf[cap + 8] = ti.cast(error, self._reduce_dtype)

    @ti.kernel
    def _copy_gram(self, out: ti.template(), count: ti.i32):
        """``out[:count] = _gram_buf[:count]``, rounded once to ``out``'s dtype."""
        for i in range(count):
            out[i] = self._gram_buf[i]

    @ti.kernel
    def _finish_gram(self, out: ti.template(), count: ti.i32, world: ti.i32) -> ti.i32:
        """After the reduction: 1 and copy to ``out`` if every rank sent the same
        signature and no error, else 0 and leave ``out`` untouched.

        Equal signatures: for each value ``v``, ``world * sum(v**2) == sum(v)**2``, which
        holds only when every rank sent the same ``v``. Every term is an integer of at
        most ``(world * max v)**2``; the space refuses at agreement a world size and
        capacity for which that is not exact in the reduction dtype.
        """
        cap = ti.static(self._gram_cap)
        ok = 1
        for k in ti.static(range(4)):
            total = self._gram_buf[cap + k]
            squares = self._gram_buf[cap + 4 + k]
            if ti.cast(world, self._reduce_dtype) * squares != total * total:
                ok = 0
        if self._gram_buf[cap + 8] != 0.0:
            ok = 0
        for i in range(count):
            if ok == 1:
                out[i] = self._gram_buf[i]
        return ok

    @ti.kernel
    def _max_abs_partials_owned(self, x: ti.template()):
        """Owned ``max |x|`` into lane 0 and a nonfinite marker (1) into lane 1.

        Nonfinite components never enter the maximum: ``atomic_max`` has no defined result
        for NaN, so a separate marker carries them.
        """
        for lane, c in ti.ndrange(2, ti.static(self._num_partials)):
            self.acc_partials[lane, c * ti.static(self._partial_stride)] = 0.0

        ti.loop_config(block_dim=256)
        for I in ti.grouped(x):
            if self._is_owned(I):
                m = ti.cast(0.0, self._reduce_dtype)
                bad = 0
                if ti.static(self._kind == "scalar"):
                    v = ti.cast(x[I], self._reduce_dtype)
                    if finite_as(v, self._reduce_dtype):
                        m = ti.max(m, ti.abs(v))
                    else:
                        bad = 1
                elif ti.static(self._kind == "vector"):
                    for p in ti.static(range(self._vdim)):
                        v = ti.cast(x[I][p], self._reduce_dtype)
                        if finite_as(v, self._reduce_dtype):
                            m = ti.max(m, ti.abs(v))
                        else:
                            bad = 1
                else:
                    for p in ti.static(range(self._partials_mdim)):
                        for q in ti.static(range(self._partials_mdim)):
                            v = ti.cast(x[I][p, q], self._reduce_dtype)
                            if finite_as(v, self._reduce_dtype):
                                m = ti.max(m, ti.abs(v))
                            else:
                                bad = 1
                col = self._partial_slot(self._lin_index(I))
                if m > 0.0:
                    ti.atomic_max(self.acc_partials[0, col], m)
                if bad != 0:
                    ti.atomic_max(self.acc_partials[1, col], 1.0)

    @ti.kernel
    def _fold_max_abs(self, out: ti.template()):
        """Fold the lanes of :meth:`_max_abs_partials_owned` into ``out``; ``-1`` marks a
        nonfinite entry. One serial pass and one write."""
        largest = ti.cast(0.0, self._reduce_dtype)
        bad = ti.cast(0.0, self._reduce_dtype)
        ti.loop_config(serialize=True)
        for i in range(ti.static(self._num_partials)):
            largest = ti.max(largest, self.acc_partials[0, i * ti.static(self._partial_stride)])
            bad = ti.max(bad, self.acc_partials[1, i * ti.static(self._partial_stride)])
        if bad > 0.0:
            largest = -1.0
        out[None] = largest

    @ti.kernel
    def _split_marked_max(self, marked: ti.template(), largest: ti.template(), bad: ti.template()):
        """The result of :meth:`_fold_max_abs` as a maximum and a nonfinite marker (0 or 1)."""
        value = marked[None]
        marker = ti.cast(0.0, self._reduce_dtype)
        if value < 0.0:
            value = 0.0
            marker = 1.0
        largest[None] = value
        bad[None] = marker

    @ti.kernel
    def _join_marked_max(self, marked: ti.template(), largest: ti.template(), bad: ti.template()):
        """The inverse of :meth:`_split_marked_max`."""
        value = largest[None]
        if bad[None] > 0.0:
            value = -1.0
        marked[None] = value

    @ti.kernel
    def _fill_checked_lanes(
        self, lanes: ti.template(), tagged: ti.template(), count: ti.i32, wrong_length: ti.i32
    ):
        """The lanes of the checked norm of this rank: the squared norm, one indicator per
        flag slot, and an indicator for a wrong number of flags.

        ``tagged`` is a squared norm, or ``-(slot + 1)`` (see ``_tag_invalid_norm``). A NaN is
        a squared norm; it is tested first because fast math gives no result for ``NaN < 0``.
        """
        for k in range(count + 2):
            lanes[k] = 0.0
        if wrong_length != 0:
            lanes[count + 1] = 1.0
        else:
            value = tagged[None]
            slot = 0
            if not isnan_as(value, self._reduce_dtype):  # noqa: SIM102 (Taichi scope)
                if value < 0.0:
                    slot = ti.cast(-value, ti.i32)
            if slot > 0:
                lanes[slot] = 1.0
            else:
                lanes[0] = value

    @ti.kernel
    def _finish_checked_lanes(self, lanes: ti.template(), count: ti.i32) -> ti.f64:
        """After the reduction: the squared norm, or ``-(count + 1)`` if a rank passed a wrong
        number of flags, else ``-(slot + 1)`` for the lowest slot raised on any rank."""
        code = 0
        ti.loop_config(serialize=True)
        for k in range(1, count + 1):
            if code == 0 and lanes[k] > 0.0:
                code = k
        if lanes[count + 1] > 0.0:
            code = count + 1
        value = ti.cast(lanes[0], ti.f64)
        if code > 0:
            value = -ti.cast(code, ti.f64)
        return value

    @ti.kernel
    def _count_owned(self, out: ti.template()):
        """Number of owned grid points (not components) of a mask into the integer ``out``."""
        out[None] = 0
        for I in ti.grouped(self._owned_mask):
            if self._owned_mask[I] != 0:
                ti.atomic_add(out[None], 1)


#: Lanes after the Gram products: rows, cols, components, the output dtype code, their
#: squares and an error flag.
GRAM_SIGNATURE_LANES = 9
