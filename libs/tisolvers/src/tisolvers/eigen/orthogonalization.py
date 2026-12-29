"""Scaled two-pass Gram-Schmidt with device rank compression (:class:`BlockOrthogonalizer`).

A column is kept when ``||q||^2 > tol^2 ||x||^2`` after two passes on the scaled
column; ``basis[:, :rank] = source @ transform[:, :rank]`` and nonfinite data
raises ``invalid``. Top-level loops of one kernel are ordered tasks with barriers.

Column scale. Each column is divided by its largest ``|value|`` before the
passes. That maximum is taken over the IEEE bits with the sign cleared, as an
integer: for finite values the integer order of those bits is the order of
``|value|``, so the result equals the float maximum. Taichi's CPU runtime sets
flush-to-zero on the thread that calls ``ti.init`` (and on Linux arm64 its
worker threads inherit it), where ``abs``, ``max`` and comparisons see a
subnormal as zero; an integer maximum over loaded bits cannot be flushed.
A column whose scale is zero is skipped as a zero column. A column whose scale
is a non-zero subnormal, or whose reciprocal is not finite, raises
``invalid`` on every platform, because dividing by such a scale is flushed or
overflows depending on the thread's floating-point mode.
"""

import taichi as ti

from .block_ops import (
    fast_math_enabled,
    finite,
    kahan_add,
    lane_count,
    lanes_add,
    lanes_total,
    opaque,
)
from .scales import MAGNITUDE_MASK as MAGNITUDE_MASK
from .scales import SMALLEST_NORMAL_BITS as SMALLEST_NORMAL_BITS
from .scales import magnitude_bits, usable_scale

CHUNK = 256


@ti.data_oriented
class BlockOrthogonalizer:
    """CGS2 compression of a trial block, optionally B-orthonormal for a fixed SPD ``B``.

    ``compress_device`` uses fused kernels (``1 + c`` launches, ``2 + 7c`` tasks)
    when ``fused``, else one kernel per column; both give identical arithmetic.
    The default is fused on CPU and per-column on CUDA, where the fused tasks run
    12x more serial work per thread and were measured slower on an A100.
    ``compress_device_reference`` is the serial MGS2 qualification reference.
    In metric mode the Euclidean compression ``V`` runs first, then one
    ``apply_metric(image, basis)`` and an in-place B-sweep (rank test
    ``q^T B q > tol^2 v^T B v``), which bounds the image error by ``sqrt(cond(B))``.

    Runs on one rank only: it takes no reduction provider, so on fields split
    between ranks its projections and column norms are rank-local and the block is
    not orthonormal.
    """

    def __init__(
        self, size, capacity, dtype=ti.f64, rank_tolerance=1e-12, metric=False, fused=None
    ):
        if dtype != ti.f64:
            raise ValueError("orthogonalization requires f64")
        if size < 1 or capacity < 1 or not 0 < rank_tolerance < 1:
            raise ValueError("invalid orthogonalization metadata")
        # Fused kernels on the CPU, per-column kernels on CUDA (slower fused on an A100).
        if fused is None:
            fused = ti.lang.impl.current_cfg().arch == ti.cpu
        self.fused = bool(fused)
        self.size = size
        self.capacity = capacity
        self.rank_tolerance = rank_tolerance
        self.chunks = (size + CHUNK - 1) // CHUNK
        # Fast math folds plain Kahan corrections away; guarded steps keep them.
        self.guarded = fast_math_enabled()
        self.lanes = lane_count(self.guarded)
        self.basis = ti.field(dtype, shape=(size, capacity))
        self.transform = ti.field(dtype, shape=(capacity, capacity))
        self.scratch = ti.field(dtype, shape=size)
        # Fused schedule: pass one writes here, pass two back into ``scratch``.
        self.scratch_next = ti.field(dtype, shape=size)
        self.coefficients = ti.field(dtype, shape=capacity)
        # Row k: chunk partials of basis[:, k] . scratch; row 0 also holds column norms (unfused).
        self.partials = ti.field(dtype, shape=(capacity, self.chunks))
        # Chunk maxima per column as magnitude bits stored in f64 (every schedule),
        # and fused partials of the original (0) / final (1) norm.
        self.scale_partials = ti.field(dtype, shape=(capacity, self.chunks))
        self.norm_partials = ti.field(dtype, shape=(2, self.chunks))
        self.dots = ti.field(dtype, shape=capacity)
        self.rank = ti.field(ti.i32, shape=())
        self.invalid = ti.field(ti.i32, shape=())
        self.column_invalid = ti.field(ti.i32, shape=capacity)
        self.accepted = ti.field(ti.i32, shape=())
        self.column = ti.field(ti.i32, shape=())
        self.scale = ti.field(dtype, shape=())
        self.original = ti.field(dtype, shape=())
        self.norm = ti.field(dtype, shape=())
        # Metric-mode storage exists only after enable_metric().
        self.metric = False
        self.image = self.scratch_image = self.scratch_image_next = self.source_rank = None
        if metric:
            self.enable_metric()

    def enable_metric(self):
        """Allocate the B-image block of the basis and switch to metric mode."""
        if not self.metric:
            self.image = ti.field(ti.f64, shape=(self.size, self.capacity))
            self.scratch_image = ti.field(ti.f64, shape=self.size)
            self.scratch_image_next = ti.field(ti.f64, shape=self.size)
            self.source_rank = ti.field(ti.i32, shape=())
            self.metric = True

    @ti.func
    def opaque_zero(self):
        """A u64 zero the compiler cannot prove: the rank is never negative."""
        return ti.cast(self.rank[None] < 0, ti.u64)

    @staticmethod
    def float_entries(size, capacity, metric=False):
        """Exact f64 entry count of the fields allocated by ``__init__``."""
        chunks = (size + CHUNK - 1) // CHUNK
        entries = size * capacity + capacity * capacity + 2 * size + 2 * capacity + 3
        entries += (2 * capacity + 2) * chunks
        if metric:
            entries += size * capacity + 2 * size
        return entries

    @staticmethod
    def integer_entries(capacity, metric=False):
        """Exact i32 entry count: rank, invalid, accepted, column, per-column flags (+ source rank)."""
        return capacity + (5 if metric else 4)

    def _check_metric(self, apply_metric):
        if self.metric and apply_metric is None:
            raise ValueError("metric mode requires apply_metric(image, basis)")
        if not self.metric and apply_metric is not None:
            raise ValueError("apply_metric given but metric mode is not enabled")

    def compress_device(self, source, order, apply_metric=None):
        """Batched CGS2 in the schedule chosen at construction (``fused``)."""
        if self.fused:
            self.compress_device_fused(source, order, apply_metric)
        else:
            self.compress_device_columns(source, order, apply_metric)

    def compress_device_fused(self, source, order, apply_metric=None):
        """Fused batched CGS2: ``1 + c`` launches (``2 + 7c`` tasks); metric mode repeats that after B V."""
        self._check_metric(apply_metric)
        self._reset_fused(source, order)
        for _ in range(self.capacity):
            self._fused_column(source, order)
        if self.metric:
            apply_metric(self.image, self.basis)
            self._metric_reset_fused()
            for _ in range(self.capacity):
                self._fused_metric_column()

    def compress_device_columns(self, source, order, apply_metric=None):
        """Batched CGS2, one kernel per column: ``1 + capacity`` launches; metric adds ``capacity`` and B V."""
        self._check_metric(apply_metric)
        self._reset()
        for j in range(self.capacity):
            self._compress_column(source, order, j)
        if self.metric:
            apply_metric(self.image, self.basis)
            for j in range(self.capacity):
                self._metric_column(j)

    def compress_device_reference(self, source, order, apply_metric=None):
        """Original serial MGS2 schedule, kept as the qualification reference."""
        self._check_metric(apply_metric)
        self._reset()
        for j in range(self.capacity):
            self._scale(source, order, j)
            self._prepare(source, order, j)
            self._sum_parts(-1)
            self._fold(0)
            for _ in range(2):
                for k in range(self.capacity):
                    self._sum_parts(k)
                    self._fold(1)
                    self._subtract(k)
            self._sum_parts(-1)
            self._fold(2)
            self._accept()
        if self.metric:
            apply_metric(self.image, self.basis)
            for j in range(self.capacity):
                self._metric_prepare(j)
                self._metric_sum_parts(-1)
                self._fold(0)
                for _ in range(2):
                    for k in range(self.capacity):
                        self._metric_sum_parts(k)
                        self._fold(1)
                        self._metric_subtract(k)
                self._metric_sum_parts(-1)
                self._fold(2)
                self._metric_accept(j)

    # Fused schedule: each top-level ``for`` is one backend task; reads of a field
    # written in the same task stay in the writing thread.

    @ti.func
    def _column_scale(self, j):
        """Magnitude bits of the max-norm of column ``j`` from its chunk maxima (exact, order-free)."""
        bits = ti.i64(0)
        for chunk in range(self.chunks):
            bits = ti.max(bits, magnitude_bits(self.scale_partials[j, chunk]))
        return bits

    @ti.func
    def _deflate(self, value, i, k, directions: ti.template(), zero):
        """``value - sum_k dots[k] directions[i, k]`` in the unfused subtraction order.

        Each partial difference goes through :func:`opaque` under fast math so LLVM
        cannot reassociate it, which near-dependent columns would amplify.
        """
        for m in range(k):
            value -= self.dots[m] * directions[i, m]
            if ti.static(self.guarded):
                value = opaque(value, zero)
        return value

    @ti.func
    def _fold_dots(self):
        for k in range(self.capacity):
            total, correction = ti.cast(0.0, ti.f64), ti.cast(0.0, ti.f64)
            zero = self.opaque_zero()
            for chunk in range(self.chunks):
                total, correction = kahan_add(
                    total, correction, self.partials[k, chunk], zero, self.guarded
                )
            self.dots[k] = total

    @ti.func
    def _update_coefficients(self):
        rank = self.rank[None]
        for m in range(self.capacity):
            value = self.coefficients[m]
            for k in range(rank):
                value -= self.dots[k] * self.transform[m, k]
            self.coefficients[m] = value
            if rank > 0 and not finite(value):
                ti.atomic_max(self.invalid[None], 1)

    @ti.func
    def _decide(self, metric: ti.template()):
        """Serial task: fold both norms, decide acceptance, commit the rank."""
        ti.loop_config(serialize=True)
        for _ in range(1):
            zero = self.opaque_zero()
            total, correction = ti.cast(0.0, ti.f64), ti.cast(0.0, ti.f64)
            for chunk in range(self.chunks):
                total, correction = kahan_add(
                    total, correction, self.norm_partials[0, chunk], zero, self.guarded
                )
            self.original[None] = total
            total, correction = ti.cast(0.0, ti.f64), ti.cast(0.0, ti.f64)
            for chunk in range(self.chunks):
                total, correction = kahan_add(
                    total, correction, self.norm_partials[1, chunk], zero, self.guarded
                )
            self.norm[None] = total
            accepted = (
                self.invalid[None] == 0
                and self.norm[None] > self.rank_tolerance**2 * self.original[None]
            )
            if ti.static(metric):
                accepted = accepted and self.norm[None] > 0.0
            self.accepted[None] = ti.cast(accepted, ti.i32)
            if accepted:
                self.rank[None] += 1
            # The accept task of this column reads column - 1.
            self.column[None] += 1

    @ti.kernel
    def _reset_fused(self, source: ti.template(), order: ti.template()):
        self.rank[None] = 0
        self.invalid[None] = 0
        self.column[None] = 0
        for j, chunk in ti.ndrange(self.capacity, self.chunks):
            peak = ti.i64(0)
            bad = 0
            for step in range(CHUNK):
                i = chunk * CHUNK + step
                if i < self.size:
                    self.basis[i, j] = 0.0
                    if j < order[None]:
                        value = source[i, j]
                        if not finite(value):
                            bad = 1
                        peak = ti.max(peak, magnitude_bits(value))
            self.scale_partials[j, chunk] = ti.bit_cast(peak, ti.f64)
            if chunk == 0:
                self.column_invalid[j] = 0
                for k in range(self.capacity):
                    self.transform[k, j] = 0.0
            if bad:
                ti.atomic_max(self.column_invalid[j], 1)

    @ti.kernel
    def _fused_column(self, source: ti.template(), order: ti.template()):
        """Seven tasks for trial column ``column``: two CGS passes, decide, write."""
        for chunk, k in ti.ndrange(self.chunks, self.capacity):
            j = self.column[None]
            bits = self._column_scale(j)
            scale = ti.bit_cast(bits, ti.f64)
            rank = self.rank[None]
            representable = usable_scale(bits)
            active = (
                j < order[None]
                and representable
                and self.invalid[None] == 0
                and self.column_invalid[j] == 0
            )
            zero = self.opaque_zero()
            acc = ti.Matrix.zero(ti.f64, 2, self.lanes)
            norm_acc = ti.Matrix.zero(ti.f64, 2, self.lanes)
            for step in range(CHUNK // self.lanes):
                for lane in ti.static(range(self.lanes)):
                    i = chunk * CHUNK + step * self.lanes + lane
                    if i < self.size:
                        value = ti.cast(0.0, ti.f64)
                        if active:
                            value = source[i, j] / scale
                        if k == 0:
                            self.scratch[i] = value
                            norm_acc = lanes_add(norm_acc, lane, value * value, zero, self.guarded)
                        if k < rank:
                            acc = lanes_add(acc, lane, self.basis[i, k] * value, zero, self.guarded)
            self.partials[k, chunk] = lanes_total(acc, zero, self.guarded)
            if k == 0:
                self.norm_partials[0, chunk] = lanes_total(norm_acc, zero, self.guarded)
                if chunk == 0:
                    for m in range(self.capacity):
                        self.coefficients[m] = 0.0
                        if m == j and active:
                            self.coefficients[m] = 1.0 / scale
                    if (bits != 0 and not representable) or (
                        j < order[None] and self.column_invalid[j] != 0
                    ):
                        ti.atomic_max(self.invalid[None], 1)
        self._fold_dots()
        for chunk, k in ti.ndrange(self.chunks, self.capacity):
            rank = self.rank[None]
            zero = self.opaque_zero()
            acc = ti.Matrix.zero(ti.f64, 2, self.lanes)
            for step in range(CHUNK // self.lanes):
                for lane in ti.static(range(self.lanes)):
                    i = chunk * CHUNK + step * self.lanes + lane
                    if i < self.size:
                        value = self._deflate(self.scratch[i], i, rank, self.basis, zero)
                        if k == 0:
                            self.scratch_next[i] = value
                        if k < rank:
                            acc = lanes_add(acc, lane, self.basis[i, k] * value, zero, self.guarded)
            self.partials[k, chunk] = lanes_total(acc, zero, self.guarded)
            if chunk == 0 and k == 0:
                self._update_coefficients()
        self._fold_dots()
        for chunk in range(self.chunks):
            rank = self.rank[None]
            zero = self.opaque_zero()
            acc = ti.Matrix.zero(ti.f64, 2, self.lanes)
            for step in range(CHUNK // self.lanes):
                for lane in ti.static(range(self.lanes)):
                    i = chunk * CHUNK + step * self.lanes + lane
                    if i < self.size:
                        value = self._deflate(self.scratch_next[i], i, rank, self.basis, zero)
                        self.scratch[i] = value
                        acc = lanes_add(acc, lane, value * value, zero, self.guarded)
            self.norm_partials[1, chunk] = lanes_total(acc, zero, self.guarded)
            if chunk == 0:
                self._update_coefficients()
        self._decide(False)
        for i in range(self.size):
            if self.accepted[None]:
                k = self.rank[None] - 1
                root = ti.sqrt(self.norm[None])
                self.basis[i, k] = self.scratch[i] / root
                if i < self.capacity:
                    self.transform[i, k] = self.coefficients[i] / root
                    if not finite(self.transform[i, k]):
                        ti.atomic_max(self.invalid[None], 1)

    @ti.kernel
    def _metric_reset_fused(self):
        # The Euclidean rank becomes the source rank of the in-place sweep.
        self.source_rank[None] = self.rank[None]
        self.rank[None] = 0
        self.column[None] = 0
        for j, chunk in ti.ndrange(self.capacity, self.chunks):
            peak = ti.i64(0)
            bad = 0
            for step in range(CHUNK):
                i = chunk * CHUNK + step
                if i < self.size and j < self.source_rank[None]:
                    value = self.basis[i, j]
                    if not finite(value) or not finite(self.image[i, j]):
                        bad = 1
                    peak = ti.max(peak, magnitude_bits(value))
            self.scale_partials[j, chunk] = ti.bit_cast(peak, ti.f64)
            if chunk == 0:
                self.column_invalid[j] = 0
            if bad:
                ti.atomic_max(self.column_invalid[j], 1)

    @ti.kernel
    def _fused_metric_column(self):
        """Seven tasks for basis column ``column`` of the in-place B-sweep."""
        for chunk, k in ti.ndrange(self.chunks, self.capacity):
            j = self.column[None]
            bits = self._column_scale(j)
            scale = ti.bit_cast(bits, ti.f64)
            rank = self.rank[None]
            representable = usable_scale(bits)
            active = (
                j < self.source_rank[None]
                and representable
                and self.invalid[None] == 0
                and self.column_invalid[j] == 0
            )
            zero = self.opaque_zero()
            acc = ti.Matrix.zero(ti.f64, 2, self.lanes)
            norm_acc = ti.Matrix.zero(ti.f64, 2, self.lanes)
            for step in range(CHUNK // self.lanes):
                for lane in ti.static(range(self.lanes)):
                    i = chunk * CHUNK + step * self.lanes + lane
                    if i < self.size:
                        value = ti.cast(0.0, ti.f64)
                        image = ti.cast(0.0, ti.f64)
                        if active:
                            value = self.basis[i, j] / scale
                            image = self.image[i, j] / scale
                        if k == 0:
                            self.scratch[i] = value
                            self.scratch_image[i] = image
                            norm_acc = lanes_add(norm_acc, lane, value * image, zero, self.guarded)
                        if k < rank:
                            acc = lanes_add(acc, lane, self.image[i, k] * value, zero, self.guarded)
            self.partials[k, chunk] = lanes_total(acc, zero, self.guarded)
            if k == 0:
                self.norm_partials[0, chunk] = lanes_total(norm_acc, zero, self.guarded)
                if chunk == 0:
                    for m in range(self.capacity):
                        self.coefficients[m] = 0.0
                        if active:
                            self.coefficients[m] = self.transform[m, j] / scale
                    if (bits != 0 and not representable) or (
                        j < self.source_rank[None] and self.column_invalid[j] != 0
                    ):
                        ti.atomic_max(self.invalid[None], 1)
        self._fold_dots()
        for chunk, k in ti.ndrange(self.chunks, self.capacity):
            rank = self.rank[None]
            zero = self.opaque_zero()
            acc = ti.Matrix.zero(ti.f64, 2, self.lanes)
            for step in range(CHUNK // self.lanes):
                for lane in ti.static(range(self.lanes)):
                    i = chunk * CHUNK + step * self.lanes + lane
                    if i < self.size:
                        value = self._deflate(self.scratch[i], i, rank, self.basis, zero)
                        image = self._deflate(self.scratch_image[i], i, rank, self.image, zero)
                        if k == 0:
                            self.scratch_next[i] = value
                            self.scratch_image_next[i] = image
                        if k < rank:
                            acc = lanes_add(acc, lane, self.image[i, k] * value, zero, self.guarded)
            self.partials[k, chunk] = lanes_total(acc, zero, self.guarded)
            if chunk == 0 and k == 0:
                self._update_coefficients()
        self._fold_dots()
        for chunk in range(self.chunks):
            rank = self.rank[None]
            zero = self.opaque_zero()
            acc = ti.Matrix.zero(ti.f64, 2, self.lanes)
            for step in range(CHUNK // self.lanes):
                for lane in ti.static(range(self.lanes)):
                    i = chunk * CHUNK + step * self.lanes + lane
                    if i < self.size:
                        value = self._deflate(self.scratch_next[i], i, rank, self.basis, zero)
                        image = self._deflate(self.scratch_image_next[i], i, rank, self.image, zero)
                        self.scratch[i] = value
                        self.scratch_image[i] = image
                        acc = lanes_add(acc, lane, value * image, zero, self.guarded)
            self.norm_partials[1, chunk] = lanes_total(acc, zero, self.guarded)
            if chunk == 0:
                self._update_coefficients()
        self._decide(True)
        # After the last column, clear the consumed tail of the in-place sweep.
        for i in range(self.size):
            rank = self.rank[None]
            if self.accepted[None]:
                k = rank - 1
                root = ti.sqrt(self.norm[None])
                self.basis[i, k] = self.scratch[i] / root
                self.image[i, k] = self.scratch_image[i] / root
                if i < self.capacity:
                    self.transform[i, k] = self.coefficients[i] / root
                    if not finite(self.transform[i, k]):
                        ti.atomic_max(self.invalid[None], 1)
            if self.column[None] == self.capacity:
                for m in range(rank, self.capacity):
                    self.basis[i, m] = 0.0
                    self.image[i, m] = 0.0
                    if i < self.capacity:
                        self.transform[i, m] = 0.0

    @ti.kernel
    def _reset(self):
        self.rank[None] = 0
        self.invalid[None] = 0
        for i, j in self.basis:
            self.basis[i, j] = 0.0
        for i, j in self.transform:
            self.transform[i, j] = 0.0

    # Column stages shared by the per-column schedule and the serial reference;
    # inlined at kernel top level so their loops stay parallel tasks.

    @ti.func
    def _commit_scale(self, j: ti.i32):
        """Serial task: fold the chunk maxima of column ``j`` into ``scale`` and refuse it if unusable.

        After this, ``scale`` is zero, normal, or nonfinite with ``invalid`` raised,
        so the ``scale > 0`` tests downstream cannot meet a subnormal.
        """
        ti.loop_config(serialize=True)
        for _ in range(1):
            bits = self._column_scale(j)
            self.scale[None] = ti.bit_cast(bits, ti.f64)
            if bits != 0 and not usable_scale(bits):
                self.invalid[None] = 1

    @ti.func
    def _scale_column(self, source: ti.template(), order: ti.template(), j: ti.i32):
        # Integer chunk maxima in ``scale_partials`` (no integer field to take an
        # atomic maximum on: the allocation ledger counts every field).
        for chunk in range(self.chunks):
            peak = ti.i64(0)
            for step in range(CHUNK):
                i = chunk * CHUNK + step
                if i < self.size and j < order[None]:
                    value = source[i, j]
                    if not finite(value):
                        ti.atomic_max(self.invalid[None], 1)
                    peak = ti.max(peak, magnitude_bits(value))
            self.scale_partials[j, chunk] = ti.bit_cast(peak, ti.f64)
        self._commit_scale(j)

    @ti.func
    def _prepare_column(self, source: ti.template(), order: ti.template(), j: ti.i32):
        for i in range(self.size):
            self.scratch[i] = 0.0
            if j < order[None] and self.scale[None] > 0.0 and self.invalid[None] == 0:
                self.scratch[i] = source[i, j] / self.scale[None]
        for k in range(self.capacity):
            self.coefficients[k] = 0.0
            if k == j and self.scale[None] > 0.0 and self.invalid[None] == 0:
                self.coefficients[k] = 1.0 / self.scale[None]

    @ti.func
    def _norm_parts(self):
        for chunk in range(self.chunks):
            acc = ti.Matrix.zero(ti.f64, 2, self.lanes)
            zero = self.opaque_zero()
            for step in range(CHUNK // self.lanes):
                for lane in ti.static(range(self.lanes)):
                    i = chunk * CHUNK + step * self.lanes + lane
                    if i < self.size:
                        acc = lanes_add(
                            acc, lane, self.scratch[i] * self.scratch[i], zero, self.guarded
                        )
            self.partials[0, chunk] = lanes_total(acc, zero, self.guarded)

    @ti.func
    def _fold_row(self, target: ti.i32):
        total, correction = ti.cast(0.0, ti.f64), ti.cast(0.0, ti.f64)
        zero = self.opaque_zero()
        ti.loop_config(serialize=True)
        for chunk in range(self.chunks):
            total, correction = kahan_add(
                total, correction, self.partials[0, chunk], zero, self.guarded
            )
        if target == 0:
            self.original[None] = total
        elif target == 1:
            self.dots[0] = total
        else:
            self.norm[None] = total

    @ti.func
    def _accept_column(self):
        accepted = (
            self.invalid[None] == 0
            and self.norm[None] > self.rank_tolerance**2 * self.original[None]
        )
        k = self.rank[None]
        for i in range(self.size):
            if accepted:
                self.basis[i, k] = self.scratch[i] / ti.sqrt(self.norm[None])
        for i in range(self.capacity):
            if accepted:
                self.transform[i, k] = self.coefficients[i] / ti.sqrt(self.norm[None])
                if not finite(self.transform[i, k]):
                    ti.atomic_max(self.invalid[None], 1)
        if accepted:
            self.rank[None] += 1

    @ti.func
    def _project_batched(self):
        # k fastest: neighbouring threads read one basis row and share the scratch entry.
        for chunk, k in ti.ndrange(self.chunks, self.capacity):
            acc = ti.Matrix.zero(ti.f64, 2, self.lanes)
            zero = self.opaque_zero()
            if k < self.rank[None]:
                for step in range(CHUNK // self.lanes):
                    for lane in ti.static(range(self.lanes)):
                        i = chunk * CHUNK + step * self.lanes + lane
                        if i < self.size:
                            acc = lanes_add(
                                acc, lane, self.basis[i, k] * self.scratch[i], zero, self.guarded
                            )
            self.partials[k, chunk] = lanes_total(acc, zero, self.guarded)
        for k in range(self.capacity):
            total, correction = ti.cast(0.0, ti.f64), ti.cast(0.0, ti.f64)
            zero = self.opaque_zero()
            for chunk in range(self.chunks):
                total, correction = kahan_add(
                    total, correction, self.partials[k, chunk], zero, self.guarded
                )
            self.dots[k] = total
        for i in range(self.size):
            value = self.scratch[i]
            for k in range(self.rank[None]):
                value -= self.dots[k] * self.basis[i, k]
            self.scratch[i] = value
        for i in range(self.capacity):
            value = self.coefficients[i]
            for k in range(self.rank[None]):
                value -= self.dots[k] * self.transform[i, k]
            self.coefficients[i] = value
            if self.rank[None] > 0 and not finite(value):
                ti.atomic_max(self.invalid[None], 1)

    @ti.kernel
    def _compress_column(self, source: ti.template(), order: ti.template(), j: ti.i32):
        self._scale_column(source, order, j)
        self._prepare_column(source, order, j)
        self._norm_parts()
        self._fold_row(0)
        self._project_batched()
        self._project_batched()
        self._norm_parts()
        self._fold_row(2)
        self._accept_column()

    @ti.kernel
    def _scale(self, source: ti.template(), order: ti.template(), j: ti.i32):
        self._scale_column(source, order, j)

    @ti.kernel
    def _prepare(self, source: ti.template(), order: ti.template(), j: ti.i32):
        self._prepare_column(source, order, j)

    @ti.kernel
    def _sum_parts(self, k: ti.i32):
        for chunk in range(self.chunks):
            acc = ti.Matrix.zero(ti.f64, 2, self.lanes)
            zero = self.opaque_zero()
            for step in range(CHUNK // self.lanes):
                for lane in ti.static(range(self.lanes)):
                    i = chunk * CHUNK + step * self.lanes + lane
                    if i < self.size:
                        value = self.scratch[i] * self.scratch[i]
                        if k >= 0:
                            value = ti.cast(0.0, ti.f64)
                            if k < self.rank[None]:
                                value = self.basis[i, k] * self.scratch[i]
                        acc = lanes_add(acc, lane, value, zero, self.guarded)
            self.partials[0, chunk] = lanes_total(acc, zero, self.guarded)

    @ti.kernel
    def _fold(self, target: ti.i32):
        self._fold_row(target)

    @ti.kernel
    def _subtract(self, k: ti.i32):
        for i in range(self.size):
            if k < self.rank[None]:
                self.scratch[i] -= self.dots[0] * self.basis[i, k]
        for i in range(self.capacity):
            if k < self.rank[None]:
                self.coefficients[i] -= self.dots[0] * self.transform[i, k]
                if not finite(self.coefficients[i]):
                    ti.atomic_max(self.invalid[None], 1)

    @ti.kernel
    def _accept(self):
        self._accept_column()

    # Metric stage: in-place B-inner-product sweep over V (``basis``) with images B V.
    # Column j reads column j before any write; writes go to column rank <= j.

    @ti.func
    def _metric_prepare_column(self, j: ti.i32):
        if j == 0:
            self.source_rank[None] = self.rank[None]
            self.rank[None] = 0
        for chunk in range(self.chunks):
            peak = ti.i64(0)
            for step in range(CHUNK):
                i = chunk * CHUNK + step
                if i < self.size and j < self.source_rank[None]:
                    value = self.basis[i, j]
                    if not finite(value) or not finite(self.image[i, j]):
                        ti.atomic_max(self.invalid[None], 1)
                    peak = ti.max(peak, magnitude_bits(value))
            self.scale_partials[j, chunk] = ti.bit_cast(peak, ti.f64)
        self._commit_scale(j)
        for i in range(self.size):
            self.scratch[i] = 0.0
            self.scratch_image[i] = 0.0
            if j < self.source_rank[None] and self.scale[None] > 0.0 and self.invalid[None] == 0:
                self.scratch[i] = self.basis[i, j] / self.scale[None]
                self.scratch_image[i] = self.image[i, j] / self.scale[None]
        for k in range(self.capacity):
            self.coefficients[k] = 0.0
            if j < self.source_rank[None] and self.scale[None] > 0.0 and self.invalid[None] == 0:
                self.coefficients[k] = self.transform[k, j] / self.scale[None]

    @ti.func
    def _metric_norm_parts(self):
        for chunk in range(self.chunks):
            acc = ti.Matrix.zero(ti.f64, 2, self.lanes)
            zero = self.opaque_zero()
            for step in range(CHUNK // self.lanes):
                for lane in ti.static(range(self.lanes)):
                    i = chunk * CHUNK + step * self.lanes + lane
                    if i < self.size:
                        acc = lanes_add(
                            acc, lane, self.scratch[i] * self.scratch_image[i], zero, self.guarded
                        )
            self.partials[0, chunk] = lanes_total(acc, zero, self.guarded)

    @ti.func
    def _metric_project_batched(self):
        for chunk, k in ti.ndrange(self.chunks, self.capacity):
            acc = ti.Matrix.zero(ti.f64, 2, self.lanes)
            zero = self.opaque_zero()
            if k < self.rank[None]:
                for step in range(CHUNK // self.lanes):
                    for lane in ti.static(range(self.lanes)):
                        i = chunk * CHUNK + step * self.lanes + lane
                        if i < self.size:
                            acc = lanes_add(
                                acc, lane, self.image[i, k] * self.scratch[i], zero, self.guarded
                            )
            self.partials[k, chunk] = lanes_total(acc, zero, self.guarded)
        for k in range(self.capacity):
            total, correction = ti.cast(0.0, ti.f64), ti.cast(0.0, ti.f64)
            zero = self.opaque_zero()
            for chunk in range(self.chunks):
                total, correction = kahan_add(
                    total, correction, self.partials[k, chunk], zero, self.guarded
                )
            self.dots[k] = total
        for i in range(self.size):
            value = self.scratch[i]
            image = self.scratch_image[i]
            for k in range(self.rank[None]):
                value -= self.dots[k] * self.basis[i, k]
                image -= self.dots[k] * self.image[i, k]
            self.scratch[i] = value
            self.scratch_image[i] = image
        for i in range(self.capacity):
            value = self.coefficients[i]
            for k in range(self.rank[None]):
                value -= self.dots[k] * self.transform[i, k]
            self.coefficients[i] = value
            if self.rank[None] > 0 and not finite(value):
                ti.atomic_max(self.invalid[None], 1)

    @ti.func
    def _metric_accept_column(self, j: ti.i32):
        accepted = (
            self.invalid[None] == 0
            and self.norm[None] > 0.0
            and self.norm[None] > self.rank_tolerance**2 * self.original[None]
        )
        k = self.rank[None]
        for i in range(self.size):
            if accepted:
                root = ti.sqrt(self.norm[None])
                self.basis[i, k] = self.scratch[i] / root
                self.image[i, k] = self.scratch_image[i] / root
        for i in range(self.capacity):
            if accepted:
                self.transform[i, k] = self.coefficients[i] / ti.sqrt(self.norm[None])
                if not finite(self.transform[i, k]):
                    ti.atomic_max(self.invalid[None], 1)
        if accepted:
            self.rank[None] += 1
        # After the last column, clear the consumed tail of the in-place sweep.
        for i, m in ti.ndrange(self.size, self.capacity):
            if j == self.capacity - 1 and m >= self.rank[None]:
                self.basis[i, m] = 0.0
                self.image[i, m] = 0.0
        for i, m in self.transform:
            if j == self.capacity - 1 and m >= self.rank[None]:
                self.transform[i, m] = 0.0

    @ti.kernel
    def _metric_column(self, j: ti.i32):
        self._metric_prepare_column(j)
        self._metric_norm_parts()
        self._fold_row(0)
        self._metric_project_batched()
        self._metric_project_batched()
        self._metric_norm_parts()
        self._fold_row(2)
        self._metric_accept_column(j)

    @ti.kernel
    def _metric_prepare(self, j: ti.i32):
        self._metric_prepare_column(j)

    @ti.kernel
    def _metric_sum_parts(self, k: ti.i32):
        for chunk in range(self.chunks):
            acc = ti.Matrix.zero(ti.f64, 2, self.lanes)
            zero = self.opaque_zero()
            for step in range(CHUNK // self.lanes):
                for lane in ti.static(range(self.lanes)):
                    i = chunk * CHUNK + step * self.lanes + lane
                    if i < self.size:
                        value = self.scratch[i] * self.scratch_image[i]
                        if k >= 0:
                            value = ti.cast(0.0, ti.f64)
                            if k < self.rank[None]:
                                value = self.image[i, k] * self.scratch[i]
                        acc = lanes_add(acc, lane, value, zero, self.guarded)
            self.partials[0, chunk] = lanes_total(acc, zero, self.guarded)

    @ti.kernel
    def _metric_subtract(self, k: ti.i32):
        for i in range(self.size):
            if k < self.rank[None]:
                self.scratch[i] -= self.dots[0] * self.basis[i, k]
                self.scratch_image[i] -= self.dots[0] * self.image[i, k]
        for i in range(self.capacity):
            if k < self.rank[None]:
                self.coefficients[i] -= self.dots[0] * self.transform[i, k]
                if not finite(self.coefficients[i]):
                    ti.atomic_max(self.invalid[None], 1)

    @ti.kernel
    def _metric_accept(self, j: ti.i32):
        self._metric_accept_column(j)
