"""Batched LOBPCG (:class:`BatchedLOBPCGSolver`): independent Euclidean pencils on a leading field axis.

Operator callbacks receive ``(batch, N, columns)`` fields; recurrence, rank
compression, Ritz step and status stay per field. f64 only, block size <= 4, fixed
linear symmetric operator, identity metric and preconditioner.
"""

import math

import numpy as np
import taichi as ti

from .base import EigenStatus
from .batched_projected import BatchedProjectedJacobi
from .block_ops import fast_math_enabled, finite, kahan_add
from .scales import INFINITY_BITS, SMALLEST_NORMAL_BITS, magnitude_bits, usable_scale


@ti.data_oriented
class BatchedLOBPCGSolver:
    """A bounded batch of independent smallest-algebraic eigenproblems.

    Runs on one rank only: it takes no reduction provider, so on fields split
    between ranks its block inner products, Rayleigh quotients and residual norms
    are rank-local and the eigenpairs are wrong.
    """

    def __init__(
        self,
        size,
        batch_size,
        *,
        block_size=4,
        nev=1,
        maxiter=100,
        rtol=0.0,
        atol=2e-12,
        poll_interval=None,
        memory_budget_bytes=None,
        final_reorthogonalize=False,
        reuse_operator_images=False,
        image_refresh_interval=20,
    ):
        if not 1 <= batch_size <= 4 or not 1 <= block_size <= min(4, size):
            raise ValueError("batch size and block size must be in [1, 4]")
        if not 0 <= maxiter <= 5000 or not all(math.isfinite(t) and t >= 0 for t in (rtol, atol)):
            raise ValueError("invalid iteration budget or tolerances")
        if poll_interval is not None and (isinstance(poll_interval, bool) or poll_interval < 1):
            raise ValueError("poll interval must be positive or None")
        self.n, self.batch_size, self.b = int(size), int(batch_size), int(block_size)
        if not 1 <= nev <= self.b:
            raise ValueError("nev must be within the block")
        self.nev = int(nev)
        self.c, self.chunks = 3 * self.b, (self.n + 255) // 256
        self.maxiter, self.rtol, self.atol = maxiter, rtol, atol
        # Decode f64 bits on device: a Python float would round through default_fp
        # and can underflow tiny tolerances.
        self.atol_bits = int(np.float64(atol).view(np.uint64))
        self.rtol_bits = int(np.float64(rtol).view(np.uint64))
        self.poll_interval = poll_interval
        self.final_reorthogonalize = bool(final_reorthogonalize)
        self.guarded = fast_math_enabled()
        if ti.lang.impl.current_cfg().arch not in (ti.cpu, ti.cuda):
            raise ValueError("batched f64 qualification supports CPU and CUDA only")
        self.operator = None
        self.masked_operator = None
        self.reuse_operator_images = bool(reuse_operator_images)
        self.image_refresh_interval = int(image_refresh_interval)
        if self.image_refresh_interval < 1:
            raise ValueError("image refresh interval must be positive")
        owned_floats = self.batch_size * (
            self.n * (23 * self.b + 1)
            + 4 * self.c**2
            + self.c * self.b
            + 3 * self.c
            + 6 * self.b
            + 5
            + self.chunks * (self.c**2 + self.c + 4 + 3 * self.b)
        )
        owned_integers = self.batch_size * (self.b + 12)
        workspace_bytes = 8 * owned_floats + 4 * owned_integers
        start_bytes = 8 * self.batch_size * self.n * self.b
        self.memory_bytes = workspace_bytes + start_bytes
        if memory_budget_bytes is not None and self.memory_bytes > memory_budget_bytes:
            raise MemoryError("batched eigensolver workspace exceeds memory budget")
        self.allocation_manifest = {
            "workspace_bytes": workspace_bytes,
            "start_reserved_bytes": start_bytes,
            "total_bytes_upper_bound": self.memory_bytes,
            "batch_size": self.batch_size,
            "shared_metric_bytes": 0,
        }
        for name in (
            "X",
            "AX",
            "R",
            "W",
            "AW",
            "P",
            "AP",
            "next_X",
            "next_AX",
            "next_P",
            "next_AP",
        ):
            setattr(self, name, ti.field(ti.f64, shape=(self.batch_size, self.n, self.b)))
        for name in ("S", "AS", "U", "AU"):
            setattr(self, name, ti.field(ti.f64, shape=(self.batch_size, self.n, self.c)))
        self.T = ti.field(ti.f64, shape=(self.batch_size, self.c, self.c))
        self.coeff = ti.field(ti.f64, shape=(self.batch_size, self.c, self.b))
        self.q = ti.field(ti.f64, shape=(self.batch_size, self.n))
        self.qcoef = ti.field(ti.f64, shape=(self.batch_size, self.c))
        self.dots = ti.field(ti.f64, shape=(self.batch_size, self.c))
        self.parts = ti.field(ti.f64, shape=(self.batch_size, self.c, self.chunks))
        self.gram_parts = ti.field(ti.f64, shape=(self.batch_size, self.c, self.c, self.chunks))
        self.norm_parts = ti.field(ti.f64, shape=(self.batch_size, 4, self.chunks))
        self.cert_peaks = ti.field(ti.f64, shape=(self.batch_size, 3, self.b, self.chunks))
        self.cert_scales = ti.field(ti.f64, shape=(self.batch_size, 3, self.b))
        self.scale = ti.field(ti.f64, shape=self.batch_size)
        self.original_norm = ti.field(ti.f64, shape=self.batch_size)
        self.rank = ti.field(ti.i32, shape=self.batch_size)
        self.accept = ti.field(ti.i32, shape=self.batch_size)
        self.status = ti.field(ti.i32, shape=self.batch_size)
        self.iterations = ti.field(ti.i32, shape=self.batch_size)
        self.operator_count = ti.field(ti.i32, shape=self.batch_size)
        self.operator_callback_count = ti.field(ti.i32, shape=self.batch_size)
        self.refresh_flags = ti.field(ti.i32, shape=self.batch_size)
        self.cache_projected_retries = ti.field(ti.i32, shape=self.batch_size)
        self.reorthogonalized = ti.field(ti.i32, shape=self.batch_size)
        # Always 0 and read only by ``_zero``: the source of the fast-math guard zero.
        self.guard_zero = ti.field(ti.i32, shape=self.batch_size)
        self.values = ti.field(ti.f64, shape=(self.batch_size, self.b))
        self.residuals = ti.field(ti.f64, shape=(self.batch_size, self.b))
        self.normalized_residuals = ti.field(ti.f64, shape=(self.batch_size, self.b))
        self.converged = ti.field(ti.i32, shape=(self.batch_size, self.b))
        self.converged_count = ti.field(ti.i32, shape=self.batch_size)
        self.orthogonality = ti.field(ti.f64, shape=self.batch_size)
        self.projected = BatchedProjectedJacobi(self.batch_size, self.c)
        self.status_polls = self.scheduled_iterations = 0

    def set_operator(self, callback, *, fixed_linear=False, masked_callback=None):
        """Register a fixed linear symmetric action on every independent field.

        ``masked_callback`` must apply the same action, preserve inactive outputs and
        never read their inputs; it enables one fresh-image retry per failed projection.
        """
        if not callable(callback):
            raise TypeError("operator must be callable")
        if self.reuse_operator_images and not fixed_linear:
            raise ValueError("cached operator images require a fixed linear action")
        self.operator = callback
        if masked_callback is not None and not callable(masked_callback):
            raise TypeError("masked operator must be callable")
        self.masked_operator = masked_callback

    def solve_device(self, start):
        if self.operator is None:
            raise RuntimeError("set_operator is required")
        if start.dtype != ti.f64 or tuple(start.shape) != (self.batch_size, self.n, self.b):
            raise ValueError("start must have shape (batch, N, block_size) and f64 dtype")
        if any(start is v for v in vars(self).values()):
            raise ValueError("start must not alias solver workspace")
        self.status_polls = self.scheduled_iterations = 0
        self._initialize(start)
        self._trial(False)
        self._compress(self.b)
        self._rank_check()
        self._apply(self.AU, self.U, self.b)
        self._ritz(False)
        self._certificate(False)
        for step in range(self.maxiter):
            if self.poll_interval is not None and step % self.poll_interval == 0:
                self.status_polls += 1
                if np.all(self.status.to_numpy() != 0):
                    break
            self.scheduled_iterations += 1
            self._direction()
            if self.reuse_operator_images and self.image_refresh_interval > 1:
                self._apply(self.AW, self.W, self.b)
            self._trial(True)
            self._compress(self.c)
            self._rank_check()
            if self.reuse_operator_images and (step + 1) % self.image_refresh_interval != 0:
                self._carry_images()
            else:
                self._apply(self.AU, self.U, self.c)
            self._ritz(
                True,
                carried=self.reuse_operator_images
                and (step + 1) % self.image_refresh_interval != 0,
            )
            if (
                self.reuse_operator_images
                and self.image_refresh_interval > 1
                and (step + 1) % self.image_refresh_interval == 0
            ):
                self._apply(self.next_AP, self.P, self.b)
                self._commit_refreshed_search_image()
            self._certificate(False)
        if self.final_reorthogonalize:
            self._trial_final()
            self._compress(self.b, final=True)
            self._commit_final()
        self._apply(self.next_AX, self.X, self.b, final=True)
        self._commit_final_image()
        if self.final_reorthogonalize:
            self._rayleigh_after_reorth()
        self._certificate(True)
        return self

    def _apply(self, out, inp, columns, final=False):
        self.operator(out, inp, columns)
        self._count_operator(columns, final)

    def _compress(self, columns, final=False):
        self._orth_reset()
        for col in range(columns):
            self._column_peaks(col)
            self._column_prepare(col)
            self._norm_parts()
            self._save_original_norm()
            for _ in range(2):
                self._dot_parts()
                self._dot_fold()
                self._deflate()
            self._norm_parts()
            self._decide_column(final)
            self._commit_column()

    def _ritz(self, full, carried=False):
        self._gram_parts(False)
        self._gram_fold(False)
        self.projected.solve_device(self.rank)
        if carried and self.masked_operator is not None:
            self._projection_retry_flags()
            self.masked_operator(self.AU, self.U, self.c, self.refresh_flags)
            self._count_masked_operator(self.c)
            self._gram_parts(True)
            self._gram_fold(True)
            self.projected.solve_masked(self.rank, self.refresh_flags)
        self._coefficients()
        self._update(full)
        self._commit(full)
        if carried and self.masked_operator is not None:
            self._live_refresh_flags()
            self.masked_operator(self.next_AP, self.P, self.b, self.refresh_flags)
            self._count_masked_operator(self.b)
            self._commit_retry_search_image()

    @ti.func
    def _zero(self, f):
        """A u64 zero the compiler cannot prove, for the guarded Kahan steps.

        It comes from ``guard_zero``, which nothing writes, not from ``status``:
        inside ``if status[f] == 0`` the compiler knows ``status[f] < 0`` is false,
        turns the zero into a constant and fast math then drops the compensation.
        """
        return ti.cast(self.guard_zero[f] < 0, ti.u64)

    @ti.kernel
    def _initialize(self, start: ti.template()):
        for f, i, j in self.X:
            self.X[f, i, j] = start[f, i, j]
            self.P[f, i, j] = ti.cast(0.0, ti.f64)
            self.AP[f, i, j] = ti.cast(0.0, ti.f64)
            self.AX[f, i, j] = ti.cast(0.0, ti.f64)
            if i == 0:
                self.converged[f, j] = 0
                self.values[f, j] = ti.cast(0.0, ti.f64)
        for f in range(self.batch_size):
            self.status[f] = 0
            self.iterations[f] = 0
            self.operator_count[f] = 0
            self.operator_callback_count[f] = 0
            self.refresh_flags[f] = 0
            self.cache_projected_retries[f] = 0
            self.reorthogonalized[f] = 0
            self.projected.asymmetry[f] = ti.cast(0.0, ti.f64)

    @ti.kernel
    def _count_operator(self, columns: ti.template(), final: ti.template()):
        for f in range(self.batch_size):
            if self.status[f] == 0 or (ti.static(final) and self.status[f] <= 2):
                self.operator_count[f] += columns
                self.operator_callback_count[f] += 1

    @ti.kernel
    def _projection_retry_flags(self):
        for f in range(self.batch_size):
            self.refresh_flags[f] = ti.cast(
                self.status[f] == 0 and self.projected.status[f] != 1, ti.i32
            )
            self.cache_projected_retries[f] += self.refresh_flags[f]

    @ti.kernel
    def _count_masked_operator(self, columns: ti.template()):
        for f in range(self.batch_size):
            if self.refresh_flags[f] and self.status[f] == 0:
                self.operator_count[f] += columns
                self.operator_callback_count[f] += 1

    @ti.kernel
    def _live_refresh_flags(self):
        for f in range(self.batch_size):
            if self.status[f] != 0:
                self.refresh_flags[f] = 0

    @ti.kernel
    def _commit_retry_search_image(self):
        for f, i, j in self.AP:
            if self.refresh_flags[f] and self.status[f] == 0:
                self.AP[f, i, j] = self.next_AP[f, i, j]

    @ti.kernel
    def _direction(self):
        for f, i, j in self.W:
            self.W[f, i, j] = ti.cast(0.0, ti.f64)
            if self.status[f] == 0 and self.converged[f, j] == 0:
                self.W[f, i, j] = self.R[f, i, j]

    @ti.kernel
    def _trial(self, full: ti.template()):
        for f, i, j in self.S:
            value, image = ti.cast(0.0, ti.f64), ti.cast(0.0, ti.f64)
            if self.status[f] == 0:
                if j < self.b:
                    value = self.X[f, i, j]
                    image = self.AX[f, i, j]
                elif ti.static(full):
                    if j < 2 * self.b:
                        value = self.W[f, i, j - self.b]
                        image = self.AW[f, i, j - self.b]
                    else:
                        value = self.P[f, i, j - 2 * self.b]
                        image = self.AP[f, i, j - 2 * self.b]
            self.S[f, i, j], self.AS[f, i, j] = value, image

    @ti.kernel
    def _trial_final(self):
        for f, i, j in self.S:
            self.S[f, i, j] = ti.cast(0.0, ti.f64)
            if self.status[f] <= 2 and j < self.b:
                self.S[f, i, j] = self.X[f, i, j]

    @ti.kernel
    def _orth_reset(self):
        for f, i, j in self.U:
            self.U[f, i, j] = ti.cast(0.0, ti.f64)
        for f, i, j in self.T:
            self.T[f, i, j] = ti.cast(0.0, ti.f64)
        for f in range(self.batch_size):
            self.rank[f] = 0

    @ti.kernel
    def _column_peaks(self, col: ti.i32):
        """Column scale ``max |S[f, :, col]|`` from the value bits (see :mod:`.scales`).

        A non-zero scale that :func:`usable_scale` refuses (a subnormal; NaN)
        sets status 4 like nonfinite data, and the scale is stored as zero so
        no thread divides by it. Chunk maxima are kept as bits in ``norm_parts``.
        """
        for f, chunk in ti.ndrange(self.batch_size, self.chunks):
            peak = ti.i64(0)
            for step in range(256):
                i = chunk * 256 + step
                if i < self.n:
                    v = self.S[f, i, col]
                    peak = ti.max(peak, magnitude_bits(v))
                    if not finite(v):
                        ti.atomic_max(self.status[f], 4)
            self.norm_parts[f, 0, chunk] = ti.bit_cast(peak, ti.f64)
        for f in range(self.batch_size):
            peak = ti.i64(0)
            for chunk in range(self.chunks):
                peak = ti.max(peak, ti.bit_cast(self.norm_parts[f, 0, chunk], ti.i64))
            if peak != 0 and not usable_scale(peak):
                ti.atomic_max(self.status[f], 4)
                peak = 0
            self.scale[f] = ti.bit_cast(peak, ti.f64)

    @ti.kernel
    def _column_prepare(self, col: ti.i32):
        for f, i in self.q:
            self.q[f, i] = ti.cast(0.0, ti.f64)
            if self.scale[f] > ti.cast(0.0, ti.f64):
                self.q[f, i] = self.S[f, i, col] / self.scale[f]
        for f, j in self.qcoef:
            self.qcoef[f, j] = ti.cast(0.0, ti.f64)
            if j == col and self.scale[f] > ti.cast(0.0, ti.f64):
                self.qcoef[f, j] = ti.cast(1.0, ti.f64) / self.scale[f]

    @ti.kernel
    def _norm_parts(self):
        for f, chunk in ti.ndrange(self.batch_size, self.chunks):
            total, carry = ti.cast(0.0, ti.f64), ti.cast(0.0, ti.f64)
            for step in range(256):
                i = chunk * 256 + step
                if i < self.n:
                    total, carry = kahan_add(
                        total, carry, self.q[f, i] ** 2, self._zero(f), self.guarded
                    )
            self.norm_parts[f, 1, chunk] = total - carry

    @ti.kernel
    def _save_original_norm(self):
        for f in range(self.batch_size):
            total, carry = ti.cast(0.0, ti.f64), ti.cast(0.0, ti.f64)
            for chunk in range(self.chunks):
                total, carry = kahan_add(
                    total, carry, self.norm_parts[f, 1, chunk], self._zero(f), self.guarded
                )
            self.original_norm[f] = total - carry

    @ti.kernel
    def _dot_parts(self):
        for f, j, chunk in self.parts:
            total, carry = ti.cast(0.0, ti.f64), ti.cast(0.0, ti.f64)
            if j < self.rank[f]:
                for step in range(256):
                    i = chunk * 256 + step
                    if i < self.n:
                        total, carry = kahan_add(
                            total,
                            carry,
                            self.U[f, i, j] * self.q[f, i],
                            self._zero(f),
                            self.guarded,
                        )
            self.parts[f, j, chunk] = total - carry

    @ti.kernel
    def _dot_fold(self):
        for f, j in self.dots:
            total, carry = ti.cast(0.0, ti.f64), ti.cast(0.0, ti.f64)
            for chunk in range(self.chunks):
                total, carry = kahan_add(
                    total, carry, self.parts[f, j, chunk], self._zero(f), self.guarded
                )
            self.dots[f, j] = total - carry

    @ti.kernel
    def _deflate(self):
        for f, i in self.q:
            value = self.q[f, i]
            for j in range(self.rank[f]):
                value -= self.U[f, i, j] * self.dots[f, j]
            self.q[f, i] = value
        for f, k in self.qcoef:
            value = self.qcoef[f, k]
            for j in range(self.rank[f]):
                value -= self.T[f, k, j] * self.dots[f, j]
            self.qcoef[f, k] = value

    @ti.kernel
    def _decide_column(self, final: ti.template()):
        for f in range(self.batch_size):
            total, carry = ti.cast(0.0, ti.f64), ti.cast(0.0, ti.f64)
            for chunk in range(self.chunks):
                total, carry = kahan_add(
                    total, carry, self.norm_parts[f, 1, chunk], self._zero(f), self.guarded
                )
            norm = total - carry
            live = self.status[f] == 0
            if ti.static(final):
                live = self.status[f] <= 2
            self.accept[f] = ti.cast(
                live and finite(norm) and norm > ti.f64(1e-24) * self.original_norm[f],
                ti.i32,
            )
            self.scale[f] = ti.sqrt(ti.max(norm, ti.bit_cast(ti.u64(0x01A56E1FC2F8F359), ti.f64)))

    @ti.kernel
    def _commit_column(self):
        for f, i in self.q:
            if self.accept[f]:
                self.U[f, i, self.rank[f]] = self.q[f, i] / self.scale[f]
        for f, k in self.qcoef:
            if self.accept[f]:
                self.T[f, k, self.rank[f]] = self.qcoef[f, k] / self.scale[f]
        for f in range(self.batch_size):
            self.rank[f] += self.accept[f]

    @ti.kernel
    def _rank_check(self):
        for f in range(self.batch_size):
            if self.status[f] == 0 and self.rank[f] < self.b:
                self.status[f] = 3

    @ti.kernel
    def _carry_images(self):
        for f, i, j in self.AU:
            total, carry = ti.cast(0.0, ti.f64), ti.cast(0.0, ti.f64)
            if j < self.rank[f] and self.status[f] == 0:
                for k in range(self.c):
                    total, carry = kahan_add(
                        total,
                        carry,
                        self.AS[f, i, k] * self.T[f, k, j],
                        self._zero(f),
                        self.guarded,
                    )
            self.AU[f, i, j] = total - carry

    @ti.kernel
    def _gram_parts(self, masked: ti.template()):
        for f, p, q, chunk in self.gram_parts:
            selected = 1
            if ti.static(masked):
                selected = self.refresh_flags[f]
            if selected:
                total, carry = ti.cast(0.0, ti.f64), ti.cast(0.0, ti.f64)
                if p < self.rank[f] and q < self.rank[f]:
                    for step in range(256):
                        i = chunk * 256 + step
                        if i < self.n:
                            total, carry = kahan_add(
                                total,
                                carry,
                                self.U[f, i, p] * self.AU[f, i, q],
                                self._zero(f),
                                self.guarded,
                            )
                self.gram_parts[f, p, q, chunk] = total - carry

    @ti.kernel
    def _gram_fold(self, masked: ti.template()):
        for f, p, q in self.projected.matrix:
            selected = 1
            if ti.static(masked):
                selected = self.refresh_flags[f]
            if selected:
                total, carry = ti.cast(0.0, ti.f64), ti.cast(0.0, ti.f64)
                for chunk in range(self.chunks):
                    total, carry = kahan_add(
                        total, carry, self.gram_parts[f, p, q, chunk], self._zero(f), self.guarded
                    )
                self.projected.matrix[f, p, q] = total - carry

    @ti.kernel
    def _coefficients(self):
        for f, k, j in self.coeff:
            value = ti.cast(0.0, ti.f64)
            if self.status[f] == 0 and self.projected.status[f] == 1:
                for p in range(self.rank[f]):
                    value += self.T[f, k, p] * self.projected.vectors[f, p, j]
                if k == 0:
                    self.values[f, j] = self.projected.values[f, j]
            self.coeff[f, k, j] = value
        for f in range(self.batch_size):
            if self.status[f] == 0 and self.projected.status[f] != 1:
                self.status[f] = 5

    @ti.kernel
    def _update(self, full: ti.template()):
        for f, i, j in self.next_X:
            if self.status[f] == 0:
                x, ax, p, ap = (
                    ti.cast(0.0, ti.f64),
                    ti.cast(0.0, ti.f64),
                    ti.cast(0.0, ti.f64),
                    ti.cast(0.0, ti.f64),
                )
                ap_carry = ti.cast(0.0, ti.f64)
                for k in range(self.rank[f]):
                    x += self.U[f, i, k] * self.projected.vectors[f, k, j]
                    ax += self.AU[f, i, k] * self.projected.vectors[f, k, j]
                if ti.static(full):
                    if ti.static(
                        not self.reuse_operator_images or self.image_refresh_interval == 1
                    ):
                        ap = ax
                    for k in range(self.c):
                        if k >= self.b:
                            p += self.S[f, i, k] * self.coeff[f, k, j]
                            if ti.static(
                                self.reuse_operator_images and self.image_refresh_interval > 1
                            ):
                                ap, ap_carry = kahan_add(
                                    ap,
                                    ap_carry,
                                    self.AS[f, i, k] * self.coeff[f, k, j],
                                    self._zero(f),
                                    self.guarded,
                                )
                        elif ti.static(
                            not self.reuse_operator_images or self.image_refresh_interval == 1
                        ):
                            ap -= self.AX[f, i, k] * self.coeff[f, k, j]
                self.next_X[f, i, j], self.next_AX[f, i, j] = x, ax
                self.next_P[f, i, j], self.next_AP[f, i, j] = p, ap - ap_carry

    @ti.kernel
    def _commit(self, full: ti.template()):
        for f, i, j in self.X:
            if self.status[f] == 0:
                self.X[f, i, j], self.AX[f, i, j] = self.next_X[f, i, j], self.next_AX[f, i, j]
                self.P[f, i, j], self.AP[f, i, j] = self.next_P[f, i, j], self.next_AP[f, i, j]
                if ti.static(full):  # noqa: SIM102 -- compile-time specialization
                    if i == 0 and j == 0:
                        self.iterations[f] += 1

    @ti.kernel
    def _commit_refreshed_search_image(self):
        for f, i, j in self.AP:
            if self.status[f] == 0:
                self.AP[f, i, j] = self.next_AP[f, i, j]

    @ti.kernel
    def _commit_final(self):
        for f in range(self.batch_size):
            self.reorthogonalized[f] = ti.cast(
                self.status[f] <= 2 and self.rank[f] == self.b, ti.i32
            )
        for f, i, j in self.X:
            if self.reorthogonalized[f]:
                self.X[f, i, j] = self.U[f, i, j]

    @ti.kernel
    def _commit_final_image(self):
        for f, i, j in self.AX:
            if self.status[f] <= 2:
                self.AX[f, i, j] = self.next_AX[f, i, j]

    @ti.kernel
    def _rayleigh_after_reorth(self):
        for f, j, chunk in ti.ndrange(self.batch_size, self.b, self.chunks):
            numerator, nc, denominator, dc = (
                ti.cast(0.0, ti.f64),
                ti.cast(0.0, ti.f64),
                ti.cast(0.0, ti.f64),
                ti.cast(0.0, ti.f64),
            )
            for step in range(256):
                i = chunk * 256 + step
                if i < self.n:
                    numerator, nc = kahan_add(
                        numerator,
                        nc,
                        self.X[f, i, j] * self.AX[f, i, j],
                        self._zero(f),
                        self.guarded,
                    )
                    denominator, dc = kahan_add(
                        denominator, dc, self.X[f, i, j] ** 2, self._zero(f), self.guarded
                    )
            self.parts[f, j, chunk] = numerator - nc
            self.parts[f, self.b + j, chunk] = denominator - dc
        for f, j in self.values:
            if self.reorthogonalized[f]:
                numerator, denominator = ti.cast(0.0, ti.f64), ti.cast(0.0, ti.f64)
                for chunk in range(self.chunks):
                    numerator += self.parts[f, j, chunk]
                    denominator += self.parts[f, self.b + j, chunk]
                if finite(numerator) and finite(denominator) and denominator > 0:
                    self.values[f, j] = numerator / denominator
                else:
                    ti.atomic_max(self.status[f], 4)

    @ti.kernel
    def _certificate(self, final: ti.template()):
        # Scale each residual/operator/vector norm before squaring; norms
        # remain representable when individual squares overflow or underflow.
        # The scales are integer maxima of the value bits (see :mod:`.scales`),
        # kept as bits in ``cert_peaks``; NaN entries stay out of them, as the
        # float maximum left them out. A non-zero subnormal scale is stored as
        # zero, so its row's norm is zero on every thread: a float scale was
        # divided by on threads without flush-to-zero and seen as zero on
        # threads with it, and the single-vector certificate flushes it in its
        # serial decide step. It is not an error: the data is finite.
        for f, j, chunk in ti.ndrange(self.batch_size, self.b, self.chunks):
            peaks = ti.Vector.zero(ti.i64, 3)
            for step in range(256):
                i = chunk * 256 + step
                if i < self.n:
                    residual = self.AX[f, i, j] - self.values[f, j] * self.X[f, i, j]
                    self.R[f, i, j] = residual
                    if (
                        not finite(residual)
                        or not finite(self.AX[f, i, j])
                        or not finite(self.X[f, i, j])
                        or not finite(self.values[f, j])
                    ):
                        ti.atomic_max(self.status[f], 4)
                    entries = ti.Vector([residual, self.AX[f, i, j], self.X[f, i, j]])
                    for row in ti.static(range(3)):
                        bits = magnitude_bits(entries[row])
                        if bits <= ti.i64(INFINITY_BITS):
                            peaks[row] = ti.max(peaks[row], bits)
            for row in ti.static(range(3)):
                self.cert_peaks[f, row, j, chunk] = ti.bit_cast(peaks[row], ti.f64)
        for f, row, j in self.cert_scales:
            peak = ti.i64(0)
            for chunk in range(self.chunks):
                peak = ti.max(peak, ti.bit_cast(self.cert_peaks[f, row, j, chunk], ti.i64))
            if peak < ti.i64(SMALLEST_NORMAL_BITS):
                peak = 0
            self.cert_scales[f, row, j] = ti.bit_cast(peak, ti.f64)
        for f, j, chunk in ti.ndrange(self.batch_size, self.b, self.chunks):
            r, rc, a, ac, x, xc = (
                ti.cast(0.0, ti.f64),
                ti.cast(0.0, ti.f64),
                ti.cast(0.0, ti.f64),
                ti.cast(0.0, ti.f64),
                ti.cast(0.0, ti.f64),
                ti.cast(0.0, ti.f64),
            )
            for step in range(256):
                i = chunk * 256 + step
                if i < self.n:
                    if self.cert_scales[f, 0, j] > 0:
                        ratio = self.R[f, i, j] / self.cert_scales[f, 0, j]
                        r, rc = kahan_add(r, rc, ratio * ratio, self._zero(f), self.guarded)
                    if self.cert_scales[f, 1, j] > 0:
                        ratio = self.AX[f, i, j] / self.cert_scales[f, 1, j]
                        a, ac = kahan_add(a, ac, ratio * ratio, self._zero(f), self.guarded)
                    if self.cert_scales[f, 2, j] > 0:
                        ratio = self.X[f, i, j] / self.cert_scales[f, 2, j]
                        x, xc = kahan_add(x, xc, ratio * ratio, self._zero(f), self.guarded)
            self.parts[f, j, chunk] = r - rc
            self.parts[f, self.b + j, chunk] = a - ac
            self.parts[f, 2 * self.b + j, chunk] = x - xc
        for f, p, q, chunk in self.gram_parts:
            total, carry = ti.cast(0.0, ti.f64), ti.cast(0.0, ti.f64)
            if p < self.b and q < self.b:
                for step in range(256):
                    i = chunk * 256 + step
                    if i < self.n:
                        total, carry = kahan_add(
                            total,
                            carry,
                            self.X[f, i, p] * self.X[f, i, q],
                            self._zero(f),
                            self.guarded,
                        )
            self.gram_parts[f, p, q, chunk] = total - carry
        for f in range(self.batch_size):
            orth, count, bad = ti.cast(0.0, ti.f64), 0, 0
            for j in range(self.b):
                r, a, x = ti.cast(0.0, ti.f64), ti.cast(0.0, ti.f64), ti.cast(0.0, ti.f64)
                for chunk in range(self.chunks):
                    r += self.parts[f, j, chunk]
                    a += self.parts[f, self.b + j, chunk]
                    x += self.parts[f, 2 * self.b + j, chunk]
                nr, na, nx = (
                    self.cert_scales[f, 0, j] * ti.sqrt(ti.max(r, ti.cast(0.0, ti.f64))),
                    self.cert_scales[f, 1, j] * ti.sqrt(ti.max(a, ti.cast(0.0, ti.f64))),
                    self.cert_scales[f, 2, j] * ti.sqrt(ti.max(x, ti.cast(0.0, ti.f64))),
                )
                denominator = na + ti.abs(self.values[f, j]) * nx
                self.residuals[f, j] = nr
                self.normalized_residuals[f, j] = nr / ti.max(
                    denominator, ti.bit_cast(ti.u64(0x01A56E1FC2F8F359), ti.f64)
                )
                good = (
                    finite(nr)
                    and finite(na)
                    and finite(nx)
                    and finite(denominator)
                    and finite(self.values[f, j])
                )
                self.converged[f, j] = ti.cast(
                    good
                    and nx > 0
                    and nr
                    <= ti.bit_cast(ti.u64(self.atol_bits), ti.f64)
                    + ti.bit_cast(ti.u64(self.rtol_bits), ti.f64) * denominator,
                    ti.i32,
                )
                if j < self.nev:
                    count += self.converged[f, j]
                if not good:
                    bad = 1
                for k in range(self.b):
                    dot = ti.cast(0.0, ti.f64)
                    for chunk in range(self.chunks):
                        dot += self.gram_parts[f, j, k, chunk]
                    orth = ti.max(orth, ti.abs(dot - ti.cast(j == k, ti.f64)))
                    if not finite(dot):
                        bad = 1
            self.orthogonality[f] = orth
            self.converged_count[f] = count
            if bad:
                self.status[f] = ti.max(self.status[f], 4)
            elif self.status[f] == 0 or (ti.static(final) and self.status[f] <= 2):
                if count == self.nev and orth < ti.f64(1e-8):
                    self.status[f] = 1
                elif ti.static(final):
                    self.status[f] = 2
            if self.status[f] >= 3:
                self.converged_count[f] = 0
                for j in range(self.b):
                    self.converged[f, j] = 0

    def diagnostics(self):
        """Explicit final host boundary; never called by the iteration schedule."""
        arrays = {
            name: getattr(self, name).to_numpy()
            for name in (
                "values",
                "residuals",
                "normalized_residuals",
                "converged",
                "status",
                "iterations",
                "operator_count",
                "operator_callback_count",
                "cache_projected_retries",
                "converged_count",
                "orthogonality",
                "reorthogonalized",
            )
        }
        projected_status = self.projected.status.to_numpy()
        projected_asymmetry = self.projected.asymmetry.to_numpy()
        return [
            {
                "status": int(arrays["status"][f]),
                "status_name": EigenStatus(int(arrays["status"][f])).name,
                "values": arrays["values"][f].tolist(),
                "residuals": arrays["residuals"][f].tolist(),
                "normalized_residuals": arrays["normalized_residuals"][f].tolist(),
                "iterations": int(arrays["iterations"][f]),
                "operator_count": int(arrays["operator_count"][f]),
                "operator_callback_count": int(arrays["operator_callback_count"][f]),
                "cache_projected_retries": int(arrays["cache_projected_retries"][f]),
                "projected_final_status": int(projected_status[f]),
                "projected_asymmetry_max": float(projected_asymmetry[f]),
                "metric_count": 0,
                "preconditioner_count": 0,
                "projector_count": 0,
                "converged_count": int(arrays["converged_count"][f]),
                "orthogonality": float(arrays["orthogonality"][f]),
                "b_orthogonality": float(arrays["orthogonality"][f]),
                "scheduled_iterations": self.scheduled_iterations,
                "status_polls": self.status_polls,
                "final_reorthogonalized": int(arrays["reorthogonalized"][f])
                if self.final_reorthogonalize
                else None,
            }
            for f in range(self.batch_size)
        ]


# see lessons L454, L455, L456
