"""Scaled serial cyclic Jacobi for small projected symmetric matrices."""

import math

import taichi as ti

from .block_ops import finite
from .scales import INFINITY_BITS, magnitude_bits, usable_scale

# Up to this capacity the decomposition uses thread-local matrices, above it global fields:
# Taichi unrolls a local matrix to capacity^2 slots (capacity 48 compiles in 17 s, 96 in 280 s).
LOCAL_CAPACITY = 16


@ti.data_oriented
class ProjectedJacobi:
    """Fixed-capacity serial cyclic Jacobi on one device thread, certified before use.

    ``solve_device(order)`` reads the order from a scalar field. The matrix is
    max-scaled; relative asymmetry above ``symmetry_tolerance``, a nonfinite entry
    or a non-zero subnormal scale gives status 3, otherwise the symmetric part ``(M + M^T)/2`` is decomposed. Status 1 only
    when off-diagonal, orthogonality and residual checks pass, else 2. The serial
    pivot order avoids two-sided update races. ``asymmetry`` keeps the running
    maximum until :meth:`reset_asymmetry`.

    Runs on one rank only: it takes no reduction provider and decomposes the
    projected matrix held on its own rank; on a problem split between ranks that
    matrix is rank-local and the eigenpairs are wrong.
    """

    def __init__(
        self,
        capacity,
        dtype=ti.f64,
        sweeps=40,
        tolerance=1e-13,
        symmetry_tolerance=None,
        local=None,
    ):
        if dtype != ti.f64:
            raise ValueError("projected algebra requires f64")
        if capacity < 1 or sweeps < 1 or tolerance <= 0:
            raise ValueError("invalid projected solver settings")
        if symmetry_tolerance is None:
            symmetry_tolerance = 10 * tolerance
        if not math.isfinite(symmetry_tolerance) or symmetry_tolerance <= 0:
            raise ValueError("symmetry_tolerance must be finite and positive")
        self.capacity = capacity
        self.sweeps = sweeps
        self.tolerance = tolerance
        self.symmetry_tolerance = float(symmetry_tolerance)
        self.local = bool(capacity <= LOCAL_CAPACITY if local is None else local)
        self.matrix = ti.field(dtype, shape=(capacity, capacity))
        self.work = ti.field(dtype, shape=(capacity, capacity))
        self.vectors = ti.field(dtype, shape=(capacity, capacity))
        self.values = ti.field(dtype, shape=capacity)
        self.status = ti.field(ti.i32, shape=())
        self.defect = ti.field(dtype, shape=())
        self.asymmetry = ti.field(dtype, shape=())

    @ti.kernel
    def reset_asymmetry(self):
        self.asymmetry[None] = 0.0

    @ti.func
    def rotation(self, apq, app, aqq):
        """Jacobi rotation annihilating ``apq``: returns ``(c, s, t)``."""
        delta = (aqq - app) * 0.5
        t = ti.cast(1.0, ti.f64)
        if delta != 0.0:
            # hypot in bounded normalized coordinates avoids tau overflow.
            t = apq / (delta + ti.math.sign(delta) * ti.sqrt(delta * delta + apq * apq))
        c = 1.0 / ti.sqrt(1.0 + t * t)
        return c, t * c, t

    @ti.func
    def _matrix_scale(self, n, bad):
        """``(max |M|, bad)`` over the leading ``n x n`` block, the maximum from the value bits.

        Nonfinite entries set ``bad``; NaN entries are left out of the maximum, as
        the float maximum left them out, so the ``asymmetry`` reported for such a
        matrix is the one of its other entries. A non-zero subnormal maximum also
        sets ``bad`` (status 3) and is returned as zero: dividing by it gives a
        result that depends on the thread's flush-to-zero mode (see :mod:`.scales`),
        and the batched solver refuses the same matrix.
        """
        peak = ti.i64(0)
        for i in range(n):
            for j in range(n):
                a = self.matrix[i, j]
                if not finite(a):
                    bad = 1
                bits = magnitude_bits(a)
                if bits <= ti.i64(INFINITY_BITS):
                    peak = ti.max(peak, bits)
        if peak != 0 and not usable_scale(peak):
            bad = 1
            peak = 0
        return ti.bit_cast(peak, ti.f64), bad

    @ti.kernel
    def solve_device(self, order: ti.template()):
        requested = order[None]
        # Serialized single-trip loop: the whole decomposition is one backend task.
        ti.loop_config(serialize=True)
        for _ in range(1):
            n = ti.min(ti.max(requested, 0), self.capacity)
            bad = ti.cast(requested < 1 or requested > self.capacity, ti.i32)
            self.status[None] = 0
            scale, bad = self._matrix_scale(n, bad)
            if ti.static(self.local):
                self._decompose_local(n, scale, bad)
            else:
                self._decompose_fields(n, scale, bad)

    @ti.func
    def _decompose_local(self, n, scale, bad):
        symmetry = ti.cast(0.0, ti.f64)
        work = ti.Matrix.zero(ti.f64, self.capacity, self.capacity)
        vectors = ti.Matrix.zero(ti.f64, self.capacity, self.capacity)
        for i in range(self.capacity):
            for j in range(self.capacity):
                vectors[i, j] = ti.cast(i == j, ti.f64)
                if i < n and j < n and scale > 0.0:
                    symmetry = ti.max(
                        symmetry, ti.abs(self.matrix[i, j] / scale - self.matrix[j, i] / scale)
                    )
                    work[i, j] = 0.5 * (self.matrix[i, j] / scale + self.matrix[j, i] / scale)
        self.asymmetry[None] = ti.max(self.asymmetry[None], symmetry)
        if bad == 0 and symmetry <= self.symmetry_tolerance:
            sweep = 0
            rotating = 1
            while sweep < self.sweeps and rotating == 1:
                rotating = 0
                for p in range(n):
                    for q in range(p + 1, n):
                        apq = work[p, q]
                        if ti.abs(apq) > self.tolerance:
                            rotating = 1
                            app = work[p, p]
                            aqq = work[q, q]
                            c, s, t = self.rotation(apq, app, aqq)
                            work[p, p] = app - t * apq
                            work[q, q] = aqq + t * apq
                            work[p, q] = 0.0
                            work[q, p] = 0.0
                            for k in range(n):
                                if k != p and k != q:
                                    x = work[k, p]
                                    y = work[k, q]
                                    work[k, p] = c * x - s * y
                                    work[p, k] = work[k, p]
                                    work[k, q] = s * x + c * y
                                    work[q, k] = work[k, q]
                                x = vectors[k, p]
                                y = vectors[k, q]
                                vectors[k, p] = c * x - s * y
                                vectors[k, q] = s * x + c * y
                sweep += 1
            for i in range(n):
                self.values[i] = work[i, i] * scale
            for i in range(n):
                best = i
                for j in range(i + 1, n):
                    if self.values[j] < self.values[best]:
                        best = j
                v = self.values[i]
                self.values[i] = self.values[best]
                self.values[best] = v
                for k in range(n):
                    v = vectors[k, i]
                    vectors[k, i] = vectors[k, best]
                    vectors[k, best] = v
            defect = ti.cast(0.0, ti.f64)
            orthogonality = ti.cast(0.0, ti.f64)
            offdiag = ti.cast(0.0, ti.f64)
            for i in range(n):
                for j in range(n):
                    if i != j:
                        offdiag = ti.max(offdiag, ti.abs(work[i, j]))
                    dot = ti.cast(0.0, ti.f64)
                    for k in range(n):
                        dot += vectors[k, i] * vectors[k, j]
                    orthogonality = ti.max(orthogonality, ti.abs(dot - ti.cast(i == j, ti.f64)))
                    value = ti.cast(0.0, ti.f64)
                    for k in range(n):
                        if scale > 0.0:
                            symmetric = 0.5 * (
                                self.matrix[i, k] / scale + self.matrix[k, i] / scale
                            )
                            value += symmetric * vectors[k, j]
                    if scale > 0.0:
                        value -= self.values[j] / scale * vectors[i, j]
                    defect = ti.max(defect, ti.abs(value))
                    if not finite(value) or not finite(self.values[j]):
                        bad = 1
            for i in range(self.capacity):
                for j in range(self.capacity):
                    self.vectors[i, j] = vectors[i, j]
            self.defect[None] = defect
            self.status[None] = 1
            if (
                bad
                or defect > self.tolerance * 20 * n
                or orthogonality > self.tolerance * 20 * n
                or offdiag > self.tolerance
            ):
                self.status[None] = 2
        else:
            for i in range(self.capacity):
                for j in range(self.capacity):
                    self.vectors[i, j] = ti.cast(i == j, ti.f64)
            self.status[None] = 3

    @ti.func
    def _decompose_fields(self, n, scale, bad):
        symmetry = ti.cast(0.0, ti.f64)
        for i in range(self.capacity):
            for j in range(self.capacity):
                self.vectors[i, j] = ti.cast(i == j, ti.f64)
                self.work[i, j] = 0.0
                if i < n and j < n and scale > 0.0:
                    symmetry = ti.max(
                        symmetry, ti.abs(self.matrix[i, j] / scale - self.matrix[j, i] / scale)
                    )
                    self.work[i, j] = 0.5 * (self.matrix[i, j] / scale + self.matrix[j, i] / scale)
        self.asymmetry[None] = ti.max(self.asymmetry[None], symmetry)
        if bad == 0 and symmetry <= self.symmetry_tolerance:
            sweep = 0
            rotating = 1
            while sweep < self.sweeps and rotating == 1:
                rotating = 0
                for p in range(n):
                    for q in range(p + 1, n):
                        apq = self.work[p, q]
                        if ti.abs(apq) > self.tolerance:
                            rotating = 1
                            app = self.work[p, p]
                            aqq = self.work[q, q]
                            c, s, t = self.rotation(apq, app, aqq)
                            self.work[p, p] = app - t * apq
                            self.work[q, q] = aqq + t * apq
                            self.work[p, q] = 0.0
                            self.work[q, p] = 0.0
                            for k in range(n):
                                if k != p and k != q:
                                    x = self.work[k, p]
                                    y = self.work[k, q]
                                    self.work[k, p] = c * x - s * y
                                    self.work[p, k] = self.work[k, p]
                                    self.work[k, q] = s * x + c * y
                                    self.work[q, k] = self.work[k, q]
                                x = self.vectors[k, p]
                                y = self.vectors[k, q]
                                self.vectors[k, p] = c * x - s * y
                                self.vectors[k, q] = s * x + c * y
                sweep += 1
            for i in range(n):
                self.values[i] = self.work[i, i] * scale
            for i in range(n):
                best = i
                for j in range(i + 1, n):
                    if self.values[j] < self.values[best]:
                        best = j
                v = self.values[i]
                self.values[i] = self.values[best]
                self.values[best] = v
                for k in range(n):
                    v = self.vectors[k, i]
                    self.vectors[k, i] = self.vectors[k, best]
                    self.vectors[k, best] = v
            defect = ti.cast(0.0, ti.f64)
            orthogonality = ti.cast(0.0, ti.f64)
            offdiag = ti.cast(0.0, ti.f64)
            for i in range(n):
                for j in range(n):
                    if i != j:
                        offdiag = ti.max(offdiag, ti.abs(self.work[i, j]))
                    dot = ti.cast(0.0, ti.f64)
                    for k in range(n):
                        dot += self.vectors[k, i] * self.vectors[k, j]
                    orthogonality = ti.max(orthogonality, ti.abs(dot - ti.cast(i == j, ti.f64)))
                    value = ti.cast(0.0, ti.f64)
                    for k in range(n):
                        if scale > 0.0:
                            symmetric = 0.5 * (
                                self.matrix[i, k] / scale + self.matrix[k, i] / scale
                            )
                            value += symmetric * self.vectors[k, j]
                    if scale > 0.0:
                        value -= self.values[j] / scale * self.vectors[i, j]
                    defect = ti.max(defect, ti.abs(value))
                    if not finite(value) or not finite(self.values[j]):
                        bad = 1
            self.defect[None] = defect
            self.status[None] = 1
            if (
                bad
                or defect > self.tolerance * 20 * n
                or orthogonality > self.tolerance * 20 * n
                or offdiag > self.tolerance
            ):
                self.status[None] = 2
        else:
            self.status[None] = 3
