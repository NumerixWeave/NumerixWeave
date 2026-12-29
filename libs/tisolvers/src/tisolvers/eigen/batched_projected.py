"""Independent projected Jacobi decompositions, one device thread per field.

The cyclic sweep and gates match projected.ProjectedJacobi; no pivot can access another field."""

import math

import numpy as np
import taichi as ti

from .block_ops import finite
from .scales import INFINITY_BITS, magnitude_bits, usable_scale

LOCAL_CAPACITY = 16


@ti.data_oriented
class BatchedProjectedJacobi:
    """Batch of :class:`ProjectedJacobi` decompositions, one device thread per field.

    Runs on one rank only: it takes no reduction provider and decomposes the
    projected matrices held on its own rank; on a problem split between ranks
    those matrices are rank-local and the eigenpairs are wrong.
    """

    def __init__(
        self,
        batch_size,
        capacity,
        dtype=ti.f64,
        sweeps=40,
        tolerance=1e-13,
        symmetry_tolerance=None,
        local=None,
    ):
        self.batch_size = batch_size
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
        # Decode host f64 bits on device: casting a Python float first rounds
        # through ambient default_fp, which can underflow tiny tolerances.
        self.tolerance_bits = int(np.float64(tolerance).view(np.uint64))
        self.symmetry_tolerance_bits = int(np.float64(symmetry_tolerance).view(np.uint64))
        self.symmetry_tolerance = float(symmetry_tolerance)
        self.local = bool(capacity <= LOCAL_CAPACITY if local is None else local)
        self.matrix = ti.field(dtype, shape=(batch_size, capacity, capacity))
        self.work = ti.field(dtype, shape=(batch_size, capacity, capacity))
        self.vectors = ti.field(dtype, shape=(batch_size, capacity, capacity))
        self.values = ti.field(dtype, shape=(batch_size, capacity))
        self.status = ti.field(ti.i32, shape=(batch_size,))
        self.defect = ti.field(dtype, shape=(batch_size,))
        self.asymmetry = ti.field(dtype, shape=(batch_size,))

    @ti.kernel
    def reset_asymmetry(self):
        for f in range(self.batch_size):
            self.asymmetry[f,] = ti.cast(0.0, ti.f64)

    @ti.func
    def rotation(self, apq, app, aqq):
        """Jacobi rotation annihilating ``apq``: returns ``(c, s, t)``."""
        delta = (aqq - app) * ti.cast(0.5, ti.f64)
        t = ti.cast(1.0, ti.f64)
        if delta != ti.cast(0.0, ti.f64):
            t = apq / (delta + ti.math.sign(delta) * ti.sqrt(delta * delta + apq * apq))
        c = ti.cast(1.0, ti.f64) / ti.sqrt(ti.cast(1.0, ti.f64) + t * t)
        return (c, t * c, t)

    @ti.func
    def _matrix_scale(self, f, n, bad):
        """``(max |M|, bad)`` over the leading ``n x n`` block, the maximum from the value bits.

        Nonfinite entries set ``bad``; NaN entries are left out of the maximum, as
        the float maximum left them out, so the ``asymmetry`` reported for such a
        matrix is the one of its other entries. A non-zero subnormal maximum also
        sets ``bad`` (status 3) and is returned as zero: dividing by it gives a
        result that depends on the thread's flush-to-zero mode (see :mod:`.scales`).
        """
        peak = ti.i64(0)
        for i in range(n):
            for j in range(n):
                a = self.matrix[f, i, j]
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
        for f in range(self.batch_size):
            requested = order[f]
            n = ti.min(ti.max(requested, 0), self.capacity)
            bad = ti.cast(requested < 1 or requested > self.capacity, ti.i32)
            self.status[f,] = 0
            scale, bad = self._matrix_scale(f, n, bad)
            if ti.static(self.local):
                self._decompose_local(f, n, scale, bad)
            else:
                self._decompose_fields(f, n, scale, bad)

    @ti.kernel
    def solve_masked(self, order: ti.template(), active: ti.template()):
        """Retry selected pencils without overwriting accepted neighboring state."""
        for f in range(self.batch_size):
            if active[f]:
                requested = order[f]
                n = ti.min(ti.max(requested, 0), self.capacity)
                bad = ti.cast(requested < 1 or requested > self.capacity, ti.i32)
                self.status[f] = 0
                scale, bad = self._matrix_scale(f, n, bad)
                if ti.static(self.local):
                    self._decompose_local(f, n, scale, bad)
                else:
                    self._decompose_fields(f, n, scale, bad)

    @ti.func
    def _decompose_local(self, f, n, scale, bad):
        symmetry = ti.cast(0.0, ti.f64)
        work = ti.Matrix.zero(ti.f64, self.capacity, self.capacity)
        vectors = ti.Matrix.zero(ti.f64, self.capacity, self.capacity)
        for i in range(self.capacity):
            for j in range(self.capacity):
                vectors[i, j] = ti.cast(i == j, ti.f64)
                if i < n and j < n and (scale > ti.cast(0.0, ti.f64)):
                    symmetry = ti.max(
                        symmetry,
                        ti.abs(self.matrix[f, i, j] / scale - self.matrix[f, j, i] / scale),
                    )
                    work[i, j] = ti.cast(0.5, ti.f64) * (
                        self.matrix[f, i, j] / scale + self.matrix[f, j, i] / scale
                    )
        self.asymmetry[f,] = ti.max(self.asymmetry[f,], symmetry)
        if bad == 0 and symmetry <= ti.bit_cast(ti.u64(self.symmetry_tolerance_bits), ti.f64):
            sweep = 0
            rotating = 1
            while sweep < self.sweeps and rotating == 1:
                rotating = 0
                for p in range(n):
                    for q in range(p + 1, n):
                        apq = work[p, q]
                        if ti.abs(apq) > ti.bit_cast(ti.u64(self.tolerance_bits), ti.f64):
                            rotating = 1
                            app = work[p, p]
                            aqq = work[q, q]
                            c, s, t = self.rotation(apq, app, aqq)
                            work[p, p] = app - t * apq
                            work[q, q] = aqq + t * apq
                            work[p, q] = ti.cast(0.0, ti.f64)
                            work[q, p] = ti.cast(0.0, ti.f64)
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
                self.values[f, i] = work[i, i] * scale
            for i in range(n):
                best = i
                for j in range(i + 1, n):
                    if self.values[f, j] < self.values[f, best]:
                        best = j
                v = self.values[f, i]
                self.values[f, i] = self.values[f, best]
                self.values[f, best] = v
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
                        if scale > ti.cast(0.0, ti.f64):
                            symmetric = ti.cast(0.5, ti.f64) * (
                                self.matrix[f, i, k] / scale + self.matrix[f, k, i] / scale
                            )
                            value += symmetric * vectors[k, j]
                    if scale > ti.cast(0.0, ti.f64):
                        value -= self.values[f, j] / scale * vectors[i, j]
                    defect = ti.max(defect, ti.abs(value))
                    if not finite(value) or not finite(self.values[f, j]):
                        bad = 1
            for i in range(self.capacity):
                for j in range(self.capacity):
                    self.vectors[f, i, j] = vectors[i, j]
            self.defect[f,] = defect
            self.status[f,] = 1
            if (
                bad
                or defect > ti.bit_cast(ti.u64(self.tolerance_bits), ti.f64) * 20 * n
                or orthogonality > ti.bit_cast(ti.u64(self.tolerance_bits), ti.f64) * 20 * n
                or (offdiag > ti.bit_cast(ti.u64(self.tolerance_bits), ti.f64))
            ):
                self.status[f,] = 2
        else:
            for i in range(self.capacity):
                for j in range(self.capacity):
                    self.vectors[f, i, j] = ti.cast(i == j, ti.f64)
            self.status[f,] = 3

    @ti.func
    def _decompose_fields(self, f, n, scale, bad):
        symmetry = ti.cast(0.0, ti.f64)
        for i in range(self.capacity):
            for j in range(self.capacity):
                self.vectors[f, i, j] = ti.cast(i == j, ti.f64)
                self.work[f, i, j] = ti.cast(0.0, ti.f64)
                if i < n and j < n and (scale > ti.cast(0.0, ti.f64)):
                    symmetry = ti.max(
                        symmetry,
                        ti.abs(self.matrix[f, i, j] / scale - self.matrix[f, j, i] / scale),
                    )
                    self.work[f, i, j] = ti.cast(0.5, ti.f64) * (
                        self.matrix[f, i, j] / scale + self.matrix[f, j, i] / scale
                    )
        self.asymmetry[f,] = ti.max(self.asymmetry[f,], symmetry)
        if bad == 0 and symmetry <= ti.bit_cast(ti.u64(self.symmetry_tolerance_bits), ti.f64):
            sweep = 0
            rotating = 1
            while sweep < self.sweeps and rotating == 1:
                rotating = 0
                for p in range(n):
                    for q in range(p + 1, n):
                        apq = self.work[f, p, q]
                        if ti.abs(apq) > ti.bit_cast(ti.u64(self.tolerance_bits), ti.f64):
                            rotating = 1
                            app = self.work[f, p, p]
                            aqq = self.work[f, q, q]
                            c, s, t = self.rotation(apq, app, aqq)
                            self.work[f, p, p] = app - t * apq
                            self.work[f, q, q] = aqq + t * apq
                            self.work[f, p, q] = ti.cast(0.0, ti.f64)
                            self.work[f, q, p] = ti.cast(0.0, ti.f64)
                            for k in range(n):
                                if k != p and k != q:
                                    x = self.work[f, k, p]
                                    y = self.work[f, k, q]
                                    self.work[f, k, p] = c * x - s * y
                                    self.work[f, p, k] = self.work[f, k, p]
                                    self.work[f, k, q] = s * x + c * y
                                    self.work[f, q, k] = self.work[f, k, q]
                                x = self.vectors[f, k, p]
                                y = self.vectors[f, k, q]
                                self.vectors[f, k, p] = c * x - s * y
                                self.vectors[f, k, q] = s * x + c * y
                sweep += 1
            for i in range(n):
                self.values[f, i] = self.work[f, i, i] * scale
            for i in range(n):
                best = i
                for j in range(i + 1, n):
                    if self.values[f, j] < self.values[f, best]:
                        best = j
                v = self.values[f, i]
                self.values[f, i] = self.values[f, best]
                self.values[f, best] = v
                for k in range(n):
                    v = self.vectors[f, k, i]
                    self.vectors[f, k, i] = self.vectors[f, k, best]
                    self.vectors[f, k, best] = v
            defect = ti.cast(0.0, ti.f64)
            orthogonality = ti.cast(0.0, ti.f64)
            offdiag = ti.cast(0.0, ti.f64)
            for i in range(n):
                for j in range(n):
                    if i != j:
                        offdiag = ti.max(offdiag, ti.abs(self.work[f, i, j]))
                    dot = ti.cast(0.0, ti.f64)
                    for k in range(n):
                        dot += self.vectors[f, k, i] * self.vectors[f, k, j]
                    orthogonality = ti.max(orthogonality, ti.abs(dot - ti.cast(i == j, ti.f64)))
                    value = ti.cast(0.0, ti.f64)
                    for k in range(n):
                        if scale > ti.cast(0.0, ti.f64):
                            symmetric = ti.cast(0.5, ti.f64) * (
                                self.matrix[f, i, k] / scale + self.matrix[f, k, i] / scale
                            )
                            value += symmetric * self.vectors[f, k, j]
                    if scale > ti.cast(0.0, ti.f64):
                        value -= self.values[f, j] / scale * self.vectors[f, i, j]
                    defect = ti.max(defect, ti.abs(value))
                    if not finite(value) or not finite(self.values[f, j]):
                        bad = 1
            self.defect[f,] = defect
            self.status[f,] = 1
            if (
                bad
                or defect > ti.bit_cast(ti.u64(self.tolerance_bits), ti.f64) * 20 * n
                or orthogonality > ti.bit_cast(ti.u64(self.tolerance_bits), ti.f64) * 20 * n
                or (offdiag > ti.bit_cast(ti.u64(self.tolerance_bits), ti.f64))
            ):
                self.status[f,] = 2
        else:
            self.status[f,] = 3


# see lesson L456
