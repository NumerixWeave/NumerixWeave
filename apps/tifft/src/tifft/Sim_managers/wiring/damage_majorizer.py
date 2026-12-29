"""Diagonal majorizer ``M = safety (diag(A 1) + beta)`` of ``A = diag(m) + G``.

``G`` is PSD with ``G 1 = 0``.

The caller's analytic bound must cover ``max(m) + ||G||``; one operator application per
relinearization recovers ``m`` on device. On x slabs (``slab``) the bound and the check of ``m``
cover the whole grid, and ``build`` is a collective. see lesson L252
"""

import math

import taichi as ti


@ti.data_oriented
class DamageMajorizer:
    def __init__(self, phi, *, slab=None):
        self._slab = slab
        self.ones = ti.field(phi.dtype, shape=phi.shape)
        self.metric = ti.field(phi.dtype, shape=phi.shape)
        self.stats = ti.field(phi.dtype, shape=4)
        self.ones.fill(1)

    @ti.kernel
    def _mass_stats(self):
        self.stats[0] = 0.0
        self.stats[1] = 0.0
        for I in ti.grouped(self.metric):
            m = self.metric[I]
            ti.atomic_max(self.stats[0], m)
            if not (m >= 0.0) or ti.math.isinf(m):
                self.stats[1] += 1.0

    @ti.kernel
    def _assemble(self):
        for I in ti.grouped(self.metric):
            self.metric[I] = self.stats[3] * (self.metric[I] + self.stats[2])

    def build(self, apply_A, lipschitz, safety):
        """Return a frozen majorizer; rebuild only after relinearization."""
        if not math.isfinite(lipschitz) or not math.isfinite(safety) or safety < 1:
            raise ValueError("Invalid analytic damage bound or safety factor")
        apply_A(self.metric, self.ones)
        self._mass_stats()
        if self._slab is not None:
            self._slab.reduce_lanes(self.stats, 2, "max")
        mass_max, invalid = (float(value) for value in self.stats.to_numpy()[:2])
        if invalid:
            raise ValueError("Damage operator must have finite nonnegative A*1")
        beta = lipschitz / safety - mass_max
        # Tiny cushion against cancellation in ``bound - max(m)``; only makes M more conservative.
        cushion = max(abs(lipschitz) * (1e-14 if self.metric.dtype == ti.f64 else 1e-6), 1e-30)
        if beta < -cushion:
            raise ValueError("Analytic bound is smaller than the assembled mass")
        self.stats[2] = max(beta, 0.0) + cushion
        self.stats[3] = safety
        self._assemble()
        return self.metric
