"""Device-resident Neumaier-compensated sum of signed f64 terms.

Entry point: :class:`SignedCompensatedReduction`. No float atomics and no
host export; bits are identical with or without ``fast_math`` because the
guarded :func:`~tisolvers.utils.reductions.neumaier_add_as` is used there
(see lesson L396).
"""

import taichi as ti

from .reductions import fast_math_enabled, neumaier_add_as, opaque_zero


@ti.data_oriented
class SignedCompensatedReduction:
    """Reduce ``n`` f64 terms in fixed groups, then fold (see lesson L367)."""

    def __init__(self, n: int, *, group_size: int = 128):
        if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
            raise ValueError("signed reduction length must be positive")
        if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size <= 0:
            raise ValueError("group_size must be positive")
        self.n = n
        self.group_size = group_size
        self.groups = (n + group_size - 1) // group_size
        # Read per construction, never at import: the active ti.init decides.
        self.guarded = fast_math_enabled()
        self.terms = ti.field(ti.f64, shape=n)
        self._high = ti.field(ti.f64, shape=self.groups)
        self._low = ti.field(ti.f64, shape=self.groups)

    @ti.kernel
    def _reduce_groups(self, nonnegative: ti.i32):
        # ``nonnegative`` is a runtime value so LLVM cannot prove the guard's zero
        for group in range(self.groups):
            zero = opaque_zero(nonnegative)
            total = ti.cast(0.0, ti.f64)
            correction = ti.cast(0.0, ti.f64)
            for offset in range(ti.static(self.group_size)):
                index = group * ti.static(self.group_size) + offset
                if index < ti.static(self.n):
                    total, correction = neumaier_add_as(
                        total, correction, self.terms[index], zero, ti.static(self.guarded), ti.f64
                    )
            self._high[group] = total
            self._low[group] = correction

    @ti.kernel
    def _fold_groups(self, out: ti.template(), nonnegative: ti.i32):
        total = ti.cast(0.0, ti.f64)
        correction = ti.cast(0.0, ti.f64)
        ti.loop_config(serialize=True)
        for group in range(self.groups):
            zero = opaque_zero(nonnegative)
            for lane in ti.static(range(2)):
                value = self._high[group] if ti.static(lane == 0) else self._low[group]
                total, correction = neumaier_add_as(
                    total, correction, value, zero, ti.static(self.guarded), ti.f64
                )
        out[None] = total + correction

    def reduce_into(self, out):
        """Write the compensated sum to a device scalar field."""
        self._reduce_groups(self.n)
        self._fold_groups(out, self.n)


__all__ = ["SignedCompensatedReduction"]
