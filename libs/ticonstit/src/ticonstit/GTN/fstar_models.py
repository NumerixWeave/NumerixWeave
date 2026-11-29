"""Tvergaard accelerated-coalescence effective porosity hook (``FStarTvergaard``).

``f* = f`` for ``f <= fc``, else ``fc + Xk (f - fc)`` with ``Xk = (1/q1 - fc) / (ff - fc)``;
the value is continuous at ``fc`` and the slope jumps from 1 to ``Xk``.
"""

import taichi as ti


@ti.data_oriented
class FStarTvergaard:
    """Tvergaard f* hook.

    Args:
        fc: critical porosity at coalescence onset.
        ff: failure porosity, where f* reaches ``1/q1``.
        ti_type: must match the dtype of the values passed to the ``@ti.func``
            methods, or ``ti.select`` raises a branch-type error.
    """

    def __init__(self, q1: float, fc: float, ff: float, ti_type=ti.f64):
        self.float_ti = ti_type
        self.q1 = float(q1)
        self.fc = float(fc)
        self.ff = float(ff)
        self.f_u = 1.0 / self.q1
        self.Xk = (self.f_u - self.fc) / (self.ff - self.fc)

    @ti.func
    def value(self, f):  # type: ignore[override]
        """Effective porosity f*(f), in the caller's precision."""
        fc = ti.cast(self.fc, self.float_ti)
        xk = ti.cast(self.Xk, self.float_ti)
        return ti.select(f > fc, fc + xk * (f - fc), f)

    @ti.func
    def deriv(self, f):  # type: ignore[override]
        """d(f*)/d(f): 1 below fc, Xk above fc."""
        fc = ti.cast(self.fc, self.float_ti)
        return ti.select(
            f > fc,
            ti.cast(self.Xk, self.float_ti),
            ti.cast(1.0, self.float_ti),
        )

    # Palette variants: per-element (fc, xk) gathered by the caller, so one
    # compiled hook serves every parameter group.
    @ti.func
    def value_p(self, f, fc, xk):  # type: ignore[override]
        """Palette ``f*(f)`` with per-element ``(fc, xk)`` scalars."""
        return ti.select(f > fc, fc + xk * (f - fc), f)

    @ti.func
    def deriv_p(self, f, fc, xk):  # type: ignore[override]
        """Palette ``df*/df`` with per-element ``(fc, xk)`` scalars."""
        return ti.select(f > fc, xk, ti.cast(1.0, self.float_ti))
