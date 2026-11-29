"""Gurson void-growth hook (``GursonGrowth``): ``d_f_growth = (1 - f) dEp``.

``dEp`` is the macroscopic volumetric plastic-strain increment (``tr(D^p) dt``).
The hook signature ``void_growth(f, dEp, s, q, dEq_dev)`` also carries the deviatoric
state a Nahshon-Hutchinson shear term would need; ``GursonGrowth`` ignores it.
"""

import taichi as ti


@ti.data_oriented
class GursonGrowth:
    """Standard Gurson void-growth hook: ``d_f_growth = (1 - f) * dEp``."""

    def __init__(self, ti_type=ti.f64):
        self.float_ti = ti_type

    @ti.func
    def void_growth(self, f, dEp, s, q, dEq_dev):  # type: ignore[override]
        """Growth part of the porosity increment, ``(1 - f) * dEp``.

        Args:
            s: deviatoric Cauchy stress, Voigt-6 ``(11, 22, 33, 12, 13, 23)``; unused here.
            q: von Mises stress; unused here.
            dEq_dev: deviatoric plastic strain increment, Voigt-6, full magnitude
                (not a unit normal); unused here.
        """
        one = ti.cast(1.0, self.float_ti)
        return (one - f) * dEp
