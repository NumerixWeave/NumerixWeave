"""Round-off scale of the assembled mechanical residual, for the Newton floor test.

``R_i = sum_e f^e_i - f_ext_i`` is resolved in floating point only to about
``eps * a_i`` with ``a_i = sum_e |f^e_i| + |f_ext_i|``. :class:`ResidualAbsScale` owns the
nodal field ``a``; the integrators scatter ``|f^e|`` into it during the force assembly and the
operator adds ``|f_ext|``. ``S = ||a||_2`` over the free DOFs is the scale
``tisolvers.NewtonKrylov.set_residual_scale`` takes.

The estimate leaves out round-off that does not pass through an element force: the
resolution of the displacement itself (a large rigid translation has ``f^e ~ 0`` but
``x`` known only to ``eps |x|``), cohesive forces and terms added outside the integrators. An
underestimate of the floor is safe: Newton then stops on ``tol`` or ends ``'stagnated'`` as
without the scale.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import taichi as ti

from tifem.FE_integrators._abs_force import accumulate_abs, sum_squares


def supports_abs_force(integrators: Iterable[Any]) -> bool:
    """Whether every integrator assembles the absolute element forces."""
    integrators = tuple(integrators)
    return bool(integrators) and all(
        getattr(integrator, "ABS_FORCE_SCATTER", False) is True for integrator in integrators
    )


class ResidualAbsScale:
    """The field ``a_i = sum_e |f^e_i| + |f_ext_i|``, shaped like ``sim.Force``."""

    def __init__(self, force: Any, integrators: Iterable[Any]) -> None:
        self.field = ti.Vector.field(force.n, dtype=force.dtype, shape=force.shape)
        for integrator in integrators:
            integrator.enable_abs_force(self.field)

    def begin(self) -> None:
        """Zero ``a`` before a force assembly."""
        self.field.fill(0.0)

    def add_abs(self, values: Any) -> None:
        """``a += |values|`` (the external force of the same residual)."""
        accumulate_abs(self.field, values)

    def norm(self, constraints: Any = None) -> float:
        """``||a||_2`` over the free DOFs (the prescribed ones are projected out first)."""
        if constraints is not None:
            constraints.project_free(self.field, self.field)
        return math.sqrt(float(sum_squares(self.field)))
