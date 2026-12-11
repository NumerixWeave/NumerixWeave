"""Optional nodal sum of absolute element forces, the round-off scale of the mechanical residual.

The internal force is assembled as ``F_i = sum_e f^e_i``. In floating point the sum, and each
element force itself, carries an error of about ``eps * sum_e |f^e_i|``, so that sum bounds
how far ``||R||`` can be resolved (see ``tisolvers.NewtonKrylov.set_residual_scale``). An
integrator with this mixin scatters ``|f^e_i|`` into a bound field next to the force when
:meth:`AbsForceMixin.enable_abs_force` was called before its first force kernel compiled;
otherwise the scatter is compiled out and the kernel is unchanged.
"""

from typing import Any

import taichi as ti


class AbsForceMixin:
    """Adds ``enable_abs_force(field)``; force kernels scatter ``|f^e|`` under ``_track_abs_force``."""

    #: True on a class whose ``Calc_Inner_Force`` kernels carry the scatter; a subclass that
    #: replaces them sets it back to False.
    ABS_FORCE_SCATTER: bool = False
    #: Read with ``ti.static`` in the force kernels: set it before they first compile.
    _track_abs_force: bool = False
    _abs_force: Any = None

    def enable_abs_force(self, field: Any) -> None:
        """Scatter ``|f^e_i|`` into ``field`` (shaped like ``Sim.Force``) in every force assembly.

        The field is accumulated into, never zeroed: the operator owns the zero. A call after
        the force kernel compiled has no effect on it (the field then stays zero).
        ``NotImplementedError`` when this class's force kernels have no scatter.
        """
        if not self.ABS_FORCE_SCATTER:
            raise NotImplementedError(
                f"{type(self).__name__} does not assemble the absolute element forces"
            )
        self._abs_force = field
        self._track_abs_force = True


@ti.kernel
def accumulate_abs(dst: ti.template(), src: ti.template()):
    """``dst += |src|`` entrywise for two nodal vector fields of the same shape."""
    for I in ti.grouped(dst):
        dst[I] += ti.abs(src[I])


@ti.kernel
def sum_squares(src: ti.template()) -> ti.f64:
    """``sum_I |src_I|^2`` in f64 for a nodal vector field."""
    total = ti.cast(0.0, ti.f64)
    for I in ti.grouped(src):
        value = ti.cast(src[I], ti.f64)
        total += value.dot(value)
    return total
