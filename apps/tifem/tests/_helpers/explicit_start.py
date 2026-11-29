"""Fault injection around the explicit start-acceleration evaluation.

``ExplicitDynamicStrategy.initialize`` evaluates the start acceleration with the step's own
stress update and force assembly, so Taichi compiles those kernels there. A ``@ti.func`` or
law method patched after ``initialize`` is never seen by the compiled kernel; patches that
inject a fault must be applied before ``initialize`` and switched off while the start
evaluation runs, so that the fault fires in the steps it was written for.
"""

import taichi as ti


def armed_after_start(strategy):
    """Return a device flag that is 1 except while ``strategy`` evaluates its start acceleration.

    Wraps the strategy instance's ``_evaluate_start_force``; call this before ``initialize``.
    A patched ``@ti.func`` reads ``flag[None] == 1`` to decide whether its fault is armed.
    """
    armed = ti.field(ti.i32, shape=())
    armed[None] = 1
    evaluate = strategy._evaluate_start_force

    def unarmed():
        armed[None] = 0
        try:
            evaluate()
        finally:
            armed[None] = 1

    strategy._evaluate_start_force = unarmed
    return armed
