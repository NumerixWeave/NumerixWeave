"""Device status wiring for constitutive trials of the implicit mechanical solve."""

import taichi as ti


def grouped_failure_flags(operator) -> tuple:
    """Device flags that invalidate a mechanical residual: every trial field of a grouped
    operator, or the local-return flag of a single-material operator's law (empty if none)."""
    from tifem.fe_operators.adapters import MechanicalOperatorPartial
    from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator

    if isinstance(operator, (GroupedMechanicalOperator, MechanicalOperatorPartial)):
        return tuple(operator.trial_state_fields().values())
    # An operator type not named above runs with its law's failure flag unread: a failed local
    # return then passes as a converged step. see lesson L20261130-b0ey
    return ()


def raises_on_failed_trial(operator) -> bool:
    """Whether a failed trial of ``operator`` stops the run when cut-back is off.

    A grouped operator raises. A single-material operator follows its route's contract for an
    unconverged Newton solve: the step is reported unconverged and the run goes on.
    """
    from tifem.fe_operators.adapters import MechanicalOperatorPartial

    return not isinstance(operator, MechanicalOperatorPartial)


@ti.kernel
def reset_failure_flags(flags: ti.template()):
    for flag in ti.static(flags):
        flag[None] = 0


@ti.kernel
def _first_failed_flag(flags: ti.template(), out: ti.template()):
    failed = 0
    for index, flag in ti.static(enumerate(flags)):
        if failed == 0 and flag[None] != 0:
            failed = index + 1
    out[None] = failed


def first_failed_flag(flags: tuple, out) -> int | None:
    """Index of the first nonzero flag, or ``None``, with one scalar read of ``out`` (an i32
    scalar field the caller owns)."""
    _first_failed_flag(flags, out)
    failed = int(out[None])
    return failed - 1 if failed else None
