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


def rank_failure_flags(operator) -> tuple[tuple, bool]:
    """The failure flag that travels with a residual norm on several ranks (one, or none), and
    whether it marks a stateless failure.

    A stateless failure, an inverted element, rules out only the state it was found in: a
    shorter Newton step or another start can still be valid, and a serial run, which does not
    check for it, meets a large residual there. A failed local return fails the solve at once,
    as it does in a serial run. The other trial fields of a plastic law describe the failure
    and are not flags.
    """
    fields = operator.trial_state_fields()
    for name in ("kinematic_failure", "return_map_failure"):
        if name in fields:
            return (fields[name],), name == "kinematic_failure"
    return (), False


#: Reason reported for a step whose accepted state holds a failed GTN return.
ACCEPTED_RETURN_FAILURE = (
    "the local GTN return failed at one or more Gauss points of the state the solve ended on"
)


def accepted_return_failed(operator) -> bool:
    """Whether a local return failed in the last residual assembly of a single-material GTN
    operator, on any rank; one scalar read, and none for any other operator."""
    from tifem.fe_operators.adapters import MechanicalOperatorPartial

    if not isinstance(operator, MechanicalOperatorPartial):
        return False
    return operator.accepted_return_failed()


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
