"""Device status wiring for grouped constitutive trials."""

import taichi as ti


def grouped_failure_flags(operator) -> tuple:
    from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator

    if isinstance(operator, GroupedMechanicalOperator):
        return tuple(operator.trial_state_fields().values())
    return ()


@ti.kernel
def reset_failure_flags(flags: ti.template()):
    for flag in ti.static(flags):
        flag[None] = 0
