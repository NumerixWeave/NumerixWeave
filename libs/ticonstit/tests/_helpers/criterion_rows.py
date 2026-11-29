"""Criterion parameter rows for test kernels that call a criterion directly.

Hill48, Yld2004 and Yld2011 read their coefficients from the ``params`` argument of their
device methods. A test kernel that calls a criterion directly passes ``criterion_row(c)``:
the criterion's own constructor row as a kernel constant, or the scalar placeholder ``0.0``
for a criterion without a row (J2, Nixon). Production holders pass a field row instead,
so a new row reuses the compiled kernel; a test that checks that uses the field.
"""

import taichi as ti

from ticonstit.criteria import criterion_param_values


def _has_row(criterion):
    return criterion_param_values(criterion) is not None


def _row(criterion):
    return criterion_param_values(criterion)


@ti.func
def criterion_row(criterion: ti.template()):
    """The criterion's own row as a kernel constant, or ``0.0`` when it has none."""

    if ti.static(_has_row(criterion)):
        return ti.Vector(_row(criterion), dt=criterion.float_ti)
    else:
        return 0.0


__all__ = ["criterion_row"]
