"""Field ``axpy`` and ``dot_into`` with an NW_Engine path and a Taichi reference path.

Both keep their scalar on the device: ``alpha`` may be a 0-D field read when the update
runs, ``dot_into`` writes a 0-D field, and ``valid`` (a 0-D integer field) skips an
update on the device. Neither reads a value back or waits for the device, so a reduction
can feed the coefficient kernel and the update without a host round trip.

Numerical contract (both paths): ``y <- y + scale * alpha * x`` with the coefficient formed
in f64 and rounded to the field dtype once; ``out <- sum of x . y`` with each product formed
in the dtype of ``out`` and summed by a parallel atomic reduction, like the solvers'
``reduction_mode="pairwise"`` dot. It is not the compensated two-phase reduction of
``reduction_mode="kahan"``, which these functions do not replace.

The path is chosen per call (``_nw_engine.select_path``): ``ti.nw.linalg`` for a
qualified (dtype, backend) pair on NW_Engine, else the reference kernels below. The
qualified set is empty until native qualification evidence exists. Fields must be dense
scalar, vector or matrix fields of f32/f64 with matching domain and element shape; the
engine raises ``FieldLayoutError`` for others, the reference accepts whatever Taichi does.
"""

import taichi as ti

from .. import _nw_engine

AXPY = "linalg.axpy"
DOT_INTO = "linalg.dot_into"

# (operation, dtype, backend) triples with native qualification evidence.
QUALIFIED = frozenset()


def selected_path(operation: str, dtype) -> str:
    return _nw_engine.select_path(
        operation, QUALIFIED, dtype=str(dtype), arch=_nw_engine.current_arch_name()
    )


def _given(value):
    return value is not None


def _is_matrix(field):
    return isinstance(field, ti.MatrixField)


@ti.kernel
def _axpy_reference(
    alpha: ti.template(),
    alpha_value: ti.f64,
    scale: ti.f64,
    x: ti.template(),
    y: ti.template(),
    valid: ti.template(),
):
    a = alpha_value * scale
    if ti.static(_given(alpha)):
        a = ti.cast(alpha[None], ti.f64) * scale
    go = 1
    if ti.static(_given(valid)):
        go = 0
        if valid[None] != 0:
            go = 1
    coefficient = ti.cast(a, y.dtype)
    for I in ti.grouped(y):
        if go != 0:
            y[I] += coefficient * x[I]


@ti.kernel
def _dot_into_reference(out: ti.template(), x: ti.template(), y: ti.template()):
    out[None] = ti.cast(0, out.dtype)
    for I in ti.grouped(x):
        if ti.static(_is_matrix(x)):
            out[None] += (ti.cast(x[I], out.dtype) * ti.cast(y[I], out.dtype)).sum()
        else:
            out[None] += ti.cast(x[I], out.dtype) * ti.cast(y[I], out.dtype)


def axpy(alpha, x, y, *, scale=1.0, valid=None):
    """``y <- y + scale * alpha * x``; ``alpha`` is a 0-D field or a number."""
    if selected_path(AXPY, y.dtype) == _nw_engine.NATIVE:
        ti.nw.linalg.axpy(alpha, x, y, scale=scale, valid=valid)
    elif isinstance(alpha, ti.Field):
        _axpy_reference(alpha, 0.0, float(scale), x, y, valid)
    else:
        _axpy_reference(None, float(alpha), float(scale), x, y, valid)


def dot_into(out, x, y):
    """``out[None] <- sum of x . y`` over the domain, on the device."""
    if selected_path(DOT_INTO, x.dtype) == _nw_engine.NATIVE:
        ti.nw.linalg.dot_into(out, x, y)
    else:
        _dot_into_reference(out, x, y)


__all__ = ["AXPY", "DOT_INTO", "QUALIFIED", "axpy", "dot_into", "selected_path"]
