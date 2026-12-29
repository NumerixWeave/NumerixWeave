"""Whole-field ``copy``, ``fill``, ``scale``, ``axpy`` and ``dot_into`` with an NW_Engine
path and a Taichi reference path.

All keep their scalar on the device: ``value`` and ``alpha`` may be 0-D fields read when
the update runs, ``dot_into`` writes a 0-D field, and ``valid`` (a 0-D integer field)
skips an ``axpy`` on the device. None reads a value back or waits for the device, so a
reduction can feed the coefficient kernel and the update without a host round trip.

Numerical contract (both paths):

- ``copy(dst, src)``: ``dst[I] <- src[I]`` at every index ``I`` of ``src``, exact (no
  arithmetic). For a dense ``src`` with the domain of ``dst`` that is all of ``dst``; for
  a sparse ``src`` (reference path only) the cells of ``dst`` outside the active cells of
  ``src`` are left as they are.
- ``fill(x, value)``: every component of every element of ``x`` set to ``value`` rounded
  to the field dtype once, so a value representable in that dtype is stored exactly.
- ``scale(alpha, x)``: ``x <- alpha * x`` with the coefficient formed like ``axpy``'s
  (in f64, rounded to the field dtype once), then one multiplication per component.
- ``axpy``: ``y <- y + scale * alpha * x`` with the coefficient formed in f64 and rounded
  to the field dtype once.
- ``dot_into``: ``out <- sum of x . y`` with each product formed in the dtype of ``out``
  and summed by a parallel atomic reduction, like the solvers'
  ``reduction_mode="pairwise"`` dot. It is not the compensated two-phase reduction of
  ``reduction_mode="kahan"``, which these functions do not replace.

For an f32 field the reference ``fill`` and ``scale`` take the coefficient as an f32
kernel argument, so they compile on Metal and Vulkan (no f64 there). The value is the
same as through f64: a Python number or an f64 0-D field is rounded to f32 once either
way, and an f32 0-D field is used as it is. A field of another dtype (the reference
accepts integer fields too) takes the f64 argument where the backend has f64 and the f32
one where it has not.

The path is chosen per call (``_nw_engine.select_path``): ``ti.nw.linalg`` for a
qualified (operation, dtype, backend) triple on NW_Engine (all five operations in f32 and
f64 on x64, arm64 and CUDA, the default there), else the reference kernels below. On
the native path fields must be dense scalar, vector or matrix fields of f32/f64 with
matching domain, element shape and dtype, on a backend with f64 (the engine passes
coefficients as f64 kernel arguments); the engine raises ``FieldLayoutError`` for others,
a sparse ``copy`` source included, and the adapter does not fall back to the reference
then. The reference accepts whatever Taichi does. ``copy``, ``fill``, ``scale`` and
``axpy`` give the same bits on both paths; the native ``dot_into`` sums in another order,
so it agrees with the reference to rounding.
"""

import taichi as ti

from .. import _nw_engine
from .backend import resolve_reduce_dtype

COPY = "linalg.copy"
FILL = "linalg.fill"
SCALE = "linalg.scale"
AXPY = "linalg.axpy"
DOT_INTO = "linalg.dot_into"

# (operation, dtype, backend) triples that take the native path by default: f32 and f64 on
# x64, arm64 and CUDA.
QUALIFIED = frozenset(
    (operation, dtype, arch)
    for operation in (COPY, FILL, SCALE, AXPY, DOT_INTO)
    for dtype in ("f32", "f64")
    for arch in ("x64", "arm64", "cuda")
)


def selected_path(operation: str, dtype) -> str:
    return _nw_engine.select_path(
        operation, QUALIFIED, dtype=str(dtype), arch=_nw_engine.current_arch_name()
    )


def _given(value):
    return value is not None


def _is_matrix(field):
    return isinstance(field, ti.MatrixField)


def _element_shape(field):
    """``()``, ``(n,)`` or ``(n, m)``."""
    if isinstance(field, ti.MatrixField):
        return (field.n,) if field.ndim == 1 else (field.n, field.m)
    return ()


@ti.func
def _coefficient(field: ti.template(), number, wide: ti.template(), dtype: ti.template()):
    """``field[None]`` (when given) or ``number``, in ``wide``, rounded once to ``dtype``."""
    a = number
    if ti.static(_given(field)):
        a = ti.cast(field[None], wide)
    return ti.cast(a, dtype)


@ti.func
def _store_all(x: ti.template(), I: ti.template(), c):
    """Set every component of ``x[I]`` to ``c``."""
    if ti.static(len(_element_shape(x)) == 0):
        x[I] = c
    elif ti.static(len(_element_shape(x)) == 1):
        for k in ti.static(range(_element_shape(x)[0])):
            x[I][k] = c
    else:
        for r in ti.static(range(_element_shape(x)[0])):
            for s in ti.static(range(_element_shape(x)[1])):
                x[I][r, s] = c


@ti.kernel
def _copy_reference(dst: ti.template(), src: ti.template()):
    # Over src: a sparse source writes only its active cells.
    for I in ti.grouped(src):
        dst[I] = src[I]


# Each coefficient kernel comes in two forms: an f64 argument, and an f32 one for f32
# fields, which also compiles on Metal and Vulkan (no f64 kernel arguments there).
@ti.kernel
def _fill_reference(value: ti.template(), number: ti.f64, x: ti.template()):
    c = _coefficient(value, number, ti.f64, x.dtype)
    for I in ti.grouped(x):
        _store_all(x, I, c)


@ti.kernel
def _fill_reference_f32(value: ti.template(), number: ti.f32, x: ti.template()):
    c = _coefficient(value, number, ti.f32, x.dtype)
    for I in ti.grouped(x):
        _store_all(x, I, c)


@ti.kernel
def _scale_reference(alpha: ti.template(), number: ti.f64, x: ti.template()):
    c = _coefficient(alpha, number, ti.f64, x.dtype)
    for I in ti.grouped(x):
        x[I] = c * x[I]


@ti.kernel
def _scale_reference_f32(alpha: ti.template(), number: ti.f32, x: ti.template()):
    c = _coefficient(alpha, number, ti.f32, x.dtype)
    for I in ti.grouped(x):
        x[I] = c * x[I]


def _launch_with_coefficient(wide_kernel, narrow_kernel, coefficient, x):
    """Run ``narrow_kernel`` (f32 argument) for an f32 ``x``, ``wide_kernel`` (f64) for an
    f64 one; for another dtype (an integer field, say) ``wide_kernel`` where the backend
    has f64, else ``narrow_kernel``. Only that last case looks up the backend."""
    if x.dtype == ti.f32:
        kernel = narrow_kernel
    elif x.dtype == ti.f64 or resolve_reduce_dtype(x.dtype) == ti.f64:
        kernel = wide_kernel
    else:
        kernel = narrow_kernel
    if isinstance(coefficient, ti.Field):
        kernel(coefficient, 0.0, x)
    else:
        kernel(None, float(coefficient), x)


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


def copy(dst, src):
    """``dst[I] <- src[I]`` at every index of ``src``; ``dst`` has its domain and element shape.

    The native path takes a dense ``src`` only; for a sparse one the engine raises.
    """
    if selected_path(COPY, dst.dtype) == _nw_engine.NATIVE:
        ti.nw.linalg.copy(dst, src)
    else:
        _copy_reference(dst, src)


def fill(x, value):
    """Every component of every element of ``x`` <- ``value``; ``value`` is a 0-D field (not
    stored in ``x``: the engine rejects that, the reference does not check) or a number."""
    if selected_path(FILL, x.dtype) == _nw_engine.NATIVE:
        ti.nw.linalg.fill(x, value)
    else:
        _launch_with_coefficient(_fill_reference, _fill_reference_f32, value, x)


def scale(alpha, x):
    """``x <- alpha * x``; ``alpha`` is a 0-D field (not stored in ``x``: the engine rejects
    that, the reference does not check) or a number."""
    if selected_path(SCALE, x.dtype) == _nw_engine.NATIVE:
        ti.nw.linalg.scale(alpha, x)
    else:
        _launch_with_coefficient(_scale_reference, _scale_reference_f32, alpha, x)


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


__all__ = [
    "AXPY",
    "COPY",
    "DOT_INTO",
    "FILL",
    "QUALIFIED",
    "SCALE",
    "axpy",
    "copy",
    "dot_into",
    "fill",
    "scale",
    "selected_path",
]
