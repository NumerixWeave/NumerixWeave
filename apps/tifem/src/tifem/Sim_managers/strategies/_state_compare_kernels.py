"""Device bit comparison of two Taichi fields of one layout, for ``StartStateGuard``.

``mark_differences(a, b, flags, k)`` sets ``flags[k]`` to 1 when any element of ``a`` differs
from ``b`` in any bit. Floats are compared through their bit patterns, so -0.0 differs from
0.0 and two NaNs with the same payload are equal, as in a byte comparison of host arrays.
Scalar, vector and matrix fields of any shape are accepted; the kernel compiles once per pair
of fields.

Imported lazily (after ``ti.init()``); no ``from __future__ import annotations`` here: string
annotations break ``ti.template()`` resolution at kernel extraction.
"""

import taichi as ti
from taichi.lang.matrix import MatrixField


def _float_bits(dtype):
    """Bit width of a float dtype (64, 32 or 16), or 0 for integer types."""
    return {ti.f64: 64, ti.f32: 32, ti.f16: 16}.get(dtype, 0)


def _layout(field):
    """``"vector"``, ``"matrix"`` or ``"scalar"``: how an element of ``field`` is indexed."""
    if isinstance(field, MatrixField):
        return "vector" if getattr(field, "ndim", 2) == 1 else "matrix"
    return "scalar"


@ti.func
def _differs(x, y, bits: ti.template()) -> ti.i32:
    result = 0
    if ti.static(bits == 64):
        result = ti.cast(ti.bit_cast(x, ti.i64) != ti.bit_cast(y, ti.i64), ti.i32)
    elif ti.static(bits == 32):
        result = ti.cast(ti.bit_cast(x, ti.i32) != ti.bit_cast(y, ti.i32), ti.i32)
    elif ti.static(bits == 16):
        result = ti.cast(ti.bit_cast(x, ti.i16) != ti.bit_cast(y, ti.i16), ti.i32)
    else:
        result = ti.cast(x != y, ti.i32)
    return result


@ti.kernel
def mark_differences(a: ti.template(), b: ti.template(), flags: ti.template(), k: ti.i32):
    for I in ti.grouped(a):
        d = 0
        if ti.static(_layout(a) == "vector"):
            for i in ti.static(range(a.n)):
                d |= _differs(a[I][i], b[I][i], ti.static(_float_bits(a.dtype)))
        elif ti.static(_layout(a) == "matrix"):
            for i, j in ti.static(ti.ndrange(a.n, a.m)):
                d |= _differs(a[I][i, j], b[I][i, j], ti.static(_float_bits(a.dtype)))
        else:
            d = _differs(a[I], b[I], ti.static(_float_bits(a.dtype)))
        if d != 0:
            flags[k] = 1
