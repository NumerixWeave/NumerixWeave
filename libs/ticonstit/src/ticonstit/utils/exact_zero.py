"""Exact, dtype-generic zero carrier :func:`exact_zero_like` for Taichi device code.

``x - x`` is not an exact zero when compiled: with FMA contraction (CUDA under
``fast_math``) it can evaluate to the rounding error of ``x``. The returned zero does
not propagate a NaN/inf of ``x``. see lesson L442
"""

import taichi as ti
from taichi.lang.expr import Expr


def exact_zero_like(x):
    """Return an exact ``+0`` with the dtype and shape (rank 0-2) of the Taichi value ``x``.

    Call from Taichi scope; a Python number gives the same Python type's ``0``.
    """

    if isinstance(x, Expr):
        rvalue_type = x.ptr.get_rvalue_type()
        if x.ptr.is_tensor():
            shape = tuple(x.ptr.get_shape())
            element = rvalue_type.element_type()
            if len(shape) == 1:
                return ti.Vector.zero(element, shape[0])
            if len(shape) == 2:
                return ti.Matrix.zero(element, shape[0], shape[1])
            raise TypeError(f"exact_zero_like supports rank 0-2 values, got shape {shape}.")
        return ti.cast(0, rvalue_type)
    if isinstance(x, (bool, ti.Matrix)):
        raise TypeError(f"exact_zero_like needs a Taichi-scope value, got {type(x).__name__}.")
    if isinstance(x, (int, float)):
        return type(x)(0)
    raise TypeError(f"exact_zero_like needs a Taichi-scope value, got {type(x).__name__}.")


__all__ = ["exact_zero_like"]
