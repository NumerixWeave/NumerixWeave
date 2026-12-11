"""Lazy-import wrappers for field arithmetic kernels; ``@ti.kernel`` decoration waits for ``ti.init()``."""


def negate_field(field) -> None:
    """Negate *field* in-place on the device (no CPU round-trip)."""
    from tifem.utils._field_ops_kernel import field_ops

    field_ops.negate(field)


def elementwise_max_field(dst, src) -> None:
    """In-place ``dst[i] = max(dst[i], src[i])`` for scalar Taichi fields."""
    from tifem.utils._field_ops_kernel import field_ops

    field_ops.elementwise_max_scalar(dst, src)


def clamp_field(dst, lower, upper: float) -> None:
    """In-place ``dst[i] = min(max(dst[i], lower[i]), upper)`` for scalar Taichi fields.

    With ``lower`` ``None`` only the upper bound applies: ``dst[i] = min(dst[i], upper)``.
    NaN and infinite entries of ``dst`` are left unchanged, as ``np.clip`` leaves NaN.
    """
    from tifem.utils._field_ops_kernel import field_ops

    if lower is None:
        field_ops.clamp_upper_scalar(dst, float(upper))
    else:
        field_ops.clamp_scalar(dst, lower, float(upper))


def count_invalid_above(field, upper: float) -> int:
    """Number of entries of a scalar Taichi field that are NaN, infinite or above ``upper``."""
    from tifem.utils._field_ops_kernel import field_ops

    return int(field_ops.count_invalid_above(field, float(upper)))


def axpby_field(out, a: float, x, b: float, y) -> None:
    """``out = a x + b y`` on the device; ``out`` may alias ``x`` or ``y``."""
    from tifem.utils._field_ops_kernel import field_ops

    field_ops.axpby(out, float(a), x, float(b), y)


__all__ = [
    "axpby_field",
    "clamp_field",
    "count_invalid_above",
    "elementwise_max_field",
    "negate_field",
]
