"""Lazy-import wrappers for field arithmetic kernels; ``@ti.kernel`` decoration waits for ``ti.init()``."""


def negate_field(field) -> None:
    """Negate *field* in-place on the device (no CPU round-trip)."""
    from tifem.utils._field_ops_kernel import field_ops

    field_ops.negate(field)


def elementwise_max_field(dst, src) -> None:
    """In-place ``dst[i] = max(dst[i], src[i])`` for scalar Taichi fields."""
    from tifem.utils._field_ops_kernel import field_ops

    field_ops.elementwise_max_scalar(dst, src)


def axpby_field(out, a: float, x, b: float, y) -> None:
    """``out = a x + b y`` on the device; ``out`` may alias ``x`` or ``y``."""
    from tifem.utils._field_ops_kernel import field_ops

    field_ops.axpby(out, float(a), x, float(b), y)


__all__ = ["axpby_field", "elementwise_max_field", "negate_field"]
