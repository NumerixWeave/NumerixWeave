"""Taichi kernels behind :mod:`tifem.utils.field_ops`, decorated only when lazily imported.

``ti.init()`` must run before this module is imported.
"""

import taichi as ti

_F64_EXPONENT = 0x7FF0000000000000
_F32_EXPONENT = 0x7F800000


@ti.func
def _is_finite(v, dtype: ti.template()):
    """Whether ``v`` (of float type ``dtype``) is finite, read from its IEEE exponent bits.

    A value whose exponent bits are all set is NaN or infinite. Reading the bits keeps the
    test intact under fast math, where comparisons such as ``isnan`` may be folded away.
    """
    if ti.static(dtype == ti.f64):
        return (ti.bit_cast(v, ti.u64) & ti.u64(_F64_EXPONENT)) != ti.u64(_F64_EXPONENT)
    else:
        ti.static_assert(dtype == ti.f32, "_is_finite supports f32 and f64 fields")
        return (ti.bit_cast(v, ti.u32) & ti.u32(_F32_EXPONENT)) != ti.u32(_F32_EXPONENT)


@ti.data_oriented
class _FieldOps:
    """In-place field arithmetic kernels (no host round-trip)."""

    @ti.kernel
    def negate_vector(self, field: ti.template()):
        """Negate a vector field in-place on the device."""
        for I in ti.grouped(field):
            vec = field[I]
            for c in ti.static(range(vec.n)):
                field[I][c] = -vec[c]

    @ti.kernel
    def negate_scalar(self, field: ti.template()):
        """Negate a scalar field in-place on the device."""
        for I in ti.grouped(field):
            field[I] = -field[I]

    @ti.kernel
    def elementwise_max_scalar(self, dst: ti.template(), src: ti.template()):
        """In-place ``dst[i] = max(dst[i], src[i])`` for scalar fields."""
        for I in ti.grouped(dst):
            dst[I] = ti.max(dst[I], src[I])

    @ti.kernel
    def clamp_scalar(self, dst: ti.template(), lower: ti.template(), upper: ti.f64):
        """In-place ``dst[i] = min(max(dst[i], lower[i]), upper)`` for scalar fields.

        NaN and infinite entries are left unchanged.
        """
        for I in ti.grouped(dst):
            v = dst[I]
            if _is_finite(v, dst.dtype):
                dst[I] = ti.min(ti.max(v, lower[I]), ti.cast(upper, dst.dtype))

    @ti.kernel
    def clamp_upper_scalar(self, dst: ti.template(), upper: ti.f64):
        """In-place ``dst[i] = min(dst[i], upper)`` for scalar fields.

        NaN and infinite entries are left unchanged.
        """
        for I in ti.grouped(dst):
            v = dst[I]
            if _is_finite(v, dst.dtype):
                dst[I] = ti.min(v, ti.cast(upper, dst.dtype))

    @ti.kernel
    def count_invalid_above(self, field: ti.template(), upper: ti.f64) -> ti.i32:
        """Count entries of a scalar field that are NaN, infinite or above ``upper``."""
        bad = ti.i32(0)
        for I in ti.grouped(field):
            v = field[I]
            if not _is_finite(v, field.dtype) or v > upper:
                ti.atomic_add(bad, 1)
        return bad

    @ti.kernel
    def axpby(self, out: ti.template(), a: ti.f64, x: ti.template(), b: ti.f64, y: ti.template()):
        """``out = a x + b y`` elementwise (scalar or vector fields of one shape)."""
        for I in ti.grouped(out):
            out[I] = a * x[I] + b * y[I]

    def negate(self, field):
        """Negate *field* in-place. Dispatches scalar vs vector."""
        if isinstance(field, ti.MatrixField):
            self.negate_vector(field)
        else:
            self.negate_scalar(field)


field_ops = _FieldOps()
