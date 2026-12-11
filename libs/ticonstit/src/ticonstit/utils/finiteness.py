"""IEEE floating-point classification for device code compiled with fast math."""

import taichi as ti


@ti.func
def finite_as(value, dtype: ti.template()):
    """An all-ones exponent identifies either infinity or NaN without a float comparison."""
    if ti.static(dtype == ti.f32):
        bits = ti.bit_cast(ti.cast(value, ti.f32), ti.u32)
        return (bits & ti.u32(0x7F800000)) != ti.u32(0x7F800000)
    else:
        bits = ti.bit_cast(ti.cast(value, ti.f64), ti.u64)
        return (bits & ti.u64(0x7FF0000000000000)) != ti.u64(0x7FF0000000000000)


@ti.func
def isnan_as(value, dtype: ti.template()):
    """Only NaNs have an unsigned magnitude bit pattern larger than infinity."""
    if ti.static(dtype == ti.f32):
        bits = ti.bit_cast(ti.cast(value, ti.f32), ti.u32)
        return (bits & ti.u32(0x7FFFFFFF)) > ti.u32(0x7F800000)
    else:
        bits = ti.bit_cast(ti.cast(value, ti.f64), ti.u64)
        return (bits & ti.u64(0x7FFFFFFFFFFFFFFF)) > ti.u64(0x7FF0000000000000)
