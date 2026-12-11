"""Scale maxima taken from f64 bits, so flush-to-zero cannot change them.

Taichi's CPU runtime sets flush-to-zero on the thread that calls ``ti.init``,
and on Linux arm64 its worker threads inherit it (on macOS arm64 they do not).
Under it ``abs``, ``max`` and comparisons see a subnormal as zero, so a float
``max |x|`` followed by ``scale > 0`` gives a different answer per platform or
per thread when the maximum is subnormal. Loading and moving bits is not
affected, and for finite values the integer order of the sign-cleared bits is
the order of ``|x|``: an integer maximum of :func:`magnitude_bits` equals the
float maximum and is the same on every thread. See lesson L20261130-wc0f.
"""

import taichi as ti

from .block_ops import finite

# Sign mask of an f64, the bits of the smallest normal f64 (2**-1022) and of
# +infinity (every NaN has larger magnitude bits).
MAGNITUDE_MASK = 0x7FFF_FFFF_FFFF_FFFF
SMALLEST_NORMAL_BITS = 0x0010_0000_0000_0000
INFINITY_BITS = 0x7FF0_0000_0000_0000


@ti.func
def magnitude_bits(value):
    """Bits of ``|value|`` as an ``i64``, ordered like ``|value|`` for finite values.

    Infinity sorts above every finite value and NaN above infinity. Only bits
    move, so flush-to-zero cannot turn a subnormal into zero here.
    """
    return ti.bit_cast(value, ti.i64) & ti.i64(MAGNITUDE_MASK)


@ti.func
def usable_scale(bits):
    """Whether values can be divided by the scale with magnitude ``bits``.

    True for a normal scale with a finite reciprocal; false for zero, for a
    subnormal (any division by it depends on the flush mode) and for NaN.
    """
    scale = ti.bit_cast(bits, ti.f64)
    return bits >= ti.i64(SMALLEST_NORMAL_BITS) and finite(1.0 / scale)
