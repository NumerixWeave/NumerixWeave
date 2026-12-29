"""Shared ``@ti.func`` device arithmetic and compensated-reduction primitives.

Fast-math-safe finiteness tests (lesson L392) and
Kahan/Neumaier steps whose compensation survives fast math through an opaque
runtime zero (lesson L396). No ``from __future__
import annotations``: Taichi rejects stringified ``ti.template()``.
"""

from math import isqrt

import taichi as ti

from .backend import is_cpu_arch

# On the GB10 the extra fold stage pays off above about 64 partials.
_FOLD_THRESHOLD = 64


def _fold_block_size(count: int) -> int:
    # A square-root block size balances the serial work at the two levels.
    return max(1, isqrt(count))


def fold_block_count(count: int) -> int:
    size = _fold_block_size(count)
    return (count + size - 1) // size


@ti.func
def finite(value):
    """IEEE exponent test, independent of compiler fast-math NaN assumptions."""
    bits = ti.bit_cast(value, ti.u64)
    return (bits & ti.u64(0x7FF0000000000000)) != ti.u64(0x7FF0000000000000)


@ti.func
def finite_f32(value):
    """:func:`finite` for an ``f32`` value (IEEE single exponent bits)."""
    bits = ti.bit_cast(value, ti.u32)
    return (bits & ti.u32(0x7F800000)) != ti.u32(0x7F800000)


@ti.func
def finite_as(value, dtype: ti.template()):
    """:func:`finite` in the compile-time float type ``dtype`` (``value`` is cast first).

    Integer exponent test: under fast math ``x == x`` may fold to true, and
    Taichi's ordered ``!=`` is false for NaN (see lesson L392).
    """
    ok = True
    if ti.static(dtype == ti.f32):
        ok = finite_f32(ti.cast(value, ti.f32))
    else:
        ok = finite(ti.cast(value, ti.f64))
    return ok


@ti.func
def isnan_as(value, dtype: ti.template()):
    """IEEE NaN test in ``dtype`` (exponent all ones, nonzero mantissa); survives fast math."""
    nan = False
    if ti.static(dtype == ti.f32):
        bits = ti.bit_cast(ti.cast(value, ti.f32), ti.u32) & ti.u32(0x7FFFFFFF)
        nan = bits > ti.u32(0x7F800000)
    else:
        bits = ti.bit_cast(ti.cast(value, ti.f64), ti.u64) & ti.u64(0x7FFFFFFFFFFFFFFF)
        nan = bits > ti.u64(0x7FF0000000000000)
    return nan


@ti.func
def nonzero_as(value, dtype: ti.template()):
    """Whether ``value`` is not zero, from its bits; true for NaN and infinity.

    For counts of nonzero entries. ``if x != 0.0: n = 1.0`` with ``n = 0.0`` before it is not
    safe when ``x`` can be NaN: under fast math the compiler may use ``x`` itself where the
    compare says it is zero, and the count then became NaN on an arm64 CPU.
    """
    nonzero = False
    if ti.static(dtype == ti.f32):
        bits = ti.bit_cast(ti.cast(value, ti.f32), ti.u32) & ti.u32(0x7FFFFFFF)
        nonzero = bits != ti.u32(0)
    else:
        bits = ti.bit_cast(ti.cast(value, ti.f64), ti.u64) & ti.u64(0x7FFFFFFFFFFFFFFF)
        nonzero = bits != ti.u64(0)
    return nonzero


def fast_math_enabled():
    """Whether the active ``ti.init`` compiles with fast math (Taichi's default)."""
    return bool(ti.lang.impl.current_cfg().fast_math)


@ti.func
def opaque(value, zero):
    """``value`` unchanged, OR-ed bitwise with a runtime zero LLVM cannot prove.

    Stops fast-math reassociation from folding ``((t + y) - t) - y`` to zero.
    """
    return ti.bit_cast(ti.bit_cast(value, ti.u64) | zero, ti.f64)


@ti.func
def opaque_f32(value, zero):
    """:func:`opaque` on ``u32`` bits, so the ``f32`` path needs no 64-bit integers (Metal/Vulkan)."""
    return ti.bit_cast(ti.bit_cast(value, ti.u32) | ti.cast(zero, ti.u32), ti.f32)


@ti.func
def opaque_as(value, zero, dtype: ti.template()):
    """:func:`opaque` or :func:`opaque_f32` by ``dtype``; ``zero`` is the ``u32`` from :func:`opaque_zero`."""
    result = value
    if ti.static(dtype == ti.f32):
        result = opaque_f32(value, zero)
    else:
        result = opaque(value, ti.cast(zero, ti.u64))
    return result


@ti.func
def opaque_zero(nonnegative):
    """A ``u32`` zero LLVM cannot prove, from an ``i32`` that is never negative.

    ``nonnegative`` must be a kernel argument or field load about which the
    task tells the compiler nothing else. It must not be a loop index, the
    bound of a loop that encloses the call or runs before it in the same task
    (inside ``for i in range(n)`` the compiler may infer ``n > 0``), nor a value
    tested by an enclosing condition (``if status == 0`` makes ``status < 0``
    false). If the compiler can prove the sign, the zero folds to a constant,
    the guard disappears and fast math removes the compensation: the result is
    then the plain (possibly vectorized) sum. The safest source is a kernel
    argument or field that is always 0 and used only for the guard.
    """
    return ti.cast(nonnegative < 0, ti.u32)


@ti.func
def kahan_add_as(total, correction, value, zero, guarded: ti.template(), dtype: ti.template()):
    """One Kahan step computed in ``dtype`` (the wider operand type); see :func:`kahan_add`."""
    y = value - correction
    update = total + y
    new_correction = ti.cast(0.0, dtype)
    if ti.static(guarded):
        update = opaque_as(update, zero, dtype)
        new_correction = opaque_as(opaque_as(update - total, zero, dtype) - y, zero, dtype)
    else:
        new_correction = (update - total) - y
    return update, new_correction


@ti.func
def kahan_add(total, correction, value, zero, guarded: ti.template()):
    """One ``f64`` Kahan step: returns ``(total + value, new correction)``.

    With ``guarded`` (fast math on) the sum, ``update - total`` and the
    correction pass through :func:`opaque`, so reassociation cannot fold the
    compensation (see lesson L396).
    """
    return kahan_add_as(total, correction, value, zero, guarded, ti.f64)


def _use_block_fold(count, block_sums):
    return block_sums is not None and count > _FOLD_THRESHOLD and not is_cpu_arch()


@ti.func
def _fold_range(
    sum_dtype: ti.template(),
    comp_dtype: ti.template(),
    bank: ti.template(),
    lane,
    start,
    stop,
    stride: ti.template(),
    nonnegative,
    guarded: ti.template(),
    dtype: ti.template(),
    native: ti.template(),
    paired: ti.template() = False,
):
    zero = opaque_zero(nonnegative)
    total = ti.cast(0.0, sum_dtype)
    correction = ti.cast(0.0, comp_dtype)
    plain = ti.cast(0.0, dtype)
    for i in range(start, stop):
        value = bank[lane, i * stride]
        if ti.static(native):
            total, correction = ti.nw._compensated.kahan_step(total, correction, value)
            plain += value
        else:
            total, correction = kahan_add_as(total, correction, value, zero, guarded, dtype)
            if ti.static(paired):
                total, correction = kahan_add_as(
                    total, correction, -bank[1, i * stride], zero, guarded, dtype
                )
    if ti.static(native):
        total = ti.select(finite_as(total, dtype), total + correction, plain)
    return total, correction


@ti.func
def kahan_fold_into(
    out: ti.template(),
    comp: ti.template(),
    bank: ti.template(),
    lane,
    count: ti.template(),
    stride: ti.template(),
    nonnegative,
    guarded: ti.template(),
    dtype: ti.template(),
    block_sums: ti.template() = None,
    native: ti.template() = False,
):
    """Fold a strided lane at kernel top level.

    The host recurrence keeps each block's sum and subtractive correction in
    scratch, then folds both. The native recurrence stores one corrected sum
    per block in place and uses the plain sum if the native accumulator overflows.
    """
    two_level = ti.static(count > _FOLD_THRESHOLD if native else _use_block_fold(count, block_sums))
    if ti.static(two_level):
        size = ti.static(_fold_block_size(count))
        blocks = ti.static(fold_block_count(count))
        if ti.static(not native):
            ti.static_assert(block_sums.shape[0] == 2 and block_sums.shape[1] >= blocks)
        for block in range(blocks):
            start = block * size
            total, correction = _fold_range(
                dtype,
                dtype,
                bank,
                lane,
                start,
                ti.min(start + size, count),
                stride,
                nonnegative,
                guarded,
                dtype,
                native,
            )
            if ti.static(native):
                bank[lane, start * stride] = total
            else:
                block_sums[0, block] = total
                block_sums[1, block] = correction
    for _once in range(1):
        if ti.static(native):
            step = ti.static(_fold_block_size(count) if two_level else 1)
            end = ti.static(fold_block_count(count) if two_level else count)
            total, _ = _fold_range(
                dtype, dtype, bank, lane, 0, end, step * stride, nonnegative, guarded, dtype, True
            )
            out[None] = total
        else:
            total = ti.cast(0.0, out.dtype)
            correction = ti.cast(0.0, comp.dtype)
            if ti.static(two_level):
                total, correction = _fold_range(
                    dtype,
                    dtype,
                    block_sums,
                    0,
                    0,
                    ti.static(fold_block_count(count)),
                    1,
                    nonnegative,
                    guarded,
                    dtype,
                    False,
                    paired=True,
                )
            else:
                total, correction = _fold_range(
                    out.dtype,
                    comp.dtype,
                    bank,
                    lane,
                    0,
                    count,
                    stride,
                    nonnegative,
                    guarded,
                    dtype,
                    False,
                )
            comp[None] = correction
            out[None] = total


@ti.func
def neumaier_add_as(total, correction, value, zero, guarded: ti.template(), dtype: ti.template()):
    """One Neumaier step: returns ``(total + value, correction + lost low part)``.

    Exact even when ``value`` dominates (where Kahan fails); guarded like
    :func:`kahan_add` (see lesson L396).
    """
    updated = total + value
    lost = ti.cast(0.0, dtype)
    new_correction = correction
    if ti.static(guarded):
        updated = opaque_as(updated, zero, dtype)
        if ti.abs(total) >= ti.abs(value):
            lost = opaque_as(opaque_as(total - updated, zero, dtype) + value, zero, dtype)
        else:
            lost = opaque_as(opaque_as(value - updated, zero, dtype) + total, zero, dtype)
        new_correction = opaque_as(correction + lost, zero, dtype)
    else:
        if ti.abs(total) >= ti.abs(value):
            lost = (total - updated) + value
        else:
            lost = (value - updated) + total
        new_correction = correction + lost
    return updated, new_correction


# Interleaved Kahan lanes for the 256-term chunk partials hide the guarded step's
# integer round-trip latency; the unguarded form keeps one sequential chain.
LANES = 8


def lane_count(guarded):
    return LANES if guarded else 1


@ti.func
def lanes_add(acc, lane: ti.template(), value, zero, guarded: ti.template()):
    """Kahan-add ``value`` into lane ``lane`` of a ``(2, lanes)`` accumulator."""
    total, correction = kahan_add(acc[0, lane], acc[1, lane], value, zero, guarded)
    acc[0, lane] = total
    acc[1, lane] = correction
    return acc


@ti.func
def lanes_total(acc, zero, guarded: ti.template()):
    """Combine a ``(2, lanes)`` accumulator; one lane gives the sequential Kahan result."""
    result = acc[0, 0]
    if ti.static(acc.m > 1):
        total, correction = acc[0, 0], acc[1, 0]
        for lane in ti.static(range(1, acc.m)):
            total, carry = kahan_add(total, acc[1, lane], acc[0, lane], zero, guarded)
            correction += carry
        result = total - correction
    return result


@ti.func
def csr_row_dot(
    indptr: ti.template(),
    indices: ti.template(),
    data: ti.template(),
    x: ti.template(),
    row,
    dtype: ti.template(),
):
    """``sum_{k in row} data[k] * x[indices[k]]`` in ``dtype``, plain sequential ``+=`` in stored order."""
    acc = ti.cast(0.0, dtype)
    for k in range(indptr[row], indptr[row + 1]):
        acc += data[k] * x[indices[k]]
    return acc
