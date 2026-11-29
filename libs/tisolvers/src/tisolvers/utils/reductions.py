"""Shared ``@ti.func`` device arithmetic and compensated-reduction primitives.

Fast-math-safe finiteness tests (lesson L392) and
Kahan/Neumaier steps whose compensation survives fast math through an opaque
runtime zero (lesson L396). No ``from __future__
import annotations``: Taichi rejects stringified ``ti.template()``.
"""

import taichi as ti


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

    ``nonnegative`` must be a kernel argument or field load; a loop index of
    the same task does not qualify (its bounds give LLVM a range).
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
):
    """Serialized Kahan fold of ``bank[lane, i * stride]``, ``i < count``, into ``out[None]``.

    ``out``/``comp`` are 0-d fields; ``nonnegative`` is a runtime ``i32 >= 0``
    (source of the opaque zero); ``guarded`` is :func:`fast_math_enabled` at
    owner construction. Call at kernel top level.
    """
    out[None] = 0.0
    comp[None] = 0.0
    ti.loop_config(serialize=True)
    for i in range(count):
        zero = opaque_zero(nonnegative)
        total, correction = kahan_add_as(
            out[None], comp[None], bank[lane, i * stride], zero, guarded, dtype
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
