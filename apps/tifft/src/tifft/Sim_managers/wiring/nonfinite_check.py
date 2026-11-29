"""Device-side NaN/Inf counter for the end-of-step ``debug.check_nan_inf`` scan.

Each watched field is reduced on the device into one integer slot; the host reads all slots with a
single transfer per step. Non-finite values are detected from the IEEE exponent bits (all ones),
which fast-math compilation cannot fold away the way it can fold ``x != x``.
"""

# No ``from __future__ import annotations``: Taichi reads kernel annotations as live objects.
from collections.abc import Sequence
from typing import Any

import numpy as np
import taichi as ti

_EXP_MASK_F64 = 0x7FF0000000000000
_EXP_MASK_F32 = 0x7F800000


@ti.func
def _nonfinite_f64(x) -> ti.i32:
    bits = ti.bit_cast(ti.cast(x, ti.f64), ti.u64)
    return ti.i32((bits & ti.u64(_EXP_MASK_F64)) == ti.u64(_EXP_MASK_F64))


@ti.func
def _nonfinite_f32(x) -> ti.i32:
    bits = ti.bit_cast(ti.cast(x, ti.f32), ti.u32)
    return ti.i32((bits & ti.u32(_EXP_MASK_F32)) == ti.u32(_EXP_MASK_F32))


@ti.kernel
def _count_scalar_f64(f: ti.template(), out: ti.template(), slot: ti.i32):
    for I in ti.grouped(f):
        ti.atomic_add(out[slot], _nonfinite_f64(f[I]))


@ti.kernel
def _count_scalar_f32(f: ti.template(), out: ti.template(), slot: ti.i32):
    for I in ti.grouped(f):
        ti.atomic_add(out[slot], _nonfinite_f32(f[I]))


@ti.kernel
def _count_matrix_f64(f: ti.template(), out: ti.template(), slot: ti.i32):
    for I in ti.grouped(f):
        bad = 0
        for i, j in ti.static(ti.ndrange(f.n, f.m)):
            bad += _nonfinite_f64(f[I][i, j])
        ti.atomic_add(out[slot], bad)


@ti.kernel
def _count_matrix_f32(f: ti.template(), out: ti.template(), slot: ti.i32):
    for I in ti.grouped(f):
        bad = 0
        for i, j in ti.static(ti.ndrange(f.n, f.m)):
            bad += _nonfinite_f32(f[I][i, j])
        ti.atomic_add(out[slot], bad)


@ti.kernel
def _zero(out: ti.template()):
    for i in out:
        out[i] = 0


class NonFiniteCounter:
    """Count non-finite entries of a fixed set of named Taichi fields.

    The counter field is placed through its own ``FieldsBuilder`` (see lesson L235) once, at
    construction, so the per-step check allocates nothing.
    """

    def __init__(self, fields: Sequence[tuple[str, Any]]) -> None:
        self._fields = [(name, f) for name, f in fields if f is not None]
        self._counts = ti.field(dtype=ti.i32)
        builder = ti.FieldsBuilder()
        builder.dense(ti.i, max(1, len(self._fields))).place(self._counts)
        builder.finalize()

    @property
    def names(self) -> list[str]:
        """Names of the watched fields, in slot order."""
        return [name for name, _ in self._fields]

    def count(self) -> dict[str, int]:
        """Return ``{field name: non-finite entry count}`` with one device-to-host read."""
        _zero(self._counts)
        for slot, (_, f) in enumerate(self._fields):
            is_f64 = f.dtype == ti.f64
            if hasattr(f, "n") and hasattr(f, "m"):
                kernel = _count_matrix_f64 if is_f64 else _count_matrix_f32
            else:
                kernel = _count_scalar_f64 if is_f64 else _count_scalar_f32
            kernel(f, self._counts, slot)
        counts = self._counts.to_numpy()
        return {name: int(counts[k]) for k, (name, _) in enumerate(self._fields)}


def count_nonfinite_host(arrays: dict[str, Any]) -> dict[str, int]:
    """Host fallback for step fields that are already numpy arrays (override-callable runs)."""
    out: dict[str, int] = {}
    for name, value in arrays.items():
        if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.floating):
            out[name] = int(np.count_nonzero(~np.isfinite(value)))
    return out


__all__ = ["NonFiniteCounter", "count_nonfinite_host"]
