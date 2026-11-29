"""Packed dense lower-triangular block matvecs :class:`PackedTriangularBlockOperator` (memory-bound).

``Y -> L Y`` and ``Y -> L^T Y`` for ``n x columns`` f64 blocks; ``L`` is stored as packed
rows of ``L`` and of ``L^T`` and streamed once per application. ``lanes`` threads share a
row (coalesced loads), partials fold in a fixed order (deterministic), Kahan-compensated
(see lesson L396). ``columns`` is a compile-time template argument.
"""

import numpy as np
import taichi as ti

from ..utils.backend import is_cpu_arch
from ..utils.reductions import fast_math_enabled, kahan_add

__all__ = ["PackedTriangularBlockOperator", "default_lanes", "pack_triangles"]

#: Threads per packed row on a GPU: one warp reads 32 consecutive f64 (two 128-byte lines).
GPU_LANES = 32
#: Threads per packed row on the CPU backend: one worker walks a contiguous row.
CPU_LANES = 1


def default_lanes():
    """Lane count for the active ``ti.init`` arch: 1 on CPU, 32 on a GPU."""
    return CPU_LANES if is_cpu_arch() else GPU_LANES


def pack_triangles(L):
    """``(lower, upper)``: the packed rows of ``L`` and of ``L^T`` (``n (n + 1) / 2`` each).

    ``lower[i (i + 1) / 2 + k] = L[i, k]`` for ``k <= i``;
    ``upper[i n - i (i - 1) / 2 + (k - i)] = L[k, i]`` for ``k >= i``.
    """
    shape = np.shape(L)
    if len(shape) != 2 or shape[0] != shape[1]:
        raise ValueError("L must be a square matrix")
    n = int(shape[0])
    check_packed_size(n)
    L = np.asarray(L, dtype=np.float64)
    count = n * (n + 1) // 2
    lower = np.empty(count, dtype=np.float64)
    upper = np.empty(count, dtype=np.float64)
    for i in range(n):
        lo = i * (i + 1) // 2
        up = i * n - i * (i - 1) // 2
        lower[lo : lo + i + 1] = L[i, : i + 1]
        upper[up : up + n - i] = L[i:, i]
    return lower, upper


def check_packed_size(n):
    """Refuse unsafe i32 kernel arithmetic before any quadratic allocation."""
    if int(n) < 1 or int(n) * (int(n) + 1) >= 2**31:
        raise ValueError("packed triangle index exceeds i32 (n (n + 1) must be < 2^31)")


@ti.data_oriented
class PackedTriangularBlockOperator:
    """``Y -> L Y`` and ``Y -> L^T Y`` for a dense lower-triangular ``L`` (strict upper ignored).

    ``stage`` + ``apply_*_staged`` let a caller fuse its own operator (e.g. a sparse
    ``D`` in ``L^T D L``) between the triangles by writing ``staged`` directly.
    """

    def __init__(self, L, *, max_columns, lanes=None, compensated=True, block_dim=128):
        shape = np.shape(L)
        if len(shape) != 2 or shape[0] != shape[1]:
            raise ValueError("L must be a square matrix")
        n = int(shape[0])
        check_packed_size(n)
        lower, upper = pack_triangles(L)
        if max_columns < 1:
            raise ValueError("max_columns must be positive")
        lanes = default_lanes() if lanes is None else int(lanes)
        if lanes < 1:
            raise ValueError("lanes must be positive")
        self.n = n
        self.lanes = lanes
        self.max_columns = int(max_columns)
        self.compensated = bool(compensated)
        self.block_dim = int(block_dim)
        # Fast math folds plain Kahan corrections away; guarded steps keep them.
        self.guarded = self.compensated and fast_math_enabled()
        self.lower = ti.field(ti.f64, shape=lower.size)
        self.upper = ti.field(ti.f64, shape=upper.size)
        self.staged = ti.field(ti.f64, shape=(self.max_columns, n))
        self.partials = ti.field(ti.f64, shape=(n, lanes, self.max_columns))
        # Source of the guarded Kahan step's opaque u64 zero (never negative).
        self.flag = ti.field(ti.i32, shape=())
        self.lower.from_numpy(lower)
        self.upper.from_numpy(upper)
        self.flag[None] = 0
        self.packed_bytes = 8 * (lower.size + upper.size)
        self.workspace_bytes = 8 * (self.staged.shape[0] * n + n * lanes * self.max_columns) + 4
        self.device_bytes = self.packed_bytes + self.workspace_bytes

    @property
    def record(self):
        """Setup facts for a run record."""
        return {
            "kernel": "packed_triangular_lanes",
            "n": self.n,
            "lanes": self.lanes,
            "max_columns": self.max_columns,
            "compensated": self.compensated,
            "guarded": self.guarded,
            "block_dim": self.block_dim,
            "packed_bytes": self.packed_bytes,
            "workspace_bytes": self.workspace_bytes,
        }

    def traffic_bytes(self, columns, *, both=True):
        """Modelled bytes of one application: ``L`` once plus staging and partial buffers."""
        triangles = 2 if both else 1
        per_triangle = 8 * self.n * (self.n + 1) // 2
        buffers = 8 * self.n * int(columns) * (4 + 2 * self.lanes)
        return triangles * (per_triangle + buffers)

    def stage(self, inp, columns):
        """``staged[j, k] = inp[k, j]`` for ``j < columns``."""
        self._check_columns(columns)
        self._stage(inp, columns)

    def apply_lower_staged(self, out, columns):
        """``out[:, :columns] = L @ staged[:columns].T``."""
        self._check_columns(columns)
        self._lanes(columns, 0)
        self._fold(out, columns)

    def apply_upper_staged(self, out, columns):
        """``out[:, :columns] = L^T @ staged[:columns].T``."""
        self._check_columns(columns)
        self._lanes(columns, 1)
        self._fold(out, columns)

    def apply_lower(self, out, inp, columns):
        """``out[:, :columns] = L @ inp[:, :columns]`` (block callback form)."""
        self.stage(inp, columns)
        self.apply_lower_staged(out, columns)

    def apply_upper(self, out, inp, columns):
        """``out[:, :columns] = L^T @ inp[:, :columns]`` (block callback form)."""
        self.stage(inp, columns)
        self.apply_upper_staged(out, columns)

    def _check_columns(self, columns):
        if not 1 <= int(columns) <= self.max_columns:
            raise ValueError(f"columns must be in [1, {self.max_columns}], got {columns}")

    @ti.func
    def _zero(self):
        return ti.cast(self.flag[None] < 0, ti.u64)

    @ti.kernel
    def _stage(self, inp: ti.template(), columns: ti.template()):
        for k, j in ti.ndrange(self.n, columns):
            self.staged[j, k] = inp[k, j]

    @ti.kernel
    def _lanes(self, columns: ti.template(), upper: ti.template()):
        """Lane partials of ``L Y`` (``upper = 0``) or ``L^T Y`` (``upper = 1``)."""
        ti.loop_config(block_dim=self.block_dim)
        for i, lane in ti.ndrange(self.n, self.lanes):
            base = 0
            first = 0
            length = 0
            if ti.static(upper):
                base = i * self.n - i * (i - 1) // 2
                first = i
                length = self.n - i
            else:
                base = i * (i + 1) // 2
                first = 0
                length = i + 1
            acc = ti.Vector.zero(ti.f64, columns)
            carry = ti.Vector.zero(ti.f64, columns)
            zero = self._zero()
            trips = (length - lane + self.lanes - 1) // self.lanes
            for t in range(trips):
                m = lane + t * self.lanes
                value = ti.cast(0.0, ti.f64)
                # A static branch, not a select: a ternary would issue both loads.
                if ti.static(upper):  # noqa: SIM108
                    value = self.upper[base + m]
                else:
                    value = self.lower[base + m]
                k = first + m
                for j in ti.static(range(columns)):
                    term = value * self.staged[j, k]
                    if ti.static(self.compensated):
                        total, correction = kahan_add(acc[j], carry[j], term, zero, self.guarded)
                        acc[j] = total
                        carry[j] = correction
                    else:
                        acc[j] += term
            for j in ti.static(range(columns)):
                self.partials[i, lane, j] = acc[j] - carry[j]

    @ti.kernel
    def _fold(self, out: ti.template(), columns: ti.template()):
        """Fixed-order (deterministic) fold of the lane partials into ``out``."""
        for i, j in ti.ndrange(self.n, columns):
            total = self.partials[i, 0, j]
            carry = ti.cast(0.0, ti.f64)
            zero = self._zero()
            for lane in range(1, self.lanes):
                value = self.partials[i, lane, j]
                if ti.static(self.compensated):
                    total, carry = kahan_add(total, carry, value, zero, self.guarded)
                else:
                    total += value
            out[i, j] = total - carry


# see lesson L449
