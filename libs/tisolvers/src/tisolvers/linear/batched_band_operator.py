"""Batched ``L^T D_f L`` operator (:class:`BatchedBandOperator`): one shared packed L, per-field sparse D.

Fields' columns are concatenated for one shared L stream; CSR values and
intermediates are field-indexed, so fields never couple. Upload clears unused slots.
"""

import numpy as np
import taichi as ti

from ..utils.reductions import fast_math_enabled, kahan_add
from .dense_block_operator import PackedTriangularBlockOperator


@ti.data_oriented
class BatchedBandOperator:
    def __init__(
        self,
        L,
        indptr,
        indices,
        *,
        batch_size,
        max_columns,
        lanes=None,
        compensated=True,
        memory_budget_bytes=None,
    ):
        n = np.asarray(L).shape[0]
        rows, cols = np.asarray(indptr, dtype=np.int32), np.asarray(indices, dtype=np.int32)
        if not 1 <= batch_size <= 4 or not 1 <= max_columns <= 12:
            raise ValueError("invalid batch/operator capacity")
        if (
            rows.shape != (n + 1,)
            or rows[0] != 0
            or rows[-1] != len(cols)
            or np.any(np.diff(rows) < 0)
        ):
            raise ValueError("invalid CSR row pattern")
        if np.any(cols < 0) or np.any(cols >= n):
            raise ValueError("invalid CSR column pattern")
        self.n, self.batch_size, self.max_columns = n, batch_size, max_columns
        self.compensated = bool(compensated)
        self.guarded = self.compensated and fast_math_enabled()
        selected_lanes = (
            (1 if ti.lang.impl.current_cfg().arch == ti.cpu else 32) if lanes is None else lanes
        )
        packed_bytes = 8 * n * (n + 1)
        workspace = 8 * n * batch_size * max_columns * (selected_lanes + 3)
        extra = 4 * (len(rows) + max(1, len(cols))) + 8 * batch_size * max(1, len(cols)) + 4
        self.device_bytes = packed_bytes + workspace + extra
        if memory_budget_bytes is not None and self.device_bytes > memory_budget_bytes:
            raise MemoryError("batched band operator exceeds memory budget")
        self.op = PackedTriangularBlockOperator(
            L, max_columns=batch_size * max_columns, lanes=lanes, compensated=compensated
        )
        self.rows = ti.field(ti.i32, shape=len(rows))
        self.cols = ti.field(ti.i32, shape=max(1, len(cols)))
        self.d = ti.field(ti.f64, shape=(batch_size, max(1, len(cols))))
        self.lower_images = ti.field(ti.f64, shape=(n, batch_size * max_columns))
        self.upper_images = ti.field(ti.f64, shape=(n, batch_size * max_columns))
        self.rows.from_numpy(rows)
        if len(cols):
            self.cols.from_numpy(cols)
        self.host_rows, self.host_cols = rows.copy(), cols.copy()
        self.nnz = len(cols)
        self.pattern_bytes = 4 * (len(rows) + len(cols))
        self.setup_upload_bytes = packed_bytes + self.pattern_bytes

    @property
    def record(self):
        return {
            **self.op.record,
            "kernel": "independent_field_batch_lanes",
            "batch_size": self.batch_size,
            "shared_L_copies": 1,
            "per_field_D_nnz": self.nnz,
            "device_bytes": self.device_bytes,
        }

    def upload(self, matrices):
        if not 1 <= len(matrices) <= self.batch_size:
            raise ValueError("upload needs one to batch_size matrices")
        values = np.zeros(self.d.shape)
        for f, matrix in enumerate(matrices):
            if (
                matrix.shape != (self.n, self.n)
                or not np.array_equal(matrix.indptr, self.host_rows)
                or not np.array_equal(matrix.indices, self.host_cols)
            ):
                raise ValueError("every field must share the sealed band CSR pattern")
            if not np.isfinite(matrix.data).all():
                raise ValueError("nonfinite band operator values")
            values[f, : self.nnz] = matrix.data
        self.d.from_numpy(values)
        return values.nbytes

    def apply(self, out, inp, columns):
        if not 1 <= columns <= self.max_columns:
            raise ValueError("operator column count exceeds capacity")
        self._stage(inp, columns)
        self.op.apply_lower_staged(self.lower_images, self.batch_size * columns)
        self._sparse_stage(columns)
        self.op.apply_upper_staged(self.upper_images, self.batch_size * columns)
        self._unpack(out, columns)

    @ti.kernel
    def _stage(self, inp: ti.template(), columns: ti.template()):
        for f, i, j in ti.ndrange(self.batch_size, self.n, columns):
            self.op.staged[f * columns + j, i] = inp[f, i, j]

    @ti.kernel
    def _sparse_stage(self, columns: ti.template()):
        for f, i, j in ti.ndrange(self.batch_size, self.n, columns):
            total, carry = ti.cast(0.0, ti.f64), ti.cast(0.0, ti.f64)
            for entry in range(self.rows[i], self.rows[i + 1]):
                term = self.d[f, entry] * self.lower_images[self.cols[entry], f * columns + j]
                if ti.static(self.compensated):
                    total, carry = kahan_add(total, carry, term, self.op._zero(), self.guarded)
                else:
                    total += term
            self.op.staged[f * columns + j, i] = total - carry

    @ti.kernel
    def _unpack(self, out: ti.template(), columns: ti.template()):
        for f, i, j in ti.ndrange(self.batch_size, self.n, columns):
            out[f, i, j] = self.upper_images[i, f * columns + j]

    def apply_masked(self, out, inp, columns, active_fields):
        """Refresh only the fields flagged in ``active_fields`` (device flags); inactive outputs are kept."""
        if not 1 <= columns <= self.max_columns:
            raise ValueError("operator column count exceeds capacity")
        self._stage_masked(inp, columns, active_fields)
        self._lanes_masked(columns, False, active_fields)
        self._fold_masked(self.lower_images, columns, active_fields)
        self._sparse_stage_masked(columns, active_fields)
        self._lanes_masked(columns, True, active_fields)
        self._fold_unpack_masked(out, columns, active_fields)

    @ti.kernel
    def _stage_masked(self, inp: ti.template(), columns: ti.template(), active: ti.template()):
        for f, i, j in ti.ndrange(self.batch_size, self.n, columns):
            self.op.staged[f * columns + j, i] = ti.cast(0.0, ti.f64)
            if active[f]:
                self.op.staged[f * columns + j, i] = inp[f, i, j]

    @ti.kernel
    def _lanes_masked(self, columns: ti.template(), upper: ti.template(), active: ti.template()):
        ti.loop_config(block_dim=self.op.block_dim)
        for i, lane in ti.ndrange(self.n, self.op.lanes):
            any_live = 0
            for f in range(self.batch_size):
                any_live = any_live or active[f] != 0
            if any_live:
                base, first, length = 0, 0, 0
                if ti.static(upper):
                    base = i * self.n - i * (i - 1) // 2
                    first, length = i, self.n - i
                else:
                    base = i * (i + 1) // 2
                    first, length = 0, i + 1
                acc = ti.Vector.zero(ti.f64, self.batch_size * columns)
                carry = ti.Vector.zero(ti.f64, self.batch_size * columns)
                trips = (length - lane + self.op.lanes - 1) // self.op.lanes
                for trip in range(trips):
                    m = lane + trip * self.op.lanes
                    value = ti.cast(0.0, ti.f64)
                    if ti.static(upper):  # noqa: SIM108 -- select packed triangle at compile time
                        value = self.op.upper[base + m]
                    else:
                        value = self.op.lower[base + m]
                    k = first + m
                    for j in ti.static(range(self.batch_size * columns)):
                        if active[j // columns]:
                            term = value * self.op.staged[j, k]
                            if ti.static(self.compensated):
                                total, correction = kahan_add(
                                    acc[j], carry[j], term, self.op._zero(), self.guarded
                                )
                                acc[j], carry[j] = total, correction
                            else:
                                acc[j] += term
                for j in ti.static(range(self.batch_size * columns)):
                    if active[j // columns]:
                        self.op.partials[i, lane, j] = acc[j] - carry[j]

    @ti.kernel
    def _fold_masked(self, out: ti.template(), columns: ti.template(), active: ti.template()):
        for f, i, j in ti.ndrange(self.batch_size, self.n, columns):
            if active[f]:
                total = self.op.partials[i, 0, f * columns + j]
                carry = ti.cast(0.0, ti.f64)
                for lane in range(1, self.op.lanes):
                    value = self.op.partials[i, lane, f * columns + j]
                    if ti.static(self.compensated):
                        total, carry = kahan_add(total, carry, value, self.op._zero(), self.guarded)
                    else:
                        total += value
                out[i, f * columns + j] = total - carry

    @ti.kernel
    def _sparse_stage_masked(self, columns: ti.template(), active: ti.template()):
        for f, i, j in ti.ndrange(self.batch_size, self.n, columns):
            if active[f]:
                total, carry = ti.cast(0.0, ti.f64), ti.cast(0.0, ti.f64)
                for entry in range(self.rows[i], self.rows[i + 1]):
                    term = self.d[f, entry] * self.lower_images[self.cols[entry], f * columns + j]
                    if ti.static(self.compensated):
                        total, carry = kahan_add(total, carry, term, self.op._zero(), self.guarded)
                    else:
                        total += term
                self.op.staged[f * columns + j, i] = total - carry

    @ti.kernel
    def _fold_unpack_masked(
        self, out: ti.template(), columns: ti.template(), active: ti.template()
    ):
        for f, i, j in ti.ndrange(self.batch_size, self.n, columns):
            if active[f]:
                total = self.op.partials[i, 0, f * columns + j]
                carry = ti.cast(0.0, ti.f64)
                for lane in range(1, self.op.lanes):
                    value = self.op.partials[i, lane, f * columns + j]
                    if ti.static(self.compensated):
                        total, carry = kahan_add(total, carry, value, self.op._zero(), self.guarded)
                    else:
                        total += value
                out[f, i, j] = total - carry


# see lesson L453
