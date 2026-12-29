"""Minimal pure-numpy CSR container (:class:`NpCSR`, :func:`as_npcsr`) for the scipy-free AMG setup.

Duck-types only the ``scipy.sparse.csr_matrix`` subset the AMG host setup uses.
Canonical sorted CSR: int32 ``indptr``/``indices``, float64 ``data``, columns
ascending per row -- identical to scipy's ``sort_indices()``, so AMG goldens match
bit-for-bit.
"""

from __future__ import annotations

import numpy as np

from .spgemm import _csr_transpose, _eliminate_zeros_csr, spgemm_csr

__all__ = ["NpCSR", "as_npcsr", "constrain_coo"]


class NpCSR:
    """Sorted CSR matrix backed by numpy arrays; sparse ``@`` uses the Taichi SpGEMM.

    Constructors: ``NpCSR((data, indices, indptr), shape=)``, ``NpCSR((data, (rows,
    cols)), shape=)`` (duplicates summed), ``NpCSR(dense)`` (explicit zeros kept),
    ``NpCSR((m, n))`` (empty). Dense right operands give numpy results like scipy.
    see lesson L043
    """

    __array_priority__ = 1000  # win __rmul__/__radd__ against numpy scalars

    def __init__(self, arg, shape=None, dtype=np.float64):
        if isinstance(arg, NpCSR):
            self.indptr = arg.indptr.copy()
            self.indices = arg.indices.copy()
            self.data = arg.data.copy()
            self.shape = arg.shape
            return

        if isinstance(arg, tuple) and len(arg) == 2 and all(np.isscalar(x) for x in arg):
            m, n = int(arg[0]), int(arg[1])
            self.shape = (m, n)
            self.indptr = np.zeros(m + 1, dtype=np.int32)
            self.indices = np.zeros(0, dtype=np.int32)
            self.data = np.zeros(0, dtype=np.float64)
            return

        if isinstance(arg, tuple) and len(arg) == 3:
            data, indices, indptr = arg
            if shape is None:
                raise ValueError("NpCSR CSR-triple constructor requires shape=(m, n).")
            self.shape = (int(shape[0]), int(shape[1]))
            self.indptr = np.ascontiguousarray(indptr, dtype=np.int32)
            self.indices = np.ascontiguousarray(indices, dtype=np.int32)
            self.data = np.ascontiguousarray(data, dtype=np.float64)
            return

        if isinstance(arg, tuple) and len(arg) == 2 and isinstance(arg[1], tuple):
            data, (rows, cols) = arg
            if shape is None:
                raise ValueError("NpCSR COO-triple constructor requires shape=(m, n).")
            self.shape = (int(shape[0]), int(shape[1]))
            self._from_coo(
                np.ascontiguousarray(rows, dtype=np.int64),
                np.ascontiguousarray(cols, dtype=np.int64),
                np.ascontiguousarray(data, dtype=np.float64),
            )
            return

        dense = np.ascontiguousarray(arg, dtype=np.float64)
        if dense.ndim != 2:
            raise ValueError(f"NpCSR dense constructor expects a 2-D array, got ndim={dense.ndim}.")
        self.shape = (int(dense.shape[0]), int(dense.shape[1]))
        rows, cols = np.nonzero(dense)
        self._from_coo(
            rows.astype(np.int64), cols.astype(np.int64), dense[rows, cols].astype(np.float64)
        )

    def _from_coo(self, rows, cols, data):
        """Assemble sorted CSR from COO triples, summing duplicate (row, col)."""
        m, n = self.shape
        if rows.size == 0:
            self.indptr = np.zeros(m + 1, dtype=np.int32)
            self.indices = np.zeros(0, dtype=np.int32)
            self.data = np.zeros(0, dtype=np.float64)
            return
        # A linearised (row, col) key sorts into canonical CSR order in one pass.
        key = rows * np.int64(n) + cols
        order = np.argsort(key, kind="stable")
        key_s = key[order]
        rows_s = rows[order]
        cols_s = cols[order]
        data_s = data[order]
        uniq_mask = np.empty(key_s.shape[0], dtype=bool)
        uniq_mask[0] = True
        np.not_equal(key_s[1:], key_s[:-1], out=uniq_mask[1:])
        group_id = np.cumsum(uniq_mask) - 1
        summed = np.zeros(int(group_id[-1]) + 1, dtype=np.float64)
        np.add.at(summed, group_id, data_s)
        u_rows = rows_s[uniq_mask]
        u_cols = cols_s[uniq_mask]
        indptr = np.zeros(m + 1, dtype=np.int32)
        np.add.at(indptr, u_rows + 1, 1)
        np.cumsum(indptr, out=indptr)
        self.indptr = indptr
        self.indices = np.ascontiguousarray(u_cols, dtype=np.int32)
        self.data = np.ascontiguousarray(summed, dtype=np.float64)

    @property
    def nnz(self) -> int:
        return int(self.indices.shape[0])

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def T(self) -> NpCSR:
        """Structural transpose ``A^T`` (sorted CSR), == scipy ``A.T.tocsr()``."""
        m, n = self.shape
        t_indptr, t_indices, t_data = _csr_transpose(self.indptr, self.indices, self.data, m, n)
        out = NpCSR.__new__(NpCSR)
        out.shape = (n, m)
        out.indptr = t_indptr
        out.indices = t_indices
        out.data = t_data
        return out

    def tocsr(self) -> NpCSR:
        """Return self (already CSR) — interface-compat with scipy ``.tocsr()``."""
        return self

    def copy(self) -> NpCSR:
        return NpCSR(self)

    def sort_indices(self) -> None:
        """Sort columns ascending within each row, in place (idempotent)."""
        if self.nnz <= 1:
            return
        m = self.shape[0]
        rows = np.repeat(np.arange(m, dtype=np.int64), np.diff(self.indptr.astype(np.int64)))
        cols = self.indices.astype(np.int64)
        same_row = rows[1:] == rows[:-1]
        if not np.any(same_row & (cols[1:] < cols[:-1])):
            return
        order = np.lexsort((cols, rows))
        self.indices = np.ascontiguousarray(self.indices[order], dtype=np.int32)
        self.data = np.ascontiguousarray(self.data[order], dtype=np.float64)

    def diagonal(self) -> np.ndarray:
        """Main diagonal as a dense vector of length ``min(m, n)`` (duplicates summed)."""
        m, n = self.shape
        k = min(m, n)
        d = np.zeros(k, dtype=np.float64)
        if self.nnz:
            rows = np.repeat(np.arange(m, dtype=np.int64), np.diff(self.indptr.astype(np.int64)))
            cols = self.indices.astype(np.int64)
            on_diag = (rows == cols) & (rows < k)
            if np.any(on_diag):
                np.add.at(d, rows[on_diag], self.data[on_diag])
        return d

    def toarray(self) -> np.ndarray:
        """Materialise the dense 2-D array (sums any duplicate stored entries)."""
        m, n = self.shape
        dense = np.zeros((m, n), dtype=np.float64)
        if self.nnz:
            rows = np.repeat(np.arange(m, dtype=np.int64), np.diff(self.indptr.astype(np.int64)))
            np.add.at(dense, (rows, self.indices.astype(np.int64)), self.data)
        return dense

    def eliminate_zeros(self) -> None:
        """Drop entries that are exactly ``0.0`` (in place), == scipy's method."""
        ez_indptr, ez_indices, ez_data = _eliminate_zeros_csr(
            self.indptr, self.indices, self.data, self.shape[0]
        )
        self.indptr = np.ascontiguousarray(ez_indptr, dtype=np.int32)
        self.indices = ez_indices
        self.data = ez_data

    def astype(self, dtype) -> NpCSR:
        out = NpCSR(self)
        out.data = out.data.astype(dtype)
        return out

    def __matmul__(self, other):
        """CSR @ CSR -> :class:`NpCSR`; CSR @ dense vector/matrix -> :class:`numpy.ndarray`."""
        dense_other = np.asarray(other)
        if dense_other.ndim in {1, 2}:
            if self.shape[1] != dense_other.shape[0]:
                raise ValueError(
                    f"NpCSR matmul shape mismatch: A is {self.shape}, B is {dense_other.shape} "
                    "(A.shape[1] must equal B.shape[0])"
                )
            result_shape = (
                (self.shape[0],) if dense_other.ndim == 1 else (self.shape[0], dense_other.shape[1])
            )
            result = np.zeros(
                result_shape, dtype=np.result_type(self.data.dtype, dense_other.dtype)
            )
            rows = np.repeat(
                np.arange(self.shape[0], dtype=np.int64),
                np.diff(self.indptr.astype(np.int64)),
            )
            if dense_other.ndim == 1:
                products = self.data * dense_other[self.indices]
                if np.iscomplexobj(products):
                    # ``np.bincount`` does not accept complex weights.
                    np.add.at(result, rows, products)
                else:
                    result[...] = np.bincount(rows, weights=products, minlength=self.shape[0])
            else:
                np.add.at(result, rows, self.data[:, None] * dense_other[self.indices])
            return result

        other = as_npcsr(other)
        if self.shape[1] != other.shape[0]:
            raise ValueError(
                f"NpCSR matmul shape mismatch: A is {self.shape}, B is {other.shape} "
                "(A.shape[1] must equal B.shape[0])"
            )
        c_indptr, c_indices, c_data = spgemm_csr(
            self.indptr,
            self.indices,
            self.data,
            other.indptr,
            other.indices,
            other.data,
            int(self.shape[0]),
            int(other.shape[1]),
        )
        out = NpCSR.__new__(NpCSR)
        out.shape = (int(self.shape[0]), int(other.shape[1]))
        out.indptr = c_indptr
        out.indices = c_indices
        out.data = c_data
        return out

    def _elementwise_add(self, other, sign: float) -> NpCSR:
        """``self + sign*other`` (structural union; values summed)."""
        other = as_npcsr(other)
        if self.shape != other.shape:
            raise ValueError(f"NpCSR add/sub shape mismatch: {self.shape} vs {other.shape}")
        m, n = self.shape
        rows_a = np.repeat(np.arange(m, dtype=np.int64), np.diff(self.indptr.astype(np.int64)))
        rows_b = np.repeat(np.arange(m, dtype=np.int64), np.diff(other.indptr.astype(np.int64)))
        rows = np.concatenate([rows_a, rows_b])
        cols = np.concatenate([self.indices.astype(np.int64), other.indices.astype(np.int64)])
        data = np.concatenate([self.data, sign * other.data])
        out = NpCSR.__new__(NpCSR)
        out.shape = (m, n)
        out._from_coo(rows, cols, data)
        return out

    def __add__(self, other) -> NpCSR:
        return self._elementwise_add(other, 1.0)

    def __radd__(self, other) -> NpCSR:
        if np.isscalar(other) and other == 0:
            return NpCSR(self)
        return self._elementwise_add(as_npcsr(other), 1.0)

    def __sub__(self, other) -> NpCSR:
        return self._elementwise_add(other, -1.0)

    def __mul__(self, scalar):
        """Scalar multiply, or preserve scipy ``csr_matrix`` dense-product compatibility."""
        if not np.isscalar(scalar):
            return self @ scalar
        out = NpCSR(self)
        out.data *= scalar
        return out

    __rmul__ = __mul__

    def __gt__(self, scalar) -> NpCSR:
        """``A > c`` as a 1.0-pattern CSR over the stored entries (used for ``(S + S^T) > 0``)."""
        keep = self.data > scalar
        m, n = self.shape
        rows = np.repeat(np.arange(m, dtype=np.int64), np.diff(self.indptr.astype(np.int64)))
        out = NpCSR.__new__(NpCSR)
        out.shape = (m, n)
        out._from_coo(rows[keep], self.indices[keep].astype(np.int64), np.ones(int(keep.sum())))
        return out


def as_npcsr(A) -> NpCSR:
    """Coerce an :class:`NpCSR`, any CSR-like object or a dense 2-D array to :class:`NpCSR`."""
    if isinstance(A, NpCSR):
        return A
    if hasattr(A, "indptr") and hasattr(A, "indices") and hasattr(A, "data"):
        Acsr = A.tocsr() if hasattr(A, "tocsr") else A
        out = NpCSR(
            (Acsr.data, Acsr.indices, Acsr.indptr),
            shape=tuple(Acsr.shape),
        )
        out.sort_indices()
        # Keep the source dtype so the f64-only csr_provider guard still fires for f32 input.
        src_dtype = np.asarray(Acsr.data).dtype
        if src_dtype != out.data.dtype:
            out.data = out.data.astype(src_dtype)
        return out
    return NpCSR(np.asarray(A))


def constrain_coo(
    rows: np.ndarray, cols: np.ndarray, data: np.ndarray, constrained: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """COO triplets with the constrained DOFs as identity rows and columns, pattern kept.

    Triplets in a constrained row or column are dropped and each constrained DOF gets a
    unit diagonal. Nothing else is removed, so entries that happen to be zero stay stored
    once the triplets are summed into CSR (``NpCSR((data, (rows, cols)), shape=)`` or
    scipy's ``coo_matrix(...).tocsr()``; neither drops zeros). The pattern then depends on
    ``rows``, ``cols`` and ``constrained`` only, never on the values, so
    :class:`~tisolvers.linear.SmoothedAggregationAMGPreconditioner` refreshes its hierarchy
    numerically instead of rebuilding it when an entry passes through zero. Zeroing the
    columns as well as the rows keeps the free block symmetric positive definite.

    Args:
        rows, cols: integer DOF indices of the triplets.
        data: values, same length.
        constrained: ``(n,)`` bool, ``True`` for a constrained DOF; ``n`` is the matrix size.

    Raises:
        ValueError: the triplet arrays differ in length, or an index is outside ``constrained``.
    """
    rows = np.asarray(rows)
    cols = np.asarray(cols)
    data = np.asarray(data, dtype=np.float64)
    flat = np.asarray(constrained, dtype=bool).reshape(-1)
    if not (rows.shape == cols.shape == data.shape):
        raise ValueError(
            f"rows, cols and data must have one shape; got {rows.shape}, {cols.shape}, {data.shape}"
        )
    n = flat.shape[0]
    if rows.size and (max(rows.max(), cols.max()) >= n or min(rows.min(), cols.min()) < 0):
        raise ValueError(f"a triplet index is outside the {n} DOFs of the constraint mask")
    free = ~(flat[rows] | flat[cols])
    held = np.flatnonzero(flat)
    return (
        np.concatenate([rows[free], held.astype(rows.dtype, copy=False)]),
        np.concatenate([cols[free], held.astype(cols.dtype, copy=False)]),
        np.concatenate([data[free], np.ones(held.size)]),
    )
