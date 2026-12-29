"""Host-side absolute CSR row sums ``sum_j |a_ij|`` for Gershgorin bounds.

Entry point: :func:`csr_abs_row_sums`. ``"add_at"`` and ``"bincount"`` sum
each row sequentially in stored order; ``"reduceat"`` sums long rows pairwise
and can differ in the last bits. Callers keep their own method: the K0
V-cycle's Chebyshev ``beta`` depends bitwise on ``"add_at"``.
"""

import numpy as np

METHODS = ("add_at", "bincount", "reduceat")


def csr_abs_row_sums(indptr, data, n, *, method):
    """``sum_j |a_ij|`` per row of a CSR triple, summed with ``method``.

    Returns a float64 vector of length ``n``; duplicate entries in a row are
    summed and empty rows give 0.
    """
    if method == "add_at":
        out = np.zeros(n, dtype=np.float64)
        if n > 0 and data.size:
            rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr.astype(np.int64)))
            np.add.at(out, rows, np.abs(data))
        return out
    if method == "bincount":
        rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr.astype(np.int64)))
        return np.bincount(rows, weights=np.abs(data), minlength=n)
    if method == "reduceat":
        indptr = np.asarray(indptr)
        values = np.abs(np.asarray(data, dtype=np.float64))
        # reduceat needs every start below len(values) and sums up to the next start,
        # so only the non-empty rows are passed: their starts are strictly increasing
        # and each segment is exactly one row.
        sums = np.zeros(indptr.size - 1)
        filled = np.diff(indptr) > 0
        if filled.any():
            sums[filled] = np.add.reduceat(values, indptr[:-1][filled])
        return sums
    raise ValueError(f"method must be one of {METHODS}; got {method!r}")
