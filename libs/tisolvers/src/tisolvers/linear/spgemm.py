"""Taichi SpGEMM (CSR x CSR -> sorted CSR) and the Galerkin triple product.

Entry points: :func:`spgemm_csr`, :func:`spgemm_product`, :func:`galerkin_rap`.
Two-pass Gustavson (symbolic row counts, then numeric with per-row insertion
sort), race-free per output row; host-side AMG setup, not the hot path.
No scipy (INV-DG-1 leaf); boundary containers are ``_csr.NpCSR``.
"""

import gc

import numpy as np
import taichi as ti

__all__ = ["galerkin_rap", "spgemm_csr", "spgemm_product"]


# A per-output-row dense workspace would be O(n_rows * n_cols); instead W
# workers each own one workspace row and process a contiguous chunk of rows
# serially, so memory is O(W * n_cols) and writes are race-free.
_SPGEMM_N_WORKERS = 1024
# Workspace budget in cells (~16 B each over stamp/pos/acc): ~0.5 GB worst case.
_SPGEMM_WORKSPACE_BUDGET_CELLS = 32 * 1024 * 1024


@ti.kernel
def _spgemm_symbolic(
    a_indptr: ti.types.ndarray(ndim=1),
    a_indices: ti.types.ndarray(ndim=1),
    b_indptr: ti.types.ndarray(ndim=1),
    b_indices: ti.types.ndarray(ndim=1),
    stamp: ti.types.ndarray(ndim=2),
    row_nnz: ti.types.ndarray(ndim=1),
    n_rows: ti.i32,
    n_workers: ti.i32,
):
    """Count distinct output columns per row of ``C = A @ B`` (worker-chunked).

    ``stamp[w, c] = i + 1`` marks column ``c`` seen in row ``i``, so a worker
    reuses its zero-initialised row without resets.
    """
    ti.loop_config(block_dim=256)
    for w in range(n_workers):
        chunk = (n_rows + n_workers - 1) // n_workers
        r0 = w * chunk
        r1 = ti.min(r0 + chunk, n_rows)
        for i in range(r0, r1):
            marker = i + 1  # unique per row: distinguishes "seen in row i"
            cnt = 0
            for ka in range(a_indptr[i], a_indptr[i + 1]):
                k = a_indices[ka]
                for kb in range(b_indptr[k], b_indptr[k + 1]):
                    c = b_indices[kb]
                    is_new = stamp[w, c] != marker
                    stamp[w, c] = ti.select(is_new, marker, stamp[w, c])
                    cnt += ti.cast(is_new, ti.i32)
            row_nnz[i] = cnt


@ti.kernel
def _spgemm_numeric(
    a_indptr: ti.types.ndarray(ndim=1),
    a_indices: ti.types.ndarray(ndim=1),
    a_data: ti.types.ndarray(ndim=1),
    b_indptr: ti.types.ndarray(ndim=1),
    b_indices: ti.types.ndarray(ndim=1),
    b_data: ti.types.ndarray(ndim=1),
    c_indptr: ti.types.ndarray(ndim=1),
    pos: ti.types.ndarray(ndim=2),
    acc: ti.types.ndarray(ndim=2),
    c_indices: ti.types.ndarray(ndim=1),
    c_data: ti.types.ndarray(ndim=1),
    n_rows: ti.i32,
    n_workers: ti.i32,
):
    """Accumulate and write each output row of ``C = A @ B``, columns sorted ascending.

    ``pos`` must be ``-1``-filled on entry; touched ``pos``/``acc`` slots are
    reset after each row.
    """
    ti.loop_config(block_dim=256)
    for w in range(n_workers):
        chunk = (n_rows + n_workers - 1) // n_workers
        r0 = w * chunk
        r1 = ti.min(r0 + chunk, n_rows)
        for i in range(r0, r1):
            start = c_indptr[i]
            cur = start
            for ka in range(a_indptr[i], a_indptr[i + 1]):
                k = a_indices[ka]
                aval = a_data[ka]
                for kb in range(b_indptr[k], b_indptr[k + 1]):
                    c = b_indices[kb]
                    contrib = aval * b_data[kb]
                    if pos[w, c] == -1:
                        pos[w, c] = cur
                        c_indices[cur] = c
                        acc[w, c] = contrib
                        cur += 1
                    else:
                        acc[w, c] += contrib
            for s in range(start, cur):
                col = c_indices[s]
                c_data[s] = acc[w, col]
                pos[w, col] = -1
                acc[w, col] = 0.0
            for s in range(start + 1, cur):
                col_s = c_indices[s]
                val_s = c_data[s]
                t = s - 1
                while t >= start and c_indices[t] > col_s:
                    c_indices[t + 1] = c_indices[t]
                    c_data[t + 1] = c_data[t]
                    t -= 1
                c_indices[t + 1] = col_s
                c_data[t + 1] = val_s


def _upload(host: np.ndarray, dtype, size: int | None = None):
    """Device ndarray of ``size`` (default ``host.size``) entries holding ``host`` at the front."""
    n = int(host.shape[0]) if size is None else int(size)
    nd = ti.ndarray(dtype, shape=(n,))
    if host.shape[0] == n:
        nd.from_numpy(np.ascontiguousarray(host))
    elif host.shape[0] > 0:
        pad = np.zeros(n, dtype=host.dtype)
        pad[: host.shape[0]] = host
        nd.from_numpy(pad)
    else:
        nd.fill(0)
    return nd


def _collect_if_compiled(runtime, n_compiled: int) -> None:
    """Break the compiling-launch reference cycle on our ndarrays while this program lives.

    see lesson L399
    """
    if runtime.get_num_compiled_functions() != n_compiled:
        gc.collect()


def spgemm_csr(
    a_indptr,
    a_indices,
    a_data,
    b_indptr,
    b_indices,
    b_data,
    n_rows: int,
    n_cols: int,
    dtype=ti.f64,
):
    """``C = A @ B`` as a sorted CSR triple ``(indptr int32, indices int32, data float64)``.

    ``a_data``/``b_data`` must be float64; ``n_cols`` sizes the dense workspace.
    Entries that sum to exactly 0.0 are kept.
    """
    a_indptr = np.ascontiguousarray(a_indptr, dtype=np.int32)
    a_indices = np.ascontiguousarray(a_indices, dtype=np.int32)
    a_data = np.ascontiguousarray(a_data, dtype=np.float64)
    b_indptr = np.ascontiguousarray(b_indptr, dtype=np.int32)
    b_indices = np.ascontiguousarray(b_indices, dtype=np.int32)
    b_data = np.ascontiguousarray(b_data, dtype=np.float64)

    a_nnz = int(a_indices.shape[0])
    b_nnz = int(b_indices.shape[0])
    k_rows = int(b_indptr.shape[0] - 1)

    # The kernels index ``b_indptr[a_indices[ka]]`` unclamped; reject an
    # inner-dimension mismatch here to avoid an out-of-bounds read.
    if a_nnz > 0 and int(a_indices.max()) >= k_rows:
        raise ValueError(
            f"SpGEMM inner-dimension mismatch: A has a column index "
            f"{int(a_indices.max())} >= B row count K={k_rows} "
            f"(A.shape[1] must equal B.shape[0])"
        )

    if n_rows == 0:
        return (
            np.zeros(1, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.float64),
        )

    ncol_alloc = max(int(n_cols), 1)
    n_workers = min(_SPGEMM_N_WORKERS, n_rows)
    max_workers_by_mem = max(1, _SPGEMM_WORKSPACE_BUDGET_CELLS // ncol_alloc)
    n_workers = max(1, min(n_workers, max_workers_by_mem))

    # Transient buffers are ndarrays, freed when the last reference goes. A
    # FieldsBuilder tree would need SNodeTree.destroy(), which clears every compiled
    # kernel of the program; the recompiled code is never freed, and per-Newton RAP
    # refreshes then grow RSS without bound. Plain ``ti.field`` is never freed and
    # exhausts the 512-tree LLVM runtime limit. see lesson L20261105-zh4p
    runtime = ti.lang.impl.get_runtime()
    n_compiled = runtime.get_num_compiled_functions()
    np_dt = np.float64 if dtype == ti.f64 else np.float32

    a_indptr_d = _upload(a_indptr, ti.i32)
    a_idx_d = _upload(a_indices, ti.i32, max(a_nnz, 1))
    b_indptr_d = _upload(b_indptr, ti.i32)
    b_idx_d = _upload(b_indices, ti.i32, max(b_nnz, 1))
    stamp = ti.ndarray(ti.i32, shape=(n_workers, ncol_alloc))
    stamp.fill(0)
    row_nnz = ti.ndarray(ti.i32, shape=(n_rows,))
    _spgemm_symbolic(a_indptr_d, a_idx_d, b_indptr_d, b_idx_d, stamp, row_nnz, n_rows, n_workers)
    row_nnz_np = row_nnz.to_numpy()
    del stamp, row_nnz

    c_indptr = np.zeros(n_rows + 1, dtype=np.int32)
    np.cumsum(row_nnz_np, out=c_indptr[1:])
    c_nnz = int(c_indptr[-1])

    if c_nnz == 0:
        _collect_if_compiled(runtime, n_compiled)
        return c_indptr, np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float64)

    a_dat_d = _upload(a_data.astype(np_dt, copy=False), dtype, max(a_nnz, 1))
    b_dat_d = _upload(b_data.astype(np_dt, copy=False), dtype, max(b_nnz, 1))
    c_indptr_d = _upload(c_indptr, ti.i32)
    c_idx_d = ti.ndarray(ti.i32, shape=(c_nnz,))
    c_dat_d = ti.ndarray(dtype, shape=(c_nnz,))
    # ``pos[w, col]``: output slot assigned in the current row (-1 == none).
    pos = ti.ndarray(ti.i32, shape=(n_workers, ncol_alloc))
    pos.fill(-1)
    acc = ti.ndarray(dtype, shape=(n_workers, ncol_alloc))
    acc.fill(0.0)
    _spgemm_numeric(
        a_indptr_d,
        a_idx_d,
        a_dat_d,
        b_indptr_d,
        b_idx_d,
        b_dat_d,
        c_indptr_d,
        pos,
        acc,
        c_idx_d,
        c_dat_d,
        n_rows,
        n_workers,
    )
    c_indices = np.ascontiguousarray(c_idx_d.to_numpy(), dtype=np.int32)
    c_data = np.ascontiguousarray(c_dat_d.to_numpy(), dtype=np.float64)
    del a_indptr_d, a_idx_d, a_dat_d, b_indptr_d, b_idx_d, b_dat_d
    del c_indptr_d, c_idx_d, c_dat_d, pos, acc
    _collect_if_compiled(runtime, n_compiled)
    return c_indptr, c_indices, c_data


def _csr_transpose(indptr, indices, data, n_rows: int, n_cols: int):
    """CSR transpose as a sorted ``(n_cols, n_rows)`` triple (stable argsort; no scipy)."""
    indptr = np.ascontiguousarray(indptr, dtype=np.int64)
    indices = np.ascontiguousarray(indices, dtype=np.int64)
    data = np.ascontiguousarray(data, dtype=np.float64)
    nnz = int(indices.shape[0])

    t_indptr = np.zeros(n_cols + 1, dtype=np.int64)
    if nnz > 0:
        np.add.at(t_indptr, indices + 1, 1)
    np.cumsum(t_indptr, out=t_indptr)

    if nnz > 0:
        row_of_entry = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(indptr))
        order = np.argsort(indices, kind="stable")
        t_indices = np.ascontiguousarray(row_of_entry[order], dtype=np.int32)
        t_data = np.ascontiguousarray(data[order], dtype=np.float64)
    else:
        t_indices = np.zeros(0, dtype=np.int32)
        t_data = np.zeros(0, dtype=np.float64)
    return (
        np.ascontiguousarray(t_indptr, dtype=np.int32),
        t_indices,
        t_data,
    )


def _eliminate_zeros_csr(indptr, indices, data, n_rows: int):
    """Drop entries that are exactly 0.0."""
    indptr = np.ascontiguousarray(indptr, dtype=np.int64)
    indices = np.ascontiguousarray(indices, dtype=np.int32)
    data = np.ascontiguousarray(data, dtype=np.float64)
    keep = data != 0.0
    if keep.all():
        return (
            np.ascontiguousarray(indptr, dtype=np.int32),
            indices,
            data,
        )
    row_of_entry = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(indptr))
    new_indptr = np.zeros(n_rows + 1, dtype=np.int32)
    kept_rows = row_of_entry[keep]
    if kept_rows.size:
        np.add.at(new_indptr, kept_rows + 1, 1)
    np.cumsum(new_indptr, out=new_indptr)
    return new_indptr, indices[keep], data[keep]


def spgemm_product(A, B, dtype=ti.f64):
    """``A @ B`` for sorted-CSR-like operands, returned as ``NpCSR``; exact zeros kept."""
    from ._csr import as_npcsr

    A = as_npcsr(A)
    A.sort_indices()
    B = as_npcsr(B)
    B.sort_indices()
    if A.shape[1] != B.shape[0]:
        raise ValueError(
            f"SpGEMM shape mismatch: A is {A.shape}, B is {B.shape} "
            f"(A.shape[1] must equal B.shape[0])"
        )
    # NpCSR.__matmul__ already routes through spgemm_csr (sorted-CSR output).
    return A @ B


def galerkin_rap(A, P, dtype=ti.f64):
    """Galerkin coarse operator ``A_c = P^T A P`` as ``NpCSR`` (sorted, symmetrised, zeros kept).

    Computed as ``R @ (A @ P)`` with the structural transpose ``R = P^T``, then
    ``0.5 (A_c + A_c^T)`` to remove triple-product round-off. Entries that come out
    exactly zero stay stored, so the pattern of ``A_c`` depends only on the patterns
    of ``A`` and ``P``: a numeric refresh over a fixed ``P`` keeps every coarse
    pattern, and the V-cycle is refreshed in place instead of rebuilt.
    """
    from ._csr import NpCSR, as_npcsr

    A = as_npcsr(A)
    A.sort_indices()
    P = as_npcsr(P)
    P.sort_indices()
    if A.shape[0] != A.shape[1]:
        raise ValueError(f"galerkin_rap: A must be square, got {A.shape}")
    if A.shape[1] != P.shape[0]:
        raise ValueError(
            f"galerkin_rap: incompatible shapes A={A.shape}, P={P.shape} "
            f"(A.shape[1] must equal P.shape[0])"
        )
    n = int(A.shape[0])
    n_coarse = int(P.shape[1])

    r_indptr, r_indices, r_data = _csr_transpose(P.indptr, P.indices, P.data, n, n_coarse)

    ap_indptr, ap_indices, ap_data = spgemm_csr(
        A.indptr, A.indices, A.data, P.indptr, P.indices, P.data, n, n_coarse, dtype=dtype
    )
    ac_indptr, ac_indices, ac_data = spgemm_csr(
        r_indptr,
        r_indices,
        r_data,
        ap_indptr,
        ap_indices,
        ap_data,
        n_coarse,
        n_coarse,
        dtype=dtype,
    )

    A_c = NpCSR((ac_data, ac_indices, ac_indptr), shape=(n_coarse, n_coarse))
    A_c.sort_indices()
    A_c = 0.5 * (A_c + A_c.T)
    A_c.sort_indices()
    return A_c
