"""Smoothed-aggregation AMG coarsening and the assembled sparse Galerkin hierarchy.

Entry points: :func:`build_hierarchy`, :class:`AMGLevel`. Per level: strength
``|a_ij| >= theta sqrt(|a_ii a_jj|)``, greedy two-pass aggregation, tentative
prolongator (piecewise constant, or near-null-space QR for vector operators),
one filtered-Jacobi smoothing pass, ``R = P^T`` structurally and ``A_c = R A P``
via the Taichi SpGEMM. Setup is host-side; each level's SpMV runs on device.
"""

import logging

import numpy as np
import taichi as ti

from ..utils.csr_rowsums import csr_abs_row_sums
from ..utils.reductions import csr_row_dot
from ..utils.snode_trees import OwnedFields
from ._csr import NpCSR, as_npcsr
from .spgemm import _collect_if_compiled, _upload, galerkin_rap, spgemm_product

logger = logging.getLogger(__name__)


def _np_dtype(dtype):
    """Host dtype matching a Taichi float dtype."""
    return np.float64 if dtype == ti.f64 else np.float32


@ti.kernel
def _strength_mark_kernel(
    indptr: ti.types.ndarray(ndim=1),
    indices: ti.types.ndarray(ndim=1),
    data: ti.types.ndarray(ndim=1),
    sqrt_diag: ti.types.ndarray(ndim=1),
    theta: ti.f64,
    n: ti.i32,
    strong: ti.types.ndarray(ndim=1),
):
    """Mark each stored off-diagonal entry strong (1) or weak (0); race-free per row.

    A stored exact zero is weak whatever ``theta``: it is no connection.
    """
    ti.loop_config(block_dim=256)
    for i in range(n):
        di = sqrt_diag[i]
        for k in range(indptr[i], indptr[i + 1]):
            j = indices[k]
            thresh = theta * di * sqrt_diag[j]
            is_strong = (j != i) and (data[k] != 0.0) and (ti.abs(data[k]) >= thresh)
            strong[k] = ti.cast(is_strong, ti.i32)


def _strength_pattern(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    diag_abs: np.ndarray,
    theta: float,
    n: int,
    dtype,
) -> tuple[np.ndarray, np.ndarray]:
    """``(rows, cols)`` of the strong off-diagonal entries."""
    nnz = int(indices.shape[0])
    # Zero diagonals become +inf, so such a DOF has no strong connections.
    sqrt_diag = np.sqrt(np.where(diag_abs > 0.0, diag_abs, np.inf))

    runtime = ti.lang.impl.get_runtime()
    n_compiled = runtime.get_num_compiled_functions()
    np_dt = _np_dtype(dtype)
    nnz_alloc = max(nnz, 1)
    indptr_f = _upload(np.asarray(indptr, dtype=np.int32), ti.i32)
    indices_f = _upload(np.asarray(indices, dtype=np.int32), ti.i32, nnz_alloc)
    data_f = _upload(np.asarray(data, dtype=np_dt), dtype, nnz_alloc)
    sqrt_diag_f = _upload(np.asarray(sqrt_diag, dtype=np_dt), dtype, max(n, 1))
    strong_f = ti.ndarray(ti.i32, shape=(nnz_alloc,))
    strong_f.fill(0)

    if nnz > 0 and n > 0:
        _strength_mark_kernel(indptr_f, indices_f, data_f, sqrt_diag_f, float(theta), n, strong_f)

    strong = strong_f.to_numpy()[:nnz].astype(bool)
    del indptr_f, indices_f, data_f, sqrt_diag_f, strong_f
    _collect_if_compiled(runtime, n_compiled)
    row_of_entry = np.repeat(np.arange(n, dtype=np.int64), np.diff(indptr))
    rows = row_of_entry[strong]
    cols = indices[strong].astype(np.int64)
    return rows, cols


def strength_of_connection(A, theta: float, dtype=ti.f64) -> NpCSR:
    """Symmetrised off-diagonal strength graph: ``|A[i,j]| >= theta sqrt(|A[i,i]| |A[j,j]|)``.

    Stored exact zeros are never strong. Returns an ``NpCSR`` pattern with data 1.0 and no diagonal.
    """
    A = as_npcsr(A)
    n = A.shape[0]
    diag_abs = np.abs(A.diagonal())
    rows, cols = _strength_pattern(A.indptr, A.indices, A.data, diag_abs, theta, n, dtype)
    S = NpCSR((np.ones(rows.size), (rows, cols)), shape=(n, n)) if rows.size else NpCSR((n, n))
    S = ((S + S.T) > 0).astype(np.float64)
    return S


def _aggregate_csr(indptr: np.ndarray, indices: np.ndarray, n: int) -> np.ndarray:
    """Greedy two-pass aggregation over strength-graph CSR index arrays (deterministic order)."""
    agg = np.full(n, -1, dtype=np.int64)
    next_agg = 0

    for i in range(n):
        if agg[i] != -1:
            continue
        nbrs = indices[indptr[i] : indptr[i + 1]]
        if nbrs.size and np.any(agg[nbrs] != -1):
            continue
        agg[i] = next_agg
        agg[nbrs] = next_agg
        next_agg += 1

    for i in range(n):
        if agg[i] != -1:
            continue
        nbrs = indices[indptr[i] : indptr[i + 1]]
        joined = False
        for j in nbrs:
            if agg[j] != -1:
                agg[i] = agg[j]
                joined = True
                break
        if not joined:
            agg[i] = next_agg
            next_agg += 1

    return agg


def aggregate(S) -> np.ndarray:
    """Greedy two-pass aggregation; ``agg[i]`` is the aggregate of DOF ``i``.

    Pass 1 seeds an aggregate at each DOF whose closed strong neighbourhood is
    unaggregated; pass 2 attaches leftovers to their first aggregated neighbour,
    else a singleton. Serial on the host so the partition is deterministic.
    """
    logger.info(
        "smoothed_aggregation.aggregate: greedy two-pass aggregation runs "
        "serial-on-CPU (deterministic index-ordered sweep); GPU parallel "
        "(MIS-style) aggregation is not implemented."
    )
    S = S.tocsr()
    n = S.shape[0]
    return _aggregate_csr(S.indptr, S.indices, n)


def tentative_prolongator(agg: np.ndarray) -> NpCSR:
    """Piecewise-constant tentative prolongator: ``T[i, agg[i]] = 1``, shape ``(n, n_agg)``."""
    n = agg.shape[0]
    n_agg = int(agg.max()) + 1 if n > 0 else 0
    indptr = np.arange(n + 1, dtype=np.int32)
    indices = np.ascontiguousarray(agg, dtype=np.int32)
    data = np.ones(n, dtype=np.float64)
    return NpCSR((data, indices, indptr), shape=(n, n_agg))


def rigid_body_modes(coords: np.ndarray | None, nnodes: int, dim: int) -> np.ndarray:
    """Rigid-body near-null space ``B``, node-major x dim (``dof = node * dim + comp``).

    ``dim`` translations always; with ``coords`` also ``dim (dim - 1) / 2``
    rotations about the centroid. Without ``coords`` a warning is logged and only
    translations are returned.

    Returns:
        ``(nnodes * dim, n_modes)`` float64 array.
    """
    ndof = nnodes * dim
    n_rot = dim * (dim - 1) // 2

    if coords is None:
        logger.warning(
            "rigid_body_modes: no nodal coordinates supplied; falling back to the "
            "%d translation modes only (rotation modes omitted). The coarse space "
            "will still yield an SPD M^-1 but may converge more slowly on "
            "elasticity. Supply (nnodes, dim) coordinates for the full rigid-body "
            "near-nullspace.",
            dim,
        )
        B = np.zeros((ndof, dim), dtype=np.float64)
        for c in range(dim):
            B[c::dim, c] = 1.0
        return B

    coords = np.ascontiguousarray(coords, dtype=np.float64)
    if coords.shape != (nnodes, dim):
        raise ValueError(
            f"coords must have shape (nnodes, dim) = {(nnodes, dim)}; got {coords.shape}"
        )

    n_modes = dim + n_rot
    B = np.zeros((ndof, n_modes), dtype=np.float64)

    for c in range(dim):
        B[c::dim, c] = 1.0

    xc = coords - coords.mean(axis=0, keepdims=True)
    col = dim
    for p in range(dim):
        for q in range(p + 1, dim):
            mode = np.zeros((nnodes, dim), dtype=np.float64)
            mode[:, p] = -xc[:, q]
            mode[:, q] = +xc[:, p]
            B[:, col] = mode.reshape(-1)
            col += 1
    return B


_NO_COL = 2147483647  # int32 sentinel: "this scalar row of the node is exhausted"


@ti.func
def _next_block_col(indptr: ti.template(), indices: ti.template(), p, node_i, b: ti.template()):
    """Smallest node column still pending among the ``b`` scalar rows of ``node_i``, else ``_NO_COL``."""
    jmin = _NO_COL
    for r in ti.static(range(b)):
        if p[r] < indptr[node_i * b + r + 1]:
            jmin = ti.min(jmin, indices[p[r]] // b)
    return jmin


@ti.kernel
def _block_frob_count_kernel(
    indptr: ti.types.ndarray(ndim=1),
    indices: ti.types.ndarray(ndim=1),
    data: ti.types.ndarray(ndim=1),
    b: ti.template(),
    nnodes: ti.i32,
    row_nnz: ti.types.ndarray(ndim=1),
    dt: ti.template(),
):
    """Pass 1: count nonzero ``b x b`` blocks per nodal row (b-way merge, race-free)."""
    for node_i in range(nnodes):
        p = ti.Vector.zero(ti.i32, b)
        for r in ti.static(range(b)):
            p[r] = indptr[node_i * b + r]
        count = 0
        jmin = _next_block_col(indptr, indices, p, node_i, b)
        while jmin != _NO_COL:
            s = ti.cast(0.0, dt)
            for r in ti.static(range(b)):
                end = indptr[node_i * b + r + 1]
                while p[r] < end:
                    if indices[p[r]] // b != jmin:
                        break
                    s += data[p[r]] * data[p[r]]
                    p[r] += 1
            if s != 0.0:
                count += 1
            jmin = _next_block_col(indptr, indices, p, node_i, b)
        row_nnz[node_i] = count


@ti.kernel
def _block_frob_fill_kernel(
    indptr: ti.types.ndarray(ndim=1),
    indices: ti.types.ndarray(ndim=1),
    data: ti.types.ndarray(ndim=1),
    b: ti.template(),
    nnodes: ti.i32,
    out_indptr: ti.types.ndarray(ndim=1),
    out_indices: ti.types.ndarray(ndim=1),
    out_data: ti.types.ndarray(ndim=1),
    dt: ti.template(),
):
    """Pass 2: write each nodal row's block columns and Frobenius norms (zero blocks dropped)."""
    for node_i in range(nnodes):
        p = ti.Vector.zero(ti.i32, b)
        for r in ti.static(range(b)):
            p[r] = indptr[node_i * b + r]
        pos = out_indptr[node_i]
        jmin = _next_block_col(indptr, indices, p, node_i, b)
        while jmin != _NO_COL:
            s = ti.cast(0.0, dt)
            for r in ti.static(range(b)):
                end = indptr[node_i * b + r + 1]
                while p[r] < end:
                    if indices[p[r]] // b != jmin:
                        break
                    s += data[p[r]] * data[p[r]]
                    p[r] += 1
            if s != 0.0:
                out_indices[pos] = jmin
                out_data[pos] = ti.sqrt(s)
                pos += 1
            jmin = _next_block_col(indptr, indices, p, node_i, b)


# O(nnz) only, no dense intermediates: see lesson L390
def _block_frobenius_csr(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    block_size: int,
    nnodes: int,
    dtype,
) -> NpCSR:
    """Nodal block-Frobenius CSR ``Ablk[I, J] = ||A[I, J]||_F`` in ``O(nnz)`` memory."""
    n = nnodes * block_size
    A = NpCSR((data, indices, indptr), shape=(n, n))
    A.sort_indices()  # The merge needs ascending columns per scalar row (copy; caller untouched).
    nnz = int(A.indices.shape[0])
    if nnodes == 0 or nnz == 0:
        return NpCSR((max(nnodes, 0), max(nnodes, 0)))
    runtime = ti.lang.impl.get_runtime()
    n_compiled = runtime.get_num_compiled_functions()
    indptr_f = _upload(np.asarray(A.indptr, dtype=np.int32), ti.i32)
    indices_f = _upload(np.asarray(A.indices, dtype=np.int32), ti.i32)
    data_f = _upload(np.asarray(A.data, dtype=_np_dtype(dtype)), dtype)
    row_nnz_f = ti.ndarray(ti.i32, shape=(nnodes,))
    _block_frob_count_kernel(indptr_f, indices_f, data_f, int(block_size), nnodes, row_nnz_f, dtype)
    out_indptr = np.zeros(nnodes + 1, dtype=np.int32)
    np.cumsum(row_nnz_f.to_numpy(), out=out_indptr[1:])
    del row_nnz_f
    bnnz = int(out_indptr[-1])
    if bnnz == 0:
        del indptr_f, indices_f, data_f
        _collect_if_compiled(runtime, n_compiled)
        return NpCSR((nnodes, nnodes))
    out_indptr_f = _upload(out_indptr, ti.i32)
    out_indices_f = ti.ndarray(ti.i32, shape=(bnnz,))
    out_data_f = ti.ndarray(dtype, shape=(bnnz,))
    _block_frob_fill_kernel(
        indptr_f,
        indices_f,
        data_f,
        int(block_size),
        nnodes,
        out_indptr_f,
        out_indices_f,
        out_data_f,
        dtype,
    )
    out = NpCSR(
        (out_data_f.to_numpy().astype(np.float64), out_indices_f.to_numpy(), out_indptr),
        shape=(nnodes, nnodes),
    )
    del indptr_f, indices_f, data_f, out_indptr_f, out_indices_f, out_data_f
    _collect_if_compiled(runtime, n_compiled)
    return out


def block_strength_of_connection(A, block_size: int, theta: float, dtype=ti.f64) -> NpCSR:
    """Nodal strength graph from block Frobenius norms (``block_size`` DOFs per node).

    Aggregating scalar DOFs would split a node's components across aggregates.
    ``block_size == 1`` is :func:`strength_of_connection`.
    """
    if block_size == 1:
        return strength_of_connection(A, theta, dtype=dtype)

    n = A.shape[0]
    if n % block_size != 0:
        raise ValueError(
            f"operator size {n} is not a multiple of block_size {block_size} "
            "(node-major x dim layout required for block aggregation)"
        )
    nnodes = n // block_size
    A = A.tocsr()
    Ablk = _block_frobenius_csr(A.indptr, A.indices, A.data, block_size, nnodes, dtype)
    return strength_of_connection(Ablk, theta, dtype=dtype)


def _coarse_nodes(S: NpCSR, agg: np.ndarray, min_nodes: int) -> np.ndarray:
    """Aggregates of at least ``min_nodes`` nodes, renumbered; ``-1`` marks a node without one.

    A smaller aggregate has too few DOFs to carry every near-null-space mode, so its
    nodes join a strongly connected aggregate that is large enough, possibly through
    other nodes of small aggregates that joined first. A node with no strong path to a
    large aggregate, such as a clamped node kept as identity rows, joins nothing and
    is left to the smoother: as an aggregate of its own it would reappear on every
    level and stop the coarsening.
    """
    large = np.bincount(agg)[agg] >= min_nodes
    out = np.where(large, agg, -1)
    pending = np.flatnonzero(~large)
    while pending.size:
        left = []
        for i in pending:
            nbrs = S.indices[S.indptr[i] : S.indptr[i + 1]]
            nbrs = nbrs[out[nbrs] >= 0]
            if nbrs.size:
                out[i] = out[nbrs[0]]
            else:
                left.append(i)
        if len(left) == pending.size:
            break
        pending = np.asarray(left, dtype=pending.dtype)
    used = out >= 0
    out[used] = np.unique(out[used], return_inverse=True)[1]
    return out


def tentative_prolongator_nullspace(
    agg: np.ndarray, B: np.ndarray, block_size: int
) -> tuple[NpCSR, np.ndarray]:
    """Near-null-space tentative prolongator ``T`` and coarse ``B_coarse``; ``T B_coarse = B`` on aggregated nodes.

    Per aggregate, ``B_a = Q_a R_a`` (thin QR): ``Q_a`` fills the aggregate's
    columns of ``T`` and ``R_a`` stacks into ``B_coarse``. Nodes with ``agg == -1``
    get empty rows in ``T``.

    Returns:
        ``(T, B_coarse)`` of shapes ``(nnodes * block_size, n_coarse)`` and
        ``(n_coarse, n_modes)``.
    """
    nnodes = agg.shape[0]
    n_modes = B.shape[1]
    b = block_size
    n_agg = int(agg.max()) + 1 if nnodes > 0 else 0

    order = np.argsort(agg, kind="stable")
    agg_sorted = agg[order]
    boundaries = np.searchsorted(agg_sorted, np.arange(n_agg + 1))

    rows: list = []
    cols: list = []
    vals: list = []
    Bc_rows: list = []
    col_offset = 0

    for a in range(n_agg):
        member_nodes = order[boundaries[a] : boundaries[a + 1]]
        if member_nodes.size == 0:
            continue
        dof_idx = (member_nodes[:, None] * b + np.arange(b)[None, :]).reshape(-1)
        Ba = B[dof_idx, :]
        # rank < n_modes for a tiny aggregate; keep leading columns so Q is orthonormal.
        Q, R = np.linalg.qr(Ba)
        rank = min(Q.shape[1], Ba.shape[0], n_modes)
        Q = Q[:, :rank]
        R = R[:rank, :]
        n_local_dof = dof_idx.shape[0]
        for cc in range(rank):
            col = col_offset + cc
            for rr in range(n_local_dof):
                v = Q[rr, cc]
                if v != 0.0:
                    rows.append(dof_idx[rr])
                    cols.append(col)
                    vals.append(v)
        Bc_rows.append(R)
        col_offset += rank

    n_coarse = col_offset
    ndof = nnodes * b
    if vals:
        rows_a = np.asarray(rows, dtype=np.int64)
        cols_a = np.asarray(cols, dtype=np.int64)
        vals_a = np.asarray(vals, dtype=np.float64)
        srt = np.lexsort((cols_a, rows_a))  # primary key = row, secondary = col
        rows_s = rows_a[srt]
        indices = np.ascontiguousarray(cols_a[srt], dtype=np.int32)
        data = vals_a[srt]
        indptr = np.zeros(ndof + 1, dtype=np.int32)
        np.add.at(indptr, rows_s + 1, 1)
        np.cumsum(indptr, out=indptr)
        T = NpCSR((data, indices, indptr), shape=(ndof, n_coarse))
    else:
        T = NpCSR((ndof, n_coarse))
    B_coarse = np.vstack(Bc_rows) if Bc_rows else np.zeros((0, n_modes))
    return T, B_coarse


@ti.kernel
def _strength_filter_kernel(
    indptr: ti.types.ndarray(ndim=1),
    indices: ti.types.ndarray(ndim=1),
    data: ti.types.ndarray(ndim=1),
    s_indptr: ti.types.ndarray(ndim=1),
    s_indices: ti.types.ndarray(ndim=1),
    block_size: ti.i32,
    n: ti.i32,
    out_data: ti.types.ndarray(ndim=1),
):
    """Strength-filtered ``A_filt`` on ``A``'s own pattern; race-free per row.

    Strong off-diagonals (nodal pair in ``S``) are kept; weak and same-node
    entries are lumped onto the diagonal, preserving row sums.
    """
    ti.loop_config(block_dim=256)
    for i in range(n):
        node_i = i // block_size
        diag_k = -1
        lumped = ti.cast(0.0, ti.f64)
        for k in range(indptr[i], indptr[i + 1]):
            j = indices[k]
            node_j = j // block_size
            v = data[k]
            if j == i:
                diag_k = k
                out_data[k] = v
            else:
                # strong iff node_j is in S's row node_i (and not a self block)
                is_strong = 0
                if node_j != node_i:
                    for sk in range(s_indptr[node_i], s_indptr[node_i + 1]):
                        if s_indices[sk] == node_j:
                            is_strong = 1
                if is_strong == 1:
                    out_data[k] = v
                else:
                    out_data[k] = 0.0  # drop the weak / same-block entry ...
                    lumped += v  # ... and lump its mass onto the diagonal
        if diag_k != -1:
            out_data[diag_k] = data[diag_k] + lumped


def smooth_prolongator(
    A,
    S,
    T,
    omega_factor: float,
    block_size: int = 1,
) -> NpCSR:
    """One weighted-Jacobi pass ``P = (I - omega D^-1 A_filt) T`` on the tentative prolongator.

    ``A_filt`` lumps weak entries onto the diagonal; ``omega = omega_factor /
    rho`` with ``rho`` the Gershgorin bound of ``D^-1 A_filt``. For
    ``block_size > 1``, ``S`` is nodal and marks whole ``b x b`` blocks strong.
    """
    A = as_npcsr(A)
    n = A.shape[0]
    A.sort_indices()

    # Splice a structural (i, i) slot into rows without one, so the filter kernel
    # always has a diagonal to lump onto.
    if n > 0:
        row_of_entry = np.repeat(np.arange(n), np.diff(A.indptr))
        has_diag = np.zeros(n, dtype=bool)
        is_diag_entry = A.indices == row_of_entry
        has_diag[row_of_entry[is_diag_entry]] = True
        missing_rows = np.where(~has_diag)[0]
        if missing_rows.size:
            rows_all = np.concatenate([row_of_entry, missing_rows])
            cols_all = np.concatenate([A.indices.astype(np.int64), missing_rows])
            data_all = np.concatenate([A.data, np.zeros(missing_rows.size)])
            srt = np.lexsort((cols_all, rows_all))
            rows_s = rows_all[srt]
            new_indptr = np.zeros(n + 1, dtype=np.int32)
            np.add.at(new_indptr, rows_s + 1, 1)
            np.cumsum(new_indptr, out=new_indptr)
            A = NpCSR(
                (data_all[srt], np.ascontiguousarray(cols_all[srt], dtype=np.int32), new_indptr),
                shape=(n, n),
            )
            A.sort_indices()

    S = as_npcsr(S)
    S.sort_indices()
    nnz = int(A.indices.shape[0])
    nnz_alloc = max(nnz, 1)
    s_nnz_alloc = max(int(S.indices.shape[0]), 1)

    runtime = ti.lang.impl.get_runtime()
    n_compiled = runtime.get_num_compiled_functions()
    indptr_f = _upload(np.asarray(A.indptr, dtype=np.int32), ti.i32)
    indices_f = _upload(np.asarray(A.indices, dtype=np.int32), ti.i32, nnz_alloc)
    data_f = _upload(np.asarray(A.data, dtype=np.float64), ti.f64, nnz_alloc)
    out_data_f = ti.ndarray(ti.f64, shape=(nnz_alloc,))
    out_data_f.fill(0.0)
    s_indptr_f = _upload(np.asarray(S.indptr, dtype=np.int32), ti.i32)
    s_indices_f = _upload(np.asarray(S.indices, dtype=np.int32), ti.i32, s_nnz_alloc)

    if n > 0:
        _strength_filter_kernel(
            indptr_f, indices_f, data_f, s_indptr_f, s_indices_f, int(block_size), n, out_data_f
        )

    filt_data = out_data_f.to_numpy()[:nnz] if nnz > 0 else np.zeros(0)
    del indptr_f, indices_f, data_f, out_data_f, s_indptr_f, s_indices_f
    _collect_if_compiled(runtime, n_compiled)
    A_filt = NpCSR((filt_data, A.indices, A.indptr), shape=(n, n))
    A_filt.sort_indices()

    d = A_filt.diagonal()
    d_safe = np.where(np.abs(d) > 0.0, d, 1.0)
    dinv = 1.0 / d_safe
    abs_row_sum = csr_abs_row_sums(A_filt.indptr, A_filt.data, n, method="add_at")
    rho = float(np.max(np.abs(dinv) * abs_row_sum)) if n > 0 else 1.0
    if rho <= 0.0:
        rho = 1.0
    omega = omega_factor / rho

    T = as_npcsr(T)
    AT = spgemm_product(A_filt, T)
    # Drop exact cancellation zeros before forming P.
    AT.eliminate_zeros()
    AT.sort_indices()
    if AT.nnz:
        row_of_entry = np.repeat(np.arange(AT.shape[0]), np.diff(AT.indptr.astype(np.int64)))
        AT.data = AT.data * dinv[row_of_entry]  # numpy row-scale = Dinv @ AT
    P = T - omega * AT
    return P


def _smooth_coarse_prolongator(A, S, T, omega_factor: float, block_size: int) -> NpCSR:
    """``P = (I - omega D^-1 A) T`` on a coarse level, with a Lanczos ``lambda_max(D^-1 A)``.

    Coarse blocks couple translations and rotations, so the lumping in
    :func:`smooth_prolongator`, which keeps row sums only, would lose the rotation
    modes. An operator with a non-positive diagonal has no such estimate and takes
    the filtered path.
    """
    from .supernode_aggregation import _smoothed_prolongator, estimate_jacobi_lambda_max

    if np.any(A.diagonal() <= 0.0):
        return smooth_prolongator(A, S, T, omega_factor, block_size=block_size)
    return _smoothed_prolongator(A, T, omega_factor, estimate_jacobi_lambda_max(A)["value"])


@ti.data_oriented
class AMGLevel:
    """One hierarchy level: ``A_l`` with on-device SpMV, and host ``P_l``, ``R_l = P_l^T``.

    ``P_csr`` is ``None`` on the coarsest level; ``R_csr`` is the structural
    transpose, which keeps the Galerkin operator symmetric. The device CSR is
    uploaded on first use into the level's own SNode tree: a level whose SpMV is
    never called (a BSR fine level, a numeric refresh copied into an existing
    level) allocates nothing. :meth:`update_values` refreshes it in place and
    :meth:`release` destroys the tree. see lesson L20261105-zh4p
    """

    def __init__(self, A_csr, P_csr, dtype=ti.f64):
        A_csr = as_npcsr(A_csr)
        A_csr.sort_indices()
        self.dtype = dtype
        self.ndof = int(A_csr.shape[0])
        self.A_csr = A_csr
        self.nnz = int(A_csr.nnz)

        self.P_csr = as_npcsr(P_csr) if P_csr is not None else None
        # STRUCTURAL transpose: R_l = P_l^T (literal transpose, shared data).
        self.R_csr = self.P_csr.T if self.P_csr is not None else None

        self._dev = None  # (indptr, indices, data) fields once uploaded
        self._owned = None

    def ensure_device(self):
        """The device CSR ``(indptr, indices, data)``, uploaded on first use."""
        if self._dev is None:
            nnz_alloc = max(self.nnz, 1)
            owned = OwnedFields()
            indptr_f = owned.scalar(ti.i32, self.ndof + 1)
            indices_f = owned.scalar(ti.i32, nnz_alloc)
            data_f = owned.scalar(self.dtype, nnz_alloc)
            self._owned = owned.finalize()
            indptr_f.from_numpy(np.ascontiguousarray(self.A_csr.indptr, dtype=np.int32))
            if self.nnz > 0:
                indices_f.from_numpy(np.ascontiguousarray(self.A_csr.indices, dtype=np.int32))
                data_f.from_numpy(
                    np.ascontiguousarray(self.A_csr.data, dtype=_np_dtype(self.dtype))
                )
            self._dev = (indptr_f, indices_f, data_f)
        return self._dev

    @property
    def _indptr(self):
        return self.ensure_device()[0]

    @property
    def _indices(self):
        return self.ensure_device()[1]

    @property
    def _data(self):
        return self.ensure_device()[2]

    def same_pattern(self, A_csr) -> bool:
        """True iff ``A_csr`` (sorted) has this level's shape, ``indptr`` and ``indices``."""
        A = as_npcsr(A_csr)
        if A.indptr is self.A_csr.indptr and A.indices is self.A_csr.indices:
            # Shared pattern arrays (a fixed-pattern refresh): no O(nnz) compare.
            return tuple(A.shape) == tuple(self.A_csr.shape)
        return (
            tuple(A.shape) == tuple(self.A_csr.shape)
            and int(A.nnz) == self.nnz
            and np.array_equal(A.indptr, self.A_csr.indptr)
            and np.array_equal(A.indices, self.A_csr.indices)
        )

    def update_values(self, A_csr) -> None:
        """Adopt the numbers of ``A_csr`` (same sorted pattern) in place: host CSR and device data."""
        A = as_npcsr(A_csr)
        A.sort_indices()
        if not self.same_pattern(A):
            raise ValueError("AMGLevel.update_values needs the level's exact sparsity pattern.")
        self.A_csr = A
        if self._dev is not None and self.nnz > 0:
            self._dev[2].from_numpy(np.ascontiguousarray(A.data, dtype=_np_dtype(self.dtype)))

    def release(self) -> None:
        """Destroy the device CSR (idempotent); a later SpMV uploads it again."""
        if self._owned is not None:
            self._owned.release()
        self._owned = None
        self._dev = None

    @ti.kernel
    def _spmv(
        self,
        out: ti.template(),
        x: ti.template(),
        indptr: ti.template(),
        indices: ti.template(),
        data: ti.template(),
        ndof: ti.i32,
    ):
        """Race-free per-row-gather CSR SpMV ``out = A x``."""
        ti.loop_config(block_dim=256)
        for i in range(ndof):
            out[i] = csr_row_dot(indptr, indices, data, x, i, self.dtype)

    def matvec(self, out, x) -> None:
        """On-device mat-vec ``out = A_l x``."""
        self._spmv(out, x, self._indptr, self._indices, self._data, self.ndof)

    apply = matvec


def build_hierarchy(
    A1_csr,
    *,
    theta: float = 0.08,
    omega_factor: float = 4.0 / 3.0,
    max_coarse: int = 32,
    max_levels: int = 25,
    min_coarsening: float = 0.9,
    block_size: int = 1,
    near_nullspace: np.ndarray | None = None,
    coords: np.ndarray | None = None,
    dtype=ti.f64,
) -> list[AMGLevel]:
    """Build the smoothed-aggregation Galerkin hierarchy from the fine operator (not mutated).

    ``levels[0]`` is the fine level, the last has ``P_csr is None``. Scalar
    (``block_size == 1``, no near-null space): piecewise-constant tentative
    prolongator. Vector: aggregation by node on every level and a carried
    near-null space (rigid-body modes from ``coords`` unless given). A coarse node
    is one aggregate and holds one DOF per near-null-space mode, so the block size
    is ``block_size`` on the fine level and ``n_modes`` below it. Nodes without a
    strong neighbour get no coarse DOF.

    Coarsening that ends above ``max_coarse`` logs a warning with the level sizes
    and the reason.

    Args:
        max_levels: hard cap on the number of levels.
        min_coarsening: stop when a step keeps ``>= min_coarsening`` of the DOFs.
        near_nullspace: ``(ndof, n_modes)``. Given with ``block_size == 1``, the operator
            takes the vector path with one DOF per node on the fine level.
    """
    A = as_npcsr(A1_csr).copy()
    A.sort_indices()
    levels: list[AMGLevel] = []

    use_nullspace = block_size > 1 or near_nullspace is not None
    B = near_nullspace
    if use_nullspace and B is None:
        n0 = A.shape[0]
        if n0 % block_size != 0:
            raise ValueError(f"operator size {n0} is not a multiple of block_size {block_size}")
        B = rigid_body_modes(coords, n0 // block_size, block_size)

    cur_block = block_size
    stop_reason = None

    while True:
        n = A.shape[0]
        if n <= max_coarse or len(levels) >= max_levels - 1:
            if n > max_coarse:
                stop_reason = f"the level cap max_levels={max_levels} was reached"
            levels.append(AMGLevel(A, None, dtype=dtype))
            break

        if use_nullspace:
            S = block_strength_of_connection(A, cur_block, theta, dtype=dtype)
            # At least two nodes: an aggregate of one node does not coarsen.
            min_nodes = max(2, -(-B.shape[1] // cur_block))
            agg = _coarse_nodes(S, aggregate(S), min_nodes)
            T, B_coarse = tentative_prolongator_nullspace(agg, B, cur_block)
            n_coarse = T.shape[1]
        else:
            S = strength_of_connection(A, theta, dtype=dtype)
            agg = aggregate(S)
            T = tentative_prolongator(agg)
            B_coarse = None
            n_coarse = T.shape[1]

        if n_coarse >= int(min_coarsening * n) or n_coarse <= 1:
            stop_reason = (
                f"the next step would give {n_coarse} unknowns "
                f"(min_coarsening={min_coarsening}, theta={theta})"
            )
            levels.append(AMGLevel(A, None, dtype=dtype))
            break

        if use_nullspace and levels:
            P = _smooth_coarse_prolongator(A, S, T, omega_factor, cur_block)
        else:
            P = smooth_prolongator(A, S, T, omega_factor, block_size=cur_block)
        A_coarse = galerkin_rap(A, P, dtype=dtype)

        levels.append(AMGLevel(A, P, dtype=dtype))
        A = A_coarse
        if use_nullspace:
            B = B_coarse
            cur_block = B.shape[1]

    if stop_reason is not None:
        logger.warning(
            "build_hierarchy: coarsening stopped above max_coarse=%d at level sizes %s: %s.",
            max_coarse,
            " -> ".join(str(lvl.ndof) for lvl in levels),
            stop_reason,
        )
    return levels


def operator_complexity(levels: list[AMGLevel]) -> float:
    """``sum_l nnz(A_l) / nnz(A_1)``."""
    if not levels:
        return 0.0
    fine_nnz = levels[0].nnz
    if fine_nnz == 0:
        return 0.0
    return sum(lvl.nnz for lvl in levels) / fine_nnz
