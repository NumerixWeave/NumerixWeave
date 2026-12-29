"""Block-aware ("supernode") smoothed aggregation for vector elasticity operators.

Entry points: :func:`build_supernode_hierarchy`,
:func:`build_supernode_vcycle_preconditioner`, :func:`rigid_body_modes`.
Every level aggregates whole supernodes (fine: ``node = dof // 3``), so the
rigid-body near-null space coarsens; the Jacobi weight uses a Lanczos
``lambda_max(D^-1 A)``. Host setup (numpy + Taichi SpGEMM), no scipy.
"""

import logging

import numpy as np
import taichi as ti

from ..utils.csr_rowsums import csr_abs_row_sums
from ._csr import NpCSR, as_npcsr
from .smoothed_aggregation import AMGLevel, aggregate
from .spgemm import galerkin_rap, spgemm_product

logger = logging.getLogger(__name__)

__all__ = [
    "build_supernode_hierarchy",
    "build_supernode_vcycle_preconditioner",
    "estimate_jacobi_lambda_max",
    "restrict_modes",
    "rigid_body_modes",
    "supernode_strength_of_connection",
    "supernode_tentative_prolongator",
]

# Reference-builder defaults; the qualified CFP-1 K0 setting is theta = 0.12.
DEFAULT_THETA = 0.08
DEFAULT_MAX_COARSE = 500
DEFAULT_MAX_LEVELS = 10
DEFAULT_RHO_SAFETY = 1.01


def rigid_body_modes(coords, rotations=True):
    """Rigid-body modes ``u = a + omega x x``, node-major x dim, centred on the centroid.

    Pass all mesh nodes, then restrict with :func:`restrict_modes`.

    Returns:
        ``(3 * nnodes, 6)`` (or ``(3 * nnodes, 3)`` without rotations) float64.
    """
    xyz = np.asarray(coords, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError(f"coords must have shape (nnodes, 3); got {xyz.shape}")
    nn = xyz.shape[0]
    xc = xyz - xyz.mean(axis=0)
    cols = []
    for c in range(3):
        mode = np.zeros((nn, 3))
        mode[:, c] = 1.0
        cols.append(mode.reshape(-1))
    if rotations:
        x, y, z = xc[:, 0], xc[:, 1], xc[:, 2]
        zero = np.zeros(nn)
        for mode in (
            np.stack([zero, -z, y], axis=1),  # omega = e_x
            np.stack([z, zero, -x], axis=1),  # omega = e_y
            np.stack([-y, x, zero], axis=1),  # omega = e_z
        ):
            cols.append(mode.reshape(-1))
    return np.stack(cols, axis=1)


def restrict_modes(B_full, free=None, *, constrained=None):
    """Apply a Dirichlet condition to a near-null space (input not modified).

    ``free`` (free-DOF indices) zeroes clamped rows and keeps only free rows,
    for a free-DOF operator block. ``constrained`` (mask or indices) zeroes
    those rows and keeps the size, for lifted conditions. Pass exactly one.
    """
    if (free is None) == (constrained is None):
        raise ValueError("pass exactly one of free= or constrained=")
    B = np.array(B_full, dtype=np.float64, copy=True)
    if B.ndim != 2:
        raise ValueError(f"near-null space must be a 2-D (ndof, n_modes) array; got {B.shape}")
    ndof = B.shape[0]
    if free is not None:
        free = np.asarray(free, dtype=np.int64)
        clamped = np.ones(ndof, dtype=bool)
        clamped[free] = False
        B[clamped] = 0.0
        return B[free]
    constrained = np.asarray(constrained)
    if constrained.dtype == bool:
        if constrained.shape != (ndof,):
            raise ValueError(f"constrained mask must have shape ({ndof},)")
        B[constrained] = 0.0
    else:
        B[constrained.astype(np.int64)] = 0.0
    return B


def _row_of_entry(A):
    return np.repeat(np.arange(A.shape[0], dtype=np.int64), np.diff(A.indptr.astype(np.int64)))


def supernode_strength_of_connection(A, node_of_dof, theta, n_nodes=None):
    """Symmetrised strong-connection graph (``NpCSR``, no diagonal) between DOF blocks.

    ``I ~ J`` iff ``||A[I, J]||_F >= theta sqrt(||A[I, I]||_F ||A[J, J]||_F)`` and the
    block is not all stored zeros.
    """
    A = as_npcsr(A)
    node_of_dof = np.asarray(node_of_dof, dtype=np.int64)
    if node_of_dof.shape != (A.shape[0],):
        raise ValueError("node_of_dof must have one entry per DOF")
    if n_nodes is None:
        n_nodes = int(node_of_dof.max()) + 1
    rows = _row_of_entry(A)
    # Block Frobenius norm: sum A.^2 over blocks (COO duplicates summed), then sqrt.
    Ablk = NpCSR(
        (A.data * A.data, (node_of_dof[rows], node_of_dof[A.indices.astype(np.int64)])),
        shape=(n_nodes, n_nodes),
    )
    Ablk.data = np.sqrt(Ablk.data)
    d = Ablk.diagonal()
    br = _row_of_entry(Ablk)
    bc = Ablk.indices.astype(np.int64)
    keep = (br != bc) & (Ablk.data > 0.0) & (Ablk.data >= theta * np.sqrt(d[br] * d[bc]))
    S = NpCSR((np.ones(int(keep.sum())), (br[keep], bc[keep])), shape=(n_nodes, n_nodes))
    return (S + S.T) > 0


def supernode_tentative_prolongator(agg, B, node_of_dof, rank_tol=1e-10):
    """Tentative prolongator from a rank-truncated thin QR of ``B`` per aggregate.

    Returns:
        ``(T, B_c, coarse_node)``: ``T`` ``(ndof, n_coarse)`` ``NpCSR``, ``B_c``
        ``(n_coarse, n_modes)``, ``coarse_node[k]`` the aggregate of coarse DOF ``k``.
    """
    agg = np.asarray(agg, dtype=np.int64)
    B = np.asarray(B, dtype=np.float64)
    node_of_dof = np.asarray(node_of_dof, dtype=np.int64)
    dof_agg = agg[node_of_dof]
    n_agg = int(agg.max()) + 1
    order = np.argsort(dof_agg, kind="stable")
    bounds = np.searchsorted(dof_agg[order], np.arange(n_agg + 1))
    rows, cols, vals, Bc, coarse_node = [], [], [], [], []
    offset = 0
    for a in range(n_agg):
        dofs = order[bounds[a] : bounds[a + 1]]
        if dofs.size == 0:
            continue
        Q, R = np.linalg.qr(B[dofs])
        diag = np.abs(np.diag(R))
        rank = int(np.sum(diag > rank_tol * max(diag.max(), 1e-300)))
        Q, R = Q[:, :rank], R[:rank]
        rr, cc = np.nonzero(Q)
        rows.append(dofs[rr])
        cols.append(offset + cc)
        vals.append(Q[rr, cc])
        Bc.append(R)
        coarse_node.extend([a] * rank)
        offset += rank
    T = NpCSR(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(B.shape[0], offset),
    )
    return T, np.vstack(Bc), np.asarray(coarse_node, dtype=np.int64)


def _jacobi_gershgorin(A, dinv):
    abs_row_sum = csr_abs_row_sums(A.indptr, A.data, A.shape[0], method="bincount")
    return float(np.max(abs_row_sum * np.abs(dinv)))


def estimate_jacobi_lambda_max(
    A,
    *,
    method="lanczos",
    safety=DEFAULT_RHO_SAFETY,
    tol=1e-4,
    max_steps=120,
    seed=20261006,
):
    """Upper estimate of ``lambda_max(D^-1 A)`` for an SPD sparse ``A`` (setup only).

    ``"gershgorin"`` returns ``max_i sum_j |a_ij| / a_ii``. ``"lanczos"`` returns
    ``min(gershgorin, safety (theta + r))`` with ``theta`` the top Ritz value of
    ``D^-1/2 A D^-1/2`` and ``r`` its residual bound.

    Returns:
        dict with ``value`` (the estimate to use), ``method``, ``ritz``,
        ``residual``, ``steps``, ``safety``, ``gershgorin``.
    """
    A = as_npcsr(A)
    n = A.shape[0]
    d = A.diagonal()
    if np.any(d <= 0.0):
        raise ValueError("estimate_jacobi_lambda_max needs a positive diagonal (SPD operator)")
    dinv = 1.0 / d
    gersh = _jacobi_gershgorin(A, dinv)
    if method == "gershgorin":
        return {
            "value": gersh,
            "method": "gershgorin",
            "ritz": None,
            "residual": None,
            "steps": 0,
            "safety": 1.0,
            "gershgorin": gersh,
        }
    if method != "lanczos":
        raise ValueError(f"method must be 'lanczos' or 'gershgorin'; got {method!r}")
    if not (np.isfinite(safety) and safety >= 1.0):
        raise ValueError("safety must be a finite factor >= 1")
    s = np.sqrt(dinv)
    rows = _row_of_entry(A)
    cols = A.indices.astype(np.int64)
    scaled = A.data * s[rows] * s[cols]
    starts = A.indptr[:-1].astype(np.int64)
    # Every SPD row stores its diagonal, so reduceat over row starts is the CSR product.
    if A.nnz == 0 or np.any(np.diff(A.indptr) == 0):
        raise ValueError("estimate_jacobi_lambda_max needs a stored entry in every row")

    def matvec(v):
        return np.add.reduceat(scaled * v[cols], starts)

    steps = int(min(max_steps, n))
    Q = np.zeros((n, steps + 1))
    q = np.random.default_rng(seed).standard_normal(n)
    Q[:, 0] = q / np.linalg.norm(q)
    alpha, beta = [], []
    theta, resid = 0.0, np.inf
    for j in range(steps):
        w = matvec(Q[:, j])
        alpha.append(float(Q[:, j] @ w))
        w -= Q[:, : j + 1] @ (Q[:, : j + 1].T @ w)
        w -= Q[:, : j + 1] @ (Q[:, : j + 1].T @ w)
        b = float(np.linalg.norm(w))
        k = len(alpha)
        Tk = np.diag(alpha) + np.diag(beta, 1) + np.diag(beta, -1)
        vals, vecs = np.linalg.eigh(Tk)
        theta = float(vals[-1])
        resid = b * abs(float(vecs[-1, -1]))
        if resid <= tol * abs(theta) or b == 0.0 or k == steps:
            break
        beta.append(b)
        Q[:, j + 1] = w / b
    value = min(gersh, safety * (theta + resid))
    if resid > tol * abs(theta):
        logger.warning(
            "estimate_jacobi_lambda_max: Lanczos residual %.3e after %d steps exceeds "
            "tol*theta; the estimate is clamped by Gershgorin (%.6g)",
            resid,
            len(alpha),
            gersh,
        )
    return {
        "value": float(value),
        "method": "lanczos",
        "ritz": theta,
        "residual": float(resid),
        "steps": len(alpha),
        "safety": float(safety),
        "gershgorin": gersh,
    }


def _smoothed_prolongator(A, T, omega_factor, rho):
    """``P = T - (omega_factor / rho) D^-1 (A T)``, unfiltered."""
    dinv = 1.0 / A.diagonal()
    AT = spgemm_product(A, T)
    AT.eliminate_zeros()
    if AT.nnz:
        AT.data = AT.data * dinv[_row_of_entry(AT)]
    P = T - (omega_factor / rho) * AT
    P.sort_indices()
    P.eliminate_zeros()
    return P


def build_supernode_hierarchy(
    A,
    near_nullspace,
    node_of_dof=None,
    *,
    block_size=3,
    theta=DEFAULT_THETA,
    omega_factor=4.0 / 3.0,
    max_coarse=DEFAULT_MAX_COARSE,
    max_levels=DEFAULT_MAX_LEVELS,
    min_coarsening=0.9,
    rho="lanczos",
    rho_safety=DEFAULT_RHO_SAFETY,
    rank_tol=1e-10,
    dtype=ti.f64,
    return_info=False,
):
    """Smoothed aggregation that keeps a block structure on every level.

    Stops at ``<= max_coarse`` DOF, ``max_levels`` levels, or when a step keeps
    ``>= min_coarsening`` of the DOF.

    Args:
        A: fine SPD operator, not mutated; for a clamped problem pass the free
            block and a near-null space from :func:`restrict_modes`.
        near_nullspace: ``(ndof, n_modes)``.
        node_of_dof: fine supernode per DOF; default ``dof // block_size``.
        rho: ``"lanczos"`` or ``"gershgorin"`` estimate in ``omega``.

    Returns:
        ``list[AMGLevel]`` (coarsest has ``P_csr is None``), or ``(levels, info)``.
    """
    A = as_npcsr(A).copy()
    A.sort_indices()
    n0 = A.shape[0]
    B = np.asarray(near_nullspace, dtype=np.float64)
    if B.ndim != 2 or B.shape[0] != n0:
        raise ValueError(f"near_nullspace must have shape ({n0}, n_modes); got {B.shape}")
    if node_of_dof is None:
        if n0 % block_size:
            raise ValueError(f"operator size {n0} is not a multiple of block_size {block_size}")
        node_of_dof = np.arange(n0, dtype=np.int64) // block_size
    node_of_dof = np.asarray(node_of_dof, dtype=np.int64)
    if node_of_dof.shape != (n0,):
        raise ValueError("node_of_dof must have one entry per DOF")
    if rho not in ("lanczos", "gershgorin"):
        raise ValueError(f"rho must be 'lanczos' or 'gershgorin'; got {rho!r}")

    levels, info = [], []
    while True:
        n = A.shape[0]
        if n <= max_coarse or len(levels) >= max_levels - 1:
            levels.append(AMGLevel(A, None, dtype=dtype))
            break
        n_nodes = int(node_of_dof.max()) + 1
        S = supernode_strength_of_connection(A, node_of_dof, theta, n_nodes=n_nodes)
        agg = aggregate(S)
        T, Bc, coarse_node = supernode_tentative_prolongator(agg, B, node_of_dof, rank_tol)
        if T.shape[1] >= min_coarsening * n or T.shape[1] <= 1:
            levels.append(AMGLevel(A, None, dtype=dtype))
            break
        estimate = estimate_jacobi_lambda_max(A, method=rho, safety=rho_safety)
        P = _smoothed_prolongator(A, T, omega_factor, estimate["value"])
        Ac = galerkin_rap(A, P, dtype=dtype)
        # This hierarchy has no numeric refresh, so a fixed coarse pattern buys nothing;
        # dropping cancelled entries keeps its levels and complexity as small as possible.
        Ac.eliminate_zeros()
        levels.append(AMGLevel(A, P, dtype=dtype))
        info.append(
            {
                "ndof": int(n),
                "supernodes": n_nodes,
                "aggregates": int(agg.max()) + 1,
                "coarse_ndof": int(T.shape[1]),
                "rho": estimate,
                "omega": float(omega_factor / estimate["value"]),
                "P_nnz": int(P.nnz),
            }
        )
        A, B, node_of_dof = Ac, Bc, coarse_node
    return (levels, info) if return_info else levels


def build_supernode_vcycle_preconditioner(
    A,
    near_nullspace,
    node_of_dof=None,
    *,
    block_size=3,
    theta=DEFAULT_THETA,
    omega_factor=4.0 / 3.0,
    max_coarse=DEFAULT_MAX_COARSE,
    max_levels=DEFAULT_MAX_LEVELS,
    rho="lanczos",
    rho_safety=DEFAULT_RHO_SAFETY,
    smoother_degree=3,
    num_pre=1,
    num_post=1,
    layout=None,
    dtype=ti.f64,
):
    """Symmetric Chebyshev-Jacobi V-cycle on a :func:`build_supernode_hierarchy` hierarchy.

    Declares the fixed SPD contract, so
    :func:`tisolvers.eigen.preconditioners.qualify_spd_action` admits it.
    """
    from .multigrid_vcycle import (
        MultigridVCyclePreconditioner,
        default_chebyshev_smoother_factory,
    )

    levels = build_supernode_hierarchy(
        A,
        near_nullspace,
        node_of_dof,
        block_size=block_size,
        theta=theta,
        omega_factor=omega_factor,
        max_coarse=max_coarse,
        max_levels=max_levels,
        rho=rho,
        rho_safety=rho_safety,
        dtype=dtype,
    )
    return MultigridVCyclePreconditioner(
        levels,
        default_chebyshev_smoother_factory(smoother_degree),
        num_pre=num_pre,
        num_post=num_post,
        layout=layout,
        dtype=dtype,
    )
