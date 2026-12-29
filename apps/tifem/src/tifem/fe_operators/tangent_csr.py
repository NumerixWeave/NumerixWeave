"""Host-side assembly of the global mechanical tangent (scipy CSR / ``dim x dim`` BSR) from ``Sim.Ktangent``.

Entry points: :func:`assemble_global_tangent_csr`, :func:`assemble_global_tangent_bsr`,
:func:`apply_dirichlet_identity_rows`, :func:`effective_rhs`. DOFs are node-major
(``n * dim + c``, matching ``Displacement.to_numpy().ravel()``); element blocks are
scattered in ``O(nnz)`` (INV-IMP-4: assembly belongs to the app). Single element type only.
"""

from __future__ import annotations

import logging

import numpy as np
import scipy.sparse as sp

logger = logging.getLogger(__name__)

__all__ = [
    "MixedElementAssemblyError",
    "apply_dirichlet_identity_blocks_bsr",
    "apply_dirichlet_identity_rows",
    "assemble_global_tangent_bsr",
    "assemble_global_tangent_csr",
    "effective_rhs",
]


class MixedElementAssemblyError(NotImplementedError):
    """Raised for a mesh whose domains span more than one vertex count (e.g. HEX8 + Tet10)."""


def _domain_breakdown(domain_manager) -> list[tuple[int, int, int, int]]:
    """Return ``[(did, etype, nverts, nelem), ...]`` for every domain."""
    out = []
    for d in domain_manager.domains:
        nverts = int(domain_manager.nverts_per_type[d.etype])
        out.append((int(d.did), int(d.etype), nverts, int(d.nelem)))
    return out


def assemble_global_tangent_csr(
    ktangent: np.ndarray,
    domain_manager,
    nnodes: int,
    dim: int,
    *,
    dirichlet_mask: np.ndarray | None = None,
    interface: tuple[np.ndarray, np.ndarray] | list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> sp.csr_matrix:
    """Assemble the global mechanical tangent as a scipy CSR over ``nnodes * dim`` DOFs.

    Args:
        ktangent: ``(NELM, nverts*dim, nverts*dim)`` element tangents in orig
            (global-offset) element order, i.e. plain ``Sim.Ktangent.to_numpy()``;
            permuted internally into domain order.
        domain_manager: a built ``DomainManager`` (``build_domains()`` called).
        dirichlet_mask: optional ``(nnodes, dim)`` or flat mask, 1 = constrained;
            constrained DOFs become identity rows and columns.
        interface: optional ``(blocks, connectivity)`` of interface elements outside the
            domains, ``(n_elem, nloc*dim, nloc*dim)`` and ``(n_elem, nloc)``, added to the
            bulk; or a list of such pairs (cohesive elements, one-node roller blocks), each
            with its own ``nloc``.

    The pattern is the element stencil on the free DOFs plus the identity rows of the
    constrained ones, with zero entries stored, so it does not depend on the values.

    Raises:
        MixedElementAssemblyError: the mesh mixes vertex counts.
    """
    ndof = int(nnodes) * int(dim)

    nverts_seen = {int(domain_manager.nverts_per_type[d.etype]) for d in domain_manager.domains}
    if len(nverts_seen) > 1:
        breakdown = _domain_breakdown(domain_manager)
        logger.error(
            "assemble_global_tangent_csr: mixed-element mesh is not supported "
            "by the validated single-type CSR path. Per-domain breakdown "
            "(did, etype, nverts, nelem): %s",
            breakdown,
        )
        raise MixedElementAssemblyError(
            "Global tangent CSR assembly is validated only for a single "
            f"element type; got {len(nverts_seen)} distinct vertex counts "
            f"{sorted(nverts_seen)} across domains {breakdown}. Mixed-element "
            "assembly needs per-domain element stiffness of differing block "
            "sizes scattered together, which is not implemented."
        )

    if ktangent.ndim != 3 or ktangent.shape[1] != ktangent.shape[2]:
        raise ValueError(
            f"ktangent must have shape (NELM, nverts*dim, nverts*dim); got {ktangent.shape}."
        )

    ktangent = domain_manager.permute_element_array(np.asarray(ktangent))

    logger.info(
        "assemble_global_tangent_csr: nnodes=%d dim=%d ndof=%d; domains "
        "(did, etype, nverts, nelem)=%s",
        nnodes,
        dim,
        ndof,
        _domain_breakdown(domain_manager),
    )

    # Local DOF (a, c) of element node n_a maps to global DOF n_a*dim + c.
    rows_chunks: list[np.ndarray] = []
    cols_chunks: list[np.ndarray] = []
    data_chunks: list[np.ndarray] = []

    for d in domain_manager.domains:
        if d.nelem == 0:
            continue
        conn = domain_manager.get_domain_conn(d.did)
        nelem, nverts = conn.shape
        nd = nverts * dim

        blocks = np.asarray(ktangent[d.start : d.end], dtype=np.float64)
        if blocks.shape != (nelem, nd, nd):
            raise ValueError(
                f"Domain {d.did}: ktangent slice has shape {blocks.shape}, "
                f"expected ({nelem}, {nd}, {nd}) for nverts={nverts}, dim={dim}."
            )

        ri, ci = _block_dofs(conn, dim)
        rows_chunks.append(ri)
        cols_chunks.append(ci)
        data_chunks.append(blocks.reshape(-1))

    parts = [] if interface is None else interface if isinstance(interface, list) else [interface]
    for part in parts:
        blocks = np.asarray(part[0], dtype=np.float64)
        conn = np.asarray(part[1])
        nd = conn.shape[1] * dim
        if blocks.shape != (conn.shape[0], nd, nd):
            raise ValueError(
                f"interface blocks have shape {blocks.shape}, expected "
                f"({conn.shape[0]}, {nd}, {nd}) for connectivity {conn.shape}, dim={dim}."
            )
        ri, ci = _block_dofs(conn, dim)
        rows_chunks.append(ri)
        cols_chunks.append(ci)
        data_chunks.append(blocks.reshape(-1))

    if rows_chunks:
        rows = np.concatenate(rows_chunks)
        cols = np.concatenate(cols_chunks)
        data = np.concatenate(data_chunks)
    else:
        rows = np.empty(0, dtype=np.int64)
        cols = np.empty(0, dtype=np.int64)
        data = np.empty(0, dtype=np.float64)

    if dirichlet_mask is not None:
        # Constrained on the triplets, not with apply_dirichlet_identity_rows, which drops
        # zero entries and so would make the pattern depend on the values.
        flat = _flatten_mask(dirichlet_mask, dim)
        if flat.shape[0] != ndof:
            raise ValueError(f"dirichlet_mask has {flat.shape[0]} DOFs but A is {ndof}x{ndof}.")
        from tisolvers.linear import constrain_coo

        rows, cols, data = constrain_coo(rows, cols, data, flat)

    # COO sum over duplicate (row, col) pairs is the assembly accumulate; zeros stay stored.
    A = sp.coo_matrix((data, (rows, cols)), shape=(ndof, ndof)).tocsr()
    A.sum_duplicates()

    return A


def _block_dofs(conn: np.ndarray, dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Flat global ``(rows, cols)`` of the element blocks of ``conn``, in block-entry order."""
    nelem, nverts = conn.shape
    nd = nverts * dim
    lv = np.arange(nd)
    gdof = conn[:, lv // dim] * dim + (lv % dim)[None, :]
    rows = np.broadcast_to(gdof[:, :, None], (nelem, nd, nd))
    cols = np.broadcast_to(gdof[:, None, :], (nelem, nd, nd))
    return rows.reshape(-1), cols.reshape(-1)


def assemble_global_tangent_bsr(
    ktangent: np.ndarray,
    domain_manager,
    nnodes: int,
    dim: int,
    *,
    dirichlet_mask: np.ndarray | None = None,
) -> sp.bsr_matrix:
    """Assemble the global mechanical tangent as a ``(dim, dim)``-blocksize BSR.

    Same scatter and arguments as :func:`assemble_global_tangent_csr` (numerically
    identical); block ``(I, J)`` holds ``A[I*dim + a, J*dim + b]``. Dirichlet DOFs are
    lifted by :func:`apply_dirichlet_identity_blocks_bsr`.
    """
    ndof = int(nnodes) * int(dim)

    nverts_seen = {int(domain_manager.nverts_per_type[d.etype]) for d in domain_manager.domains}
    if len(nverts_seen) > 1:
        breakdown = _domain_breakdown(domain_manager)
        logger.error(
            "assemble_global_tangent_bsr: mixed-element mesh is not supported "
            "by the validated single-type BSR path. Per-domain breakdown "
            "(did, etype, nverts, nelem): %s",
            breakdown,
        )
        raise MixedElementAssemblyError(
            "Global tangent BSR assembly is validated only for a single "
            f"element type; got {len(nverts_seen)} distinct vertex counts "
            f"{sorted(nverts_seen)} across domains {breakdown}. Mixed-element "
            "assembly needs per-domain element stiffness of differing block "
            "sizes scattered together, which is not implemented."
        )

    if ktangent.ndim != 3 or ktangent.shape[1] != ktangent.shape[2]:
        raise ValueError(
            f"ktangent must have shape (NELM, nverts*dim, nverts*dim); got {ktangent.shape}."
        )

    ktangent = domain_manager.permute_element_array(np.asarray(ktangent))

    logger.info(
        "assemble_global_tangent_bsr: nnodes=%d dim=%d ndof=%d (block_size=%d); "
        "domains (did, etype, nverts, nelem)=%s",
        nnodes,
        dim,
        ndof,
        dim,
        _domain_breakdown(domain_manager),
    )

    brow_chunks: list[np.ndarray] = []
    bcol_chunks: list[np.ndarray] = []
    bdat_chunks: list[np.ndarray] = []

    for d in domain_manager.domains:
        if d.nelem == 0:
            continue
        conn = domain_manager.get_domain_conn(d.did)
        nelem, nverts = conn.shape
        nd = nverts * dim

        blocks = np.asarray(ktangent[d.start : d.end], dtype=np.float64)
        if blocks.shape != (nelem, nd, nd):
            raise ValueError(
                f"Domain {d.did}: ktangent slice has shape {blocks.shape}, "
                f"expected ({nelem}, {nd}, {nd}) for nverts={nverts}, dim={dim}."
            )

        # (nelem, nd, nd) -> (nelem, nverts_a, nverts_b, dim, dim) nodal sub-blocks.
        sub = blocks.reshape(nelem, nverts, dim, nverts, dim)
        sub = np.ascontiguousarray(sub.transpose(0, 1, 3, 2, 4))
        brow = np.broadcast_to(conn[:, :, None], (nelem, nverts, nverts))
        bcol = np.broadcast_to(conn[:, None, :], (nelem, nverts, nverts))

        brow_chunks.append(brow.reshape(-1))
        bcol_chunks.append(bcol.reshape(-1))
        bdat_chunks.append(sub.reshape(-1, dim, dim))

    if brow_chunks:
        brows = np.concatenate(brow_chunks).astype(np.int64)
        bcols = np.concatenate(bcol_chunks).astype(np.int64)
        bdata = np.concatenate(bdat_chunks)
    else:
        brows = np.empty(0, dtype=np.int64)
        bcols = np.empty(0, dtype=np.int64)
        bdata = np.empty((0, dim, dim), dtype=np.float64)

    block_indptr, block_indices, block_data = _accumulate_nodal_blocks(
        brows, bcols, bdata, int(nnodes), int(dim)
    )

    # This scipy's bsr_matrix has no COO-with-blocks constructor, so build the canonical triple.
    A = sp.bsr_matrix(
        (block_data, block_indices, block_indptr),
        shape=(ndof, ndof),
    )

    if dirichlet_mask is not None:
        A = apply_dirichlet_identity_blocks_bsr(A, dirichlet_mask, dim)

    return A


def _accumulate_nodal_blocks(
    brows: np.ndarray,
    bcols: np.ndarray,
    bdata: np.ndarray,
    nnodes: int,
    dim: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sum duplicate ``(brow, bcol)`` blocks and return the ``(indptr, indices, data)`` BSR triple."""
    if brows.size == 0:
        return (
            np.zeros(nnodes + 1, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty((0, dim, dim), dtype=np.float64),
        )

    # Block-row-major linear key, so a stable sort yields CSR-of-blocks order.
    key = brows * np.int64(nnodes) + bcols
    order = np.argsort(key, kind="stable")
    key_s = key[order]
    data_s = bdata[order]

    uniq_key, starts = np.unique(key_s, return_index=True)
    block_data = np.add.reduceat(data_s, starts, axis=0)
    block_data = np.ascontiguousarray(block_data, dtype=np.float64)

    u_brow = (uniq_key // np.int64(nnodes)).astype(np.int64)
    u_bcol = (uniq_key % np.int64(nnodes)).astype(np.int32)

    counts = np.bincount(u_brow, minlength=nnodes)
    block_indptr = np.zeros(nnodes + 1, dtype=np.int32)
    np.cumsum(counts, out=block_indptr[1:])
    block_indices = np.ascontiguousarray(u_bcol, dtype=np.int32)
    return block_indptr, block_indices, block_data


def apply_dirichlet_identity_blocks_bsr(
    A: sp.spmatrix, dirichlet_mask: np.ndarray, dim: int
) -> sp.bsr_matrix:
    """Per-scalar-DOF Dirichlet identity lifting on a BSR copy of ``A``.

    Constrained rows and columns are zeroed and their diagonal set to 1 (SPD kept on
    the free DOFs); a partially constrained node keeps its free couplings. The input
    is not mutated.
    """
    flat = _flatten_mask(dirichlet_mask, dim)
    n = A.shape[0]
    if flat.shape[0] != n:
        raise ValueError(f"dirichlet_mask has {flat.shape[0]} DOFs but A is {n}x{n}.")

    if not np.any(flat):
        return A.tobsr(blocksize=(dim, dim))

    # Lift on CSR (as apply_dirichlet_identity_rows), then re-pack to BSR.
    keep = (~flat).astype(np.float64)
    D_keep = sp.diags(keep, 0, format="csr")
    Acsr = A.tocsr()
    A_free = D_keep @ Acsr @ D_keep
    ident = sp.diags(flat.astype(np.float64), 0, format="csr")
    out_csr = (A_free + ident).tocsr()
    out_csr.sum_duplicates()
    out_csr.eliminate_zeros()
    out = out_csr.tobsr(blocksize=(dim, dim))
    out.sort_indices()
    return out


def _flatten_mask(dirichlet_mask: np.ndarray, dim: int) -> np.ndarray:
    """Flatten a ``(nnodes, dim)`` or ``(nnodes*dim,)`` mask to a node-major bool vector (1 = constrained)."""
    m = np.asarray(dirichlet_mask)
    if m.ndim == 2:
        if m.shape[1] != dim:
            raise ValueError(f"dirichlet_mask 2D shape {m.shape} incompatible with dim={dim}.")
        m = m.reshape(-1)
    elif m.ndim != 1:
        raise ValueError(f"dirichlet_mask must be (nnodes, dim) or (nnodes*dim,); got {m.shape}.")
    return m.astype(bool)


def apply_dirichlet_identity_rows(
    A: sp.spmatrix, dirichlet_mask: np.ndarray, dim: int
) -> sp.csr_matrix:
    """Copy of ``A`` with constrained DOF rows and columns zeroed and unit diagonal.

    Zeroing the columns keeps SPD on the free DOFs and matches :func:`effective_rhs`.
    """
    flat = _flatten_mask(dirichlet_mask, dim)
    n = A.shape[0]
    if flat.shape[0] != n:
        raise ValueError(f"dirichlet_mask has {flat.shape[0]} DOFs but A is {n}x{n}.")

    constrained = np.flatnonzero(flat)
    if constrained.size == 0:
        return A.tocsr(copy=True)

    keep = (~flat).astype(np.float64)
    D_keep = sp.diags(keep, 0, format="csr")

    Acsr = A.tocsr()
    A_free = D_keep @ Acsr @ D_keep
    ident = sp.diags(flat.astype(np.float64), 0, format="csr")
    out = (A_free + ident).tocsr()
    out.sum_duplicates()
    out.eliminate_zeros()
    return out


def effective_rhs(
    A_unconstrained: sp.spmatrix,
    b: np.ndarray,
    dirichlet_mask: np.ndarray,
    u_bc: np.ndarray,
    dim: int,
) -> np.ndarray:
    """Lifted RHS for the identity-row system: ``b - A u_bc`` on free rows, ``u_bc`` on constrained rows.

    ``A_unconstrained`` must not yet carry identity rows; inputs are not mutated.
    """
    flat = _flatten_mask(dirichlet_mask, dim)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    u_bc = np.asarray(u_bc, dtype=np.float64).reshape(-1)
    n = A_unconstrained.shape[0]
    if not (b.shape[0] == u_bc.shape[0] == flat.shape[0] == n):
        raise ValueError(
            "effective_rhs: shape mismatch among A "
            f"({n}), b ({b.shape[0]}), u_bc ({u_bc.shape[0]}), "
            f"mask ({flat.shape[0]})."
        )

    u_bc_con = np.where(flat, u_bc, 0.0)
    b_eff = b - A_unconstrained.tocsr() @ u_bc_con
    b_eff[flat] = u_bc[flat]
    return b_eff
