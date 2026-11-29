"""Global tangent assembly from element blocks: scipy CSR and dim x dim BSR.

The CSR matvec equals the matrix-free operator, is symmetric/SPD with the connectivity
stencil, lifts Dirichlet rows (full and partial nodes), refuses mixed-element domains, and
the independent BSR scatter equals the CSR emit.
"""

from __future__ import annotations

import gc
import logging

import numpy as np
import pytest
import scipy.sparse as sp
import taichi as ti

from tifem.bc_loads.constraints import DirichletNodesVector
from tifem.FE_integrators.FE_integrator_Disp_Elastic import MechanicalIntegrator
from tifem.fe_operators.tangent_csr import (
    MixedElementAssemblyError,
    apply_dirichlet_identity_rows,
    assemble_global_tangent_csr,
    effective_rhs,
)
from tifem.Mesh.DomainManager import DomainManager


# ---------------------------------------------------------------------------
# Minimal Sim providing exactly what MechanicalIntegrator.Mat_Vec_Ku reads:
# ICON, Ktangent, dim, NELM, nverts, default_fp. (Mat_Vec_Ku is purely a
# Ktangent + ICON scatter; it needs no element/Constit machinery.)
# ---------------------------------------------------------------------------
class _MatvecSim:
    def __init__(self, conn: np.ndarray, nnodes: int, dim: int):
        self.dim = dim
        self.default_fp = ti.f64
        self.NELM, self.nverts = conn.shape
        self.Nnodes = nnodes
        nd = self.nverts * dim
        self.element = None  # unused by Mat_Vec_Ku
        self.ICON = ti.field(ti.i32, shape=(self.NELM, self.nverts))
        self.ICON.from_numpy(conn.astype(np.int32))
        self.Ktangent = ti.field(ti.f64, shape=(self.NELM, nd, nd))

    def set_ktangent(self, blocks: np.ndarray):
        self.Ktangent.from_numpy(np.ascontiguousarray(blocks, dtype=np.float64))


def _spd_block(nd: int, rng: np.random.Generator, scale: float = 1.0) -> np.ndarray:
    """A symmetric positive-definite ``(nd, nd)`` block (M^T M + a*I)."""
    M = rng.standard_normal((nd, nd))
    return scale * (M.T @ M + nd * np.eye(nd))


def _two_hex8_mesh():
    """Two HEX8 elements sharing a 4-node face. Returns (conn, nnodes, dim).

    Node layout: elem0 nodes 0..7, elem1 reuses 4 of them so global K couples
    them (a non-trivial stencil, not block-diagonal).
    """
    dim = 3
    conn = np.array(
        [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [4, 5, 6, 7, 8, 9, 10, 11],
        ],
        dtype=np.int32,
    )
    nnodes = 12
    return conn, nnodes, dim


def _single_hex8_dm(conn, nnodes):
    """Build a single-domain (single element type, no permutation) DomainManager."""
    nelm, _nverts = conn.shape
    etype_id = np.zeros(nelm, dtype=np.int32)
    mat_id = np.zeros(nelm, dtype=np.int32)
    phys_id = np.zeros(nelm, dtype=np.int32)
    dm = DomainManager(
        conn_per_type={0: conn.astype(np.int32)},
        etype_id=etype_id,
        mat_id=mat_id,
        phys_id=phys_id,
        centroids=None,
        enable_permutation=False,  # perm == orig: Ktangent/ICON/conn aligned
        enable_morton_sort=False,
        min_domain_size=1,
        nnodes=nnodes,
    )
    dm.build_domains()
    # Sanity: identity permutation so the Sim element index == permuted index.
    assert np.array_equal(dm.perm2orig, np.arange(nelm))
    return dm


def _single_etype_multimat_dm(conn, nnodes, mat_id):
    """Single element type, multiple materials, with permutation ENABLED.

    Distinct (etype, mat) keys over a single nverts produce ≥2 domains and a
    NON-identity ``perm2orig`` (the production default ``enable_permutation=True``
    path). The mixed-nverts guard does NOT fire here (uniform nverts), so the
    assembler must align the orig-ordered ``ktangent`` against the permuted
    ``get_domain_conn`` itself.
    """
    nelm, _nverts = conn.shape
    etype_id = np.zeros(nelm, dtype=np.int32)  # one element type
    phys_id = np.zeros(nelm, dtype=np.int32)
    dm = DomainManager(
        conn_per_type={0: conn.astype(np.int32)},
        etype_id=etype_id,
        mat_id=np.asarray(mat_id, dtype=np.int32),
        phys_id=phys_id,
        centroids=None,
        enable_permutation=True,  # production default → non-identity perm
        enable_morton_sort=False,
        min_domain_size=1,
        nnodes=nnodes,
    )
    dm.build_domains()
    return dm


def _reference_blocks(conn, dim, rng):
    """A symmetric Ktangent for each element (the live integrator scatters these)."""
    nelm, nverts = conn.shape
    nd = nverts * dim
    return np.stack([_spd_block(nd, rng, scale=1.0 + 0.3 * e) for e in range(nelm)], axis=0)


def _direct_scatter_csr(blocks, conn, nnodes, dim):
    """Independent reference: dense scatter of element blocks into a CSR.

    Distinct implementation from the assembler under test (dense accumulation,
    explicit python loops) so the nnz cross-check is a genuine second reference.
    """
    nelm, nverts = conn.shape
    ndof = nnodes * dim
    A = np.zeros((ndof, ndof))
    for e in range(nelm):
        for a in range(nverts):
            na = conn[e, a]
            for ca in range(dim):
                gi = na * dim + ca
                for b in range(nverts):
                    nb = conn[e, b]
                    for cb in range(dim):
                        gj = nb * dim + cb
                        A[gi, gj] += blocks[e, a * dim + ca, b * dim + cb]
    return sp.csr_matrix(A)


class TestCsrTangentAssembly:
    """Global vector tangent CSR assembly."""

    def test_assembled_csr_matvec_matches_matrix_free(self):
        """assembled-CSR matvec == matrix-free projected operator (Mat_Vec_Ku + project_free) on random vectors to rtol 1e-10 on free DOFs."""
        rng = np.random.default_rng(0)
        conn, nnodes, dim = _two_hex8_mesh()
        dm = _single_hex8_dm(conn, nnodes)
        blocks = _reference_blocks(conn, dim, rng)

        sim = _MatvecSim(conn, nnodes, dim)
        sim.set_ktangent(blocks)
        integ = MechanicalIntegrator(sim)

        # Dirichlet: constrain node 0 (all comps) and node 8 comp 0.
        mask_np = np.zeros((nnodes, dim), dtype=np.int32)
        mask_np[0, :] = 1
        mask_np[8, 0] = 1
        mask_ti = ti.Vector.field(dim, ti.i32, shape=(nnodes,))
        xD_ti = ti.Vector.field(dim, ti.f64, shape=(nnodes,))
        mask_ti.from_numpy(mask_np)
        xD_ti.fill(0.0)
        bc = DirichletNodesVector(mask_ti, xD_ti)

        # Assembled CSR (unconstrained); the projected operator is P A P.
        A = assemble_global_tangent_csr(blocks, dm, nnodes, dim)
        flat_mask = mask_np.reshape(-1).astype(bool)

        x_ti = ti.Vector.field(dim, ti.f64, shape=(nnodes,))
        ax_ti = ti.Vector.field(dim, ti.f64, shape=(nnodes,))
        xfree_ti = ti.Vector.field(dim, ti.f64, shape=(nnodes,))
        yfree_ti = ti.Vector.field(dim, ti.f64, shape=(nnodes,))

        max_rel = 0.0
        for _ in range(8):
            v = rng.standard_normal((nnodes, dim))
            x_ti.from_numpy(v)
            # project_free input -> only free comps survive
            bc.project_free(x_ti, xfree_ti)
            v_free = xfree_ti.to_numpy()  # (nnodes, dim)

            # Reference: matrix-free Mat_Vec_Ku on the projected vector, then
            # project the output onto free DOFs (the projected operator).
            integ.Mat_Vec_Ku(xfree_ti, ax_ti)
            bc.project_free(ax_ti, yfree_ti)
            y_ref = yfree_ti.to_numpy().reshape(-1)

            # Assembled CSR: same projected operator P A P on the flat vector.
            v_flat = v_free.reshape(-1)
            y_csr = A @ v_flat
            y_csr[flat_mask] = 0.0  # project output onto free DOFs

            denom = max(np.linalg.norm(y_ref), 1e-30)
            max_rel = max(max_rel, np.linalg.norm(y_csr - y_ref) / denom)

        assert max_rel < 1e-10, f"matvec mismatch: max_rel={max_rel:.3e}"

    def test_assembled_csr_symmetric_and_spd(self):
        """CSR symmetric to ||A-A^T||/||A|| <= 1e-10 and SPD on free subspace."""
        rng = np.random.default_rng(1)
        conn, nnodes, dim = _two_hex8_mesh()
        dm = _single_hex8_dm(conn, nnodes)
        blocks = _reference_blocks(conn, dim, rng)

        A = assemble_global_tangent_csr(blocks, dm, nnodes, dim)
        Ad = A.toarray()

        sym = np.linalg.norm(Ad - Ad.T) / max(np.linalg.norm(Ad), 1e-30)
        assert sym <= 1e-10, f"asymmetry {sym:.3e}"

        # SPD on the free subspace: constrain node 0 (3 comps) so the assembled
        # free block (all other DOFs) is SPD. Each element block is SPD and the
        # shared-node coupling keeps the free Schur block PD on this small case.
        free = np.ones(nnodes * dim, dtype=bool)
        free[0:dim] = False  # node 0 all comps
        Afree = Ad[np.ix_(free, free)]
        eigs = np.linalg.eigvalsh(Afree)
        assert eigs.min() > 0.0, f"free block not SPD: min eig {eigs.min():.3e}"

    def test_nnz_stencil_and_single_type_cross_check(self):
        """Nnz matches the connectivity stencil and the DomainManager-iterated assembly equals a direct Ktangent+ICON scatter (single-type mesh)."""
        rng = np.random.default_rng(2)
        conn, nnodes, dim = _two_hex8_mesh()
        dm = _single_hex8_dm(conn, nnodes)
        blocks = _reference_blocks(conn, dim, rng)

        A = assemble_global_tangent_csr(blocks, dm, nnodes, dim)

        # Cross-check vs an independent dense scatter (second reference).
        A_ref = _direct_scatter_csr(blocks, conn, nnodes, dim)
        assert np.allclose((A - A_ref).toarray(), 0.0, atol=1e-12)

        # nnz matches the connectivity stencil: a DOF (n,c) couples to (m,d) iff
        # nodes n,m co-occur in some element. With SPD-random blocks no structural
        # entry is accidentally zero, so the CSR nnz equals the dense-stencil nnz.
        coupled = np.zeros((nnodes, nnodes), dtype=bool)
        for e in range(conn.shape[0]):
            for a in conn[e]:
                for b in conn[e]:
                    coupled[a, b] = True
        expected_nnz = coupled.sum() * dim * dim
        assert A.nnz == expected_nnz, f"nnz {A.nnz} != stencil {expected_nnz}"

    def test_lifted_dirichlet_bc_reproduces_solution(self):
        """Constrained DOFs are identity rows; lifted b_eff = b - A*u_bc reproduces the prescribed solution on a manufactured patch."""
        rng = np.random.default_rng(3)
        conn, nnodes, dim = _two_hex8_mesh()
        dm = _single_hex8_dm(conn, nnodes)
        blocks = _reference_blocks(conn, dim, rng)
        ndof = nnodes * dim

        A_unc = assemble_global_tangent_csr(blocks, dm, nnodes, dim)

        # Manufacture a solution u*, constrain a subset of DOFs to u*[con].
        u_star = rng.standard_normal(ndof)
        mask_np = np.zeros((nnodes, dim), dtype=np.int32)
        mask_np[0, :] = 1
        mask_np[1, :] = 1
        mask_np[8, 0] = 1
        flat = mask_np.reshape(-1).astype(bool)

        u_bc = np.zeros(ndof)
        u_bc[flat] = u_star[flat]

        # RHS consistent with u* under the unconstrained operator on free rows.
        b = A_unc @ u_star

        # Identity-row system + lifted effective RHS.
        A_bc = apply_dirichlet_identity_rows(A_unc, mask_np, dim)
        b_eff = effective_rhs(A_unc, b, mask_np, u_bc, dim)

        # Constrained rows must be exact identity rows; columns zeroed too.
        A_bc_d = A_bc.toarray()
        for i in np.flatnonzero(flat):
            row = A_bc_d[i].copy()
            assert row[i] == pytest.approx(1.0)
            row[i] = 0.0
            assert np.allclose(row, 0.0), f"row {i} not an identity row"
            col = A_bc_d[:, i].copy()
            col[i] = 0.0
            assert np.allclose(col, 0.0), f"col {i} not zeroed"

        u = sp.linalg.spsolve(A_bc.tocsr(), b_eff)
        assert np.allclose(u, u_star, rtol=1e-9, atol=1e-9), (
            f"lifted BC solve max err {np.abs(u - u_star).max():.3e}"
        )

    def test_multi_domain_mesh_surfaces_explicitly(self, caplog):
        """A genuinely multi-domain (mixed-nverts) mesh is handled explicitly — logs the per-domain breakdown and raises a clear error, never a silent unexercised CSR."""
        dim = 3
        # Two element types: HEX8 (etype 0, 8 verts) + Tet4 (etype 1, 4 verts).
        conn_hex8 = np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int32)
        conn_tet4 = np.array([[0, 1, 2, 8]], dtype=np.int32)
        nnodes = 9
        nelm = 2
        etype_id = np.array([0, 1], dtype=np.int32)
        mat_id = np.zeros(nelm, dtype=np.int32)
        phys_id = np.zeros(nelm, dtype=np.int32)
        dm = DomainManager(
            conn_per_type={0: conn_hex8, 1: conn_tet4},
            etype_id=etype_id,
            mat_id=mat_id,
            phys_id=phys_id,
            centroids=None,
            enable_permutation=False,
            enable_morton_sort=False,
            min_domain_size=1,
            nnodes=nnodes,
        )
        dm.build_domains()

        # Block sizes differ per domain; the slice shape is irrelevant — the
        # mixed-nverts guard must fire BEFORE any scatter. Pass a placeholder.
        ktan = np.zeros((nelm, 24, 24))  # nominal; never scattered

        with (
            caplog.at_level(logging.ERROR, logger="tifem.fe_operators.tangent_csr"),
            pytest.raises(MixedElementAssemblyError) as exc,
        ):
            assemble_global_tangent_csr(ktan, dm, nnodes, dim)

        # Error message says mixed-element assembly is not implemented and lists
        # the distinct vertex counts.
        msg = str(exc.value)
        assert "single element type" in msg
        assert "mixed-element" in msg.lower()
        # The per-domain breakdown was logged (not silent).
        assert any("Per-domain breakdown" in rec.message for rec in caplog.records), (
            "expected an explicit per-domain breakdown log record"
        )

    def test_multidomain_permuted_matches_orig_scatter(self):
        """Fix (HIGH): a single-etype, MULTI-MATERIAL mesh built with enable_permutation=True yields ≥2 domains and a non-identity perm2orig."""
        rng = np.random.default_rng(7)
        dim = 3
        # Three HEX8 elements in a chain (shared 4-node faces), single etype.
        conn = np.array(
            [
                [0, 1, 2, 3, 4, 5, 6, 7],
                [4, 5, 6, 7, 8, 9, 10, 11],
                [8, 9, 10, 11, 12, 13, 14, 15],
            ],
            dtype=np.int32,
        )
        nnodes = 16
        # Materials [1, 0, 1]: domain IDs assigned by first occurrence give
        # domain_id = [0, 1, 0]; a stable argsort then reorders elements to
        # perm2orig = [0, 2, 1] — a NON-identity permutation that also splits
        # the mesh into ≥2 domains while keeping a single (uniform-nverts) etype.
        mat_id = np.array([1, 0, 1], dtype=np.int32)
        dm = _single_etype_multimat_dm(conn, nnodes, mat_id)

        # Non-identity permutation and ≥2 domains: this is the path that the
        # shipped enable_permutation=False tests never exercised.
        assert not np.array_equal(dm.perm2orig, np.arange(conn.shape[0])), (
            "test setup failed to produce a non-identity perm2orig"
        )
        assert len(dm.domains) >= 2, "expected ≥2 domains for multi-material mesh"

        # blocks are ORIG-ordered (same axis as Sim.Ktangent / Sim.ICON).
        blocks = _reference_blocks(conn, dim, rng)

        A = assemble_global_tangent_csr(blocks, dm, nnodes, dim)

        # Independent reference: direct scatter of the ORIG-ordered blocks over
        # the ORIG-ordered connectivity (Sim.ICON). If the assembler mis-paired
        # permuted conn with orig blocks, this would differ.
        A_ref = _direct_scatter_csr(blocks, conn, nnodes, dim)
        diff = np.abs((A - A_ref).toarray()).max()
        rel = diff / max(np.abs(A_ref.toarray()).max(), 1e-30)
        assert rel < 1e-10, f"permuted-domain CSR differs from orig-ordered scatter: rel={rel:.3e}"

    def test_no_constraint_path_is_identity_copy(self):
        """Degenerate no-BC: an all-free mask returns A unchanged (a copy, not the same object — no caller mutation), and dirichlet_mask=None is identical."""
        rng = np.random.default_rng(5)
        conn, nnodes, dim = _two_hex8_mesh()
        dm = _single_hex8_dm(conn, nnodes)
        blocks = _reference_blocks(conn, dim, rng)

        A = assemble_global_tangent_csr(blocks, dm, nnodes, dim)
        zero_mask = np.zeros((nnodes, dim), dtype=np.int32)
        A_copy = apply_dirichlet_identity_rows(A, zero_mask, dim)

        assert A_copy is not A  # not the caller's object
        assert np.allclose(A.toarray(), A_copy.toarray())
        # assembling with dirichlet_mask=None matches the explicit no-op path.
        A_none = assemble_global_tangent_csr(blocks, dm, nnodes, dim, dirichlet_mask=None)
        assert np.allclose(A.toarray(), A_none.toarray())

    def test_dirichlet_mask_kwarg_matches_postapply_and_flat_mask(self):
        """The dirichlet_mask kwarg on the assembler is equivalent to calling apply_dirichlet_identity_rows afterwards, and a flat (nnodes*dim,) mask gives the same result as the (nnodes, dim) mask (node-major x dim)."""
        rng = np.random.default_rng(6)
        conn, nnodes, dim = _two_hex8_mesh()
        dm = _single_hex8_dm(conn, nnodes)
        blocks = _reference_blocks(conn, dim, rng)

        mask_np = np.zeros((nnodes, dim), dtype=np.int32)
        mask_np[0, :] = 1
        mask_np[8, 0] = 1
        flat = mask_np.reshape(-1)  # node-major x dim

        A_unc = assemble_global_tangent_csr(blocks, dm, nnodes, dim)
        A_kwarg = assemble_global_tangent_csr(blocks, dm, nnodes, dim, dirichlet_mask=mask_np)
        A_post = apply_dirichlet_identity_rows(A_unc, mask_np, dim)
        A_flat = apply_dirichlet_identity_rows(A_unc, flat, dim)

        assert np.allclose(A_kwarg.toarray(), A_post.toarray())
        assert np.allclose(A_post.toarray(), A_flat.toarray())
        # caller's unconstrained matrix is untouched by the post-apply.
        A_unc2 = assemble_global_tangent_csr(blocks, dm, nnodes, dim)
        assert np.allclose(A_unc.toarray(), A_unc2.toarray())


# ===========================================================================
# Small-mesh emit fixtures (built without a full manager): two HEX8 elements
# sharing a 4-node face, random SPD element tangents.
# ===========================================================================
def _two_hex8_emit_inputs(constrained_nodes):
    """Build the (ktangent, domain_manager, nnodes, dim, mask) emit inputs.

    Two HEX8 elements sharing a 4-node face (12 nodes), random-SPD per-element
    tangents.  ``constrained_nodes`` are fully constrained (all dim components).
    Requires a live Taichi program (DomainManager builds Taichi-backed
    connectivity).
    """
    from tifem.Mesh.DomainManager import DomainManager

    conn = np.array(
        [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [4, 5, 6, 7, 8, 9, 10, 11],
        ],
        dtype=np.int32,
    )
    nnodes, dim = 12, 3
    nelm, nverts = conn.shape
    nd = nverts * dim

    rng = np.random.default_rng(2202)
    blocks = np.empty((nelm, nd, nd), dtype=np.float64)
    for e in range(nelm):
        M = rng.standard_normal((nd, nd))
        blocks[e] = M.T @ M + nd * np.eye(nd)  # SPD

    dm = DomainManager(
        conn_per_type={0: conn},
        etype_id=np.zeros(nelm, dtype=np.int32),
        mat_id=np.zeros(nelm, dtype=np.int32),
        phys_id=np.zeros(nelm, dtype=np.int32),
        centroids=None,
        enable_permutation=False,
        enable_morton_sort=False,
        min_domain_size=1,
        nnodes=nnodes,
    )
    dm.build_domains()

    mask = None
    if constrained_nodes is not None and len(constrained_nodes) > 0:
        m = np.zeros((nnodes, dim), dtype=np.int32)
        m[np.asarray(constrained_nodes), :] = 1
        mask = m

    return blocks, dm, nnodes, dim, mask


class TestBsrTangentAssembly:
    """BSR emit path and use_bsr_fine wiring."""

    def test_bsr_emit_matches_scalar_csr_emit(self):
        """BSR emit == scalar-CSR emit (block-reshaped) on a small mesh."""
        import taichi as ti

        from tifem.fe_operators.tangent_csr import (
            assemble_global_tangent_bsr,
            assemble_global_tangent_csr,
        )

        gc.collect()
        ti.reset()
        ti.init(arch=ti.cpu, default_fp=ti.f64)
        try:
            for constrained in (None, [0, 1]):
                blocks, dm, nnodes, dim, mask = _two_hex8_emit_inputs(constrained)

                A_csr = assemble_global_tangent_csr(
                    blocks, dm, nnodes, dim, dirichlet_mask=mask
                ).tocsr()
                A_bsr = assemble_global_tangent_bsr(blocks, dm, nnodes, dim, dirichlet_mask=mask)

                # The BSR emit really is block-structured (dim x dim blocks).
                assert sp.issparse(A_bsr) and A_bsr.format == "bsr"
                assert A_bsr.blocksize == (dim, dim)
                assert A_bsr.shape == (nnodes * dim, nnodes * dim)

                # Same operator to rtol 1e-10 (the two-reference rule). Compare the
                # dense materialisations: BSR pads structurally-touched blocks with
                # explicit zeros, so a CSR-vs-CSR nnz comparison would be apples to
                # oranges; the numeric operator is what must agree.
                D_csr = A_csr.toarray()
                D_bsr = A_bsr.toarray()
                max_abs = float(np.max(np.abs(D_bsr - D_csr)))
                denom = max(float(np.max(np.abs(D_csr))), 1e-300)
                max_rel = max_abs / denom
                label = "unconstrained" if constrained is None else "lifted"
                assert np.allclose(D_bsr, D_csr, rtol=1e-10, atol=1e-12), (
                    f"BSR emit != scalar-CSR emit ({label}): max_abs={max_abs:.3e}, "
                    f"max_rel={max_rel:.3e} (> rtol 1e-10)"
                )

                if constrained is not None:
                    # Dirichlet rows/blocks lifted identically: each constrained
                    # node's diagonal dim x dim block is the identity and every
                    # off-diagonal block in its block-row/col is zero.
                    for node in constrained:
                        i = node * dim
                        diag_blk = D_bsr[i : i + dim, i : i + dim]
                        assert np.allclose(diag_blk, np.eye(dim), atol=1e-14), (
                            f"constrained node {node} diagonal block is not identity"
                        )
                        # Off-diagonal blocks in this node's block-row are zero.
                        row = D_bsr[i : i + dim, :].copy()
                        row[:, i : i + dim] = 0.0
                        assert np.allclose(row, 0.0, atol=1e-14), (
                            f"constrained node {node} block-row has nonzero "
                            "off-diagonal coupling (Dirichlet lift incomplete)"
                        )
                        # ... and in its block-column.
                        col = D_bsr[:, i : i + dim].copy()
                        col[i : i + dim, :] = 0.0
                        assert np.allclose(col, 0.0, atol=1e-14), (
                            f"constrained node {node} block-col has nonzero "
                            "off-diagonal coupling (Dirichlet lift incomplete)"
                        )
        finally:
            gc.collect()
            ti.reset()
            ti.init(default_fp=ti.f64, arch=ti.cpu)

    def test_bsr_emit_partial_node_dirichlet(self):
        """BSR emit == scalar-CSR emit under a PARTIAL-node Dirichlet constraint (only some components of a node constrained), and the block Dirichlet lift acts per scalar DOF — constrained components lifted (identity diagonal entry + zeroed coupling), the free component of the same node left untouched."""
        import taichi as ti

        from tifem.fe_operators.tangent_csr import (
            assemble_global_tangent_bsr,
            assemble_global_tangent_csr,
        )

        gc.collect()
        ti.reset()
        ti.init(arch=ti.cpu, default_fp=ti.f64)
        try:
            blocks, dm, nnodes, dim, _ = _two_hex8_emit_inputs(None)

            # Mixed-component mask: node 5 has components {0, 2} constrained (1 free),
            # node 9 has only component 1 constrained — both are partially-constrained
            # nodes, the branch the fully-constrained case never hits.
            mask = np.zeros((nnodes, dim), dtype=np.int32)
            mask[5, 0] = 1
            mask[5, 2] = 1
            mask[9, 1] = 1

            # Unconstrained operator (the free-component "untouched" reference).
            A_free = assemble_global_tangent_csr(blocks, dm, nnodes, dim).toarray()
            A_csr = assemble_global_tangent_csr(
                blocks, dm, nnodes, dim, dirichlet_mask=mask
            ).toarray()
            A_bsr = assemble_global_tangent_bsr(
                blocks, dm, nnodes, dim, dirichlet_mask=mask
            ).toarray()

            # Two-reference rule on the PARTIAL-node branch: the independent BSR
            # scatter == the scalar scatter to rtol 1e-10.
            assert np.allclose(A_bsr, A_csr, rtol=1e-10, atol=1e-12), (
                "BSR emit != scalar-CSR emit under partial-node Dirichlet "
                f"(max_abs={float(np.max(np.abs(A_bsr - A_csr))):.3e})"
            )

            constrained_dofs = {5 * dim + 0, 5 * dim + 2, 9 * dim + 1}
            free_companions = {5 * dim + 1, 9 * dim + 0, 9 * dim + 2}
            # Each constrained scalar DOF is an identity row (diag 1, zero elsewhere).
            for d in sorted(constrained_dofs):
                rowd = A_bsr[d].copy()
                assert abs(rowd[d] - 1.0) < 1e-14, f"constrained DOF {d} diag != 1"
                rowd[d] = 0.0
                assert np.allclose(rowd, 0.0, atol=1e-14), (
                    f"constrained DOF {d} row has residual coupling after lift"
                )
            # The free component of a partially-constrained node is NOT lifted: its
            # row matches the unconstrained operator on the free-free columns (the
            # constrained columns are zeroed by the symmetric lift, so excluded).
            free_cols = [c for c in range(nnodes * dim) if c not in constrained_dofs]
            for d in sorted(free_companions):
                assert np.allclose(
                    A_bsr[d][free_cols], A_free[d][free_cols], rtol=1e-10, atol=1e-12
                ), f"free companion DOF {d} was altered off the constrained columns"
        finally:
            gc.collect()
            ti.reset()
            ti.init(default_fp=ti.f64, arch=ti.cpu)
