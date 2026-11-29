"""``BSR3Operator``: the 3x3 block SpMV equals the scalar-CSR SpMV on a 3-D elasticity
operator, the block index arrays are ~9x smaller, and the block-diagonal extraction
reproduces the nodal blocks.
"""

import numpy as np
import pytest
import scipy.sparse as sp
import taichi as ti

from tisolvers.linear import (
    BSR3Operator,
    LayoutSpec,
    SmoothedAggregationAMGPreconditioner,
    scalar_csr_to_bsr_arrays,
)
from tisolvers.linear.smoothed_aggregation import AMGLevel

# Isotropic linear-elasticity material constants (E=1, nu=0.3).
_E, _NU = 1.0, 0.3

# Reference natural coords of the 8 hex nodes.
_REF = np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ],
    dtype=float,
)
_GP = (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0))


def _hooke_6x6(E=_E, nu=_NU):
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    C = np.zeros((6, 6))
    C[:3, :3] = lam
    for a in range(3):
        C[a, a] += 2 * mu
    for a in range(3, 6):
        C[a, a] = mu
    return C


def _elasticity_csr(nx, ny, nz):
    """3-D isotropic linear elasticity on an ``nx x ny x nz`` cell hex grid.

    Returns ``(A_csr, coords, nnodes)`` with ``A`` in node-major x dim layout
    (scalar DOF = node*3 + comp), symmetric, singular (rigid-body nullspace).
    """
    npx, npy, npz = nx + 1, ny + 1, nz + 1
    nnodes = npx * npy * npz

    def nid(i, j, k):
        return (i * npy + j) * npz + k

    coords = np.zeros((nnodes, 3))
    for i in range(npx):
        for j in range(npy):
            for k in range(npz):
                coords[nid(i, j, k)] = (i, j, k)

    C = _hooke_6x6()
    rows, cols, vals = [], [], []
    for ci in range(nx):
        for cj in range(ny):
            for ck in range(nz):
                enodes = [
                    nid(ci, cj, ck),
                    nid(ci + 1, cj, ck),
                    nid(ci + 1, cj + 1, ck),
                    nid(ci, cj + 1, ck),
                    nid(ci, cj, ck + 1),
                    nid(ci + 1, cj, ck + 1),
                    nid(ci + 1, cj + 1, ck + 1),
                    nid(ci, cj + 1, ck + 1),
                ]
                Xe = coords[enodes]
                Ke = np.zeros((24, 24))
                for xi in _GP:
                    for et in _GP:
                        for ze in _GP:
                            dN = np.zeros((8, 3))
                            for a in range(8):
                                r = _REF[a]
                                dN[a, 0] = 0.125 * r[0] * (1 + r[1] * et) * (1 + r[2] * ze)
                                dN[a, 1] = 0.125 * (1 + r[0] * xi) * r[1] * (1 + r[2] * ze)
                                dN[a, 2] = 0.125 * (1 + r[0] * xi) * (1 + r[1] * et) * r[2]
                            J = Xe.T @ dN
                            detJ = np.linalg.det(J)
                            dNx = dN @ np.linalg.inv(J)
                            B = np.zeros((6, 24))
                            for a in range(8):
                                bx, by, bz = dNx[a]
                                B[0, 3 * a] = bx
                                B[1, 3 * a + 1] = by
                                B[2, 3 * a + 2] = bz
                                B[3, 3 * a] = by
                                B[3, 3 * a + 1] = bx
                                B[4, 3 * a + 1] = bz
                                B[4, 3 * a + 2] = by
                                B[5, 3 * a] = bz
                                B[5, 3 * a + 2] = bx
                            Ke += (B.T @ C @ B) * detJ
                gdof = np.array([[3 * n, 3 * n + 1, 3 * n + 2] for n in enodes]).reshape(-1)
                for a in range(24):
                    for bb in range(24):
                        rows.append(gdof[a])
                        cols.append(gdof[bb])
                        vals.append(Ke[a, bb])
    ndof = 3 * nnodes
    A = sp.csr_matrix((vals, (rows, cols)), shape=(ndof, ndof))
    A = 0.5 * (A + A.T)
    A.eliminate_zeros()
    return A.tocsr(), coords, nnodes


def _pin_face(A, coords, nnodes):
    """Pin the ``x == 0`` face (all 3 components) -> a genuinely SPD operator.

    Zeros the constrained rows+cols and puts 1.0 on their diagonal (the tifem
    ``apply_dirichlet_identity_rows`` convention).  Pinning a whole face removes
    all 6 rigid-body modes, so the free block is positive definite — the operator
    a production SA-AMG preconditioner is asked to precondition.
    """
    pinned_nodes = np.where(coords[:, 0] == coords[:, 0].min())[0]
    pinned = np.concatenate([3 * pinned_nodes + c for c in range(3)])
    pinset = {int(d) for d in pinned}

    A = A.tolil()
    for r in range(A.shape[0]):
        if r in pinset:
            A.rows[r] = [r]
            A.data[r] = [1.0]
        else:
            newrow, newdat = [], []
            for cc, vv in zip(A.rows[r], A.data[r]):
                if cc in pinset:
                    continue  # zero the pinned columns
                newrow.append(cc)
                newdat.append(vv)
            A.rows[r] = newrow
            A.data[r] = newdat
    A = A.tocsr()
    A = 0.5 * (A + A.T)
    A.eliminate_zeros()
    return A.tocsr()


def _scalar_csr_matvec(A_csr, n):
    """Reference golden: the scalar-CSR SpMV via the library's on-device AMGLevel.

    Captures the existing scalar-CSR operator path as the golden so the BSR SpMV
    is checked against the *same on-device kernel family* the V-cycle uses
    (two-reference rule), not just numpy ``A @ x``.
    """
    op = AMGLevel(A_csr, None, dtype=ti.f64)
    x = ti.field(ti.f64, shape=(n,))
    y = ti.field(ti.f64, shape=(n,))

    def matvec(x_np):
        x.from_numpy(np.ascontiguousarray(x_np, dtype=np.float64))
        op.matvec(y, x)
        return y.to_numpy()

    # Keep the staged CSR fields alive for the closure's lifetime.
    matvec._op = op
    return matvec


class TestBSR3Operator:
    """BSR 3x3 fine operator: block SpMV, index footprint, block-diagonal extraction."""

    def test_bsr_spmv_matches_scalar_csr(self):
        A, _coords, nnodes = _elasticity_csr(3, 3, 3)
        n = A.shape[0]
        assert n == 3 * nnodes

        # Golden: the scalar-CSR on-device SpMV (the operator the V-cycle uses).
        scalar_matvec = _scalar_csr_matvec(A, n)

        # BSR view of the SAME operator + its two SpMV surfaces.
        bsr = BSR3Operator(A, block_size=3, dtype=ti.f64)
        assert bsr.ndof == n
        assert bsr.n_blockrows == nnodes

        x_vec = ti.Vector.field(3, dtype=ti.f64, shape=(nnodes,))
        y_vec = ti.Vector.field(3, dtype=ti.f64, shape=(nnodes,))
        x_flat = ti.field(ti.f64, shape=(n,))
        y_flat = ti.field(ti.f64, shape=(n,))

        rng = np.random.default_rng(0)
        max_abs_vec = 0.0
        max_rel_vec = 0.0
        max_abs_flat = 0.0
        for _seed in range(5):
            xs = rng.standard_normal(n)
            golden = scalar_matvec(xs)

            # --- typed vector block SpMV (the apply-boundary surface) ----------
            x_vec.from_numpy(np.ascontiguousarray(xs.reshape(nnodes, 3), dtype=np.float64))
            bsr.matvec(y_vec, x_vec)
            got_vec = y_vec.to_numpy().reshape(-1)
            err_vec = np.abs(got_vec - golden)
            max_abs_vec = max(max_abs_vec, float(err_vec.max()))
            max_rel_vec = max(
                max_rel_vec, float(np.linalg.norm(got_vec - golden) / np.linalg.norm(golden))
            )

            # --- flat-scalar block SpMV (the V-cycle internal surface) ---------
            x_flat.from_numpy(np.ascontiguousarray(xs, dtype=np.float64))
            bsr.matvec_flat(y_flat, x_flat)
            got_flat = y_flat.to_numpy()
            max_abs_flat = max(max_abs_flat, float(np.abs(got_flat - golden).max()))

            np.testing.assert_allclose(got_vec, golden, rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(got_flat, golden, rtol=1e-10, atol=1e-12)
            # The two BSR surfaces sum the same products in the same order, but
            # they are different kernels and LLVM contracts mul/add pairs into
            # FMAs differently in each on x86-64 (bitwise on arm64, 1e-15 apart
            # on the CI runner). Each is within gamma_k |A||x| of the exact
            # product (k = stored entries per row), so they differ by at most
            # twice that, row by row.
            row_nnz = int(np.diff(A.tocsr().indptr).max())
            gamma = row_nnz * np.finfo(np.float64).eps / 2.0
            bound = 2.0 * gamma * (abs(A) @ np.abs(xs))
            assert np.all(np.abs(got_vec - got_flat) <= bound)

        print(
            f"\n[bsr spmv] BSR vs scalar-CSR SpMV: max|err|(vec)={max_abs_vec:.2e}, "
            f"max rel(vec)={max_rel_vec:.2e}, max|err|(flat)={max_abs_flat:.2e}"
        )
        assert max_rel_vec < 1e-10

    def test_bsr_index_footprint_9x_smaller(self):
        A, _coords, _nnodes = _elasticity_csr(4, 4, 4)
        A = A.tocsr()

        # Scalar-CSR index footprint = #stored scalar nonzeros (one int32 col index
        # each) + the indptr.  BSR index footprint = #stored 3x3 blocks (one int32
        # block-col index each) + the block-indptr.  The DATA (float64) is the same
        # 9 floats per block either way — the win is purely in the INDEX arrays.
        scalar_nnz = int(A.nnz)
        block_indptr, block_indices, block_data = scalar_csr_to_bsr_arrays(A, block_size=3)
        block_nnz = int(block_indices.shape[0])
        assert block_data.shape == (block_nnz, 3, 3)

        # The numeric data must be conserved: the total absolute mass of the block
        # entries equals the total absolute mass of the scalar entries (scipy pads
        # structurally-full blocks with explicit zeros, which add nothing).  Use the
        # sum of |entries| as the scale — the signed sum of an elasticity operator is
        # itself ~0 (rigid-body rows sum to zero), so it is a meaningless reference.
        block_mass = float(np.abs(block_data).sum())
        scalar_mass = float(np.abs(A.data).sum())
        assert abs(block_mass - scalar_mass) < 1e-9 * scalar_mass

        # Total index-array element count (col-index + indptr), the apples-to-apples
        # footprint comparison.
        scalar_index_elems = scalar_nnz + (A.shape[0] + 1)
        block_index_elems = block_nnz + (block_indptr.shape[0])
        ratio = scalar_index_elems / block_index_elems

        # The column-index ratio alone (the dominant term) is the cleanest measure:
        # each stored 3x3 block replaces up to 9 scalar column indices.
        colidx_ratio = scalar_nnz / block_nnz

        print(
            f"\n[bsr footprint] scalar_nnz={scalar_nnz}, block_nnz={block_nnz}, "
            f"col-index ratio={colidx_ratio:.3f}, total index-array ratio={ratio:.3f}"
        )
        # BSR 3x3 index arrays are ~9x smaller.  For a structured elasticity hex
        # mesh every coupled node-pair is a structurally-full 3x3 block, so the
        # column-index ratio is essentially exactly 9 (a small <1 deficit from
        # structurally-sparse blocks on the boundary, where scipy still stores the
        # full block).
        assert colidx_ratio > 8.5, f"col-index footprint win {colidx_ratio:.3f}x < expected ~9x"
        assert colidx_ratio <= 9.0 + 1e-9, (
            f"col-index ratio {colidx_ratio:.3f} exceeds 9 (block packing bug)"
        )
        # The full index-array footprint (including indptr) is still close to 9x.
        assert ratio > 8.0, f"total index-array footprint win {ratio:.3f}x < expected ~9x"

    def test_block_diagonal_extraction_matches_csr(self):
        A, _coords, nnodes = _elasticity_csr(3, 3, 3)
        A = A.tocsr()

        bsr = BSR3Operator(A, block_size=3, dtype=ti.f64)
        # Extract into a fresh ti.Matrix.field(3, 3) over nnodes — the exact buffer
        # shape BlockJacobiPreconditioner.M / BlockJacobiCholesky.M consume.
        diag = bsr.extract_block_diagonal()
        assert diag.shape == (nnodes,)
        got = diag.to_numpy()  # (nnodes, 3, 3)
        assert got.shape == (nnodes, 3, 3)

        # Golden: the dense 3x3 nodal diagonal block A[I*3:I*3+3, I*3:I*3+3] from
        # the scalar CSR.
        Adense_blocks = np.zeros((nnodes, 3, 3))
        for I in range(nnodes):
            sub = A[I * 3 : I * 3 + 3, I * 3 : I * 3 + 3].toarray()
            Adense_blocks[I] = sub

        max_abs = float(np.abs(got - Adense_blocks).max())
        scale = float(np.abs(Adense_blocks).max())
        print(f"\n[block-diag] max|err|={max_abs:.2e} (scale {scale:.2e})")
        np.testing.assert_allclose(got, Adense_blocks, rtol=1e-10, atol=1e-12)

        # Provide-your-own-buffer path (in-place fill, e.g. a block-Jacobi M).
        own = ti.Matrix.field(3, 3, dtype=ti.f64, shape=(nnodes,))
        ret = bsr.extract_block_diagonal(own)
        assert ret is own
        np.testing.assert_allclose(own.to_numpy(), Adense_blocks, rtol=1e-10, atol=1e-12)

    def test_production_amg_bsr_fine_seam(self):
        A, coords, nnodes = _elasticity_csr(3, 3, 3)
        Ap = _pin_face(A, coords, nnodes)
        n = Ap.shape[0]
        assert n == 3 * nnodes

        # Vector apply boundary: ti.Vector.field(3) over nnodes (the vector layout).
        vlayout = LayoutSpec(ndim=1, dims=(nnodes,), kind="vector", vec_dim=3)

        def _make(use_bsr_fine):
            return SmoothedAggregationAMGPreconditioner(
                vlayout,
                num_levels=0,  # unused once setup() builds the SA hierarchy
                fine_operator=Ap,
                block_size=3,
                use_bsr_fine=use_bsr_fine,
                coords=coords,
                max_coarse=24,
                smoother_steps=2,
            )

        prec_scalar = _make(False)
        prec_bsr = _make(True)

        # apply(z, r): output first, input second (the AMG convention).  Vector
        # work vectors keyed by the vector layout.
        def _apply(prec, r_host):
            z = ti.Vector.field(3, ti.f64, shape=(nnodes,))
            r = ti.Vector.field(3, ti.f64, shape=(nnodes,))
            r.from_numpy(r_host.reshape(nnodes, 3))
            prec.apply(z, r)
            return z.to_numpy().reshape(-1)

        rng = np.random.default_rng(0)
        r_host = rng.standard_normal(n)

        z_scalar = _apply(prec_scalar, r_host)
        z_bsr = _apply(prec_bsr, r_host)

        # The lazy V-cycle is built on the first apply(); inspect the seam.
        assert prec_scalar._vcycle is not None and prec_bsr._vcycle is not None
        assert prec_scalar._vcycle.bsr_fine is None, (
            "default (use_bsr_fine=False) must keep the scalar-CSR fine path"
        )
        assert prec_bsr._vcycle.bsr_fine is not None, (
            "use_bsr_fine=True must thread a BSR3Operator as the fine operator"
        )
        assert isinstance(prec_bsr._vcycle.bsr_fine, BSR3Operator)
        assert int(prec_bsr._vcycle.bsr_fine.ndof) == n

        # Operator equivalence: the BSR fine op is the SAME operator as the scalar
        # fine CSR, so the preconditioner action must match exactly.
        assert np.all(np.isfinite(z_bsr)) and np.linalg.norm(z_bsr) > 0.0
        rel = np.linalg.norm(z_bsr - z_scalar) / max(np.linalg.norm(z_scalar), 1e-300)
        print(f"\n[bsr fine seam] production SA-AMG: |bsr - scalar| / |scalar| = {rel:.2e}")
        np.testing.assert_allclose(z_bsr, z_scalar, rtol=1e-10, atol=1e-12)
        assert rel < 1e-10

        # block_size=1 + use_bsr_fine=True must raise when the vcycle is built (a
        # scalar operator has no block structure for a BSR view to exploit).
        slayout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
        prec_bad = SmoothedAggregationAMGPreconditioner(
            slayout,
            num_levels=0,
            fine_operator=Ap,
            block_size=1,
            use_bsr_fine=True,
            max_coarse=24,
        )
        with pytest.raises(ValueError, match="block_size > 1"):
            prec_bad._ensure_vcycle()
