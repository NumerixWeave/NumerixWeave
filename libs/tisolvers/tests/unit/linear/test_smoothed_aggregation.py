"""Smoothed-aggregation setup: strength of connection and greedy aggregation, the tentative and
smoothed prolongators with the rigid-body near-nullspace, and the sparse Galerkin hierarchy
(energy identity, symmetry, complexity, coarsening ratio, degenerate operators).
"""

import logging

import numpy as np
import pytest
import scipy.sparse as sp
import taichi as ti

from tisolvers.linear import (
    LayoutSpec,
    SmoothedAggregationAMGPreconditioner,
    build_hierarchy,
    operator_complexity,
)
from tisolvers.linear.smoothed_aggregation import (
    aggregate,
    block_strength_of_connection,
    rigid_body_modes,
    smooth_prolongator,
    strength_of_connection,
    tentative_prolongator,
    tentative_prolongator_nullspace,
)


def _n_csr(n, contrast=50.0):
    """1-D variable-coefficient diffusion (SPD tridiagonal).

    Kept for parity with the smoother tests; the 2-D harness below is the
    primary fixture because aggregation needs >2 neighbours to be meaningful.
    """
    grid = np.linspace(0.0, 1.0, n + 1)
    k = 1.0 + contrast * np.exp(-80.0 * (grid - 0.37) ** 2)
    diag = np.empty(n)
    diag[0] = k[0] + k[1]
    diag[-1] = k[-2] + k[-1]
    diag[1:-1] = k[1:-2] + k[2:-1]
    diag = diag + 1.0e-3
    off = -k[1:n]
    return sp.diags([off, diag, off], offsets=[-1, 0, 1], shape=(n, n), format="csr")


def _energy(A_csr, v):
    """v^T A v for a scipy CSR A and numpy vector v."""
    return float(v @ (A_csr @ v))


def _csr_fro_norm(A) -> float:
    """Frobenius norm for SciPy or scipy-free CSR containers."""
    return float(np.linalg.norm(A.data))


class TestSmoothedAggregationHierarchy:
    """Smoothed-aggregation coarsening and the sparse Galerkin hierarchy."""

    def test_galerkin_energy_identity_per_level(self):
        A1 = _spd_diffusion_2d(24)
        levels = build_hierarchy(A1, theta=0.08, max_coarse=16)
        assert len(levels) >= 2, "hierarchy must coarsen at least once"

        rng = np.random.default_rng(0)
        for l, lvl in enumerate(levels[:-1]):
            A_l = lvl.A_csr
            P_l = lvl.P_csr
            R_l = lvl.R_csr
            A_next = levels[l + 1].A_csr
            n_c = A_next.shape[0]

            # (a) explicit sparse triple product R_l A_l P_l == stored A_{l+1}.
            triple = (R_l @ (A_l @ P_l)).tocsr()
            diff = triple - A_next
            rel_triple = (
                _csr_fro_norm(diff) / _csr_fro_norm(A_next) if A_next.nnz else _csr_fro_norm(diff)
            )
            assert rel_triple < 1e-10, (
                f"level {l}: stored A_{{l+1}} != explicit R_l A_l P_l (rel {rel_triple:.2e})"
            )

            # (b) energy identity over random coarse vectors.
            for _ in range(8):
                xc = rng.standard_normal(n_c)
                lhs = _energy(A_next, xc)  # x_c^T A_{l+1} x_c
                Pxc = P_l @ xc
                rhs = _energy(A_l, Pxc)  # (P_l x_c)^T A_l (P_l x_c)
                denom = max(abs(rhs), 1.0)
                rel = abs(lhs - rhs) / denom
                assert rel < 1e-10, (
                    f"level {l}: energy identity violated rel={rel:.2e} "
                    f"(lhs={lhs:.6e}, rhs={rhs:.6e})"
                )

    def test_operator_complexity_bound(self):
        A1 = _spd_diffusion_2d(32)
        levels = build_hierarchy(A1, theta=0.08, max_coarse=16)
        oc = operator_complexity(levels)
        assert len(levels) >= 2
        assert oc < 2.0, f"operator complexity {oc:.3f} exceeds 2.0 bound"
        # sanity: must be > 1 (coarse levels add some nnz on top of the fine).
        assert oc > 1.0, f"operator complexity {oc:.3f} implausibly <= 1"

    def test_coarsening_ratio_per_level(self):
        A1 = _spd_diffusion_2d(32)
        levels = build_hierarchy(A1, theta=0.08, max_coarse=16)
        assert len(levels) >= 2
        for l in range(len(levels) - 1):
            fine = levels[l].ndof
            coarse = levels[l + 1].ndof
            ratio = coarse / fine
            assert 0.02 <= ratio <= 0.7, (
                f"level {l}->{l + 1} coarsening ratio {ratio:.3f} out of sane "
                f"range [0.02, 0.7] (fine={fine}, coarse={coarse})"
            )

    def test_preconditioner_builds_a_multilevel_hierarchy_with_transpose_restriction(self):
        A1 = _spd_diffusion_2d(24)
        layout = LayoutSpec(ndim=1, dims=(A1.shape[0],), kind="scalar")
        prec = SmoothedAggregationAMGPreconditioner(
            layout, num_levels=10, fine_operator=A1, theta=0.08, max_coarse=16
        )
        assert prec.levels is not None, "setup() did not build a hierarchy"
        assert len(prec.levels) >= 2, "hierarchy did not coarsen"

        # R_l = P_l^T exactly (structural transpose), at every non-coarsest level.
        for l, lvl in enumerate(prec.levels[:-1]):
            P = lvl.P_csr
            R = lvl.R_csr
            assert P is not None and R is not None
            assert R.shape == (P.shape[1], P.shape[0]), (
                f"level {l}: R_l shape {R.shape} is not P_l^T shape {(P.shape[1], P.shape[0])}"
            )
            asym = (R - P.T).tocsr()
            asym.eliminate_zeros()
            assert asym.nnz == 0, f"level {l}: R_l is not the exact transpose of P_l"

        # the coarsest level has no prolongator
        assert prec.levels[-1].P_csr is None

        # apply() delegates to the recursive V-cycle. It must run and produce a
        # finite, non-trivial M^{-1} action.
        n = A1.shape[0]
        z = ti.field(ti.f64, shape=(n,))
        r = ti.field(ti.f64, shape=(n,))
        rng = np.random.default_rng(0)
        r.from_numpy(rng.standard_normal(n))
        prec.apply(z, r)
        z_host = z.to_numpy()
        assert np.all(np.isfinite(z_host)), "V-cycle apply produced non-finite output"
        assert np.linalg.norm(z_host) > 0.0, "V-cycle apply produced a zero correction"

    def test_galerkin_operators_symmetric(self):
        A1 = _spd_diffusion_2d(24)
        levels = build_hierarchy(A1, theta=0.08, max_coarse=16)
        for l, lvl in enumerate(levels):
            A_l = lvl.A_csr
            asym = _csr_fro_norm((A_l - A_l.T).tocsr())
            nrm = _csr_fro_norm(A_l)
            rel = asym / nrm if nrm > 0 else asym
            assert rel < 1e-12, f"level {l}: A_l not symmetric (rel {rel:.2e})"

    def test_on_device_spmv_matches_scipy(self):
        A1 = _spd_diffusion_2d(20)
        levels = build_hierarchy(A1, theta=0.08, max_coarse=16)
        rng = np.random.default_rng(3)
        for lvl in levels:
            n = lvl.ndof
            x_host = rng.standard_normal(n)
            x = ti.field(ti.f64, shape=(n,))
            out = ti.field(ti.f64, shape=(n,))
            x.from_numpy(x_host.copy())
            lvl.matvec(out, x)
            ref = lvl.A_csr @ x_host
            got = out.to_numpy()
            rel = np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1.0)
            assert rel < 1e-12, f"on-device SpMV mismatch (rel {rel:.2e})"
            # input field must be untouched (no in-place mutation of caller buffer)
            assert np.array_equal(x.to_numpy(), x_host), "matvec mutated its input x"

    def test_degenerate_already_tiny_operator(self):
        A = _n_csr(8)
        levels = build_hierarchy(A, theta=0.08, max_coarse=32)
        assert len(levels) == 1
        assert levels[0].P_csr is None
        assert levels[0].ndof == 8

    def test_degenerate_no_offdiagonal_coupling(self):
        n = 64
        A = sp.diags([np.arange(1.0, n + 1.0)], offsets=[0], shape=(n, n), format="csr")
        levels = build_hierarchy(A, theta=0.08, max_coarse=16, min_coarsening=0.9)
        # No coupling -> aggregation cannot shrink -> bail to a single level.
        assert len(levels) == 1
        assert levels[0].P_csr is None

    def test_setup_rejects_unassembled_sparse_a1(self):
        layout = LayoutSpec(ndim=1, dims=(4,), kind="scalar")
        prec = SmoothedAggregationAMGPreconditioner(layout, num_levels=5)
        with pytest.raises(TypeError):
            prec.setup(object())


# ---------------------------------------------------------------------------
# Deterministic fixed operators (reproduce exactly the golden-capture builders)
# ---------------------------------------------------------------------------


def _spd_diffusion_2d(m, contrast=20.0):
    """2-D variable-coefficient 5-point Laplacian on an m x m grid (SPD, scalar).

    Same builder as ``test_smoothed_aggregation_coarsening._spd_diffusion_2d``;
    reproduced here so the captured golden is regenerable from this file alone.
    """
    xs = np.linspace(0.0, 1.0, m)
    ys = np.linspace(0.0, 1.0, m)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    kfield = 1.0 + contrast * np.exp(-30.0 * ((gx - 0.4) ** 2 + (gy - 0.6) ** 2))

    def idx(i, j):
        return i * m + j

    n = m * m
    rows, cols, vals = [], [], []
    for i in range(m):
        for j in range(m):
            c = idx(i, j)
            diag = 1.0e-3
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ii, jj = i + di, j + dj
                if 0 <= ii < m and 0 <= jj < m:
                    kc = 0.5 * (kfield[i, j] + kfield[ii, jj])
                    rows.append(c)
                    cols.append(idx(ii, jj))
                    vals.append(-kc)
                    diag += kc
            rows.append(c)
            cols.append(c)
            vals.append(diag)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    A = 0.5 * (A + A.T)
    A.sort_indices()
    return A.tocsr()


def _block_spd(side=4, b=2, seed=7, off_scale=0.5, diag_floor=4.0):
    """Vector (elasticity-like) SPD operator, node-major x dim, block_size=b.

    A ``side x side`` node grid with nearest-neighbour symmetric ``b x b``
    coupling blocks (``off_scale``) and SPD diagonal blocks (``diag_floor``).
    Moderately diagonally dominant so the nodal block strength graph is genuinely
    non-trivial (some neighbours strong, some not) at theta=0.08.
    """
    rng = np.random.default_rng(seed)
    nn = side * side
    n = nn * b

    def nidx(i, j):
        return i * side + j

    rows, cols, vals = [], [], []

    def add_block(I, J, blk):
        for a in range(b):
            for c in range(b):
                rows.append(I * b + a)
                cols.append(J * b + c)
                vals.append(float(blk[a, c]))

    for i in range(side):
        for j in range(side):
            I = nidx(i, j)
            for di, dj in ((1, 0), (0, 1)):
                ii, jj = i + di, j + dj
                if 0 <= ii < side and 0 <= jj < side:
                    J = nidx(ii, jj)
                    o = off_scale * rng.standard_normal((b, b))
                    o = 0.5 * (o + o.T)
                    add_block(I, J, o)
                    add_block(J, I, o.T)
    for i in range(side):
        for j in range(side):
            I = nidx(i, j)
            d = rng.standard_normal((b, b))
            d = 0.5 * (d @ d.T) + diag_floor * np.eye(b)
            add_block(I, I, d)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    A = 0.5 * (A + A.T)
    A.sort_indices()
    return A.tocsr()


# ---------------------------------------------------------------------------
# Frozen scipy golden (captured from the original scipy implementation)
# ---------------------------------------------------------------------------

# Scalar: strength graph of _spd_diffusion_2d(6) (n=36) at theta=0.08.
# fmt: off
_SCALAR_THETA = 0.08


_S_INDPTR = [
    0, 2, 5, 8, 11, 14, 16, 19, 23, 27, 31, 35, 38, 41, 45, 49, 53, 57, 60, 63,
    67, 71, 75, 79, 82, 85, 89, 93, 97, 101, 104, 106, 109, 112, 115, 118, 120,
]


_S_INDICES = [
    1, 6, 0, 2, 7, 1, 3, 8, 2, 4, 9, 3, 5, 10, 4, 11, 0, 7, 12, 1, 6, 8, 13, 2,
    7, 9, 14, 3, 8, 10, 15, 4, 9, 11, 16, 5, 10, 17, 6, 13, 18, 7, 12, 14, 19,
    8, 13, 15, 20, 9, 14, 16, 21, 10, 15, 17, 22, 11, 16, 23, 12, 19, 24, 13,
    18, 20, 25, 14, 19, 21, 26, 15, 20, 22, 27, 16, 21, 23, 28, 17, 22, 29, 18,
    25, 30, 19, 24, 26, 31, 20, 25, 27, 32, 21, 26, 28, 33, 22, 27, 29, 34, 23,
    28, 35, 24, 31, 25, 30, 32, 26, 31, 33, 27, 32, 34, 28, 33, 35, 29, 34,
]


_AGG = [
    0, 0, 1, 1, 1, 2, 0, 3, 1, 1, 2, 2, 3, 3, 3, 4, 2, 2, 5, 3, 4, 4, 4, 6, 5,
    5, 7, 4, 6, 6, 5, 7, 7, 7, 6, 6,
]


# Vector: nodal block strength graph of _block_spd() (nnodes=16) at theta=0.08.
_BLOCK_SIZE = 2


_BLOCK_THETA = 0.08


_SB_INDPTR = [0, 1, 2, 4, 6, 7, 8, 11, 13, 14, 16, 20, 21, 22, 24, 26, 26]


_SB_INDICES = [
    1, 0, 3, 6, 2, 7, 5, 4, 2, 7, 10, 3, 6, 12, 10, 13, 6, 9, 11, 14, 10, 8, 9,
    14, 10, 13,
]


_AGGB = [0, 0, 1, 1, 2, 2, 1, 1, 3, 4, 4, 4, 3, 4, 4, 5]


# fmt: on


def _to_scipy(M):
    """Coerce a CSR-like (the scipy-free NpCSR the AMG functions now return, or a
    scipy CSR) to a sorted scipy CSR, so this test's scipy reference algebra
    (``.multiply`` / ``!=`` / fancy indexing) keeps working. Tests may still use
    scipy; only the AMG *source* must be scipy-free.
    """
    M = M.tocsr()
    M.sort_indices()
    if isinstance(M, sp.spmatrix):
        return M
    return sp.csr_matrix((M.data, M.indices, M.indptr), shape=tuple(M.shape))


def _sorted_csr(S):
    return _to_scipy(S)


class TestStrengthAggregationGolden:
    """Scipy-free strength-of-connection and greedy aggregation against frozen goldens."""

    def test_strength_graph_matches_scipy_reference(self):
        # --- scalar strength_of_connection vs frozen scipy golden ---
        A = _spd_diffusion_2d(6)
        S = _sorted_csr(strength_of_connection(A, _SCALAR_THETA))
        assert S.shape == (36, 36)
        # pattern: exact integer match (the symmetric sparsity pattern)
        assert S.indptr.tolist() == _S_INDPTR, "scalar strength indptr drifted"
        assert S.indices.tolist() == _S_INDICES, "scalar strength indices drifted"
        # values: boolean strength pattern -> all 1.0 to f64 tol
        np.testing.assert_allclose(S.data, 1.0, rtol=1e-10, atol=0.0)

        # --- block_strength_of_connection vs frozen scipy golden ---
        Ab = _block_spd()
        Sb = _sorted_csr(block_strength_of_connection(Ab, _BLOCK_SIZE, _BLOCK_THETA))
        assert Sb.shape == (16, 16)
        assert Sb.indptr.tolist() == _SB_INDPTR, "block strength indptr drifted"
        assert Sb.indices.tolist() == _SB_INDICES, "block strength indices drifted"
        np.testing.assert_allclose(Sb.data, 1.0, rtol=1e-10, atol=0.0)

    def test_aggregation_map_matches_scipy_reference(self):
        # scalar aggregation map
        A = _spd_diffusion_2d(6)
        S = strength_of_connection(A, _SCALAR_THETA)
        agg = aggregate(S)
        assert agg.dtype.kind == "i", "aggregation map must be an integer array"
        assert agg.tolist() == _AGG, "scalar aggregation map drifted (sweep order?)"

        # block (nodal) aggregation map
        Ab = _block_spd()
        Sb = block_strength_of_connection(Ab, _BLOCK_SIZE, _BLOCK_THETA)
        aggb = aggregate(Sb)
        assert aggb.tolist() == _AGGB, "block aggregation map drifted (sweep order?)"

    def test_aggregation_partitions_every_dof(self):
        for A, b in ((_spd_diffusion_2d(6), 1), (_block_spd(), 2)):
            S = block_strength_of_connection(A, b, _SCALAR_THETA)
            agg = aggregate(S)
            n = S.shape[0]
            # no DOF left unassigned
            assert np.all(agg >= 0), "some DOF left with agg == -1"
            # aggregate ids are a contiguous 0..n_agg-1 labelling
            n_agg = int(agg.max()) + 1
            assert set(agg.tolist()) == set(range(n_agg)), "aggregate ids not contiguous"
            # columns of the tentative prolongator partition the fine DOFs:
            # exactly one aggregate per DOF, and the aggregates are disjoint and
            # cover all DOFs (counts sum to n).
            counts = np.bincount(agg, minlength=n_agg)
            assert counts.sum() == n, "aggregate membership does not cover every DOF"
            assert np.all(counts >= 1), "an aggregate is empty (non-disjoint partition)"

    # ------------------------------------------------------------------
    # Failure / edge paths
    # ------------------------------------------------------------------

    def test_block_size_one_reduces_to_scalar(self):
        A = _spd_diffusion_2d(6)
        S_scalar = _sorted_csr(strength_of_connection(A, _SCALAR_THETA))
        S_block1 = _sorted_csr(block_strength_of_connection(A, 1, _SCALAR_THETA))
        assert S_block1.shape == S_scalar.shape
        assert (S_block1 != S_scalar).nnz == 0, "block_size=1 must equal scalar strength"

    def test_zero_diagonal_guard(self):
        # 4-node chain with one zero-diagonal node (node 1).
        diag = np.array([2.0, 0.0, 2.0, 2.0])
        A = sp.diags([diag], [0], shape=(4, 4), format="lil")
        A[0, 1] = A[1, 0] = -1.0
        A[1, 2] = A[2, 1] = -1.0
        A[2, 3] = A[3, 2] = -1.0
        A = A.tocsr()
        S = _to_scipy(strength_of_connection(A, 0.08))
        # node 1 (zero diagonal) must have no strong connections
        row1 = S.indices[S.indptr[1] : S.indptr[1 + 1]]
        assert row1.size == 0, "zero-diagonal node must have no strong connections"
        # symmetry of the strength pattern means no one is strongly connected TO it
        col1 = S[:, 1].tocsr()
        assert col1.nnz == 0, "no DOF may be strongly connected to a zero-diagonal node"
        agg = aggregate(S)
        assert np.all(agg >= 0), "zero-diagonal node left unaggregated"

    def test_empty_strength_graph_all_singletons(self):
        n = 8
        A = sp.diags([np.arange(1.0, n + 1.0)], [0], shape=(n, n), format="csr")
        S = strength_of_connection(A, 0.08)
        assert S.nnz == 0, "diagonal operator must have an empty strength graph"
        agg = aggregate(S)
        # every DOF is its own aggregate
        assert agg.tolist() == list(range(n)), "diagonal operator must give n singletons"
        assert int(agg.max()) + 1 == n

    def test_aggregate_accepts_numpy_csr_arrays(self):
        A = _spd_diffusion_2d(6)
        S = strength_of_connection(A, _SCALAR_THETA).tocsr()
        S.sort_indices()
        agg = aggregate(S)
        assert agg.tolist() == _AGG


# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Deterministic fixed operators (reproduce exactly the golden-capture builders)
# ---------------------------------------------------------------------------


def _block_spd_3d(side=3, b=3, seed=11, off_scale=0.4, diag_floor=6.0):
    """3-D elasticity-like SPD vector operator, block_size=3, with nodal coords.

    A ``side x side x side`` node grid (``nnodes = side**3``) in node-major x dim
    layout, nearest-neighbour symmetric ``3x3`` coupling blocks, SPD diagonal
    blocks.  Returns ``(A, coords)`` so :func:`rigid_body_modes` can build the
    full 6-mode rigid-body near-nullspace (3 translation + 3 rotation), the
    exact-reproduction fixture.
    """
    rng = np.random.default_rng(seed)
    nn = side**3
    n = nn * b

    def nidx(i, j, k):
        return (i * side + j) * side + k

    coords = np.zeros((nn, 3))
    for i in range(side):
        for j in range(side):
            for k in range(side):
                coords[nidx(i, j, k)] = (float(i), float(j), float(k))

    rows, cols, vals = [], [], []

    def add_block(I, J, blk):
        for a in range(b):
            for c in range(b):
                rows.append(I * b + a)
                cols.append(J * b + c)
                vals.append(float(blk[a, c]))

    for i in range(side):
        for j in range(side):
            for k in range(side):
                I = nidx(i, j, k)
                for di, dj, dk in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                    ii, jj, kk = i + di, j + dj, k + dk
                    if 0 <= ii < side and 0 <= jj < side and 0 <= kk < side:
                        J = nidx(ii, jj, kk)
                        o = off_scale * rng.standard_normal((b, b))
                        o = 0.5 * (o + o.T)
                        add_block(I, J, o)
                        add_block(J, I, o.T)
    for i in range(side):
        for j in range(side):
            for k in range(side):
                I = nidx(i, j, k)
                d = rng.standard_normal((b, b))
                d = 0.5 * (d @ d.T) + diag_floor * np.eye(b)
                add_block(I, I, d)
    A = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
    A = 0.5 * (A + A.T)
    A.sort_indices()
    return A.tocsr(), coords


# ---------------------------------------------------------------------------
# Frozen scipy golden
# ---------------------------------------------------------------------------
_THETA = 0.08


_OMEGA = 4.0 / 3.0


# fmt: off
# --- scalar tentative_prolongator T on _spd_diffusion_2d(6) (n=36, 8 aggregates).
# T has exactly one nonzero (=1.0) per row at column agg[i]; indptr is arange.
_TENT_INDICES = [
    0, 0, 1, 1, 1, 2, 0, 3, 1, 1, 2, 2, 3, 3, 3, 4, 2, 2, 5, 3, 4, 4, 4, 6, 5, 5,
    7, 4, 6, 6, 5, 7, 7, 7, 6, 6,
]


# --- scalar smooth_prolongator P on the same operator (block_size=1).
_SMOOTH_INDPTR = [
    0, 1, 4, 6, 7, 9, 11, 13, 16, 18, 21, 23, 24, 27, 28, 31, 35, 37, 39, 41, 44,
    47, 48, 51, 54, 55, 58, 61, 64, 66, 67, 69, 71, 72, 75, 77, 78,
]


_SMOOTH_INDICES = [
    0, 0, 1, 3, 0, 1, 1, 1, 2, 1, 2, 0, 3, 0, 1, 3, 1, 3, 1, 2, 4, 1, 2, 2, 0, 3,
    5, 3, 1, 3, 4, 1, 2, 3, 4, 2, 4, 2, 6, 3, 5, 3, 4, 5, 3, 4, 7, 4, 2, 4, 6, 2,
    4, 6, 5, 3, 5, 7, 4, 5, 7, 4, 6, 7, 4, 6, 6, 5, 7, 5, 7, 7, 4, 6, 7, 6, 7, 6,
]


_SMOOTH_DATA = [
    0.999666953790799, 0.5518700664224456, 0.22395576958981164, 0.22395576958981167,
    0.1681580298384423, 0.8316779879084945, 0.9998943367670002, 0.514869677441301,
    0.4849663403056357, 0.3331738567948011, 0.6665012428733417, 0.5536431772322953,
    0.4461365208822155, 0.2685245207850032, 0.25302494396290354, 0.47831956772686957,
    0.6666393675637323, 0.3333119814851918, 0.5483522460128458, 0.11735171994876001,
    0.33427217780383645, 0.33331198148519187, 0.6666393675637323, 0.9998360177469368,
    0.21622651779321508, 0.5673307952750983, 0.21622651779321508, 0.9999098105198582,
    0.11735171994876005, 0.4310005260640858, 0.45162389775259637, 0.16666517985296841,
    0.1666651798529684, 0.16666517985296844, 0.49999256593150887, 0.5483522460128457,
    0.4516238977525965, 0.8829161572796832, 0.11697817948731715, 0.4461365208822155,
    0.5536431772322953, 0.47831956772686957, 0.2530249439629033, 0.2685245207850031,
    0.33331198148519187, 0.5726473329071793, 0.09399203465655297, 0.9999761437654423,
    0.23931994682863886, 0.5726473329071793, 0.18798406931310602, 0.18154229136276048,
    0.3168083104671933, 0.5014854159169828, 0.9997779048896329, 0.16866538488711882,
    0.4979160696475313, 0.33325406845610955, 0.39801712561123254, 0.13430258825609348,
    0.4675493186074503, 0.7025847262421805, 0.09984741992458054, 0.197477664353097,
    0.3980171256112324, 0.6018519068635437, 0.999781605602069, 0.6664971084584403,
    0.33316972237989984, 0.44434138958935193, 0.5554365153002809, 0.9997796981145108,
    0.2340034091965577, 0.2162265177932151, 0.5495539038717556, 0.779419336318981,
    0.2203603617955298, 0.999666953790799,
]


# --- 3-D block_size=3 nullspace tentative T on _block_spd_3d() (n=81 dof).
# Frozen aggregation, T pattern + data, and coarse near-nullspace B_coarse.  The
# T values + B_coarse pin the per-aggregate QR sign convention (the named risk).
_AGG3 = [
    0, 1, 2, 0, 3, 3, 0, 3, 4, 5, 6, 7, 0, 8, 3, 8, 8, 3, 9, 10, 11, 12, 13, 13,
    12, 8, 14,
]


_TENT3_SHAPE = (81, 60)


_TENT3_INDPTR = [
    0, 3, 6, 9, 10, 11, 12, 13, 14, 15, 18, 21, 24, 28, 32, 35, 39, 43, 46, 49,
    52, 55, 59, 63, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 81, 84,
    87, 91, 95, 98, 102, 106, 109, 113, 117, 120, 124, 128, 131, 135, 139, 142,
    143, 144, 145, 146, 147, 148, 149, 150, 151, 154, 157, 159, 162, 164, 167,
    170, 172, 175, 178, 181, 183, 187, 191, 194, 195, 196, 197,
]


_TENT3_INDICES = [
    0, 3, 5, 1, 3, 5, 2, 4, 5, 6, 7, 8, 9, 10, 11, 0, 3, 5, 1, 3, 5, 2, 4, 5, 12,
    15, 16, 17, 13, 15, 16, 17, 14, 16, 17, 12, 15, 16, 17, 13, 15, 16, 17, 14,
    16, 17, 0, 3, 5, 1, 3, 5, 2, 4, 5, 12, 15, 16, 17, 13, 15, 16, 17, 14, 16,
    17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 0, 3, 5, 1, 3, 5, 2, 4,
    5, 30, 33, 34, 35, 31, 33, 34, 35, 32, 34, 35, 12, 15, 16, 17, 13, 15, 16,
    17, 14, 16, 17, 30, 33, 34, 35, 31, 33, 34, 35, 32, 34, 35, 30, 33, 34, 35,
    31, 33, 34, 35, 32, 34, 35, 12, 15, 16, 17, 13, 15, 16, 17, 14, 16, 17, 36,
    37, 38, 39, 40, 41, 42, 43, 44, 45, 48, 50, 46, 48, 50, 47, 49, 51, 55, 56,
    52, 54, 53, 55, 56, 51, 55, 56, 52, 54, 53, 55, 56, 45, 48, 50, 46, 48, 50,
    47, 49, 30, 33, 34, 35, 31, 33, 34, 35, 32, 34, 35, 57, 58, 59,
]


_TENT3_DATA = [
    -0.5, 0.6030226891555275, 7.68586230380907e-18, -0.5, -0.15075567228888176,
    -4.268382897607638e-17, -0.5, 0.2886751345948128, 0.7071067811865474, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0, -0.5, 5.551115123125783e-17, -5.806666822128379e-18,
    -0.5, -0.15075567228888187, 6.833847348643927e-17, -0.5, 0.288675134594813,
    8.326672684688674e-17, -0.44721359549995787, -0.25819888974716126,
    0.41024184123315405, 0.06714647604670963, -0.44721359549995787,
    0.25819888974716104, -0.02159167585437642, 0.32134384965211044,
    -0.44721359549995787, -0.25910011025251817, -0.25899355046587996,
    -0.44721359549995787, -0.2581988897471612, -0.23750843439814204,
    0.10551589093054359, -0.44721359549995787, 0.25819888974716115,
    -0.021591675854376546, -0.36450944139642366, -0.44721359549995787,
    -0.2591001102525183, -0.25899355046587996, -0.5, -0.6030226891555275,
    -3.040528846106368e-18, -0.5, -0.15075567228888187, -1.492825336044747e-17,
    -0.5, 0.288675134594813, -0.7071067811865474, -0.44721359549995787,
    0.3872983346207418, 0.35626265159721265, -0.15827383639581558,
    -0.44721359549995787, 0.25819888974716115, -0.021591675854376463,
    0.3213438496521102, -0.44721359549995787, -0.2591001102525183,
    0.42685974058265413, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, -0.5, -2.7755575615628914e-17, 1.1613333644256757e-18, -0.5,
    0.45226701686664544, -1.0726391149915427e-17, -0.5, -0.8660254037844388,
    -8.326672684688674e-17, -0.5, 0.6123724356957945, -0.10350983390135324,
    -0.11952286093343932, -0.5, -0.20412414523193156, -0.03450327796711772,
    0.23904572186687867, -0.5, -0.2070196678027063, 0.5976143046671967,
    -0.44721359549995787, -0.25819888974716115, -0.23750843439814182,
    0.10551589093054374, -0.44721359549995787, -0.38729833462074176,
    0.03238751378156472, -0.13908912895389855, -0.44721359549995787,
    0.3886501653787774, -0.297362965349714, -0.5, -0.20412414523193162,
    0.5865557254410011, 0.11952286093343926, -0.5, -0.2041241452319315,
    -0.03450327796711765, -0.5976143046671968, -0.5, -0.20701966780270625,
    -0.2390457218668787, -0.5, -0.20412414523193156, -0.24152294576982392,
    4.163336342344337e-17, -0.5, -0.2041241452319315, -0.034503277967117704,
    0.23904572186687872, -0.5, -0.20701966780270625, -0.2390457218668787,
    -0.44721359549995787, 0.3872983346207418, -0.29148762403408307,
    -0.11990442151198144, -0.44721359549995787, -0.38729833462074176,
    0.03238751378156472, -0.13908912895389855, -0.44721359549995787,
    0.3886501653787774, 0.38849032569881997, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, -0.7071067811865472, 0.7071067811865475, 2.029307271513905e-17,
    -0.7071067811865472, -2.029307271513905e-17, 0.7071067811865475,
    -0.7071067811865472, 0.7071067811865475, -0.7071067811865472,
    -0.7071067811865475, -2.029307271513905e-17, -0.7071067811865472,
    0.7071067811865475, -0.7071067811865472, 2.029307271513905e-17,
    -0.7071067811865475, -0.7071067811865475, 0.7071067811865476,
    2.029307271513905e-17, -0.7071067811865475, -0.7071067811865476,
    -0.7071067811865475, -2.029307271513905e-17, 0.7071067811865476,
    -0.7071067811865475, -0.7071067811865476, -2.029307271513905e-17,
    -0.7071067811865475, 2.029307271513905e-17, -0.7071067811865476,
    -0.7071067811865475, -0.7071067811865476, -0.5, -0.20412414523193156,
    -0.24152294576982392, 4.163336342344337e-17, -0.5, 0.6123724356957946,
    0.10350983390135306, 0.1195228609334393, -0.5, 0.6210590034081187,
    -0.11952286093343942, 1.0, 1.0, 1.0,
]


# coarse near-nullspace B_coarse (60 x 6), the R factors stacked per aggregate.
_BCOARSE3_SHAPE = (60, 6)


_BCOARSE3 = [
    -2.0, 0.0, 0.0, -1.1102230246251565e-16, -2.0, 0.0, 0.0, -2.0, 0.0,
    1.4999999999999998, 0.0, -2.0, 0.0, 0.0, -2.0, 0.0, 1.4999999999999998,
    1.1102230246251565e-16, 0.0, 0.0, 0.0, 1.6583123951776997, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, -0.8660254037844386, 2.220446049250313e-16, 0.0, 0.0, 0.0, 0.0, 0.0,
    -1.4142135623730954, 1.0, 0.0, 0.0, 1.0, -0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0,
    -0.0, 0.0, 0.0, 1.0, 0.0, -1.0, -1.0, 1.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 1.0,
    0.0, -1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, -1.0, -2.23606797749979, 0.0,
    0.0, 0.8944271909999157, 1.3416407864998736, 0.0, 0.0, -2.23606797749979, 0.0,
    1.3416407864998738, 0.0, 1.3416407864998736, 0.0, 0.0, -2.23606797749979, 0.0,
    1.3416407864998738, -0.8944271909999157, 0.0, 0.0, 0.0, -1.5491933384829666,
    0.12909944487358055, 0.5163977794943223, 0.0, 0.0, 0.0, 0.0,
    1.5438048235879216, 0.08636670341750616, 0.0, 0.0, 0.0, 0.0, 0.0,
    1.458037765585695, 1.0, 0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0,
    -1.0, 0.0, 0.0, 1.0, 0.0, -1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0,
    0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, 1.0, -0.0,
    0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 1.0, 0.0,
    0.0, 1.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0,
    -1.0, -2.0, 0.0, 0.0, 1.5, -0.5, 0.0, 0.0, -2.0, 0.0, -0.5, 0.0, -0.5, 0.0,
    0.0, -2.0, 0.0, -0.5, -1.5, 0.0, 0.0, 0.0, 1.224744871391589,
    -0.20412414523193165, -0.20412414523193154, 0.0, 0.0, 0.0, 0.0,
    1.2076147288491201, 0.17251638983558848, 0.0, 0.0, 0.0, 0.0, 0.0,
    -1.1952286093343938, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0,
    1.0, 0.0, 0.0, 1.0, 0.0, 1.0, -1.0, 1.0, 0.0, 0.0, 1.0, -0.0, 0.0, 0.0, 1.0,
    0.0, 1.0, 0.0, -0.0, 0.0, 0.0, 1.0, 0.0, 1.0, -1.0, 1.0, 0.0, 0.0, 1.0, -1.0,
    0.0, 0.0, 1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 1.0, -1.0,
    -1.4142135623730951, 0.0, 0.0, 0.7071067811865475, -1.4142135623730947, 0.0,
    0.0, -1.4142135623730951, 0.0, -1.4142135623730947, 0.0, -1.4142135623730947,
    0.0, 0.0, -1.4142135623730951, 0.0, -1.4142135623730947, -0.7071067811865475,
    0.0, 0.0, 0.0, 0.7071067811865476, -2.0293072715139053e-17,
    5.823855903784332e-34, 0.0, 0.0, 0.0, 0.0, -2.0293072715139053e-17,
    -0.7071067811865476, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.4142135623730951, 0.0,
    0.0, -0.0, 0.7071067811865475, 0.0, 0.0, -1.4142135623730951, 0.0,
    -1.4142135623730947, 0.0, 0.7071067811865475, 0.0, 0.0, -1.4142135623730951,
    0.0, -1.4142135623730947, 0.0, 0.0, 0.0, 0.0, -2.0293072715139053e-17, 0.0,
    0.7071067811865476, 0.0, 0.0, 0.0, 0.0, -0.7071067811865476, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, -1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0,
    -1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0,
]


# smooth_prolongator P on the 3-D nullspace (pattern asserted exactly; data tol).
_SMOOTH3_NNZ = 480


_SMOOTH3_INDPTR = [
    0, 6, 12, 18, 19, 20, 21, 22, 23, 24, 36, 48, 60, 72, 84, 96, 102, 108, 114,
    126, 138, 150, 162, 174, 186, 187, 188, 189, 190, 191, 192, 193, 194, 195,
    196, 197, 198, 204, 210, 216, 222, 228, 234, 246, 258, 270, 276, 282, 288,
    300, 312, 324, 336, 348, 360, 361, 362, 363, 364, 365, 366, 367, 368, 369,
    375, 381, 387, 393, 399, 405, 417, 429, 441, 447, 453, 459, 465, 471, 477,
    478, 479, 480,
]


# --- block_size=2 translation-only fallback (coords=None) on _block_spd().
_TENT_NS2_SHAPE = (32, 12)


_TENT_NS2_INDPTR = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
]


_TENT_NS2_INDICES = [
    0, 1, 0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 2, 3, 2, 3, 6, 7, 8, 9, 8, 9, 8, 9, 6, 7,
    8, 9, 8, 9, 10, 11,
]


_TENT_NS2_DATA = [
    -0.7071067811865472, -0.7071067811865472, -0.7071067811865475,
    -0.7071067811865475, -0.5, -0.5, -0.5, -0.5, -0.7071067811865472,
    -0.7071067811865472, -0.7071067811865475, -0.7071067811865475, -0.5, -0.5,
    -0.5, -0.5, -0.7071067811865472, -0.7071067811865472, -0.44721359549995787,
    -0.44721359549995787, -0.44721359549995787, -0.44721359549995787,
    -0.44721359549995787, -0.44721359549995787, -0.7071067811865475,
    -0.7071067811865475, -0.44721359549995787, -0.44721359549995787,
    -0.44721359549995787, -0.44721359549995787, 1.0, 1.0,
]




_BCOARSE2 = [
    -1.4142135623730951, 0.0, 0.0, -1.4142135623730951, -2.0, 0.0, 0.0, -2.0,
    -1.4142135623730951, 0.0, 0.0, -1.4142135623730951, -1.4142135623730951, 0.0,
    0.0, -1.4142135623730951, -2.23606797749979, 0.0, 0.0, -2.23606797749979,
    1.0, 0.0, 0.0, 1.0,
]


# fmt: on


class TestProlongatorNullspaceGolden:
    """Prolongator golden match, near-nullspace exact reproduction and the translation-only fallback."""

    def test_tentative_prolongator_matches_scipy_reference(self):
        # --- scalar tentative_prolongator vs frozen scipy golden ---
        A = _spd_diffusion_2d(6)
        S = strength_of_connection(A, _THETA)
        agg = aggregate(S)
        T = _sorted_csr(tentative_prolongator(agg))
        assert T.shape == (36, 8)
        # exactly one nonzero per row -> indptr is arange(n+1)
        assert T.indptr.tolist() == list(range(37)), "scalar tentative indptr drifted"
        assert T.indices.tolist() == _TENT_INDICES, "scalar tentative indices drifted"
        np.testing.assert_allclose(T.data, 1.0, rtol=1e-10, atol=0.0)

        # --- 3-D block_size=3 near-nullspace tentative vs frozen scipy golden ---
        A3, coords3 = _block_spd_3d()
        B3 = rigid_body_modes(coords3, coords3.shape[0], 3)
        assert B3.shape == (81, 6), "3-D rigid-body near-nullspace must have 6 modes"
        S3 = block_strength_of_connection(A3, 3, _THETA)
        agg3 = aggregate(S3)
        assert agg3.tolist() == _AGG3, "3-D nodal aggregation map drifted"
        T3, B_coarse3 = tentative_prolongator_nullspace(agg3, B3, 3)
        T3s = _sorted_csr(T3)
        assert T3s.shape == _TENT3_SHAPE
        # Compare densely, not by stored pattern: the per-aggregate Householder
        # QR leaves entries that are zero in exact arithmetic as either 0.0 or
        # ~1e-17 depending on the LAPACK build (the golden itself stores
        # 7.7e-18 and -5.8e-18 entries from Accelerate; OpenBLAS on the x86-64
        # CI runner stores others), and tentative_prolongator_nullspace keeps
        # every nonzero, so indptr/indices pin rounding noise. The QR is also
        # unique only up to a gauge that differs between LAPACK builds:
        # - full-rank aggregate: each Q column up to sign (Q D, D R), so D is
        #   taken from the golden and T D, D B_coarse are compared;
        # - rank-deficient aggregate (2 nodes: 6 rigid modes, rank 5): the Q
        #   columns are any orthonormal basis, so only the gauge-free
        #   invariants Q^T Q = I, Q R = B_a and R^T R = B_a^T B_a are pinned.
        golden3 = sp.csr_matrix(
            (np.array(_TENT3_DATA), np.array(_TENT3_INDICES), np.array(_TENT3_INDPTR)),
            shape=_TENT3_SHAPE,
        ).toarray()
        golden_Bc3 = np.array(_BCOARSE3).reshape(_BCOARSE3_SHAPE)
        assert B_coarse3.shape == _BCOARSE3_SHAPE
        T3d = T3s.toarray()
        n_modes = B3.shape[1]
        col = 0
        for a in range(int(agg3.max()) + 1):
            nodes = np.flatnonzero(agg3 == a)
            dofs = (nodes[:, None] * 3 + np.arange(3)[None, :]).reshape(-1)
            cols = np.arange(col, col + min(dofs.size, n_modes))
            col = cols[-1] + 1
            others = np.setdiff1d(np.arange(T3d.shape[0]), dofs)
            assert np.all(np.abs(T3d[np.ix_(others, cols)]) <= 1e-12), f"aggregate {a} T leaks"
            Q, R = T3d[np.ix_(dofs, cols)], B_coarse3[cols]
            gQ, gR = golden3[np.ix_(dofs, cols)], golden_Bc3[cols]
            if np.linalg.matrix_rank(B3[dofs]) == cols.size:
                gauge = np.sign(np.einsum("ij,ij->j", Q, gQ))
                np.testing.assert_allclose(
                    Q * gauge[None, :],
                    gQ,
                    rtol=1e-10,
                    atol=1e-12,
                    err_msg=f"3-D tentative T drifted from the scipy golden (aggregate {a})",
                )
                np.testing.assert_allclose(
                    R * gauge[:, None],
                    gR,
                    rtol=1e-10,
                    atol=1e-12,
                    err_msg=f"3-D B_coarse drifted from the scipy golden (aggregate {a})",
                )
            else:
                np.testing.assert_allclose(Q.T @ Q, np.eye(cols.size), atol=1e-12)
                np.testing.assert_allclose(Q @ R, B3[dofs], atol=1e-12)
                np.testing.assert_allclose(R.T @ R, gR.T @ gR, rtol=1e-10, atol=1e-12)
        assert col == _TENT3_SHAPE[1], "coarse column count drifted"

    def test_smoothed_prolongator_matches_scipy_reference(self):
        # --- scalar smoothed prolongator vs frozen scipy golden ---
        A = _spd_diffusion_2d(6)
        S = strength_of_connection(A, _THETA)
        agg = aggregate(S)
        T = tentative_prolongator(agg)
        P = _sorted_csr(smooth_prolongator(A, S, T, _OMEGA, block_size=1))
        assert P.shape == (36, 8)
        assert P.indptr.tolist() == _SMOOTH_INDPTR, "scalar smoothed P indptr drifted"
        assert P.indices.tolist() == _SMOOTH_INDICES, "scalar smoothed P indices drifted"
        np.testing.assert_allclose(
            P.data,
            np.array(_SMOOTH_DATA),
            rtol=1e-10,
            atol=1e-12,
            err_msg="scalar smoothed prolongator values drifted from the scipy golden",
        )

        # --- 3-D vector (block_size=3) smoothed prolongator: pattern exact ---
        # The DOF-level block-mask expansion + per-block lumping path is what the
        # block_size>1 branch exercises (was sp.kron); the pattern pins it.
        A3, coords3 = _block_spd_3d()
        B3 = rigid_body_modes(coords3, coords3.shape[0], 3)
        S3 = block_strength_of_connection(A3, 3, _THETA)
        agg3 = aggregate(S3)
        T3, _ = tentative_prolongator_nullspace(agg3, B3, 3)
        P3 = _sorted_csr(smooth_prolongator(A3, S3, T3, _OMEGA, block_size=3))
        assert P3.nnz == _SMOOTH3_NNZ, "3-D smoothed P nnz drifted"
        assert P3.indptr.tolist() == _SMOOTH3_INDPTR, "3-D smoothed P indptr drifted"
        assert np.all(np.isfinite(P3.data)), "3-D smoothed P has non-finite entries"

    def test_block_size1_smooth_filter_preserves_row_sums(self):
        A = _spd_diffusion_2d(8)
        S = strength_of_connection(A, _THETA)
        agg = aggregate(S)
        T = tentative_prolongator(agg)
        # omega_factor -> 0 gives P == T (no smoothing); a positive factor must
        # still leave finite, non-degenerate columns.  The row-sum conservation
        # is the load-bearing invariant; verify it by comparing the smoothed P
        # against an independent scipy reconstruction of the same math.
        P = _to_scipy(smooth_prolongator(A, S, T, _OMEGA, block_size=1))
        # Independent reference: A_filt from scipy ops (the scipy recipe).
        # Coerce the now-NpCSR S / T returns to scipy for the scipy reference math.
        S = _to_scipy(S)
        T = _to_scipy(T)
        Smask = S.astype(bool).tocsr()
        A_strong = A.multiply(Smask).tocsr()
        row_sum_all = np.asarray(A.sum(axis=1)).ravel()
        row_sum_strong = np.asarray(A_strong.sum(axis=1)).ravel()
        filt_diag = row_sum_all - row_sum_strong
        A_filt_ref = (A_strong + sp.diags(filt_diag)).tocsr()
        # Row sums of A_filt must equal row sums of A (lumping conserves mass).
        np.testing.assert_allclose(
            np.asarray(A_filt_ref.sum(axis=1)).ravel(),
            row_sum_all,
            rtol=1e-12,
            atol=1e-12,
        )
        # And the public P must equal the reference recipe to f64 tol.
        d = A_filt_ref.diagonal()
        d_safe = np.where(np.abs(d) > 0.0, d, 1.0)
        dinv = 1.0 / d_safe
        abs_row_sum = np.asarray(np.abs(A_filt_ref).sum(axis=1)).ravel()
        rho = float(np.max(np.abs(dinv) * abs_row_sum))
        omega = _OMEGA / rho
        P_ref = (T - omega * sp.diags(dinv) @ (A_filt_ref @ T)).tocsr()
        diff = (P - P_ref).tocsr()
        diff.eliminate_zeros()
        rel = sp.linalg.norm(diff) / max(sp.linalg.norm(P_ref), 1.0)
        assert rel < 1e-10, (
            f"ported smooth_prolongator drifted from the scipy recipe (rel {rel:.2e})"
        )

    def test_rigid_body_exact_reproduction_and_fallback(self, caplog):
        # --- exact reproduction: 6 modes in 3-D (3 translation + 3 rotation) ---
        A3, coords3 = _block_spd_3d()
        B3 = rigid_body_modes(coords3, coords3.shape[0], 3)
        assert B3.shape[1] == 6, "must build all 6 rigid-body modes from coords"
        S3 = block_strength_of_connection(A3, 3, _THETA)
        agg3 = aggregate(S3)
        T3, B_coarse3 = tentative_prolongator_nullspace(agg3, B3, 3)
        T3 = _to_scipy(T3)  # NpCSR -> scipy for sparse @ dense reference algebra
        # The SA partition-of-unity-with-nullspace contract: T @ B_coarse == B.
        repro = (T3 @ B_coarse3) - B3
        resid = float(np.abs(repro).max())
        assert resid < 1e-12, (
            f"exact-reproduction FAILED: max|T@B_coarse - B| = {resid:.3e} "
            f"(the 6-mode rigid-body near-nullspace is not reproduced)"
        )
        # T's columns are orthonormal per aggregate (QR) -> T^T T == I on the
        # coarse space (a stronger orthonormality check than the residual alone).
        TtT = (T3.T @ T3).toarray()
        np.testing.assert_allclose(
            TtT,
            np.eye(T3.shape[1]),
            rtol=0.0,
            atol=1e-10,
            err_msg="tentative T columns are not orthonormal (per-aggregate QR broke)",
        )

        # --- translation-only fallback: coords=None logs a WARNING + reproduces ---
        with caplog.at_level(logging.WARNING, logger="tisolvers.linear.smoothed_aggregation"):
            B_fb = rigid_body_modes(None, coords3.shape[0], 3)
        assert B_fb.shape[1] == 3, "fallback must keep only the 3 translation modes"
        # honest log: a WARNING (correctness-weakening fallback), not silent.
        assert any(
            "translation modes only" in rec.message and rec.levelno == logging.WARNING
            for rec in caplog.records
        ), "translation-only fallback must emit a WARNING log (no silent degradation)"
        # the 3 translation modes must still be reproduced exactly.
        T3_fb, Bc_fb = tentative_prolongator_nullspace(agg3, B_fb, 3)
        T3_fb = _to_scipy(T3_fb)  # NpCSR -> scipy for sparse @ dense
        resid_fb = float(np.abs((T3_fb @ Bc_fb) - B_fb).max())
        assert resid_fb < 1e-12, f"translation-only fallback reproduction FAILED: {resid_fb:.3e}"

        # --- block_size=2 fallback golden (pattern + values + reproduction) ---
        Ab = _block_spd()
        with caplog.at_level(logging.WARNING, logger="tisolvers.linear.smoothed_aggregation"):
            Bb = rigid_body_modes(None, 16, 2)
        assert Bb.shape == (32, 2)
        Sb = block_strength_of_connection(Ab, 2, _THETA)
        aggb = aggregate(Sb)
        Tb, Bcb = tentative_prolongator_nullspace(aggb, Bb, 2)
        Tb = _to_scipy(Tb)  # NpCSR -> scipy for the sparse @ dense reproduction
        Tbs = _sorted_csr(Tb)
        assert Tbs.shape == _TENT_NS2_SHAPE
        assert Tbs.indptr.tolist() == _TENT_NS2_INDPTR, "fallback T indptr drifted"
        assert Tbs.indices.tolist() == _TENT_NS2_INDICES, "fallback T indices drifted"
        np.testing.assert_allclose(
            Tbs.data,
            np.array(_TENT_NS2_DATA),
            rtol=1e-10,
            atol=1e-12,
            err_msg="block_size=2 fallback T values drifted",
        )
        np.testing.assert_allclose(
            Bcb.ravel(),
            np.array(_BCOARSE2),
            rtol=1e-10,
            atol=1e-12,
            err_msg="block_size=2 fallback B_coarse drifted",
        )
        assert float(np.abs((Tb @ Bcb) - Bb).max()) < 1e-12

    # ------------------------------------------------------------------
    # Failure / edge paths
    # ------------------------------------------------------------------

    def test_tiny_aggregate_rank_deficient_qr(self):
        # 2 nodes, block_size=1, but 3 near-nullspace modes -> each singleton
        # aggregate has 1 DOF < 3 modes -> rank trimmed to 1.
        agg = np.array([0, 1], dtype=np.int64)
        # 3 columns, but each aggregate sees only its single row.
        B = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        T, B_coarse = tentative_prolongator_nullspace(agg, B, 1)
        T = _to_scipy(T)  # NpCSR -> scipy for sparse @ dense / T^T T reference algebra
        # each singleton aggregate contributes exactly rank=1 coarse column.
        assert T.shape == (2, 2), f"expected 2 coarse cols (rank-1 each), got {T.shape}"
        # exact reproduction must still hold despite rank deficiency.
        resid = float(np.abs((T @ B_coarse) - B).max())
        assert resid < 1e-12, f"rank-deficient aggregate broke reproduction: {resid:.3e}"
        # orthonormal columns (each |Q column| == 1).
        TtT = (T.T @ T).toarray()
        np.testing.assert_allclose(TtT, np.eye(2), atol=1e-12)

    def test_single_aggregate_whole_operator(self):
        nnodes = 4
        b = 1
        agg = np.zeros(nnodes, dtype=np.int64)  # all nodes -> aggregate 0
        rng = np.random.default_rng(0)
        B = rng.standard_normal((nnodes * b, 2))
        T, B_coarse = tentative_prolongator_nullspace(agg, B, b)
        T = _to_scipy(T)  # NpCSR -> scipy for sparse @ dense reproduction
        # one aggregate, B has 2 modes and 4 rows -> rank 2 -> 2 coarse columns.
        assert T.shape == (4, 2)
        np.testing.assert_allclose((T @ B_coarse), B, rtol=1e-10, atol=1e-12)

    def test_block_size1_nullspace_matches_constant_aggregate(self):
        # 6 DOFs, two aggregates of size 3 and 3.
        agg = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
        B = np.ones((6, 1))  # the single constant mode
        T, B_coarse = tentative_prolongator_nullspace(agg, B, 1)
        T = _to_scipy(T)  # NpCSR -> scipy for sparse @ dense reproduction
        Td = T.toarray()
        # each aggregate column has 1/sqrt(3) on its 3 member rows.
        expected = 1.0 / np.sqrt(3.0)
        nz = Td[Td != 0.0]
        np.testing.assert_allclose(np.abs(nz), expected, rtol=1e-12)
        # reproduction: T @ B_coarse == B (the constant is reproduced).
        np.testing.assert_allclose((T @ B_coarse), B, rtol=1e-10, atol=1e-12)

    def test_rigid_body_modes_translation_layout(self):
        coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        B = rigid_body_modes(coords, 3, 3)
        assert B.shape == (9, 6)
        # translation modes: component c is 1 on every node's dof c, else 0.
        for c in range(3):
            tcol = B[:, c]
            assert np.allclose(tcol[c::3], 1.0), f"translation mode {c} not unit"
            others = np.delete(np.arange(9), np.arange(c, 9, 3))
            assert np.allclose(tcol[others], 0.0), f"translation mode {c} leaked"
        # rotation modes (cols 3..5) are centred -> their per-component mean is 0.
        for col in range(3, 6):
            mode = B[:, col].reshape(3, 3)
            np.testing.assert_allclose(mode.mean(axis=0), 0.0, atol=1e-12)

    def test_rigid_body_modes_bad_coords_shape_raises(self):
        with pytest.raises(ValueError, match="coords must have shape"):
            rigid_body_modes(np.zeros((5, 3)), nnodes=4, dim=3)

    def test_smooth_prolongator_missing_diagonal_row(self):
        # 4-node chain whose node-1 diagonal is NOT stored (A[1,1] absent).
        A = sp.lil_matrix((4, 4))
        A[0, 0] = 2.0
        A[0, 1] = -1.0
        A[1, 0] = -1.0
        A[1, 2] = -1.0  # row 1: no diagonal entry in the pattern
        A[2, 1] = -1.0
        A[2, 2] = 2.0
        A[2, 3] = -1.0
        A[3, 2] = -1.0
        A[3, 3] = 2.0
        A = A.tocsr()
        assert 1 not in A[1].indices, "fixture must have a structurally-absent diagonal"

        S = strength_of_connection(A, _THETA)
        agg = aggregate(S)
        T = tentative_prolongator(agg)
        P = _to_scipy(smooth_prolongator(A, S, T, _OMEGA, block_size=1))
        assert np.all(np.isfinite(P.toarray())), "non-finite P on missing-diagonal operator"

        # Independent scipy recipe (the reference math).  Coerce the
        # now-NpCSR S / T returns to scipy for the scipy reference algebra.
        S = _to_scipy(S)
        T = _to_scipy(T)
        Smask = S.astype(bool).tocsr()
        A_strong = A.multiply(Smask).tocsr()
        row_sum_all = np.asarray(A.sum(axis=1)).ravel()
        row_sum_strong = np.asarray(A_strong.sum(axis=1)).ravel()
        filt_diag = row_sum_all - row_sum_strong
        A_filt_ref = (A_strong + sp.diags(filt_diag)).tocsr()
        d = A_filt_ref.diagonal()
        d_safe = np.where(np.abs(d) > 0.0, d, 1.0)
        dinv = 1.0 / d_safe
        abs_row_sum = np.asarray(np.abs(A_filt_ref).sum(axis=1)).ravel()
        rho = float(np.max(np.abs(dinv) * abs_row_sum))
        omega = _OMEGA / rho
        P_ref = (T - omega * sp.diags(dinv) @ (A_filt_ref @ T)).tocsr()
        diff = (P - P_ref).tocsr()
        diff.eliminate_zeros()
        rel = sp.linalg.norm(diff) / max(sp.linalg.norm(P_ref), 1.0)
        assert rel < 1e-10, f"missing-diagonal smooth drifted from scipy recipe (rel {rel:.2e})"
