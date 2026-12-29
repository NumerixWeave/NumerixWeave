"""Smoothed aggregation by node on every level for 3-D elasticity: geometric coarsening to a
small coarsest level with six rigid-body modes, clamped nodes left to the smoother, numeric
refresh over the fixed prolongators, and the size limit of the dense coarse solve.
"""

import functools
import itertools
import logging

import numpy as np
import pytest
import taichi as ti

from tisolvers.linear import (
    AMGLevel,
    CGPCGSolver,
    LayoutSpec,
    MultigridVCyclePreconditioner,
    NpCSR,
    SmoothedAggregationAMGPreconditioner,
    aggregate,
    block_strength_of_connection,
    build_hierarchy,
    rigid_body_modes,
    tentative_prolongator_nullspace,
)
from tisolvers.linear import multigrid_vcycle as mgv
from tisolvers.linear.smoothed_aggregation import _coarse_nodes
from tisolvers.utils.snode_trees import snode_trees_in_use

_THETA = 0.08
_MAX_COARSE = 32
_N_MODES = 6


def _hex8_stiffness(nu=0.3):
    """Unit-cube HEX8 isotropic-elasticity stiffness (E = 1, 2x2x2 Gauss points)."""
    lam, mu = nu / ((1 + nu) * (1 - 2 * nu)), 0.5 / (1 + nu)
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[range(6), range(6)] += [2 * mu] * 3 + [mu] * 3
    corners = np.array(list(itertools.product((-1.0, 1.0), repeat=3)))
    Ke = np.zeros((24, 24))
    for gp in corners / np.sqrt(3.0):
        f = 1.0 + corners * gp
        # d/dx of prod_k (1 + c_k x_k) / 8 on a cube of edge 1 (dxi/dx = 2)
        dN = 0.25 * corners * np.stack([f[:, 1] * f[:, 2], f[:, 0] * f[:, 2], f[:, 0] * f[:, 1]], 1)
        B = np.zeros((6, 24))
        for a, (dx, dy, dz) in enumerate(dN):
            B[[0, 3, 5], 3 * a] = dx, dy, dz
            B[[1, 3, 4], 3 * a + 1] = dy, dx, dz
            B[[2, 4, 5], 3 * a + 2] = dz, dy, dx
        Ke += B.T @ D @ B / 8.0
    return Ke


def _clamped_block(ne, seed):
    """``(K, coords, clamped_nodes)`` of an ``ne^3`` HEX8 block held at ``z = 0``.

    Element moduli are random in [0.5, 1.5]. Clamped rows and columns hold stored zeros
    and a unit diagonal, so the pattern does not depend on ``seed``.
    """
    nn = ne + 1
    cells = np.array(list(itertools.product(range(ne), repeat=3)))
    corners = np.array(list(itertools.product((0, 1), repeat=3)))
    conn = (cells[:, None, :] + corners[None]) @ np.array([nn * nn, nn, 1])
    coords = np.array(list(itertools.product(range(nn), repeat=3)), dtype=np.float64)
    ndof = 3 * len(coords)
    dofs = (3 * conn[:, :, None] + np.arange(3)).reshape(len(conn), 24)
    scale = np.random.default_rng(seed).uniform(0.5, 1.5, len(conn))
    vals = scale[:, None, None] * _hex8_stiffness()
    rows, cols = np.repeat(dofs, 24, axis=1), np.tile(dofs, (1, 24))
    K = NpCSR((vals.ravel(), (rows.ravel(), cols.ravel())), shape=(ndof, ndof))
    clamped = coords[:, 2] == 0.0
    held = np.repeat(clamped, 3)
    r = np.repeat(np.arange(ndof), np.diff(K.indptr))
    kill = held[r] | held[K.indices]
    K.data[kill] = 0.0
    K.data[kill & (r == K.indices)] = 1.0
    return K, coords, np.flatnonzero(clamped)


@functools.cache
def _block12():
    """6591 unknowns, 507 of them clamped."""
    return _clamped_block(12, seed=0)


def _assert_galerkin(levels):
    """``A_{l+1} v == P^T (A_l (P v))`` on every level."""
    rng = np.random.default_rng(3)
    for fine, coarse in itertools.pairwise(levels):
        v = rng.standard_normal(coarse.ndof)
        expected = fine.R_csr @ (fine.A_csr @ (fine.P_csr @ v))
        error = np.linalg.norm(coarse.A_csr @ v - expected)
        assert error <= 1e-10 * np.linalg.norm(expected)


class TestNodalHierarchy:
    def test_every_level_coarsens_geometrically_to_a_small_coarsest_level(self, caplog):
        K, coords, _clamped = _block12()
        with caplog.at_level(logging.WARNING, logger="tisolvers.linear.smoothed_aggregation"):
            levels = build_hierarchy(
                K, theta=_THETA, max_coarse=_MAX_COARSE, block_size=3, coords=coords
            )
        sizes = [lvl.ndof for lvl in levels]
        assert len(sizes) >= 3, sizes
        assert sizes[-1] <= _MAX_COARSE, sizes
        # A coarse node carries all six rigid-body modes on every level.
        assert all(n % _N_MODES == 0 for n in sizes[1:]), sizes
        assert all(b < 0.5 * a for a, b in itertools.pairwise(sizes)), sizes
        assert not any("coarsening stopped" in rec.message for rec in caplog.records)
        _assert_galerkin(levels)
        assert np.linalg.eigvalsh(levels[-1].A_csr.toarray()).min() > 0.0

    def test_clamped_nodes_have_no_coarse_unknowns(self):
        K, coords, clamped = _clamped_block(5, seed=1)
        levels = build_hierarchy(K, max_coarse=_MAX_COARSE, block_size=3, coords=coords)
        row_nnz = np.diff(levels[0].P_csr.indptr).reshape(-1, 3)
        free = np.setdiff1d(np.arange(len(coords)), clamped)
        assert np.all(row_nnz[clamped] == 0)
        assert np.all(row_nnz[free] > 0)

    def test_tentative_prolongator_reproduces_the_modes_on_aggregated_nodes(self):
        K, coords, clamped = _clamped_block(5, seed=1)
        B = rigid_body_modes(coords, len(coords), 3)
        S = block_strength_of_connection(K, 3, _THETA)
        agg = _coarse_nodes(S, aggregate(S), min_nodes=2)
        np.testing.assert_array_equal(np.flatnonzero(agg < 0), clamped)
        T, B_coarse = tentative_prolongator_nullspace(agg, B, 3)
        n_agg = int(agg.max()) + 1
        assert T.shape == (3 * len(coords), _N_MODES * n_agg)
        assert B_coarse.shape == (_N_MODES * n_agg, _N_MODES)
        expected = B.copy()
        expected[np.repeat(agg < 0, 3)] = 0.0
        np.testing.assert_allclose(T @ B_coarse, expected, rtol=1e-10, atol=1e-12)

    def test_small_aggregates_join_a_neighbour_and_isolated_nodes_get_none(self):
        def graph(n, edges):
            i, j = np.array(edges).T
            return NpCSR((np.ones(2 * len(edges)), (np.r_[i, j], np.r_[j, i])), shape=(n, n))

        # Node 3 alone next to a large aggregate; node 4 without any neighbour.
        S = graph(5, [(0, 1), (1, 2), (2, 3)])
        assert _coarse_nodes(S, np.array([0, 0, 0, 1, 2]), 2).tolist() == [0, 0, 0, 0, -1]
        # The surviving aggregates are numbered without gaps.
        S = graph(5, [(0, 1), (1, 2), (3, 4)])
        assert _coarse_nodes(S, np.array([0, 1, 1, 2, 2]), 2).tolist() == [0, 0, 0, 1, 1]
        # A higher minimum also dissolves the pair, which has no large neighbour.
        assert _coarse_nodes(S, np.array([0, 0, 0, 1, 1]), 3).tolist() == [0, 0, 0, -1, -1]
        # A small aggregate joins as a whole when only one of its nodes touches a large one.
        S = graph(5, [(0, 1), (1, 2), (2, 3), (3, 4)])
        assert _coarse_nodes(S, np.array([0, 0, 1, 1, 1]), 3).tolist() == [0, 0, 0, 0, 0]

    @pytest.mark.parametrize(
        ("max_levels", "reason"), [(1, "max_levels=1"), (10, "min_coarsening=0.9")]
    )
    def test_a_stop_above_max_coarse_is_logged_with_its_reason(self, max_levels, reason, caplog):
        K = NpCSR(np.diag(np.arange(1.0, 61.0)))  # no coupling: nothing to aggregate
        with caplog.at_level(logging.WARNING, logger="tisolvers.linear.smoothed_aggregation"):
            levels = build_hierarchy(K, max_coarse=8, max_levels=max_levels, block_size=3)
        assert [lvl.ndof for lvl in levels] == [60]
        stops = [r.getMessage() for r in caplog.records if "coarsening stopped" in r.message]
        assert len(stops) == 1
        assert "level sizes 60:" in stops[0]
        assert reason in stops[0]


def test_numeric_refresh_reuses_the_prolongators_and_pcg_converges():
    K, coords, _clamped = _block12()
    holder = {"K": K}
    n = K.shape[0]
    layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
    prec = SmoothedAggregationAMGPreconditioner(
        layout, num_levels=25, smoother_steps=3, max_coarse=_MAX_COARSE, block_size=3,
        use_block_smoother=True, coords=coords, csr_provider=lambda: holder["K"],
    )  # fmt: skip
    prec.assemble()
    prolongators = [P.copy() for P in prec._cached_P]

    holder["K"] = _clamped_block(12, seed=7)[0]
    prec.assemble()
    assert (prec.n_builds, prec.n_refreshes) == (1, 1)
    for lvl, P in zip(prec.levels[:-1], prolongators, strict=True):
        np.testing.assert_array_equal(lvl.P_csr.indptr, P.indptr)
        np.testing.assert_array_equal(lvl.P_csr.indices, P.indices)
        np.testing.assert_array_equal(lvl.P_csr.data, P.data)
    np.testing.assert_array_equal(prec.levels[0].A_csr.data, holder["K"].data)
    _assert_galerkin(prec.levels)

    solver = CGPCGSolver(layout, dtype=ti.f64, reduction_mode="kahan")
    b, x = solver.build_field("b"), solver.build_field("x")
    solver.place_fields(b, x)
    solver.finalize()
    op = AMGLevel(holder["K"], None)
    solver.set_operator(op.matvec)
    b_host = holder["K"] @ np.random.default_rng(5).standard_normal(n)
    b.from_numpy(b_host)
    x.from_numpy(np.zeros(n))
    info, iterations, _res = solver.solve(b, x, rtol=1e-8, atol=0.0, maxiter=200, precond=prec)
    assert info == 0
    assert iterations <= 30
    residual = np.linalg.norm(holder["K"] @ x.to_numpy() - b_host)
    assert residual <= 1e-7 * np.linalg.norm(b_host)


class TestDenseCoarseSizeLimit:
    @pytest.fixture(autouse=True)
    def _no_inverse(self, monkeypatch):
        def fail(*_args, **_kwargs):
            pytest.fail("a dense inverse was formed above the size limit")

        self._inv = np.linalg.inv
        monkeypatch.setattr(np.linalg, "inv", fail)

    def test_direct_solve_refuses_one_unknown_above_the_limit(self):
        n = mgv.MAX_DENSE_COARSE_NDOF + 1
        eye = NpCSR((np.ones(n), np.arange(n), np.arange(n + 1)), shape=(n, n))
        with pytest.raises(ValueError, match=rf"{n} unknowns, above the limit of {n - 1}"):
            mgv._CoarseDirectSolve(eye)

    def test_vcycle_error_names_the_level_sizes(self, monkeypatch):
        K, coords, _clamped = _clamped_block(3, seed=1)
        levels = build_hierarchy(K, max_coarse=6, max_levels=2, block_size=3, coords=coords)
        fine, coarse = (lvl.ndof for lvl in levels)
        monkeypatch.setattr(mgv, "MAX_DENSE_COARSE_NDOF", coarse - 1)
        with pytest.raises(ValueError, match=f"level sizes: {fine} -> {coarse}"):
            MultigridVCyclePreconditioner(levels)

    def test_refused_cycle_leaves_no_bsr_view(self, monkeypatch):
        K, coords, _clamped = _clamped_block(3, seed=1)
        nnodes = coords.shape[0]
        prec = SmoothedAggregationAMGPreconditioner(
            LayoutSpec(ndim=1, dims=(nnodes,), kind="vector", vec_dim=3),
            max_coarse=6, num_levels=2, block_size=3, coords=coords,
            use_bsr_fine=True, use_block_smoother=True,
        )  # fmt: skip
        prec.setup(K)
        monkeypatch.setattr(mgv, "MAX_DENSE_COARSE_NDOF", prec.levels[-1].ndof - 1)
        trees = snode_trees_in_use()
        with pytest.raises(ValueError, match="above the limit"):
            prec._ensure_vcycle()
        assert prec._bsr_fine is None and prec._vcycle is None
        assert snode_trees_in_use() == trees

    def test_singular_coarsest_level_leaves_no_field_tree(self, monkeypatch):
        K, coords, _clamped = _clamped_block(3, seed=1)
        levels = build_hierarchy(K, max_coarse=6, max_levels=2, block_size=3, coords=coords)
        for lvl in levels[:-1]:
            lvl.ensure_device()  # uploaded before the count, as the cycle would upload them

        def singular(_a):
            raise np.linalg.LinAlgError("Singular matrix")

        monkeypatch.setattr(np.linalg, "inv", singular)
        trees = snode_trees_in_use()
        with pytest.raises(np.linalg.LinAlgError):
            MultigridVCyclePreconditioner(levels)
        assert snode_trees_in_use() == trees

    def test_a_level_at_the_limit_is_solved(self, monkeypatch):
        monkeypatch.setattr(np.linalg, "inv", self._inv)
        monkeypatch.setattr(mgv, "MAX_DENSE_COARSE_NDOF", 10)
        diag = np.arange(1.0, 11.0)
        solve = mgv._CoarseDirectSolve(NpCSR(np.diag(diag)))
        b, x = ti.field(ti.f64, shape=10), ti.field(ti.f64, shape=10)
        b.fill(1.0)
        solve.solve(x, b)
        np.testing.assert_allclose(x.to_numpy(), 1.0 / diag, rtol=1e-10)
