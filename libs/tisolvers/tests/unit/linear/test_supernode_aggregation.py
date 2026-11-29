"""Supernode smoothed aggregation for elasticity: rigid-body null vectors, Dirichlet
restriction, aggregates that never split a node, an admitted symmetric V-cycle, and Lanczos
and block-Gershgorin bounds above the exact lambda_max.
"""

import itertools
import math

import numpy as np
import pytest
import taichi as ti

from tisolvers.eigen.preconditioners import (
    SPDQualificationError,
    probe_spd_action,
    qualify_spd_action,
)
from tisolvers.linear import (
    AMGLevel,
    MultigridVCyclePreconditioner,
    NpCSR,
    build_supernode_hierarchy,
    build_supernode_vcycle_preconditioner,
    build_vcycle_preconditioner,
    default_chebyshev_smoother_factory,
    estimate_jacobi_lambda_max,
    restrict_modes,
    rigid_body_modes_3d,
    supernode_strength_of_connection,
    supernode_tentative_prolongator,
)
from tisolvers.linear.chebyshev_jacobi import ChebyshevJacobi
from tisolvers.linear.multigrid_vcycle import _block_gershgorin_lambda_max
from tisolvers.linear.smoothed_aggregation import aggregate


# --------------------------------------------------------------------------- hex8 block
def _hex8_B_detJ(xe):
    s = np.array([-1, 1, 1, -1, -1, 1, 1, -1], dtype=np.float64)
    t = np.array([-1, -1, 1, 1, -1, -1, 1, 1], dtype=np.float64)
    u = np.array([-1, -1, -1, -1, 1, 1, 1, 1], dtype=np.float64)
    g = 1.0 / math.sqrt(3.0)
    r2 = math.sqrt(2.0)
    Bs, dets = [], []
    for gs, gt, gu in itertools.product((-g, g), repeat=3):
        dN = 0.125 * np.stack(
            [
                s * (1 + t * gt) * (1 + u * gu),
                t * (1 + s * gs) * (1 + u * gu),
                u * (1 + s * gs) * (1 + t * gt),
            ]
        )
        J = dN @ xe
        dX = np.linalg.solve(J, dN)
        B = np.zeros((6, 24))
        for a in range(8):
            dx, dy, dz = dX[:, a]
            B[0, 3 * a], B[1, 3 * a + 1], B[2, 3 * a + 2] = dx, dy, dz
            B[3, 3 * a + 1], B[3, 3 * a + 2] = dz / r2, dy / r2
            B[4, 3 * a], B[4, 3 * a + 2] = dz / r2, dx / r2
            B[5, 3 * a], B[5, 3 * a + 1] = dy / r2, dx / r2
        Bs.append(B)
        dets.append(np.linalg.det(J))
    return np.stack(Bs), np.asarray(dets)


def _elasticity_block(nx=6, ny=3, nz=3, lengths=(3.0, 1.5, 1.5), distort=0.15, seed=3):
    xs = [np.linspace(0, L, k + 1) for L, k in zip(lengths, (nx, ny, nz), strict=True)]
    X, Y, Z = np.meshgrid(*xs, indexing="ij")
    xyz = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    h = min(L / k for L, k in zip(lengths, (nx, ny, nz), strict=True))
    jitter = np.random.default_rng(seed).uniform(-distort * h, distort * h, xyz.shape)
    interior = np.all((xyz > 0) & (xyz < np.asarray(lengths)), axis=1)
    xyz[interior] += jitter[interior]

    def nid(i, j, k):
        return (i * (ny + 1) + j) * (nz + 1) + k

    conn = np.array(
        [
            [
                nid(i, j, k),
                nid(i + 1, j, k),
                nid(i + 1, j + 1, k),
                nid(i, j + 1, k),
                nid(i, j, k + 1),
                nid(i + 1, j, k + 1),
                nid(i + 1, j + 1, k + 1),
                nid(i, j + 1, k + 1),
            ]
            for i in range(nx)
            for j in range(ny)
            for k in range(nz)
        ]
    )
    E, nu = 200.0, 0.3
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    C = np.zeros((6, 6))
    C[:3, :3] = lam
    C[np.arange(6), np.arange(6)] += 2 * mu
    ndof = 3 * xyz.shape[0]
    rows, cols, vals = [], [], []
    for nodes in conn:
        B, detJ = _hex8_B_detJ(xyz[nodes])
        Ke = np.einsum("g,gia,ij,gjb->ab", detJ, B, C, B)
        edof = (nodes[:, None] * 3 + np.arange(3)).ravel()
        rows.append(np.repeat(edof, 24))
        cols.append(np.tile(edof, 24))
        vals.append(Ke.ravel())
    K = NpCSR(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(ndof, ndof)
    )
    clamped_nodes = np.flatnonzero(xyz[:, 0] == 0.0)
    clamped = np.zeros(ndof, dtype=bool)
    clamped[(clamped_nodes[:, None] * 3 + np.arange(3)).ravel()] = True
    free = np.flatnonzero(~clamped)
    Kd = K.toarray()
    K_free = NpCSR(Kd[np.ix_(free, free)])
    return {"xyz": xyz, "K": K, "free": free, "clamped": clamped, "K_free": K_free}


@pytest.fixture(scope="module")
def block():
    return _elasticity_block()


def _modes(block, rotations=True):
    return restrict_modes(
        rigid_body_modes_3d(block["xyz"], rotations=rotations), free=block["free"]
    )


def _dense_action(action, n):
    """Dense matrix of the device action ``apply(out, inp)`` (small n only)."""
    inp = ti.field(ti.f64, shape=n)
    out = ti.field(ti.f64, shape=n)
    M = np.empty((n, n))
    for j in range(n):
        e = np.zeros(n)
        e[j] = 1.0
        inp.from_numpy(e)
        action.apply(out, inp)
        M[:, j] = out.to_numpy()
    return M


def _kappa(M, K):
    w = np.linalg.eigvals(M @ K).real
    return float(w.max() / w.min()), float(w.min())


# --------------------------------------------------------------------------- near-null space
def test_six_rigid_body_modes_are_null_vectors_of_the_unclamped_operator(block):
    B6 = rigid_body_modes_3d(block["xyz"])
    K = block["K"]
    assert B6.shape == (K.shape[0], 6)
    assert np.linalg.matrix_rank(B6) == 6
    knorm = np.abs(K.toarray()).sum(axis=1).max()
    for j in range(6):
        assert np.linalg.norm(K @ B6[:, j]) / (knorm * np.linalg.norm(B6[:, j])) <= 1e-10
    B3 = rigid_body_modes_3d(block["xyz"], rotations=False)
    np.testing.assert_array_equal(B3, B6[:, :3])
    # rx = omega e_x x (x - xbar) = (0, -z, y): checks the column convention
    xc = block["xyz"] - block["xyz"].mean(axis=0)
    np.testing.assert_allclose(
        B6[:, 3].reshape(-1, 3), np.stack([0 * xc[:, 0], -xc[:, 2], xc[:, 1]], 1)
    )


def test_dirichlet_restriction_zeroes_clamped_dof(block):
    B6 = rigid_body_modes_3d(block["xyz"])
    clamped = block["clamped"]
    kept = restrict_modes(B6, constrained=clamped)
    assert kept.shape == B6.shape
    assert np.all(kept[clamped] == 0.0)
    np.testing.assert_array_equal(kept[~clamped], B6[~clamped])
    by_index = restrict_modes(B6, constrained=np.flatnonzero(clamped))
    np.testing.assert_array_equal(by_index, kept)
    dropped = restrict_modes(B6, free=block["free"])
    np.testing.assert_array_equal(dropped, B6[block["free"]])
    np.testing.assert_array_equal(B6, rigid_body_modes_3d(block["xyz"]))  # input untouched
    with pytest.raises(ValueError):
        restrict_modes(B6)
    with pytest.raises(ValueError):
        restrict_modes(B6, free=block["free"], constrained=clamped)


# --------------------------------------------------------------------------- aggregation
def test_supernode_aggregation_keeps_the_dof_of_one_node_together(block):
    A = block["K_free"]
    n = A.shape[0]
    B = _modes(block)
    node_of_dof = np.arange(n) // 3
    S = supernode_strength_of_connection(A, node_of_dof, theta=0.08)
    assert S.shape == (n // 3, n // 3)
    np.testing.assert_array_equal(S.toarray(), S.toarray().T)
    assert np.all(S.diagonal() == 0.0)
    agg = aggregate(S)
    T, Bc, coarse_node = supernode_tentative_prolongator(agg, B, node_of_dof)
    # every column of T is supported on exactly one aggregate, and every DOF
    # of a node maps into the columns of that node's aggregate
    Td = T.toarray()
    for col in range(T.shape[1]):
        support = np.flatnonzero(Td[:, col])
        assert np.unique(agg[node_of_dof[support]]).size == 1
        assert agg[node_of_dof[support[0]]] == coarse_node[col]
    for node in range(n // 3):
        dofs = np.arange(3 * node, 3 * node + 3)
        cols = np.unique(np.nonzero(Td[dofs])[1])
        assert np.all(coarse_node[cols] == agg[node])
    # orthonormal columns and exact reproduction of the near-null space
    np.testing.assert_allclose(Td.T @ Td, np.eye(T.shape[1]), atol=1e-12)
    np.testing.assert_allclose(Td @ Bc, B, atol=1e-12 * np.abs(B).max())


def test_coarse_levels_aggregate_whole_supernodes(block):
    A = block["K_free"]
    levels, info = build_supernode_hierarchy(A, _modes(block), max_coarse=30, return_info=True)
    sizes = [lvl.ndof for lvl in levels]
    assert len(sizes) >= 3
    assert all(a > b for a, b in itertools.pairwise(sizes))
    # coarse DOF come in whole supernodes of up to six (the rank of the aggregate QR)
    for rec in info:
        assert rec["coarse_ndof"] <= 6 * rec["aggregates"]
        assert rec["rho"]["method"] == "lanczos"
    # Galerkin coarse operators
    for fine, coarse in itertools.pairwise(levels):
        P = fine.P_csr.toarray()
        np.testing.assert_allclose(
            coarse.A_csr.toarray(),
            P.T @ fine.A_csr.toarray() @ P,
            atol=1e-12 * np.abs(coarse.A_csr.toarray()).max(),
        )


# --------------------------------------------------------------------------- spectral bounds
def test_lanczos_rho_is_an_upper_bound_below_gershgorin(block):
    A = block["K_free"]
    Ad = A.toarray()
    d = np.diag(Ad)
    exact = np.linalg.eigvalsh(Ad / np.sqrt(np.outer(d, d))).max()
    est = estimate_jacobi_lambda_max(A)
    gersh = estimate_jacobi_lambda_max(A, method="gershgorin")
    assert est["value"] >= exact
    assert est["value"] <= 1.02 * exact
    assert gersh["value"] >= est["value"]
    assert est["ritz"] <= exact * (1 + 1e-12)


def _dense_block_gershgorin(Ad, b):
    """The former dense implementation of _block_gershgorin_lambda_max (reference)."""
    n = Ad.shape[0]
    R = np.zeros((n, n))
    for a in range(n // b):
        sl = slice(a * b, a * b + b)
        Ga = 0.5 * (Ad[sl, sl] + Ad[sl, sl].T)
        eps_a = max(1e-10 * abs(np.trace(Ga)) / b, 1e-30)
        w, V = np.linalg.eigh(Ga + eps_a * np.eye(b))
        R[sl, sl] = V @ np.diag(np.maximum(w, eps_a) ** -0.5) @ V.T
    Bm = R @ Ad @ R
    Bm = 0.5 * (Bm + Bm.T)
    return float(np.abs(Bm).sum(axis=1).max()), float(np.linalg.eigvalsh(Bm).max())


def test_sparse_block_gershgorin_bounds_the_dense_exact_lambda_max(block):
    A = block["K_free"]
    sparse = _block_gershgorin_lambda_max(A, 3)
    dense_bound, exact = _dense_block_gershgorin(A.toarray(), 3)
    assert sparse >= exact
    assert sparse == pytest.approx(dense_bound, rel=1e-13)


# --------------------------------------------------------------------------- V-cycle contract
def test_symmetric_supernode_vcycle_is_admitted_and_passes_the_probe(block):
    A = block["K_free"]
    n = A.shape[0]
    vc = build_supernode_vcycle_preconditioner(A, _modes(block), max_coarse=30)
    assert len(vc.levels) >= 3
    contract = vc.spd_contract
    assert contract.fixed and contract.linear and contract.symmetric
    assert contract.positive_definite
    assert qualify_spd_action(vc) == vc.apply
    report = probe_spd_action(vc, n, rtol=1e-12)
    assert report["minimum_rayleigh"] > 0.0
    M = _dense_action(vc, n)
    assert np.abs(M - M.T).max() <= 1e-12 * np.abs(M).max()
    assert np.linalg.eigvalsh(0.5 * (M + M.T)).min() > 0.0


def test_one_sided_cycle_is_refused(block):
    A = block["K_free"]
    n = A.shape[0]
    vc = build_supernode_vcycle_preconditioner(A, _modes(block), max_coarse=30)
    vc.num_post = 0  # one-sided after construction (the constructor refuses it)
    assert vc.spd_contract is None
    with pytest.raises(SPDQualificationError):
        qualify_spd_action(vc)
    # and the empirical probe sees why: the map is linear but not symmetric
    with pytest.raises(SPDQualificationError, match="not symmetric"):
        probe_spd_action(vc, n, rtol=1e-10)


def test_contract_requires_certified_smoothers(block):
    A = block["K_free"]
    levels = build_supernode_hierarchy(A, _modes(block), max_coarse=30)

    def uncertified(level, diag_field, selection=None):
        sm = default_chebyshev_smoother_factory(3)(level, diag_field, selection)
        sm.lambda_max_is_upper_bound = False  # e.g. a power/Lanczos beta estimate
        return sm

    assert MultigridVCyclePreconditioner(levels, uncertified).spd_contract is None
    assert MultigridVCyclePreconditioner(levels).spd_contract is not None
    # a two-sweep symmetric cycle keeps the contract
    vc2 = MultigridVCyclePreconditioner(levels, num_pre=2, num_post=2)
    assert vc2.spd_contract is not None
    assert all(isinstance(sm, ChebyshevJacobi) for sm in vc2.smoothers[:-1])
    # single level: the exact inverse
    single = MultigridVCyclePreconditioner([AMGLevel(A, None)], num_pre=0, num_post=0)
    assert single.spd_contract is not None


def test_library_vcycle_declares_the_spd_contract(block):
    vc = build_vcycle_preconditioner(
        block["K_free"], block_size=3, near_nullspace=_modes(block), max_coarse=24
    )
    assert qualify_spd_action(vc) == vc.apply


def test_six_modes_beat_three_in_kappa(block):
    A = block["K_free"]
    n = A.shape[0]
    Ad = A.toarray()
    kappas = {}
    for m, rotations in ((6, True), (3, False)):
        vc = build_supernode_vcycle_preconditioner(
            A, _modes(block, rotations=rotations), theta=0.08, max_coarse=30
        )
        assert len(vc.levels) >= 2
        kappas[m], theta_min = _kappa(_dense_action(vc, n), Ad)
        assert theta_min > 0.0
    assert kappas[6] < 0.5 * kappas[3], kappas
