"""SPR patch Cholesky solves: native path against the reference, failure handling, default path.

The SPR kernels are f32 only, so every comparison is in f32. The path is fixed when a kernel
is compiled, so each run builds its own ``SPRRecovery`` under the path override.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import taichi as ti

from tiprpo import _nw_engine
from tiprpo.post.mesh import spr_recovery
from tiprpo.post.mesh.spr_recovery import SPRMethod, SPRRecovery

EPS32 = float(np.finfo(np.float32).eps)
EPS_SPR = 1e-8  # SPRRecovery.EPS
SIGNS = np.array(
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
    dtype=np.float64,
)
# Patches whose regularised normal matrix is worse conditioned are ill-posed in f32 and are
# left out of the comparisons.
KAPPA_MAX = 1e5
K_R = 3.0

CASES = [
    (SPRMethod.NE, "Linear"),
    (SPRMethod.NE, "Quadratic"),
    (SPRMethod.LINEAR_NE, "Linear"),
    (SPRMethod.LINEAR_NE_UNWEIGHTED, "Linear"),
    (SPRMethod.ZZ, "Linear"),
    (SPRMethod.ZZ, "Quadratic"),
]
CASE_IDS = [f"{method.value}-{order}" for method, order in CASES]

_alive = []


@pytest.fixture(autouse=True)
def _taichi():
    # IEEE arithmetic (no fast-math), so the non-finite patch below behaves as written.
    ti.init(
        arch=ti.cuda if os.environ.get("TI_BACKEND") == "cuda" else ti.cpu,
        offline_cache=False,
        fast_math=False,
    )
    yield
    _alive.clear()
    ti.reset()


def _require_native():
    if _nw_engine.engine() is None:
        pytest.skip("this Taichi has no taichi.nw (NW_Engine is not installed)")
    arch = _nw_engine.current_arch_name()
    for operation in (spr_recovery.CHOLESKY_FACTOR, spr_recovery.CHOLESKY_SOLVE):
        if not _nw_engine.supports(operation, dtype="f32", arch=arch):
            pytest.skip(f"this Taichi has no native {operation} for f32 on {arch}")


def _csr(groups):
    ptr = np.zeros(len(groups) + 1, dtype=np.int32)
    ptr[1:] = np.cumsum([len(g) for g in groups])
    return ptr, np.concatenate([np.asarray(g, dtype=np.int32) for g in groups])


def _mesh(n, rng, jitter=0.1):
    """Structured ``n**3`` HEX8 mesh of unit cells with jittered nodes and its SPR patches."""
    m = n + 1
    k, j, i = np.meshgrid(np.arange(m), np.arange(m), np.arange(m), indexing="ij")
    X = np.stack([i.ravel(), j.ravel(), k.ravel()], axis=1).astype(np.float64)
    X += jitter * rng.uniform(-1.0, 1.0, X.shape)
    corners = ((SIGNS + 1) // 2).astype(int)
    conn = np.array(
        [
            [(ei + a) + m * (ej + b) + m * m * (ek + c) for a, b, c in corners]
            for ek in range(n)
            for ej in range(n)
            for ei in range(n)
        ],
        dtype=np.int32,
    )
    node_groups = [[] for _ in range(len(X))]
    for e, nodes in enumerate(conn):
        for a in nodes:
            node_groups[a].append(e)
    ele_groups = [sorted({f for a in conn[e] for f in node_groups[a]}) for e in range(len(conn))]
    node_ptr, node_elems = _csr(node_groups)
    ele_ptr, ele_patch = _csr(ele_groups)
    gauss = SIGNS / np.sqrt(3.0)
    Ng = np.prod(1.0 + gauss[:, None, :] * SIGNS[None, :, :], axis=2) / 8.0
    return {
        "conn": conn,
        "X": X,
        "node_ptr": node_ptr,
        "node_elems": node_elems,
        "ele_ptr": ele_ptr,
        "ele_patch": ele_patch,
        "Ng": Ng,
    }


def _build(mesh, method, order):
    spr = SPRRecovery(
        Np=len(mesh["X"]),
        Ne=len(mesh["conn"]),
        nv=8,
        nGP=8,
        SPR_order=order,
        SPR_Method=method,
        K_R=K_R,
        MIN_ROWS_FACTOR=1,
        BLEND_C=0.0,
        conn=mesh["conn"],
        X0=mesh["X"],
        node_ptr=mesh["node_ptr"],
        patch_elems=mesh["node_elems"],
        ele_ptr=mesh["ele_ptr"],
        ele_patch=mesh["ele_patch"],
        node_inc_ptr=mesh["node_ptr"],
        node_inc_elems=mesh["node_elems"],
        Ng=mesh["Ng"],
    )
    _alive.append(spr)  # keeps each instance, and so its compiled kernels, distinct
    return spr


def _recover(spr, values, path):
    spr.gp_scalar.from_numpy(values.astype(np.float32))
    previous = _nw_engine.set_path_override(path)
    try:
        spr.recover()
    finally:
        _nw_engine.set_path_override(previous)
    return spr.nodal_out.to_numpy().astype(np.float64)


def _basis(u, order):
    cols = [np.ones(len(u)), u[:, 0], u[:, 1], u[:, 2]]
    if order == "Quadratic":
        x, y, z = u[:, 0], u[:, 1], u[:, 2]
        cols += [x * x, y * y, z * z, x * y, y * z, z * x]
    return np.stack(cols, axis=1)


def _condition(A, w, scaled, lam_factor):
    """Condition number of the regularised normal matrix a kernel factors."""
    G = A.T @ (w[:, None] * A)
    if scaled:
        d = 1.0 / np.sqrt(np.maximum(np.diag(G), 1e-30))
        G = G * d[:, None] * d[None, :]
    G = G + lam_factor * np.trace(G) / len(G) * np.eye(len(G))
    return np.linalg.cond(G)


def _node_conditions(spr, mesh, method, order):
    """Per node, the largest condition number of a patch matrix its value depends on."""
    gp = spr.gp_xyz.to_numpy().astype(np.float64)
    X = spr.Ticurr.to_numpy().astype(np.float64)
    ptr, elems = mesh["node_ptr"], mesh["node_elems"]
    if method is SPRMethod.ZZ:
        conn, eptr, epatch = mesh["conn"], mesh["ele_ptr"], mesh["ele_patch"]
        kappa_e = np.empty(len(conn))
        for e in range(len(conn)):
            xc = X[conn[e]].mean(axis=0)
            h = max(np.linalg.norm(X[conn[e]] - xc, axis=1).max(), 1e-6)
            P = gp[epatch[eptr[e] : eptr[e + 1]]].reshape(-1, 3)
            rho = np.linalg.norm(P - xc, axis=1) / (K_R * h + EPS_SPR)
            t = np.maximum(1.0 - rho, 0.0)
            w = t**4 * (1.0 + 4.0 * rho)
            kappa_e[e] = _condition(_basis((P - xc) / h, order), w, True, 1e-8)
        return np.array([kappa_e[elems[ptr[i] : ptr[i + 1]]].max() for i in range(len(X))])
    h_scale = spr.h_scale.to_numpy().astype(np.float64)
    kappa = np.empty(len(X))
    for i in range(len(X)):
        P = gp[elems[ptr[i] : ptr[i + 1]]].reshape(-1, 3)
        h = h_scale[i] if h_scale[i] > 0 else 1.0
        if method is SPRMethod.LINEAR_NE_UNWEIGHTED:
            w = np.ones(len(P))
        else:
            d = np.linalg.norm(P - X[i], axis=1)
            w = np.clip(1.0 / (d / (h + EPS_SPR) + EPS_SPR), 1e-8, 1e8)
        scaled = method is SPRMethod.NE
        kappa[i] = _condition(_basis((P - X[i]) / h, order), w, scaled, 1e-8 if scaled else 1e-10)
    return kappa


def _tolerance(kappa, order, values):
    # f32 Cholesky forward error: c * n * eps * kappa times the solution scale, taken as the
    # data scale; c = 8.
    ncoef = 4 if order == "Linear" else 10
    return 8 * ncoef * EPS32 * kappa * np.abs(values).max()


def _smooth_field(xyz, rng):
    x, y, z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    return (
        5.0
        + 0.5 * x
        - 0.3 * y
        + 0.2 * z
        + 0.4 * np.sin(x) * np.cos(y)
        + 0.05 * rng.standard_normal(x.shape)
    )


@pytest.mark.parametrize("arch", ["x64", "arm64", "cuda", "metal"], ids=lambda a: f"on_{a}")
def test_default_selection_per_arch(monkeypatch, arch):
    """On an engine that provides the Cholesky pair the default is native (f32) on x64, arm64
    and CUDA and the reference elsewhere; the reference override and upstream Taichi always
    give the reference."""
    monkeypatch.setattr(_nw_engine, "current_arch_name", lambda: arch)
    monkeypatch.setattr(_nw_engine, "engine", lambda: _AnyEngine())
    previous = _nw_engine.set_path_override(None)
    try:
        native = arch in ("x64", "arm64", "cuda")
        expected = _nw_engine.NATIVE if native else _nw_engine.REFERENCE
        assert spr_recovery.cholesky_path() == expected
        for operation in (spr_recovery.CHOLESKY_FACTOR, spr_recovery.CHOLESKY_SOLVE):
            path = _nw_engine.select_path(operation, spr_recovery.QUALIFIED, dtype="f64", arch=arch)
            assert path == _nw_engine.REFERENCE
        _nw_engine.set_path_override(_nw_engine.REFERENCE)
        assert spr_recovery.cholesky_path() == _nw_engine.REFERENCE
        _nw_engine.set_path_override(None)
        monkeypatch.setattr(_nw_engine, "engine", lambda: None)
        assert spr_recovery.cholesky_path() == _nw_engine.REFERENCE
    finally:
        _nw_engine.set_path_override(previous)


@pytest.mark.parametrize(
    ("method", "order"), [c for c in CASES if c[1] == "Linear"], ids=lambda v: str(v)
)
def test_reference_path_reproduces_a_linear_field(method, order):
    rng = np.random.default_rng(11)
    mesh = _mesh(3, rng)
    spr = _build(mesh, method, order)
    xyz = spr.gp_xyz.to_numpy().astype(np.float64)
    values = 2.0 + 0.5 * xyz[..., 0] - 0.25 * xyz[..., 1] + 0.125 * xyz[..., 2]
    nodal = _recover(spr, values, None)
    X = spr.Ticurr.to_numpy().astype(np.float64)
    expected = 2.0 + 0.5 * X[:, 0] - 0.25 * X[:, 1] + 0.125 * X[:, 2]
    kappa = _node_conditions(spr, mesh, method, order)
    well_posed = kappa <= KAPPA_MAX
    assert well_posed.all()
    err = np.abs(nodal - expected)
    assert np.all(err <= _tolerance(kappa, order, values)), err.max()


@pytest.mark.parametrize(("method", "order"), CASES, ids=CASE_IDS)
def test_native_matches_reference_on_well_posed_patches(method, order):
    _require_native()
    rng = np.random.default_rng(20261206)
    mesh = _mesh(4, rng)
    reference_spr = _build(mesh, method, order)
    native_spr = _build(mesh, method, order)
    values = _smooth_field(reference_spr.gp_xyz.to_numpy().astype(np.float64), rng)
    reference = _recover(reference_spr, values, _nw_engine.REFERENCE)
    native = _recover(native_spr, values, _nw_engine.NATIVE)

    kappa = _node_conditions(reference_spr, mesh, method, order)
    well_posed = kappa <= KAPPA_MAX
    assert well_posed.sum() >= 27  # at least the interior nodes of the 4x4x4 mesh
    assert np.all(np.isfinite(reference[well_posed]))
    err = np.abs(native[well_posed] - reference[well_posed])
    assert np.all(err <= _tolerance(kappa[well_posed], order, values)), err.max()


@pytest.mark.parametrize(
    "method", [SPRMethod.NE, SPRMethod.LINEAR_NE, SPRMethod.LINEAR_NE_UNWEIGHTED], ids=str
)
def test_non_finite_patch_fails_on_both_paths_and_takes_the_fallback(method):
    """Every Gauss point of element 0 is moved to 1e30, so the basis products of each patch
    holding element 0 overflow f32 and its normal matrix is not finite: the reference finds
    a pivot that is not finite and the native factor reports a failure. ``NE`` then returns the weighted
    patch mean (near 5 here, where a zero native solution would give 0); the linear methods
    return 0.
    """
    _require_native()
    rng = np.random.default_rng(7)
    mesh = _mesh(3, rng)
    values = 5.0 + 0.1 * rng.standard_normal((len(mesh["conn"]), 8))
    results = {}
    for path in (_nw_engine.REFERENCE, _nw_engine.NATIVE):
        spr = _build(mesh, method, "Linear")
        gp = spr.gp_xyz.to_numpy()
        gp[0] = 1e30
        spr.gp_xyz.from_numpy(gp)
        results[path] = _recover(spr, values, path)
    failed = np.unique(mesh["conn"][0])
    reference = results[_nw_engine.REFERENCE][failed]
    native = results[_nw_engine.NATIVE][failed]
    if method is SPRMethod.NE:
        assert np.all(np.abs(reference - 5.0) < 1.0)
        np.testing.assert_allclose(native, reference, rtol=1e-6, atol=0)
    else:
        np.testing.assert_array_equal(reference, 0.0)
        np.testing.assert_array_equal(native, 0.0)


class _AnyEngine:
    """An engine that claims every operation at a recent capabilities version."""

    CAPABILITIES_VERSION = 20

    def supports(self, operation, **query):
        return True
