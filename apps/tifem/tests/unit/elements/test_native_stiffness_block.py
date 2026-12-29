"""Local stiffness reduction, engine routing and independent tensor contractions.

* selection per operation, dtype and backend, the capability gate and the ``IS_ENG`` gate;
* the identity the native material path relies on, checked on the reference path:
  ``(B + BNL)^T M C (B + BNL)`` per node pair equals ``F K0_ab F^T`` with ``K0_ab`` the
  ``voigt`` block of ``C`` and ``F = I + U^T dN_dX``;
* native against reference per element type and dtype, skipped without the engine
  operations (this Mac's engine reports capabilities 20).
"""

import os

import numpy as np
import pytest
import taichi as ti

from ticonstit import _nw_engine
from tifem.Elements.Element_class_TL import Element
from tifem.FE_integrators import _native_stiffness
from tifem.FE_integrators._tl_assembly import TLAssemblerMixin
from tifem.Ref_elements.HEX8 import Hexahedron8R
from tifem.Ref_elements.HEX20 import Hex20
from tifem.Ref_elements.Tet4 import Tet4
from tifem.Ref_elements.Tet10 import Tet10

_DTYPES = {"f32": (ti.f32, np.float32), "f64": (ti.f64, np.float64)}
_ELEMENTS = {"hex8": Hexahedron8R, "hex20": Hex20, "tet4": Tet4, "tet10": Tet10}
_M = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
_ORDER = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
_NE = 3
# Floor of the point count in the tolerances, and the factor by which a convention error must
# exceed a bound.
_MIN_POINTS = 8
_MARGIN = 10.0


def _points(el):
    return max(el.nGP, _MIN_POINTS)


class _FakeEngine:
    def __init__(self, version):
        self.CAPABILITIES_VERSION = version

    def supports(self, operation, **query):
        return True


@pytest.mark.parametrize(
    "operation",
    [_native_stiffness.STIFFNESS_BLOCK, _native_stiffness.STIFFNESS_COLUMN],
)
@pytest.mark.parametrize("arch", ["x64", "arm64", "cuda", "metal"], ids=lambda a: f"on_{a}")
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64], ids=["f32", "f64"])
def test_default_selection_per_dtype_and_arch(monkeypatch, operation, arch, dtype):
    column = operation == _native_stiffness.STIFFNESS_COLUMN
    minimum = 47 if column else 44
    monkeypatch.setattr(_nw_engine, "current_arch_name", lambda: arch)
    previous = _nw_engine.set_path_override(None)
    try:
        for version in (44, 46, 47):
            monkeypatch.setattr(_nw_engine, "engine", lambda v=version: _FakeEngine(v))
            expected = column and version >= 47 and arch == "cuda" and dtype == ti.f64
            assert _native_stiffness.use_native(operation, dtype) is expected
            assert _native_stiffness.use_native(operation, dtype, 1.0) is False
            assert _native_stiffness.use_native(operation, dtype, mirrored=True) is False
        _nw_engine.set_path_override(_nw_engine.NATIVE)
        assert _native_stiffness.use_native(operation, dtype) is True
        # Engineering-shear B rows have no matching storage: the material block stays reference.
        assert _native_stiffness.use_native(operation, dtype, 1.0) is False
        _nw_engine.set_path_override(_nw_engine.REFERENCE)
        assert _native_stiffness.selected_path(operation, dtype) == _nw_engine.REFERENCE
        monkeypatch.setattr(_nw_engine, "engine", lambda: _FakeEngine(minimum - 1))
        _nw_engine.set_path_override(_nw_engine.NATIVE)
        with pytest.raises(RuntimeError, match="capabilities version"):
            _native_stiffness.selected_path(operation, dtype)
    finally:
        _nw_engine.set_path_override(previous)


@pytest.fixture
def taichi_dtype(request):
    dtype, np_dtype = _DTYPES[request.param]
    arch = ti.cuda if os.environ.get("TI_BACKEND") == "cuda" else ti.cpu
    ti.init(arch=arch, default_fp=dtype, offline_cache=False, enable_fallback=False)
    yield request.param, dtype, np_dtype
    ti.reset()


class _Sim:
    pass


def _natural_nodes(el):
    """Node positions with J = I at every Gauss point (minimum-norm least squares on the
    element's own ``dN_at_GP``). Random node clouds make one-point tets nearly degenerate,
    and the error then follows cond(J), not the operation count."""
    nv, ngp = el.nverts, el.nGP
    out = ti.Matrix.field(nv, 3, ti.f64, shape=ngp)

    @ti.kernel
    def run():
        for g in range(ngp):
            d = el.dN_at_GP(g)
            for a, i in ti.static(ti.ndrange(nv, 3)):
                out[g][a, i] = ti.cast(d[a, i], ti.f64)

    run()
    D = out.to_numpy()  # (nGP, nverts, 3)
    rows = D.transpose(0, 2, 1).reshape(3 * ngp, nv)  # row (g, c) holds dN_a/dxi_c
    # Translation is a null mode. Use the precision of the sampled gradients
    # so f32 rounding cannot turn it into a large, spurious translation.
    eps = np.finfo(np.float32 if el.float_ti == ti.f32 else np.float64).eps
    X = np.empty((nv, 3))
    for r in range(3):
        rhs = np.tile(np.eye(3)[r], ngp)
        X[:, r] = np.linalg.lstsq(rows, rhs, rcond=max(rows.shape) * eps)[0]
    assert np.abs(rows @ X - np.tile(np.eye(3), (ngp, 1)).reshape(3 * ngp, 3)).max() < 1e-5
    return X


def _case(ref_cls, dtype, np_dtype, seed=20261221):
    """Element, displaced nodes, a ``voigt`` tangent and a symmetric PK2 per element.

    Geometry: the natural nodes under a random affine map ``I + 0.15 N`` plus 2 % node noise,
    so cond(J) stays of order one at every Gauss point."""
    rng = np.random.default_rng(seed)
    el = Element(ref_cls(ti_type=dtype))
    nv = el.nverts
    base = _natural_nodes(el)
    size = np.abs(base).max()
    X = np.stack(
        [
            base @ (np.eye(3) + 0.15 * rng.standard_normal((3, 3))).T
            + 0.02 * size * rng.standard_normal((nv, 3))
            for _ in range(_NE)
        ]
    )
    U = 0.03 * rng.standard_normal((_NE, nv, 3))
    A = rng.standard_normal((_NE, 6, 6))
    C = (A @ A.transpose(0, 2, 1) + 6.0 * np.eye(6)) @ _M
    Sv = rng.standard_normal((_NE, 3, 3))
    S = Sv + Sv.transpose(0, 2, 1)
    return el, X.astype(np_dtype), U.astype(np_dtype), C.astype(np_dtype), S.astype(np_dtype)


def _assemble(el, X, U, C, S, dtype, path, *, material=True, geometric=True, small=False):
    """Ktangent per element from the TL helpers on ``path``, compiled fresh."""
    nv = el.nverts
    sim = _Sim()
    sim.element = el
    sim.Ktangent = ti.field(dtype, shape=(_NE, 3 * nv, 3 * nv))

    class _Integrator(TLAssemblerMixin):
        _geometric_stiffness = True

    integ = _Integrator()
    integ.Sim = sim
    Xf = ti.Matrix.field(nv, 3, dtype, shape=_NE)
    Uf = ti.Matrix.field(nv, 3, dtype, shape=_NE)
    Cf = ti.Matrix.field(6, 6, dtype, shape=_NE)
    Sf = ti.Matrix.field(3, 3, dtype, shape=_NE)
    for field, value in ((Xf, X), (Uf, U), (Cf, C), (Sf, S)):
        field.from_numpy(value)

    @ti.kernel
    def run():
        for e in range(_NE):
            K = ti.Matrix.zero(dtype, 3 * nv, 3 * nv)
            for g in range(el.nGP):
                w = ti.cast(ti.f64(0.7), dtype)
                _J, grad = el.Jacobian_mat(g, Xf[e])
                if ti.static(material):
                    integ._tl_accumulate_material(K, Cf[e], grad, Uf[e], w)
                if ti.static(small):
                    integ._small_strain_point(K, Cf[e], el.get_B_from_grad(grad), w, False)
                if ti.static(geometric):
                    integ._tl_accumulate_geometric(K, Sf[e], grad, w)
            integ._store_tangent(e, K)

    previous = _nw_engine.set_path_override(path)
    try:
        run()
    finally:
        _nw_engine.set_path_override(previous)
    return sim.Ktangent.to_numpy().astype(np.float64)


def _gradients(el, X):
    """dN/dX (nGP, nverts, 3) of one element in f64, from the element's own kernel."""
    nv = el.nverts
    Xf = ti.Matrix.field(nv, 3, ti.f64, shape=())
    out = ti.Matrix.field(nv, 3, ti.f64, shape=el.nGP)
    Xf[None] = X.astype(np.float64).tolist()

    @ti.kernel
    def run():
        for g in range(el.nGP):
            _J, dN = el.Jacobian_mat(g, Xf[None])
            for a, i in ti.ndrange(nv, 3):
                out[g][a, i] = ti.cast(dN[a, i], ti.f64)

    run()
    return out.to_numpy()


def _voigt_block(ga, gb, C, w):
    """``voigt`` storage block: B_gamma(a)^T C M^-1 B_gamma(b) w (see the convention test)."""

    def b_gamma(g):
        B = np.zeros((6, 3))
        for row, (i, j) in enumerate(_ORDER):
            B[row, i] += g[j]
            if i != j:
                B[row, j] += g[i]
        return B

    return b_gamma(ga).T @ C @ np.linalg.inv(_M) @ b_gamma(gb) * w


@pytest.mark.parametrize("taichi_dtype", list(_DTYPES), indirect=True)
@pytest.mark.parametrize("element", list(_ELEMENTS))
def test_reference_material_tangent_is_F_block_FT(taichi_dtype, element):
    """The identity of the native material path, on the reference path."""
    dtype_name, dtype, np_dtype = taichi_dtype
    el, X, U, C, S = _case(_ELEMENTS[element], dtype, np_dtype)
    K = _assemble(el, X, U, C, S, dtype, _nw_engine.REFERENCE, geometric=False)
    eps = float(np.finfo(np_dtype).eps)
    nv = el.nverts
    for e in range(_NE):
        grads = _gradients(el, X[e])
        expected = np.zeros_like(K[e])
        for g in range(el.nGP):
            dN = grads[g]
            F = np.eye(3) + U[e].astype(np.float64).T @ dN
            for a in range(nv):
                for b in range(nv):
                    blk = F @ _voigt_block(dN[a], dN[b], C[e].astype(np.float64), 0.7) @ F.T
                    expected[3 * a : 3 * a + 3, 3 * b : 3 * b + 3] += blk
        scale = np.abs(expected).max()
        bound = (4096 if dtype_name == "f32" else 256) * _points(el) * eps * scale
        assert np.abs(K[e] - expected).max() <= bound, (element, dtype_name, e)
        # The bound still separates the two convention errors it must catch: C read as
        # ``voigt_gamma`` (shear counted twice) and each 3x3 block transposed.
        wrong_shear = np.zeros_like(expected)
        transposed = np.zeros_like(expected)
        for g in range(el.nGP):
            dN = grads[g]
            F = np.eye(3) + U[e].astype(np.float64).T @ dN
            for a in range(nv):
                for b in range(nv):
                    rows, cols = slice(3 * a, 3 * a + 3), slice(3 * b, 3 * b + 3)
                    Cv = C[e].astype(np.float64)
                    wrong_shear[rows, cols] += F @ (_voigt_block(dN[a], dN[b], Cv @ _M, 0.7)) @ F.T
                    blk = F @ _voigt_block(dN[a], dN[b], Cv, 0.7) @ F.T
                    transposed[rows, cols] += blk.T
        assert np.abs(K[e] - wrong_shear).max() > _MARGIN * bound, (element, dtype_name, e)
        assert np.abs(K[e] - transposed).max() > _MARGIN * bound, (element, dtype_name, e)


@pytest.mark.parametrize("arch", ["arm64", "x64", "cuda"])
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("nv", [4, 8, 10, 20])
def test_native_form(monkeypatch, arch, dtype, nv):
    monkeypatch.setattr(_nw_engine, "current_arch_name", lambda: arch)
    pair = arch == "cuda" and dtype == ti.f32
    assert _native_stiffness.single_pair(dtype, nv, pk1=True) == pair
    assert _native_stiffness.single_pair(dtype, nv) == (pair and nv != 4)


@pytest.mark.parametrize("taichi_dtype", list(_DTYPES), indirect=True)
@pytest.mark.parametrize("element", list(_ELEMENTS))
def test_geometric_is_grad_stress_grad(taichi_dtype, element):
    _name, dtype, np_dtype = taichi_dtype
    el, X, U, C, S = _case(_ELEMENTS[element], dtype, np_dtype)
    K = _assemble(el, X, U, C, S, dtype, _nw_engine.REFERENCE, material=False)
    for e in range(_NE):
        scalar = sum(g @ S[e] @ g.T * 0.7 for g in _gradients(el, X[e]))
        expected = np.kron(scalar, np.eye(3))
        scale = np.abs(expected).max()
        bound = 32 * _points(el) * np.finfo(np_dtype).eps * scale
        assert np.abs(K[e] - expected).max() <= bound


# Tolerances, relative to the largest entry of the whole element block, for well-shaped
# elements (``_case``). Per point and node pair the material block is about 6 x 6 products
# on the 6-vectors of the two gradients plus the two 3x3 products with F (engine), against
# the 6-term B^T (M C) and 6-term B products of the reference: below 64 roundings each, so
# 128 eps per point; summed over the points, with the point count floored at 8
# (``_points``) because one- and four-point tets put the whole block on one or few points
# with cancellation between the terms. A wrong storage or transposed block is an O(0.1-1)
# relative error; ``test_reference_material_tangent_is_F_block_FT`` checks that it misses
# the (looser) identity bound by more than ``_MARGIN``.
@pytest.mark.parametrize("taichi_dtype", list(_DTYPES), indirect=True)
@pytest.mark.parametrize("element", list(_ELEMENTS))
@pytest.mark.parametrize("term", ["material", "small"])
def test_native_matches_reference(taichi_dtype, element, term):
    dtype_name, dtype, np_dtype = taichi_dtype
    op = _native_stiffness.material_operation(dtype, int(element[3:]))
    if not _native_stiffness._engine_ready(op) or not _nw_engine.supports(
        op, dtype=dtype_name, arch=_nw_engine.current_arch_name()
    ):
        pytest.skip(f"needs {op} for {dtype_name} on this backend")
    el, X, U, C, S = _case(_ELEMENTS[element], dtype, np_dtype)
    flags = {"material": term == "material", "geometric": False, "small": term == "small"}
    ref = _assemble(el, X, U, C, S, dtype, _nw_engine.REFERENCE, **flags)
    nat = _assemble(el, X, U, C, S, dtype, _nw_engine.NATIVE, **flags)
    eps = float(np.finfo(np_dtype).eps)
    factor = 128
    for e in range(_NE):
        bound = factor * _points(el) * eps * np.abs(ref[e]).max()
        assert np.abs(nat[e] - ref[e]).max() <= bound, (element, dtype_name, term, e)


@pytest.mark.parametrize("taichi_dtype", ["f64"], indirect=True)
def test_shear_order_is_xy_xz_yz(taichi_dtype):
    """Storage order (xx, yy, zz, xy, xz, yz) with ``voigt`` = shear columns doubled, rows
    unscaled: a tangent with three different shear moduli, assembled by the reference path,
    matches the engine-order block and not the ones with two shear slots swapped."""
    _name, dtype, np_dtype = taichi_dtype
    el, X, U, _C, S = _case(Hexahedron8R, dtype, np_dtype)
    U = U * 0  # F = I: the block is the small-strain one
    lam = 0.8
    Cg = np.zeros((6, 6))
    Cg[:3, :3] = lam
    Cg[[0, 1, 2], [0, 1, 2]] += 2.0
    Cg[3, 3], Cg[4, 4], Cg[5, 5] = 1.0, 2.5, 4.0  # G_xy, G_xz, G_yz
    C = np.broadcast_to(Cg @ _M, (_NE, 6, 6)).astype(np_dtype).copy()
    K = _assemble(el, X, U, C, S, dtype, _nw_engine.REFERENCE, geometric=False)
    nv = el.nverts
    perms = {
        "engine": [0, 1, 2, 3, 4, 5],
        "xz<->yz": [0, 1, 2, 3, 5, 4],
        "xy<->xz": [0, 1, 2, 4, 3, 5],
    }
    for e in range(_NE):
        grads = _gradients(el, X[e])
        blocks = {}
        for name, p in perms.items():
            Cp = Cg[np.ix_(p, p)] @ _M
            Kp = np.zeros_like(K[e])
            for g in range(el.nGP):
                dN = grads[g]
                for a in range(nv):
                    for b in range(nv):
                        Kp[3 * a : 3 * a + 3, 3 * b : 3 * b + 3] += _voigt_block(
                            dN[a], dN[b], Cp, 0.7
                        )
            blocks[name] = Kp
        bound = 256 * _points(el) * np.finfo(np.float64).eps * np.abs(blocks["engine"]).max()
        assert np.abs(K[e] - blocks["engine"]).max() <= bound
        for name in ("xz<->yz", "xy<->xz"):
            assert np.abs(K[e] - blocks[name]).max() > _MARGIN * bound, name


# --- PK1 (dP/dF) block, capabilities 46 --------------------------------------------------


@pytest.mark.parametrize("arch", ["x64", "arm64", "cuda", "metal"], ids=lambda a: f"on_{a}")
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64], ids=["f32", "f64"])
def test_pk1_selection_per_dtype_and_arch(monkeypatch, arch, dtype):
    op = _native_stiffness.PK1_STIFFNESS_BLOCK
    monkeypatch.setattr(_nw_engine, "current_arch_name", lambda: arch)
    previous = _nw_engine.set_path_override(None)
    try:
        expected = dtype == ti.f64 and arch in ("x64", "arm64", "cuda")
        for version in (46, 47):
            monkeypatch.setattr(_nw_engine, "engine", lambda v=version: _FakeEngine(v))
            assert _native_stiffness.use_native(op, dtype) is expected
            assert _native_stiffness.use_native(op, dtype, 1.0) is expected  # independent of IS_ENG
        _nw_engine.set_path_override(_nw_engine.NATIVE)
        assert _native_stiffness.use_native(op, dtype)
        _nw_engine.set_path_override(_nw_engine.REFERENCE)
        assert not _native_stiffness.use_native(op, dtype)
        _nw_engine.set_path_override(None)
        monkeypatch.setattr(_nw_engine, "engine", lambda: _FakeEngine(45))
        assert _native_stiffness.selected_path(op, dtype) == _nw_engine.REFERENCE
        _nw_engine.set_path_override(_nw_engine.NATIVE)
        with pytest.raises(RuntimeError, match="capabilities version"):
            _native_stiffness.selected_path(op, dtype)
    finally:
        _nw_engine.set_path_override(previous)


def _pk1_case(ref_cls, dtype, np_dtype, seed=20261222):
    rng = np.random.default_rng(seed)
    el, X, _U, _C, _S = _case(ref_cls, dtype, np_dtype, seed)
    A = rng.standard_normal((_NE, 81)) + np.eye(9).reshape(81)  # unsymmetric dP/dF
    return el, X, A.astype(np_dtype)


def _assemble_pk1(el, X, A, dtype, path):
    nv = el.nverts
    sim = _Sim()
    sim.element = el
    sim.Ktangent = ti.field(dtype, shape=(_NE, 3 * nv, 3 * nv))
    integ = TLAssemblerMixin()
    integ.Sim = sim
    Xf = ti.Matrix.field(nv, 3, dtype, shape=_NE)
    Af = ti.Vector.field(81, dtype, shape=_NE)
    Xf.from_numpy(X)
    Af.from_numpy(A)

    @ti.kernel
    def run():
        for e in range(_NE):
            K = ti.Matrix.zero(dtype, 3 * nv, 3 * nv)
            for g in range(el.nGP):
                _J, dN = el.Jacobian_mat(g, Xf[e])
                integ._tl_accumulate_pk1(K, Af[e], dN, ti.cast(ti.f64(0.7), dtype))
            integ._store_tangent(e, K)

    previous = _nw_engine.set_path_override(path)
    try:
        run()
    finally:
        _nw_engine.set_path_override(previous)
    return sim.Ktangent.to_numpy().astype(np.float64)


@pytest.mark.parametrize("taichi_dtype", list(_DTYPES), indirect=True)
@pytest.mark.parametrize("element", list(_ELEMENTS))
def test_pk1_reference_is_grad_A_grad(taichi_dtype, element):
    """Reference path against K[3a+i, 3b+k] = sum_g w sum_jl dN_a,j A_ijkl dN_b,l."""
    dtype_name, dtype, np_dtype = taichi_dtype
    el, X, A = _pk1_case(_ELEMENTS[element], dtype, np_dtype)
    K = _assemble_pk1(el, X, A, dtype, _nw_engine.REFERENCE)
    eps = float(np.finfo(np_dtype).eps)
    for e in range(_NE):
        A4 = A[e].astype(np.float64).reshape(3, 3, 3, 3)
        expected = np.zeros_like(K[e])
        for dN in _gradients(el, X[e]):
            blocks = 0.7 * np.einsum("aj,ijkl,bl->aibk", dN, A4, dN)
            expected += blocks.reshape(3 * el.nverts, 3 * el.nverts)
        bound = (4096 if dtype_name == "f32" else 256) * _points(el) * eps * np.abs(expected).max()
        assert np.abs(K[e] - expected).max() <= bound, (element, dtype_name, e)
        # A transposed block (K_ab^T) misses the bound: dP/dF has no symmetry.
        t = expected.reshape(el.nverts, 3, el.nverts, 3).transpose(0, 3, 2, 1)
        assert np.abs(K[e] - t.reshape(expected.shape)).max() > _MARGIN * bound


def _pk1_native_available(dtype_name):
    nw = _nw_engine.engine()
    if nw is None or nw.CAPABILITIES_VERSION < _native_stiffness.PK1_MIN_CAPABILITIES_VERSION:
        return False
    return _nw_engine.supports(
        _native_stiffness.PK1_STIFFNESS_BLOCK, dtype=dtype_name, arch=_nw_engine.current_arch_name()
    )


# Per point and pair: the column (27 terms of 3 products) and the block (9 terms of 3) on
# both paths, in the same two stages: 32 eps per point, point count floored as above.
@pytest.mark.parametrize("taichi_dtype", list(_DTYPES), indirect=True)
@pytest.mark.parametrize("element", list(_ELEMENTS))
def test_pk1_native_matches_reference(taichi_dtype, element):
    """Force both paths on the same unsymmetric tangent."""
    dtype_name, dtype, np_dtype = taichi_dtype
    if not _pk1_native_available(dtype_name):
        pytest.skip(
            f"needs NW_Engine capabilities >= {_native_stiffness.PK1_MIN_CAPABILITIES_VERSION} "
            f"with {_native_stiffness.PK1_STIFFNESS_BLOCK} for {dtype_name} on this backend"
        )
    el, X, A = _pk1_case(_ELEMENTS[element], dtype, np_dtype)
    ref = _assemble_pk1(el, X, A, dtype, _nw_engine.REFERENCE)
    nat = _assemble_pk1(el, X, A, dtype, _nw_engine.NATIVE)
    eps = float(np.finfo(np_dtype).eps)
    for e in range(_NE):
        bound = 32 * _points(el) * eps * np.abs(ref[e]).max()
        assert np.abs(nat[e] - ref[e]).max() <= bound, (element, dtype_name, e)
