"""Split PK1 tangent assembly against the element loop.

The split form stores gradients and weighted dP/dF columns per point, then reduces one 3x3
block per thread. It is selected for HEX20 f64 on CUDA with the native PK1 column; these
tests force it on any backend. On an engine without the native PK1 column (capabilities
below 46) the same loops run the reference column and block arithmetic. Only an engine with
capabilities 46 or newer runs the native column inside the split loops, and only CUDA
(``TI_BACKEND=cuda``) shows the form the rule selects.

Covered here: HEX20 with 27 points and with the 8 of every configured total-Lagrangian run,
unsymmetric and major-symmetric dP/dF, mirrored and full storage requests,
several passes with a partial last one and no new compile, the diagonal scatter, element
ranges of grouped integrators sharing one workspace, and both PK1 sites (the elastic history
route and the consistent-tangent contraction).
"""

import os

import numpy as np
import pytest
import taichi as ti

from ticonstit import _nw_engine
from tifem.Elements.Element_class_TL import Element
from tifem.FE_integrators import _native_stiffness
from tifem.FE_integrators._consistent_tl_tangent import ConsistentTLTangentMixin
from tifem.FE_integrators._tl_assembly import TLAssemblerMixin
from tifem.FE_integrators.FE_integrator_Disp_Elastic import MechanicalIntegrator
from tifem.Ref_elements.HEX8 import Hexahedron8R
from tifem.Ref_elements.HEX20 import Hex20
from tifem.Sim_managers.allocation.execution_storage import ExecutionStorageRegistry

NELM = 11
BATCH = 4  # passes of 4, 4 and 3 elements
NNODES = 60  # elements share nodes, so the diagonal scatter adds across elements
# Each entry sums 27 points of a 3-term column and a 3-term contraction on both paths, in a
# different order; errors are measured against the largest entry of the element's block.
BOUND_EPS = 8.0


@pytest.fixture(scope="module", autouse=True)
def _taichi():
    arch = ti.cuda if os.environ.get("TI_BACKEND") == "cuda" else ti.cpu
    ti.init(arch=arch, default_fp=ti.f64, offline_cache=False, enable_fallback=False)
    yield
    ti.reset()


@pytest.fixture
def overrides(monkeypatch):
    monkeypatch.setattr(_native_stiffness, "SPLIT_BATCH", BATCH)
    path = _nw_engine.set_path_override(None)
    form = _native_stiffness.set_form_override(None)
    yield
    _nw_engine.set_path_override(path)
    _native_stiffness.set_form_override(form)


@ti.data_oriented
class _Mesh:
    dim = 3

    def __init__(self, ref, seed=7):
        rng = np.random.default_rng(seed)
        self.element = Element(ref)
        self.default_fp = ti.f64
        self.NELM = NELM
        self.nverts = n = ref.nverts
        self.Ktangent = ti.field(ti.f64, shape=(NELM, 3 * n, 3 * n))
        self.GlobalDiag = ti.Vector.field(3, ti.f64, shape=NNODES)
        self.ICON = ti.field(ti.i32, shape=(NELM, n))
        icon = (np.arange(n)[None, :] + 5 * np.arange(NELM)[:, None]) % NNODES
        self.ICON.from_numpy(icon.astype(np.int32))
        self.Vol0 = ti.field(ti.f64, shape=(NELM, ref.nGP))
        self.Vol0.from_numpy(rng.uniform(0.5, 1.5, (NELM, ref.nGP)))
        nodes = ref.verts.to_numpy()
        maps = np.eye(3) + 0.15 * rng.standard_normal((NELM, 3, 3))
        X = nodes[None] @ maps.transpose(0, 2, 1) + 0.03 * rng.standard_normal((NELM, n, 3))
        self.x = ti.Matrix.field(n, 3, ti.f64, shape=NELM)
        self.x.from_numpy(X)

    @ti.func
    def get_el_pos(self, e):
        return self.x[e]


def _history(mesh, symmetric, seed=11):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((NELM, mesh.element.nGP, 9, 9)) + 3 * np.eye(9)
    if symmetric:
        A = A + A.transpose(0, 1, 3, 2)
    field = ti.Vector.field(81, ti.f64, shape=(NELM, mesh.element.nGP))
    field.from_numpy(A.reshape(NELM, mesh.element.nGP, 81))
    return field


def _elastic(mesh, A, group=None):
    op = MechanicalIntegrator(mesh)
    op._formulation = "total_lagrangian"
    op._oriented_eval_pk1_hist = True
    op._geometric_stiffness = True
    op._tl_tangent_symmetric = False
    op._tl_hist_A = A
    if group is not None:
        # set_constitutive_group refuses the history route; bind the range map directly.
        op._grouped = True
        op._group_elem = ti.field(ti.i32, shape=len(group))
        op._group_elem.from_numpy(np.asarray(group, dtype=np.int32))
        op._owned_count = len(group)
    return op


@ti.data_oriented
class _Contraction(ConsistentTLTangentMixin, TLAssemblerMixin):
    """The consistent tangent's PK1 contraction on a prepared dP/dF field."""

    def __init__(self, mesh, A, group=None):
        self.Sim = mesh
        self.float_ti = ti.f64
        self.dim = 3
        self.nverts = mesh.nverts
        self.NELM = mesh.NELM
        self._tl_Apk1 = A
        self._grouped = group is not None
        self._group_elem = None
        self._count = mesh.NELM
        if group is not None:
            self._group_elem = ti.field(ti.i32, shape=len(group))
            self._group_elem.from_numpy(np.asarray(group, dtype=np.int32))
            self._count = len(group)

    def assemble(self):
        self._tl_contract_pk1_range(self._count)


def _run(mesh, ops, form, mirror=True):
    """Ktangent and GlobalDiag after assembling every operator with ``form`` forced."""
    previous = _native_stiffness.set_form_override(form)
    try:
        mesh.Ktangent.fill(np.nan)
        mesh.GlobalDiag.fill(0)
        for op in ops:
            if isinstance(op, _Contraction):
                op.assemble()
            else:
                op._calc_element_stiffness_kernel(mirror)
    finally:
        _native_stiffness.set_form_override(previous)
    return mesh.Ktangent.to_numpy(), mesh.GlobalDiag.to_numpy()


def _reference(mesh, A):
    _nw_engine.set_path_override(_nw_engine.REFERENCE)
    try:
        return _run(mesh, [_elastic(mesh, A)], _native_stiffness.LOOP)
    finally:
        _nw_engine.set_path_override(None)


def _check(result, expected):
    K, diag = result
    K_ref, diag_ref = expected
    eps = np.finfo(np.float64).eps
    scale = np.abs(K_ref).max(axis=(1, 2))
    assert np.all(scale > 0) and np.isfinite(K).all()
    error = np.abs(K - K_ref).max(axis=(1, 2)) / (eps * scale)
    assert error.max() <= BOUND_EPS, error
    # The scatter adds the stored diagonal of every element sharing a node.
    assert np.abs(diag - diag_ref).max() <= BOUND_EPS * NELM * eps * scale.max()
    return error.max()


@pytest.fixture(scope="module")
def hex20():
    return _Mesh(Hex20(ti_type=ti.f64, full_stiffness=True))


@pytest.fixture(scope="module")
def cases(hex20):
    """Reference tangents of both dP/dF kinds, each compiled and assembled once."""
    out = {}
    for symmetric in (False, True):
        A = _history(hex20, symmetric)
        out[symmetric] = (A, _reference(hex20, A))
    return out


@pytest.mark.parametrize("symmetric", [False, True], ids=["unsymmetric", "major-symmetric"])
def test_split_matches_element_loop(overrides, hex20, cases, symmetric):
    A, expected = cases[symmetric]
    K_ref = expected[0]
    if symmetric:
        assert np.abs(K_ref - K_ref.transpose(0, 2, 1)).max() <= 1e-12 * np.abs(K_ref).max()
    else:
        assert np.abs(K_ref - K_ref.transpose(0, 2, 1)).max() > 0.1 * np.abs(K_ref).max()
    op = _elastic(hex20, A)
    kernel = type(op)._tl_split_pass._primal
    before = len(kernel.compiled_kernels)
    # mirror=True is the default storage request; PK1 fills both triangles either way.
    for mirror in (True, False):
        _check(_run(hex20, [op], _native_stiffness.SPLIT, mirror), expected)
    assert len(kernel.compiled_kernels) == before + 1  # passes of 4, 4 and 3: one compile
    ws = ExecutionStorageRegistry.for_simulation(hex20)._split
    assert (ws.rows, ws.ngp, ws.nverts) == (BATCH, 27, 20)


def test_split_matches_element_loop_with_eight_points(overrides):
    """The rule ``ElementFactory`` gives HEX20 in a total-Lagrangian run."""
    mesh = _Mesh(Hex20(ti_type=ti.f64))
    assert mesh.element.nGP == 8
    A = _history(mesh, False)
    _check(_run(mesh, [_elastic(mesh, A)], _native_stiffness.SPLIT), _reference(mesh, A))
    ws = ExecutionStorageRegistry.for_simulation(mesh)._split
    assert (ws.rows, ws.ngp, ws.nverts) == (BATCH, 8, 20)


def test_grouped_ranges_share_one_workspace(overrides, hex20, cases):
    A, expected = cases[False]
    groups = ([10, 3, 7, 0, 5, 8], [1, 9, 2, 6, 4])
    ops = [_elastic(hex20, A, group) for group in groups]
    _check(_run(hex20, ops, _native_stiffness.SPLIT), expected)
    shared = {id(op._split_workspace()) for op in ops}
    assert len(shared) == 1


def test_consistent_contraction_uses_split(overrides, hex20, cases):
    A, expected = cases[False]
    groups = ([4, 0, 9, 2], [1, 3, 5, 6, 7, 8, 10])
    ops = [_Contraction(hex20, A, group) for group in groups]
    _check(_run(hex20, ops, _native_stiffness.SPLIT), expected)
    # The element-loop form of the same site is the reference.
    _nw_engine.set_path_override(_nw_engine.REFERENCE)
    _check(_run(hex20, [_Contraction(hex20, A)], _native_stiffness.LOOP), expected)


class _FakeEngine:
    def __init__(self, version):
        self.CAPABILITIES_VERSION = version

    def supports(self, operation, **query):
        return True


def _pk1_split(*args):
    return _native_stiffness.split_assembly(_native_stiffness.PK1_STIFFNESS_BLOCK, *args)


@pytest.mark.parametrize("arch", ["x64", "arm64", "cuda"])
def test_split_selection(overrides, monkeypatch, arch):
    monkeypatch.setattr(_nw_engine, "current_arch_name", lambda: arch)
    monkeypatch.setattr(_nw_engine, "engine", lambda: _FakeEngine(46))
    on_cuda = arch == "cuda"
    assert _pk1_split(ti.f64, 20, 27) is on_cuda
    assert _pk1_split(ti.f64, 20, 8) is on_cuda
    for args in ((ti.f32, 20, 27), (ti.f32, 20, 8), (ti.f64, 8, 8), (ti.f64, 10, 4)):
        assert not _pk1_split(*args)
    # The path override still reaches the reference loop.
    _nw_engine.set_path_override(_nw_engine.REFERENCE)
    assert not _pk1_split(ti.f64, 20, 27)
    assert not _pk1_split(ti.f64, 20, 8)
    _nw_engine.set_path_override(_nw_engine.NATIVE)
    assert _pk1_split(ti.f64, 20, 27) is on_cuda
    # The form override reaches the shipped native element loop, or forces the split form.
    _native_stiffness.set_form_override(_native_stiffness.LOOP)
    assert not _pk1_split(ti.f64, 20, 27)
    _native_stiffness.set_form_override(_native_stiffness.SPLIT)
    assert _pk1_split(ti.f32, 8, 8)
    _native_stiffness.set_form_override(None)
    _nw_engine.set_path_override(None)
    monkeypatch.setattr(_nw_engine, "engine", lambda: _FakeEngine(45))
    assert not _pk1_split(ti.f64, 20, 27)
    with pytest.raises(ValueError):
        _native_stiffness.set_form_override("unrolled")


def test_pass_size_follows_the_workspace_budget():
    assert _native_stiffness.SPLIT_BATCH is None
    for ngp, batch in ((8, 1024), (27, 256)):
        assert _native_stiffness.split_batch(ti.f64, 20, ngp) == batch
        used = batch * ngp * 20 * 30 * 8
        assert used <= _native_stiffness.SPLIT_WORKSPACE_BYTES < 2 * used
    # An element larger than the budget still gets a pass of one.
    assert _native_stiffness.split_batch(ti.f64, 1000, 1000) == 1


def test_workspace_only_on_the_split_route(overrides, monkeypatch):
    """Under the CUDA rule the builder hook allocates for HEX20 PK1 only. Nothing compiles."""
    monkeypatch.setattr(_nw_engine, "current_arch_name", lambda: "cuda")
    monkeypatch.setattr(_nw_engine, "engine", lambda: _FakeEngine(46))
    mesh = _Mesh(Hexahedron8R(ti_type=ti.f64))
    _elastic(mesh, _history(mesh, False)).setup_tangent_workspace()
    assert getattr(mesh, "_execution_storage", None) is None
    mesh20 = _Mesh(Hex20(ti_type=ti.f64, full_stiffness=True), seed=3)
    op = _elastic(mesh20, _history(mesh20, False))
    op._tl_tangent_symmetric = True  # PK2 path: its column needs capabilities 47
    op.setup_tangent_workspace()
    assert getattr(mesh20, "_execution_storage", None) is None
    op._tl_tangent_symmetric = False
    op.setup_tangent_workspace()
    assert mesh20._execution_storage._split.payload_bytes == BATCH * 27 * 20 * 30 * 8
