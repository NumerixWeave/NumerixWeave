"""Split PK2 tangent assembly (material plus geometric part) against the element loop.

The split form folds dS/dE and the PK2 stress of a point into the 9x3 column dP/du_b, then
reduces one 3x3 block per thread with the loops of the PK1 form. The rule selects it for HEX20
f64 on CUDA with the native PK2 column; these tests force it on any backend. With the
``"reference"`` path override the same loops run Taichi arithmetic and need no engine; the
``"native"`` cases need NW_Engine capabilities 47. Only CUDA (``TI_BACKEND=cuda``) shows the
form the rule selects.

Covered here: major-symmetric and unsymmetric dS/dE, both storage requests, a partial last pass
without a new compile, the diagonal scatter, element ranges of grouped integrators, every
total-Lagrangian route that assembles a PK2 tangent, the routes that must keep the element
loop, the selection rule, and a Newton solve that takes the same iterates with both forms.
HEX20 carries the main comparison, with 27 points and with the 8 of every configured
total-Lagrangian run; the routes, which differ only in their point data, run on HEX8 to keep
the element-loop compiles short.
"""

import os
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti

from ticonstit import _nw_engine
from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
from tifem.Elements.Element_class_TL import Element
from tifem.FE_integrators import _native_stiffness
from tifem.FE_integrators.FE_integrator_Disp_Elastic import MechanicalIntegrator
from tifem.FE_integrators.FE_integrator_Disp_PF_Elastic import (
    MechanicalPFIntegrator as ElasticPFIntegrator,
)
from tifem.FE_integrators.FE_integrator_Disp_PF_Plastic import (
    MechanicalPFIntegrator as PlasticPFIntegrator,
)
from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
    MechanicalIntegrator as PlasticIntegrator,
)
from tifem.Ref_elements.HEX8 import Hexahedron8R
from tifem.Ref_elements.HEX20 import Hex20

SPLIT, LOOP = _native_stiffness.SPLIT, _native_stiffness.LOOP
NELM = 11
BATCH = 4  # passes of 4, 4 and 3 elements
NNODES = 60  # elements share nodes, so the diagonal scatter adds across elements
EPS = np.finfo(np.float64).eps
# Error bound in units of eps times the largest entry of the element's block. The two forms
# group the products differently: (B + BNL)^T M C (B + BNL) + (grad . S grad) I against
# grad . (F dS + dF S). Each chains about 20 roundings per point and sums 27 points, and
# roundings of random sign add up to about sqrt(20 * 27) = 23. A transposed block or a wrong
# shear factor is an error of order one.
BOUND_EPS = 32.0
M = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])


@pytest.fixture(scope="module", autouse=True)
def _taichi():
    arch = ti.cuda if os.environ.get("TI_BACKEND") == "cuda" else ti.cpu
    ti.init(arch=arch, default_fp=ti.f64, offline_cache=False, enable_fallback=False)
    yield
    ti.reset()


@pytest.fixture(autouse=True)
def overrides(monkeypatch):
    monkeypatch.setattr(_native_stiffness, "SPLIT_BATCH", BATCH)
    path = _nw_engine.set_path_override(None)
    form = _native_stiffness.set_form_override(None)
    yield
    _nw_engine.set_path_override(path)
    _native_stiffness.set_form_override(form)


def _svk():
    elastic = ElasticIsotropic({"E": 210.0, "nu": 0.3, "rho": 1.0}, ti_type=ti.f64)
    return SimpleNamespace(is_eng=2.0, StressModel=SimpleNamespace(elastic=elastic))


@ti.data_oriented
class _Mesh:
    """Element coordinates, nodal displacement and phase, and the assembly targets."""

    dim = 3

    def __init__(self, ref, X, icon, nnodes, U, constit=None):
        self.element = Element(ref)
        self.default_fp = ti.f64
        self.NELM = nelm = len(icon)
        self.nverts = n = ref.nverts
        self.debug = SimpleNamespace(assemble_full_K=False)
        self.Constit = constit
        self.Ktangent = ti.field(ti.f64, shape=(nelm, 3 * n, 3 * n))
        self.GlobalDiag = ti.Vector.field(3, ti.f64, shape=nnodes)
        self.ICON = ti.field(ti.i32, shape=(nelm, n))
        self.ICON.from_numpy(np.asarray(icon, dtype=np.int32))
        self.Vol0 = ti.field(ti.f64, shape=(nelm, ref.nGP))
        self.x = ti.Matrix.field(n, 3, ti.f64, shape=nelm)
        self.x.from_numpy(X)
        self.U = ti.Vector.field(3, ti.f64, shape=nnodes)
        self.U.from_numpy(U)
        self.Phi = ti.field(ti.f64, shape=nnodes)
        self._fill_vol0()

    @ti.kernel
    def _fill_vol0(self):
        for e, q in self.Vol0:
            J, _dN = self.element.Jacobian_mat(q, self.x[e])
            self.Vol0[e, q] = J.determinant()

    @ti.func
    def get_el_pos(self, e):
        return self.x[e]

    @ti.func
    def getU(self, e):
        u = ti.Matrix.zero(ti.f64, self.nverts, 3)
        for a in range(self.nverts):
            for i in ti.static(range(3)):
                u[a, i] = self.U[self.ICON[e, a]][i]
        return u

    @ti.func
    def map_scalar_node_to_elem(self, e, field):
        return ti.Vector([field[self.ICON[e, a]] for a in range(self.nverts)])


def _random_mesh(ref, constit=None, seed=7):
    """Distorted elements at finite displacement gradients of about 0.1; nodes are shared."""
    rng = np.random.default_rng(seed)
    n = ref.nverts
    icon = (np.arange(n)[None, :] + 5 * np.arange(NELM)[:, None]) % NNODES
    nodes = ref.verts.to_numpy()
    maps = np.eye(3) + 0.15 * rng.standard_normal((NELM, 3, 3))
    X = nodes[None] @ maps.transpose(0, 2, 1) + 0.03 * rng.standard_normal((NELM, n, 3))
    return _Mesh(ref, X, icon, NNODES, 0.05 * rng.standard_normal((NNODES, 3)), constit)


def _point_data(mesh, symmetric, seed=11):
    """dS/dE with doubled shear columns, and a symmetric PK2 stress, per element and point."""
    rng = np.random.default_rng(seed)
    shape = (mesh.NELM, mesh.element.nGP)
    C = rng.standard_normal((*shape, 6, 6)) + 3 * np.eye(6)
    if symmetric:
        C = C + np.swapaxes(C, -1, -2)
    S = rng.standard_normal((*shape, 3, 3))
    return C @ M, S + np.swapaxes(S, -1, -2)


def _history(mesh, *, geometric=True, group=None):
    """Elastic integrator on the PK2 history route, whose point data are plain fields."""
    shape = (mesh.NELM, mesh.element.nGP)
    op = MechanicalIntegrator(mesh)
    op._formulation = "total_lagrangian"
    op._oriented_eval_pk1_hist = True
    op._geometric_stiffness = geometric
    op._tl_hist_C6 = ti.Matrix.field(6, 6, ti.f64, shape=shape)
    op._tl_hist_Spk2 = ti.Matrix.field(3, 3, ti.f64, shape=shape)
    if group is not None:
        # set_constitutive_group refuses the history route; bind the range map directly.
        op._grouped = True
        op._group_elem = ti.field(ti.i32, shape=len(group))
        op._group_elem.from_numpy(np.asarray(group, dtype=np.int32))
        op._owned_count = len(group)
    return op


def _load(op, data):
    op._tl_hist_C6.from_numpy(data[0])
    op._tl_hist_Spk2.from_numpy(data[1])


def _assemble(op, mirror):
    if isinstance(op, (PlasticIntegrator, PlasticPFIntegrator)):
        op._tl_contract_kernel()
    elif isinstance(op, ElasticPFIntegrator):
        op.Calc_Element_Stiffness()
    else:
        op._calc_element_stiffness_kernel(mirror)


def _run(mesh, ops, form, path, mirror=True):
    """Ktangent and GlobalDiag after assembling every operator with ``form`` and ``path``.

    The path is fixed when a kernel compiles, so an operator keeps the path of its first run.
    """
    previous = _native_stiffness.set_form_override(form), _nw_engine.set_path_override(path)
    try:
        mesh.Ktangent.fill(np.nan)
        mesh.GlobalDiag.fill(0)
        for op in ops:
            _assemble(op, mirror)
    finally:
        _native_stiffness.set_form_override(previous[0])
        _nw_engine.set_path_override(previous[1])
    return mesh.Ktangent.to_numpy(), mesh.GlobalDiag.to_numpy()


def _check(result, expected, label, skip=()):
    """Largest error of any element in units of eps times its block maximum, below the bound."""
    K, diag = result
    K_ref, diag_ref = expected
    keep = np.setdiff1d(np.arange(len(K_ref)), skip)
    assert np.isfinite(K).all() and np.isfinite(K_ref).all()
    scale = np.abs(K_ref[keep]).max(axis=(1, 2))
    assert np.all(scale > 0)
    error = np.abs(K - K_ref)[keep].max(axis=(1, 2)) / (EPS * scale)
    print(f"{label}: {error.max():.3f} eps of the block maximum")
    assert error.max() <= BOUND_EPS, (label, error)
    # The scatter adds the stored diagonal of every element sharing a node.
    assert np.abs(diag - diag_ref).max() <= BOUND_EPS * len(K_ref) * EPS * scale.max()


def _require_native():
    op = _native_stiffness.STIFFNESS_COLUMN
    if not _native_stiffness._engine_ready(op) or not _nw_engine.supports(
        op, dtype="f64", arch=_nw_engine.current_arch_name()
    ):
        pytest.skip(f"needs NW_Engine capabilities 47 with {op} for f64 on this backend")


# --- HEX20 --------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def hex20():
    return _random_mesh(Hex20(ti_type=ti.f64, full_stiffness=True))


@pytest.fixture(scope="module")
def cases(hex20):
    """Point data and element-loop tangents of both dS/dE kinds, from one compiled kernel."""
    op = _history(hex20)
    out = {}
    for symmetric in (True, False):
        data = _point_data(hex20, symmetric)
        _load(op, data)
        out[symmetric] = data, _run(hex20, [op], LOOP, _nw_engine.REFERENCE)
    return out


@pytest.mark.parametrize("path", [_nw_engine.REFERENCE, _nw_engine.NATIVE])
def test_split_matches_element_loop(hex20, cases, path):
    if path == _nw_engine.NATIVE:
        _require_native()
    op = _history(hex20)
    kernel = type(op)._tl_split_pass._primal
    before = len(kernel.compiled_kernels)
    for symmetric, (data, expected) in cases.items():
        K_ref = expected[0]
        skew = np.abs(K_ref - K_ref.transpose(0, 2, 1)).max() / np.abs(K_ref).max()
        assert skew <= 1e-12 if symmetric else skew > 0.1
        _load(op, data)
        # The mirror flag asks for one or both triangles; this tangent fills both either way.
        for mirror in (True, False):
            _check(
                _run(hex20, [op], SPLIT, path, mirror),
                expected,
                f"hex20 {path} symmetric={symmetric} mirror={mirror}",
            )
    assert len(kernel.compiled_kernels) == before + 1  # passes of 4, 4 and 3: one compile


@pytest.fixture(scope="module")
def eight_points():
    """HEX20 with the 8 points of a configured run, unsymmetric dS/dE and the loop tangent."""
    mesh = _random_mesh(Hex20(ti_type=ti.f64))
    assert mesh.element.nGP == 8
    data = _point_data(mesh, False)
    op = _history(mesh)
    _load(op, data)
    return mesh, data, _run(mesh, [op], LOOP, _nw_engine.REFERENCE)


@pytest.mark.parametrize("path", [_nw_engine.REFERENCE, _nw_engine.NATIVE])
def test_split_matches_element_loop_with_eight_points(eight_points, path):
    if path == _nw_engine.NATIVE:
        _require_native()
    mesh, data, expected = eight_points
    op = _history(mesh)
    _load(op, data)
    _check(_run(mesh, [op], SPLIT, path), expected, f"hex20 8 points {path}")
    ws = op._split_workspace()
    assert (ws.rows, ws.ngp, ws.nverts) == (BATCH, 8, 20)


def test_grouped_ranges_share_the_workspace_with_pk1(hex20, cases):
    data, expected = cases[False]
    groups = ([10, 3, 7, 0, 5, 8], [1, 9, 2, 6, 4])
    ops = [_history(hex20, group=group) for group in groups]
    for op in ops:
        _load(op, data)
    _check(_run(hex20, ops, SPLIT, _nw_engine.REFERENCE), expected, "hex20 grouped")
    pk1 = MechanicalIntegrator(hex20)
    pk1._formulation = "total_lagrangian"
    pk1._oriented_eval_pk1_hist = pk1._geometric_stiffness = True
    pk1._tl_tangent_symmetric = False
    assert pk1._tl_tangent_is_pk1() and not ops[0]._tl_tangent_is_pk1()
    assert len({id(op._split_workspace()) for op in (*ops, pk1)}) == 1


# --- Every PK2 route, on HEX8 ---------------------------------------------------------------


@ti.data_oriented
class _OrientedLaw:
    """Stateless material-frame law with an unsymmetric constant dS/dE."""

    def __init__(self):
        rng = np.random.default_rng(5)
        self.C = ti.Matrix.field(6, 6, ti.f64, shape=())
        self.C[None] = ((rng.standard_normal((6, 6)) + 6 * np.eye(6)) @ M).tolist()

    @ti.func
    def eval_pk2(self, F):
        E = 0.5 * (F.transpose() @ F - ti.Matrix.identity(ti.f64, 3))
        return 3.0 * E.trace() * ti.Matrix.identity(ti.f64, 3) + 2.0 * E, self.C[None]


@ti.data_oriented
class _Degradation:
    @ti.func
    def degradation(self, phi):
        d = 1.0 - phi
        return d * d + 1e-3


@pytest.fixture(scope="module")
def hex8():
    return _random_mesh(Hexahedron8R(reducedI=False, ti_type=ti.f64), _svk())


def _compare(mesh, make, label, skip=()):
    """Assemble with the element loop and the split form, each on a fresh operator."""
    expected = _run(mesh, make(), LOOP, _nw_engine.REFERENCE)
    result = _run(mesh, make(), SPLIT, _nw_engine.REFERENCE)
    _check(result, expected, label, skip)
    return result, expected


def test_history_route_without_geometric_stiffness(hex8):
    data = _point_data(hex8, False)

    def make():
        op = _history(hex8, geometric=False)
        # Without K_geo the exact variant also keeps the PK2 tangent.
        op._tl_tangent_symmetric = False
        _load(op, data)
        return [op]

    _compare(hex8, make, "history without K_geo")


@pytest.mark.parametrize("geometric", [True, False])
def test_st_venant_kirchhoff_groups(hex8, geometric):
    def make():
        ops = []
        for group in ([2, 9, 4, 0, 7], [1, 3, 5, 6, 8, 10]):
            op = MechanicalIntegrator(hex8)
            op._formulation = "total_lagrangian"
            op._geometric_stiffness = geometric
            op.set_constitutive_group(hex8.Constit, group)
            ops.append(op)
        return ops

    _compare(hex8, make, f"St. Venant-Kirchhoff groups, K_geo={geometric}")


def test_oriented_stateless_route(hex8, monkeypatch):
    monkeypatch.setattr(hex8, "Constit", _OrientedLaw())
    Q, _r = np.linalg.qr(np.random.default_rng(3).standard_normal((3, 3)))
    hex8.R_palette = ti.Matrix.field(3, 3, ti.f64, shape=2)
    hex8.R_palette.from_numpy(np.stack([np.eye(3), Q * np.linalg.det(Q)]))
    hex8.orient_id = ti.field(ti.i32, shape=NELM)
    hex8.orient_id.from_numpy((np.arange(NELM) % 2).astype(np.int32))

    def make():
        op = MechanicalIntegrator(hex8)
        op._formulation = "total_lagrangian"
        op._geometric_stiffness = op._oriented_eval_pk2 = True
        return [op]

    _compare(hex8, make, "oriented stateless law")


def test_checked_stateless_route_skips_inverted_points():
    """An inverted element adds nothing and raises the shared status, as in the loop."""
    ref = Hexahedron8R(reducedI=False, ti_type=ti.f64)
    nodes = ref.verts.to_numpy()
    X = np.stack(
        [nodes + 0.05 * np.random.default_rng(e).standard_normal((8, 3)) for e in range(5)]
    )
    U = 0.05 * np.random.default_rng(9).standard_normal((40, 3))
    U[16:24] = X[2] * [-2.0, 0.0, 0.0]  # element 2: F = diag(-1, 1, 1)
    mesh = _Mesh(ref, X, np.arange(40).reshape(5, 8), 40, U, _OrientedLaw())
    status = ti.field(ti.i32, shape=())

    def make():
        op = MechanicalIntegrator(mesh)
        op._formulation = "total_lagrangian"
        op._geometric_stiffness = True
        op.enable_checked_stateless_tl(status)
        return [op]

    raised = []
    results = []
    for form in (LOOP, SPLIT):
        status[None] = 0
        results.append(_run(mesh, make(), form, _nw_engine.REFERENCE))
        raised.append(status[None])
    assert raised == [1, 1]
    for K, diag in results:
        assert not K[2].any() and not diag[16:24].any()
    _check(results[1], results[0], "checked stateless law", skip=[2])


def test_plastic_contraction_and_deferred_failure(hex8):
    """The two-pass contraction of the plastic, GTN and registered finite-strain routes."""
    data = _point_data(hex8, False)

    def make():
        ops = []
        for group in ([2, 9, 4, 0, 7], [1, 3, 5, 6, 8, 10]):
            op = PlasticIntegrator(hex8)
            op._formulation = "total_lagrangian"
            op._geometric_stiffness = op._defer_finite_strain_failure = True
            op.set_constitutive_group(None, group)
            op._tl_Cmat.from_numpy(data[0])
            op._tl_Spk2.from_numpy(data[1])
            ops.append(op)
        return ops

    _compare(hex8, make, "plastic contraction")
    # A recorded failure voids the assembly: neither form touches the tangent or diagonal.
    for form in (LOOP, SPLIT):
        ops = make()
        for op in ops:
            op._tl_fs_status[None] = 1
        K, diag = _run(hex8, ops, form, _nw_engine.REFERENCE)
        assert np.isnan(K).all() and not diag.any()


def test_plastic_phase_field_contraction(hex8):
    data = _point_data(hex8, True)

    def make():
        # The constructor binds the damage state of a whole simulation; the contraction reads
        # only these attributes.
        op = PlasticPFIntegrator.__new__(PlasticPFIntegrator)
        op.Sim, op.float_ti, op.dim = hex8, ti.f64, 3
        op.NELM, op.nverts = hex8.NELM, hex8.nverts
        op._owned = op._grouped = False
        op._geometric_stiffness = True
        shape = (hex8.NELM, hex8.element.nGP)
        op._tl_Cmat = ti.Matrix.field(6, 6, ti.f64, shape=shape)
        op._tl_Spk2 = ti.Matrix.field(3, 3, ti.f64, shape=shape)
        op._tl_Cmat.from_numpy(data[0])
        op._tl_Spk2.from_numpy(data[1])
        return [op]

    _compare(hex8, make, "plastic phase field")


def test_elastic_phase_field_route(hex8):
    law = SimpleNamespace(
        **vars(hex8.Constit), has_asb=True, has_spall=False, PF_ASB=_Degradation()
    )
    hex8.Phi.from_numpy(np.random.default_rng(8).uniform(0.0, 0.8, NNODES))

    def make():
        # As above: the attributes that the mechanical tangent reads.
        op = ElasticPFIntegrator.__new__(ElasticPFIntegrator)
        op.Sim, op.float_ti, op.dim = hex8, ti.f64, 3
        op.NELM, op.nverts = hex8.NELM, hex8.nverts
        op._bound_constit = law
        op._owned = op._compact_phase = False
        op._owned_count = hex8.NELM
        op._formulation, op._geometric_stiffness = "total_lagrangian", True
        op._eig_init()
        return [op]

    _compare(hex8, make, "elastic phase field")


# --- Selection ------------------------------------------------------------------------------


class _FakeEngine:
    def __init__(self, version):
        self.CAPABILITIES_VERSION = version

    def supports(self, operation, **query):
        return True


def _pk2_split(*args):
    return _native_stiffness.split_assembly(_native_stiffness.STIFFNESS_COLUMN, *args)


@pytest.mark.parametrize("arch", ["x64", "arm64", "cuda"])
def test_selection(monkeypatch, arch):
    column = _native_stiffness.STIFFNESS_COLUMN
    monkeypatch.setattr(_nw_engine, "current_arch_name", lambda: arch)
    monkeypatch.setattr(_nw_engine, "engine", lambda: _FakeEngine(47))
    on_cuda = arch == "cuda"
    assert _pk2_split(ti.f64, 20, 27) is on_cuda
    assert _pk2_split(ti.f64, 20, 8) is on_cuda
    for args in ((ti.f32, 20, 27), (ti.f32, 20, 8), (ti.f64, 8, 8), (ti.f64, 10, 4)):
        assert not _pk2_split(*args)
    # The native column is a default unless the tangent is mirrored.
    assert _native_stiffness.use_native(column, ti.f64) is on_cuda
    assert not _native_stiffness.use_native(column, ti.f64, mirrored=True)
    # The reference path keeps the element loop; the native path splits on CUDA only.
    _nw_engine.set_path_override(_nw_engine.REFERENCE)
    assert not _pk2_split(ti.f64, 20, 27)
    _nw_engine.set_path_override(_nw_engine.NATIVE)
    assert _pk2_split(ti.f64, 20, 27) is on_cuda
    _nw_engine.set_path_override(None)
    _native_stiffness.set_form_override(LOOP)
    assert not _pk2_split(ti.f64, 20, 27)
    _native_stiffness.set_form_override(SPLIT)
    assert _pk2_split(ti.f32, 8, 8)
    # The column carries no shear factor, so engineering shear rows never split.
    assert not _pk2_split(ti.f64, 20, 27, 1.0)
    _native_stiffness.set_form_override(None)
    # Capabilities 46 have the PK1 column but not the PK2 one.
    monkeypatch.setattr(_nw_engine, "engine", lambda: _FakeEngine(46))
    assert not _pk2_split(ti.f64, 20, 27)


def test_only_total_lagrangian_routes_split(hex8):
    """Small strain, the kinematics of composite boxels, and hourglass control keep the loop."""
    _native_stiffness.set_form_override(SPLIT)
    op = MechanicalIntegrator(hex8)
    assert not op._tl_split_route()
    op._formulation = "total_lagrangian"
    assert op._tl_split_route()
    op._hourglass_control = True
    assert not op._tl_split_route()


def test_workspace_only_on_the_split_route(monkeypatch):
    """Under the CUDA rule the builder hook allocates for HEX20 only, with 8 or 27 points."""
    monkeypatch.setattr(_nw_engine, "current_arch_name", lambda: "cuda")
    monkeypatch.setattr(_nw_engine, "engine", lambda: _FakeEngine(47))
    for ref, allocates in (
        (Hexahedron8R(reducedI=False, ti_type=ti.f64), False),
        (Hex20(ti_type=ti.f64), True),
        (Hex20(ti_type=ti.f64, full_stiffness=True), True),
    ):
        # Only sizes matter here: no kernel may compile under the pretended backend.
        element = SimpleNamespace(nverts=ref.nverts, nGP=ref.nGP, IS_ENG=0.5)
        sim = SimpleNamespace(
            element=element, dim=3, default_fp=ti.f64, NELM=NELM, nverts=ref.nverts
        )
        op = MechanicalIntegrator(sim)
        op.setup_tangent_workspace()  # small strain
        assert not hasattr(sim, "_execution_storage")
        op._formulation = "total_lagrangian"
        op.setup_tangent_workspace()
        assert hasattr(sim, "_execution_storage") is allocates
        if allocates:
            split = sim._execution_storage._split
            assert split.payload_bytes == BATCH * ref.nGP * 20 * 30 * 8


# --- Newton ---------------------------------------------------------------------------------


def _hex20_box(ref, cells):
    """Coordinates and connectivity of a unit-cell HEX20 box in the element's node order."""
    corner = ref.verts.to_numpy().round().astype(int) + 1
    ids, xyz, icon = {}, [], []
    for cell in np.ndindex(*cells):
        row = []
        for key in map(tuple, corner + 2 * np.array(cell)):
            if key not in ids:
                ids[key] = len(xyz)
                xyz.append(np.array(key) / 2.0)
            row.append(ids[key])
        icon.append(row)
    return np.array(xyz), np.array(icon)


def _newton(mesh, op, fixed, target, form):
    """Displacements after each iteration of one load step, with residuals and conditioning."""
    n = mesh.U.shape[0]
    dofs = (3 * mesh.ICON.to_numpy()[:, :, None] + np.arange(3)).reshape(mesh.NELM, -1)
    free = np.setdiff1d(np.arange(3 * n), fixed)
    u = np.zeros(3 * n)
    iterates, residuals, condition = [], [], 0.0
    previous = _native_stiffness.set_form_override(form)
    try:
        for iteration in range(12):
            mesh.U.from_numpy(u.reshape(n, 3))
            mesh.Force.fill(0.0)
            op.Calc_Inner_Force()
            f = mesh.Force.to_numpy().reshape(-1)
            if iteration:
                residuals.append(np.abs(f[free]).max() / np.abs(f[fixed]).max())
                if residuals[-1] < 1e-11:
                    break
            op.Calc_Element_Stiffness()
            K = np.zeros((3 * n, 3 * n))
            np.add.at(K, (dofs[:, :, None], dofs[:, None, :]), mesh.Ktangent.to_numpy())
            du = np.zeros(3 * n)
            if not iteration:
                du[fixed] = target
            K_ff = K[np.ix_(free, free)]
            condition = max(condition, np.linalg.cond(K_ff))
            du[free] = np.linalg.solve(K_ff, -f[free] - K[np.ix_(free, fixed)] @ du[fixed])
            u = u + du
            iterates.append(u.copy())
    finally:
        _native_stiffness.set_form_override(previous)
    return iterates, residuals, condition


def test_newton_step_takes_the_same_iterates():
    """One finite-strain load step on ten HEX20 elements, in passes of 4, 4 and 2."""
    ref = Hex20(ti_type=ti.f64, full_stiffness=True)
    xyz, icon = _hex20_box(ref, (1, 2, 5))
    n = len(xyz)
    mesh = _Mesh(ref, xyz[icon], icon, n, np.zeros((n, 3)), _svk())
    assert mesh.NELM > 2 * BATCH
    mesh.Force = ti.Vector.field(3, ti.f64, shape=n)
    mesh.Stress = ti.Vector.field(6, ti.f64, shape=(mesh.NELM, ref.nGP))
    mesh.Strain = ti.Vector.field(6, ti.f64, shape=(mesh.NELM, ref.nGP))
    # Clamp one end; stretch and shear the other by 10 % and 15 % of the length.
    low, high = np.flatnonzero(xyz[:, 2] == 0.0), np.flatnonzero(xyz[:, 2] == 5.0)
    fixed = (3 * np.concatenate([low, high])[:, None] + np.arange(3)).reshape(-1)
    target = np.concatenate([np.zeros(3 * len(low)), np.tile([0.75, 0.0, 0.5], len(high))])
    # Rule-selected arithmetic: the native column on CUDA with a capable engine.
    op = MechanicalIntegrator(mesh)
    op._formulation = "total_lagrangian"
    op._geometric_stiffness = True
    loop, res_loop, condition = _newton(mesh, op, fixed, target, LOOP)
    split, res_split, _c = _newton(mesh, op, fixed, target, SPLIT)
    assert len(split) == len(loop) >= 4  # finite strain: several quadratic iterations
    assert res_loop[-1] < 1e-11 and res_split[-1] < 1e-11
    # An iterate inherits the relative tangent error times the condition number of K.
    bound = BOUND_EPS * EPS * condition * max(np.abs(u).max() for u in loop)
    difference = [np.abs(a - b).max() for a, b in zip(split, loop, strict=True)]
    print(f"Newton: {len(loop)} iterations, cond {condition:.3g}, differences {difference}")
    assert max(difference) <= bound < 1e-6
