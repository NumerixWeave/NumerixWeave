"""St. Venant-Kirchhoff TL force pass of the elastic integrator: ``ti.nw.elements`` body against the reference.

Both bodies run through the real ``MechanicalIntegrator.Calc_Inner_Force`` on the same
meshes of every 3-D element of tifem with each of its rules (HEX8 with 8 points or 1, TET4
with 1, TET10 with 4, HEX20 with 8 or 27), in f64 and f32: regular; distorted, with corners
moved by up to 10 % of the spacing and the mid-edge nodes of TET10 and HEX20 moved off their
edges; and larger meshes for the summation order. The loads are a small random displacement,
a rigid rotation of 60 degrees with a 10 % stretch, a shear with a folded node (points at
det F <= 0) and, on separate elements, det F of a few 1e-3. The internal force, the stored
Cauchy stress and Green-Lagrange strain and the absolute-force scatter are compared within the
bounds of ``_compare``. At small strain the native strain is also
checked against exact arithmetic, and under the rotation, at the origin and away from it, the
native force against 50-digit arithmetic. The assembled tangent is compared, in f64, with a
difference quotient of the force of either path. No computed float is compared bitwise, not even
between two runs of one body: the nodal scatter is a parallel atomic add, whose order changes
from run to run. Exact comparisons are kept for the det F count, the guard flag, the pattern of unwritten
or non-finite points and the zero force of a mesh whose every point is rejected.

What has no counterpart on some element: one bad point beside good ones needs several points
(not TET4 or the one-point HEX8); the folded node gives the one-point HEX8 no point at
det F <= 0; only TET4 on the unit simplex has exact gradients, so the other elements carry the
rounding of H in their small-strain bound.

The path is forced as the other adapters force it, with ``tisolvers._nw_engine``'s
``set_path_override`` while the kernel is chosen and compiled, one integrator per path. The
native cases skip on an engine without the ``elements.*`` entries for the dtype and backend;
the gate tests (default, fallback, routes the body does not cover) run on any Taichi. Each
refused route also runs its force pass on the reference kernel, on one element.

Runtimes: every test that builds fields runs on cpu-f64, cpu-f32, cuda-f64 and cuda-f32; the
tests of the path choice alone take both dtypes on whatever program is active. Compiling the
kernels takes nearly all the time of this file, and Taichi compiles a kernel once per
integrator. Each lane therefore has one Taichi program, and each element one ``_Rig`` in it:
fields large enough for every mesh of this file and one integrator per compiled variant (path,
guard, group), through which all meshes and loads go. The suite's
``ti.init(default_fp=ti.f64, arch=ti.cpu)`` is restored after each lane.
The CUDA lanes carry the suite's ``gpu`` marker (registered in ``tests/conftest.py``) and
skip when Taichi cannot start a CUDA program. ``pytest -m gpu <this file>`` runs only the
CUDA lanes; ``-m "not gpu"`` runs only the CPU lanes; no option runs all four. Every lane
checks the backend Taichi really started (``TI_ARCH`` in the environment overrides the one
requested) and skips with a message when it is another one.
"""

import gc
import itertools
import re
from contextlib import contextmanager
from decimal import Decimal, localcontext
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti
from taichi.lang import impl

from tisolvers import _nw_engine
from tisolvers.utils import native_elements
from tisolvers.utils.backend import is_cpu_arch

LOGGER_NAME = "tifem.FE_integrators.FE_integrator_Disp_Elastic"

E_MOD = 210.0
NU = 0.3
# The bounds are standard deviations of the rounding error, carried through the operations of each
# path (``_path_rounding``). A single value may differ by DEVIATIONS of them: 6 for the number of
# values compared (2e-9 for one normal value), times 1.4 for roundings that enter one result twice.
DEVIATIONS = 8
# The root mean square over all nodal values of one run is about 1 at most, with no such allowance.
RMS_DEVIATIONS = 2
# Relative error, in eps, that the negative control injects.
DEFECT_EPS = 1000
# Largest error of the native Green strain at small strain, in eps max|E|.
SMALL_STRAIN_ULP = 4
# Points with det F below this are reported apart (``weak`` of _compare): there 1 / det F amplifies
# the rounding, and a caller asserts that the bound still tests.
JF_GOOD = 0.5
# Fill value of Stress / Strain before a pass, so an unwritten point is visible.
SENTINEL = 7.0
# Cell size of the meshes.
SPACING = np.array([1.0, 0.8, 1.2])

# The 3-D elements of tifem with their default rules (HEX8 2x2x2, TET4 one point, TET10 four
# points, HEX20 2x2x2, which is its reduced rule), and all of them with every rule: also the
# one-point HEX8 and the 27-point HEX20.
ELEMENTS = ("hex8", "tet4", "tet10", "hex20")
KINDS = ("hex8", "hex8_1pt", "tet4", "tet10", "hex20", "hex20_27pt")
# Those with several Gauss points, which can have one bad point beside good ones.
MULTI_POINT_KINDS = ("hex8", "tet10", "hex20", "hex20_27pt")

_RUNTIMES = [
    pytest.param((ti.cpu, ti.f64), id="cpu-f64"),
    pytest.param((ti.cpu, ti.f32), id="cpu-f32"),
    pytest.param((ti.cuda, ti.f64), id="cuda-f64", marks=pytest.mark.gpu),
    pytest.param((ti.cuda, ti.f32), id="cuda-f32", marks=pytest.mark.gpu),
]


# Elements and nodes every rig has room for: 20^3 HEX8 with 21^3 nodes is the largest mesh.
CAPACITY = (8000, 9300)
# A lane starts a new program at this many SNode trees; Taichi 1.7.4 crashes on the 513th.
_TREE_LIMIT = 384
# The rigs of the active program, by element.
_RIGS = {}


class _Lane:
    """One backend and dtype, and the Taichi program its tests share."""

    def __init__(self, arch, fp):
        self.arch, self.fp, self.prog = arch, fp, None

    def start(self):
        _RIGS.clear()
        gc.collect()
        ti.reset()
        try:
            ti.init(arch=self.arch, default_fp=self.fp, offline_cache=False)
        except Exception as exc:  # any start-up failure means no such lane here
            pytest.skip(f"Taichi cannot start {self.arch}: {exc}")
        # ti.init falls back to the CPU when the requested GPU is missing, and TI_ARCH in the
        # environment overrides the requested arch in either direction.
        active = impl.current_cfg().arch
        if not (is_cpu_arch() if self.arch == ti.cpu else active == self.arch):
            pytest.skip(f"this lane needs {self.arch} but Taichi started {active} (TI_ARCH set?)")
        self.prog = impl.get_runtime().prog

    def ensure(self):
        """A new program when another one was started meanwhile or this one is nearly full."""
        prog = impl.get_runtime().prog
        if prog is not self.prog or prog.get_snode_tree_size() >= _TREE_LIMIT:
            self.start()


@pytest.fixture(scope="module", params=_RUNTIMES)
def lane(request, taichi_initialized):
    try:
        started = _Lane(*request.param)
        started.start()
        yield started
    finally:
        _RIGS.clear()
        gc.collect()
        ti.reset()
        ti.init(default_fp=ti.f64, arch=ti.cpu)


@pytest.fixture
def dtype(lane):
    """The floating type of the lane, whose program is active."""
    lane.ensure()
    return lane.fp


@pytest.fixture(params=[pytest.param(ti.f64, id="f64"), pytest.param(ti.f32, id="f32")])
def gate_dtype(request):
    """A dtype for the tests of the path choice alone: they build no field and launch no
    kernel, so any active program serves."""
    return request.param


def _native_available(dtype) -> bool:
    nw = _nw_engine.engine()
    if nw is None or nw.CAPABILITIES_VERSION < native_elements.MIN_CAPABILITIES_VERSION:
        return False
    arch = _nw_engine.current_arch_name()
    return all(
        _nw_engine.supports(op, dtype=str(dtype), arch=arch)
        for op in native_elements.FORCE_LOOP_OPERATIONS
    )


def _require_native(dtype):
    if not _native_available(dtype):
        pytest.skip(f"this Taichi has no ti.nw.elements force-loop entries for {dtype} here")


def _default_path(dtype):
    """The path the gate takes with nothing forced: native where this engine has the
    force-loop entries for ``dtype`` on the current backend (``QUALIFIED`` holds every
    covered triple), the reference otherwise (engine below capabilities 24, a missing entry,
    upstream Taichi)."""
    return _nw_engine.NATIVE if _native_available(dtype) else _nw_engine.REFERENCE


def _all_qualified(dtype):
    arch = _nw_engine.current_arch_name()
    return frozenset((op, str(dtype), arch) for op in native_elements.FORCE_LOOP_OPERATIONS)


def _fake_engine(version, missing=()):
    """A ``taichi.nw`` stand-in: ``CAPABILITIES_VERSION`` and ``supports`` only. ``asked``
    lists the operations ``supports`` was asked for."""
    asked = []

    def supports(operation, **query):
        asked.append(operation)
        return operation not in missing

    return SimpleNamespace(CAPABILITIES_VERSION=version, supports=supports, asked=asked)


def _np_type(dtype):
    return np.float32 if dtype == ti.f32 else np.float64


# ---------------------------------------------------------------------------
# Meshes (node order of the tifem reference elements).


def _ref_element(kind, dtype):
    if kind == "hex8":
        from tifem.Ref_elements.HEX8 import Hexahedron8R

        return Hexahedron8R(reducedI=False, ti_type=dtype)
    if kind == "hex8_1pt":
        from tifem.Ref_elements.HEX8 import Hexahedron8R

        return Hexahedron8R(reducedI=True, ti_type=dtype)
    if kind == "tet4":
        from tifem.Ref_elements.Tet4 import Tet4

        return Tet4(ti_type=dtype)
    if kind == "tet10":
        from tifem.Ref_elements.Tet10 import Tet10

        return Tet10(ti_type=dtype)
    if kind == "hex20":
        from tifem.Ref_elements.HEX20 import Hex20

        return Hex20(ti_type=dtype)
    if kind == "hex20_27pt":
        from tifem.Ref_elements.HEX20 import Hex20

        return Hex20(ti_type=dtype, full_stiffness=True)
    raise ValueError(kind)


def _midside_pairs(ref_verts):
    """(m, 2) local corner pairs whose midpoints are the mid-edge nodes of the element, in
    the element's node order, read from its reference coordinates; empty for a linear one."""
    n_corner = {10: 4, 20: 8}.get(len(ref_verts), len(ref_verts))
    pairs = np.array(list(itertools.combinations(range(n_corner), 2)))
    middles = ref_verts[pairs].mean(axis=1)
    picked = []
    for vert in ref_verts[n_corner:]:
        (match,) = np.flatnonzero((middles == vert).all(axis=1))
        picked.append(pairs[match])
    return np.array(picked, dtype=int).reshape(-1, 2)


def _linear_along_edges(values, conn, ref_verts):
    """Nodal ``values`` with each mid-edge value replaced by the mean of its two corners."""
    pairs = _midside_pairs(ref_verts)
    out = values.copy()
    if len(pairs):
        out[conn[:, -len(pairs) :]] = values[conn[:, pairs]].mean(axis=2)
    return out


def _mesh(kind, ref_verts, distorted, seed=11, cells=None):
    """Coordinates (N, 3) and connectivity (E, nverts) with positive reference Jacobians.

    ``cells`` defaults to 2x2x1 hexahedral cells or 2x1x1 cubes of six tetrahedra each. TET10
    and HEX20 are the same corner meshes with one node per edge, shared by the elements on it
    and numbered after the corners.

    ``distorted`` moves the corners by up to 10 % of the smallest spacing per component and,
    on TET10 and HEX20, each mid-edge node by up to a further 2.5 % off the middle of its
    edge, so the edges are curved. det J stays positive at every Gauss point for any draw:
    relative to the undistorted cell, each entry of J moves by at most 0.2 from the corners
    and at most 0.18 from the mid-edge nodes (the largest sum over those nodes of |dN/dxi|),
    and the determinant at those limits is still positive.
    """
    spacing = SPACING
    if kind.startswith("hex"):
        cells = cells or (2, 2, 1)
        patterns = ((np.rint(ref_verts[:8]).astype(int) + 1) // 2)[None]  # (1, 8, 3)
    else:
        # One tetrahedron per order in which a path along the axes crosses the cube.
        cells = cells or (2, 1, 1)
        patterns = np.zeros((6, 4, 3), dtype=int)
        for pattern, order in zip(patterns, itertools.permutations(range(3)), strict=True):
            for step, axis in enumerate(order):
                pattern[step + 1 :, axis] = 1
            if np.linalg.det((pattern[1:] - pattern[0]).T) < 0.0:
                pattern[[2, 3]] = pattern[[3, 2]]
    nx, ny, nz = cells
    stride = np.array([(ny + 1) * (nz + 1), nz + 1, 1])
    first = np.indices(cells).reshape(3, -1).T @ stride
    conn = (first[:, None, None] + patterns @ stride).reshape(-1, patterns.shape[1])
    coords = np.indices((nx + 1, ny + 1, nz + 1)).reshape(3, -1).T * spacing
    rng = np.random.default_rng(seed)
    if distorted:
        coords = coords + 0.1 * spacing.min() * rng.uniform(-1.0, 1.0, coords.shape)

    pairs = _midside_pairs(ref_verts)
    if len(pairs):
        n_corner = len(coords)
        ends = np.sort(conn[:, pairs], axis=-1).reshape(-1, 2).astype(np.int64)
        edges, edge_of = np.unique(ends[:, 0] * n_corner + ends[:, 1], return_inverse=True)
        middle = 0.5 * (coords[edges // n_corner] + coords[edges % n_corner])
        if distorted:
            middle = middle + 0.025 * spacing.min() * rng.uniform(-1.0, 1.0, middle.shape)
        coords = np.concatenate([coords, middle])
        conn = np.concatenate([conn, n_corner + edge_of.reshape(len(conn), -1)], axis=1)
    return coords.astype(np.float64), conn.astype(np.int32)


def _rig_mesh(kind, dtype, distorted, cells=None):
    return _mesh(kind, _rig(kind, dtype).verts, distorted, cells=cells)


def _single_element(kind, dtype):
    """One element on its own reference nodes (positive Jacobian)."""
    verts = _rig(kind, dtype).verts.astype(np.float64)
    return verts, np.arange(len(verts), dtype=np.int32).reshape(1, -1)


def _displacement(coords, amplitude=0.02, seed=5):
    rng = np.random.default_rng(seed)
    A = amplitude * rng.standard_normal((3, 3))
    return coords @ A.T + 0.5 * amplitude * rng.standard_normal(coords.shape)


def _rotation(degrees):
    """Rotation matrix about (1, 1, 1)."""
    axis = np.ones(3) / np.sqrt(3.0)
    theta = np.radians(degrees)
    K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def _rotation_with_stretch(coords, degrees=60.0, stretch=0.1):
    """u = (R diag(1 + stretch, 1, 1) - I) X, R a rotation about (1, 1, 1): F - I is O(1)."""
    F = _rotation(degrees) @ np.diag([1.0 + stretch, 1.0, 1.0])
    return coords @ (F - np.eye(3)).T


def _shear_with_fold(coords, gamma=1.0):
    """Simple shear u_x = gamma y, and the node nearest (1, 0, 1.2) pushed through the
    opposite faces (z -> -z - 1.2): the tets on that node reach det F <= 0, the rest keep
    det F = 1."""
    U = np.zeros_like(coords)
    U[:, 0] = gamma * coords[:, 1]
    node = int(np.argmin(np.linalg.norm(coords - np.array([1.0, 0.0, 1.2]), axis=1)))
    U[node, 2] = -2.0 * coords[node, 2] - 1.2
    return U


# ---------------------------------------------------------------------------
# Simulation double and runs.


def _elastic(dtype):
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic

    elastic = ElasticIsotropic({"E": E_MOD, "nu": NU, "rho": 1.0}, ti_type=dtype)
    return SimpleNamespace(is_eng=2.0, float_ti=dtype, StressModel=SimpleNamespace(elastic=elastic))


def _upload(field, values):
    """``values`` into the first rows of ``field``, zeros into the others."""
    dtype = np.int32 if field.dtype == ti.i32 else _np_type(field.dtype)
    full = np.zeros((field.shape[0], *values.shape[1:]), dtype=dtype)
    full[: len(values)] = values
    field.from_numpy(full)


def _make_sim(kind, dtype, n_elm, n_nodes):
    """The simulation double with room for ``n_elm`` elements and ``n_nodes`` nodes."""
    from tifem.Elements.Element_class_TL import Element

    ref = _ref_element(kind, dtype)
    nverts = ref.nverts

    @ti.data_oriented
    class Sim:
        def __init__(self):
            self.dim = 3
            self.NELM = n_elm
            self.Nnodes = n_nodes
            self.nverts = nverts
            self.default_fp = dtype
            self.debug = SimpleNamespace(assemble_full_K=False)
            self.ref_element = ref
            self.element = Element(ref)
            ngp = self.element.nGP
            self.ICON = ti.field(ti.i32, shape=(n_elm, nverts))
            self.position = ti.Vector.field(3, dtype, shape=n_nodes)
            self.Displacement = ti.Vector.field(3, dtype, shape=n_nodes)
            self.Force = ti.Vector.field(3, dtype, shape=n_nodes)
            self.Vol0 = ti.field(dtype, shape=(n_elm, ngp))
            self.Stress = ti.Vector.field(6, dtype, shape=(n_elm, ngp))
            self.Strain = ti.Vector.field(6, dtype, shape=(n_elm, ngp))
            # What get_el_pos reads: a test may replace ``position`` alone and still run the
            # reference kernel.
            self.xyz = self.position
            self.Constit = _elastic(dtype)

        @property
        def np_dtype(self):
            return _np_type(dtype)

        def load(self, coords, conn):
            """Put a mesh into the first rows of the fields."""
            _upload(self.position, coords)
            _upload(self.ICON, conn)
            self.Fill_Vol0(len(conn))

        @ti.func
        def get_el_pos(self, element):
            return ti.Matrix.rows([self.xyz[self.ICON[element, i]] for i in range(nverts)])

        @ti.func
        def getU(self, element):
            return ti.Matrix.rows([self.Displacement[self.ICON[element, i]] for i in range(nverts)])

        @ti.func
        def getU0(self, element):
            # Read by the history route only, whose test adds Displacement0.
            return ti.Matrix.rows(
                [self.Displacement0[self.ICON[element, i]] for i in range(nverts)]
            )

        @ti.kernel
        def Fill_Vol0(self, stop: ti.i32):
            for elm in range(stop):
                xyz = self.get_el_pos(elm)
                for GPi in range(self.element.nGP):
                    J, _dN = self.element.Jacobian_mat(GPi, xyz)
                    self.Vol0[elm, GPi] = J.determinant()

    return Sim()


def _tl_integrator(sim):
    from tifem.FE_integrators.FE_integrator_Disp_Elastic import MechanicalIntegrator

    integrator = MechanicalIntegrator(sim)
    integrator._formulation = "total_lagrangian"
    return integrator


def _build(kind, dtype, coords, conn):
    """A simulation double and integrator of their own, exactly as large as the mesh, so
    that a timing script can import it."""
    sim = _make_sim(kind, dtype, len(conn), len(coords))
    sim.load(coords, conn)
    return sim, _tl_integrator(sim)


@contextmanager
def _forced(path):
    """``path`` forced by the engine module's override; None forces nothing."""
    previous = _nw_engine.set_path_override(path)
    try:
        yield
    finally:
        _nw_engine.set_path_override(previous)


@contextmanager
def _tangent_form(form):
    """The total-Lagrangian tangent assembled by the element "loop" or the "split" form; None
    leaves the rule of ``_native_stiffness.split_assembly``."""
    from tifem.FE_integrators import _native_stiffness

    previous = _native_stiffness.set_form_override(form)
    try:
        yield
    finally:
        _native_stiffness.set_form_override(previous)


class _Rig:
    """The fields and the compiled force kernels of one element in the active program.

    A mesh fills the first rows of the fields and the kernels loop over its elements only, so
    every mesh and load uses the same kernels: one integrator per path, guard and group.
    """

    def __init__(self, kind, dtype):
        self.sim = _make_sim(kind, dtype, *CAPACITY)
        self.abs_force = ti.Vector.field(3, dtype, shape=self.sim.Nnodes)
        self.status = ti.field(ti.i32, shape=())
        self.verts = self.sim.ref_element.verts.to_numpy()
        self.dN = self.sim.ref_element.dN_qp.to_numpy()
        self.n_points = self.sim.element.nGP
        self._integrators = {}

    def new_integrator(self, guard=False, group=None):
        """An integrator that has chosen no path and compiled nothing."""
        it = _tl_integrator(self.sim)
        if group is not None:
            it.set_constitutive_group(_elastic(self.sim.default_fp), np.asarray(group))
        if guard:
            it.enable_tl_jacobian_guard(self.status)
        it.enable_abs_force(self.abs_force)
        return it

    def integrator(self, path, guard=False, group=None):
        """The shared integrator of a forced ``path``; it compiles on its first launch."""
        key = (path, guard, None if group is None else tuple(int(e) for e in group))
        if key not in self._integrators:
            self._integrators[key] = self.new_integrator(guard, group)
        return self._integrators[key]

    def launch(self, it, n_elements, U, path, direct=False):
        """Clear what a force pass writes and run one over the first ``n_elements``."""
        sim = self.sim
        if not it._grouped:
            it._owned_count = n_elements
        _upload(sim.Displacement, U)
        sim.Force.fill(0.0)
        self.abs_force.fill(0.0)
        sim.Stress.fill(SENTINEL)
        sim.Strain.fill(SENTINEL)
        self.status[None] = 0
        sim.element.reset_detF_warnings()
        with _forced(path):
            if direct:
                assert it._svk_force_native_route()
                it._calc_inner_force_native_range(it._owned_count)
            else:
                it.Calc_Inner_Force()
        if path is not None:
            assert it._svk_force_path == path

    def tangent_integrator(self, assembly):
        """The integrator of one tangent assembly ("reference" or "native" stiffness block in the
        element loop, or the "split" form), geometric part included."""
        key = ("tangent", assembly)
        if key not in self._integrators:
            sim, dtype = self.sim, self.sim.default_fp
            if not hasattr(sim, "Ktangent"):
                ndof = 3 * sim.nverts  # at most the six tetrahedra of one cube
                sim.Ktangent = ti.field(dtype, shape=(6, ndof, ndof))
                sim.GlobalDiag = ti.Vector.field(3, dtype, shape=sim.Nnodes)
            it = _tl_integrator(sim)
            it._geometric_stiffness = True
            self._integrators[key] = it
        return self._integrators[key]


def _rig(kind, dtype) -> _Rig:
    if kind not in _RIGS:
        _RIGS[kind] = _Rig(kind, dtype)
    return _RIGS[kind]


def _force_pass(
    kind, dtype, coords, conn, U, path, *, guard=False, group=None, direct=False, integrator=None
):
    """One ``Calc_Inner_Force`` with ``path`` forced; returns every quantity the pass writes.

    ``path=None`` forces nothing and needs an ``integrator`` of its own; the path the gate chose
    is returned as ``"path"``. ``group`` (element ids) binds a grouped elastic law owning those
    elements. ``direct`` launches the native kernel itself on a new integrator, with no path
    chosen (give ``path=None``).
    """
    rig = _rig(kind, dtype)
    sim = rig.sim
    sim.load(coords, conn)
    it = integrator
    if it is None:
        assert direct or path is not None
        it = rig.new_integrator(guard) if direct else rig.integrator(path, guard, group)
    rig.launch(it, len(conn), U, path, direct=direct)

    def rows(field, count, unwritten=None):
        values = field.to_numpy().astype(np.float64)
        if unwritten is not None:
            assert (values[count:] == unwritten).all(), "written past the end of the mesh"
        return values[:count]

    return {
        "path": it._svk_force_path,
        "force": rows(sim.Force, len(coords), 0.0),
        "abs_force": rows(rig.abs_force, len(coords), 0.0),
        "stress": rows(sim.Stress, len(conn), SENTINEL),
        "strain": rows(sim.Strain, len(conn), SENTINEL),
        "Vol0": rows(sim.Vol0, len(conn)),
        "detF_count": int(sim.element._detF_inv_count[None]),
        "status": int(rig.status[None]) if guard else None,
        "status_field": rig.status,
        "sim": sim,
    }


def _twin(obj, **changes):
    """A second instance with the attributes of ``obj``, some replaced: a test may change it, and
    kernels compile for it, without touching the rig."""
    twin = object.__new__(type(obj))
    twin.__dict__.update(obj.__dict__)
    twin.__dict__.update(changes)
    return twin


def _own_case(kind, dtype, coords, conn):
    """A twin of the rig's simulation as large as the mesh, and a new integrator on it."""
    sim = _rig(kind, dtype).sim
    sim.load(coords, conn)
    twin = _twin(sim, NELM=len(conn), Nnodes=len(coords), element=_twin(sim.element))
    return twin, _tl_integrator(twin)


def _record_launches(it):
    """Replace both force kernels of ``it`` by a recorder; returns its list."""
    launched = []
    it._calc_inner_force_range = lambda stop: launched.append((_nw_engine.REFERENCE, stop))
    it._calc_inner_force_native_range = lambda stop: launched.append((_nw_engine.NATIVE, stop))
    return launched


# ---------------------------------------------------------------------------
# Tolerances.


def _c_voigt():
    """The 6x6 of ``ElasticIsotropic.get_Lmat(2)``: S_voigt = C E_voigt, tensorial shear."""
    lam = E_MOD * NU / ((1 + NU) * (1 - 2 * NU))
    mu = E_MOD / (2 * (1 + NU))
    C = np.zeros((6, 6))
    C[:3, :3] = lam
    C[range(6), range(6)] += 2.0 * mu
    return C


def _eps(dtype):
    return float(np.finfo(np.float32 if dtype == ti.f32 else np.float64).eps)


def _kinematics(sim, coords, conn, U):
    """Per (element, point), in f64 numpy: F, det F, S, sigma, P, dN_dX and the signed point
    volume w det J (J = X^T dN, dN_dX = dN J^-1, H = U^T dN_dX, F = I + H,
    E = (H + H^T + H^T H) / 2, S = C E, sigma = F S F^T / det F).
    """
    dN = sim.ref_element.dN_qp.to_numpy().astype(np.float64)  # (Q, n, 3)
    w = sim.ref_element.GPs.to_numpy().astype(np.float64)[:, 3]  # (Q,)
    X = coords[conn]  # (E, n, 3)
    Ue = U[conn]
    J = np.einsum("eni,qnj->eqij", X, dN)
    Jinv = np.linalg.inv(J)
    dNdX = np.einsum("qnk,eqkj->eqnj", dN, Jinv)
    H = np.einsum("eni,eqnj->eqij", Ue, dNdX)
    F = np.eye(3) + H
    Jf = np.linalg.det(F)
    S = _law(0.5 * (H + np.swapaxes(H, -1, -2) + np.swapaxes(H, -1, -2) @ H))
    P = F @ S
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma = P @ np.swapaxes(F, -1, -2) / Jf[..., None, None]
    dV = w[None, :] * np.linalg.det(J)
    return {
        "F": F,
        "Jf": Jf,
        "S": S,
        "sigma": sigma,
        "P": P,
        "dNdX": dNdX,
        "dV": dV,
    }


# Rows and columns of the Voigt components xx, yy, zz, xy, xz, yz, and back.
_VOIGT = (np.array([0, 1, 2, 0, 0, 1]), np.array([0, 1, 2, 1, 2, 2]))
_FROM_VOIGT = np.array([[0, 3, 4], [3, 1, 5], [4, 5, 2]])


def _law(E):
    """S = C : E for symmetric 3x3 matrices."""
    return (E[..., _VOIGT[0], _VOIGT[1]] @ _c_voigt().T)[..., _FROM_VOIGT]


def _T(A):
    return np.swapaxes(A, -1, -2)


def _mul(A, a, B, b):
    """A @ B and its variance: of A and B (``a``, ``b``), and one rounding per product and sum."""
    terms = A[..., :, :, None] * B[..., None, :, :]
    sums = np.cumsum(terms, axis=-2)
    own = (terms**2).sum(axis=-2) + (sums[..., 1:, :] ** 2).sum(axis=-2)
    return sums[..., -1, :], a @ B**2 + A**2 @ b + own


def _twice(A):
    """Variance of M + M^T for the variances ``A`` of M; a diagonal entry is added to itself."""
    return (A + _T(A)) * (1.0 + np.eye(3))


def _cofactors(M):
    i, j = [1, 2, 0], [2, 0, 1]
    p = M[..., i, :][..., :, i] * M[..., j, :][..., :, j]
    q = M[..., i, :][..., :, j] * M[..., j, :][..., :, i]
    return p - q, p**2 + q**2 + (p - q) ** 2


def _determinant(M, m):
    """det M, the variance that M's own (``m``) gives it, and that of its evaluation."""
    K, k = _cofactors(M)
    terms = M[..., 0, :] * K[..., 0, :]
    sums = np.cumsum(terms, axis=-1)
    own = (M[..., 0, :] ** 2 * k[..., 0, :]).sum(axis=-1)
    own = own + (terms**2).sum(axis=-1) + (sums[..., 1:] ** 2).sum(axis=-1)
    return sums[..., -1], (K**2 * m).sum(axis=(-1, -2)), own


def _path_rounding(dtype, sim, coords, conn, U, path):
    """Variances of the strain, stress (E, Q, 3, 3) and nodal force (N, 3) of one path, in f64.

    Every rounding is taken as independent and of size u = eps / 2, relative to the number
    rounded, and the statements of the kernel are followed: J = X^T D, J^-1, H, F = I + H, E,
    S = C E, P = F S, sigma = P F^T / det F, then P (D J^-1)^T on the reference and
    (P J^-T) D^T on the native path, the sum over the points and the scatter. The size of X and
    u, a rotation, the stretch, a skewed J and a small det F enter through the operands.
    """
    u = 0.5 * _eps(dtype)
    D = sim.ref_element.dN_qp.to_numpy().astype(np.float64)
    w = sim.ref_element.GPs.to_numpy().astype(np.float64)[:, 3]
    X, V = coords[conn][:, None], U[conn][:, None]  # (E, 1, n, 3)
    if path == "native":  # relative to node 0
        X, V = X - X[:, :, :1], V - V[:, :, :1]
        J, j = _mul(_T(X), _T(X) ** 2, D, 0.0 * D)
    else:
        # The columns of the rounded table do not sum to exactly zero: X_0 and u_0 leave a rest.
        rest = D.sum(axis=1)[None, :, None, :] / u
        J, j = _mul(_T(X), 0.0 * _T(X), D, 0.0 * D)
        j = j + (_T(X[:, :, :1]) * rest) ** 2
    detJ, from_J, own_J = _determinant(J, j)
    K, k = _cofactors(J)
    d2 = detJ[..., None, None] ** 2
    Jinv = _T(K) / detJ[..., None, None]
    jinv = Jinv**2 @ j @ Jinv**2 + _T(k) / d2 + Jinv**2 * (own_J[..., None, None] / d2 + 2.0)
    if path == "native":
        H, h = _mul(*_mul(_T(V), _T(V) ** 2, D, 0.0 * D), Jinv, jinv)
    else:
        G, g = _mul(D, 0.0 * D, Jinv, jinv)
        H, h = _mul(_T(V), 0.0 * _T(V), G, g)
        h = h + ((_T(V[:, :, :1]) * rest) @ Jinv) ** 2
    F = np.eye(3) + H
    f = h + F**2

    # E from H on the native path, from F^T F - I on the reference.
    first = H if path == "native" else F
    square, product = _mul(_T(first), 0.0 * first, first, 0.0 * first)
    E = 0.5 * (H + _T(H) + _T(H) @ H)
    e = 0.25 * _twice(_T(F) ** 2 @ (h if path == "native" else f)) + 0.25 * product + 2.0 * E**2
    e = e + 0.25 * ((H + _T(H)) ** 2 if path == "native" else (square - np.eye(3)) ** 2)
    S, s = _mul(
        _c_voigt(),
        np.zeros((6, 6)),
        E[..., _VOIGT[0], _VOIGT[1]][..., None],
        e[..., _VOIGT[0], _VOIGT[1]][..., None],
    )
    S, s = S[..., 0][..., _FROM_VOIGT], s[..., 0][..., _FROM_VOIGT]
    P, p = _mul(F, f, S, s)

    detF, from_F, own_F = _determinant(F, f)
    with np.errstate(divide="ignore", invalid="ignore"):
        _P, own_P = _mul(F, 0.0 * f, S, 0.0 * s)
        tau, own_tau = _mul(P, own_P, _T(F), 0.0 * F)
        change = _twice(f @ _T(P) ** 2) + F**2 @ s @ _T(F) ** 2 + own_tau
        J2 = detF[..., None, None] ** 2
        sigma = change / J2 + tau**2 / J2 * ((from_F + own_F)[..., None, None] / J2 + 2.0)

    if path == "native":
        fe, v = _mul(*_mul(P, p, _T(Jinv), _T(jinv)), _T(D), 0.0 * _T(D))
    else:
        # (B + B_NL)^T S meets S with I and with H apart, so both are operands beside P.
        _HS, apart = _mul(H, 0.0 * H, S, 0.0 * S)
        fe, v = _mul(P, p + apart + S**2, _T(G), _T(g))
    volume = (w * detJ)[..., None, None]
    dvolume = (w**2 * (from_J + own_J))[..., None, None] + 2.0 * volume**2
    v = v * volume**2 + fe**2 * dvolume
    sums = np.cumsum(fe * volume, axis=1)
    force_e = _T(sums[:, -1]).reshape(-1, 3)
    var_e = _T(v.sum(axis=1) + (sums**2).sum(axis=1)).reshape(-1, 3)
    # The scatter adds the elements of a node in any order: each partial sum is at most sum |f_e|.
    nodes = conn.ravel()
    force, largest = np.zeros((2, len(coords), 3))
    np.add.at(force, nodes, var_e)
    np.add.at(largest, nodes, np.abs(force_e))
    elements = np.bincount(nodes, minlength=len(coords))[:, None]
    force = force + np.maximum(elements - 1, 0) * largest**2
    return {"strain": e, "stress": sigma, "force": force}


def _operand_sums(kin, conn, n_nodes):
    """T, the sum of |w detJ P_cj dN_dX_aj| over the elements, points and j of each node: with
    eps the unit in which a force difference is reported."""
    terms = np.abs(kin["dV"])[..., None, None] * np.einsum(
        "eqcj,eqaj->eqac", np.abs(kin["P"]), np.abs(kin["dNdX"])
    )
    out = np.zeros((n_nodes, 3))
    np.add.at(out, conn.ravel(), terms.sum(axis=1).reshape(-1, 3))
    return out


def _check(diff, deviation, what, limit=DEVIATIONS):
    """Every ``diff`` within ``limit`` standard deviations; on failure the message gives the worst
    case. A deviation that is not finite fails: it would accept any difference."""
    diff = np.asarray(diff, dtype=float)
    deviation = np.broadcast_to(np.asarray(deviation, dtype=float), diff.shape)
    if not np.isfinite(deviation).all():
        raise AssertionError(f"{what}: {int((~np.isfinite(deviation)).sum())} bound(s) not finite")
    ok = diff <= limit * deviation
    if not ok.all():
        ratio = np.nan_to_num(_in_units(diff, deviation), nan=np.inf)
        worst = np.unravel_index(np.argmax(np.where(ok, -np.inf, ratio)), diff.shape)
        raise AssertionError(
            f"{what}: {int((~ok).sum())} value(s) out of bound; worst difference = "
            f"{diff[worst]:.3e} > {limit * deviation[worst]:.3e} ({ratio[worst]:.1f} standard "
            f"deviations of its rounding error)"
        )


def _in_units(diff, unit):
    return diff / np.maximum(unit, np.finfo(float).tiny)


def _compare(dtype, nat, ref, coords, conn, U):
    """Native against reference: force, absolute force, strain and stress, value by value.

    The two paths round different operations of the same formula, so their difference has the
    sum of the two variances of ``_path_rounding``, and |diff| <= DEVIATIONS standard deviations.
    These grow with rotation and distance (operands of J and F larger than the result), with the
    strain (|F|) and as 1 / det F for the stress; there is no fitted constant.

    What the bounds do not see: a loss of accuracy below them, as of a body that rounds a few
    times more often. ``test_the_bounds_reject_a_small_defect`` states the smallest relative
    error they reject. The unwritten (SENTINEL) points and the non-finite values must be the same.

    Returns the kinematics with ``force_ulp`` and ``force_deviations``, the largest force
    difference in eps T (``_operand_sums``) and in standard deviations, and, when there are
    points with det F < JF_GOOD, ``weak``, their mask, ``weak_tol`` and ``weak_sigma``.
    """
    kin = _kinematics(ref["sim"], coords, conn, U)
    args = (dtype, ref["sim"], coords, conn, U)
    both = [_path_rounding(*args, path) for path in ("reference", "native")]
    deviation = {
        key: 0.5 * _eps(dtype) * np.sqrt(both[0][key] + both[1][key])
        for key in ("force", "stress", "strain")
    }
    for key in ("stress", "strain"):
        deviation[key] = deviation[key][..., _VOIGT[0], _VOIGT[1]]

    T = _operand_sums(kin, conn, len(coords))
    diff = np.abs(nat["force"] - ref["force"])
    kin["force_ulp"] = float(_in_units(diff, _eps(dtype) * T).max())
    kin["force_deviations"] = float(_in_units(diff, deviation["force"]).max())
    assert DEVIATIONS * deviation["force"].max() < 1.0e-2 * T.max(), (
        "the force bound is not small against the force"
    )
    _check(diff, deviation["force"], "force")
    _check(np.abs(nat["abs_force"] - ref["abs_force"]), deviation["force"], "abs_force")

    for key in ("stress", "strain"):
        np.testing.assert_array_equal(
            ref[key] == SENTINEL, nat[key] == SENTINEL, err_msg=f"unwritten {key} points"
        )
        np.testing.assert_array_equal(
            np.isfinite(ref[key]), np.isfinite(nat[key]), err_msg=f"non-finite {key} values"
        )
    written = np.all(
        (ref["stress"] != SENTINEL) & np.isfinite(ref["stress"]) & np.isfinite(ref["strain"]),
        axis=-1,
    )
    if not written.any():
        return kin
    weak = written & (kin["Jf"] < JF_GOOD)
    assert (kin["Jf"][weak] != 0.0).all(), "a written point at det F == 0 has no stress bound"
    for key, what in (("strain", "Green strain"), ("stress", "Cauchy stress")):
        _check(np.abs(nat[key] - ref[key])[written], deviation[key][written], what)
    if weak.any():
        kin.update(
            weak=weak,
            weak_tol=DEVIATIONS * deviation["stress"][weak].max(axis=-1),
            weak_sigma=np.linalg.norm(kin["sigma"][weak], axis=(-1, -2)),
        )
    return kin


def _kinematic_failure_text(status):
    """The explicit strategy's error for a raised TL kinematic flag, from its own reader.

    The strategy is a real instance without its constructor, which needs a whole simulation;
    the reader uses the operator, the step size and the class defaults only.
    """
    from tifem.Sim_managers.strategies.explicit_dynamic import ExplicitDynamicStrategy

    class _Operator:
        @property
        def kinematic_status(self):
            return status

    strategy = ExplicitDynamicStrategy.__new__(ExplicitDynamicStrategy)
    strategy._mech_op = _Operator()
    strategy._dt = 1.0e-3
    with pytest.raises(RuntimeError) as err:
        strategy._raise_on_kinematic_failure(0.0)
    return str(err.value)


# ---------------------------------------------------------------------------
# Both paths.


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("distorted", [False, True], ids=["regular", "distorted"])
@pytest.mark.parametrize("guard", [False, True], ids=["unguarded", "guarded"])
def test_native_force_and_stored_quantities_match_reference(dtype, kind, distorted, guard):
    _require_native(dtype)
    coords, conn = _rig_mesh(kind, dtype, distorted)
    U = _displacement(coords)
    ref = _force_pass(kind, dtype, coords, conn, U, "reference", guard=guard)
    nat = _force_pass(kind, dtype, coords, conn, U, "native", guard=guard)

    assert (ref["Vol0"] > 0.0).all()
    assert np.isfinite(ref["force"]).all() and np.abs(ref["force"]).max() > 0.0
    _compare(dtype, nat, ref, coords, conn, U)
    assert (ref["stress"] != SENTINEL).all() and (nat["stress"] != SENTINEL).all()
    assert nat["detF_count"] == ref["detF_count"] == 0
    assert nat["status"] == ref["status"]
    if guard:
        assert ref["status"] == 0


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("load", ["small", "rotation"])
def test_the_bounds_reject_a_small_defect(dtype, load, kind):
    """Negative control: a relative error of DEFECT_EPS eps (1.2e-4 in f32, 2.2e-13 in f64) put into the
    native force, one nodal force component, the stress or the strain fails ``_compare``.

    A wrong factor, sign or index is far larger. Smaller errors pass, and so does a body that only
    rounds more often; the 50-digit test below limits that for the native path.
    """
    _require_native(dtype)
    coords, conn = _rig_mesh(kind, dtype, True)
    U = _displacement(coords) if load == "small" else _rotation_with_stretch(coords)
    ref = _force_pass(kind, dtype, coords, conn, U, "reference")
    nat = _force_pass(kind, dtype, coords, conn, U, "native")
    _compare(dtype, nat, ref, coords, conn, U)
    defect = DEFECT_EPS * _eps(dtype)
    one_component = np.zeros_like(nat["force"])
    one_component.flat[np.abs(nat["force"]).argmax()] = defect
    for key, relative, message in (
        ("force", defect, "^force: "),
        ("force", one_component, "^force: 1 value"),
        ("stress", defect, "^Cauchy stress: "),
        ("strain", defect, "^Green strain: "),
    ):
        wrong = {**nat, key: nat[key] * (1.0 + relative)}
        with pytest.raises(AssertionError, match=message):
            _compare(dtype, wrong, ref, coords, conn, U)


@pytest.mark.parametrize("kind", KINDS)
def test_large_rotation_with_stretch_matches_reference(dtype, kind):
    """60-degree rigid rotation with a 10 % stretch: F - I is O(1), so P = F S, not S."""
    _require_native(dtype)
    coords, conn = _rig_mesh(kind, dtype, True)
    U = _rotation_with_stretch(coords)
    ref = _force_pass(kind, dtype, coords, conn, U, "reference")
    nat = _force_pass(kind, dtype, coords, conn, U, "native")
    assert np.abs(ref["strain"]).max() > 0.09  # E_xx of the stretch: 0.105
    _compare(dtype, nat, ref, coords, conn, U)
    assert nat["detF_count"] == ref["detF_count"] == 0


def _decimals(values):
    """The stored values as an object array of ``Decimal`` (the conversion is exact)."""
    flat = [Decimal(float(v)) for v in np.ravel(values)]
    return np.array(flat, dtype=object).reshape(np.shape(values))


def _force_in_50_digits(sim, conn):
    """The nodal force of the stored coordinates, displacements, shape derivatives and
    weights, in 50-digit arithmetic (``Decimal``).

    Coordinates and displacements are taken relative to node 0 of each element. For shape
    derivatives that sum to zero this changes nothing; with the rounded tables it keeps the
    result independent of where the mesh is.
    """
    with localcontext() as context:
        context.prec = 50
        n_nodes = conn.max() + 1
        X = _decimals(sim.position.to_numpy()[:n_nodes])
        U = _decimals(sim.Displacement.to_numpy()[:n_nodes])
        tables = [_decimals(table) for table in sim.ref_element.dN_qp.to_numpy()]
        weights = _decimals(sim.ref_element.GPs.to_numpy()[:, 3])
        young, nu = Decimal(E_MOD), Decimal(NU)
        lam = young * nu / ((1 + nu) * (1 - 2 * nu))
        mu = young / (2 * (1 + nu))
        eye = np.eye(3, dtype=int).astype(object)
        force = np.full(X.shape, Decimal(0), dtype=object)
        for nodes in conn:
            X_el = X[nodes] - X[nodes[0]]
            U_el = U[nodes] - U[nodes[0]]
            for dN, weight in zip(tables, weights, strict=True):
                J = X_el.T @ dN
                detJ = sum(
                    J[0, k]
                    * (
                        J[1, (k + 1) % 3] * J[2, (k + 2) % 3]
                        - J[1, (k + 2) % 3] * J[2, (k + 1) % 3]
                    )
                    for k in range(3)
                )
                dN_dX = dN @ _exact_inverse(J)
                F = U_el.T @ dN_dX + eye
                strain = (F.T @ F - eye) / 2
                trace = strain[0, 0] + strain[1, 1] + strain[2, 2]
                P = F @ (eye * (lam * trace) + strain * (2 * mu))
                force[nodes] += (dN_dX @ P.T) * (weight * detJ)
        return force


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("offset", [0, 10], ids=["at_origin", "ten_cells_away"])
def test_large_rotation_is_accurate_to_its_operands(dtype, offset, kind, record_property):
    """The rotation test with the mesh where the builder puts it and ten cells from the
    centre of rotation in each direction: the native force against the force in 50-digit
    arithmetic, not against the reference.

    The displacements grow with the distance from the centre. The native path takes X and u
    relative to node 0 of the element, so its terms keep the size of the element's own
    deformation. The limits are those of the native path's own rounding (``_path_rounding``),
    DEVIATIONS for one value and RMS_DEVIATIONS for the root mean square, which sees a loss of
    accuracy at all nodes that the first would pass.

    The reference loses more away from the origin, and its error is reported (test property
    and output), not asserted: it sums X^T dN and u^T dN_dX from the nodal values as stored, so
    both are rounded at the size of X and u. It is outside what this file checks and belongs
    with NumerixWeave issue 1424.
    """
    _require_native(dtype)
    coords, conn = _rig_mesh(kind, dtype, True)
    coords = coords + offset * SPACING
    U = _rotation_with_stretch(coords)
    runs = {
        path: _force_pass(kind, dtype, coords, conn, U, path) for path in ("reference", "native")
    }
    sim = runs["native"]["sim"]
    exact = _force_in_50_digits(sim, conn)

    T = _operand_sums(_kinematics(sim, coords, conn, U), conn, len(coords))
    variance = _path_rounding(dtype, sim, coords, conn, U, "native")["force"]
    deviation = 0.5 * _eps(dtype) * np.sqrt(variance)
    errors, rms = {}, {}
    for path, run in runs.items():
        assert np.isfinite(run["force"]).all(), path
        errors[path] = np.abs((_decimals(run["force"]) - exact).astype(float))
        ulp = float(_in_units(errors[path], _eps(dtype) * T).max())
        rms[path] = float(np.sqrt((_in_units(errors[path], deviation) ** 2).mean()))
        record_property(f"{path}_force_error_ulp", ulp)
        record_property(f"{path}_force_error_rms_deviations", rms[path])
        print(
            f"{kind}, {path}: force error {ulp:.1f} eps T, rms {rms[path]:.2f} deviations of the "
            f"native path, {offset} cells from the origin"
        )
    assert DEVIATIONS * deviation.max() < 1.0e-2 * T.max(), "the bound is not small"
    _check(errors["native"], deviation, "native force error")
    assert rms["native"] <= RMS_DEVIATIONS


@pytest.mark.parametrize("kind", [k for k in KINDS if k != "hex8_1pt"])
def test_shear_with_folded_node_matches_reference(dtype, kind):
    """Large shear with points at det F <= 0, unguarded: every value is stored on both paths.

    The bounds of ``_compare`` hold at every point, the det F count must be equal.

    On a hexahedron det F = 1 - 3 N(x) N(y) for the folded node: below zero at the points
    nearest to it and never within 0.2 of zero, so the count does not depend on rounding. The
    one-point HEX8 has only N(x) N(y) = 1/4, det F = 1/4, and no such point.
    """
    _require_native(dtype)
    ref_verts = _rig(kind, dtype).verts
    coords, conn = _mesh(kind, ref_verts, False)
    U = _linear_along_edges(_shear_with_fold(coords), conn, ref_verts)
    ref = _force_pass(kind, dtype, coords, conn, U, "reference")
    nat = _force_pass(kind, dtype, coords, conn, U, "native")
    kin = _compare(dtype, nat, ref, coords, conn, U)
    # The case must hold both kinds of point.
    assert (kin["Jf"] <= 0.0).any() and (kin["Jf"] >= JF_GOOD).any()
    assert nat["detF_count"] == ref["detF_count"] == int((kin["Jf"] <= 0.0).sum())


@pytest.mark.parametrize("kind", KINDS)
def test_nearly_flattened_element_meets_a_stress_bound_that_still_tests(
    dtype, kind, record_property
):
    """Separate elements at |det F| of 2e-3 and 5e-3, both signs, unguarded.

    There 1 / det F amplifies rounding by some hundreds, and the stress bound must still be
    far below the stress it bounds: finite and under 0.1 |sigma|. No node is shared, so each element has its own homogeneous F = R diag(s, 1, det F / s); an isoparametric
    element reproduces it at every point, with moved corners and curved edges too.

    A column of F is here a small difference of operands of size 1 and more, which the force bound
    follows; the largest difference is reported (``force_ulp``, ``force_deviations``).
    """
    _require_native(dtype)
    element, _ = _single_element(kind, dtype)
    n_corner = len(element) - len(_midside_pairs(element))
    rng = np.random.default_rng(3)
    moved = element.copy()
    moved[:n_corner] += 0.05 * rng.uniform(-1.0, 1.0, (n_corner, 3))
    one = np.arange(len(element)).reshape(1, -1)
    moved = _linear_along_edges(moved, one, element)
    moved[n_corner:] += 0.0125 * rng.uniform(-1.0, 1.0, (len(element) - n_corner, 3))
    dets = np.array([5.0e-3, -5.0e-3, 2.0e-3, 1.05])
    stretches = np.array([1.0, 1.0, 1.0, 1.05])
    R = _rotation(40.0)
    coords = np.concatenate([moved] * len(dets))
    U = np.concatenate(
        [
            moved @ (R @ np.diag([s, 1.0, det / s]) - np.eye(3)).T
            for s, det in zip(stretches, dets, strict=True)
        ]
    )
    conn = np.arange(len(coords), dtype=np.int32).reshape(len(dets), -1)
    ref = _force_pass(kind, dtype, coords, conn, U, "reference")
    nat = _force_pass(kind, dtype, coords, conn, U, "native")
    kin = _compare(dtype, nat, ref, coords, conn, U)
    for name in ("force_ulp", "force_deviations"):
        record_property(name, kin[name])
        print(f"{kind}: largest force difference, {name} = {kin[name]:.1f}")

    n_points = kin["Jf"].shape[1]
    np.testing.assert_allclose(kin["Jf"], np.repeat(dets[:, None], n_points, axis=1), rtol=1e-9)
    assert (ref["stress"] != SENTINEL).all() and np.isfinite(ref["stress"]).all()
    weak_det = np.abs(kin["Jf"][kin["weak"]])
    assert len(weak_det) == 3 * n_points
    assert ((weak_det >= 1.0e-3) & (weak_det <= 1.0e-2)).all()
    assert np.isfinite(kin["weak_tol"]).all()
    assert (kin["weak_tol"] < 0.1 * kin["weak_sigma"]).all()
    assert nat["detF_count"] == ref["detF_count"] == n_points


def _exact_green_strain(H):
    """E = (H + H^T + H^T H) / 2 of the values of H (floats or ``Fraction``), in rational
    arithmetic (no rounding): 6 ``Fraction`` in the order xx, yy, zz, xy, xz, yz, tensorial
    shear."""
    h = [[v if isinstance(v, Fraction) else Fraction(float(v)) for v in row] for row in H]
    return [
        (h[i][j] + h[j][i] + sum(h[k][i] * h[k][j] for k in range(3))) / 2
        for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    ]


def test_native_small_strain_is_accurate_to_a_few_ulp(dtype, record_property):
    """Stored Green strain of both paths at |H| of about 1e-6, against the exact E of H.

    Separate TET4 elements on the unit simplex with node 0 fixed. The coordinates and shape
    derivatives are 0 and +-1, so J = J^-1 = I are exact, and the displacement of node j + 1
    is column j of H: H is the stored displacements, with no rounding of its own.

    Asserted: the native strain is within SMALL_STRAIN_ULP eps max|E| of the exact value, per
    element. The reference forms (F^T F - I) / 2, which loses about 1 / |E| in relative
    accuracy; its error is reported (test property and output), not asserted.
    """
    _require_native(dtype)
    n_elements = 16
    tet, _ = _single_element("tet4", dtype)
    np.testing.assert_array_equal(tet, np.vstack([np.zeros(3), np.eye(3)]))
    H = 1.0e-6 * np.random.default_rng(17).uniform(-1.0, 1.0, (n_elements, 3, 3))
    H = H.astype(_np_type(dtype))
    U = np.zeros((n_elements, 4, 3), dtype=H.dtype)
    U[:, 1:] = np.swapaxes(H, 1, 2)
    U = U.reshape(-1, 3)
    coords = np.tile(tet, (n_elements, 1))
    conn = np.arange(len(coords), dtype=np.int32).reshape(n_elements, 4)

    exact = [_exact_green_strain(h) for h in H]
    errors = {}
    for path in ("reference", "native"):
        strain = _force_pass("tet4", dtype, coords, conn, U, path)["strain"][:, 0]
        assert np.isfinite(strain).all(), path
        errors[path] = max(
            float(max(abs(Fraction(float(s)) - e) for s, e in zip(row, ex, strict=True)))
            / float(max(abs(e) for e in ex))
            / _eps(dtype)
            for row, ex in zip(strain, exact, strict=True)
        )
        record_property(f"{path}_strain_error_ulp", errors[path])
        print(f"{path}: Green strain error {errors[path]:.3g} eps max|E| at |H| ~ 1e-6")
    assert errors["native"] <= SMALL_STRAIN_ULP


def _fractions(values):
    """The stored values as an object array of ``Fraction``."""
    flat = [Fraction(float(v)) for v in np.ravel(values)]
    return np.array(flat, dtype=object).reshape(np.shape(values))


def _exact_inverse(J):
    """Inverse of a 3x3 object array of ``Fraction`` (exact) or ``Decimal`` (in the precision
    of the context), by cofactors."""
    cof = [
        [
            J[(i + 1) % 3, (k + 1) % 3] * J[(i + 2) % 3, (k + 2) % 3]
            - J[(i + 1) % 3, (k + 2) % 3] * J[(i + 2) % 3, (k + 1) % 3]
            for i in range(3)
        ]
        for k in range(3)
    ]
    det = sum(J[0, k] * cof[k][0] for k in range(3))
    return np.array([[c / det for c in row] for row in cof], dtype=object)


@pytest.mark.parametrize("kind", [k for k in KINDS if k != "tet4"])
def test_native_small_strain_is_accurate_to_its_operands(dtype, kind, record_property):
    """The small-strain test on the other elements, against E in exact rational arithmetic
    from the stored coordinates, shape derivatives and displacements.

    Separate elements on the reference nodes, moved so that node 0 is the origin, with random
    displacements of about 1e-6. Unlike on TET4, dN/dxi is here a rounded table and H a sum
    over n nodes, so H has a rounding error of its own, at the size of its operands
    A = max_ij sum_a |u_ai - u_0i| (|D| |J^-1|)_aj, D = dN/dxi. The bound per point is
        eps (SMALL_STRAIN_ULP max|E| + (n + 4) A):
    the first term is the TET4 bound, for forming E from H. With u = eps / 2, H takes one
    rounding for u_a - u_0, one for its product with D, n - 2 for the sum of n - 1 terms and
    three for the product with J^-1, (n + 3) u. J has the same difference, product and sum,
    n u, and cofactors, determinant and quotient add about 5 u to J^-1, which for these
    elements (J = I) reach H at the size of A. Together (2 n + 8) u = (n + 4) eps. It is
    asserted to stay below 1e-3 max|E|, where the reference's error in f32 is about 0.1.

    The exact H uses u_a - u_0 too: with the rounded tables sum_a dN_a is not quite zero, and
    the difference keeps the result free of a displacement common to all nodes.
    """
    _require_native(dtype)
    n_elements = 4
    coords, _ = _single_element(kind, dtype)
    coords = coords - coords[0]
    n = len(coords)
    grads, operand_grads = [], []
    for dN in _rig(kind, dtype).dN:
        D = _fractions(dN)
        Jinv = _exact_inverse(_fractions(coords).T @ D)
        grads.append(D @ Jinv)
        operand_grads.append((np.abs(D) @ np.abs(Jinv)).astype(float))
    U = 1.0e-6 * np.random.default_rng(17).uniform(-1.0, 1.0, (n_elements, n, 3))
    U = U.astype(_np_type(dtype))

    shape = (n_elements, len(grads))
    exact = np.empty((*shape, 6), dtype=object)
    operands = np.empty(shape)
    for e, q in np.ndindex(*shape):
        u_rel = _fractions(U[e])
        u_rel = u_rel - u_rel[0]
        exact[e, q] = _exact_green_strain(u_rel.T @ grads[q])
        operands[e, q] = (np.abs(u_rel).T.astype(float) @ operand_grads[q]).max()
    scale = np.abs(exact.astype(float)).max(axis=-1)
    tol = _eps(dtype) * (SMALL_STRAIN_ULP * scale + (n + 4) * operands)
    assert (tol < 1.0e-3 * scale).all()

    conn = np.arange(n_elements * n, dtype=np.int32).reshape(n_elements, n)
    mesh = np.tile(coords, (n_elements, 1))
    errors = {}
    for path in ("reference", "native"):
        strain = _force_pass(kind, dtype, mesh, conn, U.reshape(-1, 3), path)["strain"]
        assert np.isfinite(strain).all(), path
        errors[path] = np.abs((_fractions(strain) - exact).astype(float)).max(axis=-1)
        ulp = float((errors[path] / scale).max() / _eps(dtype))
        record_property(f"{path}_strain_error_ulp", ulp)
        print(f"{kind}, {path}: Green strain error {ulp:.3g} eps max|E| at |u| ~ 1e-6")
    assert (errors["native"] <= tol).all()


@pytest.mark.parametrize(
    "kind, cells",
    [
        ("hex8", (20, 20, 20)),
        ("tet4", (8, 8, 8)),
        ("tet10", (8, 8, 8)),
        ("hex20", (10, 10, 10)),
    ],
    ids=ELEMENTS,
)
def test_large_mesh_force_meets_the_operand_sum_bound(dtype, kind, cells):
    """Distorted meshes of 1000 to 8000 elements: interior nodal forces are sums of many
    cancelling operands (192 on HEX8), scattered in thread order. The force bound follows each
    node's operands (``_compare``), not max |f|."""
    _require_native(dtype)
    ref_verts = _rig(kind, dtype).verts
    coords, conn = _mesh(kind, ref_verts, True, cells=cells)
    U = _displacement(coords)
    ref = _force_pass(kind, dtype, coords, conn, U, "reference")
    nat = _force_pass(kind, dtype, coords, conn, U, "native")
    assert len(conn) == np.prod(cells) * (6 if kind.startswith("tet") else 1)
    _compare(dtype, nat, ref, coords, conn, U)
    assert nat["detF_count"] == ref["detF_count"] == 0


@pytest.mark.parametrize("kind", KINDS)
def test_grouped_law_matches_reference(dtype, kind):
    """A grouped elastic law owning two elements: the native force is that of the ungrouped
    reference on a mesh of these two alone, and the other elements are untouched. TET4 runs the
    grouped reference too: its element map is the same statement for every element."""
    _require_native(dtype)
    coords, conn = _rig_mesh(kind, dtype, True)
    U = _displacement(coords)
    group = np.array([0, 3], dtype=np.int32)
    others = np.setdiff1d(np.arange(len(conn)), group)
    alone = _force_pass(kind, dtype, coords, conn[group], U, "reference")
    for path in ("native", "reference") if kind == "tet4" else ("native",):
        run = _force_pass(kind, dtype, coords, conn, U, path, group=group)
        for key in ("stress", "strain"):
            assert (run[key][group] != SENTINEL).all()
            assert (run[key][others] == SENTINEL).all()
            run[key] = run[key][group]
        _compare(dtype, run, alone, coords, conn[group], U)


# ---------------------------------------------------------------------------
# The assembled tangent against the force.

# Step of the difference quotient, in units of length (the cells have sides of about 1).
_FD_STEP = 0.02


def _stretch_and_shear(coords):
    """Principal stretches of roughly 0.9 to 1.2 with shear, and a random nodal part, so no
    two points carry the same strain."""
    F = np.array([[1.12, 0.15, 0.03], [0.02, 0.94, 0.10], [-0.04, 0.05, 1.08]])
    rng = np.random.default_rng(17)
    return coords @ (F - np.eye(3)).T + 0.02 * rng.uniform(-1.0, 1.0, coords.shape)


def _rotated(coords, U, degrees=60.0):
    """The displacement ``U`` followed by a rigid rotation about (1, 1, 1)."""
    return (coords + U) @ _rotation(degrees).T - coords


def _global_matrix(blocks, conn, n_nodes):
    """Dense (3 N, 3 N) matrix of the (E, 3 n, 3 n) element blocks, rows a node's 3 components."""
    dofs = (3 * conn[:, :, None] + np.arange(3)).reshape(len(conn), -1)
    K = np.zeros((3 * n_nodes, 3 * n_nodes))
    for block, ids in zip(blocks, dofs, strict=True):
        K[np.ix_(ids, ids)] += block
    return K


@pytest.mark.parametrize("kind", ELEMENTS)
@pytest.mark.parametrize(
    "force_path, assembly",
    [
        ("reference", "reference"),
        ("native", "reference"),
        ("native", "native"),
        ("native", "split"),
    ],
    ids=[
        "reference_force",
        "native_force",
        "native_force_and_tangent",
        "native_force_split_tangent",
    ],
)
def test_assembled_tangent_is_the_derivative_of_the_force(
    dtype, kind, force_path, assembly, monkeypatch, record_property
):
    """``Calc_Element_Stiffness`` with the geometric part is dF/du of ``Calc_Inner_Force``, at a
    moderate strain and at the same strain under a rigid rotation of 60 degrees.

    The St. Venant-Kirchhoff force is a cubic polynomial of the displacement, so the five-point
    difference quotient has no truncation error and only the rounding of the force remains:
    its weights sum to 18 / 12 / h, each on a force within its bound (``_path_rounding``). The tangent
    adds 128 eps per point (at least 8 points) of its largest entry for each element at a node,
    the bound of its own tests. The geometric part is far above the bound, so a tangent without
    it fails.

    The first three cases force the element loop, since HEX20 in f64 on CUDA takes the split form
    by itself. The fourth forces the split form on every element, in passes of 4 elements, with
    the arithmetic the engine and backend give it.
    """
    from tifem.FE_integrators import _native_stiffness

    if dtype != ti.f64:  # skipped here: parameters of its own would split the shared lane
        pytest.skip("the difference quotient is taken in f64")
    if force_path == "native":
        _require_native(dtype)
    coords, conn = _rig_mesh(kind, dtype, True, cells=(1, 1, 1))
    if assembly == "split":
        monkeypatch.setattr(_native_stiffness, "SPLIT_BATCH", 4)
    else:
        qualified = frozenset()
        if assembly == "native":
            operation = _native_stiffness.material_operation(dtype, conn.shape[1])
            arch = _nw_engine.current_arch_name()
            if not _native_stiffness._engine_ready(operation) or not _nw_engine.supports(
                operation, dtype=str(dtype), arch=arch
            ):
                pytest.skip(f"this Taichi has no {operation} for {dtype} here")
            qualified = frozenset({(operation, str(dtype), arch)})
        monkeypatch.setattr(_native_stiffness, "QUALIFIED", qualified)
    form = _native_stiffness.SPLIT if assembly == "split" else _native_stiffness.LOOP

    n_nodes = len(coords)
    rig = _rig(kind, dtype)
    sim = rig.sim
    sim.load(coords, conn)
    it = rig.integrator(force_path)
    tangent = rig.tangent_integrator(assembly)
    if assembly != "split":
        assert tangent._native_material(dtype, conn.shape[1]) == (assembly == "native")
    tangent._owned_count = len(conn)

    def force(U):
        rig.launch(it, len(conn), U, force_path)
        return sim.Force.to_numpy()[:n_nodes].ravel()

    strained = _stretch_and_shear(coords)
    for load, U in (("strain", strained), ("rotation", _rotated(coords, strained))):
        difference = np.zeros((3 * n_nodes, 3 * n_nodes))
        for dof in range(3 * n_nodes):
            step = np.zeros(3 * n_nodes)
            step[dof] = _FD_STEP
            step = step.reshape(-1, 3)
            near = force(U + step) - force(U - step)
            far = force(U + 2.0 * step) - force(U - 2.0 * step)
            difference[:, dof] = (8.0 * near - far) / (12.0 * _FD_STEP)
        assert it._svk_force_path == force_path

        _upload(sim.Displacement, U)
        with _tangent_form(form):
            assert tangent._tl_split_route() == (assembly == "split")
            tangent.Calc_Element_Stiffness()
        blocks = sim.Ktangent.to_numpy()[: len(conn)]
        K = _global_matrix(blocks, conn, n_nodes)

        kin = _kinematics(sim, coords, conn, U)
        assert (kin["Jf"] > JF_GOOD).all()
        eps = _eps(dtype)
        variance = _path_rounding(dtype, sim, coords, conn, U, force_path)["force"]
        force_error = DEVIATIONS * 0.5 * eps * np.sqrt(variance.max())
        shared = np.bincount(conn.ravel()).max()
        points = max(sim.element.nGP, 8)
        tol = 18.0 / 12.0 / _FD_STEP * force_error
        tol += 128 * eps * points * shared * np.abs(blocks).max()
        worst = np.abs(K - difference).max()
        record_property(f"{load}_tangent_error_relative", float(worst / np.abs(K).max()))
        assert worst <= tol, f"{load}: {worst:.3e} > {tol:.3e}, largest entry {np.abs(K).max():.3e}"

        geometric = np.einsum(
            "eq,eqai,eqij,eqbj->eab", kin["dV"], kin["dNdX"], kin["S"], kin["dNdX"]
        )
        assert np.abs(geometric).max() > 1.0e6 * tol
        np.testing.assert_allclose(K, K.T, rtol=0, atol=tol)


@pytest.mark.parametrize("kind", ELEMENTS)
def test_force_path_and_tangent_form_are_chosen_apart(dtype, kind):
    """The force asks ``tisolvers``' engine module and the tangent ``ticonstit``'s, each with its
    own capability check and override. An override of one leaves the other's choice as it is, so
    a run on reference arithmetic alone forces both."""
    from ticonstit import _nw_engine as tangent_engine
    from tifem.FE_integrators import _native_stiffness

    _sim, it = _own_case(kind, dtype, *_rig_mesh(kind, dtype, False))
    column = _native_stiffness.STIFFNESS_COLUMN
    arch = tangent_engine.current_arch_name()
    split = (
        kind == "hex20"
        and dtype == ti.f64
        and arch == "cuda"
        and _native_stiffness._engine_ready(column)
        and tangent_engine.supports(column, dtype=str(dtype), arch=arch)
    )
    with _tangent_form(None):
        assert it._select_svk_force_path() == _default_path(dtype)
        assert it._tl_split_route() == split
        with _forced(_nw_engine.REFERENCE):
            assert it._select_svk_force_path() == _nw_engine.REFERENCE
            assert it._tl_split_route() == split
        previous = tangent_engine.set_path_override(tangent_engine.REFERENCE)
        try:
            assert it._select_svk_force_path() == _default_path(dtype)
            assert not it._tl_split_route()
        finally:
            tangent_engine.set_path_override(previous)


@pytest.mark.parametrize("kind", KINDS)
def test_left_handed_reference_element_is_used_like_the_reference(dtype, kind):
    """Mirrored nodes (detJ < 0, engine status INVERTED): both use the signed volume."""
    _require_native(dtype)
    coords, conn = _rig_mesh(kind, dtype, True)
    coords = coords * np.array([1.0, 1.0, -1.0])
    U = _displacement(coords)
    ref = _force_pass(kind, dtype, coords, conn, U, "reference")
    nat = _force_pass(kind, dtype, coords, conn, U, "native")
    assert (ref["Vol0"] < 0.0).all()
    _compare(dtype, nat, ref, coords, conn, U)


@pytest.mark.parametrize("kind", KINDS)
def test_inverted_element_raises_the_same_error_on_both_paths(dtype, kind, caplog):
    """det F < 0 at every point: same count, warning, guard flag and strategy error."""
    _require_native(dtype)
    coords, conn = _rig_mesh(kind, dtype, True)
    # u = (diag(1, 1, -1) - I) X: F = diag(1, 1, -1) at every point.
    U = coords * np.array([0.0, 0.0, -2.0])
    n_points = len(conn) * _rig(kind, dtype).n_points
    outcomes = {}
    for path in ("reference", "native"):
        run = _force_pass(kind, dtype, coords, conn, U, path, guard=True)
        caplog.clear()
        with caplog.at_level("WARNING"):
            count = run["sim"].element.check_detF_warnings()
        messages = [record.getMessage() for record in caplog.records]
        outcomes[path] = {
            "count": count,
            "warning": messages[-1] if messages else "",
            "status": run["status"],
            "error": _kinematic_failure_text(run["status_field"]),
            "force": run["force"],
            "stress": run["stress"],
            "strain": run["strain"],
        }
    ref, nat = outcomes["reference"], outcomes["native"]
    assert ref["count"] == nat["count"] == n_points
    assert "element inversion occurred" in ref["warning"]
    assert nat["warning"] == ref["warning"]
    assert ref["status"] == nat["status"] == 1
    assert nat["error"] == ref["error"]
    assert "invalid kinematics or nonfinite response" in ref["error"]
    # A rejected point adds no force and writes no stress or strain, on both paths.
    assert (ref["force"] == 0.0).all() and (nat["force"] == 0.0).all()
    assert (ref["stress"] == SENTINEL).all() and (nat["stress"] == SENTINEL).all()
    assert (ref["strain"] == SENTINEL).all() and (nat["strain"] == SENTINEL).all()


def _flat_element(kind, dtype):
    """One element with every node at z = 0: detJ = 0 exactly (engine status SINGULAR)."""
    coords, conn = _single_element(kind, dtype)
    coords = (coords - coords.min(axis=0)) / (coords.max(axis=0) - coords.min(axis=0))
    coords[:, 2] = 0.0
    return coords, conn


def _nan_node_element(kind, dtype):
    """One element with a NaN coordinate (engine status NONFINITE)."""
    coords, conn = _single_element(kind, dtype)
    coords[0, 0] = np.nan
    return coords, conn


def _one_singular_point(kind, dtype, shared_face=False):
    """Two elements: the first has detJ = 0 at one Gauss point and detJ > 0 at the others,
    the second is sound and separate, or with ``shared_face`` shares a face of the first that
    does not hold the moved node (x = 1 on a hexahedron, x + y + z = 1 on a tetrahedron).
    Returns coordinates, connectivity and the singular point.

    From the reference element (J = I) one corner is moved by t (1, 1, 1); mid-edge nodes
    stay, so its edges become curved. J = I + t (1, 1, 1) (x) grad N_corner, whose
    determinant is linear in t, and t is chosen to make it 0 at the point nearest to that
    corner.
    """
    verts, _ = _single_element(kind, dtype)
    dN = _rig(kind, dtype).dN.astype(np.float64)  # (Q, n, 3)
    corner = int(np.argmin(verts.sum(axis=1)))
    J = np.einsum("ni,qnj->qij", verts, dN)
    det = np.linalg.det(J)
    slope = np.linalg.det(J + dN[:, corner][:, None, :]) - det
    bad = int(np.argmin(slope))
    moved = verts.copy()
    moved[corner] += -det[bad] / slope[bad]
    # The kernel's map decides, in its own precision: the point must be singular well within
    # the engine's tolerance (64 eps times the column norms of J), the others far from it.
    stored = moved.astype(_np_type(dtype)).astype(np.float64)
    J = np.einsum("ni,qnj->qij", stored, dN)
    relative = np.linalg.det(J) / np.linalg.norm(J, axis=1).prod(axis=-1)
    assert abs(relative[bad]) < 16.0 * _eps(dtype)
    assert (np.delete(relative, bad) > 0.1).all()
    if shared_face and kind.startswith("tet"):
        # The right-handed tetrahedron on the other side of x + y + z = 1, apex (1, 1, 1).
        tet = np.array([[1.0, 1.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        sound = tet[0] + verts @ (tet[1:] - tet[0])
    else:
        sound = verts + np.array([2.0 if shared_face else 5.0, 0.0, 0.0])
    coords = list(moved)
    second = []
    for x in sound:
        match = np.flatnonzero((moved == x).all(axis=1))
        if match.size:
            second.append(int(match[0]))
        else:
            second.append(len(coords))
            coords.append(x)
    return np.array(coords), np.array([np.arange(len(verts)), second], dtype=np.int32), bad


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("defect", ["singular", "nonfinite"])
def test_unusable_map_guarded_raises_the_flag_on_both_paths(dtype, defect, kind):
    """Guarded: flag raised, no force, stress or strain written and no det F count, on both
    paths (F is NaN in the reference there, and NaN is not <= 0)."""
    _require_native(dtype)
    build = _flat_element if defect == "singular" else _nan_node_element
    coords, conn = build(kind, dtype)
    U = np.zeros_like(coords)
    for path in ("reference", "native"):
        run = _force_pass(kind, dtype, coords, conn, U, path, guard=True)
        assert run["status"] == 1, path
        assert (run["force"] == 0.0).all(), path
        assert (run["abs_force"] == 0.0).all(), path
        assert (run["stress"] == SENTINEL).all(), path
        assert (run["strain"] == SENTINEL).all(), path
        assert run["detF_count"] == 0, path


@pytest.mark.parametrize("kind", MULTI_POINT_KINDS)
def test_one_unusable_point_makes_the_whole_element_force_nan(dtype, kind):
    """Unguarded element with one singular point and good others, on the native path.

    The good points follow the singular one in the point loop; the element's Force and
    absolute force must still be NaN at all its nodes. Stress and strain are NaN at the
    singular point only, and a separate sound element is untouched.
    """
    _require_native(dtype)
    coords, conn, bad = _one_singular_point(kind, dtype)
    assert bad == 0  # first in the loop, so every good point comes after it
    run = _force_pass(kind, dtype, coords, conn, _displacement(coords), "native")
    assert np.isnan(run["force"][conn[0]]).all()
    assert np.isnan(run["abs_force"][conn[0]]).all()
    sound = np.ones(run["stress"].shape[:2], dtype=bool)
    sound[0, bad] = False
    for key in ("stress", "strain"):
        assert np.isnan(run[key][0, bad]).all(), key
        assert np.isfinite(run[key][sound]).all(), key
        assert (run[key][sound] != SENTINEL).all(), key
    for key in ("force", "abs_force"):
        assert np.isfinite(run[key][conn[1]]).all(), key
        assert np.abs(run[key][conn[1]]).max() > 0.0, key
    assert run["detF_count"] == 0


@pytest.mark.parametrize("guard", [False, True], ids=["unguarded", "guarded"])
def test_native_kernel_called_directly_matches_reference(dtype, guard):
    """The native launcher works on a new integrator, without a ``Calc_Inner_Force`` first. It
    passes the NaN marker and has no statement that depends on the element; every element goes
    through it in the tests above."""
    _require_native(dtype)
    kind = "tet4"
    coords, conn = _rig_mesh(kind, dtype, True)
    U = _displacement(coords)
    ref = _force_pass(kind, dtype, coords, conn, U, "reference", guard=guard)
    nat = _force_pass(kind, dtype, coords, conn, U, None, guard=guard, direct=True)
    assert nat["path"] is None  # no force pass chose a path
    assert np.abs(ref["force"]).max() > 0.0
    _compare(dtype, nat, ref, coords, conn, U)
    assert nat["status"] == ref["status"]


def test_native_kernel_called_directly_marks_an_unusable_point(dtype):
    """Unguarded direct call: the NaN marker is passed and reaches the bad element only."""
    _require_native(dtype)
    coords, conn, bad = _one_singular_point("tet10", dtype)
    U = _displacement(coords)
    run = _force_pass("tet10", dtype, coords, conn, U, None, direct=True)
    for key in ("force", "abs_force"):
        assert np.isnan(run[key][conn[0]]).all(), key
        assert np.isfinite(run[key][conn[1]]).all(), key
    for key in ("stress", "strain"):
        assert np.isnan(run[key][0, bad]).all(), key
        assert np.isfinite(run[key][1]).all(), key


@pytest.mark.parametrize("kind", MULTI_POINT_KINDS)
@pytest.mark.parametrize("order", ["bad_first", "bad_last", "alternating"])
def test_nan_of_an_unusable_point_survives_at_nodes_shared_with_a_sound_element(dtype, order, kind):
    """Unguarded, native path: an element with one singular point shares a face with a sound one.

    Both elements add to the shared nodes (four on HEX8, six on TET10, eight on HEX20), in
    either order or at the same time; Force and absolute force must be NaN there and at the
    bad element's other nodes, and finite and non-zero at the sound element's own. The pair is
    repeated 256 times on separate nodes at the same coordinates, so that many such additions
    run in parallel.
    """
    _require_native(dtype)
    copies = 256
    pair_coords, pair, _bad = _one_singular_point(kind, dtype, shared_face=True)
    nverts = pair.shape[1]
    n_shared = {8: 4, 10: 6, 20: 8}[nverts]
    assert len(np.intersect1d(pair[0], pair[1])) == n_shared
    coords = np.tile(pair_coords, (copies, 1))
    pairs = pair[None] + len(pair_coords) * np.arange(copies, dtype=np.int32)[:, None, None]
    bad, sound = pairs[:, 0], pairs[:, 1]
    conn = {
        "bad_first": np.concatenate([bad, sound]),
        "bad_last": np.concatenate([sound, bad]),
        "alternating": pairs.reshape(-1, nverts),
    }[order]
    run = _force_pass(kind, dtype, coords, conn, _displacement(coords), "native")
    own = np.setdiff1d(sound, bad)
    assert len(own) == (nverts - n_shared) * copies
    for key in ("force", "abs_force"):
        assert np.isnan(run[key][np.unique(bad)]).all(), key
        assert np.isfinite(run[key][own]).all(), key
        assert (np.abs(run[key][own]).max(axis=1) > 0.0).all(), key


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("defect", ["singular", "nonfinite"])
def test_unusable_map_unguarded_writes_nan_on_the_native_path(dtype, defect, kind):
    """Unguarded: NaN of the field dtype in every nodal force, stress and strain; no det F count.

    Only the native path is asserted: the reference reaches non-finite outputs through the
    arithmetic of its own J.inverse(), which this test does not pin.
    """
    _require_native(dtype)
    build = _flat_element if defect == "singular" else _nan_node_element
    coords, conn = build(kind, dtype)
    U = np.zeros_like(coords)
    run = _force_pass(kind, dtype, coords, conn, U, "native")
    assert np.isnan(run["force"]).all()
    assert np.isnan(run["abs_force"]).all()
    assert np.isnan(run["stress"]).all()
    assert np.isnan(run["strain"]).all()
    assert run["detF_count"] == 0


# ---------------------------------------------------------------------------
# The gate (no engine needed).


@pytest.mark.parametrize("kind", ELEMENTS)
def test_path_selection_is_logged(dtype, kind, caplog):
    """One INFO line per integrator names the path, so a run log shows which body ran; that
    body's kernel is the one launched, on every pass."""
    coords, conn = _rig_mesh(kind, dtype, False)
    _sim, it = _own_case(kind, dtype, coords, conn)
    launched = _record_launches(it)
    with caplog.at_level("INFO", logger=LOGGER_NAME):
        it.Calc_Inner_Force()
        it.Calc_Inner_Force()
    assert launched == [(_default_path(dtype), len(conn))] * 2
    lines = _path_lines(caplog)
    assert len(lines) == 1
    assert f"force pass: {_default_path(dtype)} path" in lines[0]
    assert f"ti.nw.elements: covered; {conn.shape[1]}-node elements" in lines[0]


def _path_lines(caplog):
    return [r.getMessage() for r in caplog.records if r.name == LOGGER_NAME]


def test_uncovered_route_is_logged_as_not_covered(dtype, caplog):
    coords, conn = _rig_mesh("tet4", dtype, False)
    _sim, it = _own_case("tet4", dtype, coords, conn)
    it._formulation = "small_strain"
    launched = _record_launches(it)
    with caplog.at_level("INFO", logger=LOGGER_NAME):
        it.Calc_Inner_Force()
    assert launched == [(_nw_engine.REFERENCE, len(conn))]
    (line,) = _path_lines(caplog)
    assert "force pass: reference path" in line
    assert "ti.nw.elements: not covered;" in line


@pytest.mark.parametrize("kind", ELEMENTS)
def test_native_selection_is_logged_and_launches_the_native_kernel(
    dtype, kind, caplog, monkeypatch
):
    """The gate's native answer on any Taichi: the kernel itself is replaced by a recorder."""
    coords, conn = _rig_mesh(kind, dtype, False)
    _sim, it = _own_case(kind, dtype, coords, conn)
    launched = _record_launches(it)
    monkeypatch.setattr(native_elements, "QUALIFIED", _all_qualified(dtype))
    monkeypatch.setattr(_nw_engine, "engine", lambda: _fake_engine(24))
    with caplog.at_level("INFO", logger=LOGGER_NAME):
        it.Calc_Inner_Force()
    assert launched == [(_nw_engine.NATIVE, len(conn))]
    assert it._svk_force_path == _nw_engine.NATIVE
    (line,) = _path_lines(caplog)
    assert "force pass: native path" in line
    assert "ti.nw.elements: covered;" in line


def test_every_force_loop_triple_is_qualified():
    """Native by default for f32 and f64 on CUDA and the CPU backends, every operation."""
    expected = frozenset(
        (op, dtype, arch)
        for op in native_elements.FORCE_LOOP_OPERATIONS
        for dtype in ("f32", "f64")
        for arch in ("cuda", "x64", "arm64")
    )
    qualified = native_elements.QUALIFIED
    assert qualified == expected


@pytest.mark.parametrize("kind", ELEMENTS)
def test_default_path_follows_the_engine_capability(dtype, kind):
    """Nothing forced: native where the engine provides the entries for this (dtype, arch),
    the reference otherwise (on an engine below capabilities 24, for one)."""
    assert _nw_engine.path_override() is None
    coords, conn = _rig_mesh(kind, dtype, False)
    _sim, it = _own_case(kind, dtype, coords, conn)
    assert it._svk_force_native_route()
    launched = _record_launches(it)
    it.Calc_Inner_Force()
    assert it._svk_force_path == _default_path(dtype)
    assert launched == [(_default_path(dtype), len(conn))]


def test_default_path_runs_without_an_override(dtype):
    """The kernel the gate chooses by itself, compiled and run, against the forced reference."""
    assert _nw_engine.path_override() is None
    coords, conn = _rig_mesh("tet4", dtype, True)
    U = _displacement(coords)
    ref = _force_pass("tet4", dtype, coords, conn, U, "reference")
    new = _rig("tet4", dtype).new_integrator()
    run = _force_pass("tet4", dtype, coords, conn, U, None, integrator=new)
    assert run["path"] == _default_path(dtype)
    _compare(dtype, run, ref, coords, conn, U)


@pytest.mark.parametrize("kind", ELEMENTS)
def test_reference_override_selects_the_reference(dtype, kind):
    """The override still selects the reference, whatever the engine provides."""
    coords, conn = _rig_mesh(kind, dtype, False)
    _sim, it = _own_case(kind, dtype, coords, conn)
    launched = _record_launches(it)
    with _forced(_nw_engine.REFERENCE):
        it.Calc_Inner_Force()
    assert it._svk_force_path == _nw_engine.REFERENCE
    assert launched == [(_nw_engine.REFERENCE, len(conn))]


@pytest.mark.parametrize("scope", ["integrator", "class"])
def test_native_svk_force_off_keeps_the_reference(dtype, scope, monkeypatch):
    """The integrator's own switch, set on one instance or on the class, on an engine whose
    default is native; it also wins over a forced native path."""
    coords, conn = _rig_mesh("tet4", dtype, False)
    _sim, it = _own_case("tet4", dtype, coords, conn)
    monkeypatch.setattr(native_elements, "QUALIFIED", _all_qualified(dtype))
    monkeypatch.setattr(_nw_engine, "engine", lambda: _fake_engine(24))
    assert it._select_svk_force_path() == _nw_engine.NATIVE
    monkeypatch.setattr(it if scope == "integrator" else type(it), "native_svk_force", False)
    with _forced(_nw_engine.NATIVE):
        assert it._select_svk_force_path() == _nw_engine.REFERENCE
    launched = _record_launches(it)
    it.Calc_Inner_Force()
    assert launched == [(_nw_engine.REFERENCE, len(conn))]


def test_the_first_force_pass_fixes_the_path(dtype, monkeypatch):
    """Neither the switch nor the override changes the path of an integrator that has run."""
    coords, conn = _rig_mesh("tet4", dtype, False)
    _sim, it = _own_case("tet4", dtype, coords, conn)
    monkeypatch.setattr(native_elements, "QUALIFIED", _all_qualified(dtype))
    monkeypatch.setattr(_nw_engine, "engine", lambda: _fake_engine(24))
    launched = _record_launches(it)
    it.Calc_Inner_Force()
    it.native_svk_force = False
    with _forced(_nw_engine.REFERENCE):
        it.Calc_Inner_Force()
    assert launched == [(_nw_engine.NATIVE, len(conn))] * 2


def test_empty_qualified_set_does_not_probe_the_engine(gate_dtype, monkeypatch):
    """Nothing qualified, nothing forced: the reference without touching the engine."""

    def no_probe(*args, **kwargs):
        raise AssertionError("the engine was probed with nothing qualified and nothing forced")

    monkeypatch.setattr(native_elements, "QUALIFIED", frozenset())
    monkeypatch.setattr(_nw_engine, "engine", no_probe)
    monkeypatch.setattr(_nw_engine, "supports", no_probe)
    assert native_elements.elements_selected_path(gate_dtype) == _nw_engine.REFERENCE


def test_reference_override_looks_up_neither_engine_nor_arch(gate_dtype, monkeypatch):
    """Every triple qualified and the reference forced: answered from the override alone."""

    def no_lookup(*args, **kwargs):
        raise AssertionError("the engine or arch was looked up with the reference forced")

    monkeypatch.setattr(native_elements, "QUALIFIED", _all_qualified(gate_dtype))
    for name in ("engine", "supports", "current_arch_name"):
        monkeypatch.setattr(_nw_engine, name, no_lookup)
    previous = _nw_engine.set_path_override(_nw_engine.REFERENCE)
    try:
        assert native_elements.elements_selected_path(gate_dtype) == _nw_engine.REFERENCE
    finally:
        _nw_engine.set_path_override(previous)


def test_empty_operations_take_the_reference(gate_dtype, monkeypatch):
    monkeypatch.setattr(_nw_engine, "engine", lambda: _fake_engine(24))
    previous = _nw_engine.set_path_override(_nw_engine.NATIVE)
    try:
        assert native_elements.elements_selected_path(gate_dtype, ()) == _nw_engine.REFERENCE
    finally:
        _nw_engine.set_path_override(previous)


def _engine_lacking(missing, dtype, monkeypatch):
    """Qualified triples on an engine without the ``elements.*`` entries, or on no engine. In
    the "entries" case it has version 24, so it is ``supports`` that decides."""
    fake = None
    if missing == "entries":
        fake = _fake_engine(24, missing=native_elements.FORCE_LOOP_OPERATIONS)
    monkeypatch.setattr(native_elements, "QUALIFIED", _all_qualified(dtype))
    monkeypatch.setattr(_nw_engine, "engine", lambda: fake)
    return fake


@pytest.mark.parametrize("kind", ELEMENTS)
@pytest.mark.parametrize("missing", ["entries", "engine"])
def test_engine_without_the_entries_takes_the_reference(dtype, missing, kind, monkeypatch):
    """Qualified triples but no ``elements.*`` entry (or no engine): the reference, silently."""
    coords, conn = _rig_mesh(kind, dtype, True)
    _sim, it = _own_case(kind, dtype, coords, conn)
    launched = _record_launches(it)
    fake = _engine_lacking(missing, dtype, monkeypatch)
    it.Calc_Inner_Force()
    assert it._svk_force_path == _nw_engine.REFERENCE
    assert launched == [(_nw_engine.REFERENCE, len(conn))]
    if fake is not None:
        assert fake.asked


@pytest.mark.parametrize("missing", ["entries", "engine"])
def test_reference_kernel_without_the_entries_gives_the_same_force(dtype, missing, monkeypatch):
    """The kernel that the gate then compiles and runs by itself, against the forced reference:
    the same body, so within the bounds. The stand-in reaches ``tisolvers`` only; the 3x3 inverse
    of the kernel is chosen in ``ticonstit`` and stays as it is."""
    coords, conn = _rig_mesh("tet4", dtype, True)
    U = _displacement(coords)
    expected = _force_pass("tet4", dtype, coords, conn, U, "reference")
    new = _rig("tet4", dtype).new_integrator()
    _engine_lacking(missing, dtype, monkeypatch)
    run = _force_pass("tet4", dtype, coords, conn, U, None, integrator=new)
    assert run["path"] == _nw_engine.REFERENCE
    assert np.abs(run["force"]).max() > 0.0
    _compare(dtype, run, expected, coords, conn, U)


def test_forcing_native_on_an_engine_without_the_entries_raises(dtype, monkeypatch):
    coords, conn = _rig_mesh("tet4", dtype, False)
    _sim, it = _own_case("tet4", dtype, coords, conn)
    fake = _fake_engine(24, missing=native_elements.FORCE_LOOP_OPERATIONS)
    monkeypatch.setattr(_nw_engine, "engine", lambda: fake)
    message = re.escape(f"native {native_elements.GATHER} was requested")
    with _forced(_nw_engine.NATIVE), pytest.raises(RuntimeError, match=message):
        it._select_svk_force_path()


def test_engine_below_capabilities_24(gate_dtype, monkeypatch):
    """Every entry claimed, version 23: reference by default; forcing native raises. The
    version decides for all operations at once, so no operation is looked up."""
    fake = _fake_engine(23)
    selected = []
    monkeypatch.setattr(_nw_engine, "engine", lambda: fake)
    monkeypatch.setattr(_nw_engine, "select_path", lambda *args, **query: selected.append(args))
    monkeypatch.setattr(native_elements, "QUALIFIED", _all_qualified(gate_dtype))
    assert native_elements.elements_selected_path(gate_dtype) == _nw_engine.REFERENCE
    previous = _nw_engine.set_path_override(_nw_engine.NATIVE)
    try:
        with pytest.raises(RuntimeError, match="capabilities version >= 24"):
            native_elements.elements_selected_path(gate_dtype)
    finally:
        _nw_engine.set_path_override(previous)
    assert selected == [] and fake.asked == []


@pytest.mark.parametrize("missing", native_elements.FORCE_LOOP_OPERATIONS)
def test_partial_operation_support(gate_dtype, missing, monkeypatch):
    """Four of the five entries: reference by default; forcing native raises naming the gap."""
    monkeypatch.setattr(_nw_engine, "engine", lambda: _fake_engine(24, missing=(missing,)))
    monkeypatch.setattr(native_elements, "QUALIFIED", _all_qualified(gate_dtype))
    assert native_elements.elements_selected_path(gate_dtype) == _nw_engine.REFERENCE
    previous = _nw_engine.set_path_override(_nw_engine.NATIVE)
    try:
        with pytest.raises(RuntimeError, match=re.escape(f"native {missing} was requested")):
            native_elements.elements_selected_path(gate_dtype)
    finally:
        _nw_engine.set_path_override(previous)


def test_full_qualified_support_takes_native(gate_dtype, monkeypatch):
    """All five entries, version 24 and qualified triples: native without an override."""
    monkeypatch.setattr(_nw_engine, "engine", lambda: _fake_engine(24))
    monkeypatch.setattr(native_elements, "QUALIFIED", _all_qualified(gate_dtype))
    assert native_elements.elements_selected_path(gate_dtype) == _nw_engine.NATIVE


# Laws of the refused routes: the same St. Venant-Kirchhoff response behind the interface each
# route calls.


@ti.data_oriented
class _StatelessLaw:
    def __init__(self, dtype):
        self.float_ti = dtype
        self.elastic = _elastic(dtype).StressModel.elastic

    @ti.func
    def _svk(self, F):
        eye = ti.Matrix.identity(self.float_ti, 3)
        E = self.float_ti(0.5) * (F.transpose() @ F - eye)
        return self.elastic.Lame * E.trace() * eye + self.float_ti(2.0) * self.elastic.mu * E

    @ti.func
    def eval_pk2(self, F):
        S = self._svk(F)
        C6 = ti.Matrix.zero(self.float_ti, 6, 6)  # the force pass does not use the tangent
        return S, C6

    @ti.func
    def eval_pk2_gp(self, F, element, GPi):
        S = self._svk(F)
        C6 = ti.Matrix.zero(self.float_ti, 6, 6)
        return S, C6

    @ti.func
    def get_Lmat_gp(self, element, GPi):
        return self.elastic.get_Lmat(2.0)


@ti.data_oriented
class _HistoryLaw(_StatelessLaw):
    @ti.func
    def eval_pk2(self, F, F_t, be0, ep0):
        S = self._svk(F)
        C6 = ti.Matrix.zero(self.float_ti, 6, 6)
        return S, C6, be0, ep0


def _bind_identity_orientation(sim, dtype):
    sim.R_palette = ti.Matrix.field(3, 3, dtype, shape=1)
    sim.R_palette.from_numpy(np.eye(3, dtype=_np_type(dtype)).reshape(1, 3, 3))
    sim.orient_id = ti.field(ti.i32, shape=sim.NELM)
    sim.orient_id.fill(0)


def _refuse_hourglass(sim, it, coords, conn):
    from tifem.Elements.hex8_hourglass import hex8_hourglass_stiffness

    data = hex8_hourglass_stiffness(coords[conn], sim.Constit.StressModel.elastic.mu)
    it.enable_hourglass_control(data.basis, data.stabilisation, data.mean_gradients, data.volume)


def _refuse_eigenstrain(sim, it, dtype):
    from tifem.FE_integrators._eigenstrain import card_eigenstrain_coupling

    card = SimpleNamespace(
        Thermal=SimpleNamespace(thermal_expansion=1.0e-5, stress_free_temperature=300.0)
    )
    sim.Temperature = ti.field(dtype, shape=sim.Nnodes)
    sim.Temperature.fill(350.0)
    it.bind_eigenstrain(card_eigenstrain_coupling(card, ["thermal"], dtype))


def _refuse_history(sim, it, dtype):
    it._oriented_eval_pk1_hist = True
    _bind_identity_orientation(sim, dtype)
    sim.Constit = _HistoryLaw(dtype)
    sim.Displacement0 = ti.Vector.field(3, dtype, shape=sim.Nnodes)
    shape = (sim.NELM, sim.element.nGP)
    for name in ("be_t0", "be_t"):
        field = ti.Vector.field(6, dtype, shape=shape)
        field.from_numpy(
            np.broadcast_to([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], (*shape, 6)).astype(_np_type(dtype))
        )
        setattr(sim, name, field)
    for name in ("ep_t0", "ep_t"):
        setattr(sim, name, ti.field(dtype, shape=shape))


def _forbid_engine_probe(monkeypatch):
    def no_probe(*args, **kwargs):
        raise AssertionError("the engine was probed for a route the native body does not cover")

    monkeypatch.setattr(_nw_engine, "engine", no_probe)
    monkeypatch.setattr(_nw_engine, "supports", no_probe)


# Each refused route and the element its force pass runs on. The reference kernel of the first
# six differs from the one of this file's comparisons; the others change a field or a flag of it.
_REFUSED_ROUTES = {
    "small_strain": "hex20",
    "oriented": "tet10",
    "eigenstrain": "tet10",
    "oriented_history": "hex8",
    "gp_indexed_small_strain": "hex8",
    "hourglass": "hex8_1pt",
    "gp_indexed_pk2": "tet4",
    "updated_lagrangian": "tet4",
    "dim_2": "tet4",
    "engineering_shear": "tet4",
    "no_position_field": "tet4",
    "position_not_1d": "tet4",
    "position_dtype": "tet4",
    "displacement_dtype": "tet4",
    "force_dtype": "tet4",
    "connectivity_width": "tet4",
}


def _take_route(route, sim, it, dtype, coords, conn):
    """Switch a new integrator and its simulation to one of ``_REFUSED_ROUTES``."""
    other = ti.f64 if dtype == ti.f32 else ti.f32
    if route == "small_strain":
        it._formulation = "small_strain"
    elif route == "updated_lagrangian":
        it._formulation = "updated_lagrangian"
    elif route == "dim_2":
        it.dim = 2
    elif route == "engineering_shear":
        sim.element.IS_ENG = 1.0
    elif route == "hourglass":
        _refuse_hourglass(sim, it, coords, conn)
    elif route == "eigenstrain":
        _refuse_eigenstrain(sim, it, dtype)
    elif route == "oriented":
        it._oriented_eval_pk2 = True
        _bind_identity_orientation(sim, dtype)
        sim.Constit = _StatelessLaw(dtype)
    elif route == "oriented_history":
        _refuse_history(sim, it, dtype)
    elif route == "gp_indexed_pk2":
        it._gp_indexed_eval_pk2 = True
        assert not it._svk_force_native_route()  # this flag alone is enough
        # The route runs inside the oriented branch, which the factory enables with it.
        it._oriented_eval_pk2 = True
        _bind_identity_orientation(sim, dtype)
        sim.Constit = _StatelessLaw(dtype)
    elif route == "gp_indexed_small_strain":
        it._gp_indexed_small_strain = True
        assert not it._svk_force_native_route()  # this flag alone is enough
        it._formulation = "small_strain"
        sim.Constit = _StatelessLaw(dtype)
    elif route == "no_position_field":
        sim.position = None
    elif route == "position_not_1d":
        sim.position = ti.Vector.field(3, dtype, shape=(len(coords), 1))
    elif route == "position_dtype":
        sim.position = ti.Vector.field(3, other, shape=len(coords))
    elif route == "displacement_dtype":
        sim.Displacement = ti.Vector.field(3, other, shape=len(coords))
    elif route == "force_dtype":
        sim.Force = ti.Vector.field(3, other, shape=len(coords))
    elif route == "connectivity_width":
        # One column more than the element has nodes; the reference reads the first nverts.
        sim.ICON = ti.field(ti.i32, shape=(len(conn), it.nverts + 1))
        sim.ICON.from_numpy(np.pad(conn, ((0, 0), (0, 1))))


@pytest.mark.parametrize(
    "route, kind",
    [
        pytest.param(route, kind, id=f"{route}-{kind}")
        for route in _REFUSED_ROUTES
        for kind in (("hex8_1pt",) if route == "hourglass" else ELEMENTS)
    ],
)
def test_routes_the_native_body_does_not_cover_keep_the_reference(dtype, route, kind, monkeypatch):
    """Even with the native path forced, and without asking the engine: the reference kernel is
    launched. Hourglass control exists on the one-point HEX8 only."""
    coords, conn = _rig_mesh(kind, dtype, False)
    sim, it = _own_case(kind, dtype, coords, conn)
    _forbid_engine_probe(monkeypatch)
    assert it._svk_force_native_route()
    _take_route(route, sim, it, dtype, coords, conn)
    launched = _record_launches(it)
    with _forced(_nw_engine.NATIVE):
        assert not it._svk_force_native_route()
        # Not Calc_Inner_Force: on the history route that first runs the stress update.
        it._calc_inner_force_kernel()
    assert it._svk_force_path == _nw_engine.REFERENCE
    assert launched == [(_nw_engine.REFERENCE, len(conn))]


@pytest.mark.parametrize("route", _REFUSED_ROUTES)
def test_a_refused_route_runs_its_force_pass(dtype, route, monkeypatch):
    """With the native path forced, each refused route compiles and runs on the reference kernel."""
    kind = _REFUSED_ROUTES[route]
    coords, conn = _rig_mesh(kind, dtype, False)
    sim, it = _own_case(kind, dtype, coords, conn)
    _forbid_engine_probe(monkeypatch)
    _take_route(route, sim, it, dtype, coords, conn)
    _upload(sim.Displacement, _displacement(coords))
    sim.Force.fill(0.0)
    with _forced(_nw_engine.NATIVE):
        it.Calc_Inner_Force()
    assert it._svk_force_path == _nw_engine.REFERENCE
    force = sim.Force.to_numpy()
    assert np.isfinite(force).all() and np.abs(force).max() > 0.0


@pytest.mark.parametrize("kind", ELEMENTS)
@pytest.mark.parametrize("layout", ["unsigned", "rank_3", "vector_field"])
def test_connectivity_layouts_the_engine_does_not_take_keep_the_reference(
    dtype, layout, kind, monkeypatch
):
    """ICON of another integer type or rank is refused, and the reference kernel launched.

    The reference body cannot index the last two layouts either, so a recorder stands in for
    both kernels here: the test covers which kernel ``Calc_Inner_Force`` launches.
    """
    coords, conn = _rig_mesh(kind, dtype, False)
    sim, it = _own_case(kind, dtype, coords, conn)
    _forbid_engine_probe(monkeypatch)
    assert it._svk_force_native_route()
    if layout == "unsigned":
        sim.ICON = ti.field(ti.u32, shape=conn.shape)
    elif layout == "rank_3":
        sim.ICON = ti.field(ti.i32, shape=(*conn.shape, 1))
    else:
        sim.ICON = ti.Vector.field(1, ti.i32, shape=conn.shape)
    launched = _record_launches(it)
    with _forced(_nw_engine.NATIVE):
        assert not it._svk_force_native_route()
        it.Calc_Inner_Force()
    assert it._svk_force_path == _nw_engine.REFERENCE
    assert launched == [(_nw_engine.REFERENCE, len(conn))]


@pytest.mark.parametrize("kind", KINDS)
def test_every_rule_of_every_3d_element_is_covered(dtype, kind):
    """The route check accepts each element with each rule, and no other node count."""
    _sim, it = _own_case(kind, dtype, *_single_element(kind, dtype))
    assert it._svk_force_native_route()
    it.nverts += 1
    assert not it._svk_force_native_route()


def test_a_rule_with_more_points_than_the_failure_mask_holds_is_refused(dtype):
    sim, it = _own_case("tet4", dtype, *_single_element("tet4", dtype))
    sim.element.nGP = 31
    assert it._svk_force_native_route()
    sim.element.nGP = 32
    assert not it._svk_force_native_route()


def test_the_covered_node_counts_are_those_of_the_element_registry(dtype):
    """An element added to tifem must be covered, or refused here by name."""
    from tifem.FE_integrators.FE_integrator_Disp_Elastic import _SVK_NATIVE_NVERTS
    from tifem.Sim_managers.factories.element_factory import _REF_ELEMENT_REGISTRY

    counts = {name: ref(ti_type=dtype).nverts for name, ref in _REF_ELEMENT_REGISTRY.items()}
    assert set(counts) == set(ELEMENTS)
    assert sorted(counts.values()) == sorted(_SVK_NATIVE_NVERTS)
