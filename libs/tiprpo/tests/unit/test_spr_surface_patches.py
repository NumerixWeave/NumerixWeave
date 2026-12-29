"""SPR at nodes whose patch does not determine the fit: surfaces, thin meshes, single elements.

On a regular mesh with two points per direction and element, the patch of a surface node has
two layers of points along the normal, so the quadratic fit is not determined there. The patch
of a mid-edge node of a HEX20 mesh with 8 points has two layers along the edge, also inside
the body.

``wls`` keeps the rows of a patch in fields that all nodes share, so its result is defined
only when the loop over the nodes runs on one thread. It is tested on one CPU thread and
skipped on CUDA. The other methods recover a linear field on every backend.
"""

import inspect
import os

import numpy as np
import pytest
import taichi as ti

from tiprpo import _nw_engine
from tiprpo.post.mesh import spr_recovery
from tiprpo.post.mesh.spr_recovery import MIN_PIVOT, SPRMethod, SPRRecovery
from tiprpo.post.mesh.vtu_assembler import VTUAssembler
from tiprpo.pre.mesh.quadrature_table import QuadratureTable
from tiprpo.pre.mesh.topology import MeshTopology

pytestmark = pytest.mark.filterwarnings("ignore:Using WLS_QR SPR method:UserWarning")

EPS32 = float(np.finfo(np.float32).eps)
# Largest error of a recovered value, relative to the largest value of the field. Each of the at
# most 10 columns adds a rounding error of about EPS32, and a column that passes the pivot limit
# amplifies it by at most about 1 / MIN_PIVOT. This gives 1.2e-3; the mean of a corner patch
# misses the linear field below by far more.
LIMIT = 10 * EPS32 / MIN_PIVOT

# Nodes of the reference elements, in the order of the shape functions of QuadratureTable.
HEX8_NODES = np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ]
)
HEX20_NODES = np.concatenate(
    [
        HEX8_NODES,
        [
            [0, -1, -1],
            [1, 0, -1],
            [0, 1, -1],
            [-1, 0, -1],
            [0, -1, 1],
            [1, 0, 1],
            [0, 1, 1],
            [-1, 0, 1],
            [-1, -1, 0],
            [1, -1, 0],
            [1, 1, 0],
            [-1, 1, 0],
        ],
    ]
)
GAUSS = {
    1: [0.0],
    2: [-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)],
    3: [-np.sqrt(0.6), 0.0, np.sqrt(0.6)],
}
# Elements per direction, nodes per element, Gauss points per direction.
MESHES = {
    "hex8_4x4x4": ((4, 4, 4), 8, 2),
    "hex8_4x4x1": ((4, 4, 1), 8, 2),
    "hex8_one_element": ((1, 1, 1), 8, 2),
    "hex8_4x4x1_one_point": ((4, 4, 1), 8, 1),
    "hex20_8_points": ((2, 2, 2), 20, 2),
    "hex20_27_points": ((2, 2, 2), 20, 3),
}

QUADRATIC_METHODS = [SPRMethod.NE, SPRMethod.WLS_QR, SPRMethod.ZZ]
ORDERS = ["Linear", "Quadratic"]


def _with_paths(methods):
    """``(method, path)`` pairs; ``wls`` has no Cholesky solve and so only one path."""
    return [
        pytest.param(method, path, id=f"{method.value}-{path}")
        for method in methods
        for path in (_nw_engine.REFERENCE, _nw_engine.NATIVE)
        if not (method is SPRMethod.WLS_QR and path == _nw_engine.NATIVE)
    ]


_alive = []


@pytest.fixture
def start_taichi():
    """Starts Taichi for a method, or skips when the backend cannot run it."""

    def start(method, path=_nw_engine.REFERENCE):
        cuda = os.environ.get("TI_BACKEND") == "cuda"
        options = {}
        if method is SPRMethod.WLS_QR:
            if cuda:
                pytest.skip("wls shares its patch rows between nodes and needs one thread")
            options["cpu_max_num_threads"] = 1
        ti.init(arch=ti.cuda if cuda else ti.cpu, offline_cache=False, **options)
        if path == _nw_engine.NATIVE:
            _require_native()

    yield start
    _alive.clear()
    ti.reset()


def _require_native():
    if _nw_engine.engine() is None:
        pytest.skip("this Taichi has no taichi.nw (NW_Engine is not installed)")
    arch = _nw_engine.current_arch_name()
    for operation in (spr_recovery.CHOLESKY_FACTOR, spr_recovery.CHOLESKY_SOLVE):
        if not _nw_engine.supports(operation, dtype="f32", arch=arch):
            pytest.skip(f"this Taichi has no native {operation} for f32 on {arch}")


def _build(mesh_name, method, order):
    """``(spr, X)`` on a regular mesh of unit cubes."""
    cells, nv, n_gauss = MESHES[mesh_name]
    reference = HEX8_NODES if nv == 8 else HEX20_NODES
    shape = QuadratureTable._shape_hex8 if nv == 8 else QuadratureTable._shape_hex20
    corner = np.stack(np.meshgrid(*map(np.arange, cells), indexing="ij"), axis=-1).reshape(-1, 3)
    # Node positions in half cell sizes, which are integers for mid-edge nodes as well.
    places = 2 * corner[:, None, :] + 1 + reference[None, :, :]
    nodes, conn = np.unique(places.reshape(-1, 3), axis=0, return_inverse=True)
    conn = conn.reshape(len(corner), nv).astype(np.int32)
    X = 0.5 * nodes
    line = GAUSS[n_gauss]
    Ng = np.array([shape(x, y, z, dtype=np.float64) for x in line for y in line for z in line])

    topology = MeshTopology(conn, len(X))
    node_ptr, node_elems = topology.build_node_patches()
    ele_ptr, ele_patch = topology.build_element_patches_1ring()
    spr = SPRRecovery(
        Np=len(X),
        Ne=len(conn),
        nv=nv,
        nGP=len(Ng),
        SPR_order=order,
        SPR_Method=method,
        K_R=3.5,
        MIN_ROWS_FACTOR=2,
        BLEND_C=10.0,
        conn=conn,
        X0=X,
        node_ptr=node_ptr,
        patch_elems=node_elems,
        ele_ptr=ele_ptr,
        ele_patch=ele_patch,
        node_inc_ptr=node_ptr,
        node_inc_elems=node_elems,
        Ng=Ng,
    )
    _alive.append(spr)  # keeps each instance, and so its compiled kernels, distinct
    return spr, X


def _recover(spr, values, path=_nw_engine.REFERENCE):
    spr.gp_scalar.from_numpy(values.astype(np.float32))
    previous = _nw_engine.set_path_override(path)
    try:
        spr.recover()
    finally:
        _nw_engine.set_path_override(previous)
    return spr.nodal_out.to_numpy().astype(np.float64)


def _points(spr):
    return spr.gp_xyz.to_numpy().astype(np.float64)


def _constant(x):
    return np.ones(x.shape[:-1])


def _linear(x):
    return 2.0 + 0.5 * x[..., 0] - 0.25 * x[..., 1] + 0.75 * x[..., 2]


def _quadratic(x):
    a, b, c = x[..., 0] - 2.0, x[..., 1] - 2.0, x[..., 2] - 2.0
    return 1 + a - b + a * a - 0.5 * b * b + 0.25 * c * c + 0.3 * a * b - 0.2 * b * c + 0.4 * c * a


def _wavy(x):
    return 5.0 + np.sin(2.0 * x[..., 0]) * np.cos(1.5 * x[..., 1]) + np.sin(2.5 * x[..., 2])


def _assert_recovered(spr, X, field, path, where=slice(None)):
    values = field(_points(spr))
    error = np.abs(_recover(spr, values, path) - field(X))[where]
    assert np.all(error <= LIMIT * np.abs(values).max()), (field.__name__, error.max())


@pytest.mark.parametrize("mesh_name", ["hex8_4x4x4", "hex8_4x4x1", "hex20_8_points"])
@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize(("method", "path"), _with_paths(SPRMethod))
def test_constant_and_linear_fields_are_recovered_at_every_node(
    start_taichi, mesh_name, order, method, path
):
    start_taichi(method, path)
    spr, X = _build(mesh_name, method, order)
    for field in (_constant, _linear):
        _assert_recovered(spr, X, field, path)


@pytest.mark.parametrize(("method", "path"), _with_paths(QUADRATIC_METHODS))
def test_a_quadratic_field_is_recovered_at_the_inner_nodes_of_a_hex8_mesh(
    start_taichi, method, path
):
    start_taichi(method, path)
    spr, X = _build("hex8_4x4x4", method, "Quadratic")
    inner = np.all((X > 0.0) & (X < 4.0), axis=1)
    assert inner.sum() == 27
    _assert_recovered(spr, X, _quadratic, path, where=inner)


@pytest.mark.parametrize(("method", "path"), _with_paths(QUADRATIC_METHODS))
def test_a_quadratic_field_is_recovered_at_every_node_with_27_points(start_taichi, method, path):
    """Three layers of points per element determine the quadratic fit at the surface too."""
    start_taichi(method, path)
    spr, X = _build("hex20_27_points", method, "Quadratic")
    _assert_recovered(spr, X, _quadratic, path)


@pytest.mark.parametrize(("method", "path"), _with_paths(QUADRATIC_METHODS))
def test_a_single_element_takes_the_linear_fit(start_taichi, method, path):
    start_taichi(method, path)
    quadratic, X = _build("hex8_one_element", method, "Quadratic")
    linear, _ = _build("hex8_one_element", method, "Linear")
    for field in (_constant, _linear):
        _assert_recovered(quadratic, X, field, path)
    values = _wavy(_points(quadratic))
    difference = np.abs(_recover(quadratic, values, path) - _recover(linear, values, path))
    assert difference.max() <= LIMIT * np.abs(values).max()


@pytest.mark.parametrize("mesh_name", ["hex8_4x4x4", "hex8_4x4x1"])
@pytest.mark.parametrize("method", [SPRMethod.NE, SPRMethod.ZZ], ids=lambda m: m.value)
def test_both_cholesky_paths_choose_the_same_fit(start_taichi, mesh_name, method):
    """The field is neither linear nor quadratic, so the two fits give different values and a
    different choice shows."""
    start_taichi(method, _nw_engine.NATIVE)
    results = []
    for path in (_nw_engine.REFERENCE, _nw_engine.NATIVE):
        spr, _ = _build(mesh_name, method, "Quadratic")
        values = _wavy(_points(spr))
        results.append(_recover(spr, values, path))
    # Each path may be off by the limit.
    assert np.abs(results[0] - results[1]).max() <= 2 * LIMIT * np.abs(values).max()


@pytest.mark.parametrize(
    ("method", "path"), _with_paths([m for m in SPRMethod if m is not SPRMethod.ZZ])
)
def test_a_patch_without_a_linear_fit_gives_its_mean(start_taichi, method, path):
    """One layer of elements with one point each: the points of a patch lie in one plane, and
    are fewer than 4 at the outline. All are equally far from the node, so the weighted mean
    is the plain mean. ``zz`` blends the means of several elements and is left out."""
    start_taichi(method, path)
    spr, X = _build("hex8_4x4x1_one_point", method, "Linear")
    values = 5.0 + np.random.default_rng(3).uniform(-1.0, 1.0, (16, 1))
    ptr, elems = spr.node_ptr.to_numpy(), spr.patch_elems.to_numpy()
    expected = [values[elems[ptr[i] : ptr[i + 1]]].mean() for i in range(len(X))]
    np.testing.assert_allclose(_recover(spr, values, path), expected, rtol=1e-5, atol=0)


def test_the_default_order_of_the_assembler_is_linear():
    assert inspect.signature(VTUAssembler).parameters["SPR_order"].default == "Linear"
