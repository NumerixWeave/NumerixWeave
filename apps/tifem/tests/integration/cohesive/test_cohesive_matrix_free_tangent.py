"""Matrix-free tangent form of ``CohesiveInterface`` against the assembled element matrix.

Two elements over the same nodes, displacement and committed history go through
``MechanicalOperatorPartial``: one stores the dense ``Ktangent``, the other one modulus per
Gauss point. The operator action and the preconditioner diagonal must agree to a tolerance of
the floating-point type; the two forms sum in a different order, so they are not bitwise equal.
"""

import gc
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import taichi as ti

N_ELEMENTS = 6
BULK_DIAG = 3.0
#: (Taichi type, numpy type, relative tolerance against the largest reference entry)
PRECISIONS = {"f64": (ti.f64, np.float64, 1e-10), "f32": (ti.f32, np.float32, 1e-5)}
FACES = [
    ("quad4", "gauss"),
    ("quad4", "newton_cotes"),
    ("quad8", "gauss"),
    ("quad8", "newton_cotes"),
]


def _cohesive_params():
    return {
        "sigma_n": 30.0e6,
        "sigma_s": 60.0e6,
        "G_Ic": 280.0,
        "G_IIc": 800.0,
        "K_n": 1.0e14,
        "K_s": 1.0e14,
        "bk_eta": 1.45,
        "eta_visc": 0.0,
    }


def _init(precision):
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=PRECISIONS[precision][0])


@pytest.fixture(autouse=True)
def ti_scope():
    """Each test initialises Taichi for its own precision; leave the f64 CPU default behind."""
    yield
    _init("f64")


def _face_xy(face_kind):
    corners = np.array([[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]])
    if face_kind == "quad4":
        return corners
    mids = 0.5 * (corners + np.roll(corners, -1, axis=0))
    return np.vstack([corners, mids])


def _patches(face_kind):
    """Disjoint, distorted and tilted unit patches with coincident bottom and top faces.

    Returns ``(X, U, connectivity)``. Every element opens past the normal onset (softening);
    the shear jump is along s1, along s2, along both, or zero, so the directional shear block
    and its isotropic fallback are both taken.
    """
    rng = np.random.default_rng(533)
    xy = _face_xy(face_kind)
    nface = xy.shape[0]
    X = np.zeros((N_ELEMENTS, 2 * nface, 3))
    U = np.zeros_like(X)
    shear = [(1.0, 0.0), (0.0, 1.0), (0.7, -0.4), (0.0, 0.0), (-0.3, 0.9), (0.0, 0.0)]
    for e in range(N_ELEMENTS):
        # An affine in-plane distortion and a tilt keep the surface flat, so the local
        # frame is the same at every point of the element but is not the global one.
        A = np.eye(2) + 0.2 * rng.uniform(-1.0, 1.0, (2, 2))
        face = np.zeros((nface, 3))
        face[:, :2] = xy @ A.T
        tilt = 0.3 * rng.uniform(-1.0, 1.0, 2)
        face[:, 2] = face[:, :2] @ tilt
        X[e, :nface] = X[e, nface:] = face
        g1 = np.array([A[0, 0], A[1, 0], A[:, 0] @ tilt])
        g2 = np.array([A[0, 1], A[1, 1], A[:, 1] @ tilt])
        normal = np.cross(g1, g2)
        normal /= np.linalg.norm(normal)
        s1 = g1 / np.linalg.norm(g1)
        s2 = np.cross(normal, s1)
        opening = (4.0 + e) * 1e-7 * normal + 1e-7 * (shear[e][0] * s1 + shear[e][1] * s2)
        U[e, nface:] = opening
    nnodes = N_ELEMENTS * 2 * nface
    conn = np.arange(nnodes, dtype=np.int32).reshape(N_ELEMENTS, 2 * nface)
    return X.reshape(nnodes, 3), U.reshape(nnodes, 3), conn


def _element(face_kind, rule, dtype, conn, **kwargs):
    from ticonstit.Cohesive import CohesiveLaw
    from tifem.Elements.CohesiveInterface import CohesiveInterface
    from tifem.Ref_elements.face_elements import FaceQuad4, FaceQuad8

    face = FaceQuad8(rule=rule) if face_kind == "quad8" else FaceQuad4(rule=rule)
    law = CohesiveLaw(params=_cohesive_params(), law_kind="bilinear")
    elem = CohesiveInterface(conn.shape[0], face=face, law=law, dtype=dtype, **kwargs)
    elem.set_connectivity(conn)
    return elem


@ti.data_oriented
class _BulkStandIn:
    """A diagonal bulk operator: ``K v = BULK_DIAG * v`` and the same scalar on ``GlobalDiag``."""

    def __init__(self, sim):
        self.sim = sim

    def Calc_Inner_Force(self):
        pass

    def Calc_Element_Stiffness(self):
        self.sim.GlobalDiag.fill(BULK_DIAG)

    @ti.kernel
    def Mat_Vec_Ku(self, x: ti.template(), out_y: ti.template()):
        for i in x:
            out_y[i] = BULK_DIAG * x[i]


def _operator(elem, X_np, U_np, dtype, np_type):
    from tifem.fe_operators.adapters import MechanicalOperatorPartial

    nnodes = X_np.shape[0]
    sim = SimpleNamespace(Nnodes=nnodes, cohesive_element=elem)
    for name in ("position", "Displacement", "Force", "GlobalDiag"):
        setattr(sim, name, ti.Vector.field(3, dtype=dtype, shape=nnodes))
    sim.position.from_numpy(X_np.astype(np_type))
    sim.Displacement.from_numpy(U_np.astype(np_type))
    op = MechanicalOperatorPartial(sim, _BulkStandIn(sim))
    assert op._cohesive is elem
    return op, sim


def _action_and_diagonal(op, sim, v_np, dtype, np_type):
    """One operator update, then ``(K v, GlobalDiag)`` without the bulk stand-in's share."""
    op.update_operator(state=sim)
    v = ti.Vector.field(3, dtype=dtype, shape=sim.Nnodes)
    y = ti.Vector.field(3, dtype=dtype, shape=sim.Nnodes)
    v.from_numpy(v_np.astype(np_type))
    op.apply_A(v, sim, y)
    action = y.to_numpy().astype(np.float64) - BULK_DIAG * v_np.astype(np_type)
    return action, sim.GlobalDiag.to_numpy().astype(np.float64) - BULK_DIAG


def _assert_close(candidate, reference, rtol):
    scale = np.abs(reference).max()
    assert np.isfinite(candidate).all() and scale > 0.0
    assert np.abs(candidate - reference).max() <= rtol * scale


def _both_forms(face_kind, rule, precision, U_scale=1.0, commit=False):
    """Action and diagonal of the assembled and of the matrix-free form in the same state.

    With ``commit`` the history of the full opening is committed first, so a state at
    ``U_scale < 1`` is evaluated on the unloading branch of the damaged interface.
    """
    _init(precision)
    dtype, np_type, _ = PRECISIONS[precision]
    X_np, U_np, conn = _patches(face_kind)
    v_np = np.random.default_rng(7).standard_normal(X_np.shape)
    results = {}
    for tangent in ("assembled", "matrix_free"):
        elem = _element(face_kind, rule, dtype, conn, tangent=tangent)
        op, sim = _operator(elem, X_np, U_np, dtype, np_type)
        if commit:
            op.assemble_residual(sim.Displacement, sim, None)
            op.commit_step(sim)
            assert elem.damage.to_numpy().max() > 0.0
            sim.Displacement.from_numpy((U_scale * U_np).astype(np_type))
        results[tangent] = _action_and_diagonal(op, sim, v_np, dtype, np_type)
    return results


@pytest.mark.parametrize("precision", sorted(PRECISIONS))
@pytest.mark.parametrize(("face_kind", "rule"), FACES)
def test_matrix_free_matches_assembled_while_softening(face_kind, rule, precision):
    results = _both_forms(face_kind, rule, precision)
    rtol = PRECISIONS[precision][2]
    for candidate, reference in zip(results["matrix_free"], results["assembled"], strict=True):
        _assert_close(candidate, reference, rtol)


@pytest.mark.parametrize("precision", sorted(PRECISIONS))
@pytest.mark.parametrize(("face_kind", "rule"), [("quad4", "gauss"), ("quad8", "newton_cotes")])
def test_matrix_free_matches_assembled_with_committed_damage(face_kind, rule, precision):
    results = _both_forms(face_kind, rule, precision, U_scale=0.6, commit=True)
    rtol = PRECISIONS[precision][2]
    for candidate, reference in zip(results["matrix_free"], results["assembled"], strict=True):
        _assert_close(candidate, reference, rtol)


@pytest.mark.parametrize("precision", sorted(PRECISIONS))
@pytest.mark.parametrize(("face_kind", "rule"), FACES)
def test_element_matrices_of_the_point_moduli_match_the_dense_tangent(face_kind, rule, precision):
    _init(precision)
    dtype, np_type, rtol = PRECISIONS[precision]
    X_np, U_np, conn = _patches(face_kind)
    tangents = {}
    for tangent in ("assembled", "matrix_free"):
        elem = _element(face_kind, rule, dtype, conn, tangent=tangent)
        op, sim = _operator(elem, X_np, U_np, dtype, np_type)
        op.update_operator(state=sim)
        tangents[tangent], connectivity = op.cohesive_element_tangents()
        np.testing.assert_array_equal(connectivity, conn)
    assert tangents["matrix_free"].shape == tangents["assembled"].shape
    mf = tangents["matrix_free"]
    np.testing.assert_array_equal(mf, mf.transpose(0, 2, 1))
    _assert_close(tangents["matrix_free"], tangents["assembled"], rtol)


@pytest.mark.parametrize("face_kind", ["quad4", "quad8"])
def test_matrix_free_tangent_is_refreshed_by_each_operator_update(face_kind):
    """The stored moduli change only at ``update_operator``, as the dense matrix does."""
    _init("f64")
    X_np, U_np, conn = _patches(face_kind)
    v_np = np.random.default_rng(7).standard_normal(X_np.shape)
    elem = _element(face_kind, "gauss", ti.f64, conn, tangent="matrix_free")
    op, sim = _operator(elem, X_np, U_np, ti.f64, np.float64)
    first, _ = _action_and_diagonal(op, sim, v_np, ti.f64, np.float64)

    sim.Displacement.from_numpy(0.1 * U_np)
    v = ti.Vector.field(3, dtype=ti.f64, shape=sim.Nnodes)
    y = ti.Vector.field(3, dtype=ti.f64, shape=sim.Nnodes)
    v.from_numpy(v_np)
    op.apply_A(v, sim, y)
    _assert_close(y.to_numpy() - BULK_DIAG * v_np, first, 1e-13)

    elastic, _ = _action_and_diagonal(op, sim, v_np, ti.f64, np.float64)
    assert np.abs(elastic - first).max() > 0.1 * np.abs(first).max()


@pytest.mark.parametrize("face_kind", ["quad4", "quad8"])
def test_default_is_the_assembled_form(face_kind):
    """Without the switch the element and the operator use the dense matrix as before."""
    _init("f64")
    X_np, U_np, conn = _patches(face_kind)
    v_np = np.random.default_rng(7).standard_normal(X_np.shape)
    outputs = []
    for kwargs in ({}, {"tangent": "assembled"}):
        elem = _element(face_kind, "gauss", ti.f64, conn, **kwargs)
        assert elem.matrix_free_tangent is False
        assert elem.tangent_gp is None
        assert elem.Ktangent.shape == (N_ELEMENTS, elem.n_eldof, elem.n_eldof)
        op, sim = _operator(elem, X_np, U_np, ti.f64, np.float64)
        action, diagonal = _action_and_diagonal(op, sim, v_np, ti.f64, np.float64)

        K = elem.Ktangent.to_numpy()
        dofs = (3 * conn[:, :, None] + np.arange(3)).reshape(N_ELEMENTS, -1)
        expected = np.zeros(v_np.size)
        expected_diag = np.zeros(v_np.size)
        for e in range(N_ELEMENTS):
            expected[dofs[e]] += K[e] @ v_np.reshape(-1)[dofs[e]]
            expected_diag[dofs[e]] += np.diag(K[e])
        _assert_close(action.reshape(-1), expected, 1e-12)
        _assert_close(diagonal.reshape(-1), expected_diag, 1e-12)
        outputs.append((action, diagonal))
    for default, explicit in zip(*outputs, strict=True):
        _assert_close(default, explicit, 1e-13)


def test_matrix_free_storage_replaces_the_dense_matrix():
    _init("f64")
    for face_kind, rule, n_gp in (("quad4", "gauss", 4), ("quad8", "gauss", 9)):
        _, _, conn = _patches(face_kind)
        elem = _element(face_kind, rule, ti.f64, conn, tangent="matrix_free")
        assert elem.matrix_free_tangent is True
        assert elem.tangent_gp.shape == (N_ELEMENTS, n_gp)
        assert (elem.tangent_gp.n, elem.tangent_gp.m) == (3, 3)


def test_dense_matrix_consumers_fail_on_a_matrix_free_element():
    """Reading or assembling ``Ktangent`` names the switch instead of failing obscurely."""
    _init("f64")
    X_np, _, conn = _patches("quad4")
    elem = _element("quad4", "gauss", ti.f64, conn, tangent="matrix_free")
    with pytest.raises(RuntimeError, match="tangent='matrix_free'"):
        _ = elem.Ktangent
    X = ti.Vector.field(3, dtype=ti.f64, shape=X_np.shape[0])
    U = ti.Vector.field(3, dtype=ti.f64, shape=X_np.shape[0])
    with pytest.raises(Exception, match="tangent='matrix_free'"):
        elem.Calc_Element_Stiffness_Cohesive(X, U, 0.0)

    from tifem.fe_operators.adapters import _cohesive_diag_accumulate

    with pytest.raises(RuntimeError, match="tangent='matrix_free'"):
        _cohesive_diag_accumulate(elem.Ktangent, elem.connectivity, X, elem.nnodes)


def test_unknown_tangent_form_is_refused():
    _init("f64")
    _, _, conn = _patches("quad4")
    with pytest.raises(ValueError, match="assembled"):
        _element("quad4", "gauss", ti.f64, conn, tangent="dense")


def _build_from_config(mesh_cfg, conn):
    from ticonstit.Cohesive import CohesiveLaw
    from tifem.Sim_managers.factories.component_factory import _build_cohesive_element

    sim = SimpleNamespace(cohesive_element=None)
    mesh = SimpleNamespace(El_dict={"coh": {"connectivity": conn}}, el_type_names=["hex8"])
    law = CohesiveLaw(params=_cohesive_params(), law_kind="bilinear")
    _build_cohesive_element(
        config=SimpleNamespace(mesh=mesh_cfg),
        sim=sim,
        mesh=mesh,
        materials={1: law},
        ti_type=ti.f64,
    )
    return sim.cohesive_element


def test_config_switch_reaches_the_element():
    from tifem.Sim_managers.config.schema import MeshConfig

    _init("f64")
    _, _, conn = _patches("quad4")
    default = MeshConfig(file="mesh.inp", element_type="hex8", cohesive_block="coh")
    assert default.cohesive_tangent == "assembled"
    assert _build_from_config(default, conn).matrix_free_tangent is False

    opted_in = MeshConfig(
        file="mesh.inp", element_type="hex8", cohesive_block="coh", cohesive_tangent="matrix_free"
    )
    assert _build_from_config(opted_in, conn).matrix_free_tangent is True

    # A stand-in config without the field keeps the assembled form.
    mock_cfg = MagicMock()
    mock_cfg.cohesive_block = "coh"
    mock_cfg.cohesive_quadrature = "gauss"
    assert _build_from_config(mock_cfg, conn).matrix_free_tangent is False
