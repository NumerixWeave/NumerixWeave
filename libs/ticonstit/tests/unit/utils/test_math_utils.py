"""``ticonstit.utils.math_utils``: Voigt conversions, rank-4 operations, the
Pattern-2 R4 -> Voigt6 projection and the quaternion <-> R primitives (CPU f64)."""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers.aniso_sym_ref import (
    VOIGT_INDICES,
    R_from_axis_angle,
    R_from_quaternion,
    is_rotation,
    r4_vec_from_tensor4,
    tensor4_to_voigt6_direct,
    tensor4_to_voigt6_tensorial,
    voigt6_to_tensor4,
)

from ticonstit.HyperElastic import _tensor4_to_voigt
from ticonstit.utils.math_utils import (
    R4_contract_R2,
    R4_innerT,
    R4_rotate,
    R4_to_voigt6_direct,
    R4_to_voigt6_direct_np,
    R_to_quat,
    from_voigt,
    mult_mat_Voigt,
    mult_voigt,
    mult_voigt_4,
    quat_to_R,
    swap_indices,
    to_voigt,
)

pytestmark = pytest.mark.taichi

_TOL_NP = 1e-14
_TOL_TI = 1e-12


@pytest.fixture(scope="module", autouse=True)
def init_taichi():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    global _c_in, _m_out, _q_in, _R_out, _R_in, _q_out
    _c_in = ti.Vector.field(81, ti.f64, shape=())
    _m_out = ti.Matrix.field(6, 6, ti.f64, shape=())
    _q_in = ti.Vector.field(4, ti.f64, shape=())
    _R_out = ti.Matrix.field(3, 3, ti.f64, shape=())
    _R_in = ti.Matrix.field(3, 3, ti.f64, shape=())
    _q_out = ti.Vector.field(4, ti.f64, shape=())
    yield
    gc.collect()
    ti.reset()


_IDENTITY_6 = [[1.0 if i == j else 0.0 for j in range(6)] for i in range(6)]


# ---------------------------------------------------------------------------
# Voigt conversions and products
# ---------------------------------------------------------------------------
@ti.kernel
def _to_voigt_kernel(mat: ti.types.matrix(3, 3, ti.f64)) -> ti.types.vector(6, ti.f64):
    return to_voigt(mat)


@ti.kernel
def _from_voigt_kernel(vec: ti.types.vector(6, ti.f64)) -> ti.types.matrix(3, 3, ti.f64):
    return from_voigt(vec)


@ti.kernel
def _mult_voigt_kernel(A: ti.types.vector(6, ti.f64), B: ti.types.vector(6, ti.f64)) -> ti.f64:
    return mult_voigt(A, B)


@ti.kernel
def _mult_mat_voigt_kernel(
    mat: ti.types.matrix(3, 3, ti.f64), vec: ti.types.vector(6, ti.f64)
) -> ti.types.matrix(3, 3, ti.f64):
    return mult_mat_Voigt(mat, vec)


@ti.kernel
def _swap_indices_kernel(
    A: ti.types.vector(6, ti.f64), B: ti.types.vector(6, ti.f64)
) -> ti.types.vector(6, ti.f64):
    return swap_indices(A, B)


@ti.kernel
def _mult_voigt_4_kernel(
    A: ti.types.matrix(6, 6, ti.f64), B: ti.types.vector(6, ti.f64)
) -> ti.types.vector(6, ti.f64):
    return mult_voigt_4(A, B)


def test_to_voigt_order_is_xx_yy_zz_xy_xz_yz():
    mat = ti.Matrix([[1.0, 2.0, 3.0], [2.0, 4.0, 5.0], [3.0, 5.0, 6.0]], ti.f64)
    voigt = _to_voigt_kernel(mat)
    np.testing.assert_allclose(voigt.to_numpy(), [1.0, 4.0, 6.0, 2.0, 3.0, 5.0], atol=1e-12)


def test_from_voigt_general():
    vec = ti.Vector([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], ti.f64)
    mat = _from_voigt_kernel(vec)
    expected = np.array([[1.0, 4.0, 5.0], [4.0, 2.0, 6.0], [5.0, 6.0, 3.0]])
    np.testing.assert_allclose(mat.to_numpy(), expected, atol=1e-12)


def test_voigt_round_trip():
    original = ti.Matrix([[1.0, 2.0, 3.0], [2.0, 4.0, 5.0], [3.0, 5.0, 6.0]], ti.f64)
    recovered = _from_voigt_kernel(_to_voigt_kernel(original))
    np.testing.assert_allclose(recovered.to_numpy(), original.to_numpy(), atol=1e-12)


def test_mult_voigt_counts_shear_components_twice():
    A = ti.Vector([1.0, 2.0, 3.0, 1.0, 1.0, 1.0], ti.f64)
    B = ti.Vector([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], ti.f64)
    # full dot product 9 + shear dot product 3
    assert abs(_mult_voigt_kernel(A, B) - 12.0) < 1e-12


def test_mult_mat_voigt_identity():
    mat = ti.Matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], ti.f64)
    vec = ti.Vector([1.0, 2.0, 3.0, 0.0, 0.0, 0.0], ti.f64)
    result = _mult_mat_voigt_kernel(mat, vec)
    np.testing.assert_allclose(result.to_numpy(), np.diag([1.0, 2.0, 3.0]), atol=1e-12)


def test_swap_indices_identity_transformation_returns_input():
    A = ti.Vector([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], ti.f64)
    B = ti.Vector([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], ti.f64)
    result = _swap_indices_kernel(A, B)
    np.testing.assert_allclose(result.to_numpy(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], atol=1e-10)


def test_swap_indices_result_is_symmetric():
    A = ti.Vector([1.0, 2.0, 3.0, 0.0, 0.0, 0.0], ti.f64)
    B = ti.Vector([2.0, 2.0, 2.0, 1.0, 1.0, 1.0], ti.f64)
    r = _swap_indices_kernel(A, B).to_numpy()
    mat = np.array([[r[0], r[3], r[4]], [r[3], r[1], r[5]], [r[4], r[5], r[2]]])
    np.testing.assert_allclose(mat, mat.T, atol=1e-10)


def test_mult_voigt_4_doubles_shear_rows():
    A = ti.Matrix(_IDENTITY_6, ti.f64)
    B = ti.Vector([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], ti.f64)
    result = _mult_voigt_4_kernel(A, B)
    np.testing.assert_allclose(result.to_numpy(), [1.0, 2.0, 3.0, 8.0, 10.0, 12.0], atol=1e-10)


# ---------------------------------------------------------------------------
# Rank-4 operations
# ---------------------------------------------------------------------------
@ti.kernel
def _R4_contract_R2_kernel(
    C: ti.types.vector(81, ti.f64), a: ti.types.matrix(3, 3, ti.f64)
) -> ti.types.matrix(3, 3, ti.f64):
    return R4_contract_R2(C, a)


@ti.kernel
def _R4_rotate_kernel(
    C: ti.types.vector(81, ti.f64), R: ti.types.matrix(3, 3, ti.f64)
) -> ti.types.vector(81, ti.f64):
    return R4_rotate(C, R)


def test_R4_contract_R2_identity():
    C = ti.Vector([0.0] * 81, ti.f64)
    for i in range(3):
        for j in range(3):
            C[i * 27 + j * 9 + i * 3 + j] = 1.0  # C_ijkl = delta_ik delta_jl
    a = ti.Matrix([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], ti.f64)
    result = _R4_contract_R2_kernel(C, a)
    np.testing.assert_allclose(result.to_numpy(), a.to_numpy(), atol=1e-10)


@ti.kernel
def _R4_innerT_kernel(
    C: ti.types.vector(81, ti.f64), a: ti.types.matrix(3, 3, ti.f64)
) -> ti.types.matrix(3, 3, ti.f64):
    return R4_innerT(C, a)


def test_R4_innerT_matches_numpy_first_pair_contraction():
    # A general C (no minor or major symmetry) separates C_ijkl a_ij from C_ijkl a_kl.
    rng = np.random.default_rng(20261123)
    C4 = rng.standard_normal((3, 3, 3, 3))
    a = rng.standard_normal((3, 3))
    expected = np.einsum("ijkl,ij->kl", C4, a)
    result = _R4_innerT_kernel(
        ti.Vector(C4.reshape(81).tolist(), ti.f64), ti.Matrix(a.tolist(), ti.f64)
    ).to_numpy()
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-12)
    assert not np.allclose(result, np.einsum("ijkl,kl->ij", C4, a))


def test_R4_innerT_equals_contract_R2_for_major_symmetric_C():
    rng = np.random.default_rng(7)
    C4 = rng.standard_normal((3, 3, 3, 3))
    C4 = 0.5 * (C4 + C4.transpose(2, 3, 0, 1))
    a = rng.standard_normal((3, 3))
    C = ti.Vector(C4.reshape(81).tolist(), ti.f64)
    A = ti.Matrix(a.tolist(), ti.f64)
    np.testing.assert_allclose(
        _R4_innerT_kernel(C, A).to_numpy(),
        _R4_contract_R2_kernel(C, A).to_numpy(),
        rtol=1e-10,
        atol=1e-12,
    )


def test_R4_rotate_identity_rotation():
    C = ti.Vector([float(i) for i in range(81)], ti.f64)
    R = ti.Matrix([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], ti.f64)
    np.testing.assert_allclose(_R4_rotate_kernel(C, R).to_numpy(), C.to_numpy(), atol=1e-10)


# ---------------------------------------------------------------------------
# R4 -> Voigt6 Pattern-2 projection
# ---------------------------------------------------------------------------
_C6_ANISO = np.diag([10.0, 8.0, 6.0, 2.0, 2.5, 3.0])
_C6_ANISO[0, 1] = _C6_ANISO[1, 0] = 4.0
_C6_ANISO[0, 2] = _C6_ANISO[2, 0] = 3.5
_C6_ANISO[1, 2] = _C6_ANISO[2, 1] = 2.8

_E, _NU = 200.0, 0.3
_LAM = _E * _NU / ((1 + _NU) * (1 - 2 * _NU))
_MU_ISO = _E / (2 * (1 + _NU))
_C6_ISO = np.zeros((6, 6))
_C6_ISO[:3, :3] = _LAM
_C6_ISO[range(3), range(3)] += 2 * _MU_ISO
_C6_ISO[range(3, 6), range(3, 6)] = _MU_ISO  # tensorial (Pattern-1) shear

_PROBES = [_C6_ANISO, _C6_ISO]
_R4_VECS = [r4_vec_from_tensor4(voigt6_to_tensor4(c)) for c in _PROBES]


@ti.kernel
def _k_r4_to_voigt6_direct():
    _m_out[None] = R4_to_voigt6_direct(_c_in[None])


def _ti_project(r4_vec: np.ndarray) -> np.ndarray:
    _c_in.from_numpy(np.asarray(r4_vec, dtype=float))
    _k_r4_to_voigt6_direct()
    return _m_out.to_numpy()


@pytest.mark.parametrize("c6", _PROBES)
def test_r4_to_voigt6_numpy_matches_oracle(c6):
    C4 = voigt6_to_tensor4(c6)
    result = R4_to_voigt6_direct_np(r4_vec_from_tensor4(C4))
    np.testing.assert_allclose(result, tensor4_to_voigt6_direct(C4), atol=_TOL_NP)


@pytest.mark.parametrize("c6", _PROBES)
def test_r4_to_voigt6_numpy_matches_hyperelastic_pattern2(c6):
    C4 = voigt6_to_tensor4(c6)
    result = R4_to_voigt6_direct_np(r4_vec_from_tensor4(C4))
    np.testing.assert_allclose(result, _tensor4_to_voigt(C4), atol=_TOL_NP)


@pytest.mark.parametrize("c6", _PROBES)
def test_r4_to_voigt6_shear_columns_are_2x_pattern1(c6):
    C4 = voigt6_to_tensor4(c6)
    direct = R4_to_voigt6_direct_np(r4_vec_from_tensor4(C4))
    tensorial = tensor4_to_voigt6_tensorial(C4)
    for b, (k, l) in enumerate(VOIGT_INDICES):
        w = 2.0 if k != l else 1.0
        np.testing.assert_allclose(direct[:, b], w * tensorial[:, b], atol=_TOL_NP)


@pytest.mark.parametrize("r4_vec", _R4_VECS)
def test_r4_to_voigt6_taichi_matches_numpy(r4_vec):
    np.testing.assert_allclose(_ti_project(r4_vec), R4_to_voigt6_direct_np(r4_vec), atol=_TOL_TI)


def test_r4_to_voigt6_flat_index_convention():
    # Only C_0102 and its minor-symmetric mirrors are set: lands at C6[3, 4]
    # with the Pattern-2 shear-column weight 2 (k=0 != l=2).
    C4 = np.zeros((3, 3, 3, 3))
    C4[0, 1, 0, 2] = C4[1, 0, 0, 2] = C4[0, 1, 2, 0] = C4[1, 0, 2, 0] = 99.0
    result = R4_to_voigt6_direct_np(r4_vec_from_tensor4(C4))
    assert abs(result[3, 4] - 198.0) < _TOL_NP
    result[3, 4] = 0.0
    np.testing.assert_allclose(result, 0.0, atol=_TOL_NP)


# ---------------------------------------------------------------------------
# Quaternion <-> rotation primitives
# ---------------------------------------------------------------------------
@ti.kernel
def _k_quat_to_R():
    _R_out[None] = quat_to_R(_q_in[None])


@ti.kernel
def _k_R_to_quat():
    _q_out[None] = R_to_quat(_R_in[None])


def _q2R(q):
    _q_in.from_numpy(np.asarray(q, dtype=float))
    _k_quat_to_R()
    return _R_out.to_numpy()


def _R2q(R):
    _R_in.from_numpy(np.asarray(R, dtype=float))
    _k_R_to_quat()
    return _q_out.to_numpy()


_QUATS = [
    (1.0, 0.0, 0.0, 0.0),  # identity
    (0.5, 0.5, 0.5, 0.5),  # 120 deg about [1,1,1]
    (0.7071067811865476, 0.0, 0.7071067811865476, 0.0),  # 90 deg about y
    (0.2, -0.3, 0.5, 0.1),  # non-unit -> internal normalisation
    (-0.4, 0.1, -0.2, 0.8),  # negative w -> double cover
]


@pytest.mark.parametrize("q", _QUATS)
def test_quat_to_R_matches_oracle(q):
    R_ti = _q2R(q)
    assert np.allclose(R_ti, R_from_quaternion(q), atol=_TOL_TI)
    assert is_rotation(R_ti)


@pytest.mark.parametrize(
    "axis, ang",
    [
        ([1, 0, 0], 0.0),  # trace>0 branch
        ([0, 0, 1], 1.3),
        ([1, -2, 0.5], 0.7),
        ([1, 1, 1], 2.9),  # near-pi, equal diagonal -> z pivot
        ([1, 0, 0], np.pi),  # x pivot, w=0 edge
        ([0, 1, 0], np.pi),  # y pivot, w=0 edge
        ([0, 0, 1], np.pi),  # z pivot, w=0 edge
    ],
)
def test_R_to_quat_roundtrip(axis, ang):
    R = R_from_axis_angle(axis, ang)
    q = _R2q(R)
    assert q[0] >= -1e-15  # canonical hemisphere
    assert abs(np.linalg.norm(q) - 1.0) < _TOL_TI
    assert np.allclose(_q2R(q), R, atol=_TOL_TI)


def test_quat_double_cover():
    q = np.array([0.5, 0.5, 0.5, 0.5])
    assert np.allclose(_q2R(q), _q2R(-q), atol=_TOL_TI)
