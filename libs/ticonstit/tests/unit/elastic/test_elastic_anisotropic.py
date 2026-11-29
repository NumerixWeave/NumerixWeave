"""``ElasticAnisotropic``: construction guards, build-time rotation, ``apply_C`` and
``eval_pk1`` against the SymPy oracle, an einsum reference and central FD (CPU f64)."""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers.aniso_sym_ref import (
    R_from_euler_xyz,
    SymOrientedMaterial,
)

from ticonstit.HyperElastic import StVenantKirchhoff
from ticonstit.Stress_models.ElasticAnisotropic import (
    ElasticAnisotropic,
    _voigt_to_tensor,
    convert_voigt_matrix,
    rotate_voigt_stiffness,
)
from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic

_TOL = 1e-10  # CPU-f64 oracle parity
_FD_TOL = 1e-6  # central-difference tangent
_APPLY_TOL = 1e-13


@pytest.fixture(scope="module", autouse=True)
def init_taichi():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    global _F_in, _P_out, _A_out
    _F_in = ti.Matrix.field(3, 3, ti.f64, shape=())
    _P_out = ti.Matrix.field(3, 3, ti.f64, shape=())
    _A_out = ti.Vector.field(81, ti.f64, shape=())
    yield
    gc.collect()
    ti.reset()


def _make_spd_matrix(seed=0):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(6, 6))
    return A @ A.T + np.eye(6) * 6.0


def _ortho_C_voigt() -> np.ndarray:
    """SPD orthotropic tensorial (Pattern-1) Voigt stiffness with normal coupling."""
    C = np.diag([200.0, 180.0, 160.0, 60.0, 55.0, 50.0]).astype(float)
    C[0, 1] = C[1, 0] = 40.0
    C[0, 2] = C[2, 0] = 35.0
    C[1, 2] = C[2, 1] = 38.0
    return C


def _iso_C_voigt(lam: float, mu: float) -> np.ndarray:
    C = np.zeros((6, 6))
    C[:3, :3] = lam
    for a in range(3):
        C[a, a] = lam + 2.0 * mu
    for a in range(3, 6):
        C[a, a] = mu  # tensorial (Pattern-1) shear diagonal
    return C


# ---------------------------------------------------------------------------
# Construction and build-time rotation
# ---------------------------------------------------------------------------
def test_construct_stores_C_voigt():
    C = _make_spd_matrix()
    model = ElasticAnisotropic({"C_voigt": C})
    np.testing.assert_allclose(model.C_tensor_np, C, atol=1e-12)


def test_convert_voigt_matrix_engineering_tensorial_roundtrip():
    C_eng = _make_spd_matrix(seed=1)
    C_back = convert_voigt_matrix(convert_voigt_matrix(C_eng, 1, 2), 2, 1)
    np.testing.assert_allclose(C_back, C_eng, atol=1e-12)


def test_rejects_bad_shape():
    with pytest.raises(ValueError, match="6x6"):
        ElasticAnisotropic({"C_voigt": np.eye(5)})


def test_rejects_nonsymmetric():
    C = _make_spd_matrix(seed=4)
    C[0, 1] += 1.0
    with pytest.raises(ValueError, match="symmetric"):
        ElasticAnisotropic({"C_voigt": C})


def test_rejects_indefinite():
    C = np.eye(6)
    C[0, 0] = -1.0
    with pytest.raises(ValueError, match="positive definite"):
        ElasticAnisotropic({"C_voigt": C})


def test_rejects_improper_rotation():
    R = np.eye(3)
    R[0, 0] = -1.0
    with pytest.raises(ValueError, match="det\\(R\\) = 1"):
        ElasticAnisotropic({"C_voigt": _make_spd_matrix(seed=8), "R": R})


def test_rotation_preserves_symmetry_and_energy():
    C = _make_spd_matrix(seed=6)
    angle = 0.3
    R = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0.0],
            [np.sin(angle), np.cos(angle), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    C_rot = rotate_voigt_stiffness(C, R)
    model = ElasticAnisotropic({"C_voigt": C, "R": R})
    np.testing.assert_allclose(model.C_tensor_np, C_rot, atol=1e-12)
    np.testing.assert_allclose(C_rot, C_rot.T, atol=1e-12)

    def voigt(E):
        return np.array([E[0, 0], E[1, 1], E[2, 2], E[0, 1], E[0, 2], E[1, 2]])

    # sigma:eps in tensorial Voigt weights the shear pairs twice
    M = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    E = np.array([[0.01, 0.002, 0.0], [0.002, -0.005, 0.0], [0.0, 0.0, 0.003]])
    e, e_rot = voigt(E), voigt(R @ E @ R.T)
    W = 0.5 * e @ M @ C @ M @ e
    W_rot = 0.5 * e_rot @ M @ C_rot @ M @ e_rot
    np.testing.assert_allclose(W_rot, W, atol=1e-10)


def test_rho_is_read_from_params_and_defaults_to_zero():
    model = ElasticAnisotropic({"C_voigt": _make_spd_matrix(seed=7), "rho": 7850.0})
    assert model.rho == pytest.approx(7850.0)
    assert ElasticAnisotropic({"C_voigt": _make_spd_matrix(seed=8)}).rho == 0.0


# ---------------------------------------------------------------------------
# apply_C
# ---------------------------------------------------------------------------
def _apply_via_kernel(model, t_np: np.ndarray) -> np.ndarray:
    t_in = ti.Matrix.field(3, 3, ti.f64, shape=())
    out = ti.Matrix.field(3, 3, ti.f64, shape=())
    t_in[None] = ti.Matrix(t_np.tolist())

    @ti.kernel
    def run():
        out[None] = model.apply_C(t_in[None])

    run()
    return out[None].to_numpy()


def test_apply_C_isotropic_degeneration_matches_elastic_isotropic():
    E, nu = 210.0e3, 0.3
    lam = nu * E / ((nu + 1.0) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    aniso = ElasticAnisotropic({"C_voigt": _iso_C_voigt(lam, mu), "rho": 1.0})
    iso = ElasticIsotropic({"E": E, "nu": nu, "rho": 1.0})
    rng = np.random.default_rng(20260821)
    for _ in range(3):
        t = rng.standard_normal((3, 3))  # non-symmetric: both laws symmetrize
        got = _apply_via_kernel(aniso, t)
        want = _apply_via_kernel(iso, t)
        np.testing.assert_allclose(got, want, rtol=_APPLY_TOL, atol=_APPLY_TOL * np.abs(want).max())


def test_apply_C_matches_einsum_reference():
    C6 = _ortho_C_voigt()
    model = ElasticAnisotropic({"C_voigt": C6, "rho": 1.0})
    C4 = _voigt_to_tensor(C6)
    rng = np.random.default_rng(7)
    for _ in range(3):
        t = rng.standard_normal((3, 3))
        want = np.einsum("ijkl,kl->ij", C4, 0.5 * (t + t.T))
        got = _apply_via_kernel(model, t)
        np.testing.assert_allclose(got, want, rtol=_APPLY_TOL, atol=_APPLY_TOL * np.abs(want).max())


# ---------------------------------------------------------------------------
# eval_pk1 (St.-Venant-Kirchhoff push-forward of the constant anisotropic C4)
# ---------------------------------------------------------------------------
# Shear-coupled rotation: a misapplied rotation index or 2x shear error is not
# silent here, as it would be on a diagonal-only R.
_R_SHEAR = R_from_euler_xyz(0.5, -0.4, 0.6)

# Non-symmetric F exercise the geometric tangent term.
_F_NONSYM = np.array([[1.05, 0.04, -0.03], [0.02, 0.98, 0.05], [-0.01, 0.03, 1.02]])
_F_SHEAR = np.eye(3) + np.array([[0.0, 0.10, 0.0], [0.0, 0.0, 0.07], [0.04, 0.0, 0.0]])

_PK1_KERNELS: dict = {}


def _run_pk1(model, F):
    k = _PK1_KERNELS.get(id(model))
    if k is None:

        @ti.kernel
        def k():
            P, A = model.eval_pk1(_F_in[None])
            _P_out[None] = P
            _A_out[None] = A

        _PK1_KERNELS[id(model)] = k
    _F_in.from_numpy(np.asarray(F, dtype=float))
    k()
    return _P_out[None].to_numpy(), _A_out[None].to_numpy().reshape(3, 3, 3, 3)


def _fd_tangent_pk1(model, F, h=1e-6):
    F = np.asarray(F, dtype=float)
    A = np.zeros((3, 3, 3, 3))
    for k in range(3):
        for l in range(3):
            Fp, Fm = F.copy(), F.copy()
            Fp[k, l] += h
            Fm[k, l] -= h
            A[:, :, k, l] = (_run_pk1(model, Fp)[0] - _run_pk1(model, Fm)[0]) / (2 * h)
    return A


def test_material_frame_eval_pk1_vs_oracle_and_fd():
    C = _ortho_C_voigt()
    model = ElasticAnisotropic({"C_voigt": C.tolist()})
    P, A = _run_pk1(model, _F_NONSYM)
    P_o, A_o = SymOrientedMaterial("aniso_elastic", {"C_voigt": C}).eval_pk1(_F_NONSYM)
    np.testing.assert_allclose(P, P_o, atol=_TOL)
    np.testing.assert_allclose(A, A_o, atol=_TOL)
    assert np.max(np.abs(A - _fd_tangent_pk1(model, _F_NONSYM))) < _FD_TOL


@pytest.mark.parametrize("F", [_F_NONSYM, _F_SHEAR], ids=["F_nonsym", "F_shear"])
def test_oriented_eval_pk1_vs_oracle_and_fd(F):
    """R baked into the constant stiffness at construction matches the oracle's
    rotate-in/out ``W(R^T F R)`` reference in the global frame."""
    C = _ortho_C_voigt()
    model = ElasticAnisotropic({"C_voigt": C.tolist(), "R": _R_SHEAR.tolist()})
    P, A = _run_pk1(model, F)
    P_o, A_o = SymOrientedMaterial("aniso_elastic", {"C_voigt": C}, R=_R_SHEAR).eval_pk1(F)
    np.testing.assert_allclose(P, P_o, atol=_TOL)
    np.testing.assert_allclose(A, A_o, atol=_TOL)
    assert np.max(np.abs(A - _fd_tangent_pk1(model, F))) < _FD_TOL


def test_pk1_equals_F_times_pk2_stress():
    model = ElasticAnisotropic({"C_voigt": _ortho_C_voigt().tolist()})
    P, _ = _run_pk1(model, _F_NONSYM)
    np.testing.assert_allclose(P, _F_NONSYM @ model.stress(_F_NONSYM), atol=_TOL)


def test_isotropic_C_reduces_to_stvk():
    K, mu = 3.0, 1.2
    i = np.eye(3)
    II = np.einsum("ij,kl->ijkl", i, i)
    I4s = 0.5 * (np.einsum("il,jk->ijkl", i, i) + np.einsum("ik,jl->ijkl", i, i))
    C4 = K * II + 2.0 * mu * (I4s - II / 3.0)
    vidx = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    C6 = np.array([[C4[p, q, r, s] for (r, s) in vidx] for (p, q) in vidx])

    P_a, A_a = _run_pk1(ElasticAnisotropic({"C_voigt": C6.tolist()}), _F_NONSYM)
    P_s, A_s = _run_pk1(StVenantKirchhoff(K=K, mu=mu), _F_NONSYM)
    np.testing.assert_allclose(P_a, P_s, atol=_TOL)
    np.testing.assert_allclose(A_a, A_s, atol=_TOL)
