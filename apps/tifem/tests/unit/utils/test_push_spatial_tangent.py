"""``TLCorotated.push_spatial_c_to_material_C`` against a NumPy Mandel-space reference.

The reference is the symmetrised Mandel push ``C_mat = P^-1 [J T C_M T^T] P`` with
``T[A, a] = E_A : (F^-1 E_a F^-T)``; for non-symmetric F it differs from the bare
index formula, so only symmetric F are compared.
"""

import numpy as np
import pytest


def _isotropic_C9(lam: float, mu: float) -> np.ndarray:
    C9 = np.zeros((9, 9))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for m in range(3):
                    val = lam * (i == j) * (k == m) + mu * (
                        (i == k) * (j == m) + (i == m) * (j == k)
                    )
                    C9[i * 3 + j, k * 3 + m] = val
    return C9


def _mandel_basis() -> np.ndarray:
    """Orthonormal Mandel basis (shear entries 1/sqrt(2), E_a : E_b = delta_ab)."""
    r2 = np.sqrt(2.0)
    EM = np.zeros((6, 3, 3))
    EM[0][0, 0] = 1.0
    EM[1][1, 1] = 1.0
    EM[2][2, 2] = 1.0
    EM[3][0, 1] = EM[3][1, 0] = 1.0 / r2
    EM[4][0, 2] = EM[4][2, 0] = 1.0 / r2
    EM[5][1, 2] = EM[5][2, 1] = 1.0 / r2
    return EM


# C_mandel = P C_voigt P^-1 with P = diag(1, 1, 1, sqrt2, sqrt2, sqrt2).
_P_DIAG = np.array([1.0, 1.0, 1.0, np.sqrt(2.0), np.sqrt(2.0), np.sqrt(2.0)])
_PINV_DIAG = 1.0 / _P_DIAG


def _isotropic_C6(lam: float, mu: float) -> np.ndarray:
    """6x6 tensorial-Voigt isotropic tangent (shear entries 2 mu)."""
    EM = _mandel_basis()
    c = _isotropic_C9(lam, mu).reshape(3, 3, 3, 3)
    C_M = np.einsum("aij,ijkl,bkl->ab", EM, c, EM)
    return _PINV_DIAG[:, None] * C_M * _P_DIAG[None, :]


def _push_reference(C6_spat: np.ndarray, F: np.ndarray) -> np.ndarray:
    EM = _mandel_basis()
    Finv = np.linalg.inv(F)
    J = np.linalg.det(F)
    C_M = _P_DIAG[:, None] * C6_spat * _PINV_DIAG[None, :]
    T = np.zeros((6, 6))
    for A in range(6):
        for a in range(6):
            T[A, a] = np.sum(EM[A] * (Finv @ EM[a] @ Finv.T))
    C_M_mat = J * (T @ C_M @ T.T)
    C_M_mat = 0.5 * (C_M_mat + C_M_mat.T)
    return _PINV_DIAG[:, None] * C_M_mat * _P_DIAG[None, :]


_DF = np.array([[0.1, 0.05, 0.02], [0.03, 0.08, 0.01], [0.01, 0.02, 0.06]])


@pytest.mark.kernel
class TestPushSpatialTangentToMaterial:
    @pytest.fixture(autouse=True)
    def _ti_setup(self, taichi_initialized):
        if taichi_initialized is None:
            pytest.skip("Taichi not available")
        import taichi as ti

        self.ti = ti

        from tifem.Elements.Kinematics import TLCorotated

        self.kin = TLCorotated()
        self.C6_result = ti.Matrix.field(6, 6, dtype=ti.f64, shape=())

        lam, mu = 1e5, 5e4
        C6_np = _isotropic_C6(lam, mu)
        self.C6_isotropic_np = C6_np

        kin_ref = self.kin
        result_field = self.C6_result

        @ti.kernel
        def _run_push(
            C6_in: ti.types.matrix(6, 6, ti.f64),
            F_in: ti.types.matrix(3, 3, ti.f64),
        ):
            out = kin_ref.push_spatial_c_to_material_C(C6_in, F_in)
            for i, j in ti.static(ti.ndrange(6, 6)):
                result_field[None][i, j] = out[i, j]

        self._run_push = _run_push

    def _push_taichi(self, C6_np: np.ndarray, F_np: np.ndarray) -> np.ndarray:
        C6_ti = self.ti.Matrix(C6_np.tolist(), dt=self.ti.f64)
        F_ti = self.ti.Matrix(F_np.tolist(), dt=self.ti.f64)
        self._run_push(C6_ti, F_ti)
        return self.C6_result[None].to_numpy()

    @pytest.mark.parametrize(
        ("F", "rtol"),
        [(np.eye(3), 1e-10), (np.diag([1.2, 1.0, 1.0]), 1e-10), (np.eye(3) + 1e-6 * _DF, 1e-8)],
        ids=["identity", "uniaxial_stretch", "small_deformation"],
    )
    def test_push_matches_reference(self, F, rtol):
        result = self._push_taichi(self.C6_isotropic_np, F)
        ref = _push_reference(self.C6_isotropic_np, F)
        np.testing.assert_allclose(result, ref, rtol=rtol, atol=1e-8)

    def test_push_preserves_symmetry(self):
        F = np.array([[1.2, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
        result = self._push_taichi(self.C6_isotropic_np, F)
        assert np.allclose(result, result.T, atol=1e-12), (
            f"Output not symmetric. Max asymmetry = {np.max(np.abs(result - result.T)):.3e}"
        )

    def test_push_scales_inversely_with_uniform_stretch(self):
        # F = alpha I: C_mat = alpha^3 alpha^-4 c = c / alpha
        result1 = self._push_taichi(self.C6_isotropic_np, np.eye(3))
        result2 = self._push_taichi(self.C6_isotropic_np, 1.2 * np.eye(3))
        np.testing.assert_allclose(result2, result1 / 1.2, rtol=1e-10, atol=1e-8)
