"""Voigt conversions and rank-4 tensor helpers in ``tifem.utils.math_utils``, and the
package conventions they implement (``tifem.VOIGT_ORDER``, ``tifem.IS_ENG_CONVENTION``).

Voigt order is [xx, yy, zz, xy, xz, yz]; ``mult_voigt`` counts shear terms twice.
"""

import numpy as np
import taichi as ti

import tifem
from tifem.utils.math_utils import (
    R4,
    R4_contract_R2,
    R4_innerT,
    R4_rotate,
    from_voigt,
    mult_mat_Voigt,
    mult_voigt,
    mult_voigt_4,
    swap_indices,
    to_voigt,
)


def test_is_eng_convention_is_tensorial_and_matches_ticonstit():
    conv = tifem.IS_ENG_CONVENTION
    assert conv["project_standard"] == "tensorial"
    assert conv["ticonstit"]["tensorial"] == conv["ticonstit"]["default"] == 2
    assert conv["tifem_element"]["tensorial"] == conv["tifem_element"]["default"] == 0.5
    assert conv["tifem_element"]["engineering"] == 1.0


_SYM = [[1.0, 2.0, 3.0], [2.0, 4.0, 5.0], [3.0, 5.0, 6.0]]
_I6 = np.eye(6).tolist()


@ti.data_oriented
class TestVoigtConversions:
    @ti.kernel
    def _to_voigt_kernel(self, mat: ti.types.matrix(3, 3, ti.f64)) -> ti.types.vector(6, ti.f64):
        return to_voigt(mat)

    @ti.kernel
    def _from_voigt_kernel(self, vec: ti.types.vector(6, ti.f64)) -> ti.types.matrix(3, 3, ti.f64):
        return from_voigt(vec)

    @ti.kernel
    def _from_voigt_combined(
        self, v1: ti.types.vector(6, ti.f64), v2: ti.types.vector(6, ti.f64), alpha: ti.f64
    ) -> ti.types.matrix(3, 3, ti.f64):
        return from_voigt(v1 * alpha + v2)

    def test_voigt_order_constant_labels_to_voigt_slots(self):
        assert tifem.VOIGT_ORDER == ("xx", "yy", "zz", "xy", "xz", "yz")
        mat = np.array([[11.0, 12.0, 13.0], [12.0, 22.0, 23.0], [13.0, 23.0, 33.0]])
        voigt = self._to_voigt_kernel(ti.Matrix(mat.tolist(), ti.f64)).to_numpy()
        index = {"x": 0, "y": 1, "z": 2}
        for slot, label in enumerate(tifem.VOIGT_ORDER):
            assert voigt[slot] == mat[index[label[0]], index[label[1]]]

    def test_to_voigt_identity(self):
        voigt = self._to_voigt_kernel(ti.Matrix(np.eye(3).tolist(), ti.f64))
        np.testing.assert_allclose(voigt.to_numpy(), [1.0, 1.0, 1.0, 0.0, 0.0, 0.0], atol=1e-12)

    def test_from_voigt_general(self):
        mat = self._from_voigt_kernel(ti.Vector([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], ti.f64))
        expected = np.array([[1.0, 4.0, 5.0], [4.0, 2.0, 6.0], [5.0, 6.0, 3.0]])
        np.testing.assert_allclose(mat.to_numpy(), expected, atol=1e-12)

    def test_round_trip_symmetric(self):
        original = ti.Matrix(_SYM, ti.f64)
        recovered = self._from_voigt_kernel(self._to_voigt_kernel(original))
        np.testing.assert_allclose(recovered.to_numpy(), original.to_numpy(), atol=1e-12)

    def test_round_trip_nonsymmetric_keeps_upper_triangle(self):
        A = [[1.0, 2.0, 3.0], [7.0, 4.0, 5.0], [8.0, 9.0, 6.0]]
        recovered = self._from_voigt_kernel(self._to_voigt_kernel(ti.Matrix(A, ti.f64)))
        np.testing.assert_allclose(recovered.to_numpy(), np.array(_SYM), atol=1e-12)

    def test_from_voigt_is_linear(self):
        v1 = ti.Vector([1.0, 2.0, 3.0, 0.0, 0.0, 0.0], ti.f64)
        v2 = ti.Vector([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], ti.f64)
        c = v1.to_numpy() * 2.5 + v2.to_numpy()
        expected = np.array([[c[0], c[3], c[4]], [c[3], c[1], c[5]], [c[4], c[5], c[2]]])
        result = self._from_voigt_combined(v1, v2, 2.5)
        np.testing.assert_allclose(result.to_numpy(), expected, atol=1e-12)


@ti.data_oriented
class TestVoigtMultiplication:
    @ti.kernel
    def _mult_voigt_kernel(
        self, A: ti.types.vector(6, ti.f64), B: ti.types.vector(6, ti.f64)
    ) -> ti.f64:
        return mult_voigt(A, B)

    @ti.kernel
    def _mult_mat_voigt_kernel(
        self, mat: ti.types.matrix(3, 3, ti.f64), vec: ti.types.vector(6, ti.f64)
    ) -> ti.types.matrix(3, 3, ti.f64):
        return mult_mat_Voigt(mat, vec)

    @ti.kernel
    def _mult_voigt_4_kernel(
        self, A: ti.types.matrix(6, 6, ti.f64), B: ti.types.vector(6, ti.f64)
    ) -> ti.types.vector(6, ti.f64):
        return mult_voigt_4(A, B)

    def test_mult_voigt_orthogonal(self):
        A = ti.Vector([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], ti.f64)
        B = ti.Vector([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], ti.f64)
        assert abs(self._mult_voigt_kernel(A, B)) < 1e-12

    def test_mult_voigt_counts_shear_twice(self):
        A = ti.Vector([1.0, 2.0, 3.0, 1.0, 1.0, 1.0], ti.f64)
        B = ti.Vector([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], ti.f64)
        # full dot 9 + shear dot 3
        assert abs(self._mult_voigt_kernel(A, B) - 12.0) < 1e-12

    def test_mult_mat_voigt_identity(self):
        mat = ti.Matrix(np.eye(3).tolist(), ti.f64)
        vec = ti.Vector([1.0, 2.0, 3.0, 0.0, 0.0, 0.0], ti.f64)
        result = self._mult_mat_voigt_kernel(mat, vec)
        np.testing.assert_allclose(result.to_numpy(), np.diag([1.0, 2.0, 3.0]), atol=1e-12)

    def test_mult_voigt_4_identity_doubles_shear(self):
        B = ti.Vector([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], ti.f64)
        result = self._mult_voigt_4_kernel(ti.Matrix(_I6, ti.f64), B)
        np.testing.assert_allclose(result.to_numpy(), [1.0, 2.0, 3.0, 8.0, 10.0, 12.0], atol=1e-10)


@ti.data_oriented
class TestSwapIndices:
    @ti.kernel
    def _swap_indices_kernel(
        self, A: ti.types.vector(6, ti.f64), B: ti.types.vector(6, ti.f64)
    ) -> ti.types.vector(6, ti.f64):
        return swap_indices(A, B)

    def test_swap_indices_identity_transform(self):
        A = ti.Vector([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], ti.f64)
        B = ti.Vector([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], ti.f64)
        result = self._swap_indices_kernel(A, B)
        np.testing.assert_allclose(result.to_numpy(), A.to_numpy(), atol=1e-10)

    def test_swap_indices_result_symmetric(self):
        A = ti.Vector([1.0, 2.0, 3.0, 0.0, 0.0, 0.0], ti.f64)
        B = ti.Vector([2.0, 2.0, 2.0, 1.0, 1.0, 1.0], ti.f64)
        r = self._swap_indices_kernel(A, B).to_numpy()
        mat = np.array([[r[0], r[3], r[4]], [r[3], r[1], r[5]], [r[4], r[5], r[2]]])
        np.testing.assert_allclose(mat, mat.T, atol=1e-10)


@ti.data_oriented
class TestRank4Operations:
    @ti.kernel
    def _R4_contract_R2_kernel(
        self, C: ti.types.vector(81, ti.f64), a: ti.types.matrix(3, 3, ti.f64)
    ) -> ti.types.matrix(3, 3, ti.f64):
        return R4_contract_R2(C, a)

    @ti.kernel
    def _R4_rotate_kernel(
        self, C: ti.types.vector(81, ti.f64), R: ti.types.matrix(3, 3, ti.f64)
    ) -> ti.types.vector(81, ti.f64):
        return R4_rotate(C, R)

    @ti.kernel
    def _R4_innerT_isotropic(self, lam: ti.f64) -> ti.types.matrix(3, 3, ti.f64):
        C = R4(0.0)
        for i in ti.static(range(3)):
            for k in ti.static(range(3)):
                C[i * 27 + i * 9 + k * 3 + k] = lam
        return R4_innerT(C, ti.Matrix.identity(ti.f64, 3))

    def test_R4_contract_R2_identity_tensor(self):
        C = np.zeros(81)
        for i in range(3):
            for j in range(3):
                C[i * 27 + j * 9 + i * 3 + j] = 1.0
        a = ti.Matrix([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]], ti.f64)
        result = self._R4_contract_R2_kernel(ti.Vector(C.tolist(), ti.f64), a)
        np.testing.assert_allclose(result.to_numpy(), a.to_numpy(), atol=1e-10)

    def test_R4_rotate_identity_rotation(self):
        C = ti.Vector([float(i) for i in range(81)], ti.f64)
        result = self._R4_rotate_kernel(C, ti.Matrix(np.eye(3).tolist(), ti.f64))
        np.testing.assert_allclose(result.to_numpy(), C.to_numpy(), atol=1e-10)

    def test_R4_innerT_contracts_first_pair(self):
        # C = lam delta_ij delta_kl, a = I  ->  C_ijkl a_ij = 3 lam delta_kl
        result = self._R4_innerT_isotropic(2.0).to_numpy()
        np.testing.assert_allclose(result, 6.0 * np.eye(3), atol=1e-10)
