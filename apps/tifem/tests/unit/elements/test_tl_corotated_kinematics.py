"""TLCorotated kinematics helpers: sym/skew split, tensorial Voigt, double contraction,
Hughes-Winget rotation, Cauchy-to-PK2 push and the Mandel rotation matrix."""

import math

import taichi as ti
import taichi.math as tm

from tifem.Elements.Kinematics import TLCorotated


class TestTLCorotated:
    def test_sym_plus_skew_recovers_tensor(self):
        kin = TLCorotated()

        @ti.kernel
        def test_decomposition() -> ti.f64:
            A = ti.Matrix([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])

            sym_A = kin.sym(A)
            skew_A = kin.skew(A)

            # Test A = sym(A) + skew(A)
            diff_sum = 0.0
            for i, j in ti.static(ti.ndrange(3, 3)):
                diff_sum += (A[i, j] - (sym_A[i, j] + skew_A[i, j])) ** 2

            # Test sym(A) is symmetric
            diff_sym = 0.0
            for i, j in ti.static(ti.ndrange(3, 3)):
                diff_sym += (sym_A[i, j] - sym_A[j, i]) ** 2

            # Test skew(A) is anti-symmetric
            diff_skew = 0.0
            for i, j in ti.static(ti.ndrange(3, 3)):
                diff_skew += (skew_A[i, j] + skew_A[j, i]) ** 2

            return diff_sum + diff_sym + diff_skew

        result = test_decomposition()
        assert result < 1e-20, f"Decomposition error: {result}"

    def test_voigt_tensorial_roundtrip(self):
        kin = TLCorotated()

        @ti.kernel
        def test_roundtrip() -> ti.f64:
            # Symmetric matrix
            A = ti.Matrix([[1.0, 0.5, 0.3], [0.5, 2.0, 0.4], [0.3, 0.4, 3.0]])

            voigt = kin.to_voigt_tensorial_2nd(A)
            A_back = kin.from_voigt_tensorial_2nd(voigt)

            diff = 0.0
            for i, j in ti.static(ti.ndrange(3, 3)):
                diff += (A[i, j] - A_back[i, j]) ** 2
            return diff

        result = test_roundtrip()
        assert result < 1e-20, f"Voigt roundtrip error: {result}"

    def test_double_contraction(self):
        kin = TLCorotated()

        @ti.kernel
        def test_contraction() -> ti.f64:
            A = ti.Matrix([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]])

            B = ti.Matrix([[9.0, 8.0, 7.0], [6.0, 5.0, 4.0], [3.0, 2.0, 1.0]])

            # Compute A:B using function
            result = kin.double_contract(A, B)

            # Compute expected
            expected = 0.0
            for i, j in ti.static(ti.ndrange(3, 3)):
                expected += A[i, j] * B[i, j]

            return (result - expected) ** 2

        result = test_contraction()
        assert result < 1e-20, f"Double contraction error: {result}"

    def test_hughes_winget_increment_is_proper_rotation(self):
        kin = TLCorotated()

        @ti.kernel
        def test_hw_orthogonal(omega: ti.f64, dt: ti.f64) -> ti.f64:
            # Velocity gradient with rotation about z-axis
            L = ti.Matrix([[0.0, -omega, 0.0], [omega, 0.0, 0.0], [0.0, 0.0, 0.0]])

            dR = kin.hw_deltaR_from_L(L, dt)

            # Check orthogonality: dR @ dR^T = I
            RRt = dR @ dR.transpose()

            diff = 0.0
            for i in ti.static(range(3)):
                for j in ti.static(range(3)):
                    expected = 1.0 if i == j else 0.0
                    diff += (RRt[i, j] - expected) ** 2

            # Check determinant = 1
            det_diff = (dR.determinant() - 1.0) ** 2

            return diff + det_diff

        # Test with various rotation rates and time steps
        for omega in [0.1, 1.0, 10.0]:
            for dt in [0.001, 0.01, 0.1]:
                result = test_hw_orthogonal(omega, dt)
                assert result < 1e-10, (
                    f"HW orthogonality error: {result} for omega={omega}, dt={dt}"
                )

    def test_spatial_to_pk2_uniaxial(self):
        kin = TLCorotated()

        @ti.kernel
        def test_pk2(stretch: ti.f64) -> ti.f64:
            # Uniaxial stretch
            F = ti.Matrix([[stretch, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])

            sigma = ti.Matrix([[100.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

            S = kin.spatial_to_PK2(sigma, F)

            # Expected: S_11 = sigma_11 / stretch
            expected_S11 = 100.0 / stretch

            return (S[0, 0] - expected_S11) ** 2

        for stretch in [0.5, 1.0, 1.5, 2.0]:
            result = test_pk2(stretch)
            assert result < 1e-10, f"PK2 error: {result} for stretch={stretch}"

    def test_mandel_rotation_matrix_is_orthogonal(self):
        kin = TLCorotated()

        @ti.kernel
        def test_T_orthogonal(theta: ti.f64) -> ti.f64:
            # Rotation around z-axis
            Q = ti.Matrix(
                [
                    [tm.cos(theta), -tm.sin(theta), 0.0],
                    [tm.sin(theta), tm.cos(theta), 0.0],
                    [0.0, 0.0, 1.0],
                ]
            )

            T = kin.T_from_Q_mandel(Q)

            # Check T @ T^T = I
            TTt = T @ T.transpose()

            diff = 0.0
            for i in ti.static(range(6)):
                for j in ti.static(range(6)):
                    expected = 1.0 if i == j else 0.0
                    diff += (TTt[i, j] - expected) ** 2

            return diff

        for theta in [0.0, math.pi / 6, math.pi / 4, math.pi / 3, math.pi / 2]:
            result = test_T_orthogonal(theta)
            assert result < 1e-10, f"T orthogonality error: {result} for theta={theta}"
