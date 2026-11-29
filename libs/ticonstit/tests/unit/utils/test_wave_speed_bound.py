"""Acoustic tensor and the rigorous upper bound on the largest elastic wave speed."""

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from ticonstit.utils.elastic_tensor import (
    acoustic_tensor,
    isotropic_C4_from_Ev,
    mandel_to_tensor4,
    max_acoustic_modulus_bound,
    max_wave_speed_bound,
    orthotropic_C4_from_engineering_constants,
    voigt_pattern1_to_tensor4,
)

#: CFRP ply of the layered-orientation demo (Pattern-1 Voigt, Pa).
_CFRP = np.array(
    [
        [143.5e9, 4.0e9, 4.0e9, 0.0, 0.0, 0.0],
        [4.0e9, 11.4e9, 4.6e9, 0.0, 0.0, 0.0],
        [4.0e9, 4.6e9, 11.4e9, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 3.0e9, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 4.5e9, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 4.5e9],
    ]
)
#: Orthotropic cards of the oriented-elastic manager tests.
_TEST_CARDS = (
    1e5 * np.diag([3.0, 1.8, 2.4, 0.7, 0.5, 0.9]),
    1e5 * np.diag([6.2, 3.1, 4.5, 1.3, 1.7, 1.1]),
)
#: Measured worst ratio of bound to true maximum stays below this (the proven limit is 3).
_TIGHTNESS = 1.8


def _cubic(c11, c12, c44):
    C = np.zeros((6, 6))
    C[:3, :3] = c12
    np.fill_diagonal(C[:3, :3], c11)
    C[3:, 3:] = np.diag([c44] * 3)
    return voigt_pattern1_to_tensor4(C)


def _rotate(C4, R):
    return np.einsum("ia,jb,kc,ld,abcd->ijkl", R, R, R, R, C4)


def _true_max(C4):
    """Brute-force ``max_n lambda_max(Gamma(n))``: dense sphere sampling, then local refinement."""
    count = 40000
    index = np.arange(count) + 0.5
    polar = np.arccos(1.0 - 2.0 * index / count)
    azimuth = np.pi * (1.0 + 5.0**0.5) * index
    directions = np.column_stack(
        (np.cos(azimuth) * np.sin(polar), np.sin(azimuth) * np.sin(polar), np.cos(polar))
    )
    gamma = np.einsum("ijkl,nj,nl->nik", C4, directions, directions)
    largest = np.linalg.eigvalsh(gamma)[:, -1]
    best = int(np.argmax(largest))

    def negative(n):
        return -np.linalg.eigvalsh(acoustic_tensor(C4, n))[-1]

    refined = minimize(
        negative,
        directions[best],
        method="Nelder-Mead",
        options={"xatol": 1e-12, "fatol": 1e-16 * largest[best], "maxiter": 5000},
    )
    return max(float(largest[best]), -float(refined.fun))


def _speeds(C4, rho, n):
    return np.sqrt(np.linalg.eigvalsh(acoustic_tensor(C4, n)) / rho)


def test_cubic_speeds_along_symmetry_axes():
    c11, c12, c44, rho = 168.4e9, 121.4e9, 75.4e9, 8960.0
    C4 = _cubic(c11, c12, c44)
    expected = {
        (1, 0, 0): [c44, c44, c11],
        (1, 1, 0): sorted([(c11 - c12) / 2, c44, (c11 + c12 + 2 * c44) / 2]),
        (1, 1, 1): sorted([(c11 - c12 + c44) / 3] * 2 + [(c11 + 2 * c12 + 4 * c44) / 3]),
    }
    for direction, moduli in expected.items():
        np.testing.assert_allclose(
            _speeds(C4, rho, np.array(direction, float)),
            np.sqrt(np.array(moduli) / rho),
            rtol=1e-12,
        )
    # Copper: the [111] longitudinal wave is the fastest.
    fastest = np.sqrt((c11 + 2 * c12 + 4 * c44) / 3 / rho)
    assert max_wave_speed_bound(C4, rho) >= fastest * (1 - 1e-12)
    assert np.sqrt(_true_max(C4) / rho) == pytest.approx(fastest, rel=1e-9)


def test_orthotropic_speeds_along_material_axes():
    E1, E2, E3, nu12, nu13, nu23, G12, G13, G23 = (
        140e9,
        10e9,
        9e9,
        0.3,
        0.28,
        0.4,
        5e9,
        4.6e9,
        3.2e9,
    )
    C4 = orthotropic_C4_from_engineering_constants(E1, E2, E3, nu12, nu13, nu23, G12, G13, G23)
    rho = 1580.0
    # Along axis i: longitudinal C_iiii, transverse C_ijij for the two other axes j.
    for axis, (other_a, other_b) in enumerate(((1, 2), (0, 2), (0, 1))):
        n = np.eye(3)[axis]
        moduli = [
            C4[axis, axis, axis, axis],
            C4[axis, other_a, axis, other_a],
            C4[axis, other_b, axis, other_b],
        ]
        np.testing.assert_allclose(_speeds(C4, rho, n), np.sqrt(np.sort(moduli) / rho), rtol=1e-12)
    shear = {(0, 1): G12, (0, 2): G13, (1, 2): G23}
    for (i, j), modulus in shear.items():
        assert C4[i, j, i, j] == pytest.approx(modulus, rel=1e-12)


def _cases():
    rng = np.random.default_rng(20261113)
    cases = []
    for _ in range(12):
        A = rng.standard_normal((6, 6))
        cases.append(("random", mandel_to_tensor4(A @ A.T + 0.05 * np.eye(6))))
    cases.append(("cfrp", voigt_pattern1_to_tensor4(_CFRP)))
    cases.extend(("card", voigt_pattern1_to_tensor4(card)) for card in _TEST_CARDS)
    cases.append(("cubic", _cubic(168.4e9, 121.4e9, 75.4e9)))
    for nu in (0.0, 0.3, 0.49):
        cases.append((f"isotropic_{nu}", isotropic_C4_from_Ev(200e9, nu)))
    return cases


def test_bound_is_never_below_the_true_maximum_and_is_tight():
    ratios = {}
    for index, (name, C4) in enumerate(_cases()):
        true = _true_max(C4)
        bound = max_acoustic_modulus_bound(C4)
        assert bound >= true * (1.0 - 1e-10), (name, bound, true)
        ratios[f"{name}_{index}"] = bound / true
    assert max(ratios.values()) < _TIGHTNESS, ratios
    # Proven limit; isotropic nu = 0.3 is bounded by (lambda + 4 mu) / (lambda + 2 mu).
    assert all(ratio <= 3.0 for ratio in ratios.values())
    assert ratios["isotropic_0.3_17"] == pytest.approx(11.0 / 7.0, rel=1e-6)
    assert ratios["cfrp_12"] < 1.01


def test_bound_is_invariant_under_material_rotation():
    rotations = Rotation.random(6, random_state=7).as_matrix()
    for _, C4 in _cases():
        reference = max_acoustic_modulus_bound(C4)
        for R in rotations:
            rotated = _rotate(C4, R)
            assert max_acoustic_modulus_bound(rotated) == pytest.approx(reference, rel=1e-12)
            # The true maximum rotates with the material, so it stays under the same bound.
            assert _true_max(rotated) <= reference * (1.0 + 1e-10)


def test_wave_speed_bound_scales_with_density():
    C4 = voigt_pattern1_to_tensor4(_CFRP)
    assert max_wave_speed_bound(C4, 1600.0) == pytest.approx(
        np.sqrt(max_acoustic_modulus_bound(C4) / 1600.0), rel=1e-15
    )
    for rho in (0.0, -1.0, np.nan):
        with pytest.raises(ValueError, match="rho must be finite and positive"):
            max_wave_speed_bound(C4, rho)


def test_bound_rejects_asymmetric_or_indefinite_stiffness():
    C4 = voigt_pattern1_to_tensor4(_CFRP)
    asymmetric = C4.copy()
    asymmetric[0, 0, 1, 1] *= 1.01
    with pytest.raises(ValueError, match="major symmetry"):
        max_acoustic_modulus_bound(asymmetric)
    indefinite = mandel_to_tensor4(np.diag([1.0, 1.0, 1.0, 1.0, 1.0, -0.5]))
    with pytest.raises(ValueError, match="not positive semidefinite"):
        max_acoustic_modulus_bound(indefinite)
