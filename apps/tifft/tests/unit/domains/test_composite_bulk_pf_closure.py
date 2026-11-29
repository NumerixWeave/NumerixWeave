"""Constituent-mixture bulk fracture closure: coefficients, residuals and Jacobians.

Host-only (no Taichi): mixture coefficients, AT1 drive derivatives, interface-key
refusal and the unfloored coupled damage Jacobian against finite differences.
"""

import numpy as np
import pytest
from bulk_pf_closure_fixtures import (
    MATRIX_RAW,
    H_of_d,
    damage_state,
    dH_of_d,
    random_two_phase_closure,
)
from bulk_pf_closure_fixtures import matrix_yarn_profiles as _profiles

from tifft.domains.composite_bulk_pf import (
    INTERFACE_ONLY_KEYS,
    CompositeBulkPFClosure,
    resolve_constituent_bulk_pf_profile,
)


def _closure(f_yarn):
    matrix, yarn = _profiles()
    f = np.zeros((2, 2, 2, 2), dtype=np.float64)
    f[..., 1] = float(f_yarn)
    f[..., 0] = 1.0 - float(f_yarn)
    return CompositeBulkPFClosure((matrix, yarn), f), matrix, yarn


def test_profile_is_at1_with_the_exact_geometric_normalisation():
    matrix, yarn = _profiles()
    for prof in (matrix, yarn):
        assert prof.model == "canonical"
        assert prof.xi == pytest.approx(1.0)
    assert matrix.local_coefficient == pytest.approx(
        matrix.Gc / (matrix.c_alpha * matrix.ell), rel=0, abs=0
    )
    assert yarn.gradient_coefficient == pytest.approx(
        2.0 * yarn.Gc * yarn.ell / yarn.c_alpha, rel=0, abs=0
    )


@pytest.mark.parametrize("f_yarn", [0.0, 1.0])
def test_pure_material_limit_reproduces_the_constituent_exactly(f_yarn):
    closure, matrix, yarn = _closure(f_yarn)
    prof = yarn if f_yarn == 1.0 else matrix
    d = np.full((2, 2, 2), 0.37)
    assert np.allclose(
        closure.gradient_coefficient(), prof.gradient_coefficient, rtol=0.0, atol=0.0
    )
    assert np.allclose(closure.local_residual(d), prof.local_coefficient, rtol=0.0, atol=0.0)
    # Canonical bulk AT1: alpha(d) = d exactly.
    assert np.allclose(
        closure.local_energy_density(d), prof.local_coefficient * 0.37, rtol=1e-15, atol=0.0
    )


def test_mixed_cell_is_the_fraction_weighted_mixture_not_an_averaged_parameter():
    closure, matrix, yarn = _closure(0.3)
    k_b = closure.gradient_coefficient()
    want = 0.7 * matrix.gradient_coefficient + 0.3 * yarn.gradient_coefficient
    # The closure evaluates ``fractions @ k`` through BLAS, which may fuse the
    # two products into an FMA (OpenBLAS on x86-64 does; Accelerate on arm64
    # happened not to), while ``want`` rounds each product separately. For two
    # non-negative terms the two evaluations differ by at most 2 eps of the sum
    # (each is within gamma_2 = 2u of the exact value, u = eps/2).
    assert np.allclose(k_b, want, rtol=2.0 * np.finfo(np.float64).eps, atol=0.0)
    # This is NOT the product of separately averaged Gc and ell.
    gc_avg = 0.7 * matrix.Gc + 0.3 * yarn.Gc
    ell_avg = 0.7 * matrix.ell + 0.3 * yarn.ell
    naive = 2.0 * gc_avg * ell_avg / matrix.c_alpha
    # Here both constituents share ell and c_alpha, so the two agree; the point
    # is that the closure computes the mixture of DENSITIES, and the identity
    # below documents the only configuration in which they coincide.
    assert np.allclose(k_b, naive, rtol=1e-14, atol=0.0)
    assert matrix.ell == yarn.ell and matrix.c_alpha == yarn.c_alpha


def test_local_residual_is_the_derivative_of_the_reported_local_energy():
    closure, _m, _y = _closure(0.4)
    d = np.full((2, 2, 2), 0.42)
    h = 1.0e-6
    fd = (closure.local_energy_density(d + h) - closure.local_energy_density(d - h)) / (2.0 * h)
    assert np.allclose(fd, closure.local_residual(d), rtol=1e-9, atol=0.0)


def test_profile_manifest_carries_exact_rational_quadratic_at1_tuple():
    matrix, yarn = _profiles()
    for profile in (matrix, yarn):
        assert (
            profile.xi,
            profile.m,
            profile.a1,
            profile.a2,
            profile.a3,
            profile.c_alpha,
        ) == pytest.approx((1.0, 2.0, 2.0, -0.5, 0.0, 8.0 / 3.0), abs=0.0)
        assert "degradation_family" not in profile.to_dict()


def test_at1_auto_normalization_sentinel_resolves_to_exact_eight_thirds():
    profile = resolve_constituent_bulk_pf_profile(
        "matrix", 0, {**MATRIX_RAW, "c_alpha": 0.0}, bulk_modulus=2.07e5
    )
    assert profile.c_alpha == pytest.approx(8.0 / 3.0, abs=0.0)


def test_canonical_at1_drive_matches_quadratic_formula_at_endpoints_and_interior():
    closure, _m, _y = _closure(0.5)
    d = np.broadcast_to(
        np.asarray([0.0, 0.25, 0.75, 1.0], dtype=np.float64).reshape(2, 2, 1), (2, 2, 2)
    )
    H = np.full((2, 2, 2, 2), 3.5, dtype=np.float64)
    expected_potential = (1.0 - MATRIX_RAW["kappa"]) * H[..., 0] * (1.0 - d) ** 2
    expected_residual = -2.0 * (1.0 - MATRIX_RAW["kappa"]) * H[..., 0] * (1.0 - d)
    expected_jacobian = np.full_like(d, 2.0 * (1.0 - MATRIX_RAW["kappa"]) * 3.5)
    np.testing.assert_allclose(
        closure.drive_potential(d, H),
        expected_potential,
        rtol=0.0,
        atol=1e-14,
    )
    np.testing.assert_allclose(
        closure.drive_residual(d, H), expected_residual, rtol=0.0, atol=1e-14
    )
    np.testing.assert_allclose(
        closure.drive_jacobian(d, H), expected_jacobian, rtol=0.0, atol=1e-14
    )
    # alpha'' = 0 for AT1, so the whole curvature is the positive drive term.
    np.testing.assert_array_equal(closure.local_jacobian(d), np.zeros_like(d))


def test_canonical_at1_drive_derivative_and_tangent_match_finite_difference():
    closure, _m, _y = _closure(0.5)
    d = np.full((2, 2, 2), 0.37, dtype=np.float64)
    H = np.full((2, 2, 2, 2), 7.5, dtype=np.float64)
    h = 1.0e-6
    fd_residual = (closure.drive_potential(d + h, H) - closure.drive_potential(d - h, H)) / (
        2.0 * h
    )
    fd_jacobian = (closure.drive_residual(d + h, H) - closure.drive_residual(d - h, H)) / (2.0 * h)
    np.testing.assert_allclose(fd_residual, closure.drive_residual(d, H), rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(fd_jacobian, closure.drive_jacobian(d, H), rtol=1e-9, atol=1e-11)


def test_canonical_bulk_rejects_a_nonquadratic_rational_tuple():
    raw = dict(MATRIX_RAW, a1=1.0)
    with pytest.raises(ValueError, match="quadratic degradation"):
        resolve_constituent_bulk_pf_profile("matrix", 0, raw, bulk_modulus=2.07e5)


@pytest.mark.parametrize("key", list(INTERFACE_ONLY_KEYS))
def test_interface_keys_are_refused_by_the_bulk_profile(key):
    raw = dict(MATRIX_RAW)
    raw[key] = 1.0
    with pytest.raises(ValueError, match="interface"):
        resolve_constituent_bulk_pf_profile("matrix", 0, raw, bulk_modulus=2.07e5)


def test_fractions_must_partition_every_voxel():
    matrix, yarn = _profiles()
    f = np.zeros((2, 2, 2, 2), dtype=np.float64)
    f[..., 0] = 0.4
    f[..., 1] = 0.4  # sums to 0.8, not 1
    with pytest.raises(ValueError, match="partition"):
        CompositeBulkPFClosure((matrix, yarn), f)


def test_residual_scale_is_built_from_bulk_parameters_only():
    closure, matrix, yarn = _closure(0.5)
    assert closure.residual_scale() == pytest.approx(
        max(matrix.local_coefficient, yarn.local_coefficient), rel=0.0, abs=0.0
    )


def test_constituent_drive_reads_each_constituents_own_recovered_strain():
    closure, matrix, yarn = _closure(0.5)
    eps = np.zeros((2, 2, 2, 2, 6), dtype=np.float64)
    eps[..., 0, 0] = 1.0e-3  # matrix: tr = 1e-3
    eps[..., 1, 0] = -1.0e-3  # yarn: tr = -1e-3, compressive -> no drive
    H = closure.constituent_drive_energy(eps)
    assert np.allclose(H[..., 0], 0.5 * matrix.bulk_modulus * 1.0e-6, rtol=1e-14, atol=0.0)
    assert np.allclose(H[..., 1], 0.0, rtol=0.0, atol=0.0)
    assert yarn.bulk_modulus > 0.0


class TestDriveFeedback:
    """``omega' dH/dd``: the term the frozen-H Jacobian cannot see, including its sign."""

    def test_zero_feedback_reproduces_the_frozen_jacobian_exactly(self):
        """ "frozen" must be a special case of "reduced", not a parallel path."""
        closure, _m, _y = _closure(0.5)
        d = np.full((2, 2, 2), 0.41)
        H = np.full((2, 2, 2, 2), 6.25)
        dH = np.zeros_like(H)
        np.testing.assert_array_equal(
            closure.drive_jacobian_reduced(d, H, dH), closure.drive_jacobian(d, H)
        )

    def test_the_total_derivative_matches_a_finite_difference_of_the_residual(self):
        """The chain rule, verified end to end on a drive that depends on d."""
        closure, _m, _y = _closure(0.5)
        d0 = np.full((2, 2, 2), 0.37)
        base = np.stack(
            [np.full((2, 2, 2), 7.5), np.full((2, 2, 2), 4.25)],
            axis=-1,
        )
        slope = np.stack(
            [np.full((2, 2, 2), 3.0), np.full((2, 2, 2), -1.75)],
            axis=-1,
        )

        def drive(d):
            return base + slope * np.asarray(d)[..., None]

        h = 1.0e-6
        fd = (
            closure.drive_residual(d0 + h, drive(d0 + h))
            - closure.drive_residual(d0 - h, drive(d0 - h))
        ) / (2.0 * h)
        total = closure.drive_jacobian_reduced(d0, drive(d0), slope)
        np.testing.assert_allclose(fd, total, rtol=1e-8, atol=1e-10)

    def test_the_frozen_jacobian_alone_does_NOT_match_that_finite_difference(self):
        """Otherwise the test above would pass with the term still missing."""
        closure, _m, _y = _closure(0.5)
        d0 = np.full((2, 2, 2), 0.37)
        base = np.full((2, 2, 2, 2), 7.5)
        slope = np.full((2, 2, 2, 2), 3.0)

        def drive(d):
            return base + slope * np.asarray(d)[..., None]

        h = 1.0e-6
        fd = (
            closure.drive_residual(d0 + h, drive(d0 + h))
            - closure.drive_residual(d0 - h, drive(d0 - h))
        ) / (2.0 * h)
        frozen = closure.drive_jacobian(d0, drive(d0))
        assert not np.allclose(fd, frozen, rtol=1e-3, atol=1e-6)

    def test_a_drive_that_grows_with_damage_softens_the_tangent(self):
        """omega' < 0 for this profile, so dH/dd > 0 must SUBTRACT curvature."""
        closure, _m, _y = _closure(0.5)
        d = np.full((2, 2, 2), 0.3)
        H = np.full((2, 2, 2, 2), 5.0)
        dH = np.full((2, 2, 2, 2), 2.0)
        feedback = closure.drive_feedback(d, dH)
        assert np.all(feedback < 0.0)
        assert np.all(closure.drive_jacobian_reduced(d, H, dH) < closure.drive_jacobian(d, H))

    def test_the_feedback_is_linear_in_the_supplied_derivative(self):
        closure, _m, _y = _closure(0.5)
        d = np.full((2, 2, 2), 0.3)
        dH = np.full((2, 2, 2, 2), 2.0)
        np.testing.assert_allclose(
            closure.drive_feedback(d, 3.0 * dH), 3.0 * closure.drive_feedback(d, dH), rtol=1e-14
        )

    def test_a_pure_voxel_contributes_nothing_when_its_row_is_zero(self):
        """Pure voxels have no LOCAL dH/dd; their drive moves only globally."""
        closure, _m, _y = _closure(0.5)
        d = np.full((2, 2, 2), 0.3)
        dH = np.zeros((2, 2, 2, 2))
        dH[0, 0, 0, :] = 2.0
        feedback = closure.drive_feedback(d, dH)
        assert feedback[0, 0, 0] != 0.0
        assert np.count_nonzero(feedback) == 1

    def test_a_mis_shaped_derivative_is_rejected_like_a_mis_shaped_drive(self):
        closure, _m, _y = _closure(0.5)
        d = np.full((2, 2, 2), 0.3)
        with pytest.raises(ValueError, match="per-constituent drive"):
            closure.drive_feedback(d, np.zeros((2, 2, 2, 3)))


class TestCoupledDamageJacobian:
    """``D = dR_d/dd`` at fixed mechanics: total derivative, and unfloored."""

    DIMS = (4, 4, 2)

    def test_matches_central_differences_of_the_residual_at_second_order(self):
        closure = random_two_phase_closure(self.DIMS)
        d, base, _ = damage_state(self.DIMS)
        analytic = closure.coupled_damage_jacobian(d, H_of_d(d, base), dH_of_d(d, base))

        def residual(dd):
            return closure.local_residual(dd) + closure.drive_residual(dd, H_of_d(dd, base))

        errors = []
        for h in (1.0e-3, 1.0e-4, 1.0e-5):
            fd = (residual(d + h) - residual(d - h)) / (2.0 * h)
            errors.append(float(np.max(np.abs(analytic - fd))) / float(np.max(np.abs(fd))))

        assert np.max(np.abs(analytic)) > 1.0e-6, "fixture is degenerate"
        # A wrong derivative plateaus instead of falling ~100x per decade of h;
        # the last rung sits on the roundoff floor.
        assert errors[0] < 1.0e-5, errors
        assert errors[1] < errors[0] / 10.0, errors
        assert errors[2] < 1.0e-8, errors

    def test_an_absent_dH_raises_rather_than_degrading_to_the_frozen_block(self):
        closure = random_two_phase_closure(self.DIMS)
        d, base, _ = damage_state(self.DIMS)
        with pytest.raises(ValueError, match="requires an explicit dH"):
            closure.coupled_damage_jacobian(d, H_of_d(d, base), None)

    def test_a_negative_diagonal_is_not_floored(self):
        closure = random_two_phase_closure(self.DIMS)
        d, base, _ = damage_state(self.DIMS)
        H = H_of_d(d, base)
        # Large positive dH/dd with omega' < 0: the post-peak sign the Schur
        # complement exists to see.
        diag = closure.coupled_damage_jacobian(d, H, 4.0e3 * np.ones_like(H))
        assert np.all(diag < 0.0), diag.max()
        assert np.all(closure.local_jacobian(d) + closure.drive_jacobian(d, H) > 0.0)
