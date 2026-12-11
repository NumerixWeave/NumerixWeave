"""Linear composite-boxel condensation: independent references and constitutive invariants.

The Milton mixing formula and the Backus average (``_helpers``) are test-only
oracles; production uses the parameter-free 3×3 condensation.
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers.energy_oracles import strain_energy

from ticonstit.CompositeBoxel import (
    CompositeBoxelMixtureDescriptor,
    CompositeBoxelPairDescriptor,
    _solve_K,
    linear_composite_boxel,
    linear_voigt_mixture,
    recover_linear_pair_fields,
)
from ticonstit.utils.elastic_tensor import (
    contract_C4,
    isotropic_C4,
    lame_from_Ev,
    tensor4_to_voigt_pattern1,
    tensor4_to_voigt_pattern2,
    validate_minor_major_symmetry,
    validate_spd_mandel,
)

from ._helpers import (
    ATOL,
    RTOL,
    backus_isotropic_normal_z,
    comparison_lambda,
    dilute_operator_B,
    isotropic_pair,
    laminate_projector_mandel,
    milton_laminate_C4,
    random_aniso_c4,
    random_sym33,
    unit,
)

_NEAR_ONE = 1.0 - 1e-8
_NEAR_ZERO = 1e-8


# ---------------------------------------------------------------------------
# Independent references
# ---------------------------------------------------------------------------


def test_milton_projector_is_rank3_orthogonal():
    n = unit([1.0, 2.0, -1.0])
    projector = laminate_projector_mandel(n)
    np.testing.assert_allclose(projector, projector.T, atol=ATOL)
    np.testing.assert_allclose(projector @ projector, projector, rtol=RTOL, atol=ATOL)
    assert int(np.linalg.matrix_rank(projector, tol=1e-10)) == 3


@pytest.mark.parametrize(
    "c_plus, normal",
    [
        (0.25, np.array([1.0, 0.0, 0.0])),
        (0.18, unit([0.2, -0.5, 0.8])),
    ],
)
def test_milton_oracle_isotropic_pairs(c_plus, normal):
    C_plus, C_minus = isotropic_pair()
    result = linear_composite_boxel(C_plus, C_minus, c_plus, normal)
    lam = comparison_lambda(C_plus, C_minus)
    ref = milton_laminate_C4(C_plus, C_minus, c_plus, unit(normal), lam)
    np.testing.assert_allclose(result.C_eff_tensor, ref, rtol=1e-9, atol=1e-10)


def test_milton_oracle_anisotropic_pair(rng):
    C_plus = random_aniso_c4(rng, scale=1.0)
    C_minus = random_aniso_c4(rng, scale=0.35)
    n = unit(rng.normal(size=3))
    result = linear_composite_boxel(C_plus, C_minus, 0.42, n)
    ref = milton_laminate_C4(C_plus, C_minus, 0.42, n, comparison_lambda(C_plus, C_minus))
    np.testing.assert_allclose(result.C_eff_tensor, ref, rtol=1e-8, atol=1e-9)


def test_backus_isotropic_layers_normal_z():
    lam_p, mu_p = lame_from_Ev(210.0, 0.30)
    lam_m, mu_m = lame_from_Ev(70.0, 0.22)
    c_plus = 0.35
    result = linear_composite_boxel(
        isotropic_C4(lam_p, mu_p), isotropic_C4(lam_m, mu_m), c_plus, [0.0, 0.0, 1.0]
    )
    ref = backus_isotropic_normal_z(lam_p, mu_p, lam_m, mu_m, c_plus)
    np.testing.assert_allclose(result.C_eff_tensor, ref, rtol=RTOL, atol=ATOL)


def test_pattern2_matches_projection_of_tensor():
    C_plus, C_minus = isotropic_pair()
    result = linear_composite_boxel(C_plus, C_minus, 0.4, [1.0, 0.0, 0.0])
    np.testing.assert_allclose(
        result.C_eff_pattern2,
        tensor4_to_voigt_pattern2(result.C_eff_tensor),
        rtol=RTOL,
        atol=ATOL,
    )
    p1 = tensor4_to_voigt_pattern1(result.C_eff_tensor)
    np.testing.assert_allclose(p1, p1.T, atol=ATOL)


def test_descriptors_are_frozen_types_only():
    pair = CompositeBoxelPairDescriptor(phase_plus_id=0, phase_minus_id=1)
    mix = CompositeBoxelMixtureDescriptor(phase_ids=(0, 1, 2, 3))
    assert pair.constitutive_family == "composite_boxel_linear"
    assert mix.constitutive_family == "composite_boxel_linear_voigt"
    with pytest.raises(AttributeError):
        pair.phase_plus_id = 2  # type: ignore[misc]


def test_voigt_mixture_fallback_is_volume_average():
    stiffnesses = tuple(
        isotropic_C4(*lame_from_Ev(E, nu))
        for E, nu in ((100.0, 0.25), (200.0, 0.3), (50.0, 0.2), (150.0, 0.28))
    )
    fracs = (0.1, 0.2, 0.3, 0.4)
    mixed = linear_voigt_mixture(stiffnesses, fracs)
    expected = sum(c * C for c, C in zip(fracs, stiffnesses, strict=True))
    np.testing.assert_allclose(mixed, expected, rtol=RTOL, atol=ATOL)
    validate_spd_mandel(mixed)


# ---------------------------------------------------------------------------
# Limits and invariances
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "normal",
    [
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        unit([1.0, 1.0, 2.0]),
    ],
)
def test_identical_constituents_recover_themselves(normal):
    C = isotropic_C4(2.0, 1.5)
    result = linear_composite_boxel(C, C, 0.37, normal)
    np.testing.assert_allclose(result.C_eff_tensor, C, rtol=RTOL, atol=ATOL)


def test_pure_fraction_limits_exact():
    C_plus, C_minus = isotropic_pair()
    minus = linear_composite_boxel(C_plus, C_minus, 0.0, [0.0, 1.0, 0.0])
    plus = linear_composite_boxel(C_plus, C_minus, 1.0, [0.0, 0.0, 1.0])
    np.testing.assert_allclose(minus.C_eff_tensor, C_minus, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(plus.C_eff_tensor, C_plus, rtol=RTOL, atol=ATOL)


def test_pure_fraction_limit_near_anisotropic(rng):
    C_plus = random_aniso_c4(rng, scale=1.0)
    C_minus = random_aniso_c4(rng, scale=0.4)
    n = unit(rng.normal(size=3))
    lam = comparison_lambda(C_plus, C_minus)
    for c_plus in (_NEAR_ZERO, _NEAR_ONE):
        result = linear_composite_boxel(C_plus, C_minus, c_plus, n)
        ref = milton_laminate_C4(C_plus, C_minus, c_plus, n, lam)
        np.testing.assert_allclose(result.C_eff_tensor, ref, rtol=RTOL, atol=ATOL)


def test_dilute_operator_identity_minus():
    C_plus, C_minus = isotropic_pair()
    n = unit([0.0, 1.0, 0.0])
    result = linear_composite_boxel(C_plus, C_minus, _NEAR_ZERO, n)
    measured = (result.C_eff_tensor - C_minus) / _NEAR_ZERO
    np.testing.assert_allclose(
        measured, dilute_operator_B(C_plus, C_minus, n), rtol=1e-6, atol=1e-8
    )


def test_normal_sign_reversal_leaves_C_eff_invariant():
    C_plus, C_minus = isotropic_pair()
    n = unit([1.0, -2.0, 0.5])
    a = linear_composite_boxel(C_plus, C_minus, 0.4, n)
    b = linear_composite_boxel(C_plus, C_minus, 0.4, -n)
    np.testing.assert_allclose(a.C_eff_tensor, b.C_eff_tensor, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(a.K_lam, b.K_lam, rtol=RTOL, atol=ATOL)


def test_complete_phase_swap_leaves_C_eff_invariant():
    C_plus, C_minus = isotropic_pair()
    n = unit([2.0, 0.0, 1.0])
    a = linear_composite_boxel(C_plus, C_minus, 0.31, n)
    b = linear_composite_boxel(C_minus, C_plus, 0.69, -n)
    np.testing.assert_allclose(a.C_eff_tensor, b.C_eff_tensor, rtol=RTOL, atol=ATOL)


# ---------------------------------------------------------------------------
# Recovered pair fields
# ---------------------------------------------------------------------------


def test_average_strain_identity(rng):
    C_plus = random_aniso_c4(rng, scale=1.0)
    C_minus = random_aniso_c4(rng, scale=0.4)
    n = unit(rng.normal(size=3))
    c_plus = 0.28
    eps_bar = random_sym33(rng)
    fields = recover_linear_pair_fields(C_plus, C_minus, c_plus, n, eps_bar)
    recovered = c_plus * fields.strain_plus + (1.0 - c_plus) * fields.strain_minus
    np.testing.assert_allclose(recovered, eps_bar, rtol=RTOL, atol=ATOL)


def test_traction_continuity(rng):
    C_plus = random_aniso_c4(rng, scale=1.2)
    C_minus = random_aniso_c4(rng, scale=0.3)
    n = unit(rng.normal(size=3))
    fields = recover_linear_pair_fields(C_plus, C_minus, 0.44, n, random_sym33(rng))
    jump = (fields.stress_plus - fields.stress_minus) @ n
    np.testing.assert_allclose(jump, np.zeros(3), rtol=RTOL, atol=1e-11)


def test_averaged_stress_identity(rng):
    C_plus, C_minus = isotropic_pair()
    n = unit([1.0, 1.0, 1.0])
    c_plus = 0.6
    eps_bar = random_sym33(rng)
    result = linear_composite_boxel(C_plus, C_minus, c_plus, n)
    fields = recover_linear_pair_fields(C_plus, C_minus, c_plus, n, eps_bar, laminate=result)
    mixed = c_plus * fields.stress_plus + (1.0 - c_plus) * fields.stress_minus
    analytic = contract_C4(result.C_eff_tensor, eps_bar)
    np.testing.assert_allclose(mixed, analytic, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(fields.stress_bar, analytic, rtol=RTOL, atol=ATOL)


def test_finite_difference_tangent(rng):
    C_plus = random_aniso_c4(rng, scale=1.0)
    C_minus = random_aniso_c4(rng, scale=0.5)
    n = unit(rng.normal(size=3))
    c_plus = 0.33
    result = linear_composite_boxel(C_plus, C_minus, c_plus, n)
    eps0 = random_sym33(rng)
    deps = random_sym33(rng)
    step = 1e-3
    plus = recover_linear_pair_fields(
        C_plus, C_minus, c_plus, n, eps0 + step * deps, laminate=result
    )
    minus = recover_linear_pair_fields(
        C_plus, C_minus, c_plus, n, eps0 - step * deps, laminate=result
    )
    fd = (plus.stress_bar - minus.stress_bar) / (2.0 * step)
    np.testing.assert_allclose(fd, contract_C4(result.C_eff_tensor, deps), rtol=1e-8, atol=1e-10)


# ---------------------------------------------------------------------------
# Structure and validation
# ---------------------------------------------------------------------------


def test_major_minor_symmetry_on_tensor_not_pattern2(rng):
    C_plus = random_aniso_c4(rng)
    C_minus = random_aniso_c4(rng, scale=0.6)
    result = linear_composite_boxel(C_plus, C_minus, 0.41, unit([0.2, 0.8, -0.3]))
    validate_minor_major_symmetry(result.C_eff_tensor, atol=1e-10)
    p2 = result.C_eff_pattern2
    assert not np.allclose(p2, p2.T, atol=1e-12)


def test_positive_strain_energy_and_mandel_spd(rng):
    C_plus = random_aniso_c4(rng)
    C_minus = random_aniso_c4(rng, scale=0.7)
    result = linear_composite_boxel(C_plus, C_minus, 0.55, unit(rng.normal(size=3)))
    validate_spd_mandel(result.C_eff_tensor, eig_floor=-1e-12)
    for _ in range(8):
        assert strain_energy(result.C_eff_tensor, random_sym33(rng)) > 0.0


def test_K_lam_is_symmetric_spd_3x3():
    C_plus, C_minus = isotropic_pair()
    result = linear_composite_boxel(C_plus, C_minus, 0.2, [0.0, 1.0, 0.0])
    np.testing.assert_allclose(result.K_lam, result.K_lam.T, atol=ATOL)
    assert np.all(np.linalg.eigvalsh(result.K_lam) > 0.0)


def test_rejects_invalid_fraction_and_normal():
    C = isotropic_C4(1.0, 1.0)
    for bad in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="c_plus"):
            linear_composite_boxel(C, C, bad, [1.0, 0.0, 0.0])
    for bad_n in ([0.0, 0.0, 0.0], [np.inf, 0.0, 0.0]):
        with pytest.raises(ValueError, match="normal_xyz"):
            linear_composite_boxel(C, C, 0.5, bad_n)


def test_nonunit_normal_is_unitized():
    C_plus, C_minus = isotropic_pair()
    scaled = linear_composite_boxel(C_plus, C_minus, 0.5, np.array([3.0, 0.0, 0.0]))
    ref = linear_composite_boxel(C_plus, C_minus, 0.5, [1.0, 0.0, 0.0])
    np.testing.assert_allclose(scaled.C_eff_tensor, ref.C_eff_tensor, rtol=RTOL, atol=ATOL)


def test_solve_K_rejects_singular_and_huge_cond():
    rhs = np.ones(3, dtype=np.float64)
    with pytest.raises(ValueError, match="singular or ill-conditioned"):
        _solve_K(np.zeros((3, 3), dtype=np.float64), rhs)
    with pytest.raises(ValueError, match="singular or ill-conditioned"):
        _solve_K(np.diag([1.0, 1.0, 1e-16]), rhs)
