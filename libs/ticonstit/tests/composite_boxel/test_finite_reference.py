"""Finite-strain local laminate solve (``eval_composite_pair``): kinematic identities, invariances, tangent, failure codes.

Benign fixtures are where the selective back-projection never activates; the
projected path is covered in ``test_selective_backprojection.py``.
"""

from __future__ import annotations

import inspect
from dataclasses import fields as dataclass_fields

import numpy as np
import pytest
from _helpers.combo_finite_contract import (
    FAILURE_REASON_CODES,
    FROZEN_DTYPE,
    FROZEN_LOCAL_SOLVER,
    LOCAL_API_ARGS,
    LOCAL_RESULT_FIELDS,
    f_bar,
    flat_r4_index,
    load_expected,
    requires,
)

from ticonstit.CompositeBoxel import (
    FINITE_LOCAL_DTYPE,
    FINITE_LOCAL_FAILURE_REASONS,
    FINITE_LOCAL_SOLVER_DEFAULTS,
    FiniteCompositeBoxelResult,
    LocalSolverOptions,
    eval_composite_pair,
    finite_effective_tangent,
    finite_laminate_jacobian,
    finite_phase_gradients,
    finite_traction_residual,
    laminate_d_matrix,
)

from ._helpers import BENIGN_FIXTURES, CountingLaw, fixture_case, law_from_block, solve_fixture

#: f64 analytic-identity tolerance (the workspace ``ti.f64`` reference).
RTOL = 1e-10
ATOL = 1e-12

#: Exact-to-roundoff kinematic identities (a handful of f64 products, not an iteration).
EXACT_ATOL = 1e-14

#: Central-difference band: roundoff/h + O(h²) lands near 1e-9 relative here.
FD_RTOL = 1e-6
FD_H_A = 1e-7  # step in the local unknown a (|a| ~ 1e-2)
FD_H_F = 1e-6  # step in F_bar (|F| ~ 1)


def _unit_normal(case: dict) -> np.ndarray:
    n = case["normal_xyz"]
    return n / np.linalg.norm(n)


def _residual_at(case: dict, a: np.ndarray) -> np.ndarray:
    """``r(a) = (P⁺(F⁺) − P⁻(F⁻)) n`` straight from the laws."""
    n = _unit_normal(case)
    F_p, F_m = finite_phase_gradients(case["F_bar"], a, case["c_plus"], n)
    return finite_traction_residual(
        case["law_plus"].stress_pk1(F_p), case["law_minus"].stress_pk1(F_m), n
    )


def _jacobian_at(case: dict, a: np.ndarray) -> np.ndarray:
    n = _unit_normal(case)
    F_p, F_m = finite_phase_gradients(case["F_bar"], a, case["c_plus"], n)
    return finite_laminate_jacobian(
        case["law_plus"].tangent_pk1_flat81(F_p),
        case["law_minus"].tangent_pk1_flat81(F_m),
        case["c_plus"],
        n,
    )


def _fd_jacobian(case: dict, a: np.ndarray) -> np.ndarray:
    """``∂r/∂a`` column by column, central differences."""
    out = np.zeros((3, 3))
    for p in range(3):
        h = FD_H_A * max(1.0, abs(float(a[p])))
        step = np.zeros(3)
        step[p] = h
        out[:, p] = (_residual_at(case, a + step) - _residual_at(case, a - step)) / (2.0 * h)
    return out


def _voigt_tangent(case: dict, result) -> np.ndarray:
    """``A_V = c⁺A⁺ + c⁻A⁻`` as a 9×9 — the un-condensed half of ``A_eff``."""
    c_p = case["c_plus"]
    return c_p * case["law_plus"].tangent_pk1_flat81(result.F_plus).reshape(9, 9) + (
        1.0 - c_p
    ) * case["law_minus"].tangent_pk1_flat81(result.F_minus).reshape(9, 9)


def _fd_effective_stress(case: dict, dF: np.ndarray) -> np.ndarray:
    """``dP̄/dh`` along ``dF`` with the local problem re-solved at each point."""
    n = _unit_normal(case)

    def p_eff(F_bar: np.ndarray) -> np.ndarray:
        result = eval_composite_pair(
            F_bar,
            case["c_plus"],
            n,
            None,
            case["law_plus"],
            case["law_minus"],
            None,
        )
        assert result.converged
        return result.P_eff

    h = FD_H_F
    return (p_eff(case["F_bar"] + h * dF) - p_eff(case["F_bar"] - h * dF)) / (2.0 * h)


# ---------------------------------------------------------------------------
# API and options
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_local_api_signature_matches_the_frozen_positional_order() -> None:
    """``eval_composite_pair`` takes ``LOCAL_API_ARGS``, in that order."""
    params = tuple(inspect.signature(eval_composite_pair).parameters)
    assert params == LOCAL_API_ARGS

    result_fields = tuple(f.name for f in dataclass_fields(FiniteCompositeBoxelResult))
    assert result_fields == LOCAL_RESULT_FIELDS


@pytest.mark.unit
def test_production_constants_equal_the_frozen_registry() -> None:
    """Production defaults / codes / dtype vs ``combo_finite_contract``."""
    assert FINITE_LOCAL_SOLVER_DEFAULTS == FROZEN_LOCAL_SOLVER
    assert FINITE_LOCAL_FAILURE_REASONS == FAILURE_REASON_CODES
    assert FINITE_LOCAL_DTYPE == FROZEN_DTYPE

    defaults = LocalSolverOptions()
    for key, value in FROZEN_LOCAL_SOLVER.items():
        assert getattr(defaults, key) == value, key


@pytest.mark.unit
def test_options_reject_unknown_keys_and_warn_when_projection_is_disabled() -> None:
    """``local_solver`` accepts exactly the frozen keys."""
    assert LocalSolverOptions.from_mapping(None) == LocalSolverOptions()
    assert LocalSolverOptions.from_mapping({"max_iter": 5}).max_iter == 5
    with pytest.raises(ValueError, match="unknown local_solver keys"):
        LocalSolverOptions.from_mapping({"rel_tol": 1e-8, "line_search": True})

    with pytest.warns(UserWarning, match="diagnostic/test setting"):
        LocalSolverOptions(selective_backprojection=False)

    with pytest.raises(ValueError, match="max_iter"):
        LocalSolverOptions(max_iter=0)
    with pytest.raises(ValueError, match="cannot both be zero"):
        LocalSolverOptions(rel_tol=0.0, abs_tol=0.0)


@pytest.mark.unit
def test_c_plus_must_be_strictly_inside_the_unit_interval() -> None:
    """A pair boxel has two live phases; ``c⁺ ∈ {0, 1}`` is a pure voxel."""
    case = fixture_case("moderate_contrast")
    for bad in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="strictly inside"):
            eval_composite_pair(
                case["F_bar"],
                bad,
                case["normal_xyz"],
                None,
                case["law_plus"],
                case["law_minus"],
                None,
            )


@pytest.mark.unit
def test_a_law_without_the_host_protocol_is_rejected() -> None:
    """Compatibility gate: no ``eval_pk1``/``reference_stress_scale`` ⇒ construction error."""
    case = fixture_case("moderate_contrast")

    class _NoScale:
        requires_history = False

        def stress_pk1(self, F):  # pragma: no cover - never reached
            raise AssertionError

    with pytest.raises(TypeError, match="reference_stress_scale"):
        eval_composite_pair(
            case["F_bar"],
            case["c_plus"],
            case["normal_xyz"],
            None,
            _NoScale(),
            case["law_minus"],
            None,
        )

    class _NoStress:
        requires_history = False

        def reference_stress_scale(self) -> float:
            return 1.0

    with pytest.raises(TypeError, match="host PK1 protocol"):
        eval_composite_pair(
            case["F_bar"],
            case["c_plus"],
            case["normal_xyz"],
            None,
            _NoStress(),
            case["law_minus"],
            None,
        )


# ---------------------------------------------------------------------------
# The local solve and its kinematic identities
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("name", BENIGN_FIXTURES)
def test_benign_fixtures_converge_inside_the_frozen_iteration_cap(name: str) -> None:
    """Every benign fixture reaches the frozen convergence criterion, unprojected."""
    result = solve_fixture(name)
    assert result.converged, f"{name} failed with reason {result.failure_reason}"
    assert result.failure_reason == FINITE_LOCAL_FAILURE_REASONS["none"]
    assert result.iterations <= 4
    assert result.iterations < FROZEN_LOCAL_SOLVER["max_iter"]
    assert result.backprojection_count == 0
    assert result.residual_norm <= result.tolerance_used
    assert np.all(np.isfinite(result.P_eff))
    assert np.all(np.isfinite(result.A_eff_flat81))


@pytest.mark.unit
@pytest.mark.parametrize("name", BENIGN_FIXTURES)
def test_converged_state_reproduces_the_phase_gradients_and_residual(
    name: str,
) -> None:
    """The returned ``F^±`` / ``P^±`` are the ones ``a`` implies."""
    case = fixture_case(name)
    result = solve_fixture(name)
    n = case["normal_xyz"] / np.linalg.norm(case["normal_xyz"])

    F_p, F_m = finite_phase_gradients(case["F_bar"], result.a, case["c_plus"], n)
    np.testing.assert_allclose(result.F_plus, F_p, rtol=0.0, atol=EXACT_ATOL)
    np.testing.assert_allclose(result.F_minus, F_m, rtol=0.0, atol=EXACT_ATOL)

    np.testing.assert_allclose(
        result.P_plus, case["law_plus"].stress_pk1(F_p), rtol=RTOL, atol=ATOL
    )
    np.testing.assert_allclose(
        result.P_minus, case["law_minus"].stress_pk1(F_m), rtol=RTOL, atol=ATOL
    )
    assert result.J_plus == pytest.approx(float(np.linalg.det(F_p)), rel=RTOL)
    assert result.J_minus == pytest.approx(float(np.linalg.det(F_m)), rel=RTOL)


@pytest.mark.unit
@pytest.mark.parametrize("name", BENIGN_FIXTURES)
def test_effective_stress_is_the_volume_average_of_the_phase_stresses(
    name: str,
) -> None:
    """``P̄ = c⁺P⁺ + c⁻P⁻``, recomputed from the returned phase stresses."""
    case = fixture_case(name)
    result = solve_fixture(name)
    c_p = case["c_plus"]
    expected = c_p * result.P_plus + (1.0 - c_p) * result.P_minus
    np.testing.assert_allclose(result.P_eff, expected, rtol=0.0, atol=EXACT_ATOL)


@pytest.mark.unit
def test_zero_jump_and_average_f_are_exact_for_identical_phases() -> None:
    """The oracle: ``law⁺ ≡ law⁻`` ⇒ ``a = 0`` exactly at the seed."""
    requires("identical_phases", "zero_jump_exactness")
    requires("identical_phases", "average_F_identity")
    case = fixture_case("identical_phases")
    result = solve_fixture("identical_phases")

    assert result.converged
    assert result.iterations == 0
    np.testing.assert_array_equal(result.a, np.zeros(3))
    np.testing.assert_array_equal(result.F_plus, case["F_bar"])
    np.testing.assert_array_equal(result.F_minus, case["F_bar"])
    assert result.residual_norm == 0.0


@pytest.mark.unit
def test_average_f_holds_at_an_arbitrary_non_equilibrium_jump() -> None:
    """The same identity away from equilibrium, on a seeded random ``a``."""
    case = fixture_case("nonsymmetric_fbar")
    rng = np.random.default_rng(20260819)
    n = case["normal_xyz"] / np.linalg.norm(case["normal_xyz"])
    for _ in range(8):
        a = 0.05 * rng.normal(size=3)
        F_p, F_m = finite_phase_gradients(case["F_bar"], a, case["c_plus"], n)
        average = case["c_plus"] * F_p + (1.0 - case["c_plus"]) * F_m
        np.testing.assert_allclose(average, case["F_bar"], rtol=0.0, atol=EXACT_ATOL)
        # …and the jump really is rank one along n.
        jump = F_p - F_m
        assert np.linalg.matrix_rank(jump, tol=1e-12) == 1
        np.testing.assert_allclose(
            jump,
            (1.0 / case["c_plus"] + 1.0 / (1.0 - case["c_plus"])) * np.outer(a, n),
            rtol=RTOL,
            atol=ATOL,
        )


@pytest.mark.unit
@pytest.mark.parametrize("name", BENIGN_FIXTURES)
def test_volume_average_of_the_phase_jacobians_reproduces_the_macro_jacobian(
    name: str,
) -> None:
    """``c⁺J⁺ + c⁻J⁻ = J̄``, from direct determinants."""
    case = fixture_case(name)
    result = solve_fixture(name)
    c_p = case["c_plus"]
    J_bar = float(np.linalg.det(case["F_bar"]))
    average = c_p * result.J_plus + (1.0 - c_p) * result.J_minus
    assert average == pytest.approx(J_bar, rel=RTOL, abs=EXACT_ATOL)
    assert result.J_plus > 0.0
    assert result.J_minus > 0.0


@pytest.mark.unit
@pytest.mark.parametrize("name", BENIGN_FIXTURES)
def test_traction_is_continuous_at_the_converged_solution(name: str) -> None:
    """``‖(P⁺ − P⁻)n‖ ≤ abs_tol + rel_tol·max(‖t⁺‖, ‖t⁻‖, σ₀)``."""
    case = fixture_case(name)
    record = case["record"]
    result = solve_fixture(name)
    n = case["normal_xyz"] / np.linalg.norm(case["normal_xyz"])

    residual = finite_traction_residual(result.P_plus, result.P_minus, n)
    assert float(np.linalg.norm(residual)) == pytest.approx(
        result.residual_norm, rel=RTOL, abs=1e-300
    )

    sigma0 = record["derived"]["sigma0_pair"]
    scale = max(
        float(np.linalg.norm(result.P_plus @ n)),
        float(np.linalg.norm(result.P_minus @ n)),
        float(sigma0),
    )
    expected_tol = FROZEN_LOCAL_SOLVER["abs_tol"] + FROZEN_LOCAL_SOLVER["rel_tol"] * scale
    assert result.tolerance_used == pytest.approx(expected_tol, rel=RTOL)
    assert result.residual_norm <= expected_tol


@pytest.mark.unit
def test_identical_phases_reproduce_the_single_phase_law_exactly() -> None:
    """``law⁺ ≡ law⁻`` ⇒ ``P̄ = P(F̄)`` and ``A_eff = A(F̄)``."""
    requires("identical_phases", "zero_jump_exactness")
    law = law_from_block(load_expected("identical_phases")["inputs"]["material_plus"])

    cases = [
        (f_bar(load_expected("identical_phases")), 0.5, np.array([1.0, 0.0, 0.0])),
        (f_bar(load_expected("nonsymmetric_fbar")), 0.37, np.array([1.0, -2.0, 3.0])),
    ]
    for F_bar, c_plus, normal in cases:
        result = eval_composite_pair(F_bar, c_plus, normal, None, law, law, None)
        assert result.converged
        assert result.iterations == 0
        np.testing.assert_array_equal(result.a, np.zeros(3))
        np.testing.assert_allclose(result.P_eff, law.stress_pk1(F_bar), rtol=RTOL, atol=ATOL)
        np.testing.assert_allclose(
            result.A_eff_flat81,
            law.tangent_pk1_flat81(F_bar),
            rtol=RTOL,
            atol=ATOL,
        )


# ---------------------------------------------------------------------------
# Invariances
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_normal_reversal_leaves_the_effective_response_invariant() -> None:
    """``n → −n`` with the phases fixed: ``a → −a``, ``P̄`` and ``A_eff`` unchanged."""
    requires("moderate_contrast", "normal_reversal")
    case = fixture_case("moderate_contrast")
    forward = solve_fixture("moderate_contrast")
    reversed_ = solve_fixture("moderate_contrast", normal_xyz=-case["normal_xyz"])

    assert reversed_.converged
    assert reversed_.iterations == forward.iterations
    np.testing.assert_allclose(reversed_.a, -forward.a, rtol=1e-9, atol=1e-14)
    np.testing.assert_allclose(reversed_.F_plus, forward.F_plus, rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(reversed_.F_minus, forward.F_minus, rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(reversed_.P_eff, forward.P_eff, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(reversed_.A_eff_flat81, forward.A_eff_flat81, rtol=1e-9, atol=1e-8)
    assert reversed_.J_plus == pytest.approx(forward.J_plus, rel=1e-10)
    assert reversed_.J_minus == pytest.approx(forward.J_minus, rel=1e-10)


@pytest.mark.unit
def test_complete_phase_swap_leaves_the_effective_response_invariant() -> None:
    """``(+,−,c⁺,n) ↔ (−,+,1−c⁺,−n)`` is the same physical laminate."""
    requires("thick_plus", "complete_phase_swap")
    thin = solve_fixture("thin_plus")
    thick = solve_fixture("thick_plus")

    assert thin.converged and thick.converged
    np.testing.assert_allclose(thick.a, thin.a, rtol=1e-9, atol=1e-14)
    np.testing.assert_allclose(thick.F_plus, thin.F_minus, rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(thick.F_minus, thin.F_plus, rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(thick.P_plus, thin.P_minus, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(thick.P_minus, thin.P_plus, rtol=1e-9, atol=1e-10)
    assert thick.J_plus == pytest.approx(thin.J_minus, rel=1e-10)
    assert thick.J_minus == pytest.approx(thin.J_plus, rel=1e-10)

    np.testing.assert_allclose(thick.P_eff, thin.P_eff, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(thick.A_eff_flat81, thin.A_eff_flat81, rtol=1e-9, atol=1e-8)


@pytest.mark.unit
def test_c_plus_asymmetry_is_visible_in_the_phase_gradients() -> None:
    """The thin phase carries the large jump: ``‖F⁺ − F̄‖ ≫ ‖F⁻ − F̄‖``."""
    requires("thin_plus", "c_plus_asymmetry")
    case = fixture_case("thin_plus")
    result = solve_fixture("thin_plus")
    ratio = np.linalg.norm(result.F_plus - case["F_bar"]) / np.linalg.norm(
        result.F_minus - case["F_bar"]
    )
    assert ratio == pytest.approx((1.0 - case["c_plus"]) / case["c_plus"], rel=1e-9)
    assert ratio > 50.0


@pytest.mark.unit
def test_frame_indifference_of_the_whole_laminate() -> None:
    """``P̄(QF̄) = Q P̄(F̄)`` with ``a → Qa`` for a proper rotation ``Q``."""
    case = fixture_case("nonsymmetric_fbar")
    axis = np.array([0.3, -0.5, 0.81])
    axis /= np.linalg.norm(axis)
    angle = 0.7
    K = np.array(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    Q = np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)

    base = solve_fixture("nonsymmetric_fbar")
    rotated = solve_fixture("nonsymmetric_fbar", F_bar=Q @ case["F_bar"])
    assert rotated.converged
    np.testing.assert_allclose(rotated.a, Q @ base.a, rtol=1e-8, atol=1e-12)
    np.testing.assert_allclose(rotated.P_eff, Q @ base.P_eff, rtol=1e-8, atol=1e-9)
    assert rotated.J_plus == pytest.approx(base.J_plus, rel=1e-10)


# ---------------------------------------------------------------------------
# Warm start
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_a_stale_warm_start_reaches_the_same_solution() -> None:
    """A stale seed is re-equilibrated: the converged ``a`` does not depend on it."""
    cold = solve_fixture("moderate_contrast", a_seed=None)
    warm = solve_fixture("moderate_contrast", a_seed=cold.a)
    stale = solve_fixture("moderate_contrast", a_seed=0.6 * cold.a + 1e-3)

    assert warm.converged and stale.converged
    np.testing.assert_allclose(warm.a, cold.a, rtol=1e-8, atol=1e-14)
    np.testing.assert_allclose(stale.a, cold.a, rtol=1e-8, atol=1e-14)
    np.testing.assert_allclose(stale.P_eff, cold.P_eff, rtol=1e-9, atol=1e-10)
    # Warm starting from the answer is free.
    assert warm.iterations < cold.iterations


@pytest.mark.unit
def test_an_inadmissible_or_nonfinite_seed_is_reset_to_zero() -> None:
    """A non-finite or inadmissible seed is reset to zero rather than failing the solve."""
    cold = solve_fixture("moderate_contrast", a_seed=None)
    for bad_seed in (
        np.array([np.nan, 0.0, 0.0]),
        np.array([0.0, np.inf, 0.0]),
        np.array([10.0, 10.0, 10.0]),  # far outside the admissible interval
    ):
        result = solve_fixture("moderate_contrast", a_seed=bad_seed)
        assert result.converged, bad_seed
        np.testing.assert_allclose(result.a, cold.a, rtol=1e-8, atol=1e-14)


@pytest.mark.unit
def test_warm_start_false_ignores_the_seed() -> None:
    """``warm_start: false`` starts from zero regardless of ``a_seed``."""
    cold = solve_fixture("moderate_contrast", a_seed=None)
    ignored = solve_fixture(
        "moderate_contrast",
        a_seed=cold.a,
        options=LocalSolverOptions(warm_start=False),
    )
    assert ignored.iterations == cold.iterations


# ---------------------------------------------------------------------------
# Failure codes
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_invalid_macro_j_is_rejected_before_any_constituent_evaluation() -> None:
    """``det F̄ ≤ 0`` ⇒ ``nonpositive_macro_J`` (3), with zero law calls."""
    requires("invalid_macro_j", "macro_J_rejection")
    record = load_expected("invalid_macro_j")
    assert (
        record["expected_failure"]["code"]
        == FINITE_LOCAL_FAILURE_REASONS[record["expected_failure"]["reason"]]
    )

    law_plus, law_minus = CountingLaw(), CountingLaw()
    result = eval_composite_pair(
        f_bar(record),
        float(record["inputs"]["c_plus"]),
        np.asarray(record["inputs"]["normal_raw_xyz"], dtype=np.float64),
        None,
        law_plus,
        law_minus,
        None,
    )
    assert not result.converged
    assert result.failure_reason == FINITE_LOCAL_FAILURE_REASONS["nonpositive_macro_J"]
    assert law_plus.calls == 0 and law_minus.calls == 0
    assert np.all(np.isnan(result.P_eff))
    assert np.all(np.isnan(result.A_eff_flat81))


@pytest.mark.unit
def test_nonfinite_input_is_reported_with_the_frozen_code() -> None:
    """A non-finite ``F̄`` or normal ⇒ ``nonfinite_input`` (5), never a NaN result."""
    case = fixture_case("moderate_contrast")
    for bad_F in (np.full((3, 3), np.nan), np.full((3, 3), np.inf)):
        result = eval_composite_pair(
            bad_F,
            case["c_plus"],
            case["normal_xyz"],
            None,
            case["law_plus"],
            case["law_minus"],
            None,
        )
        assert result.failure_reason == FINITE_LOCAL_FAILURE_REASONS["nonfinite_input"]

    result = eval_composite_pair(
        case["F_bar"],
        case["c_plus"],
        np.array([np.nan, 1.0, 0.0]),
        None,
        case["law_plus"],
        case["law_minus"],
        None,
    )
    assert result.failure_reason == FINITE_LOCAL_FAILURE_REASONS["nonfinite_input"]


@pytest.mark.unit
def test_iteration_cap_is_reported_with_the_frozen_code() -> None:
    """A cap below what the fixture needs ⇒ ``max_iter`` (1), not a silent answer."""
    full = solve_fixture("high_contrast")
    assert full.iterations >= 2
    capped = solve_fixture(
        "high_contrast", options=LocalSolverOptions(max_iter=full.iterations - 1)
    )
    assert not capped.converged
    assert capped.failure_reason == FINITE_LOCAL_FAILURE_REASONS["max_iter"]
    assert capped.iterations == full.iterations - 1
    assert np.all(np.isnan(capped.P_eff))


# ---------------------------------------------------------------------------
# Laminate Jacobian K_lam and the condensed tangent A_eff
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("name", ("high_contrast",))
def test_laminate_jacobian_matches_central_differences_of_the_residual(
    name: str,
) -> None:
    """``K_lam = Dᵀ(A⁺/c⁺ + A⁻/c⁻)D ≈ ∂r/∂a``."""
    requires(name, "residual_jacobian_fd")
    case = fixture_case(name)
    result = solve_fixture(name)
    rng = np.random.default_rng(20260819)

    points = [result.a] + [result.a + 0.2 * rng.normal(size=3) * 1e-2 for _ in range(4)]
    for a in points:
        K = _jacobian_at(case, a)
        K_fd = _fd_jacobian(case, a)
        scale = float(np.max(np.abs(K)))
        np.testing.assert_allclose(
            K, K_fd, rtol=FD_RTOL, atol=FD_RTOL * scale, err_msg=f"{name} a={a}"
        )


@pytest.mark.unit
def test_laminate_jacobian_equals_its_explicit_index_form() -> None:
    """``(K_lam)_{ik} = n_J (A⁺_{iJkL}/c⁺ + A⁻_{iJkL}/c⁻) n_L``."""
    case = fixture_case("nonsymmetric_fbar")
    result = solve_fixture("nonsymmetric_fbar")
    n = _unit_normal(case)
    c_p = case["c_plus"]
    A_p = case["law_plus"].tangent_pk1_flat81(result.F_plus).reshape(3, 3, 3, 3)
    A_m = case["law_minus"].tangent_pk1_flat81(result.F_minus).reshape(3, 3, 3, 3)
    mixed = A_p / c_p + A_m / (1.0 - c_p)

    expected = np.einsum("j,ijkl,l->ik", n, mixed, n)
    np.testing.assert_allclose(_jacobian_at(case, result.a), expected, rtol=RTOL, atol=ATOL)


@pytest.mark.unit
def test_laminate_d_matrix_maps_vec_p_to_traction() -> None:
    """``D_{iJ,p} = δ_{ip} n_J`` at row ``3i + J``, so ``Dᵀ vec(P) = P n``."""
    n = np.array([0.2, -0.7, 0.6])
    n = n / np.linalg.norm(n)
    d = laminate_d_matrix(n)
    assert d.shape == (9, 3)
    for i in range(3):
        for jj in range(3):
            for p in range(3):
                assert d[3 * i + jj, p] == (n[jj] if i == p else 0.0)
    P = np.array([[1.0, 2.0, 3.0], [-4.0, 5.0, -6.0], [7.0, -8.0, 9.0]])
    np.testing.assert_allclose(d.T @ P.reshape(9), P @ n, rtol=RTOL, atol=ATOL)


@pytest.mark.unit
def test_effective_tangent_matches_central_differences_of_the_reequilibrated_stress() -> None:
    """``A_eff : δF ≈ [P̄(F̄ + hδF) − P̄(F̄ − hδF)] / 2h``."""
    requires("moderate_contrast", "effective_tangent_fd")
    case = fixture_case("moderate_contrast")
    result = solve_fixture("moderate_contrast")
    A_eff = result.A_eff_flat81.reshape(9, 9)
    A_V = _voigt_tangent(case, result)

    rng = np.random.default_rng(20260819)
    # A pure off-diagonal ``δF_01`` first (it probes exactly one column of
    # ``A_eff`` and so cannot be rescued by an averaging error), then seeded
    # dense directions.
    off_diagonal = np.zeros((3, 3))
    off_diagonal[0, 1] = 1.0
    directions = [off_diagonal, np.diag([1.0, -0.5, -0.5])]
    directions.extend(rng.normal(size=(3, 3)) for _ in range(5))

    voigt_failed = False
    for dF in directions:
        dF = dF / np.linalg.norm(dF)
        fd = _fd_effective_stress(case, dF)
        predicted = (A_eff @ dF.reshape(9)).reshape(3, 3)
        scale = float(np.max(np.abs(fd)))
        np.testing.assert_allclose(
            predicted, fd, rtol=FD_RTOL, atol=FD_RTOL * scale, err_msg=f"dF=\n{dF}"
        )
        voigt = (A_V @ dF.reshape(9)).reshape(3, 3)
        if not np.allclose(voigt, fd, rtol=FD_RTOL, atol=FD_RTOL * scale):
            voigt_failed = True

    assert voigt_failed, (
        "the Voigt average passed the same FD band, so this test is not "
        "discriminating the condensation term"
    )


@pytest.mark.unit
def test_effective_tangent_equals_the_explicit_index_form() -> None:
    """``(A_eff)_{iJkL} = (A_V)_{iJkL} − ΔA_{iJpQ}n_Q (K⁻¹)_{pr} n_S ΔA_{rSkL}``."""
    requires("high_contrast", "condensation_magnitude")
    case = fixture_case("high_contrast")
    result = solve_fixture("high_contrast")
    n = _unit_normal(case)
    c_p = case["c_plus"]

    A_p = case["law_plus"].tangent_pk1_flat81(result.F_plus).reshape(3, 3, 3, 3)
    A_m = case["law_minus"].tangent_pk1_flat81(result.F_minus).reshape(3, 3, 3, 3)
    A_V = c_p * A_p + (1.0 - c_p) * A_m
    dA = A_p - A_m
    K_inv = np.linalg.inv(_jacobian_at(case, result.a))

    left = np.einsum("ijpq,q->ijp", dA, n)
    right = np.einsum("s,rskl->rkl", n, dA)
    expected = A_V - np.einsum("ijp,pr,rkl->ijkl", left, K_inv, right)

    np.testing.assert_allclose(
        result.A_eff_flat81.reshape(3, 3, 3, 3), expected, rtol=1e-9, atol=1e-9
    )

    # …and the flat order really is the frozen i·27 + j·9 + k·3 + l.
    for i, j, k, ell in ((0, 1, 2, 0), (2, 0, 1, 1), (1, 2, 0, 2)):
        assert result.A_eff_flat81[flat_r4_index(i, j, k, ell)] == pytest.approx(
            expected[i, j, k, ell], rel=1e-9, abs=1e-9
        )


@pytest.mark.unit
@pytest.mark.parametrize("name", BENIGN_FIXTURES)
def test_laminate_jacobian_and_effective_tangent_are_symmetric(name: str) -> None:
    """``K_lam = K_lamᵀ`` (and SPD) and ``A_eff`` major-symmetric for hyperelastic pairs."""
    case = fixture_case(name)
    result = solve_fixture(name)
    K = _jacobian_at(case, result.a)
    np.testing.assert_allclose(K, K.T, rtol=RTOL, atol=ATOL * max(1.0, np.max(abs(K))))
    assert np.all(np.linalg.eigvalsh(0.5 * (K + K.T)) > 0.0)
    A = result.A_eff_flat81.reshape(9, 9)
    np.testing.assert_allclose(A, A.T, rtol=0.0, atol=1e-9 * float(np.max(np.abs(A))))


@pytest.mark.unit
@pytest.mark.parametrize("name", BENIGN_FIXTURES)
def test_condensation_correction_has_rank_at_most_three(name: str) -> None:
    """``A_eff − A_V`` is rank ``≤ 3`` — one direction per component of ``a``."""
    case = fixture_case(name)
    result = solve_fixture(name)
    correction = result.A_eff_flat81.reshape(9, 9) - _voigt_tangent(case, result)
    scale = max(float(np.max(np.abs(result.A_eff_flat81))), 1.0)
    assert np.linalg.matrix_rank(correction, tol=1e-9 * scale) <= 3
    if name == "identical_phases":
        np.testing.assert_allclose(correction, 0.0, rtol=0.0, atol=1e-12 * scale)


@pytest.mark.unit
def test_effective_tangent_helper_matches_the_solver_result() -> None:
    """:func:`finite_effective_tangent` is the same assembly the solver uses."""
    case = fixture_case("high_contrast")
    result = solve_fixture("high_contrast")
    n = _unit_normal(case)
    A_p = case["law_plus"].tangent_pk1_flat81(result.F_plus)
    A_m = case["law_minus"].tangent_pk1_flat81(result.F_minus)
    K = finite_laminate_jacobian(A_p, A_m, case["c_plus"], n)
    np.testing.assert_allclose(
        finite_effective_tangent(A_p, A_m, case["c_plus"], n, K),
        result.A_eff_flat81,
        rtol=RTOL,
        atol=ATOL,
    )
