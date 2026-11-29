"""The admissible ``β`` interval and the selective back-projection.

Interval claims are judged by direct 3×3 determinants of the phase gradients,
never by the determinant lemma that produced the interval; the Newton-loop
claims run on law-derived overshoots that cross the lower and the upper bound.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest
from _helpers.combo_finite_contract import (
    FAILURE_REASON_CODES,
    POST_PROJECTION_FAILURE_REASON,
    f_bar,
    load_expected,
    requires,
    unit_normal,
)

from ticonstit import CompositeBoxel as cb
from ticonstit.CompositeBoxel import (
    FINITE_LOCAL_FAILURE_REASONS,
    LocalSolverOptions,
    eval_composite_pair,
    finite_beta_interval,
    finite_phase_gradients,
    finite_selective_backprojection,
)

from ._helpers import (
    BENIGN_FIXTURES,
    CROSSING_FIXTURES,
    OVERSHOOT_CASE,
    OVERSHOOT_CASE_SWAPPED,
    OVERSHOOT_CASES,
    SINGULAR_K_CASE,
    CountingLaw,
    fixture_case,
    overshoot_laws,
    singular_k_law,
    solve_fixture,
    solve_overshoot,
)

RTOL = 1e-10
ATOL = 1e-12

#: Exact-to-roundoff algebra (a handful of f64 products, not an iteration).
EXACT_ATOL = 1e-14


def overshoot_interval(case: dict):
    n = case["normal_xyz"] / np.linalg.norm(case["normal_xyz"])
    return finite_beta_interval(case["F_bar"], case["c_plus"], n), n


def direct_phase_jacobians(F_bar, a, c_plus, normal_unit) -> tuple[float, float]:
    """``(det F⁺, det F⁻)`` by direct 3×3 determinants — the interval oracle."""
    F_p, F_m = finite_phase_gradients(F_bar, a, c_plus, normal_unit)
    return float(np.linalg.det(F_p)), float(np.linalg.det(F_m))


def random_admissible_state(rng: np.random.Generator):
    """A random ``(F̄, c⁺, n)`` with ``det F̄ > 0`` and a unit normal."""
    while True:
        F = np.eye(3) + 0.35 * rng.normal(size=(3, 3))
        if float(np.linalg.det(F)) > 0.2:
            break
    n = rng.normal(size=3)
    n /= np.linalg.norm(n)
    return F, float(rng.uniform(0.08, 0.92)), n


def orthogonal_to(m_beta: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """A random vector with no component along ``m_beta``."""
    v = rng.normal(size=3)
    return v - (v @ m_beta) * m_beta


class _ProjectionSpy:
    """Records every projection the Newton loop performs."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def install(self, monkeypatch, replacement=None) -> None:
        real = finite_selective_backprojection

        def spy(a_current, a_trial, interval):
            result = real(a_current, a_trial, interval)
            if result is not None:
                if replacement is not None:
                    result = replacement(a_current, a_trial, interval)
                self.calls.append(
                    {
                        "a0": np.asarray(a_current, dtype=np.float64).copy(),
                        "a1": np.asarray(a_trial, dtype=np.float64).copy(),
                        "a_star": np.asarray(result, dtype=np.float64).copy(),
                        "beta0": interval.beta_of(a_current),
                        "beta1": interval.beta_of(a_trial),
                        "beta_star": interval.beta_of(result),
                        "interval": interval,
                    }
                )
            return result

        monkeypatch.setattr(cb, "finite_selective_backprojection", spy)


# ---------------------------------------------------------------------------
# The scalar admissible interval
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("name", BENIGN_FIXTURES + CROSSING_FIXTURES)
def test_beta_interval_reproduces_the_frozen_fixture_geometry(name: str) -> None:
    """``β_lo``, ``β_hi``, ``η`` and ``m_β`` equal the frozen fixture records."""
    record = load_expected(name)
    derived = record["derived"]
    interval = finite_beta_interval(
        f_bar(record), float(record["inputs"]["c_plus"]), unit_normal(record)
    )
    assert interval.beta_lo == pytest.approx(derived["beta_lo"], rel=RTOL)
    assert interval.beta_hi == pytest.approx(derived["beta_hi"], rel=RTOL)
    assert interval.eta == pytest.approx(derived["eta"], rel=RTOL)
    assert interval.J_bar == pytest.approx(derived["J_bar"], rel=RTOL)
    np.testing.assert_allclose(
        interval.m_beta, np.asarray(derived["m_beta_xyz"]), rtol=RTOL, atol=ATOL
    )
    assert float(np.linalg.norm(interval.m_beta)) == pytest.approx(1.0, rel=RTOL)
    # β_lo < 0 < β_hi: the zero jump is interior for every 0 < c⁺ < 1, which
    # is what makes the zero seed an always-available fallback.
    assert interval.beta_lo < 0.0 < interval.beta_hi
    assert interval.contains(0.0)


@pytest.mark.unit
def test_interval_interior_gives_two_positive_determinants_and_bounds_do_not() -> None:
    """Interior ``β`` gives two positive determinants; a bound gives a zero one, beyond it a negative one."""
    rng = np.random.default_rng(20260819)
    for _ in range(24):
        F, c_p, n = random_admissible_state(rng)
        interval = finite_beta_interval(F, c_p, n)
        perp = orthogonal_to(interval.m_beta, rng)

        for t in (0.02, 0.2, 0.5, 0.8, 0.98):
            beta = interval.beta_lo + t * (interval.beta_hi - interval.beta_lo)
            a = beta * interval.m_beta + perp
            assert interval.contains(interval.beta_of(a))
            J_p, J_m = direct_phase_jacobians(F, a, c_p, n)
            assert J_p > 0.0 and J_m > 0.0, (t, J_p, J_m)

        # Strictness of the interval is a scalar statement and is exact:
        # a β *on* a bound is not contained. (Building a vector whose β is
        # bit-exactly a bound is not possible in f64, so the vector-level
        # claims below are the determinant ones.)
        assert not interval.contains(interval.beta_lo)
        assert not interval.contains(interval.beta_hi)

        scale = abs(interval.J_bar)
        for beta_c, zero_side in (
            (interval.beta_lo, "plus"),
            (interval.beta_hi, "minus"),
        ):
            a_bound = beta_c * interval.m_beta + perp
            J_p, J_m = direct_phase_jacobians(F, a_bound, c_p, n)
            vanishing, surviving = (J_p, J_m) if zero_side == "plus" else (J_m, J_p)
            assert abs(vanishing) <= 1e-12 * scale, (zero_side, vanishing)
            assert surviving > 0.0

            # Beyond the bound the same determinant is strictly negative:
            # an inverted phase, which is what the projection exists to prevent.
            beyond = beta_c * 1.25 * interval.m_beta + perp
            assert not interval.contains(interval.beta_of(beyond))
            J_p, J_m = direct_phase_jacobians(F, beyond, c_p, n)
            vanishing = J_p if zero_side == "plus" else J_m
            assert vanishing < 0.0, (zero_side, vanishing)


@pytest.mark.unit
def test_determinant_lemma_agrees_with_direct_determinants() -> None:
    """Matrix-determinant lemma: ``J^± = (1 ± a·F̄⁻ᵀn/c^±)J̄``, and ``c⁺J⁺ + c⁻J⁻ = J̄``."""
    rng = np.random.default_rng(4711)
    for _ in range(24):
        F, c_p, n = random_admissible_state(rng)
        interval = finite_beta_interval(F, c_p, n)
        for _ in range(4):
            beta = rng.uniform(interval.beta_lo, interval.beta_hi)
            a = beta * interval.m_beta + 0.3 * orthogonal_to(interval.m_beta, rng)
            J_p_lemma, J_m_lemma = interval.phase_jacobians(a)
            J_p, J_m = direct_phase_jacobians(F, a, c_p, n)
            assert J_p_lemma == pytest.approx(J_p, rel=RTOL, abs=ATOL)
            assert J_m_lemma == pytest.approx(J_m, rel=RTOL, abs=ATOL)
            assert c_p * J_p + (1.0 - c_p) * J_m == pytest.approx(
                interval.J_bar, rel=RTOL, abs=ATOL
            )


@pytest.mark.unit
def test_only_the_m_beta_component_of_a_can_move_a_phase_jacobian() -> None:
    """The premise that makes the projection *selective* rather than a step damping."""
    rng = np.random.default_rng(90210)
    for _ in range(16):
        F, c_p, n = random_admissible_state(rng)
        interval = finite_beta_interval(F, c_p, n)
        a = 0.3 * interval.beta_hi * interval.m_beta
        J_p, J_m = direct_phase_jacobians(F, a, c_p, n)
        for _ in range(3):
            shifted = a + 2.0 * orthogonal_to(interval.m_beta, rng)
            F_p_a, _ = finite_phase_gradients(F, a, c_p, n)
            F_p_s, _ = finite_phase_gradients(F, shifted, c_p, n)
            assert not np.allclose(F_p_a, F_p_s, rtol=1e-8, atol=1e-10)
            J_p_s, J_m_s = direct_phase_jacobians(F, shifted, c_p, n)
            assert J_p_s == pytest.approx(J_p, rel=1e-11, abs=1e-13)
            assert J_m_s == pytest.approx(J_m, rel=1e-11, abs=1e-13)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "capability"),
    (
        ("thin_plus", "extreme_fraction_lower_interval"),
        ("thick_plus", "extreme_fraction_upper_interval"),
    ),
)
def test_extreme_fractions_give_a_strongly_asymmetric_interval(name: str, capability: str) -> None:
    """``β_lo = −c⁺/η`` and ``β_hi = c⁻/η``: the interval follows the fractions."""
    requires(name, capability)
    record = load_expected(name)
    c_p = float(record["inputs"]["c_plus"])
    interval = finite_beta_interval(f_bar(record), c_p, unit_normal(record))
    assert interval.beta_lo == pytest.approx(-c_p / interval.eta, rel=RTOL)
    assert interval.beta_hi == pytest.approx((1.0 - c_p) / interval.eta, rel=RTOL)
    ratio = interval.beta_hi / abs(interval.beta_lo)
    expected = (1.0 - c_p) / c_p
    assert ratio == pytest.approx(expected, rel=RTOL)


@pytest.mark.unit
@pytest.mark.parametrize("name", BENIGN_FIXTURES + CROSSING_FIXTURES)
def test_frozen_admissibility_samples_are_classified_as_recorded(name: str) -> None:
    """The frozen ``admissibility_samples`` land where the production interval says."""
    record = load_expected(name)
    interval = finite_beta_interval(
        f_bar(record), float(record["inputs"]["c_plus"]), unit_normal(record)
    )
    for sample in record["admissibility_samples"]:
        a = np.asarray(sample["a_xyz"], dtype=np.float64)
        assert interval.beta_of(a) == pytest.approx(sample["beta"], rel=RTOL, abs=ATOL)
        assert interval.is_admissible(a) is bool(sample["admissible"])
        J_p, J_m = interval.phase_jacobians(a)
        assert J_p == pytest.approx(sample["J_plus_det"], rel=RTOL)
        assert J_m == pytest.approx(sample["J_minus_det"], rel=RTOL)


# ---------------------------------------------------------------------------
# The projection
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "capability"),
    (
        ("lower_bound_crossing", "projection_lower_bound"),
        ("upper_bound_crossing", "projection_upper_bound"),
    ),
)
def test_projection_reproduces_the_frozen_crossing_record(name: str, capability: str) -> None:
    """The projection algebra against the frozen ``projection`` block of each fixture."""
    requires(name, capability)
    requires(name, "midpoint_rule")
    record = load_expected(name)
    frozen = record["projection"]
    interval = finite_beta_interval(
        f_bar(record), float(record["inputs"]["c_plus"]), unit_normal(record)
    )
    a0 = np.asarray(frozen["a0_xyz"], dtype=np.float64)
    a1 = np.asarray(frozen["a_trial_naive_xyz"], dtype=np.float64)

    assert interval.beta_of(a0) == pytest.approx(frozen["beta0"], rel=RTOL)
    assert interval.beta_of(a1) == pytest.approx(frozen["beta1"], rel=RTOL)
    assert interval.is_admissible(a0)
    assert not interval.is_admissible(a1)

    a_star = finite_selective_backprojection(a0, a1, interval)
    assert a_star is not None
    np.testing.assert_allclose(a_star, np.asarray(frozen["a_star_xyz"]), rtol=RTOL, atol=ATOL)
    assert interval.beta_of(a_star) == pytest.approx(frozen["beta_star"], rel=RTOL)
    expected_bound = interval.beta_lo if frozen["violated_bound"] == "lo" else interval.beta_hi
    assert expected_bound == pytest.approx(frozen["beta_c"], rel=RTOL)


@pytest.mark.unit
def test_corrected_point_is_strictly_admissible() -> None:
    """The corrected point is admissible, judged by direct determinants, not by ``contains``."""
    rng = np.random.default_rng(1729)
    for _ in range(32):
        F, c_p, n = random_admissible_state(rng)
        interval = finite_beta_interval(F, c_p, n)
        width = interval.beta_hi - interval.beta_lo
        beta0 = interval.beta_lo + rng.uniform(0.15, 0.85) * width
        a0 = beta0 * interval.m_beta + 0.2 * orthogonal_to(interval.m_beta, rng)
        assert interval.is_admissible(a0)

        for overshoot in (-3.0, -1.2, 1.2, 4.0):
            beta1 = interval.beta_lo + overshoot * width
            a1 = beta1 * interval.m_beta + orthogonal_to(interval.m_beta, rng)
            a_star = finite_selective_backprojection(a0, a1, interval)
            assert a_star is not None
            J_p, J_m = direct_phase_jacobians(F, a_star, c_p, n)
            assert J_p > 0.0 and J_m > 0.0
            margin = min(
                interval.beta_of(a_star) - interval.beta_lo,
                interval.beta_hi - interval.beta_of(a_star),
            )
            assert margin > 0.0


@pytest.mark.unit
def test_orthogonal_component_survives_an_arbitrary_step() -> None:
    """Same claim as above, off the fixtures: random ``a₀``, ``a₁``, geometry."""
    rng = np.random.default_rng(31337)
    for _ in range(32):
        F, c_p, n = random_admissible_state(rng)
        interval = finite_beta_interval(F, c_p, n)
        width = interval.beta_hi - interval.beta_lo
        a0 = (interval.beta_lo + 0.5 * width) * interval.m_beta + orthogonal_to(
            interval.m_beta, rng
        )
        a1 = (interval.beta_hi + rng.uniform(0.1, 3.0) * width) * interval.m_beta
        a1 = a1 + orthogonal_to(interval.m_beta, rng)
        a_star = finite_selective_backprojection(a0, a1, interval)
        m = interval.m_beta
        perp = np.eye(3) - np.outer(m, m)
        np.testing.assert_allclose(perp @ a_star, perp @ a1, rtol=0.0, atol=EXACT_ATOL)


@pytest.mark.unit
def test_active_component_lands_exactly_on_the_interval_midpoint() -> None:
    """``β* = (β₀ + β_c)/2`` with ``β_c`` the violated bound."""
    rng = np.random.default_rng(8675309)
    for _ in range(32):
        F, c_p, n = random_admissible_state(rng)
        interval = finite_beta_interval(F, c_p, n)
        width = interval.beta_hi - interval.beta_lo
        beta0 = interval.beta_lo + rng.uniform(0.1, 0.9) * width
        a0 = beta0 * interval.m_beta + orthogonal_to(interval.m_beta, rng)

        # Includes a violation of only 1e-9 relative: the midpoint rule must
        # hold for a hair over the bound, not just for a gross overshoot.
        for beta1, beta_c in (
            (interval.beta_lo - rng.uniform(0.01, 2.0) * width, interval.beta_lo),
            (interval.beta_hi + rng.uniform(0.01, 2.0) * width, interval.beta_hi),
            (interval.beta_lo * (1.0 + 1e-9), interval.beta_lo),
            (interval.beta_hi * (1.0 + 1e-9), interval.beta_hi),
        ):
            a1 = beta1 * interval.m_beta + orthogonal_to(interval.m_beta, rng)
            a_star = finite_selective_backprojection(a0, a1, interval)
            assert a_star is not None
            assert interval.beta_of(a_star) == pytest.approx(
                0.5 * (beta0 + beta_c), rel=1e-12, abs=EXACT_ATOL
            )


@pytest.mark.unit
def test_an_interior_or_nonfinite_trial_is_not_projected() -> None:
    """``None`` means "no correction applied", and it must mean only that."""
    rng = np.random.default_rng(2718281)
    F, c_p, n = random_admissible_state(rng)
    interval = finite_beta_interval(F, c_p, n)
    width = interval.beta_hi - interval.beta_lo
    a0 = (interval.beta_lo + 0.5 * width) * interval.m_beta

    for t in (0.01, 0.5, 0.99):
        a1 = (interval.beta_lo + t * width) * interval.m_beta + orthogonal_to(interval.m_beta, rng)
        assert finite_selective_backprojection(a0, a1, interval) is None

    for bad in (np.nan, np.inf, -np.inf):
        assert finite_selective_backprojection(a0, np.array([bad, 0.0, 0.0]), interval) is None


@pytest.mark.unit
def test_the_projection_evaluates_no_constituent_law() -> None:
    """The projection evaluates no law, shown in two independent ways."""
    for func in (finite_selective_backprojection, cb._selective_backprojection):
        params = set(inspect.signature(func).parameters)
        assert not any("law" in p for p in params), (func.__name__, params)

    law_plus, law_minus = CountingLaw(), CountingLaw()
    result = eval_composite_pair(
        OVERSHOOT_CASE["F_bar"],
        OVERSHOOT_CASE["c_plus"],
        OVERSHOOT_CASE["normal_xyz"],
        None,
        law_plus,
        law_minus,
        None,
    )
    assert result.converged
    expected = 2 * (result.iterations + 1)  # stress + tangent per residual eval
    assert law_plus.calls == expected
    assert law_minus.calls == expected


# ---------------------------------------------------------------------------
# Integration into the Newton loop
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(("label", "case", "bound"), OVERSHOOT_CASES)
def test_naive_newton_fails_where_the_projection_converges(
    label: str, case: dict, bound: str
) -> None:
    """The naive-vs-projected pair on a law-derived overshoot."""
    naive = solve_overshoot(case, selective_backprojection=False)
    assert not naive.converged
    assert naive.failure_reason == FINITE_LOCAL_FAILURE_REASONS["nonpositive_phase_J"]
    assert naive.iterations == 1
    assert naive.backprojection_count == 0
    assert np.all(np.isnan(naive.P_eff))
    assert np.all(np.isnan(naive.A_eff_flat81))

    projected = solve_overshoot(case)
    assert projected.converged
    assert projected.failure_reason == FINITE_LOCAL_FAILURE_REASONS["none"]
    assert projected.backprojection_count >= 1
    assert projected.J_plus > 0.0 and projected.J_minus > 0.0
    assert projected.residual_norm <= projected.tolerance_used
    assert np.all(np.isfinite(projected.P_eff))
    assert np.all(np.isfinite(projected.A_eff_flat81))

    # The converged point is an equilibrium in its own right: restarted from
    # it, the solver needs no step and no projection.
    law_plus, law_minus = overshoot_laws(case)
    restarted = eval_composite_pair(
        case["F_bar"],
        case["c_plus"],
        case["normal_xyz"],
        projected.a,
        law_plus,
        law_minus,
        None,
    )
    assert restarted.converged
    assert restarted.iterations == 0
    assert restarted.backprojection_count == 0
    np.testing.assert_allclose(restarted.a, projected.a, rtol=0.0, atol=0.0)

    interval, _ = overshoot_interval(case)
    naive_beta = interval.beta_of(naive.a)
    if bound == "lo":
        assert naive_beta < interval.beta_lo
    else:
        assert naive_beta > interval.beta_hi


@pytest.mark.unit
@pytest.mark.parametrize(("label", "case", "bound"), OVERSHOOT_CASES)
def test_projection_activates_on_both_interval_bounds(
    label: str, case: dict, bound: str, monkeypatch
) -> None:
    """The lower *and* the upper bound are exercised."""
    spy = _ProjectionSpy()
    spy.install(monkeypatch)
    result = solve_overshoot(case)
    assert result.converged
    assert result.backprojection_count == len(spy.calls) >= 1

    for call in spy.calls:
        interval = call["interval"]
        if bound == "lo":
            assert call["beta1"] <= interval.beta_lo
            beta_c = interval.beta_lo
        else:
            assert call["beta1"] >= interval.beta_hi
            beta_c = interval.beta_hi
        assert interval.contains(call["beta0"])
        assert call["beta_star"] == pytest.approx(
            0.5 * (call["beta0"] + beta_c), rel=1e-12, abs=EXACT_ATOL
        )
        assert interval.contains(call["beta_star"])


@pytest.mark.unit
@pytest.mark.parametrize(("label", "case", "bound"), OVERSHOOT_CASES)
def test_no_accepted_iterate_has_a_nonpositive_phase_jacobian(
    label: str, case: dict, bound: str
) -> None:
    """No accepted iterate has ``J^± ≤ 0`` — replayed over **every** accepted iterate."""
    law_plus, law_minus = overshoot_laws(case)
    full = solve_overshoot(case)
    assert full.converged
    n = case["normal_xyz"] / np.linalg.norm(case["normal_xyz"])

    seen = 0
    for k in range(1, full.iterations + 1):
        step = eval_composite_pair(
            case["F_bar"],
            case["c_plus"],
            case["normal_xyz"],
            None,
            law_plus,
            law_minus,
            LocalSolverOptions(max_iter=k),
        )
        J_p, J_m = direct_phase_jacobians(case["F_bar"], step.a, case["c_plus"], n)
        assert J_p > 0.0 and J_m > 0.0, (k, J_p, J_m)
        seen += 1
    assert seen == full.iterations
    J_p, J_m = direct_phase_jacobians(case["F_bar"], full.a, case["c_plus"], n)
    assert J_p > 0.0 and J_m > 0.0


@pytest.mark.unit
@pytest.mark.parametrize("name", CROSSING_FIXTURES)
def test_crossing_fixtures_still_converge_without_a_projection(name: str) -> None:
    """The crossing fixtures are *algebra* fixtures, and stay that way."""
    result = solve_fixture(name)
    assert result.converged
    assert result.backprojection_count == 0


@pytest.mark.unit
@pytest.mark.parametrize("name", BENIGN_FIXTURES + CROSSING_FIXTURES)
def test_disabling_the_projection_reproduces_the_benign_results_bitwise(
    name: str,
) -> None:
    """Where the projection never activates, enabling it changes nothing — bit for bit."""
    with pytest.warns(UserWarning, match="diagnostic/test setting"):
        options = LocalSolverOptions(selective_backprojection=False)
    unprojected = solve_fixture(name, options=options)
    projected = solve_fixture(name)

    assert projected.converged == unprojected.converged
    assert projected.failure_reason == unprojected.failure_reason
    assert projected.iterations == unprojected.iterations
    assert projected.backprojection_count == unprojected.backprojection_count == 0
    for member in ("a", "F_plus", "F_minus", "P_plus", "P_minus", "P_eff"):
        np.testing.assert_array_equal(
            getattr(projected, member), getattr(unprojected, member), err_msg=member
        )
    np.testing.assert_array_equal(projected.A_eff_flat81, unprojected.A_eff_flat81)
    assert projected.J_plus == unprojected.J_plus
    assert projected.J_minus == unprojected.J_minus
    assert projected.residual_norm == unprojected.residual_norm
    assert projected.tolerance_used == unprojected.tolerance_used


@pytest.mark.unit
def test_a_projection_that_stays_inadmissible_reuses_nonpositive_phase_j(
    monkeypatch,
) -> None:
    """The post-projection recheck reports code 4, not a sixth code."""
    spy = _ProjectionSpy()
    spy.install(
        monkeypatch,
        replacement=lambda a0, a1, interval: 2.0 * interval.beta_hi * interval.m_beta,
    )
    result = solve_overshoot(OVERSHOOT_CASE)
    assert not result.converged
    assert (
        result.failure_reason
        == FINITE_LOCAL_FAILURE_REASONS[POST_PROJECTION_FAILURE_REASON]
        == FAILURE_REASON_CODES["nonpositive_phase_J"]
    )
    assert result.backprojection_count == 1
    assert result.J_minus <= 0.0
    assert np.all(np.isnan(result.P_eff))


@pytest.mark.unit
def test_a_rank_deficient_acoustic_tensor_reports_singular_k() -> None:
    """Reason code ``singular_K`` (2), from a genuinely singular ``K_lam``."""
    s = SINGULAR_K_CASE["stretch"]
    law = singular_k_law()
    F_bar = s * np.eye(3)
    n = SINGULAR_K_CASE["normal_xyz"]
    c_p = SINGULAR_K_CASE["c_plus"]

    K_lam = cb.finite_laminate_jacobian(
        law.tangent_pk1_flat81(F_bar), law.tangent_pk1_flat81(F_bar), c_p, n
    )
    assert abs(float(np.linalg.det(K_lam))) <= 1e-12 * float(np.linalg.norm(K_lam) ** 3)
    assert cb._jacobian_is_singular_host(K_lam)

    result = eval_composite_pair(F_bar, c_p, n, None, law, law, None)
    assert not result.converged
    assert result.failure_reason == FINITE_LOCAL_FAILURE_REASONS["singular_K"]
    assert result.iterations == 0
    assert result.backprojection_count == 0
    assert np.all(np.isnan(result.A_eff_flat81))
    # The macro state itself is fine: this is a constitutive loss of
    # ellipticity, not a bad boxel geometry.
    assert float(np.linalg.det(F_bar)) > 0.0
    assert result.J_plus > 0.0 and result.J_minus > 0.0


@pytest.mark.unit
def test_overshoot_swap_reflects_the_interval_and_keeps_the_solution() -> None:
    """Under the complete phase swap the interval reflects through zero while ``a``, ``P̄`` and ``A_eff`` are unchanged."""
    lower, _ = overshoot_interval(OVERSHOOT_CASE)
    upper, _ = overshoot_interval(OVERSHOOT_CASE_SWAPPED)
    assert upper.beta_lo == pytest.approx(-lower.beta_hi, rel=RTOL)
    assert upper.beta_hi == pytest.approx(-lower.beta_lo, rel=RTOL)
    np.testing.assert_allclose(upper.m_beta, -lower.m_beta, rtol=RTOL, atol=ATOL)

    low_res = solve_overshoot(OVERSHOOT_CASE)
    up_res = solve_overshoot(OVERSHOOT_CASE_SWAPPED)
    np.testing.assert_allclose(up_res.a, low_res.a, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(up_res.P_eff, low_res.P_eff, rtol=RTOL, atol=ATOL)
    np.testing.assert_allclose(up_res.A_eff_flat81, low_res.A_eff_flat81, rtol=RTOL, atol=ATOL)
    assert up_res.backprojection_count == low_res.backprojection_count
    assert up_res.J_plus == pytest.approx(low_res.J_minus, rel=RTOL)
    assert up_res.J_minus == pytest.approx(low_res.J_plus, rel=RTOL)


@pytest.mark.unit
def test_seed_admissibility_uses_the_beta_interval() -> None:
    """A warm-start seed with ``a·m_β`` outside ``(β_lo, β_hi)`` is reset to zero."""
    case = fixture_case("moderate_contrast")
    n = case["normal_xyz"] / np.linalg.norm(case["normal_xyz"])
    interval = finite_beta_interval(case["F_bar"], case["c_plus"], n)
    perp = 0.1 * interval.beta_hi * np.array([interval.m_beta[1], -interval.m_beta[0], 0.0])

    inside = 0.9 * interval.beta_hi * interval.m_beta + perp
    outside = 1.05 * interval.beta_hi * interval.m_beta + perp
    assert interval.is_admissible(inside)
    assert not interval.is_admissible(outside)

    kept = cb._finite_seed(inside, case["F_bar"], case["c_plus"], n, warm_start=True)
    reset = cb._finite_seed(outside, case["F_bar"], case["c_plus"], n, warm_start=True)
    np.testing.assert_array_equal(kept, inside)
    np.testing.assert_array_equal(reset, np.zeros(3))

    # Both still converge to the same equilibrium — the seed is a warm
    # start, never history. They stop at slightly
    # different points *inside* the convergence ball, so the agreement is at the
    # convergence level, not at f64 identity.
    from_inside = solve_fixture("moderate_contrast", a_seed=inside)
    from_zero = solve_fixture("moderate_contrast", a_seed=outside)
    assert from_inside.converged and from_zero.converged
    assert from_inside.backprojection_count == from_zero.backprojection_count == 0
    np.testing.assert_allclose(from_inside.a, from_zero.a, rtol=1e-7, atol=1e-12)
    np.testing.assert_allclose(from_inside.P_eff, from_zero.P_eff, rtol=1e-9, atol=1e-11)
