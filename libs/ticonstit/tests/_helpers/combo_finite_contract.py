"""Frozen contracts for the finite-strain composite boxel.

This module holds the API, solver options, failure reason codes and fixture
capability tags that the finite-strain composite-boxel local solve and its
tests are checked against. It does not implement the local solve.

Fixture rule: oracle strength and discrimination power are anti-correlated.
The fixture with the cleanest analytic answer is the most symmetric, and that
symmetry is what makes lookalike operators coincide. Every fixture therefore
states its *intentional degeneracy* and the set of quantities it is allowed to
certify; :func:`requires` refuses the rest.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

FIXTURE_ROOT = Path(__file__).resolve().parents[1] / "_fixtures" / "composite_boxel_finite"

# ---------------------------------------------------------------------------
# Frozen local solver options
# ---------------------------------------------------------------------------

#: Defaults of the ``CompositeBoxel.local_solver`` YAML block.
#: Every value is overridable per pair descriptor; these are what a deck
#: that omits the block gets.
FROZEN_LOCAL_SOLVER: dict[str, float | int | bool] = {
    "rel_tol": 1.0e-10,
    "abs_tol": 0.0,
    "max_iter": 20,
    "warm_start": True,
    "selective_backprojection": True,
}

#: Keys the ``local_solver`` block accepts. Anything else is a schema error.
LOCAL_SOLVER_KEYS: frozenset[str] = frozenset(FROZEN_LOCAL_SOLVER)

#: ``f64`` only: f32 loses the determinant margin.
FROZEN_DTYPE: str = "f64"


def local_tolerance(
    t_plus_norm: float,
    t_minus_norm: float,
    sigma0: float,
    *,
    rel_tol: float = FROZEN_LOCAL_SOLVER["rel_tol"],  # type: ignore[assignment]
    abs_tol: float = FROZEN_LOCAL_SOLVER["abs_tol"],  # type: ignore[assignment]
) -> float:
    """Frozen local convergence threshold.

    A local step is converged when ``‖r‖₂ ≤ abs_tol + rel_tol·max(‖t⁺‖₂,
    ‖t⁻‖₂, σ₀)`` with ``t^± = P^± n``. ``σ₀`` only ever acts as a
    **floor**: it keeps the criterion finite when both phase tractions
    are near zero (``F̄ ≈ I``), where a purely relative test would demand
    an unreachable residual.
    """
    scale = max(float(t_plus_norm), float(t_minus_norm), float(sigma0))
    return float(abs_tol) + float(rel_tol) * scale


def reference_stress_scale_isotropic(lam: float, mu: float) -> float:
    """Frozen per-law stress scale ``σ₀ = λ + 2μ``.

    The P-wave (longitudinal) modulus: the largest eigenvalue of the
    isotropic small-strain stiffness, strictly positive for any admissible
    ``(λ, μ)``, and stress-dimensioned. Chosen over ``μ`` alone so a
    nearly-incompressible constituent (``λ ≫ μ``) does not get a floor
    orders of magnitude below its own tractions.

    Any stateless law admitted by the compatibility gate must expose an
    equivalent strictly-positive ``reference_stress_scale()``; the gate
    rejects laws that do not.
    """
    scale = float(lam) + 2.0 * float(mu)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"non-positive reference stress scale from lam={lam}, mu={mu}")
    return scale


def pair_reference_stress_scale(sigma0_plus: float, sigma0_minus: float) -> float:
    """Frozen pair scale ``σ₀ = max(σ₀⁺, σ₀⁻)``.

    ``max`` and not ``min``/mean: the floor should represent the stiffest
    response the pair can produce, so a soft phase cannot drag the floor
    below the stress level the stiff phase actually carries.
    """
    return max(
        reference_stress_scale_check(sigma0_plus),
        reference_stress_scale_check(sigma0_minus),
    )


def reference_stress_scale_check(value: float) -> float:
    value_f = float(value)
    if not np.isfinite(value_f) or value_f <= 0.0:
        raise ValueError(f"reference stress scale must be finite and positive: {value}")
    return value_f


# ---------------------------------------------------------------------------
# Frozen failure reason codes
# ---------------------------------------------------------------------------

#: ``failure_reason[k]`` (int32) code table. ``0`` means "no failure"; the
#: remaining codes are exactly the five names in
#: :data:`FAILED_SOLVE_REASON_NAMES`, in that order.
FAILURE_REASON_CODES: dict[str, int] = {
    "none": 0,
    "max_iter": 1,
    "singular_K": 2,
    "nonpositive_macro_J": 3,
    "nonpositive_phase_J": 4,
    "nonfinite_input": 5,
}

#: Reason names for a *failed* local solve.
FAILED_SOLVE_REASON_NAMES: tuple[str, ...] = (
    "max_iter",
    "singular_K",
    "nonpositive_macro_J",
    "nonpositive_phase_J",
    "nonfinite_input",
)

#: The post-projection ``J^±`` recheck fails loudly. That failure is *not* a
#: sixth code: it reuses ``nonpositive_phase_J``.
POST_PROJECTION_FAILURE_REASON: str = "nonpositive_phase_J"


# ---------------------------------------------------------------------------
# Frozen local API and field names
# ---------------------------------------------------------------------------

#: Positional signature of the local entry point.
LOCAL_API_ARGS: tuple[str, ...] = (
    "F_bar",
    "c_plus",
    "normal_xyz",
    "a_seed",
    "law_plus",
    "law_minus",
    "options",
)

#: Fields the local solve returns. ``P_eff``/``A_eff_flat81`` are what the
#: pair caches store (``P_cache``/``K4_cache``).
LOCAL_RESULT_FIELDS: tuple[str, ...] = (
    "converged",
    "failure_reason",
    "iterations",
    "backprojection_count",
    "a",
    "F_plus",
    "F_minus",
    "P_plus",
    "P_minus",
    "J_plus",
    "J_minus",
    "P_eff",
    "A_eff_flat81",
    "residual_norm",
    "tolerance_used",
)

#: Compact per-pair-domain runtime fields, ordered exactly like
#: ``domain.voxel_indices``.
PAIR_DOMAIN_FIELDS: tuple[str, ...] = (
    "c_plus",
    "normal_xyz",
    "a_cache",
    "P_cache",
    "K4_cache",
    "local_iterations",
    "local_converged",
    "backprojection_count",
    "failure_reason",
)

#: Optional scattered output fields. Distinct from the compact runtime names
#: above on purpose: the ``combo_`` prefix keeps them unambiguous in output
#: files.
OUTPUT_DIAGNOSTIC_FIELDS: tuple[str, ...] = (
    "combo_local_iterations",
    "combo_backprojection_count",
    "combo_local_converged",
    "combo_failure_reason",
    "combo_a",
    "combo_J_plus",
    "combo_J_minus",
)

#: ``a_cache`` semantics, as an ordered rule list: the warm start is never
#: physical history.
CACHE_WARM_START_RULES: tuple[str, ...] = (
    "initialize to zero",
    "update after every successful local solve",
    "a stale value is acceptable: the local solver re-equilibrates it",
    "reset to zero if inadmissible for the current F_bar",
    "never commit as constitutive history",
    "include in transaction rollback only if a test requires bitwise replay",
)


def flat_r4_index(i: int, j: int, k: int, ell: int) -> int:
    """Frozen R4 flat index ``i·27 + j·9 + k·3 + l``."""
    return i * 27 + j * 9 + k * 3 + ell


def d_matrix_from_normal(normal_unit: np.ndarray) -> np.ndarray:
    """Frozen ``D_{iJ,p} = δ_{ip} n_J`` as a 9×3 matrix.

    Row index is ``3i + J`` — the same ``vec(F)_{3i+J} = F_{iJ}`` row-major
    convention the workspace uses for general second-order tensors. The
    literal 9×3 matrix printed in the paper must not be transcribed
    without this reconciliation.
    """
    n = np.asarray(normal_unit, dtype=np.float64).reshape(3)
    d = np.zeros((9, 3), dtype=np.float64)
    for i in range(3):
        for jj in range(3):
            d[3 * i + jj, i] = n[jj]
    return d


# ---------------------------------------------------------------------------
# Fixture capability matrix
# ---------------------------------------------------------------------------

FIXTURE_NAMES: tuple[str, ...] = (
    "identical_phases",
    "moderate_contrast",
    "high_contrast",
    "thin_plus",
    "thick_plus",
    "lower_bound_crossing",
    "upper_bound_crossing",
    "nonsymmetric_fbar",
    "pure_shear_paper",
    "invalid_macro_j",
)

CERTIFIES: dict[str, frozenset[str]] = {
    "identical_phases": frozenset(
        {"zero_jump_exactness", "average_F_identity", "average_J_identity"}
    ),
    "moderate_contrast": frozenset(
        {
            "general_local_solve",
            "residual_jacobian_fd",
            "effective_tangent_fd",
            "normal_reversal",
        }
    ),
    "high_contrast": frozenset(
        {"condensation_magnitude", "stiff_soft_separation", "residual_jacobian_fd"}
    ),
    "thin_plus": frozenset({"c_plus_asymmetry", "extreme_fraction_lower_interval"}),
    "thick_plus": frozenset(
        {
            "c_plus_asymmetry",
            "extreme_fraction_upper_interval",
            "complete_phase_swap",
        }
    ),
    "lower_bound_crossing": frozenset(
        {"projection_lower_bound", "orthogonal_preservation", "midpoint_rule"}
    ),
    "upper_bound_crossing": frozenset(
        {"projection_upper_bound", "orthogonal_preservation", "midpoint_rule"}
    ),
    "nonsymmetric_fbar": frozenset({"no_symmetrization", "transposed_fbar"}),
    "pure_shear_paper": frozenset({"isochoric_macro_J", "lame_parameterization"}),
    "invalid_macro_j": frozenset({"macro_J_rejection"}),
}

DEGENERACY: dict[str, str] = {
    "identical_phases": (
        "law⁺ ≡ law⁻, so a = 0 is the exact solution, r ≡ 0 at the seed and "
        "ΔA ≡ 0 — the whole condensation term of A_eff vanishes. A "
        "transposed, mis-signed or dropped condensation is INVISIBLE here. "
        "F̄ is diagonal and n = e_x, so index permutations also survive. "
        "This is the oracle, never the discriminator."
    ),
    "moderate_contrast": (
        "only 2× contrast in E, so ‖ΔA‖ is small and the condensation term "
        "is a modest correction; a sign error in it is O(ΔA²)-small. Use "
        "high_contrast for condensation magnitude. n = (2,1,2)/3 is exact "
        "in binary and fully 3-D."
    ),
    "high_contrast": (
        "c⁺ = 1/2 ⇒ 1/c⁺ = 1/c⁻ exactly, so swapping the two weights in "
        "F^± or K_lam is invisible. thin_plus/thick_plus carry that "
        "separation. 100× contrast in E makes the condensation term "
        "dominant."
    ),
    "thin_plus": (
        "n_x ≡ 0 exactly (a 2-D normal): a "
        "component-x error in the normal is invisible. The β interval is "
        "strongly asymmetric, |β_lo| = (1/64)/η ≪ β_hi = (63/64)/η."
    ),
    "thick_plus": (
        "the EXACT complete swap of thin_plus — (+,−,c⁺,n) ↔ (−,+,1−c⁺,−n) "
        "with the same F̄ — so it is not an independent geometry. It "
        "certifies the swap invariance itself, and inherits thin_plus's "
        "n_x ≡ 0 degeneracy."
    ),
    "lower_bound_crossing": (
        "the crossing trial step is prescribed fixture DATA, not produced "
        "by a constituent law. It certifies the projection ALGEBRA "
        "only; the frozen reference law's undamped Newton step does not "
        "leave the interval here (the law-derived overshoot pair covers "
        "that)."
    ),
    "upper_bound_crossing": (
        "same prescribed-trial-step caveat as lower_bound_crossing; "
        "identical geometry, so the two together separate only the bound "
        "SIDE, not the geometry."
    ),
    "nonsymmetric_fbar": (
        "F̄ ≠ F̄ᵀ with a non-trivial polar rotation, so a symmetrized or "
        "transposed F̄ is loud. But n = (1,1,1)/√3 has three equal "
        "components, so a permutation of n's components is INVISIBLE — "
        "every other fixture has distinct normal components."
    ),
    "pure_shear_paper": (
        "J̄ ≡ 1.0 exactly (isochoric) and F̄ is diagonal, so any volumetric "
        "term that only misbehaves at J ≠ 1 is invisible; n_z ≡ 0. "
        "Amplitude and moduli are in-repo choices, not Keshav et al. "
        "Table 5."
    ),
    "invalid_macro_j": (
        "a REJECTION fixture. det F̄ = −1 exactly — a clean reflection, not "
        "a near-singular matrix — so it certifies the sign gate only, "
        "never a near-singular tolerance. It carries no β interval and no "
        "admissibility samples because the macro-J pre-check must fail "
        "before q = F̄⁻ᵀn is ever formed."
    ),
}


class FixtureCapabilityError(AssertionError):
    """Test asked a fixture to certify a quantity it cannot discriminate."""


def requires(name: str, capability: str) -> None:
    """Raise if ``name`` is not tagged to certify ``capability``.

    Opt-in: a test that never calls ``requires()`` is not gated.
    """
    tagged = CERTIFIES.get(name)
    if tagged is None:
        raise FixtureCapabilityError(
            f"unknown finite combo fixture {name!r}; known: {sorted(CERTIFIES)}"
        )
    if capability not in tagged:
        why = DEGENERACY.get(name, "")
        raise FixtureCapabilityError(
            f"fixture {name!r} cannot certify {capability!r} "
            f"(certifies {sorted(tagged) or ['(none)']}). {why}"
        )


# ---------------------------------------------------------------------------
# Fixture loading
# ---------------------------------------------------------------------------


def load_expected(name: str) -> dict[str, Any]:
    if name not in CERTIFIES:
        raise FixtureCapabilityError(f"unknown finite combo fixture {name!r}")
    return json.loads((FIXTURE_ROOT / name / "expected.json").read_text(encoding="utf-8"))


def f_bar(record: dict[str, Any]) -> np.ndarray:
    return np.asarray(record["inputs"]["F_bar"], dtype=np.float64).reshape(3, 3)


def unit_normal(record: dict[str, Any]) -> np.ndarray:
    return np.asarray(record["derived"]["normal_unit_xyz"], dtype=np.float64).reshape(3)
