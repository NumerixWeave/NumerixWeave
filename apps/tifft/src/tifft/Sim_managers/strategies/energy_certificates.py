"""Physical acceptance certificates for the NW-ENERGY-01 route, on one assembled common state.

Pure classification: no solve, no bound change, no clipping, no history commit. Legacy
residuals and cap values are comparison diagnostics only, never part of the V0/V1 gate.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from tifft.Sim_managers.strategies.incremental_energy import (
    AcceptedAnchor,
    EnergyCertificate,
    EnergyEvaluation,
)

ENERGY_OUTCOME_STATUSES = frozenset(
    {
        "accepted",
        "budget_exhausted",
        "cauchy_model_failed",
        "energy_gradient_mismatch",
        "energy_resolution_limit",
        "first_order_only",
        "hessian_not_self_adjoint",
        "history_or_generation_changed",
        "incompatible_mechanical_space",
        "line_search_failed",
        "local_condensation_singular",
        "local_mixed_derivative_mismatch",
        "local_minimization_failed",
        "local_negative_curvature",
        "local_not_converged",
        "local_reduced_nonsmooth",
        "nonfinite",
        "physical_gate_failed",
        "possible_path_limit",
        "stationary_unstable",
        "stopped_by_budget",
        "trust_region_stalled",
        "unapproved_model",
    }
)


@dataclass(frozen=True)
class EnergyAcceptanceTolerances:
    mechanical_rms: float
    damage_max: float
    damage_rms: float
    local_kkt: float
    traction: float
    kinematic: float
    bound: float
    compatibility: float
    repeat_objective: float
    repeat_gradient_rms: float
    movement_rms: float

    def __post_init__(self) -> None:
        values = tuple(vars(self).values())
        if not all(math.isfinite(value) and value >= 0.0 for value in values):
            raise ValueError("energy acceptance tolerances must be finite and non-negative")


@dataclass(frozen=True)
class PhysicalCertificateInput:
    mechanical_residual: np.ndarray
    voxel_weights: np.ndarray
    damage: np.ndarray
    damage_residual: np.ndarray
    lower_bound: np.ndarray
    upper_bound: np.ndarray
    damage_scale: float
    local_kkt: np.ndarray
    local_traction: np.ndarray
    local_kinematic: np.ndarray
    compatibility_max: float
    mechanical_mean_max: float
    repeat_objective_error: float
    repeat_gradient_rms: float
    repeat_branch_matches: bool
    repeat_local_valid: bool
    movement_rms: float
    legacy_residual_max: float | None = None
    raw_cap_diagnostic_max: float | None = None


@dataclass(frozen=True)
class CommonCertificateResult:
    passed: bool
    status: str
    gates: Mapping[str, bool]
    diagnostics: Mapping[str, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "gates", MappingProxyType(dict(self.gates)))
        object.__setattr__(self, "diagnostics", MappingProxyType(dict(self.diagnostics)))


def _max_abs(value: np.ndarray) -> float:
    array = np.asarray(value, dtype=np.float64)
    return float(np.max(np.abs(array), initial=0.0))


def _weighted_rms(value: np.ndarray, weights: np.ndarray) -> float:
    array = np.asarray(value, dtype=np.float64)
    weight = np.asarray(weights, dtype=np.float64)
    if array.shape[: weight.ndim] != weight.shape:
        raise ValueError("certificate values and voxel weights have incompatible shapes")
    trailing = tuple(range(weight.ndim, array.ndim))
    squared = np.sum(array * array, axis=trailing) if trailing else array * array
    return float(np.sqrt(np.sum(weight * squared) / np.sum(weight)))


def evaluate_common_certificate(
    data: PhysicalCertificateInput,
    tolerances: EnergyAcceptanceTolerances,
) -> CommonCertificateResult:
    """Evaluate every physical gate on the same raw, unclipped candidate."""
    arrays = tuple(
        np.asarray(value, dtype=np.float64)
        for value in (
            data.mechanical_residual,
            data.voxel_weights,
            data.damage,
            data.damage_residual,
            data.lower_bound,
            data.upper_bound,
            data.local_kkt,
            data.local_traction,
            data.local_kinematic,
        )
    )
    (
        mechanical,
        weights,
        damage,
        damage_residual,
        lower,
        upper,
        local_kkt,
        local_traction,
        local_kinematic,
    ) = arrays
    if not (damage.shape == damage_residual.shape == lower.shape == upper.shape):
        raise ValueError("damage, residual, and fixed bounds must share one shape")

    scalar_values = (
        data.damage_scale,
        data.compatibility_max,
        data.mechanical_mean_max,
        data.repeat_objective_error,
        data.repeat_gradient_rms,
        data.movement_rms,
    )
    # see lesson L351
    comparison_diagnostics = {}
    for name, value in (
        ("legacy_model_comparison_residual_max", data.legacy_residual_max),
        ("raw_cap_model_comparison_max", data.raw_cap_diagnostic_max),
    ):
        comparison_diagnostics[f"{name}_available"] = float(value is not None)
        comparison_diagnostics[f"{name}_finite"] = float(
            value is not None and math.isfinite(float(value))
        )
        if value is not None:
            comparison_diagnostics[name] = abs(float(value))
    raw_finite = all(np.all(np.isfinite(array)) for array in arrays) and all(
        math.isfinite(float(value)) for value in scalar_values
    )
    if not raw_finite:
        return CommonCertificateResult(
            False,
            "nonfinite",
            {"finite": False},
            {"raw_finite": 0.0, **comparison_diagnostics},
        )
    if data.damage_scale <= 0.0:
        raise ValueError("damage natural-map scale must be finite and positive")
    if weights.shape != damage.shape or np.any(weights <= 0.0):
        raise ValueError("voxel weights must match damage and be strictly positive")
    if mechanical.shape != (*damage.shape, 3, 3):
        raise ValueError("mechanical residual must be a 3x3 tensor at every damage voxel")
    if np.any(lower > upper):
        raise ValueError("fixed damage lower bounds must not exceed upper bounds")

    # Raw bounds are checked before the projection used by the natural map.
    lower_violation = float(np.max(lower - damage, initial=0.0))
    upper_violation = float(np.max(damage - upper, initial=0.0))
    bound_violation = max(0.0, lower_violation, upper_violation)
    natural = damage - np.clip(
        damage - damage_residual / data.damage_scale,
        lower,
        upper,
    )
    mechanical_rms = _weighted_rms(mechanical, weights)
    natural_max = _max_abs(natural)
    natural_rms = _weighted_rms(natural, weights)
    local_kkt_max = _max_abs(local_kkt)
    traction_max = _max_abs(local_traction)
    kinematic_max = _max_abs(local_kinematic)
    compatibility_max = max(abs(data.compatibility_max), abs(data.mechanical_mean_max))

    diagnostics = {
        "raw_finite": 1.0,
        "bound_violation_max": bound_violation,
        "compatibility_max": compatibility_max,
        "mechanical_residual_rms": mechanical_rms,
        "damage_natural_map_max": natural_max,
        "damage_natural_map_rms": natural_rms,
        "local_kkt_max": local_kkt_max,
        "local_traction_max": traction_max,
        "local_kinematic_max": kinematic_max,
        "repeat_objective_error": abs(data.repeat_objective_error),
        "repeat_gradient_rms": data.repeat_gradient_rms,
        "repeat_branch_matches": 1.0 if data.repeat_branch_matches else 0.0,
        "repeat_local_valid": 1.0 if data.repeat_local_valid else 0.0,
        "movement_rms": data.movement_rms,
    }
    diagnostics.update(comparison_diagnostics)
    return evaluate_certificate_reductions(diagnostics, tolerances)


def evaluate_certificate_reductions(
    diagnostics: Mapping[str, float], tolerances: EnergyAcceptanceTolerances
) -> CommonCertificateResult:
    """Classify already-reduced host or device scalars with the identical physical gates."""
    components = (
        ("bounds", "bound_violation_max", tolerances.bound),
        ("compatibility", "compatibility_max", tolerances.compatibility),
        ("mechanical", "mechanical_residual_rms", tolerances.mechanical_rms),
        ("damage_max", "damage_natural_map_max", tolerances.damage_max),
        ("damage_rms", "damage_natural_map_rms", tolerances.damage_rms),
        ("local_kkt", "local_kkt_max", tolerances.local_kkt),
        ("local_traction", "local_traction_max", tolerances.traction),
        ("local_kinematic", "local_kinematic_max", tolerances.kinematic),
        ("repeat_objective", "repeat_objective_error", tolerances.repeat_objective),
        ("repeat_gradient", "repeat_gradient_rms", tolerances.repeat_gradient_rms),
    )
    values = [diagnostics[name] for _, name, _ in components]
    values.extend(
        diagnostics[name]
        for name in ("raw_finite", "repeat_branch_matches", "repeat_local_valid", "movement_rms")
    )
    if not all(math.isfinite(float(value)) and value >= 0.0 for value in values) or (
        diagnostics["raw_finite"] != 1.0
    ):
        return CommonCertificateResult(False, "nonfinite", {"finite": False}, diagnostics)
    gates = {"finite": True}
    gates.update({gate: diagnostics[name] <= tolerance for gate, name, tolerance in components})
    gates.update(
        {
            "repeat_branch": diagnostics["repeat_branch_matches"] == 1.0,
            "repeat_local": diagnostics["repeat_local_valid"] == 1.0,
            "movement": diagnostics["movement_rms"] > tolerances.movement_rms,
        }
    )
    passed = all(gates.values())
    return CommonCertificateResult(
        passed,
        "accepted" if passed else "physical_gate_failed",
        gates,
        diagnostics,
    )


def validate_physical_commit(
    evaluation: EnergyEvaluation,
    certificate: EnergyCertificate,
    anchor: AcceptedAnchor,
) -> None:
    """Fail closed before the load transaction commits accepted histories."""
    certificate.assert_matches(evaluation)
    token = evaluation.token
    if (
        token.anchor_id != anchor.identity
        or token.anchor_history_generation != anchor.history_generation
        or token.model_id != anchor.model_id
        or token.store_namespace != anchor.store_namespace
        or token.vector_space != anchor.vector_space
    ):
        raise ValueError("physical commit does not match the accepted history anchor")
    if not certificate.passed or certificate.status != "accepted":
        raise ValueError("physical commit requires a passing common certificate")
