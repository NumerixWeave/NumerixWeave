"""``evaluate_common_certificate`` gates and ``validate_physical_commit`` binding."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from tifft.Sim_managers.strategies.energy_certificates import (
    ENERGY_OUTCOME_STATUSES,
    EnergyAcceptanceTolerances,
    PhysicalCertificateInput,
    evaluate_common_certificate,
    validate_physical_commit,
)
from tifft.Sim_managers.strategies.incremental_energy import (
    AcceptedAnchor,
    DeviceStateHandle,
    EnergyCertificate,
    EnergyEvaluation,
    EnergyToken,
)
from tisolvers.utils import EnergyVectorSpace


def _tolerances() -> EnergyAcceptanceTolerances:
    return EnergyAcceptanceTolerances(
        mechanical_rms=1.0e-6,
        damage_max=1.0e-5,
        damage_rms=1.0e-6,
        local_kkt=1.0e-8,
        traction=1.0e-7,
        kinematic=1.0e-10,
        bound=1.0e-12,
        compatibility=1.0e-11,
        repeat_objective=1.0e-12,
        repeat_gradient_rms=1.0e-10,
        movement_rms=1.0e-14,
    )


def _passing_input() -> PhysicalCertificateInput:
    return PhysicalCertificateInput(
        mechanical_residual=np.array(
            (
                np.eye(3) * 2.0e-8,
                np.eye(3) * -1.0e-8,
                np.zeros((3, 3)),
                np.zeros((3, 3)),
            )
        ),
        voxel_weights=np.array((1.0, 2.0, 3.0, 4.0)),
        damage=np.array((0.2, 0.4, 0.6, 0.8)),
        damage_residual=np.array((2.0e-8, -1.0e-8, 1.0e-8, -2.0e-8)),
        lower_bound=np.array((0.1, 0.2, 0.3, 0.4)),
        upper_bound=np.ones(4),
        damage_scale=1.0,
        local_kkt=np.array((1.0e-10, 2.0e-10)),
        local_traction=np.array((3.0e-10,)),
        local_kinematic=np.array((1.0e-12,)),
        compatibility_max=2.0e-13,
        mechanical_mean_max=3.0e-13,
        repeat_objective_error=2.0e-14,
        repeat_gradient_rms=3.0e-12,
        repeat_branch_matches=True,
        repeat_local_valid=True,
        movement_rms=1.0e-5,
        legacy_residual_max=8.0,
        raw_cap_diagnostic_max=11.0,
    )


def test_passing_common_state_reports_governing_and_comparison_diagnostics() -> None:
    result = evaluate_common_certificate(_passing_input(), _tolerances())
    assert result.passed and result.status == "accepted"
    assert all(result.gates.values())
    assert result.diagnostics["legacy_model_comparison_residual_max"] == 8.0
    assert result.diagnostics["raw_cap_model_comparison_max"] == 11.0
    assert {"accepted", "physical_gate_failed", "nonfinite", "stationary_unstable"} <= (
        ENERGY_OUTCOME_STATUSES
    )


@pytest.mark.parametrize(
    ("gate", "changes"),
    (
        ("mechanical", {"mechanical_residual": np.full((4, 3, 3), 2.0e-6)}),
        ("damage_max", {"damage_residual": np.full(4, 2.0e-5)}),
        ("damage_rms", {"damage_residual": np.full(4, 2.0e-6)}),
        ("local_kkt", {"local_kkt": np.array((2.0e-8,))}),
        ("local_traction", {"local_traction": np.array((2.0e-7,))}),
        ("local_kinematic", {"local_kinematic": np.array((2.0e-10,))}),
        ("compatibility", {"compatibility_max": 2.0e-11}),
        ("repeat_objective", {"repeat_objective_error": 2.0e-12}),
        ("repeat_gradient", {"repeat_gradient_rms": 2.0e-10}),
        ("repeat_branch", {"repeat_branch_matches": False}),
        ("repeat_local", {"repeat_local_valid": False}),
        ("movement", {"movement_rms": 0.0}),
    ),
)
def test_each_named_gate_can_veto_physical_acceptance(gate, changes) -> None:
    result = evaluate_common_certificate(replace(_passing_input(), **changes), _tolerances())
    assert not result.passed
    assert result.status == "physical_gate_failed"
    assert result.gates[gate] is False


def test_raw_bounds_and_nonfinite_values_fail_before_natural_map_projection() -> None:
    out_of_box = replace(_passing_input(), damage=np.array((-0.1, 0.4, 0.6, 0.8)))
    result = evaluate_common_certificate(out_of_box, _tolerances())
    assert not result.passed and not result.gates["bounds"]
    assert result.diagnostics["bound_violation_max"] == pytest.approx(0.2)

    nonfinite = replace(_passing_input(), damage=np.array((np.nan, 0.4, 0.6, 0.8)))
    result = evaluate_common_certificate(nonfinite, _tolerances())
    assert result.status == "nonfinite"
    assert result.gates == {"finite": False}


def test_all_damage_fixed_does_not_bypass_mechanical_gate() -> None:
    base = _passing_input()
    fixed = replace(
        base,
        lower_bound=base.damage.copy(),
        upper_bound=base.damage.copy(),
        damage_residual=np.full(4, 1.0e4),
        mechanical_residual=np.full((4, 3, 3), 5.0e-6),
    )
    result = evaluate_common_certificate(fixed, _tolerances())
    assert result.diagnostics["damage_natural_map_max"] == 0.0
    assert result.gates["damage_max"] and result.gates["damage_rms"]
    assert not result.gates["mechanical"]
    assert not result.passed


def test_mechanical_certificate_uses_weighted_frobenius_rms() -> None:
    residual = np.zeros((4, 3, 3))
    residual[0] = np.eye(3) * 2.0e-6
    data = replace(_passing_input(), mechanical_residual=residual)
    result = evaluate_common_certificate(data, _tolerances())
    expected = np.sqrt(
        data.voxel_weights[0] * np.sum(residual[0] ** 2) / np.sum(data.voxel_weights)
    )
    assert result.diagnostics["mechanical_residual_rms"] == pytest.approx(expected)
    assert expected > np.sqrt(np.mean(residual**2))


def _binding_objects(anchor_id="accepted-4", history_generation=4):
    space = EnergyVectorSpace(
        layout_id="commit-grid",
        metric_id="metric",
        voxel_weights_id="weights",
        tensor_convention="symmetric_tensor_3x3",
        strain_scale=1.0e-3,
        energy_density_scale=10.0,
    )
    token = EnergyToken(
        attempt=2,
        generation=3,
        model_id="V1",
        anchor_id=anchor_id,
        store_namespace="energy-store",
        anchor_history_generation=history_generation,
        vector_space=space,
    )

    def handle(identity, role, generation):
        return DeviceStateHandle(
            identity=identity,
            generation=generation,
            model_id="V1",
            vector_space=space,
            store_namespace="energy-store",
            anchor_id=anchor_id,
            anchor_history_generation=history_generation,
            role=role,
        )

    candidate = handle("candidate", "candidate_snapshot", 3)
    base = handle("base", "base_snapshot", history_generation)
    evaluation = EnergyEvaluation(
        token,
        9,
        candidate,
        base,
        1.0,
        {},
        None,
        True,
        "branch",
        {},
    )
    certificate = EnergyCertificate(
        token,
        9,
        candidate,
        base,
        True,
        "accepted",
        {},
    )
    history = handle("history", "accepted_history", history_generation)
    anchor = AcceptedAnchor(
        anchor_id,
        "V1",
        space,
        "energy-store",
        "accepted-3",
        history_generation,
        {"interface": history},
    )
    return evaluation, certificate, anchor


def test_commit_requires_exact_evaluation_certificate_and_history_anchor() -> None:
    evaluation, certificate, anchor = _binding_objects()
    validate_physical_commit(evaluation, certificate, anchor)

    _other_evaluation, _other_certificate, wrong_anchor = _binding_objects("accepted-other", 4)
    with pytest.raises(ValueError, match="history anchor"):
        validate_physical_commit(evaluation, certificate, wrong_anchor)

    failed = replace(certificate, passed=False, status="physical_gate_failed")
    with pytest.raises(ValueError, match="passing common certificate"):
        validate_physical_commit(evaluation, failed, anchor)


@pytest.mark.parametrize("value", (None, float("nan"), float("inf"), -float("inf"), 1.0e200))
def test_optional_comparison_values_never_change_variational_gate(value):
    baseline = evaluate_common_certificate(_passing_input(), _tolerances())
    result = evaluate_common_certificate(
        replace(_passing_input(), legacy_residual_max=value, raw_cap_diagnostic_max=value),
        _tolerances(),
    )
    assert result.passed == baseline.passed
    assert result.status == baseline.status
    assert result.gates == baseline.gates
    assert result.diagnostics["raw_finite"] == 1.0
    assert result.diagnostics["raw_cap_model_comparison_max_available"] == float(value is not None)
    assert result.diagnostics["raw_cap_model_comparison_max_finite"] == float(
        value is not None and np.isfinite(value)
    )
    invalid = evaluate_common_certificate(
        replace(_passing_input(), damage=np.full(4, np.nan), legacy_residual_max=value),
        _tolerances(),
    )
    assert invalid.status == "nonfinite"
