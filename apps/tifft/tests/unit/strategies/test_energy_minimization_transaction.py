"""Transactional incremental-energy evaluation: immutable anchors/tokens/handles bound to one
evaluation generation, and ``TransactionalEnergyEvaluator`` restoring the accepted anchor around
every evaluation, Hessian freeze and certificate.
"""

from __future__ import annotations

from dataclasses import FrozenInstanceError, dataclass

import numpy as np
import pytest

from tifft.Sim_managers.strategies.energy_minimization import (
    CertificateAssembly,
    CurvatureAssembly,
    EnergyAssembly,
    LocalSettlement,
    LocalSettlementError,
    RepeatAssembly,
    TransactionalEnergyEvaluator,
)
from tifft.Sim_managers.strategies.incremental_energy import (
    AcceptedAnchor,
    CurvatureDiagnostic,
    DeviceStateHandle,
    EnergyCandidate,
    EnergyCertificate,
    EnergyEvaluation,
    EnergyLinearization,
    EnergyToken,
)
from tisolvers.utils import EnergyBlockNorms, EnergyBlockVector, EnergyVectorSpace


def _space() -> EnergyVectorSpace:
    return EnergyVectorSpace(
        layout_id="transaction-grid",
        metric_id="volume_weighted_frobenius_rms_v1",
        voxel_weights_id="weights-accepted-4",
        tensor_convention="symmetric_tensor_3x3",
        strain_scale=1.0e-3,
        energy_density_scale=10.0,
    )


class _Block(EnergyBlockVector):
    def __init__(self, mechanical=None, damage=None) -> None:
        self.mechanical = np.zeros((2, 3, 3)) if mechanical is None else np.array(mechanical)
        self.damage = np.zeros(2) if damage is None else np.array(damage)
        self.space = _space()

    def copy_from(self, other):
        self.require_compatible(other)
        self.mechanical[...] = other.mechanical
        self.damage[...] = other.damage

    def zero(self):
        self.mechanical.fill(0.0)
        self.damage.fill(0.0)

    def axpy(self, alpha, other):
        self.require_compatible(other)
        self.mechanical += alpha * other.mechanical
        self.damage += alpha * other.damage

    def scale(self, alpha):
        self.mechanical *= alpha
        self.damage *= alpha

    def dot(self, other):
        self.require_compatible(other)
        return float(
            (np.sum(self.mechanical * other.mechanical) + np.sum(self.damage * other.damage)) / 2.0
        )

    def rms_norm(self):
        return self.dot(self) ** 0.5

    def block_max_norms(self):
        return EnergyBlockNorms(
            float(np.max(np.abs(self.mechanical))),
            float(np.max(np.abs(self.damage))),
        )

    def all_finite(self):
        return bool(np.isfinite(self.mechanical).all() and np.isfinite(self.damage).all())

    def project_mechanics(self):
        self.mechanical -= self.mechanical.mean(axis=0)

    def project_damage(self, lower, upper):
        np.clip(self.damage, lower, upper, out=self.damage)

    def apply_damage_mask(self, mask):
        self.damage *= mask


@dataclass
class _Snapshot:
    mechanical: np.ndarray
    damage: np.ndarray
    history: float
    objective: float
    gradient_mechanical: np.ndarray | None = None
    gradient_damage: np.ndarray | None = None


class _Backend:
    def __init__(self) -> None:
        self.accepted_mechanical = np.zeros((2, 3, 3))
        self.accepted_damage = np.array((0.1, 0.2))
        self.accepted_history = 7.0
        self.live_mechanical = self.accepted_mechanical.copy()
        self.live_damage = self.accepted_damage.copy()
        self.live_history = self.accepted_history
        self.seed = None
        self.gradient_mechanical = np.zeros_like(self.live_mechanical)
        self.gradient_damage = np.zeros_like(self.live_damage)
        self.snapshots: dict[str, _Snapshot] = {}
        self.settle_calls = 0
        self.global_mechanical_calls = 0
        self.global_sensitivity_calls = 0
        self.mutate_during_certificate = False
        self.repeat_calls = 0
        self.repeat_branch_matches = True
        self.repeat_local_valid = True
        self.repeat_local_status = "local_minimization_failed"
        self.lower = np.array((0.1, 0.2))
        self.upper = np.ones(2)

    def restore_anchor(self, anchor):
        self.live_mechanical[...] = self.accepted_mechanical
        self.live_damage[...] = self.accepted_damage
        self.live_history = self.accepted_history

    def restore_seed(self, seed):
        self.seed = np.array(seed, copy=True)

    def install_candidate(self, fields):
        self.live_mechanical[...] = fields.mechanical
        self.live_damage[...] = fields.damage

    def settle_local(self, *, tolerance):
        self.settle_calls += 1
        assert tolerance == pytest.approx(1.0e-10)
        local_value = float(np.sum(self.seed) + np.sum(self.live_mechanical) * 1.0e-2)
        return LocalSettlement(
            valid=True,
            status="converged",
            branch_signature=f"branch:{local_value:.12e}",
            certificates={"local_kkt": 0.25 * tolerance, "traction": 0.5 * tolerance},
        )

    def assemble(self, *, need_gradient):
        objective = 0.5 * float(np.sum(self.live_mechanical**2) + np.sum(self.live_damage**2))
        objective += 1.0e-3 * self.live_history
        if need_gradient:
            self.gradient_mechanical[...] = self.live_mechanical
            self.gradient_damage[...] = self.live_damage
        return EnergyAssembly(
            objective=objective,
            terms={
                "mechanical": 0.5 * float(np.sum(self.live_mechanical**2)),
                "damage": 0.5 * float(np.sum(self.live_damage**2)),
                "anchor_offset": 1.0e-3 * self.live_history,
            },
        )

    def capture_snapshot(self, *, identity, role, generation, token):
        gradient_mechanical = (
            self.gradient_mechanical.copy() if role == "gradient_snapshot" else None
        )
        gradient_damage = self.gradient_damage.copy() if role == "gradient_snapshot" else None
        objective = 0.5 * float(np.sum(self.live_mechanical**2) + np.sum(self.live_damage**2))
        objective += 1.0e-3 * self.live_history
        self.snapshots[identity] = _Snapshot(
            self.live_mechanical.copy(),
            self.live_damage.copy(),
            self.live_history,
            objective,
            gradient_mechanical,
            gradient_damage,
        )
        return DeviceStateHandle(
            identity=identity,
            generation=generation,
            model_id=token.model_id,
            vector_space=token.vector_space,
            store_namespace=token.store_namespace,
            anchor_id=token.anchor_id,
            anchor_history_generation=token.anchor_history_generation,
            role=role,
        )

    def restore_snapshot(self, handle):
        snap = self.snapshots[handle.identity]
        self.live_mechanical[...] = snap.mechanical
        self.live_damage[...] = snap.damage
        self.live_history = snap.history

    def stable_energy_change(self, base, trial):
        a = self.snapshots[base.identity]
        b = self.snapshots[trial.identity]
        return float(
            0.5 * np.sum((b.mechanical - a.mechanical) * (b.mechanical + a.mechanical))
            + 0.5 * np.sum((b.damage - a.damage) * (b.damage + a.damage))
        )

    def copy_gradient(self, out, gradient):
        snap = self.snapshots[gradient.identity]
        out.mechanical[...] = snap.gradient_mechanical
        out.damage[...] = snap.gradient_damage

    def damage_bounds(self, anchor):
        return self.lower, self.upper

    def freeze_factors(self, evaluation, *, identity):
        handle = DeviceStateHandle(
            identity=identity,
            generation=evaluation.evaluation_generation,
            model_id=evaluation.token.model_id,
            vector_space=evaluation.token.vector_space,
            store_namespace=evaluation.token.store_namespace,
            anchor_id=evaluation.token.anchor_id,
            anchor_history_generation=evaluation.token.anchor_history_generation,
            role="linearization_factors",
        )
        self.snapshots[identity] = _Snapshot(
            self.live_mechanical.copy(),
            self.live_damage.copy(),
            self.live_history,
            evaluation.objective,
        )
        return handle

    def apply_frozen_hessian(self, out, direction, factors):
        assert factors.identity in self.snapshots
        out.copy_from(direction)  # identity quadratic

    def repeat_evaluation(self, evaluation, *, tolerance):
        self.repeat_calls += 1
        local = self.settle_local(tolerance=tolerance)
        assembly = self.assemble(need_gradient=True)
        snap = self.snapshots[evaluation.gradient.identity]
        gradient_error = np.sqrt(
            np.mean((self.gradient_mechanical - snap.gradient_mechanical) ** 2)
            + np.mean((self.gradient_damage - snap.gradient_damage) ** 2)
        )
        return RepeatAssembly(
            objective_error=assembly.objective - evaluation.objective,
            gradient_rms=float(gradient_error),
            branch_matches=self.repeat_branch_matches
            and local.branch_signature == evaluation.branch_signature,
            local_valid=self.repeat_local_valid and local.valid,
            local_status=(
                local.status
                if not local.valid
                else self.repeat_local_status
                if not self.repeat_local_valid
                else "local_converged"
            ),
        )

    def assemble_certificate(self, evaluation, repeat):
        assert repeat.objective_error == pytest.approx(0.0)
        assert repeat.gradient_rms == pytest.approx(0.0)
        diagnostics = {
            "mechanical_rms": float(np.sqrt(np.mean(self.live_mechanical**2))),
            "damage_max": float(np.max(np.abs(self.live_damage))),
            "repeat_objective_error": abs(repeat.objective_error),
            "repeat_gradient_rms": repeat.gradient_rms,
        }
        if self.mutate_during_certificate:
            self.live_history = -99.0
            self.live_damage.fill(0.99)
        return CertificateAssembly(True, "accepted", diagnostics)

    def curvature_diagnostic(self, evaluation, *, budget):
        return CurvatureAssembly("no_negative_curvature_detected", 1.0, min(budget, 2))

    def mechanical_reequilibrate(self):
        self.global_mechanical_calls += 1
        raise AssertionError("global mechanical solve is forbidden inside evaluation")

    def sensitivity_solve(self):
        self.global_sensitivity_calls += 1
        raise AssertionError("global sensitivity solve is forbidden inside evaluation")


def _anchor() -> AcceptedAnchor:
    history = DeviceStateHandle(
        identity="history-7",
        generation=4,
        model_id="V1",
        vector_space=_space(),
        store_namespace="transaction-store",
        anchor_id="accepted-4",
        anchor_history_generation=4,
        role="accepted_history",
    )
    return AcceptedAnchor(
        identity="accepted-4",
        model_id="V1",
        vector_space=_space(),
        store_namespace="transaction-store",
        parent_identity="accepted-3",
        history_generation=4,
        histories={"interface": history},
    )


def _candidate(generation: int, value: float) -> EnergyCandidate:
    token = EnergyToken(
        attempt=8,
        generation=generation,
        model_id="V1",
        anchor_id="accepted-4",
        store_namespace="transaction-store",
        anchor_history_generation=4,
        vector_space=_space(),
    )
    mechanical = np.full((2, 3, 3), value)
    damage = np.array((0.1 + value, 0.2 + 0.5 * value))
    return EnergyCandidate(token, _Block(mechanical, damage))


def _evaluator(backend: _Backend) -> TransactionalEnergyEvaluator:
    return TransactionalEnergyEvaluator(
        backend,
        model_id="V1",
        store_namespace="transaction-store",
        vector_space=_space(),
        local_tolerance=1.0e-10,
    )


def test_repeated_and_reordered_siblings_restore_identical_anchor_and_seed() -> None:
    backend = _Backend()
    evaluator = _evaluator(backend)
    anchor = _anchor()
    first = evaluator.evaluate(_candidate(1, 0.03), anchor=anchor, seed=np.array((1.0, 2.0)))
    evaluator.evaluate(
        _candidate(2, -0.01),
        anchor=anchor,
        seed=np.array((9.0, -1.0)),
        need_gradient=False,
    )
    repeated = evaluator.evaluate(
        _candidate(1, 0.03),
        anchor=anchor,
        seed=np.array((1.0, 2.0)),
        need_gradient=False,
    )
    assert repeated.objective == pytest.approx(first.objective)
    assert repeated.terms == first.terms
    assert repeated.branch_signature == first.branch_signature
    assert first.gradient is not None and repeated.gradient is None
    gradient = _Block()
    evaluator.copy_gradient(gradient, first)
    np.testing.assert_array_equal(gradient.mechanical, _candidate(1, 0.03).fields.mechanical)
    np.testing.assert_array_equal(gradient.damage, _candidate(1, 0.03).fields.damage)
    with pytest.raises(ValueError, match="value-only"):
        evaluator.copy_gradient(gradient, repeated)
    assert backend.live_history == pytest.approx(backend.accepted_history)
    np.testing.assert_array_equal(backend.live_damage, backend.accepted_damage)
    assert backend.global_mechanical_calls == 0
    assert backend.global_sensitivity_calls == 0


def test_optimizer_evaluation_hessian_and_mutating_certificate_never_commit_history() -> None:
    backend = _Backend()
    evaluator = _evaluator(backend)
    anchor = _anchor()
    evaluation = evaluator.evaluate(
        _candidate(3, 0.04),
        anchor=anchor,
        seed=np.array((0.5, -0.25)),
    )
    settle_calls = backend.settle_calls
    linearization = evaluator.freeze_hessian(evaluation)
    out = _Block()
    direction = _Block(np.ones((2, 3, 3)), np.array((0.5, -0.2)))
    evaluator.apply_hessian(out, direction, token=linearization)
    np.testing.assert_array_equal(out.mechanical, direction.mechanical)
    np.testing.assert_array_equal(out.damage, direction.damage)
    assert backend.settle_calls == settle_calls

    backend.mutate_during_certificate = True
    certificate = evaluator.certify(evaluation)
    assert certificate.passed
    assert backend.repeat_calls == 1
    assert backend.live_history == pytest.approx(backend.accepted_history)
    np.testing.assert_array_equal(backend.live_damage, backend.accepted_damage)
    repeat = evaluator.evaluate(
        _candidate(3, 0.04),
        anchor=anchor,
        seed=np.array((0.5, -0.25)),
    )
    assert repeat.objective == pytest.approx(evaluation.objective)


def test_energy_change_and_projection_use_same_anchor_and_fixed_box() -> None:
    backend = _Backend()
    evaluator = _evaluator(backend)
    anchor = _anchor()
    base = evaluator.evaluate(_candidate(4, 0.0), anchor=anchor, seed=np.zeros(1))
    trial = evaluator.evaluate(_candidate(5, 1.0e-8), anchor=anchor, seed=np.zeros(1))
    direct = trial.objective - base.objective
    assert evaluator.energy_change(base, trial) == pytest.approx(direct, rel=1.0e-10)

    projected = _Block(np.ones((2, 3, 3)), np.array((-1.0, 2.0)))
    evaluator.project_mechanics(projected, projected)
    np.testing.assert_allclose(projected.mechanical, 0.0)
    evaluator.project_damage(projected, projected, anchor=anchor)
    np.testing.assert_allclose(projected.damage, (0.1, 1.0))


def test_candidate_token_for_a_different_history_anchor_fails_closed() -> None:
    backend = _Backend()
    evaluator = _evaluator(backend)
    candidate = _candidate(1, 0.0)
    wrong = EnergyCandidate(
        EnergyToken(
            attempt=8,
            generation=1,
            model_id="V1",
            anchor_id="other-anchor",
            store_namespace="transaction-store",
            anchor_history_generation=4,
            vector_space=_space(),
        ),
        candidate.fields,
    )
    with pytest.raises(ValueError, match="does not bind"):
        evaluator.evaluate(wrong, anchor=_anchor(), seed=np.zeros(1))


def test_nonfinite_candidate_is_rejected_before_backend_installation() -> None:
    backend = _Backend()
    evaluator = _evaluator(backend)
    candidate = _candidate(1, 0.0)
    candidate.fields.damage[0] = np.nan
    with pytest.raises(ValueError, match="nonfinite candidate"):
        evaluator.evaluate(candidate, anchor=_anchor(), seed=np.zeros(1))
    np.testing.assert_array_equal(backend.live_damage, backend.accepted_damage)


@pytest.mark.parametrize(
    ("attribute", "status"),
    (
        ("repeat_branch_matches", "local_reduced_nonsmooth"),
        ("repeat_local_valid", "local_minimization_failed"),
    ),
)
def test_repeat_branch_and_local_validity_are_governing(attribute, status) -> None:
    backend = _Backend()
    evaluator = _evaluator(backend)
    evaluation = evaluator.evaluate(_candidate(1, 0.02), anchor=_anchor(), seed=np.zeros(1))
    setattr(backend, attribute, False)
    certificate = evaluator.certify(evaluation)
    assert not certificate.passed
    assert certificate.status == status


def test_handles_from_another_evaluator_are_rejected_before_backend_lookup() -> None:
    backend = _Backend()
    evaluator = _evaluator(backend)
    evaluation = evaluator.evaluate(_candidate(1, 0.02), anchor=_anchor(), seed=np.zeros(1))
    foreign = TransactionalEnergyEvaluator(
        backend,
        model_id="V1",
        store_namespace="other-store",
        vector_space=_space(),
    )
    with pytest.raises(ValueError, match="different evaluator"):
        foreign.copy_gradient(_Block(), evaluation)
    linearization = evaluator.freeze_hessian(evaluation)
    with pytest.raises(ValueError, match="different evaluator"):
        foreign.apply_hessian(_Block(), _Block(), token=linearization)
    # Same namespace is not enough: handles belong to the evaluator that issued them.
    with pytest.raises(ValueError, match="different evaluator"):
        _evaluator(backend).copy_gradient(_Block(), evaluation)


def test_value_only_evaluation_is_rejected_explicitly_by_certification() -> None:
    backend = _Backend()
    evaluator = _evaluator(backend)
    evaluation = evaluator.evaluate(
        _candidate(1, 0.02),
        anchor=_anchor(),
        seed=np.zeros(1),
        need_gradient=False,
    )
    with pytest.raises(ValueError, match="requires an evaluation with a gradient"):
        evaluator.certify(evaluation)


def test_invalid_local_branch_preserves_its_exact_status() -> None:
    class _InvalidBackend(_Backend):
        def settle_local(self, *, tolerance):
            del tolerance
            return LocalSettlement(
                valid=False,
                status="local_reduced_nonsmooth",
                branch_signature="onset-tie",
                certificates={"local_kkt": 0.0},
            )

    evaluator = _evaluator(_InvalidBackend())
    with pytest.raises(LocalSettlementError) as error:
        evaluator.evaluate(_candidate(1, 0.02), anchor=_anchor(), seed=np.zeros(1))
    assert error.value.status == "local_reduced_nonsmooth"


# --- incremental-energy data contract ---------------------------------------


def _contract_space(**updates: object) -> EnergyVectorSpace:
    values: dict[str, object] = {
        "layout_id": "grid-4",
        "metric_id": "volume_weighted_mandel_rms_v1",
        "voxel_weights_id": "weights-4",
        "tensor_convention": "mandel_symmetric_3d",
        "strain_scale": 1.0e-3,
        "energy_density_scale": 0.1,
    }
    values.update(updates)
    return EnergyVectorSpace(**values)  # type: ignore[arg-type]


def _contract_handle(
    identity: str,
    generation: int,
    role: str,
    *,
    space: EnergyVectorSpace | None = None,
    store_namespace: str = "evaluator-store-7",
    anchor_id: str = "accepted-4",
    anchor_history_generation: int = 4,
) -> DeviceStateHandle:
    return DeviceStateHandle(
        identity=identity,
        generation=generation,
        model_id="V0_bulk_variational",
        vector_space=space or _contract_space(),
        store_namespace=store_namespace,
        anchor_id=anchor_id,
        anchor_history_generation=anchor_history_generation,
        role=role,
    )


def _contract_token(
    generation: int,
    *,
    store_namespace: str = "evaluator-store-7",
    anchor_id: str = "accepted-4",
    anchor_history_generation: int = 4,
) -> EnergyToken:
    return EnergyToken(
        attempt=1,
        generation=generation,
        model_id="V0_bulk_variational",
        anchor_id=anchor_id,
        store_namespace=store_namespace,
        anchor_history_generation=anchor_history_generation,
        vector_space=_contract_space(),
    )


def _contract_evaluation(
    generation: int,
    *,
    store_namespace: str = "evaluator-store-7",
    anchor_id: str = "accepted-4",
    anchor_history_generation: int = 4,
) -> EnergyEvaluation:
    handle_options = {
        "store_namespace": store_namespace,
        "anchor_id": anchor_id,
        "anchor_history_generation": anchor_history_generation,
    }
    return EnergyEvaluation(
        token=_contract_token(generation, **handle_options),
        evaluation_generation=100 + generation,
        candidate_state=_contract_handle(
            f"candidate-{generation}", generation, "candidate_snapshot", **handle_options
        ),
        base_state=_contract_handle("base-4", 4, "base_snapshot", **handle_options),
        objective=float(generation),
        terms={"elastic": float(generation)},
        gradient=_contract_handle(
            f"gradient-{generation}",
            100 + generation,
            "gradient_snapshot",
            **handle_options,
        ),
        local_valid=True,
        branch_signature="smooth",
        local_certificates={"local_kkt": 0.0},
    )


def test_accepted_anchor_identity_and_history_map_are_immutable() -> None:
    anchor = AcceptedAnchor(
        identity="accepted-4",
        model_id="V0_bulk_variational",
        vector_space=_contract_space(),
        store_namespace="evaluator-store-7",
        parent_identity="accepted-3",
        history_generation=4,
        histories={"damage": _contract_handle("damage-4", 4, "accepted_history")},
    )

    with pytest.raises(TypeError):
        anchor.histories["damage"] = _contract_handle("mutated", 4, "accepted_history")
    with pytest.raises(FrozenInstanceError):
        anchor.identity = "trial"

    with pytest.raises(ValueError, match="read-only"):
        DeviceStateHandle(
            identity="mutable",
            generation=4,
            model_id="V0_bulk_variational",
            vector_space=_contract_space(),
            store_namespace="evaluator-store-7",
            anchor_id="accepted-4",
            anchor_history_generation=4,
            role="accepted_history",
            read_only=False,  # type: ignore[arg-type]
        )

    mutable_payload = {"field": [0.0, 1.0]}
    with pytest.raises(TypeError, match="device-state handle"):
        AcceptedAnchor(
            identity="accepted-4",
            model_id="V0_bulk_variational",
            vector_space=_contract_space(),
            store_namespace="evaluator-store-7",
            parent_identity="accepted-3",
            history_generation=4,
            histories={"damage": mutable_payload},  # type: ignore[dict-item]
        )


def test_evaluation_tokens_distinguish_anchor_and_layout_generation() -> None:
    first = EnergyToken(1, 2, "V0", "anchor-a", "store-a", 5, _contract_space())
    sibling = EnergyToken(1, 2, "V0", "anchor-a", "store-a", 5, _contract_space())
    changed_anchor = EnergyToken(1, 2, "V0", "anchor-b", "store-a", 5, _contract_space())
    changed_store = EnergyToken(1, 2, "V0", "anchor-a", "store-b", 5, _contract_space())
    assert first == sibling
    assert first != changed_anchor
    assert first != changed_store

    evaluation = _contract_evaluation(2)
    certificate = EnergyCertificate(
        token=evaluation.token,
        evaluation_generation=evaluation.evaluation_generation,
        candidate_state=evaluation.candidate_state,
        base_state=evaluation.base_state,
        passed=True,
        status="passed",
        diagnostics={"damage_kkt_max": 1.0e-9},
    )
    with pytest.raises(TypeError):
        certificate.diagnostics["damage_kkt_max"] = 1.0


def test_frozen_factors_and_diagnostics_bind_to_exact_evaluation_generation() -> None:
    first = _contract_evaluation(2)
    sibling_called_later = _contract_evaluation(
        3,
        store_namespace="evaluator-store-8",
        anchor_id="accepted-5",
        anchor_history_generation=5,
    )
    linearization = EnergyLinearization(
        token=first.token,
        evaluation_generation=first.evaluation_generation,
        candidate_state=first.candidate_state,
        base_state=first.base_state,
        branch_signature=first.branch_signature,
        projector_id="compatible-projector-v1",
        factor_state=_contract_handle(
            "factors-102", first.evaluation_generation, "linearization_factors"
        ),
    )
    certificate = EnergyCertificate(
        first.token,
        first.evaluation_generation,
        first.candidate_state,
        first.base_state,
        True,
        "passed",
        {"mechanical_residual": 0.0},
    )
    curvature = CurvatureDiagnostic(
        first.token,
        first.evaluation_generation,
        first.candidate_state,
        first.base_state,
        "positive",
        1.0,
        2,
    )

    linearization.assert_matches(first)
    certificate.assert_matches(first)
    curvature.assert_matches(first)
    for result in (linearization, certificate, curvature):
        with pytest.raises(ValueError, match="exact evaluation generation"):
            result.assert_matches(sibling_called_later)
    with pytest.raises(FrozenInstanceError):
        linearization.factor_state = _contract_handle("other", 102, "linearization_factors")


def test_evaluation_rejects_mismatched_token_metric_and_snapshot_generation() -> None:
    with pytest.raises(ValueError, match="candidate snapshot generation"):
        EnergyEvaluation(
            token=_contract_token(2),
            evaluation_generation=102,
            candidate_state=_contract_handle("candidate-3", 3, "candidate_snapshot"),
            base_state=_contract_handle("base-4", 4, "base_snapshot"),
            objective=0.0,
            terms={},
            gradient=None,
            local_valid=True,
            branch_signature="smooth",
            local_certificates={},
        )

    with pytest.raises(ValueError, match="anchor identity/history generation"):
        EnergyEvaluation(
            token=_contract_token(2, anchor_id="accepted-A", anchor_history_generation=4),
            evaluation_generation=102,
            candidate_state=_contract_handle(
                "candidate-A",
                2,
                "candidate_snapshot",
                anchor_id="accepted-A",
                anchor_history_generation=4,
            ),
            base_state=_contract_handle(
                "base-B-generation-999",
                999,
                "base_snapshot",
                anchor_id="accepted-B",
                anchor_history_generation=999,
            ),
            objective=0.0,
            terms={},
            gradient=None,
            local_valid=True,
            branch_signature="smooth",
            local_certificates={},
        )

    with pytest.raises(ValueError, match="store namespace"):
        EnergyEvaluation(
            token=_contract_token(2),
            evaluation_generation=102,
            candidate_state=_contract_handle(
                "candidate-other-store",
                2,
                "candidate_snapshot",
                store_namespace="evaluator-store-8",
            ),
            base_state=_contract_handle("base-4", 4, "base_snapshot"),
            objective=0.0,
            terms={},
            gradient=None,
            local_valid=True,
            branch_signature="smooth",
            local_certificates={},
        )

    other_space = _contract_space(metric_id="wrong-metric")
    with pytest.raises(ValueError, match="vector space"):
        EnergyEvaluation(
            token=_contract_token(2),
            evaluation_generation=102,
            candidate_state=_contract_handle(
                "candidate-2", 2, "candidate_snapshot", space=other_space
            ),
            base_state=_contract_handle("base-4", 4, "base_snapshot"),
            objective=0.0,
            terms={},
            gradient=None,
            local_valid=True,
            branch_signature="smooth",
            local_certificates={},
        )
