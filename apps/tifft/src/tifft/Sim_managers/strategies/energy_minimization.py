"""Transactional off-equilibrium evaluator for the NW-ENERGY-01 route.

The backend owns fields, assembly and snapshot storage; this orchestrator owns order and
identity: every sibling starts from the same accepted anchor and local seed, settles only
local variables and restores the physical parent. No global-equilibrium callback exists.
see lesson L344
"""

from __future__ import annotations

import math
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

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
from tisolvers.utils import EnergyBlockVector, EnergyVectorSpace


@dataclass(frozen=True)
class LocalSettlement:
    """Local minimization result collected before global assembly."""

    valid: bool
    status: str
    branch_signature: str
    certificates: Mapping[str, float]


@dataclass(frozen=True)
class EnergyAssembly:
    """Scalar terms from the state currently installed in the backend."""

    objective: float
    terms: Mapping[str, float]


@dataclass(frozen=True)
class CertificateAssembly:
    passed: bool
    status: str
    diagnostics: Mapping[str, float]


@dataclass(frozen=True)
class RepeatAssembly:
    """Independent final re-evaluation error at the installed candidate."""

    objective_error: float
    gradient_rms: float
    branch_matches: bool
    local_valid: bool
    local_status: str
    objective_evaluations: int = 1
    gradient_evaluations: int = 1


@dataclass(frozen=True)
class CurvatureAssembly:
    status: str
    minimum_curvature: float | None
    hvp_count: int


@dataclass(frozen=True)
class PhysicalCommitResult:
    """Next load attempt's immutable accepted anchor and deterministic local seed."""

    anchor: AcceptedAnchor
    seed: Any


class LocalSettlementError(RuntimeError):
    """A local candidate could not supply a valid reduced energy branch."""

    def __init__(self, status: str) -> None:
        self.status = status
        super().__init__(f"local energy settlement failed with status {status!r}")


class TransactionalEnergyBackend(Protocol):
    """Driver-owned device operations used by the transactional evaluator."""

    def restore_anchor(self, anchor: AcceptedAnchor) -> None: ...

    def _commit_physical_state(
        self,
        evaluation: EnergyEvaluation,
        *,
        anchor: AcceptedAnchor,
        next_macro_strain: Any,
        namespace: str,
        identity: str,
    ) -> PhysicalCommitResult:
        """Stage then atomically publish; exceptions preserve all accepted state."""
        ...

    def restore_seed(self, seed: Any) -> None: ...

    def install_candidate(self, fields: EnergyBlockVector) -> None: ...

    def settle_local(self, *, tolerance: float) -> LocalSettlement: ...

    def assemble(self, *, need_gradient: bool) -> EnergyAssembly: ...

    def capture_snapshot(
        self,
        *,
        identity: str,
        role: str,
        generation: int,
        token: EnergyToken,
    ) -> DeviceStateHandle: ...

    def restore_snapshot(self, handle: DeviceStateHandle) -> None: ...

    def stable_energy_change(
        self,
        base: DeviceStateHandle,
        trial: DeviceStateHandle,
    ) -> float: ...

    def copy_gradient(
        self,
        out: EnergyBlockVector,
        gradient: DeviceStateHandle,
    ) -> None: ...

    def damage_bounds(self, anchor: AcceptedAnchor) -> tuple[Any, Any]: ...

    def freeze_factors(
        self,
        evaluation: EnergyEvaluation,
        *,
        identity: str,
    ) -> DeviceStateHandle: ...

    def apply_frozen_hessian(
        self,
        out: EnergyBlockVector,
        direction: EnergyBlockVector,
        factors: DeviceStateHandle,
    ) -> None: ...

    def repeat_evaluation(
        self,
        evaluation: EnergyEvaluation,
        *,
        tolerance: float,
    ) -> RepeatAssembly: ...

    def assemble_certificate(
        self,
        evaluation: EnergyEvaluation,
        repeat: RepeatAssembly,
    ) -> CertificateAssembly: ...

    def curvature_diagnostic(
        self,
        evaluation: EnergyEvaluation,
        *,
        budget: int,
    ) -> CurvatureAssembly: ...


class TransactionalEnergyEvaluator:
    """One coherent, rollback-safe implementation of ``IncrementalEnergyProblem``."""

    def __init__(
        self,
        backend: TransactionalEnergyBackend,
        *,
        model_id: str,
        store_namespace: str,
        vector_space: EnergyVectorSpace,
        local_tolerance: float = 1.0e-10,
    ) -> None:
        if not model_id or not store_namespace:
            raise ValueError("model and store namespace must be nonempty")
        if not math.isfinite(local_tolerance) or local_tolerance <= 0.0:
            raise ValueError("local_tolerance must be finite and positive")
        self.backend = backend
        self.model_id = model_id
        self.store_namespace = store_namespace
        self.vector_space = vector_space
        self.local_tolerance = float(local_tolerance)
        self._owner_id = uuid.uuid4().hex
        self._evaluation_generation = 0
        self._identity_counter = 0
        self._base_states: dict[tuple[str, int], DeviceStateHandle] = {}
        self._certified_states: dict[str, tuple[EnergyEvaluation, EnergyCertificate]] = {}

    def _next_identity(self, role: str) -> str:
        self._identity_counter += 1
        return f"{self.store_namespace}:{self._owner_id}:{role}:{self._identity_counter}"

    def _owns_handle(self, handle: DeviceStateHandle) -> bool:
        prefix = f"{self.store_namespace}:{self._owner_id}:"
        return handle.identity.startswith(prefix)

    def _validate_anchor(self, anchor: AcceptedAnchor) -> None:
        if anchor.model_id != self.model_id:
            raise ValueError("accepted anchor model does not match evaluator")
        if anchor.store_namespace != self.store_namespace:
            raise ValueError("accepted anchor store namespace does not match evaluator")
        if anchor.vector_space != self.vector_space:
            raise ValueError("accepted anchor vector space does not match evaluator")

    def _validate_token(self, token: EnergyToken, anchor: AcceptedAnchor) -> None:
        self._validate_anchor(anchor)
        if token.model_id != self.model_id or token.vector_space != self.vector_space:
            raise ValueError("candidate token model/vector space does not match evaluator")
        if token.store_namespace != self.store_namespace:
            raise ValueError("candidate token store namespace does not match evaluator")
        if (
            token.anchor_id != anchor.identity
            or token.anchor_history_generation != anchor.history_generation
        ):
            raise ValueError("candidate token does not bind the supplied accepted anchor")

    def _validate_evaluation_owner(self, evaluation: EnergyEvaluation) -> None:
        token = evaluation.token
        if (
            token.model_id != self.model_id
            or token.store_namespace != self.store_namespace
            or token.vector_space != self.vector_space
            or not self._owns_handle(evaluation.candidate_state)
            or not self._owns_handle(evaluation.base_state)
            or (evaluation.gradient is not None and not self._owns_handle(evaluation.gradient))
        ):
            raise ValueError("evaluation belongs to a different evaluator")

    def _validate_linearization_owner(self, linearization: EnergyLinearization) -> None:
        token = linearization.token
        if (
            token.model_id != self.model_id
            or token.store_namespace != self.store_namespace
            or token.vector_space != self.vector_space
            or not self._owns_handle(linearization.candidate_state)
            or not self._owns_handle(linearization.base_state)
            or not self._owns_handle(linearization.factor_state)
        ):
            raise ValueError("linearization belongs to a different evaluator")

    def _base_snapshot(self, anchor: AcceptedAnchor, token: EnergyToken) -> DeviceStateHandle:
        key = (anchor.identity, anchor.history_generation)
        handle = self._base_states.get(key)
        if handle is None:
            self.backend.restore_anchor(anchor)
            handle = self.backend.capture_snapshot(
                identity=self._next_identity("base"),
                role="base_snapshot",
                generation=anchor.history_generation,
                token=token,
            )
            self._base_states[key] = handle
        return handle

    def evaluate(
        self,
        state: EnergyCandidate,
        *,
        anchor: AcceptedAnchor,
        seed: Any,
        need_gradient: bool = True,
    ) -> EnergyEvaluation:
        token = state.token
        self._validate_token(token, anchor)
        if not state.fields.all_finite():
            raise ValueError("nonfinite candidate field before admissibility projection")
        base_state = self._base_snapshot(anchor, token)
        self._evaluation_generation += 1
        generation = self._evaluation_generation
        try:
            self.backend.restore_anchor(anchor)
            self.backend.restore_seed(seed)
            self.backend.install_candidate(state.fields)
            local = self.backend.settle_local(tolerance=self.local_tolerance)
            if not local.valid:
                raise LocalSettlementError(local.status)
            assembly = self.backend.assemble(need_gradient=need_gradient)
            if (
                not math.isfinite(float(assembly.objective))
                or not all(math.isfinite(float(value)) for value in assembly.terms.values())
                or not all(math.isfinite(float(value)) for value in local.certificates.values())
            ):
                raise ValueError("nonfinite energy, term, or local certificate")
            if not local.branch_signature:
                raise ValueError("local settlement must provide a branch signature")
            candidate_state = self.backend.capture_snapshot(
                identity=self._next_identity("candidate"),
                role="candidate_snapshot",
                generation=token.generation,
                token=token,
            )
            gradient = None
            if need_gradient:
                gradient = self.backend.capture_snapshot(
                    identity=self._next_identity("gradient"),
                    role="gradient_snapshot",
                    generation=generation,
                    token=token,
                )
            return EnergyEvaluation(
                token=token,
                evaluation_generation=generation,
                candidate_state=candidate_state,
                base_state=base_state,
                objective=float(assembly.objective),
                terms=assembly.terms,
                gradient=gradient,
                local_valid=bool(local.valid),
                branch_signature=local.branch_signature,
                local_certificates={
                    "status_code": 1.0 if local.valid else 0.0,
                    **local.certificates,
                },
            )
        finally:
            self.backend.restore_anchor(anchor)

    def energy_change(
        self,
        base_evaluation: EnergyEvaluation,
        trial_evaluation: EnergyEvaluation,
    ) -> float:
        self._validate_evaluation_owner(base_evaluation)
        self._validate_evaluation_owner(trial_evaluation)
        if (
            base_evaluation.token.anchor_id,
            base_evaluation.token.anchor_history_generation,
            base_evaluation.token.model_id,
            base_evaluation.token.vector_space,
        ) != (
            trial_evaluation.token.anchor_id,
            trial_evaluation.token.anchor_history_generation,
            trial_evaluation.token.model_id,
            trial_evaluation.token.vector_space,
        ):
            raise ValueError("energy difference requires the same objective/history anchor")
        return float(
            self.backend.stable_energy_change(
                base_evaluation.candidate_state,
                trial_evaluation.candidate_state,
            )
        )

    def copy_gradient(
        self,
        out: EnergyBlockVector,
        evaluation: EnergyEvaluation,
    ) -> None:
        self._validate_evaluation_owner(evaluation)
        if out.space != evaluation.token.vector_space:
            raise ValueError("gradient output does not match the evaluation vector space")
        if evaluation.gradient is None:
            raise ValueError("value-only evaluation has no gradient snapshot")
        self.backend.copy_gradient(out, evaluation.gradient)

    def freeze_hessian(self, evaluation: EnergyEvaluation) -> EnergyLinearization:
        self._validate_evaluation_owner(evaluation)
        self.backend.restore_snapshot(evaluation.candidate_state)
        try:
            factor = self.backend.freeze_factors(
                evaluation,
                identity=self._next_identity("factors"),
            )
        finally:
            self.backend.restore_snapshot(evaluation.base_state)
        return EnergyLinearization(
            token=evaluation.token,
            evaluation_generation=evaluation.evaluation_generation,
            candidate_state=evaluation.candidate_state,
            base_state=evaluation.base_state,
            branch_signature=evaluation.branch_signature,
            projector_id=self.vector_space.metric_id,
            factor_state=factor,
        )

    def apply_hessian(
        self,
        out: EnergyBlockVector,
        direction: EnergyBlockVector,
        *,
        token: EnergyLinearization,
    ) -> None:
        self._validate_linearization_owner(token)
        out.require_compatible(direction)
        if out.space != token.token.vector_space:
            raise ValueError("Hessian vector does not match linearization vector space")
        self.backend.apply_frozen_hessian(out, direction, token.factor_state)

    def project_mechanics(
        self,
        out: EnergyBlockVector,
        direction: EnergyBlockVector,
    ) -> None:
        out.require_compatible(direction)
        if out is not direction:
            out.copy_from(direction)
        out.project_mechanics()

    def project_damage(
        self,
        out: EnergyBlockVector,
        candidate: EnergyBlockVector,
        *,
        anchor: AcceptedAnchor,
    ) -> None:
        self._validate_anchor(anchor)
        out.require_compatible(candidate)
        if out is not candidate:
            out.copy_from(candidate)
        lower, upper = self.backend.damage_bounds(anchor)
        out.project_damage(lower, upper)

    def certify(self, evaluation: EnergyEvaluation) -> EnergyCertificate:
        self._validate_evaluation_owner(evaluation)
        if evaluation.gradient is None:
            raise ValueError("certification requires an evaluation with a gradient snapshot")
        self.backend.restore_snapshot(evaluation.candidate_state)
        try:
            repeat = self.backend.repeat_evaluation(
                evaluation,
                tolerance=self.local_tolerance,
            )
            if repeat.local_valid:
                result = self.backend.assemble_certificate(evaluation, repeat)
            else:
                result = CertificateAssembly(False, repeat.local_status, {})
        finally:
            self.backend.restore_snapshot(evaluation.base_state)
        repeat_finite = math.isfinite(repeat.objective_error) and math.isfinite(repeat.gradient_rms)
        diagnostics = dict(result.diagnostics)
        diagnostics.update(
            {
                "repeat_objective_error": abs(float(repeat.objective_error)),
                "repeat_gradient_rms": float(repeat.gradient_rms),
                "repeat_branch_matches": 1.0 if repeat.branch_matches else 0.0,
                "repeat_local_valid": 1.0 if repeat.local_valid else 0.0,
            }
        )
        passed = bool(result.passed)
        status = result.status
        if not repeat.local_valid:
            passed = False
            status = repeat.local_status
        elif not repeat_finite:
            passed = False
            status = "nonfinite"
        elif not repeat.branch_matches:
            passed = False
            status = "local_reduced_nonsmooth"
        certificate = EnergyCertificate(
            token=evaluation.token,
            evaluation_generation=evaluation.evaluation_generation,
            candidate_state=evaluation.candidate_state,
            base_state=evaluation.base_state,
            passed=passed,
            status=status,
            diagnostics=diagnostics,
            objective_evaluations=repeat.objective_evaluations,
            gradient_evaluations=repeat.gradient_evaluations,
        )
        self._certified_states[evaluation.candidate_state.identity] = (evaluation, certificate)
        return certificate

    def commit_physical(
        self,
        evaluation: EnergyEvaluation,
        certificate: EnergyCertificate,
        *,
        anchor: AcceptedAnchor,
        next_macro_strain: Any,
    ) -> PhysicalCommitResult:
        """Commit an issued common physical certificate, then open the next target strain.

        Never implied by optimizer success; failure leaves the current attempt live.
        """
        from tifft.Sim_managers.strategies.energy_certificates import validate_physical_commit

        self._validate_anchor(anchor)
        self._validate_evaluation_owner(evaluation)
        issued = self._certified_states.get(evaluation.candidate_state.identity)
        if issued is None or issued[0] is not evaluation or issued[1] is not certificate:
            raise ValueError("physical commit requires the exact issued evaluation/certificate")
        if evaluation.gradient is None or not evaluation.local_valid:
            raise ValueError("physical commit requires a valid value-and-gradient evaluation")
        validate_physical_commit(evaluation, certificate, anchor)
        namespace = f"{self.store_namespace}:next:{uuid.uuid4().hex}"
        result = self.backend._commit_physical_state(
            evaluation,
            anchor=anchor,
            next_macro_strain=next_macro_strain,
            namespace=namespace,
            identity=f"{namespace}:accepted",
        )
        self.store_namespace = namespace
        self._base_states.clear()
        self._certified_states.clear()
        return result

    def curvature_diagnostic(
        self,
        evaluation: EnergyEvaluation,
        *,
        budget: int,
    ) -> CurvatureDiagnostic:
        self._validate_evaluation_owner(evaluation)
        if budget < 0:
            raise ValueError("curvature budget must be non-negative")
        self.backend.restore_snapshot(evaluation.candidate_state)
        try:
            result = self.backend.curvature_diagnostic(evaluation, budget=budget)
        finally:
            self.backend.restore_snapshot(evaluation.base_state)
        return CurvatureDiagnostic(
            token=evaluation.token,
            evaluation_generation=evaluation.evaluation_generation,
            candidate_state=evaluation.candidate_state,
            base_state=evaluation.base_state,
            status=result.status,
            minimum_curvature=result.minimum_curvature,
            hvp_count=result.hvp_count,
        )
