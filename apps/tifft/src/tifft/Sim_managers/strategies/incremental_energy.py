"""Frozen interfaces (state and evaluator seam) for the NW-ENERGY-01 incremental-energy route.

No optimizer here; accepted history handles stay owned by the load transaction.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal, Protocol, runtime_checkable

from tisolvers.utils import EnergyBlockVector, EnergyVectorSpace


def _frozen_mapping(values: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(dict(values))


@dataclass(frozen=True)
class EnergyToken:
    """Candidate identity that prevents cross-anchor or cross-metric reuse."""

    attempt: int
    generation: int
    model_id: str
    anchor_id: str
    store_namespace: str
    anchor_history_generation: int
    vector_space: EnergyVectorSpace

    def __post_init__(self) -> None:
        if not self.anchor_id or not self.store_namespace:
            raise ValueError("anchor identity and evaluator store namespace must be nonempty")
        if self.anchor_history_generation < 0:
            raise ValueError("anchor history generation must be nonnegative")

    @property
    def layout_id(self) -> str:
        return self.vector_space.layout_id


@dataclass(frozen=True)
class DeviceStateHandle:
    """Read-only generation-bound identity for evaluator-owned device storage (no array payload).

    The referenced snapshot must not be reused or mutated while the handle is live.
    """

    identity: str
    generation: int
    model_id: str
    vector_space: EnergyVectorSpace
    store_namespace: str
    anchor_id: str
    anchor_history_generation: int
    role: Literal[
        "accepted_history",
        "candidate_snapshot",
        "base_snapshot",
        "gradient_snapshot",
        "linearization_factors",
    ]
    read_only: Literal[True] = True

    def __post_init__(self) -> None:
        if not self.identity or not self.role or not self.store_namespace or not self.anchor_id:
            raise ValueError(
                "device snapshot identity, role, store namespace, and anchor identity "
                "must be nonempty"
            )
        if self.read_only is not True:
            raise ValueError("device-state handles are read-only")
        if self.role not in {
            "accepted_history",
            "candidate_snapshot",
            "base_snapshot",
            "gradient_snapshot",
            "linearization_factors",
        }:
            raise ValueError(f"unsupported device snapshot role {self.role!r}")
        if self.generation < 0:
            raise ValueError("device snapshot generation must be nonnegative")
        if self.anchor_history_generation < 0:
            raise ValueError("device snapshot anchor history generation must be nonnegative")


def _validate_token_bound_handle(token: EnergyToken, handle: DeviceStateHandle) -> None:
    if handle.model_id != token.model_id:
        raise ValueError("device snapshot model does not match the evaluation token")
    if handle.vector_space != token.vector_space:
        raise ValueError("device snapshot vector space does not match the evaluation token")
    if handle.store_namespace != token.store_namespace:
        raise ValueError("device snapshot evaluator store namespace does not match the token")
    if (
        handle.anchor_id != token.anchor_id
        or handle.anchor_history_generation != token.anchor_history_generation
    ):
        raise ValueError("device snapshot anchor identity/history generation does not match token")


def _validate_evaluation_handles(
    token: EnergyToken,
    evaluation_generation: int,
    candidate_state: DeviceStateHandle,
    base_state: DeviceStateHandle,
) -> None:
    if evaluation_generation < 0:
        raise ValueError("evaluation generation must be nonnegative")
    if candidate_state.role != "candidate_snapshot" or base_state.role != "base_snapshot":
        raise ValueError("evaluation binding requires candidate and base snapshots")
    if candidate_state.generation != token.generation:
        raise ValueError("candidate snapshot generation does not match the candidate token")
    for handle in (candidate_state, base_state):
        _validate_token_bound_handle(token, handle)


@dataclass(frozen=True)
class AcceptedAnchor:
    """Immutable handle to accepted physical histories for one attempt."""

    identity: str
    model_id: str
    vector_space: EnergyVectorSpace
    store_namespace: str
    parent_identity: str
    history_generation: int
    histories: Mapping[str, DeviceStateHandle]

    def __post_init__(self) -> None:
        if not self.identity or not self.store_namespace:
            raise ValueError("accepted anchor identity and store namespace must be nonempty")
        if self.history_generation < 0:
            raise ValueError("accepted anchor history generation must be nonnegative")
        for name, handle in self.histories.items():
            if not isinstance(handle, DeviceStateHandle):
                raise TypeError(f"accepted history {name!r} is not a device-state handle")
            if handle.role != "accepted_history":
                raise ValueError(f"accepted history {name!r} has role {handle.role!r}")
            if handle.generation != self.history_generation:
                raise ValueError(f"accepted history {name!r} has a stale generation")
            if handle.model_id != self.model_id or handle.vector_space != self.vector_space:
                raise ValueError(
                    f"accepted history {name!r} has incompatible model/vector identity"
                )
            if handle.store_namespace != self.store_namespace:
                raise ValueError(f"accepted history {name!r} has a different store namespace")
            if (
                handle.anchor_id != self.identity
                or handle.anchor_history_generation != self.history_generation
            ):
                raise ValueError(
                    f"accepted history {name!r} has a different anchor identity/generation"
                )
        object.__setattr__(self, "histories", _frozen_mapping(self.histories))

    @property
    def layout_id(self) -> str:
        return self.vector_space.layout_id


@dataclass(frozen=True)
class EnergyCandidate:
    """Mutable field storage paired with an immutable candidate identity."""

    token: EnergyToken
    fields: EnergyBlockVector

    def __post_init__(self) -> None:
        if self.fields.space != self.token.vector_space:
            raise ValueError("candidate fields do not match the token vector space")


@dataclass(frozen=True)
class EnergyEvaluation:
    """One coherent value/gradient/local-certificate evaluation."""

    token: EnergyToken
    evaluation_generation: int
    candidate_state: DeviceStateHandle
    base_state: DeviceStateHandle
    objective: float
    terms: Mapping[str, float]
    gradient: DeviceStateHandle | None
    local_valid: bool
    branch_signature: str
    local_certificates: Mapping[str, float]

    def __post_init__(self) -> None:
        _validate_evaluation_handles(
            self.token,
            self.evaluation_generation,
            self.candidate_state,
            self.base_state,
        )
        if self.gradient is not None:
            self._validate_handle(self.gradient, "gradient_snapshot")
            if self.gradient.generation != self.evaluation_generation:
                raise ValueError("gradient snapshot generation does not match the evaluation")
        object.__setattr__(self, "terms", _frozen_mapping(self.terms))
        object.__setattr__(
            self,
            "local_certificates",
            _frozen_mapping(self.local_certificates),
        )

    def _validate_handle(self, handle: DeviceStateHandle, role: str) -> None:
        if handle.role != role:
            raise ValueError(f"expected device snapshot role {role!r}, got {handle.role!r}")
        _validate_token_bound_handle(self.token, handle)

    @property
    def binding_identity(self) -> tuple[object, ...]:
        """Exact immutable identity consumed by HVP and diagnostic results."""
        return (
            self.token,
            self.evaluation_generation,
            self.candidate_state.identity,
            self.candidate_state.generation,
            self.base_state.identity,
            self.base_state.generation,
        )


@dataclass(frozen=True)
class EnergyLinearization:
    """Frozen reduced-Hessian data for one selected local branch."""

    token: EnergyToken
    evaluation_generation: int
    candidate_state: DeviceStateHandle
    base_state: DeviceStateHandle
    branch_signature: str
    projector_id: str
    factor_state: DeviceStateHandle

    def __post_init__(self) -> None:
        _validate_evaluation_handles(
            self.token,
            self.evaluation_generation,
            self.candidate_state,
            self.base_state,
        )
        if self.factor_state.role != "linearization_factors":
            raise ValueError("linearization requires a linearization_factors device snapshot")
        if self.factor_state.generation != self.evaluation_generation:
            raise ValueError("factor snapshot generation does not match the evaluation")
        for handle in (self.candidate_state, self.base_state, self.factor_state):
            _validate_token_bound_handle(self.token, handle)

    def assert_matches(self, evaluation: EnergyEvaluation) -> None:
        """Fail closed if a sibling/reordered evaluation is supplied."""
        if (
            self.token,
            self.evaluation_generation,
            self.candidate_state,
            self.base_state,
        ) != (
            evaluation.token,
            evaluation.evaluation_generation,
            evaluation.candidate_state,
            evaluation.base_state,
        ) or self.branch_signature != evaluation.branch_signature:
            raise ValueError("linearization does not match the exact evaluation generation")


@dataclass(frozen=True)
class EnergyCertificate:
    """Identity-bound acceptance and actual work completed by certification."""

    token: EnergyToken
    evaluation_generation: int
    candidate_state: DeviceStateHandle
    base_state: DeviceStateHandle
    passed: bool
    status: str
    diagnostics: Mapping[str, float]
    objective_evaluations: int = 0
    gradient_evaluations: int = 0

    def __post_init__(self) -> None:
        _validate_evaluation_handles(
            self.token,
            self.evaluation_generation,
            self.candidate_state,
            self.base_state,
        )
        object.__setattr__(self, "diagnostics", _frozen_mapping(self.diagnostics))

    def assert_matches(self, evaluation: EnergyEvaluation) -> None:
        if (
            self.token,
            self.evaluation_generation,
            self.candidate_state,
            self.base_state,
        ) != (
            evaluation.token,
            evaluation.evaluation_generation,
            evaluation.candidate_state,
            evaluation.base_state,
        ):
            raise ValueError("certificate does not match the exact evaluation generation")


@dataclass(frozen=True)
class CurvatureDiagnostic:
    token: EnergyToken
    evaluation_generation: int
    candidate_state: DeviceStateHandle
    base_state: DeviceStateHandle
    status: str
    minimum_curvature: float | None
    hvp_count: int

    def __post_init__(self) -> None:
        _validate_evaluation_handles(
            self.token,
            self.evaluation_generation,
            self.candidate_state,
            self.base_state,
        )

    def assert_matches(self, evaluation: EnergyEvaluation) -> None:
        if (
            self.token,
            self.evaluation_generation,
            self.candidate_state,
            self.base_state,
        ) != (
            evaluation.token,
            evaluation.evaluation_generation,
            evaluation.candidate_state,
            evaluation.base_state,
        ):
            raise ValueError("curvature diagnostic does not match the exact evaluation generation")


@runtime_checkable
class IncrementalEnergyProblem(Protocol):
    """Coherent off-equilibrium objective assembled by tifft.

    Evaluations may settle local variables but never run a global mechanical solve or mutate
    ``anchor``; Hessian actions use only the factors frozen by :meth:`freeze_hessian`.
    """

    def evaluate(
        self,
        state: EnergyCandidate,
        *,
        anchor: AcceptedAnchor,
        seed: Any,
        need_gradient: bool = True,
    ) -> EnergyEvaluation: ...

    def energy_change(
        self,
        base_evaluation: EnergyEvaluation,
        trial_evaluation: EnergyEvaluation,
    ) -> float: ...

    def copy_gradient(
        self,
        out: EnergyBlockVector,
        evaluation: EnergyEvaluation,
    ) -> None: ...

    def freeze_hessian(self, evaluation: EnergyEvaluation) -> EnergyLinearization: ...

    def apply_hessian(
        self,
        out: EnergyBlockVector,
        direction: EnergyBlockVector,
        *,
        token: EnergyLinearization,
    ) -> None: ...

    def project_mechanics(
        self,
        out: EnergyBlockVector,
        direction: EnergyBlockVector,
    ) -> None: ...

    def project_damage(
        self,
        out: EnergyBlockVector,
        candidate: EnergyBlockVector,
        *,
        anchor: AcceptedAnchor,
    ) -> None: ...

    def certify(self, evaluation: EnergyEvaluation) -> EnergyCertificate: ...

    def curvature_diagnostic(
        self,
        evaluation: EnergyEvaluation,
        *,
        budget: int,
    ) -> CurvatureDiagnostic: ...
