"""App-neutral document lifecycle orchestration over capability providers."""

from __future__ import annotations

from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from ..contracts import (
    DocumentEnvelope,
    DocumentSource,
    ErrorCode,
    EvaluationResult,
    MigrationResult,
    ParseResult,
    ProviderState,
    RecognitionCandidate,
    RecognitionResult,
    RenderProfile,
    RenderResult,
    SemanticVersion,
    SourceFormat,
)
from ..discovery import DuplicateProviderIdError
from ..registry import ProviderRegistry, ProviderUnavailableError, UnknownAppError
from . import (
    ServiceBoundaryError,
    ServicePolicy,
    boundary_error,
    ensure_contained_inputs,
    ensure_contained_path,
    ensure_contained_source,
    ensure_payload_size,
    invoke_with_timeout,
    without_places_outside,
)

_ModelT = TypeVar("_ModelT", bound=BaseModel)


def _validated_provider_model(value: Any, model: type[_ModelT], method: str) -> _ModelT:
    if not isinstance(value, model):
        raise boundary_error(
            "provider_output_invalid",
            f"provider {method}() must return {model.__name__}",
            status_code=502,
            details={"method": method, "expected_model": model.__name__},
        )
    try:
        return model.model_validate(
            value.model_dump(mode="python", round_trip=True, warnings=False)
        )
    except (TypeError, ValueError, ValidationError) as exception:
        raise boundary_error(
            "provider_output_invalid",
            f"provider returned an invalid {model.__name__} from {method}(): {exception}",
            status_code=502,
            details={"method": method, "expected_model": model.__name__},
        ) from exception


class DocumentService:
    """Validate policies and shared contracts around every document provider call."""

    def __init__(
        self,
        registry: ProviderRegistry,
        *,
        policy: ServicePolicy | None = None,
    ) -> None:
        self.registry = registry
        self.policy = policy or ServicePolicy()

    def _call(self, app_id: str, method: str, *args: Any) -> Any:
        try:
            return invoke_with_timeout(
                self.registry,
                app_id=app_id,
                method=method,
                args=args,
                policy=self.policy,
            )
        except ServiceBoundaryError:
            raise
        except UnknownAppError as exception:
            raise ServiceBoundaryError(exception.error, 404) from exception
        except ProviderUnavailableError as exception:
            status_code = (
                409 if exception.error.code == ErrorCode.INCOMPATIBLE_PROVIDER_MAJOR else 503
            )
            raise ServiceBoundaryError(exception.error, status_code) from exception
        except DuplicateProviderIdError as exception:
            raise ServiceBoundaryError(exception.error, 409) from exception

    def _validate_document(self, app_id: str, document: DocumentEnvelope) -> None:
        if document.app_id != app_id:
            raise boundary_error(
                "document_app_mismatch",
                f"document belongs to {document.app_id!r}, not selected app {app_id!r}",
                status_code=409,
                details={
                    "app_id": app_id,
                    "document_app_id": document.app_id,
                    "stage": "document-selection",
                },
            )
        ensure_payload_size(document, policy=self.policy)
        ensure_contained_source(document.source, policy=self.policy)

    def _confirm_inputs(self, document: DocumentEnvelope) -> None:
        """Refuse an input file outside the allowed folders. The files are not opened here."""
        ensure_contained_inputs(
            {"authored": document.authored, "normalized": document.normalized},
            policy=self.policy,
            base=ensure_contained_source(document.source, policy=self.policy),
        )

    def recognize(
        self,
        content: bytes,
        source: DocumentSource | None = None,
    ) -> RecognitionResult:
        ensure_payload_size(content, policy=self.policy)
        ensure_contained_source(source, policy=self.policy)

        try:
            inventory = self.registry.inventory()
        except DuplicateProviderIdError as exception:
            raise ServiceBoundaryError(exception.error, 409) from exception
        candidates: list[RecognitionCandidate] = []
        failures: list[ServiceBoundaryError] = []
        for installed in inventory.apps:
            if installed.state not in {ProviderState.AVAILABLE, ProviderState.DEGRADED}:
                continue
            try:
                raw = self._call(installed.app_id, "recognize", content, source)
                candidate = _validated_provider_model(raw, RecognitionCandidate, "recognize")
                expected_provider_id = (
                    installed.descriptor.provider_id if installed.descriptor is not None else ""
                )
                if candidate.app_id != installed.app_id or (
                    expected_provider_id and candidate.provider_id != expected_provider_id
                ):
                    raise boundary_error(
                        "provider_output_invalid",
                        "recognition candidate identity does not match its provider registration",
                        status_code=502,
                        details={
                            "registered_app_id": installed.app_id,
                            "candidate_app_id": candidate.app_id,
                            "registered_provider_id": expected_provider_id,
                            "candidate_provider_id": candidate.provider_id,
                            "stage": "recognition-validation",
                        },
                    )
                if candidate.score >= self.policy.minimum_recognition_score:
                    candidates.append(candidate)
            except ServiceBoundaryError as exception:
                failures.append(exception)

        if not candidates and failures:
            raise failures[0]
        candidates.sort(key=lambda item: (-item.score, item.app_id, item.provider_id))
        return RecognitionResult(
            candidates=tuple(candidates),
            ambiguity_threshold=self.policy.ambiguity_margin,
        )

    def parse(
        self,
        app_id: str,
        content: bytes,
        source: DocumentSource,
    ) -> ParseResult:
        ensure_payload_size(content, policy=self.policy)
        ensure_contained_source(source, policy=self.policy)
        result = _validated_provider_model(
            self._call(app_id, "parse", content, source), ParseResult, "parse"
        )
        if result.document is not None:
            self._validate_document(app_id, result.document)
        ensure_payload_size(result, policy=self.policy, response=True)
        return result

    def evaluate(self, app_id: str, document: DocumentEnvelope) -> EvaluationResult:
        self._validate_document(app_id, document)
        self._confirm_inputs(document)
        result = _validated_provider_model(
            self._call(app_id, "evaluate", document), EvaluationResult, "evaluate"
        )
        self._validate_document(app_id, result.document)
        if result.document.authored != document.authored:
            raise boundary_error(
                "authored_document_replaced",
                "provider evaluation replaced the authored document; normalization must remain separate",
                status_code=502,
                details={"app_id": app_id, "stage": "evaluation-validation"},
            )
        if (
            result.document.schema_id != document.schema_id
            or result.document.schema_version != document.schema_version
        ):
            raise boundary_error(
                "provider_output_invalid",
                "provider evaluation changed document schema identity without migration",
                status_code=502,
                details={"app_id": app_id, "stage": "evaluation-validation"},
            )
        ensure_payload_size(result, policy=self.policy, response=True)
        return result

    def normalize(
        self, app_id: str, document: DocumentEnvelope, *, confirm_inputs: bool = True
    ) -> DocumentEnvelope:
        """Normalize a document. ``confirm_inputs=False`` is for a caller that has reported its
        inputs already and asks only whether the document has the right form."""
        self._validate_document(app_id, document)
        if confirm_inputs:
            self._confirm_inputs(document)
        result = _validated_provider_model(
            self._call(app_id, "normalize", document), DocumentEnvelope, "normalize"
        )
        self._validate_document(app_id, result)
        if result.authored != document.authored:
            raise boundary_error(
                "authored_document_replaced",
                "provider normalization replaced the authored document",
                status_code=502,
                details={"app_id": app_id, "stage": "normalization-validation"},
            )
        if result.normalized is None:
            raise boundary_error(
                "provider_output_invalid",
                "provider normalize() returned no normalized document",
                status_code=502,
                details={"app_id": app_id, "stage": "normalization-validation"},
            )
        if (
            result.schema_id != document.schema_id
            or result.schema_version != document.schema_version
        ):
            raise boundary_error(
                "provider_output_invalid",
                "provider normalization changed document schema identity",
                status_code=502,
                details={"app_id": app_id, "stage": "normalization-validation"},
            )
        resolutions = (result.model_extra or {}).get("resource_resolutions", ())
        if self.policy.allowed_roots and resolutions:
            # The provider says itself which files it found, whatever their fields are called.
            for item in resolutions if confirm_inputs else ():
                pointer = f"/authored{item['pointer']}"
                ensure_contained_path(item["resolved"], policy=self.policy, pointer=pointer)
            kept = tuple(without_places_outside(item, self.policy) for item in resolutions)
            result = result.model_copy(update={"resource_resolutions": kept})
        ensure_payload_size(result, policy=self.policy, response=True)
        return result

    def migrate(
        self,
        app_id: str,
        document: DocumentEnvelope,
        target_version: SemanticVersion,
    ) -> MigrationResult:
        self._validate_document(app_id, document)
        result = _validated_provider_model(
            self._call(app_id, "migrate", document, target_version),
            MigrationResult,
            "migrate",
        )
        if result.from_app_id != app_id or result.from_version != document.schema_version:
            raise boundary_error(
                "provider_output_invalid",
                "provider migration source identity does not match the request",
                status_code=502,
                details={"app_id": app_id, "stage": "migration-validation"},
            )
        if result.to_version != target_version:
            raise boundary_error(
                "document_version_mismatch",
                "provider migration result does not match the requested target version",
                status_code=502,
                details={
                    "requested": str(target_version),
                    "returned": str(result.to_version),
                    "stage": "migration-validation",
                },
            )
        ensure_payload_size(result, policy=self.policy, response=True)
        return result

    def render(
        self,
        app_id: str,
        document: DocumentEnvelope,
        profile: RenderProfile,
        format: SourceFormat,
        *,
        use_normalized: bool = False,
    ) -> RenderResult:
        self._validate_document(app_id, document)
        selected = document
        if use_normalized:
            if document.normalized is None:
                raise boundary_error(
                    "normalized_document_unavailable",
                    "normalized rendering was requested but no normalized document is present",
                    status_code=409,
                    details={"app_id": app_id, "stage": "render-selection"},
                )
        else:
            selected = document.model_copy(update={"normalized": None, "provider_revision": ""})
        result = _validated_provider_model(
            self._call(app_id, "render", selected, profile, format), RenderResult, "render"
        )
        if result.profile is not profile or result.format is not format:
            raise boundary_error(
                "provider_output_invalid",
                "provider render result does not match the requested profile and format",
                status_code=502,
                details={"app_id": app_id, "stage": "render-validation"},
            )
        ensure_payload_size(result, policy=self.policy, response=True)
        return result


__all__ = ["DocumentService"]
