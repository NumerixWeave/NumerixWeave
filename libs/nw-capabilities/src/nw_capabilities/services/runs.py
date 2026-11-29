"""Provider-neutral run preparation at the service/provider boundary."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from ..contracts import DocumentEnvelope, ErrorCode, RunSpec
from ..discovery import DuplicateProviderIdError
from ..registry import ProviderRegistry, ProviderUnavailableError, UnknownAppError
from . import (
    ServiceBoundaryError,
    ServicePolicy,
    boundary_error,
    ensure_embedded_paths,
    ensure_payload_size,
    invoke_with_timeout,
)


class RunPreparationService:
    """Validate documents and structured RunSpec data around ``prepare_run``."""

    def __init__(
        self,
        registry: ProviderRegistry,
        *,
        policy: ServicePolicy | None = None,
    ) -> None:
        self.registry = registry
        self.policy = policy or ServicePolicy()

    def _call(self, app_id: str, document: DocumentEnvelope) -> Any:
        try:
            return invoke_with_timeout(
                self.registry,
                app_id=app_id,
                method="prepare_run",
                args=(document,),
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

    def prepare_run(self, app_id: str, document: DocumentEnvelope) -> RunSpec:
        """Return one fully revalidated structured run specification."""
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
        ensure_embedded_paths(document, policy=self.policy)

        raw = self._call(app_id, document)
        if not isinstance(raw, RunSpec):
            raise boundary_error(
                "provider_output_invalid",
                "provider prepare_run() must return RunSpec",
                status_code=502,
                details={
                    "app_id": app_id,
                    "method": "prepare_run",
                    "expected_model": "RunSpec",
                },
            )
        try:
            spec = RunSpec.model_validate(
                raw.model_dump(mode="python", round_trip=True, warnings=False)
            )
        except (TypeError, ValueError, ValidationError) as exception:
            raise boundary_error(
                "provider_output_invalid",
                f"provider returned an invalid RunSpec from prepare_run(): {exception}",
                status_code=502,
                details={
                    "app_id": app_id,
                    "method": "prepare_run",
                    "expected_model": "RunSpec",
                },
            ) from exception
        ensure_payload_size(spec, policy=self.policy, response=True)
        return spec


__all__ = ["RunPreparationService"]
