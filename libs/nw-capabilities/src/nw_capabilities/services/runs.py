"""Provider-neutral run preparation at the service/provider boundary."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from pydantic import ValidationError

from ..contracts import DocumentEnvelope, ErrorCode, RunOptions, RunSpec
from ..discovery import DuplicateProviderIdError
from ..provider_runtime import ProviderMethodMissing
from ..registry import ProviderRegistry, ProviderUnavailableError, UnknownAppError
from . import (
    ServiceBoundaryError,
    ServicePolicy,
    boundary_error,
    ensure_contained_inputs,
    ensure_contained_source,
    ensure_embedded_paths,
    ensure_payload_size,
    invoke_with_timeout,
)
from .run_options import NO_RUN_OPTIONS, RunOptionsService, options_unsupported


class RunPreparationService:
    """Validate documents and structured RunSpec data around ``prepare_run``."""

    def __init__(
        self,
        registry: ProviderRegistry,
        *,
        policy: ServicePolicy | None = None,
        run_options: RunOptionsService | None = None,
    ) -> None:
        self.registry = registry
        self.policy = policy or ServicePolicy()
        self.run_options = run_options or RunOptionsService(registry, policy=self.policy)

    def _call(self, app_id: str, document: DocumentEnvelope, options: RunOptions | None) -> Any:
        """Without options the provider gets the document alone, as providers without them expect."""
        machine = None
        if options is not None:
            machine = self.run_options.for_start(app_id).machine
        try:
            return invoke_with_timeout(
                self.registry,
                app_id=app_id,
                method="prepare_run",
                args=(document,) if options is None else (document, options),
                policy=replace(
                    self.policy,
                    provider_timeout_seconds=self.policy.run_preparation_timeout_seconds,
                ),
                machine=machine,
            )
        except ServiceBoundaryError:
            raise
        except ProviderMethodMissing as exception:
            raise options_unsupported(app_id, NO_RUN_OPTIONS) from exception
        except UnknownAppError as exception:
            raise ServiceBoundaryError(exception.error, 404) from exception
        except ProviderUnavailableError as exception:
            status_code = (
                409 if exception.error.code == ErrorCode.INCOMPATIBLE_PROVIDER_MAJOR else 503
            )
            raise ServiceBoundaryError(exception.error, status_code) from exception
        except DuplicateProviderIdError as exception:
            raise ServiceBoundaryError(exception.error, 409) from exception

    def _ensure_contained(self, document: DocumentEnvelope) -> None:
        """Check the path of the document's file, and from its folder the paths it names.

        A provider reads the inputs to prepare the run, so what they include is checked as well.
        """
        folder = ensure_contained_source(document.source, policy=self.policy)
        ensure_contained_inputs(
            {"authored": document.authored, "normalized": document.normalized},
            policy=self.policy,
            base=folder,
            contents=True,
        )
        ensure_embedded_paths(
            document.model_copy(update={"source": None}), policy=self.policy, base=folder
        )

    def prepare_run(
        self,
        app_id: str,
        document: DocumentEnvelope,
        options: RunOptions | None = None,
    ) -> RunSpec:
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
        self._ensure_contained(document)

        raw = self._call(app_id, document, options)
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
