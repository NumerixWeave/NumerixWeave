"""Operation discovery and bounded invocation over capability providers."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from ..contracts import (
    AppManifest,
    ErrorCode,
    OperationRequest,
    OperationResult,
    OperationSafety,
    OperationSpec,
    SchemaBundle,
    SchemaRef,
)
from ..discovery import DuplicateProviderIdError
from ..registry import ProviderRegistry, ProviderUnavailableError, UnknownAppError
from . import (
    ServiceBoundaryError,
    ServicePolicy,
    boundary_error,
    ensure_contained_inputs,
    ensure_embedded_paths,
    ensure_payload_size,
    invoke_with_timeout,
    unavailable_status,
)

_ModelT = TypeVar("_ModelT", bound=BaseModel)
_ResultT = TypeVar("_ResultT")


def _validated_model(value: Any, model: type[_ModelT], method: str) -> _ModelT:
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


def _resolve_local_ref(root: dict[str, Any], reference: str) -> Any:
    if reference == "#":
        return root
    if not reference.startswith("#/"):
        raise ValueError(f"only local JSON Schema references are supported, got {reference!r}")
    current: Any = root
    for raw_token in reference[2:].split("/"):
        token = raw_token.replace("~1", "/").replace("~0", "~")
        if isinstance(current, dict) and token in current:
            current = current[token]
        else:
            raise ValueError(f"JSON Schema reference {reference!r} does not resolve")
    return current


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "null":
        return value is None
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return (
            isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        )
    if expected == "string":
        return isinstance(value, str)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    return False


def _validate_instance(
    value: Any,
    schema: Any,
    root: dict[str, Any],
    *,
    pointer: str = "",
    depth: int = 0,
) -> None:
    if depth > 64:
        raise ValueError("JSON Schema validation exceeded the recursion limit")
    if schema is True:
        return
    if schema is False:
        raise ValueError(f"value at {pointer or '/'} is rejected by the schema")
    if not isinstance(schema, dict):
        raise ValueError("provider JSON Schema is not an object or boolean")
    if "$ref" in schema:
        _validate_instance(
            value,
            _resolve_local_ref(root, schema["$ref"]),
            root,
            pointer=pointer,
            depth=depth + 1,
        )
        return
    expected = schema.get("type")
    if expected is not None:
        expected_types = (expected,) if isinstance(expected, str) else tuple(expected)
        if not any(_matches_type(value, item) for item in expected_types):
            raise ValueError(
                f"value at {pointer or '/'} does not match JSON Schema type {expected!r}"
            )
    if "const" in schema and value != schema["const"]:
        raise ValueError(f"value at {pointer or '/'} does not match const")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"value at {pointer or '/'} is not one of the enum choices")

    for child in schema.get("allOf", ()):
        _validate_instance(value, child, root, pointer=pointer, depth=depth + 1)
    if "anyOf" in schema and not any(
        _instance_is_valid(value, child, root, pointer, depth + 1) for child in schema["anyOf"]
    ):
        raise ValueError(f"value at {pointer or '/'} does not match anyOf")
    if "oneOf" in schema:
        matches = sum(
            _instance_is_valid(value, child, root, pointer, depth + 1) for child in schema["oneOf"]
        )
        if matches != 1:
            raise ValueError(f"value at {pointer or '/'} must match exactly one oneOf branch")
    if "not" in schema and _instance_is_valid(value, schema["not"], root, pointer, depth + 1):
        raise ValueError(f"value at {pointer or '/'} matches a forbidden schema")

    if isinstance(value, dict):
        required = schema.get("required", ())
        missing = [key for key in required if key not in value]
        if missing:
            raise ValueError(f"object at {pointer or '/'} is missing required keys {missing}")
        properties = schema.get("properties", {})
        for key, child in value.items():
            child_pointer = f"{pointer}/{key}" if pointer else f"/{key}"
            if key in properties:
                _validate_instance(
                    child,
                    properties[key],
                    root,
                    pointer=child_pointer,
                    depth=depth + 1,
                )
            elif schema.get("additionalProperties") is False:
                raise ValueError(f"object at {pointer or '/'} has unknown key {key!r}")
            elif isinstance(schema.get("additionalProperties"), dict):
                _validate_instance(
                    child,
                    schema["additionalProperties"],
                    root,
                    pointer=child_pointer,
                    depth=depth + 1,
                )
    elif isinstance(value, list) and "items" in schema:
        for index, child in enumerate(value):
            _validate_instance(
                child,
                schema["items"],
                root,
                pointer=f"{pointer}/{index}",
                depth=depth + 1,
            )
    elif isinstance(value, str):
        if len(value) < schema.get("minLength", 0):
            raise ValueError(f"string at {pointer or '/'} is shorter than minLength")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            raise ValueError(f"string at {pointer or '/'} is longer than maxLength")
        if "pattern" in schema and re.search(schema["pattern"], value) is None:
            raise ValueError(f"string at {pointer or '/'} does not match pattern")


def _instance_is_valid(
    value: Any,
    schema: Any,
    root: dict[str, Any],
    pointer: str,
    depth: int,
) -> bool:
    try:
        _validate_instance(value, schema, root, pointer=pointer, depth=depth)
    except ValueError:
        return False
    return True


class OperationService:
    """Validate operation metadata, request policy, and returned contracts."""

    def __init__(
        self,
        registry: ProviderRegistry,
        *,
        policy: ServicePolicy | None = None,
    ) -> None:
        self.registry = registry
        self.policy = policy or ServicePolicy()

    def _call(
        self,
        app_id: str,
        method: str,
        *args: Any,
        timeout_seconds: float | None = None,
        policy: ServicePolicy | None = None,
    ) -> Any:
        policy = policy or self.policy
        if timeout_seconds is not None:
            policy = replace(policy, provider_timeout_seconds=timeout_seconds)
        try:
            return invoke_with_timeout(
                self.registry,
                app_id=app_id,
                method=method,
                args=args,
                policy=policy,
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

    def list(self, app_id: str) -> tuple[OperationSpec, ...]:
        raw = self._call(app_id, "operations")
        if not isinstance(raw, tuple):
            raise boundary_error(
                "provider_output_invalid",
                "provider operations() must return tuple[OperationSpec, ...]",
                status_code=502,
                details={"app_id": app_id, "stage": "operation-discovery"},
            )
        operations = tuple(_validated_model(item, OperationSpec, "operations") for item in raw)
        operation_ids = [item.id for item in operations]
        if len(set(operation_ids)) != len(operation_ids):
            raise boundary_error(
                "provider_output_invalid",
                "provider returned duplicate operation ids",
                status_code=502,
                details={"app_id": app_id, "operation_ids": operation_ids},
            )
        for operation in operations:
            streaming = (operation.model_extra or {}).get("streaming", False)
            if not isinstance(streaming, bool):
                raise boundary_error(
                    "provider_output_invalid",
                    f"operation {operation.id!r} has non-boolean streaming metadata",
                    status_code=502,
                    details={"app_id": app_id, "operation_id": operation.id},
                )
        ensure_payload_size(operations, policy=self.policy, response=True)
        return operations

    @staticmethod
    def _metadata(ask: Callable[[str], _ResultT], app_id: str) -> _ResultT:
        """Ask the registry for one kind of metadata; its failures become service failures."""
        try:
            return ask(app_id)
        except UnknownAppError as exception:
            raise ServiceBoundaryError(exception.error, 404) from exception
        except ProviderUnavailableError as exception:
            status_code = unavailable_status(exception.error)
            raise ServiceBoundaryError(exception.error, status_code) from exception

    def _schema_bundle(self, app_id: str, reference: SchemaRef) -> SchemaBundle:
        for bundle in self._metadata(self.registry.schemas, app_id):
            revision_matches = not reference.revision or bundle.revision == reference.revision
            if (
                bundle.schema_id == reference.schema_id
                and bundle.version == reference.version
                and revision_matches
            ):
                return bundle
        raise boundary_error(
            "provider_output_invalid",
            f"operation references missing schema {reference.schema_id!r}",
            status_code=502,
            details={"app_id": app_id, "schema_id": reference.schema_id},
        )

    def _validate_schema_value(
        self,
        app_id: str,
        reference: SchemaRef,
        value: Any,
        *,
        stage: str,
    ) -> None:
        bundle = self._schema_bundle(app_id, reference)
        try:
            _validate_instance(value, bundle.root, bundle.root)
        except (TypeError, ValueError, re.error) as exception:
            code = "operation_input_invalid" if stage == "input" else "provider_output_invalid"
            status = 422 if stage == "input" else 502
            raise boundary_error(
                code,
                f"operation {stage} does not match schema {reference.schema_id!r}: {exception}",
                status_code=status,
                details={"app_id": app_id, "schema_id": reference.schema_id, "stage": stage},
            ) from exception

    def _check_capability(self, app_id: str, operation: OperationSpec) -> None:
        if not operation.requires_capability:
            return
        raw_manifest = self._metadata(self.registry.manifest, app_id)
        manifest = _validated_model(raw_manifest, AppManifest, "manifest")
        capability = next(
            (item for item in manifest.capabilities if item.id == operation.requires_capability),
            None,
        )
        if capability is None or not capability.available:
            reason = (
                capability.unavailable_reason
                if capability is not None
                else "the provider manifest does not declare it"
            )
            raise boundary_error(
                "capability_unavailable",
                f"operation requires unavailable capability {operation.requires_capability!r}: {reason}",
                status_code=409,
                details={
                    "app_id": app_id,
                    "operation_id": operation.id,
                    "capability_id": operation.requires_capability,
                },
            )

    @staticmethod
    def _timeout_seconds(operation: OperationSpec) -> float | None:
        raw = (operation.model_extra or {}).get("timeout_seconds")
        if raw is None:
            return None
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise boundary_error(
                "provider_output_invalid",
                f"operation {operation.id!r} has a non-numeric timeout_seconds",
                status_code=502,
                details={"operation_id": operation.id, "stage": "operation-discovery"},
            )
        timeout = float(raw)
        if not math.isfinite(timeout) or timeout <= 0:
            raise boundary_error(
                "provider_output_invalid",
                f"operation {operation.id!r} has a non-positive timeout_seconds",
                status_code=502,
                details={"operation_id": operation.id, "stage": "operation-discovery"},
            )
        return timeout

    def _confirm_inputs(self, value: Any) -> None:
        """With allowed roots, refuse an input that leads out of them, before a provider reads it.

        A whole ``document`` comes without its folder and no operation opens the files that it
        names, so only its absolute paths are judged.
        """
        ensure_embedded_paths(value, policy=self.policy, pointer="/input")
        document = value.get("document") if isinstance(value, dict) else None
        if document is not None:
            value = {key: child for key, child in value.items() if key != "document"}
            ensure_contained_inputs(
                document, policy=self.policy, pointer="/input/document", absolute_only=True
            )
        ensure_contained_inputs(value, policy=self.policy, pointer="/input", contents=True)

    def _policy_for(self, value: Any) -> ServicePolicy:
        """Let the provider work in the folder that holds ``path``.

        Operations read nothing outside the directory of the provider, so a file in another
        allowed folder needs a call that works there.
        """
        raw_path = value.get("path") if isinstance(value, dict) else None
        if not self.policy.allowed_roots or not isinstance(raw_path, str):
            return self.policy
        place = Path(os.path.realpath(raw_path))
        if not os.path.isabs(raw_path) or place.is_relative_to(
            self.policy.working_directory.resolve()
        ):
            return self.policy
        root = next(item for item in self.policy.roots if place.is_relative_to(item))
        return replace(self.policy, provider_directory=root)

    def invoke(
        self,
        app_id: str,
        request: OperationRequest,
        *,
        allow_side_effects: bool = False,
    ) -> OperationResult:
        if request.app_id != app_id:
            raise boundary_error(
                "operation_app_mismatch",
                f"operation request belongs to {request.app_id!r}, not {app_id!r}",
                status_code=409,
                details={"app_id": app_id, "request_app_id": request.app_id},
            )
        self._confirm_inputs(request.input)
        ensure_payload_size(request, policy=self.policy)
        operations = self.list(app_id)
        operation = next((item for item in operations if item.id == request.operation_id), None)
        if operation is None:
            raise boundary_error(
                "operation_not_found",
                f"provider {app_id!r} does not declare operation {request.operation_id!r}",
                status_code=404,
                details={"app_id": app_id, "operation_id": request.operation_id},
            )
        if not operation.available:
            raise boundary_error(
                "operation_unavailable",
                operation.unavailable_reason,
                status_code=409,
                details={"app_id": app_id, "operation_id": operation.id},
            )
        self._check_capability(app_id, operation)
        if operation.safety is OperationSafety.MUTATES_WORKSPACE and not allow_side_effects:
            raise boundary_error(
                "operation_confirmation_required",
                f"operation {operation.id!r} mutates the workspace and requires confirmation",
                status_code=409,
                details={"app_id": app_id, "operation_id": operation.id},
            )
        if (operation.model_extra or {}).get("streaming", False):
            raise boundary_error(
                "operation_streaming_unsupported",
                f"operation {operation.id!r} is streaming and cannot use the buffered endpoint",
                status_code=409,
                details={"app_id": app_id, "operation_id": operation.id},
            )
        if operation.input_schema is not None:
            self._validate_schema_value(
                app_id, operation.input_schema, request.input, stage="input"
            )

        result = _validated_model(
            self._call(
                app_id,
                "invoke_operation",
                request,
                timeout_seconds=self._timeout_seconds(operation),
                policy=self._policy_for(request.input),
            ),
            OperationResult,
            "invoke_operation",
        )
        if result.operation_id != request.operation_id:
            raise boundary_error(
                "provider_output_invalid",
                "operation result id does not match the invoked operation",
                status_code=502,
                details={
                    "app_id": app_id,
                    "requested_operation_id": request.operation_id,
                    "returned_operation_id": result.operation_id,
                },
            )
        # A failed operation has no output; its error says why.
        if result.ok and operation.output_schema is not None:
            self._validate_schema_value(
                app_id, operation.output_schema, result.output, stage="output"
            )
        ensure_embedded_paths(result, policy=self.policy)
        ensure_payload_size(result, policy=self.policy, response=True)
        return result


__all__ = ["OperationService"]
