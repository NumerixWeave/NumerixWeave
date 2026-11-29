"""TiFEM-owned generic operation descriptors and invocation adapters."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from nw_capabilities.contracts import (
    JSON_SCHEMA_2020_12,
    CoreCapability,
    Diagnostic,
    DiagnosticSource,
    ErrorCode,
    ErrorEnvelope,
    OperationRequest,
    OperationResult,
    OperationSafety,
    OperationSpec,
    RecoveryHint,
    SchemaBundle,
    SemanticVersion,
    Severity,
)

from .resources import (
    ResourceContainmentError,
    contained_resource_path,
    mesh_resource_id,
    project_mesh_facts,
)

MESH_INSPECT_OPERATION_ID = "resource.mesh.inspect"
FLOWTRACE_PREVIEW_OPERATION_ID = "analysis.flowtrace.preview"

_VERSION = SemanticVersion(major=1, minor=0, patch=0)
_MESH_INPUT_SCHEMA_ID = "https://numerixweave.invalid/schemas/tifem/mesh-inspect-input"
_MESH_OUTPUT_SCHEMA_ID = "https://numerixweave.invalid/schemas/tifem/mesh-inspect-output"
_FLOWTRACE_INPUT_SCHEMA_ID = "https://numerixweave.invalid/schemas/tifem/flowtrace-preview-input"
_FLOWTRACE_OUTPUT_SCHEMA_ID = "https://numerixweave.invalid/schemas/tifem/flowtrace-preview-output"
_MESH_FILE_FILTERS = (
    {
        "label": "Finite-element mesh",
        "extensions": (".inp", ".msh", ".vtu"),
        "media_types": (
            "application/vnd.abaqus",
            "application/vnd.gmsh",
            "model/vnd.vtu",
        ),
    },
)


def _schema_bundle(schema_id: str, body: dict[str, Any]) -> SchemaBundle:
    root = {"$schema": JSON_SCHEMA_2020_12, "$id": schema_id, **body}
    encoded = json.dumps(root, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return SchemaBundle(
        schema_id=schema_id,
        version=_VERSION,
        revision=f"sha256:{hashlib.sha256(encoded).hexdigest()}",
        root=root,
    )


def operation_schema_bundles() -> tuple[SchemaBundle, ...]:
    """Self-contained schemas referenced by TiFEM operation descriptors."""
    return (
        _schema_bundle(
            _MESH_INPUT_SCHEMA_ID,
            {
                "type": "object",
                "properties": {"path": {"type": "string", "minLength": 1}},
                "required": ["path"],
                "additionalProperties": False,
            },
        ),
        _schema_bundle(
            _MESH_OUTPUT_SCHEMA_ID,
            {
                "type": "object",
                "properties": {
                    "resource_id": {"type": "string", "minLength": 1},
                    "catalogs": {"type": "array", "items": {"type": "object"}},
                },
                "required": ["resource_id", "catalogs"],
                "additionalProperties": False,
            },
        ),
        _schema_bundle(
            _FLOWTRACE_INPUT_SCHEMA_ID,
            {
                "type": "object",
                "properties": {"document": {"type": "object"}},
                "required": ["document"],
                "additionalProperties": False,
            },
        ),
        _schema_bundle(
            _FLOWTRACE_OUTPUT_SCHEMA_ID,
            {
                "type": "object",
                "properties": {
                    "mermaid_src": {"type": "string", "minLength": 1},
                    "decisions": {"type": "array", "items": {"type": "object"}},
                    "evidence": {"type": "array", "items": {"type": "object"}},
                },
                "required": ["mermaid_src", "decisions"],
                "additionalProperties": False,
            },
        ),
    )


def _schema_ref(schema_id: str):
    bundle = next(item for item in operation_schema_bundles() if item.schema_id == schema_id)
    return bundle.ref


def _flowtrace_availability() -> tuple[bool, str]:
    from tifem.capabilities.support import flowtrace

    if flowtrace.is_available():
        return True, ""
    return (
        False,
        "The optional nw-flowtrace package is not installed; it is only available from a NumerixWeave source checkout.",
    )


def operation_specs() -> tuple[OperationSpec, ...]:
    """Declare provider-owned operations without invoking either slow authority."""
    flowtrace_available, unavailable_reason = _flowtrace_availability()
    return (
        OperationSpec(
            id=MESH_INSPECT_OPERATION_ID,
            title="Inspect finite-element mesh",
            description="Inspect a mesh and return generic facts, tables, references, and catalogs.",
            safety=OperationSafety.READ_ONLY,
            input_schema=_schema_ref(_MESH_INPUT_SCHEMA_ID),
            output_schema=_schema_ref(_MESH_OUTPUT_SCHEMA_ID),
            requires_capability=CoreCapability.OPERATION_INVOKE,
            file_filters=_MESH_FILE_FILTERS,
            side_effects=False,
            resource_kind="mesh",
        ),
        OperationSpec(
            id=FLOWTRACE_PREVIEW_OPERATION_ID,
            title="Preview execution flow",
            description="Build the optional static execution-flow preview on explicit invocation.",
            safety=OperationSafety.READ_ONLY,
            input_schema=_schema_ref(_FLOWTRACE_INPUT_SCHEMA_ID),
            output_schema=_schema_ref(_FLOWTRACE_OUTPUT_SCHEMA_ID),
            requires_capability=CoreCapability.OPERATION_INVOKE,
            available=flowtrace_available,
            unavailable_reason=unavailable_reason,
            side_effects=False,
            slow=True,
            timeout_seconds=180.0,
            opt_in=True,
        ),
    )


def _failure(
    operation_id: str,
    *,
    code: str,
    message: str,
    details: dict[str, Any] | None = None,
    recovery_action: str = "",
) -> OperationResult:
    recovery_hints = ()
    if recovery_action:
        recovery_hints = (RecoveryHint(action=recovery_action, message=message),)
    detail_values = details or {}
    return OperationResult(
        operation_id=operation_id,
        ok=False,
        diagnostics=(
            Diagnostic(
                code=code,
                severity=Severity.ERROR,
                message=message,
                source=DiagnosticSource.PROVIDER,
                details=detail_values,
            ),
        ),
        error=ErrorEnvelope(
            code=code,
            message=message,
            details=detail_values,
            producer_version=_VERSION,
            recovery_hints=recovery_hints,
        ),
    )


def _mesh_extensions_from_metadata() -> tuple[str, ...]:
    spec = next(item for item in operation_specs() if item.id == MESH_INSPECT_OPERATION_ID)
    metadata = spec.model_extra or {}
    filters = metadata.get("file_filters", ())
    return tuple(
        extension.lower()
        for file_filter in filters
        for extension in file_filter.get("extensions", ())
    )


def _invoke_mesh(request: OperationRequest, *, repository_root: str | Path) -> OperationResult:
    if not isinstance(request.input, dict) or not isinstance(request.input.get("path"), str):
        return _failure(
            request.operation_id,
            code="tifem.operation.input_invalid",
            message="Mesh inspection requires an object with a non-empty path string.",
        )
    authored = request.input["path"]
    try:
        path = contained_resource_path(authored, repository_root=repository_root)
    except ResourceContainmentError:
        return _failure(
            request.operation_id,
            code="tifem.resource.outside_root",
            message="The selected mesh is outside the provider's allowed resource root.",
            recovery_action="select_contained_resource",
        )
    extensions = _mesh_extensions_from_metadata()
    if path.suffix.lower() not in extensions:
        return _failure(
            request.operation_id,
            code="tifem.mesh.unsupported",
            message=f"Mesh extension {path.suffix.lower()!r} is not supported.",
            details={"allowed_extensions": list(extensions), "suffix": path.suffix.lower()},
            recovery_action="select_supported_resource",
        )
    if not path.is_file():
        return _failure(
            request.operation_id,
            code="tifem.resource.not_found",
            message=f"Mesh resource {path.name!r} does not exist or is not a file.",
            recovery_action="select_existing_resource",
        )

    from tifem.capabilities.support.mesh import probe

    try:
        facts = probe(path)
    except ValueError as exception:
        return _failure(
            request.operation_id,
            code="tifem.mesh.unsupported",
            message=str(exception),
            details={"exception_type": type(exception).__name__},
            recovery_action="select_supported_resource",
        )
    except Exception as exception:
        return _failure(
            request.operation_id,
            code="tifem.mesh.malformed",
            message="The selected mesh could not be parsed.",
            details={"exception_type": type(exception).__name__},
            recovery_action="repair_or_replace_resource",
        )

    resource_id = mesh_resource_id(path, repository_root=repository_root)
    projection = project_mesh_facts(facts, resource_id=resource_id)
    return OperationResult(
        operation_id=request.operation_id,
        ok=True,
        output={
            "resource_id": resource_id,
            "catalogs": [catalog.model_dump(mode="json") for catalog in projection.catalogs],
        },
        inspection=projection.inspection,
        diagnostics=projection.inspection.diagnostics,
    )


def _invoke_flowtrace(request: OperationRequest) -> OperationResult:
    if not isinstance(request.input, dict) or not isinstance(request.input.get("document"), dict):
        return _failure(
            request.operation_id,
            code="tifem.operation.input_invalid",
            message="Flowtrace preview requires an object containing a document mapping.",
        )
    from tifem.capabilities.support import flowtrace

    if not flowtrace.is_available():
        return _failure(
            request.operation_id,
            code=ErrorCode.CAPABILITY_UNAVAILABLE,
            message="Flowtrace preview is unavailable because nw-flowtrace is not installed.",
            recovery_action="install_tifem_flowtrace_extra",
        )
    try:
        preview = flowtrace.preview(request.input["document"])
    except TimeoutError:
        return _failure(
            request.operation_id,
            code="tifem.flowtrace.timeout",
            message="Flowtrace preview exceeded its operation time budget.",
            recovery_action="retry_operation",
        )
    except Exception as exception:
        return _failure(
            request.operation_id,
            code="tifem.flowtrace.failed",
            message="Flowtrace preview failed without affecting provider health.",
            details={"exception_type": type(exception).__name__},
            recovery_action="retry_operation",
        )
    if preview is None:
        return _failure(
            request.operation_id,
            code=ErrorCode.CAPABILITY_UNAVAILABLE,
            message="Flowtrace preview became unavailable before invocation completed.",
            recovery_action="install_tifem_flowtrace_extra",
        )
    return OperationResult(operation_id=request.operation_id, ok=True, output=dict(preview))


def invoke_tifem_operation(
    request: OperationRequest,
    *,
    repository_root: str | Path,
) -> OperationResult:
    """Invoke one declared TiFEM operation while containing app-owned failures."""
    if request.app_id != "tifem":
        return _failure(
            request.operation_id,
            code="tifem.operation.app_mismatch",
            message="This provider only accepts operation requests for app_id 'tifem'.",
        )
    if request.operation_id == MESH_INSPECT_OPERATION_ID:
        return _invoke_mesh(request, repository_root=repository_root)
    if request.operation_id == FLOWTRACE_PREVIEW_OPERATION_ID:
        return _invoke_flowtrace(request)
    return _failure(
        request.operation_id,
        code="tifem.operation.not_found",
        message=f"TiFEM does not declare operation {request.operation_id!r}.",
    )


__all__ = [
    "FLOWTRACE_PREVIEW_OPERATION_ID",
    "MESH_INSPECT_OPERATION_ID",
    "invoke_tifem_operation",
    "operation_schema_bundles",
    "operation_specs",
]
