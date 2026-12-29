"""TiPF-owned microstructure operations over provider-neutral resources."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from nw_capabilities.contracts import (
    JSON_SCHEMA_2020_12,
    SUMMARIZE_RUN_OPERATION_ID,
    CoreCapability,
    Diagnostic,
    DiagnosticSource,
    ErrorEnvelope,
    OperationRequest,
    OperationResult,
    OperationSafety,
    OperationSpec,
    RecoveryHint,
    ResourceColumn,
    ResourceFact,
    ResourceHandle,
    ResourceInspection,
    ResourceKind,
    ResourceTable,
    SchemaBundle,
    SemanticVersion,
    Severity,
)
from nw_capabilities.run_summaries import UNREADABLE, summary_operation, summary_result

MICROSTRUCTURE_INSPECT_OPERATION_ID = "resource.microstructure.inspect"

_V1 = SemanticVersion(major=1, minor=0, patch=0)
_INSPECT_INPUT_SCHEMA_ID = "https://numerixweave.invalid/schemas/tipf/microstructure-inspect-input"
_INSPECT_OUTPUT_SCHEMA_ID = (
    "https://numerixweave.invalid/schemas/tipf/microstructure-inspect-output"
)
_SUMMARY_OUTPUT_SCHEMA_ID = "https://numerixweave.invalid/schemas/tipf/run-summary-output"
_NPZ_FILTERS = (
    {
        "label": "NumPy voxel archive",
        "extensions": (".npz",),
        "media_types": ("application/x-npz",),
    },
)


class ResourceContainmentError(ValueError):
    """An authored resource path resolves outside the provider root."""


def _schema_bundle(schema_id: str, body: dict[str, Any]) -> SchemaBundle:
    root = {"$schema": JSON_SCHEMA_2020_12, "$id": schema_id, **body}
    encoded = json.dumps(root, sort_keys=True, separators=(",", ":")).encode()
    return SchemaBundle(
        schema_id=schema_id,
        version=_V1,
        revision=f"sha256:{hashlib.sha256(encoded).hexdigest()}",
        root=root,
    )


def operation_schema_bundles() -> tuple[SchemaBundle, ...]:
    """Return the self-contained schemas referenced by TiPF operations."""
    inspect_input = _schema_bundle(
        _INSPECT_INPUT_SCHEMA_ID,
        {
            "type": "object",
            "properties": {"path": {"type": "string", "minLength": 1}},
            "required": ["path"],
            "additionalProperties": False,
        },
    )
    inspect_output = _schema_bundle(
        _INSPECT_OUTPUT_SCHEMA_ID,
        {
            "type": "object",
            "properties": {"resource": {"type": "object"}},
            "required": ["resource"],
            "additionalProperties": False,
        },
    )
    summary_output = _schema_bundle(
        _SUMMARY_OUTPUT_SCHEMA_ID,
        {
            "type": "object",
            "properties": {
                "steps": {"type": "array", "items": {"type": "integer"}},
                "finished": {"type": "boolean"},
            },
            "required": ["steps", "finished"],
            "additionalProperties": False,
        },
    )
    return (inspect_input, inspect_output, summary_output)


def _schema_ref(schema_id: str):
    return next(
        bundle.ref for bundle in operation_schema_bundles() if bundle.schema_id == schema_id
    )


def operation_specs() -> tuple[OperationSpec, ...]:
    """Declare the read-only operations: microstructure inspection and run summary."""
    return (
        OperationSpec(
            id=MICROSTRUCTURE_INSPECT_OPERATION_ID,
            title="Inspect voxel microstructure",
            description="List the arrays of a voxel file (.npz) with their shapes and number types.",
            safety=OperationSafety.READ_ONLY,
            input_schema=_schema_ref(_INSPECT_INPUT_SCHEMA_ID),
            output_schema=_schema_ref(_INSPECT_OUTPUT_SCHEMA_ID),
            requires_capability=CoreCapability.OPERATION_INVOKE,
            file_filters=_NPZ_FILTERS,
            side_effects=False,
            resource_kind=ResourceKind.VOXEL_GRID,
        ),
        summary_operation(
            "Summarize a TiPF run",
            "Read the results of one run folder and return phase fractions, concentrations and "
            "their range at every step.",
            _schema_ref(_INSPECT_INPUT_SCHEMA_ID),
            _schema_ref(_SUMMARY_OUTPUT_SCHEMA_ID),
        ),
    )


def contained_resource_path(authored: str, *, repository_root: str | Path) -> Path:
    """Resolve a path without allowing traversal, home aliases, or symlink escape."""
    root = Path(repository_root).expanduser().resolve(strict=False)
    if not authored or "\x00" in authored:
        raise ResourceContainmentError("resource path is empty or contains a NUL byte")
    path = Path(authored)
    if path.parts and path.parts[0].startswith("~"):
        raise ResourceContainmentError("home-directory aliases are not permitted")
    resolved = (
        path.resolve(strict=False) if path.is_absolute() else (root / path).resolve(strict=False)
    )
    if not resolved.is_relative_to(root):
        raise ResourceContainmentError("resource path resolves outside the provider root")
    return resolved


def _resource_handle(path: Path, *, repository_root: str | Path) -> ResourceHandle:
    root = Path(repository_root).expanduser().resolve(strict=False)
    relative = path.resolve(strict=False).relative_to(root).as_posix()
    digest = hashlib.sha256(relative.encode()).hexdigest()[:24]
    return ResourceHandle(
        handle=f"resource:tipf-voxel-{digest}",
        kind=ResourceKind.VOXEL_GRID,
        label=path.name,
        media_type="application/x-npz",
        byte_length=path.stat().st_size,
    )


def _failure(
    operation_id: str,
    *,
    code: str,
    message: str,
    details: dict[str, Any] | None = None,
    recovery_action: str = "",
) -> OperationResult:
    payload = details or {}
    hints = (RecoveryHint(action=recovery_action, message=message),) if recovery_action else ()
    return OperationResult(
        operation_id=operation_id,
        ok=False,
        diagnostics=(
            Diagnostic(
                code=code,
                severity=Severity.ERROR,
                message=message,
                source=DiagnosticSource.PROVIDER,
                details=payload,
            ),
        ),
        error=ErrorEnvelope(
            code=code,
            message=message,
            details=payload,
            producer_version=_V1,
            recovery_hints=hints,
        ),
    )


def _inspect_path(
    path: Path,
    *,
    repository_root: str | Path,
) -> tuple[ResourceHandle, ResourceInspection]:
    rows: list[tuple[str, str, str]] = []
    schema_version: int | None = None
    with np.load(path, allow_pickle=False) as archive:
        keys = sorted(archive.files)
        if not keys:
            raise ValueError("NPZ archive contains no arrays")
        for key in keys:
            array = np.asarray(archive[key])
            rows.append(
                (key, "x".join(str(size) for size in array.shape) or "scalar", str(array.dtype))
            )
            if key == "schema_version" and array.size:
                schema_version = int(array.flat[0])

    handle = _resource_handle(path, repository_root=repository_root)
    facts = [
        ResourceFact(label="Archive array count", value=len(rows)),
        ResourceFact(label="Format", value="npz"),
    ]
    if schema_version is not None:
        facts.append(ResourceFact(label="Schema version", value=schema_version))
    inspection = ResourceInspection(
        resource=handle,
        facts=tuple(facts),
        tables=(
            ResourceTable(
                title="Arrays",
                columns=(
                    ResourceColumn(key="name", label="Array"),
                    ResourceColumn(key="shape", label="Shape"),
                    ResourceColumn(key="dtype", label="Dtype"),
                ),
                rows=tuple(rows),
            ),
        ),
    )
    return handle, inspection


def _invoke_inspect(
    request: OperationRequest,
    *,
    repository_root: str | Path,
) -> OperationResult:
    if not isinstance(request.input, dict) or not isinstance(request.input.get("path"), str):
        return _failure(
            request.operation_id,
            code="tipf.operation.input_invalid",
            message="Microstructure inspection requires an object with a path string.",
        )
    try:
        path = contained_resource_path(request.input["path"], repository_root=repository_root)
    except ResourceContainmentError as exception:
        return _failure(
            request.operation_id,
            code="tipf.resource.outside_root",
            message=str(exception),
            recovery_action="select_contained_resource",
        )
    if path.suffix.lower() != ".npz":
        return _failure(
            request.operation_id,
            code="tipf.resource.unsupported",
            message="TiPF microstructure inspection supports .npz resources only.",
            recovery_action="select_supported_resource",
        )
    if not path.is_file():
        return _failure(
            request.operation_id,
            code="tipf.resource.not_found",
            message=f"Microstructure resource {path.name!r} does not exist.",
            recovery_action="select_existing_resource",
        )
    try:
        handle, inspection = _inspect_path(path, repository_root=repository_root)
    except (OSError, ValueError) as exception:
        return _failure(
            request.operation_id,
            code="tipf.resource.malformed",
            message="The selected NPZ microstructure could not be inspected.",
            details={"exception_type": type(exception).__name__, "reason": str(exception)},
            recovery_action="repair_or_replace_resource",
        )
    return OperationResult(
        operation_id=request.operation_id,
        ok=True,
        output={"resource": handle.model_dump(mode="json")},
        inspection=inspection,
    )


def _invoke_summary(request: OperationRequest, *, repository_root: str | Path) -> OperationResult:
    from .results import summarize_run

    authored = request.input.get("path") if isinstance(request.input, dict) else None
    try:
        folder = contained_resource_path(str(authored or ""), repository_root=repository_root)
        return summary_result("tipf", folder, summarize_run(folder))
    except ResourceContainmentError as exception:
        return _failure(
            request.operation_id,
            code="tipf.resource.outside_root",
            message=str(exception),
            recovery_action="select_contained_resource",
        )
    except UNREADABLE as exception:
        return _failure(
            request.operation_id,
            code="tipf.results.unreadable",
            message=f"The results of this run cannot be read: {str(exception)[:300]}",
            details={"exception_type": type(exception).__name__},
            recovery_action="select_run_folder",
        )


def invoke_tipf_operation(
    request: OperationRequest,
    *,
    repository_root: str | Path,
) -> OperationResult:
    """Dispatch one declared TiPF operation and fail closed on unknown ids."""
    if request.app_id != "tipf":
        return _failure(
            request.operation_id,
            code="tipf.operation.app_mismatch",
            message=f"TiPF cannot invoke an operation for app_id={request.app_id!r}.",
        )
    if request.operation_id == MICROSTRUCTURE_INSPECT_OPERATION_ID:
        return _invoke_inspect(request, repository_root=repository_root)
    if request.operation_id == SUMMARIZE_RUN_OPERATION_ID:
        return _invoke_summary(request, repository_root=repository_root)
    return _failure(
        request.operation_id,
        code="capability_unavailable",
        message=f"TiPF operation {request.operation_id!r} is not declared.",
    )


__all__ = [
    "MICROSTRUCTURE_INSPECT_OPERATION_ID",
    "ResourceContainmentError",
    "contained_resource_path",
    "invoke_tipf_operation",
    "operation_schema_bundles",
    "operation_specs",
]
