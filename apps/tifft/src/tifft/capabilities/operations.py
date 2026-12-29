"""TiFFT-owned voxel inspection over neutral resource-operation contracts."""

from __future__ import annotations

import hashlib
import json
import math
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import ValidationError

from nw_capabilities.contracts import (
    JSON_SCHEMA_2020_12,
    SUMMARIZE_RUN_OPERATION_ID,
    Catalog,
    CatalogEntry,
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
    ResourceReference,
    ResourceTable,
    SchemaBundle,
    SemanticVersion,
    Severity,
)
from nw_capabilities.run_summaries import UNREADABLE, summary_operation, summary_result

from .cells import CELLS, MISSING_GENERATOR, generate_case, generator_available

VOXEL_INSPECT_OPERATION_ID = "resource.voxel.inspect"
_V1 = SemanticVersion(major=1, minor=0, patch=0)
_INPUT_SCHEMA_ID = "https://numerixweave.invalid/schemas/tifft/voxel-inspect-input"
_OUTPUT_SCHEMA_ID = "https://numerixweave.invalid/schemas/tifft/voxel-inspect-output"
_SUMMARY_SCHEMA_ID = "https://numerixweave.invalid/schemas/tifft/run-summary-output"
_CASE_SCHEMA_ID = "https://numerixweave.invalid/schemas/tifft/generated-case-output"
_VOXEL_FILTERS = (
    {
        "label": "TiFFT voxel archive",
        "extensions": (".npz",),
        "media_types": ("application/x-npz", "application/octet-stream"),
    },
)
_TABLE_ROWS = 100
#: 1290 voxels along each edge of a cube, 17 GB as 64-bit integers.
_MAX_VOXELS = 2**31


class ResourceContainmentError(ValueError):
    """A resource path attempted to leave the provider-owned root."""


def _schema_bundle(schema_id: str, body: dict[str, Any]) -> SchemaBundle:
    root = {"$schema": JSON_SCHEMA_2020_12, "$id": schema_id, **body}
    encoded = json.dumps(root, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return SchemaBundle(
        schema_id=schema_id,
        version=_V1,
        revision=f"sha256:{hashlib.sha256(encoded).hexdigest()}",
        root=root,
    )


def operation_schema_bundles() -> tuple[SchemaBundle, ...]:
    """Self-contained schemas used by the TiFFT voxel inspection operation."""
    return (
        _schema_bundle(
            _INPUT_SCHEMA_ID,
            {
                "type": "object",
                "properties": {"path": {"type": "string", "minLength": 1}},
                "required": ["path"],
                "additionalProperties": False,
            },
        ),
        _schema_bundle(
            _OUTPUT_SCHEMA_ID,
            {
                "type": "object",
                "properties": {
                    "resource_id": {"type": "string", "minLength": 1},
                    "dimensions": {"type": "array", "items": {"type": "integer"}},
                    "phases": {"type": "array", "items": {"type": "integer"}},
                    "spacing": {"type": ["number", "null"]},
                    "catalogs": {"type": "array", "items": {"type": "object"}},
                },
                "required": ["resource_id", "dimensions", "phases", "spacing", "catalogs"],
                "additionalProperties": False,
            },
        ),
        _schema_bundle(
            _SUMMARY_SCHEMA_ID,
            {
                "type": "object",
                "properties": {
                    "steps": {"type": "array", "items": {"type": "integer"}},
                    "finished": {"type": "boolean"},
                    "converged": {"type": "boolean"},
                    "effective_stiffness": {"type": ["object", "null"]},
                },
                "required": ["steps", "finished", "converged", "effective_stiffness"],
                "additionalProperties": False,
            },
        ),
        _schema_bundle(
            _CASE_SCHEMA_ID,
            {
                "type": "object",
                "properties": {
                    "authored": {"type": "object"},
                    "files": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["authored", "files"],
            },
        ),
        *(_case_input_schema(kind) for kind in CELLS),
    )


def _case_input_schema(kind: str) -> SchemaBundle:
    """``path`` is the case file to be; ``parameters`` are the inputs of the generator."""
    parameters = CELLS[kind].inputs.model_json_schema()
    return _schema_bundle(
        f"https://numerixweave.invalid/schemas/tifft/{kind}",
        {
            "type": "object",
            "properties": {
                "path": {"type": "string", "minLength": 1},
                "parameters": {"$ref": "#/$defs/Parameters"},
            },
            "required": ["path", "parameters"],
            "additionalProperties": False,
            "$defs": {**parameters.pop("$defs", {}), "Parameters": parameters},
        },
    )


def _schema_ref(schema_id: str):
    return next(
        bundle.ref for bundle in operation_schema_bundles() if bundle.schema_id == schema_id
    )


def operation_specs() -> tuple[OperationSpec, ...]:
    return (
        OperationSpec(
            id=VOXEL_INSPECT_OPERATION_ID,
            title="Inspect TiFFT voxel archive",
            description="Read a contained .npz phase archive and return generic facts, warnings, and a phase catalog.",
            safety=OperationSafety.READ_ONLY,
            input_schema=_schema_ref(_INPUT_SCHEMA_ID),
            output_schema=_schema_ref(_OUTPUT_SCHEMA_ID),
            requires_capability=CoreCapability.OPERATION_INVOKE,
            file_filters=_VOXEL_FILTERS,
            resource_kind=ResourceKind.VOXEL_GRID,
            side_effects=False,
        ),
        summary_operation(
            "Summarize a TiFFT run",
            "Read the results of one run folder and return volume averages, extremes and, for a "
            "linear elastic case, the effective stiffness.",
            _schema_ref(_INPUT_SCHEMA_ID),
            _schema_ref(_SUMMARY_SCHEMA_ID),
        ),
        *(
            OperationSpec(
                id=kind,
                title=entry.title,
                description=entry.description,
                safety=OperationSafety.MUTATES_WORKSPACE,
                input_schema=_schema_ref(f"https://numerixweave.invalid/schemas/tifft/{kind}"),
                output_schema=_schema_ref(_CASE_SCHEMA_ID),
                requires_capability=CoreCapability.OPERATION_INVOKE,
                available=_can_build(kind),
                unavailable_reason="" if _can_build(kind) else MISSING_GENERATOR,
                side_effects=True,
                timeout_seconds=300,
            )
            for kind, entry in CELLS.items()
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
    detail_values = details or {}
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
                details=detail_values,
            ),
        ),
        error=ErrorEnvelope(
            code=code,
            message=message,
            details=detail_values,
            producer_version=_V1,
            recovery_hints=hints,
        ),
    )


def contained_resource_path(authored: str, *, repository_root: str | Path) -> Path:
    """Resolve one selected path while rejecting traversal and symlink escapes."""
    root = Path(repository_root).expanduser().resolve(strict=False)
    if not authored or "\x00" in authored:
        raise ResourceContainmentError("resource path is empty or contains a NUL byte")
    path = Path(authored)
    if path.parts and path.parts[0].startswith("~"):
        raise ResourceContainmentError("unexpanded home-directory aliases are not permitted")
    resolved = (
        path.resolve(strict=False) if path.is_absolute() else (root / path).resolve(strict=False)
    )
    if not resolved.is_relative_to(root):
        raise ResourceContainmentError("resource path resolves outside the provider root")
    return resolved


def _resource_id(path: Path, *, repository_root: str | Path) -> str:
    root = Path(repository_root).expanduser().resolve(strict=False)
    identity = path.resolve(strict=False).relative_to(root).as_posix().encode("utf-8")
    return f"tifft-voxel-{hashlib.sha256(identity).hexdigest()[:24]}"


def _read_phase_archive(path: Path) -> tuple[np.ndarray, str]:
    """Mirror the authoritative phase-key preference without executing archive payloads."""
    if not zipfile.is_zipfile(path):
        raise ValueError("the file is not an .npz archive")
    with np.load(path, allow_pickle=False) as archive:
        keys = tuple(archive.keys())
        if not keys:
            raise ValueError("voxel archive contains no arrays")
        key = next((candidate for candidate in ("phase", "data") if candidate in keys), keys[0])
        count = _declared_size(path, key)
        if count > _MAX_VOXELS:
            raise ValueError(f"array {key!r} declares {count} values; the limit is {_MAX_VOXELS}")
        phase = np.array(archive[key])
    if not (np.issubdtype(phase.dtype, np.number) or phase.dtype == np.bool_):
        raise ValueError(f"array {key!r} holds {phase.dtype} values, not phase numbers")
    if np.issubdtype(phase.dtype, np.complexfloating):
        raise ValueError(f"array {key!r} holds complex values, not phase numbers")
    return phase, key


def _declared_size(path: Path, key: str) -> int:
    """How many values the header of one array announces, without loading them."""
    with zipfile.ZipFile(path) as archive:
        name = f"{key}.npy" if f"{key}.npy" in archive.namelist() else key
        with archive.open(name) as member:
            version = np.lib.format.read_magic(member)
            read = {
                (1, 0): np.lib.format.read_array_header_1_0,
                (2, 0): np.lib.format.read_array_header_2_0,
            }.get(version)
            return 0 if read is None else math.prod(read(member)[0])


def _phase_catalog(resource_id: str, phase_ids: tuple[int, ...]) -> Catalog:
    payload = {"resource_id": resource_id, "phase_ids": phase_ids}
    revision = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    scope = hashlib.sha256(resource_id.encode("utf-8")).hexdigest()[:16]
    return Catalog(
        id=f"tifft.voxel.{scope}.phase_ids",
        title="Voxel phase ids",
        revision=f"sha256:{revision}",
        description="Phase ids discovered from the inspected TiFFT voxel resource.",
        entries=tuple(
            CatalogEntry(value=value, label=f"Phase {value}", phase_id=value) for value in phase_ids
        ),
        resource_id=resource_id,
        searchable=True,
        total_entries=len(phase_ids),
    )


def _inspect_voxel(path: Path, *, repository_root: str | Path) -> OperationResult:
    try:
        phase, selected_key = _read_phase_archive(path)
    except (OSError, ValueError, KeyError, MemoryError, EOFError, zipfile.BadZipFile) as exception:
        return _failure(
            VOXEL_INSPECT_OPERATION_ID,
            code="tifft.voxel.malformed",
            message=(
                "The selected voxel archive could not be interpreted as a phase field: "
                f"{' '.join(str(exception).split())[:200] or type(exception).__name__}"
            ),
            details={"exception_type": type(exception).__name__},
            recovery_action="select_valid_voxel_archive",
        )

    resource_id = _resource_id(path, repository_root=repository_root)
    diagnostics: list[Diagnostic] = []
    if phase.ndim != 3:
        diagnostics.append(
            Diagnostic(
                code="tifft.voxel.dimensions",
                severity=Severity.WARNING,
                message=(
                    f"Selected array {selected_key!r} has shape {list(phase.shape)}; "
                    "TiFFT voxel microstructures normally require three dimensions."
                ),
                source=DiagnosticSource.PROVIDER,
            )
        )
    if not np.issubdtype(phase.dtype, np.integer):
        diagnostics.append(
            Diagnostic(
                code="tifft.voxel.cast_to_integer",
                severity=Severity.WARNING,
                message=(
                    "The archive phase array is not integer typed; TiFFT's voxel reader casts it to int32."
                ),
                source=DiagnosticSource.PROVIDER,
            )
        )
        inexact = phase.size - int(np.count_nonzero(phase == np.trunc(phase)))
        if inexact:
            diagnostics.append(
                Diagnostic(
                    code="tifft.voxel.not_whole_numbers",
                    severity=Severity.WARNING,
                    message=(
                        f"{inexact} of {phase.size} values are not whole numbers. The cast "
                        "gives those voxels another phase."
                    ),
                    source=DiagnosticSource.PROVIDER,
                )
            )
        with np.errstate(invalid="ignore"):
            phase = phase.astype(np.int64)
    ids, voxels = np.unique(phase, return_counts=True)
    phase_ids = tuple(int(value) for value in ids)
    if any(value < 0 for value in phase_ids):
        diagnostics.append(
            Diagnostic(
                code="tifft.voxel.negative_phase",
                severity=Severity.WARNING,
                message="Negative phase ids are incompatible with TiFFT material-domain indexing.",
                source=DiagnosticSource.PROVIDER,
            )
        )
    catalog = _phase_catalog(resource_id, phase_ids)
    counts = tuple(zip(phase_ids, (int(count) for count in voxels), strict=True))
    resource = ResourceHandle(
        handle=f"resource:{resource_id}",
        kind=ResourceKind.VOXEL_GRID,
        label=path.name,
        media_type="application/x-npz",
        byte_length=path.stat().st_size,
    )
    inspection = ResourceInspection(
        resource=resource,
        facts=(
            ResourceFact(label="Dimensions", value=" × ".join(str(size) for size in phase.shape)),
            ResourceFact(label="Order of the axes", value="x × y × z"),
            ResourceFact(
                label="Phases do not change along",
                value=" and ".join(
                    name
                    for axis, name in enumerate("xyz")
                    if phase.shape[axis] > 1 and (phase == phase.take([0], axis=axis)).all()
                )
                or "no axis",
            ),
            ResourceFact(label="Voxel count", value=int(phase.size)),
            ResourceFact(label="Phase count", value=len(phase_ids)),
            ResourceFact(
                label="Voxel spacing",
                value="not stored in archive; configure grid.spacing in the document",
                pointer="/grid/spacing",
            ),
            ResourceFact(label="Selected array", value=selected_key),
        ),
        tables=(
            ResourceTable(
                title="Voxel phases",
                columns=(
                    ResourceColumn(key="phase_id", label="Phase id"),
                    ResourceColumn(key="voxel_count", label="Voxel count"),
                    ResourceColumn(key="volume_fraction", label="Volume fraction"),
                ),
                rows=tuple(
                    (value, count, count / phase.size if phase.size else 0.0)
                    for value, count in counts[:_TABLE_ROWS]
                ),
                total_rows=len(counts),
                truncated=len(counts) > _TABLE_ROWS,
            ),
        ),
        references=(
            ResourceReference(
                title=catalog.title,
                handle=ResourceHandle(
                    handle=f"catalog:{catalog.id}",
                    kind="catalog",
                    label=catalog.title,
                    media_type="application/json",
                ),
                note=f"Revision {catalog.revision}",
            ),
        ),
        diagnostics=tuple(diagnostics),
    )
    return OperationResult(
        operation_id=VOXEL_INSPECT_OPERATION_ID,
        ok=True,
        output={
            "resource_id": resource_id,
            "dimensions": list(phase.shape),
            "phases": list(phase_ids),
            "spacing": None,
            "catalogs": [catalog.model_dump(mode="json")],
        },
        inspection=inspection,
        diagnostics=tuple(diagnostics),
    )


def _summarize_run(path: Path) -> OperationResult:
    from .results import summarize_run

    try:
        summary = summarize_run(path)
    except UNREADABLE as exception:
        return _failure(
            SUMMARIZE_RUN_OPERATION_ID,
            code="tifft.results.unreadable",
            message=f"The results of this run cannot be read: {str(exception)[:300]}",
            details={"exception_type": type(exception).__name__},
            recovery_action="select_run_folder",
        )
    return summary_result("tifft", path, summary)


def _can_build(kind: str) -> bool:
    return not CELLS[kind].needs_generator or generator_available()


def _generate_case(kind: str, parameters: Any, case_file: Path) -> OperationResult:
    if not _can_build(kind):
        return _failure(kind, code="tifft.cell.generator_missing", message=MISSING_GENERATOR)
    try:
        output = generate_case(kind, parameters, case_file)
    except ValidationError as exception:
        problems = "; ".join(
            f"{'.'.join(map(str, item['loc']))}: {item['msg']}".removeprefix(": ")
            for item in exception.errors()[:10]
        )
        return _failure(
            kind, code="tifft.cell.parameters", message=f"The cell cannot be built. {problems}"
        )
    except FileExistsError:
        return _failure(
            kind,
            code="tifft.cell.file_exists",
            message=f"{case_file.with_suffix('.npz').name} exists already. Choose another name.",
        )
    except (ValueError, OSError) as exception:
        return _failure(
            kind, code="tifft.cell.failed", message=f"The cell cannot be built: {exception}"[:500]
        )
    return OperationResult(operation_id=kind, ok=True, output=output)


def invoke_tifft_operation(
    request: OperationRequest,
    *,
    repository_root: str | Path,
) -> OperationResult:
    """Invoke declared TiFFT operations and retain provider-owned error context."""
    if request.app_id != "tifft":
        return _failure(
            request.operation_id,
            code="tifft.operation.app_mismatch",
            message="This provider only accepts operation requests for app_id 'tifft'.",
        )
    if request.operation_id not in {spec.id for spec in operation_specs()}:
        return _failure(
            request.operation_id,
            code="tifft.operation.not_found",
            message=f"TiFFT does not declare operation {request.operation_id!r}.",
        )
    if not isinstance(request.input, dict) or not isinstance(request.input.get("path"), str):
        return _failure(
            request.operation_id,
            code="tifft.operation.input_invalid",
            message="This operation requires an object containing a non-empty path string.",
        )
    try:
        path = contained_resource_path(request.input["path"], repository_root=repository_root)
    except ResourceContainmentError as exception:
        return _failure(
            request.operation_id,
            code="tifft.resource.outside_root",
            message="The selected resource is outside the provider's allowed resource root.",
            details={"reason": str(exception)},
            recovery_action="select_contained_resource",
        )
    if request.operation_id == SUMMARIZE_RUN_OPERATION_ID:
        return _summarize_run(path)
    if request.operation_id in CELLS:
        return _generate_case(request.operation_id, request.input.get("parameters") or {}, path)
    if path.suffix.lower() != ".npz":
        return _failure(
            request.operation_id,
            code="tifft.voxel.unsupported",
            message=f"Voxel inspection accepts .npz archives, not {path.suffix.lower() or 'extensionless files'}.",
            recovery_action="select_npz_voxel_archive",
        )
    if not path.is_file():
        return _failure(
            request.operation_id,
            code="tifft.resource.not_found",
            message=f"Voxel resource {path.name!r} does not exist or is not a file.",
            recovery_action="select_existing_resource",
        )
    return _inspect_voxel(path, repository_root=repository_root)


__all__ = [
    "VOXEL_INSPECT_OPERATION_ID",
    "contained_resource_path",
    "invoke_tifft_operation",
    "operation_schema_bundles",
    "operation_specs",
]
