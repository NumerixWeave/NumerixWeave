"""TiFFT configuration lifecycle (recognize, parse, evaluate, render) behind neutral contracts.

The TiFFT loader and ``SimConfig`` stay the only authority; authored paths are never rewritten.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from nw_capabilities.contracts import (
    JSON_SCHEMA_2020_12,
    Diagnostic,
    DiagnosticSource,
    DocumentEnvelope,
    DocumentSource,
    EvaluationResult,
    ParseResult,
    RecognitionCandidate,
    RecognitionConfidence,
    RenderProfile,
    RenderResult,
    SchemaBundle,
    SemanticVersion,
    Severity,
    SourceFormat,
    SourceSpan,
    SupportState,
    UiStateRef,
    format_pointer,
)
from nw_capabilities.field_titles import apply_field_titles
from nw_capabilities.input_files import named_input_files
from nw_capabilities.provider import DocumentRefusedError
from nw_capabilities.strict_yaml import DuplicateKeyError, load_yaml, non_finite_pointer
from tifft.Sim_managers.config.loader import ConfigError, ConfigLoader
from tifft.Sim_managers.config.schema import SimConfig

from .field_titles import FIELD_TITLES

APP_ID = "tifft"
PROVIDER_ID = "tifft-capability-provider"
PROVIDER_REVISION = "tifft-capability-provider-0.1.0"
SCHEMA_ID = "https://numerixweave.invalid/schemas/tifft/sim-config"
DOCUMENT_VERSION = SemanticVersion(major=1, minor=0, patch=0)

_SIGNATURE_KEYS = frozenset({"grid", "loading", "microstructure", "solver"})
#: Every field that names a file or folder the run reads. ``*`` stands for each item of a list.
INPUT_FILE_FIELDS = (
    "/microstructure/params/path",
    "/microstructure/params/fine_phase_labels/path",
    "/microstructure/params/pair_results/*/path",
    "/physics/damage/initial_damage/*/path",
    "/restart/restart_from",
)
#: Those of them that name a folder.
INPUT_FOLDER_FIELDS = frozenset({"/restart/restart_from"})
_UNIMPLEMENTED_LOADING_CONTROLS = frozenset({"stress", "mixed", "displacement"})


@dataclass(frozen=True)
class ResourcePathResolution:
    """Resolution evidence that never replaces the path authored in YAML."""

    authored: str
    resolved: Path
    strategy: str
    exists: bool
    candidates: tuple[Path, ...]

    def as_json(self, pointer: str) -> dict[str, Any]:
        return {
            "pointer": pointer,
            "authored": self.authored,
            "resolved": str(self.resolved),
            "strategy": self.strategy,
            "exists": self.exists,
            "candidates": [str(candidate) for candidate in self.candidates],
        }


def _repository_root_from(path: Path) -> Path | None:
    candidate = path if path.is_dir() else path.parent
    for parent in (candidate, *candidate.parents):
        if (parent / "pyproject.toml").is_file() and (parent / "apps").is_dir():
            return parent.resolve()
    return None


def _source_path(source: DocumentSource | None, repository_root: Path) -> Path | None:
    if source is None or not source.path:
        return None
    path = Path(source.path).expanduser()
    return path.resolve() if path.is_absolute() else (repository_root / path).resolve()


def resolve_resource_path(
    authored: str | Path,
    *,
    source: DocumentSource | None,
    repository_root: str | Path | None = None,
    folder: bool = False,
) -> ResourcePathResolution:
    """Resolve inputs config-directory first, then repository root.

    With ``folder`` the input is a folder, else a file. The evidence is separate from the document;
    the authored relative path stays relative.
    """
    exists = os.path.isdir if folder else os.path.isfile
    raw = str(authored)
    path = Path(os.path.expanduser(raw))
    if repository_root is not None:
        root = Path(repository_root).expanduser().resolve()
    else:
        hinted = (
            Path(source.path).expanduser() if source is not None and source.path else Path.cwd()
        )
        if not hinted.is_absolute():
            hinted = Path.cwd() / hinted
        root = _repository_root_from(hinted) or Path.cwd().resolve()
    if path.is_absolute():
        resolved = path.resolve()
        return ResourcePathResolution(raw, resolved, "absolute", exists(resolved), (resolved,))

    candidates: list[tuple[str, Path]] = []
    document_path = _source_path(source, root)
    if document_path is not None:
        candidates.append(("config_directory", (document_path.parent / path).resolve()))
    candidates.append(("repository_root", (root / path).resolve()))
    distinct: list[tuple[str, Path]] = []
    for candidate in candidates:
        if candidate[1] not in [item[1] for item in distinct]:
            distinct.append(candidate)
    selected = next((candidate for candidate in distinct if exists(candidate[1])), distinct[0])
    return ResourcePathResolution(
        raw,
        selected[1],
        selected[0],
        exists(selected[1]),
        tuple(candidate for _, candidate in distinct),
    )


def resource_path_evidence(
    authored: Any,
    *,
    source: DocumentSource | None,
    repository_root: Path,
) -> tuple[dict[str, Any], ...]:
    """Resolve every input the document names, without changing the authored values."""
    return tuple(
        resolve_resource_path(
            path,
            source=source,
            repository_root=repository_root,
            folder=pointer in INPUT_FOLDER_FIELDS,
        ).as_json(pointer)
        for pointer, path in named_input_files(authored, INPUT_FILE_FIELDS)
    )


def schema_bundle() -> SchemaBundle:
    """Generate the self-contained JSON Schema 2020-12 TiFFT bundle."""
    root = SimConfig.model_json_schema(mode="validation")
    apply_field_titles(root, FIELD_TITLES, root_name=SimConfig.__name__)
    root["$schema"] = JSON_SCHEMA_2020_12
    root["$id"] = SCHEMA_ID
    root["x-numerixweave-app-id"] = APP_ID
    root["x-numerixweave-document-schema"] = str(DOCUMENT_VERSION)
    version_schema = dict(root["properties"]["version"])
    version_schema["const"] = "1.0"
    root["properties"]["version"] = version_schema
    encoded = json.dumps(root, sort_keys=True, separators=(",", ":")).encode()
    return SchemaBundle(
        schema_id=SCHEMA_ID,
        version=DOCUMENT_VERSION,
        revision=f"sha256:{hashlib.sha256(encoded).hexdigest()}",
        root=root,
    )


def recognize_document(
    content: bytes,
    source: DocumentSource | None = None,
) -> RecognitionCandidate:
    """Conservatively recognize TiFFT YAML from its distinct top-level shape."""
    del source
    try:
        # Lenient on purpose: a repeated key does not change whose document it is, and
        # parsing it then names the key.
        parsed = load_yaml(content.decode("utf-8"), allow_repeated_keys=True)
    except (UnicodeDecodeError, yaml.YAMLError) as exception:
        return RecognitionCandidate(
            app_id=APP_ID,
            provider_id=PROVIDER_ID,
            score=0.0,
            confidence=RecognitionConfidence.LOW,
            reasons=(f"content is not parseable UTF-8 YAML: {type(exception).__name__}",),
            schema_id=SCHEMA_ID,
            schema_version=DOCUMENT_VERSION,
        )
    if not isinstance(parsed, dict):
        return RecognitionCandidate(
            app_id=APP_ID,
            provider_id=PROVIDER_ID,
            score=0.0,
            confidence=RecognitionConfidence.LOW,
            reasons=("YAML top level is not a mapping",),
            schema_id=SCHEMA_ID,
            schema_version=DOCUMENT_VERSION,
        )

    present = sorted(_SIGNATURE_KEYS.intersection(parsed))
    coverage = len(present) / len(_SIGNATURE_KEYS)
    reasons = [f"TiFFT required-key coverage {len(present)}/{len(_SIGNATURE_KEYS)}"]
    valid_version = str(parsed.get("version", "1.0")) == "1.0"
    if coverage == 1.0 and isinstance(parsed.get("materials"), list):
        try:
            ConfigLoader.from_dict(parsed, source="<recognition>")
        except Exception as exception:
            score = 0.72
            confidence = RecognitionConfidence.MEDIUM
            reasons.append(f"full TiFFT shape; authoritative evaluation rejected it: {exception}")
        else:
            score = 0.98
            confidence = RecognitionConfidence.HIGH
            reasons.append("full TiFFT shape passes authoritative evaluation")
    else:
        score = min(0.4, coverage * 0.4)
        confidence = RecognitionConfidence.LOW
        reasons.append("partial or ambiguous shape; user/provider selection remains required")
    if not valid_version:
        score = min(score, 0.72)
        reasons.append(f"declared version {parsed.get('version')!r} is outside TiFFT schema 1.0")
    return RecognitionCandidate(
        app_id=APP_ID,
        provider_id=PROVIDER_ID,
        score=score,
        confidence=confidence,
        reasons=tuple(reasons),
        schema_id=SCHEMA_ID,
        schema_version=DOCUMENT_VERSION if valid_version else None,
    )


def _yaml_diagnostic(exception: Exception) -> Diagnostic:
    mark = getattr(exception, "problem_mark", None)
    span = None
    if mark is not None:
        line, column = int(mark.line) + 1, int(mark.column) + 1
        span = SourceSpan(start_line=line, start_column=column, end_line=line, end_column=column)
    repeated = isinstance(exception, DuplicateKeyError)
    return Diagnostic(
        code="tifft.yaml.duplicate_key" if repeated else "tifft.yaml.parse",
        severity=Severity.ERROR,
        message=str(exception),
        source=DiagnosticSource.PROVIDER,
        pointer=exception.pointer if repeated else "",
        span=span,
        details={"exception_type": type(exception).__name__},
    )


def _declared_version(authored: dict[str, Any]) -> SemanticVersion:
    """Retain a parseable unknown version so migration can refuse it honestly."""
    try:
        return SemanticVersion.parse(str(authored.get("version", "1.0")))
    except ValueError:
        return DOCUMENT_VERSION


def parse_document(content: bytes, source: DocumentSource) -> ParseResult:
    """Parse YAML only; validation is deliberately the evaluate phase."""
    if source.format is not SourceFormat.YAML:
        return ParseResult(
            ok=False,
            diagnostics=(
                Diagnostic(
                    code="tifft.document.format",
                    severity=Severity.ERROR,
                    message="TiFFT configuration documents use YAML",
                    source=DiagnosticSource.PROVIDER,
                ),
            ),
        )
    try:
        authored = load_yaml(content.decode("utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError) as exception:
        return ParseResult(ok=False, diagnostics=(_yaml_diagnostic(exception),))
    if not isinstance(authored, dict):
        return ParseResult(
            ok=False,
            diagnostics=(
                Diagnostic(
                    code="tifft.yaml.root",
                    severity=Severity.ERROR,
                    message="TiFFT YAML must contain a mapping at the top level",
                    source=DiagnosticSource.SCHEMA,
                ),
            ),
        )
    non_finite = non_finite_pointer(authored)
    if non_finite is not None:
        return ParseResult(
            ok=False,
            diagnostics=(
                Diagnostic(
                    code="tifft.yaml.non_finite",
                    severity=Severity.ERROR,
                    message=f"The value at {non_finite} is NaN or infinite",
                    source=DiagnosticSource.PROVIDER,
                    pointer=non_finite,
                ),
            ),
        )
    return ParseResult(
        ok=True,
        document=DocumentEnvelope(
            app_id=APP_ID,
            schema_id=SCHEMA_ID,
            schema_version=_declared_version(authored),
            authored=authored,
            source=source,
        ),
    )


def _json_compatible(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    return str(value)


def _validation_diagnostics(exception: ValidationError) -> tuple[Diagnostic, ...]:
    return tuple(
        Diagnostic(
            code=f"tifft.validation.{error.get('type', 'value_error')}",
            severity=Severity.ERROR,
            message=str(error.get("msg", "invalid TiFFT configuration")),
            source=DiagnosticSource.SCHEMA,
            pointer=format_pointer(str(token) for token in error.get("loc", ())),
            details={
                "loc": list(error.get("loc", ())),
                "type": str(error.get("type", "value_error")),
                "input": _json_compatible(error.get("input")),
                "context": _json_compatible(error.get("ctx") or {}),
            },
        )
        for error in exception.errors(include_url=False)
    )


def _runtime_support(document: DocumentEnvelope) -> tuple[UiStateRef, ...]:
    authored = document.authored
    if not isinstance(authored, dict):
        return ()
    loading = authored.get("loading")
    control = loading.get("control") if isinstance(loading, dict) else None
    if control in _UNIMPLEMENTED_LOADING_CONTROLS:
        return (
            UiStateRef(
                pointer="/loading/control",
                state=SupportState.UNAVAILABLE,
                enabled=False,
                reason=(
                    f"TiFFT accepts loading.control={control!r} in its schema, but the "
                    "corresponding solve strategy is not implemented yet."
                ),
            ),
        )
    return ()


def evaluate_document(document: DocumentEnvelope) -> EvaluationResult:
    """Validate with TiFFT's loader, then state runtime support independently."""
    if not isinstance(document.authored, dict):
        return EvaluationResult(
            valid=False,
            document=document,
            diagnostics=(
                Diagnostic(
                    code="tifft.validation.root",
                    severity=Severity.ERROR,
                    message="TiFFT configuration must be a mapping",
                    source=DiagnosticSource.SCHEMA,
                ),
            ),
        )
    try:
        ConfigLoader.from_dict(
            document.authored,
            source=document.source.path if document.source else "<document>",
        )
    except ValidationError as exception:
        return EvaluationResult(
            valid=False,
            document=document,
            diagnostics=_validation_diagnostics(exception),
        )
    except ConfigError as exception:
        return EvaluationResult(
            valid=False,
            document=document,
            diagnostics=(
                Diagnostic(
                    code="tifft.validation.config",
                    severity=Severity.ERROR,
                    message=str(exception),
                    source=DiagnosticSource.SCHEMA,
                    pointer="/version" if "version" in str(exception).lower() else "",
                    details={"exception_type": type(exception).__name__},
                ),
            ),
        )
    except Exception as exception:
        return EvaluationResult(
            valid=False,
            document=document,
            diagnostics=(
                Diagnostic(
                    code="tifft.validation.cross_field",
                    severity=Severity.ERROR,
                    message=str(exception),
                    source=DiagnosticSource.PROVIDER,
                    details={"exception_type": type(exception).__name__},
                ),
            ),
        )
    return EvaluationResult(valid=True, document=document, ui_state=_runtime_support(document))


def _validated_config(document: DocumentEnvelope) -> SimConfig:
    """The document as ``SimConfig``; refuses an invalid one with its diagnostics."""
    evaluation = evaluate_document(document)
    if not evaluation.valid:
        raise DocumentRefusedError(
            "TiFFT configuration is not valid", evaluation.blocking_diagnostics
        )
    return ConfigLoader.from_dict(document.authored)


def normalize_document(
    document: DocumentEnvelope,
    *,
    repository_root: Path,
) -> DocumentEnvelope:
    """Produce model-normalized data without resolving voxel paths absolutely."""
    config = _validated_config(document)
    return document.model_copy(
        update={
            "normalized": config.model_dump(mode="json"),
            "provider_revision": PROVIDER_REVISION,
            "resource_resolutions": resource_path_evidence(
                document.authored,
                source=document.source,
                repository_root=repository_root,
            ),
        }
    )


def render_document(
    document: DocumentEnvelope,
    profile: RenderProfile,
    format: SourceFormat,
) -> RenderResult:
    """Render canonical YAML from provider-owned authored or normalized data."""
    if format is not SourceFormat.YAML:
        raise DocumentRefusedError("TiFFT configuration rendering supports YAML only")
    if profile is RenderProfile.MINIMAL:
        data = document.authored
    elif document.normalized is not None:
        data = document.normalized
    else:
        data = _validated_config(document).model_dump(mode="json")
    return RenderResult(
        profile=profile,
        provider_revision=PROVIDER_REVISION,
        format=format,
        text=yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
    )


__all__ = [
    "APP_ID",
    "DOCUMENT_VERSION",
    "INPUT_FILE_FIELDS",
    "INPUT_FOLDER_FIELDS",
    "PROVIDER_ID",
    "PROVIDER_REVISION",
    "SCHEMA_ID",
    "ResourcePathResolution",
    "evaluate_document",
    "normalize_document",
    "parse_document",
    "recognize_document",
    "render_document",
    "resolve_resource_path",
    "resource_path_evidence",
    "schema_bundle",
]
