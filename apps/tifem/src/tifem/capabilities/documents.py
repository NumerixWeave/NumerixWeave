"""TiFEM SimConfig document lifecycle behind provider-neutral contracts."""

from __future__ import annotations

import hashlib
import json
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
    format_pointer,
)
from tifem.capabilities.support.yaml_render import dump_config
from tifem.Sim_managers.config.loader import ConfigError, ConfigLoader
from tifem.Sim_managers.config.schema import SimConfig

APP_ID = "tifem"
PROVIDER_ID = "tifem-capability-provider"
PROVIDER_REVISION = "tifem-capability-provider-0.4.0"
SCHEMA_ID = "https://numerixweave.invalid/schemas/tifem/sim-config"
DOCUMENT_VERSION = SemanticVersion(major=1, minor=0, patch=0)

_SIGNATURE_KEYS = frozenset({"mesh", "physics", "materials", "boundary_conditions", "solver"})
_RESOURCE_POINTERS = (
    ("/mesh/file", ("mesh", "file")),
    ("/physics/damage/initial_damage/path", ("physics", "damage", "initial_damage", "path")),
    ("/restart/restart_from", ("restart", "restart_from")),
)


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
    if path.is_absolute():
        return path.resolve()
    return (repository_root / path).resolve()


def resolve_resource_path(
    authored: str | Path,
    *,
    source: DocumentSource | None,
    repository_root: str | Path | None = None,
) -> ResourcePathResolution:
    """Resolve an authored resource path config-directory first, then repo root.

    Absolute paths are kept; a missing relative path reports the config-directory candidate.
    """
    raw = str(authored)
    path = Path(raw).expanduser()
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
        return ResourcePathResolution(
            authored=raw,
            resolved=resolved,
            strategy="absolute",
            exists=resolved.exists(),
            candidates=(resolved,),
        )

    document_path = _source_path(source, root)
    candidates: list[tuple[str, Path]] = []
    if document_path is not None:
        candidates.append(("config_directory", (document_path.parent / path).resolve()))
    candidates.append(("repository_root", (root / path).resolve()))

    distinct: list[tuple[str, Path]] = []
    for item in candidates:
        if item[1] not in [candidate for _, candidate in distinct]:
            distinct.append(item)
    selected = next((item for item in distinct if item[1].exists()), distinct[0])
    return ResourcePathResolution(
        authored=raw,
        resolved=selected[1],
        strategy=selected[0],
        exists=selected[1].exists(),
        candidates=tuple(candidate for _, candidate in distinct),
    )


def _value_at(document: Any, tokens: tuple[str, ...]) -> Any:
    current = document
    for token in tokens:
        if not isinstance(current, dict) or token not in current:
            return None
        current = current[token]
    return current


def resource_path_evidence(
    authored: Any,
    *,
    source: DocumentSource | None,
    repository_root: Path,
) -> tuple[dict[str, Any], ...]:
    """Resolve known input-resource pointers without mutating authored values."""
    evidence: list[dict[str, Any]] = []
    for pointer, tokens in _RESOURCE_POINTERS:
        value = _value_at(authored, tokens)
        if value is None or not isinstance(value, (str, Path)):
            continue
        resolution = resolve_resource_path(
            value,
            source=source,
            repository_root=repository_root,
        )
        evidence.append(resolution.as_json(pointer))
    return tuple(evidence)


def schema_bundle() -> SchemaBundle:
    """Generate the self-contained JSON Schema 2020-12 SimConfig bundle."""
    root = SimConfig.model_json_schema(mode="validation")
    root["$schema"] = JSON_SCHEMA_2020_12
    root["$id"] = SCHEMA_ID
    root["x-numerixweave-app-id"] = APP_ID
    root["x-numerixweave-document-schema"] = str(DOCUMENT_VERSION)
    version_schema = dict(root["properties"]["version"])
    version_schema["const"] = "1.0"
    root["properties"]["version"] = version_schema
    encoded = json.dumps(root, sort_keys=True, separators=(",", ":")).encode()
    revision = f"sha256:{hashlib.sha256(encoded).hexdigest()}"
    return SchemaBundle(
        schema_id=SCHEMA_ID,
        version=DOCUMENT_VERSION,
        revision=revision,
        root=root,
    )


def recognize_document(
    content: bytes,
    source: DocumentSource | None = None,
) -> RecognitionCandidate:
    """Conservatively recognize TiFEM YAML by signature and loader evidence."""
    del source
    try:
        parsed = yaml.safe_load(content.decode("utf-8"))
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
    reasons = [f"TiFEM required-key coverage {len(present)}/{len(_SIGNATURE_KEYS)}"]
    full_signature = coverage == 1.0 and isinstance(parsed.get("materials"), list)
    if full_signature:
        try:
            ConfigLoader.from_dict(parsed, source="<recognition>")
        except Exception as exception:
            score = 0.72
            confidence = RecognitionConfidence.MEDIUM
            reasons.append(f"full TiFEM shape; authoritative evaluation rejected it: {exception}")
        else:
            score = 0.98
            confidence = RecognitionConfidence.HIGH
            reasons.append("full TiFEM shape passes authoritative evaluation")
    else:
        score = min(0.4, coverage * 0.4)
        confidence = RecognitionConfidence.LOW
        reasons.append("partial or ambiguous shape; user/provider selection remains required")
    return RecognitionCandidate(
        app_id=APP_ID,
        provider_id=PROVIDER_ID,
        score=score,
        confidence=confidence,
        reasons=tuple(reasons),
        schema_id=SCHEMA_ID,
        schema_version=DOCUMENT_VERSION,
    )


def _yaml_diagnostic(exception: Exception) -> Diagnostic:
    mark = getattr(exception, "problem_mark", None)
    span = None
    if mark is not None:
        line = int(mark.line) + 1
        column = int(mark.column) + 1
        span = SourceSpan(
            start_line=line,
            start_column=column,
            end_line=line,
            end_column=column,
        )
    return Diagnostic(
        code="tifem.yaml.parse",
        severity=Severity.ERROR,
        message=str(exception),
        source=DiagnosticSource.PROVIDER,
        span=span,
        details={"exception_type": type(exception).__name__},
    )


def parse_document(content: bytes, source: DocumentSource) -> ParseResult:
    if source.format is not SourceFormat.YAML:
        return ParseResult(
            ok=False,
            diagnostics=(
                Diagnostic(
                    code="tifem.document.format",
                    severity=Severity.ERROR,
                    message="TiFEM configuration documents use YAML",
                    source=DiagnosticSource.PROVIDER,
                ),
            ),
        )
    try:
        authored = yaml.safe_load(content.decode("utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError) as exception:
        return ParseResult(ok=False, diagnostics=(_yaml_diagnostic(exception),))
    if not isinstance(authored, dict):
        return ParseResult(
            ok=False,
            diagnostics=(
                Diagnostic(
                    code="tifem.yaml.root",
                    severity=Severity.ERROR,
                    message="TiFEM YAML must contain a mapping at the top level",
                    source=DiagnosticSource.SCHEMA,
                ),
            ),
        )
    return ParseResult(
        ok=True,
        document=DocumentEnvelope(
            app_id=APP_ID,
            schema_id=SCHEMA_ID,
            schema_version=DOCUMENT_VERSION,
            authored=authored,
            source=source,
        ),
    )


def _validation_diagnostics(exception: ValidationError) -> tuple[Diagnostic, ...]:
    diagnostics: list[Diagnostic] = []
    for error in exception.errors(include_url=False):
        loc = list(error.get("loc", ()))
        diagnostics.append(
            Diagnostic(
                code=f"tifem.validation.{error.get('type', 'value_error')}",
                severity=Severity.ERROR,
                message=str(error.get("msg", "invalid TiFEM configuration")),
                source=DiagnosticSource.SCHEMA,
                pointer=format_pointer(str(token) for token in loc),
                details={
                    "loc": loc,
                    "type": str(error.get("type", "value_error")),
                    "input": _json_compatible(error.get("input")),
                    "context": _json_compatible(error.get("ctx") or {}),
                },
            )
        )
    return tuple(diagnostics)


def _json_compatible(value: Any) -> Any:
    """Preserve JSON data and stringify exception objects in Pydantic context."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    return str(value)


def evaluate_document(document: DocumentEnvelope) -> EvaluationResult:
    if not isinstance(document.authored, dict):
        diagnostics = (
            Diagnostic(
                code="tifem.validation.root",
                severity=Severity.ERROR,
                message="TiFEM configuration must be a mapping",
                source=DiagnosticSource.SCHEMA,
            ),
        )
        return EvaluationResult(valid=False, document=document, diagnostics=diagnostics)
    try:
        ConfigLoader.from_dict(
            document.authored, source=document.source.path if document.source else "<document>"
        )
    except ConfigError as exception:
        cause = exception.__cause__
        if isinstance(cause, ValidationError):
            diagnostics = _validation_diagnostics(cause)
        else:
            pointer = "/version" if "version" in str(exception).lower() else ""
            diagnostics = (
                Diagnostic(
                    code="tifem.validation.config",
                    severity=Severity.ERROR,
                    message=str(exception),
                    source=DiagnosticSource.SCHEMA,
                    pointer=pointer,
                    details={"exception_type": type(exception).__name__},
                ),
            )
        return EvaluationResult(valid=False, document=document, diagnostics=diagnostics)
    except Exception as exception:
        return EvaluationResult(
            valid=False,
            document=document,
            diagnostics=(
                Diagnostic(
                    code="tifem.validation.cross_field",
                    severity=Severity.ERROR,
                    message=str(exception),
                    source=DiagnosticSource.PROVIDER,
                    details={"exception_type": type(exception).__name__},
                ),
            ),
        )
    return EvaluationResult(valid=True, document=document)


def normalize_document(
    document: DocumentEnvelope,
    *,
    repository_root: Path,
) -> DocumentEnvelope:
    if not isinstance(document.authored, dict):
        raise ValueError("TiFEM configuration must be a mapping before normalization")
    config = ConfigLoader.from_dict(
        document.authored,
        source=document.source.path if document.source else "<document>",
    )
    normalized = config.model_dump(mode="json")
    evidence = resource_path_evidence(
        document.authored,
        source=document.source,
        repository_root=repository_root,
    )
    return document.model_copy(
        update={
            "normalized": normalized,
            "provider_revision": PROVIDER_REVISION,
            "resource_resolutions": evidence,
        }
    )


def render_document(
    document: DocumentEnvelope,
    profile: RenderProfile,
    format: SourceFormat,
) -> RenderResult:
    if format is not SourceFormat.YAML:
        raise ValueError("TiFEM configuration rendering supports YAML only")
    if profile is RenderProfile.MINIMAL:
        data = document.authored
    elif document.normalized is not None:
        data = document.normalized
    else:
        if not isinstance(document.authored, dict):
            raise ValueError("TiFEM configuration must be a mapping before rendering")
        data = ConfigLoader.from_dict(document.authored).model_dump(mode="json")
    return RenderResult(
        profile=profile,
        provider_revision=PROVIDER_REVISION,
        format=format,
        text=dump_config(data),
    )


__all__ = [
    "APP_ID",
    "DOCUMENT_VERSION",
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
