"""TiFEM SimConfig document lifecycle behind provider-neutral contracts."""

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
    format_pointer,
    resolve_pointer,
)
from nw_capabilities.field_titles import apply_field_titles
from nw_capabilities.input_files import named_input_files
from nw_capabilities.provider import DocumentRefusedError
from nw_capabilities.strict_yaml import DuplicateKeyError, load_yaml, non_finite_pointer
from tifem.capabilities.field_titles import FIELD_TITLES
from tifem.capabilities.support.yaml_render import dump_config
from tifem.Sim_managers.config.loader import ConfigError, ConfigLoader
from tifem.Sim_managers.config.schema import SimConfig

APP_ID = "tifem"
PROVIDER_ID = "tifem-capability-provider"
PROVIDER_REVISION = "tifem-capability-provider-0.4.0"
SCHEMA_ID = "https://numerixweave.invalid/schemas/tifem/sim-config"
DOCUMENT_VERSION = SemanticVersion(major=1, minor=0, patch=0)

_SIGNATURE_KEYS = frozenset({"mesh", "physics", "materials", "boundary_conditions", "solver"})
#: Every field that names a file the run reads. ``*`` stands for each item of a list.
INPUT_FILE_FIELDS = (
    "/mesh/file",
    "/composite_boxel/geometry",
    "/physics/damage/initial_damage/*/path",
    "/restart/restart_from",
)
#: The fields above that name a folder: a checkpoint is one. Every other field names a file.
INPUT_FOLDER_FIELDS = frozenset({"/restart/restart_from"})
#: Fields whose presence alone changes a run, by block. Another part of TiFEM has its own default
#: for a Krylov limit that the case leaves out (the thermal stagger allows 500 iterations, Newton
#: 100), and an implicit GTN run refuses element deletion settings, whatever their value.
_COUNTS_WHEN_WRITTEN: dict[tuple[str, ...], tuple[str, ...]] = {
    ("solver", "mechanical"): ("nk_krylov_maxiter", "atol"),
    ("physics", "damage"): ("gp_failure_fraction", "ramp_window"),
}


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
    folder: bool = False,
) -> ResourcePathResolution:
    """Resolve an authored resource path config-directory first, then repo root.

    Absolute paths are kept; a missing relative path reports the config-directory candidate.
    With ``folder`` the path has to be a folder, and otherwise a regular file.
    """
    is_there = os.path.isdir if folder else os.path.isfile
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
        return ResourcePathResolution(
            authored=raw,
            resolved=resolved,
            strategy="absolute",
            exists=is_there(resolved),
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
    selected = next((item for item in distinct if is_there(item[1])), distinct[0])
    return ResourcePathResolution(
        authored=raw,
        resolved=selected[1],
        strategy=selected[0],
        exists=is_there(selected[1]),
        candidates=tuple(candidate for _, candidate in distinct),
    )


def _how_to_build(file: Path, repository_root: Path) -> str:
    """The command that writes a missing mesh of the demonstration cases, or nothing.

    The repository ships the generators of these meshes and ``examples/meshes.json``, not the
    meshes. No folder outside ``repository_root`` is searched.
    """
    for folder in file.parents:
        if not folder.is_relative_to(repository_root):
            break
        manifest = folder / "examples/meshes.json"
        if not manifest.is_file():
            continue
        try:
            entries = json.loads(manifest.read_text("utf-8"))["meshes"]
            for entry in entries:
                if folder / entry["path"] == file:
                    return (
                        "It is generated, not shipped. In the clone, run: "
                        f"uv run python tools/gen_all_meshes.py --only {entry['name']}"
                    )
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return ""
    return ""


def resource_path_evidence(
    authored: Any,
    *,
    source: DocumentSource | None,
    repository_root: Path,
) -> tuple[dict[str, Any], ...]:
    """Resolve every input file the document names, without changing the authored values."""
    evidence = []
    for pointer, path in named_input_files(authored, INPUT_FILE_FIELDS):
        found = resolve_resource_path(
            path,
            source=source,
            repository_root=repository_root,
            folder=pointer in INPUT_FOLDER_FIELDS,
        )
        entry = found.as_json(pointer)
        if not found.exists and (hint := _how_to_build(found.resolved, repository_root.resolve())):
            entry["hint"] = hint
        evidence.append(entry)
    return tuple(evidence)


def schema_bundle() -> SchemaBundle:
    """Generate the self-contained JSON Schema 2020-12 SimConfig bundle."""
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
    repeated = isinstance(exception, DuplicateKeyError)
    return Diagnostic(
        code="tifem.yaml.duplicate_key" if repeated else "tifem.yaml.parse",
        severity=Severity.ERROR,
        message=str(exception),
        source=DiagnosticSource.PROVIDER,
        pointer=exception.pointer if repeated else "",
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
        authored = load_yaml(content.decode("utf-8"))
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
    non_finite = non_finite_pointer(authored)
    if non_finite is not None:
        return ParseResult(
            ok=False,
            diagnostics=(
                Diagnostic(
                    code="tifem.yaml.non_finite",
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


def _enabled(block: Any) -> bool:
    return isinstance(block, dict) and block.get("enabled") is True


def _material_block_diagnostics(authored: dict[str, Any]) -> tuple[Diagnostic, ...]:
    """Name the material cards without a block that the chosen physics needs.

    The run refuses these documents while it starts, after ``SimConfig`` accepted them:
    ``material_traits`` checks the damage laws, the component factory ``Thermal`` and
    ``Cohesive``. The authored values are read here, so a card is named even when another part
    of the document does not validate yet. ``damage.model: auto`` takes cards with and without
    a law, and no physics needs ``EOS``, so neither is checked. A card that owns no element is
    reported although the run would drop it: the mesh is not read here.
    """
    cards = authored.get("materials")
    if not isinstance(cards, list) or not cards:
        return ()
    cards_by_index = {index: card for index, card in enumerate(cards) if isinstance(card, dict)}
    bulk = {i: card for i, card in cards_by_index.items() if card.get("Cohesive") is None}

    def missing(pointer: str, block: str, required_by: str, reason: str) -> Diagnostic:
        return Diagnostic(
            code="tifem.validation.material_block_missing",
            severity=Severity.ERROR,
            message=f"{reason} Add a {block} block to the material.",
            source=DiagnosticSource.PROVIDER,
            pointer=pointer,
            details={"block": block, "required_by": required_by},
        )

    diagnostics: list[Diagnostic] = []
    mechanics = resolve_pointer(authored, "/physics/mechanics/enabled", default=None) is not False
    damage = resolve_pointer(authored, "/physics/damage", default=None)
    model = damage.get("model") if _enabled(damage) and mechanics else None
    if model == "phase_field":
        diagnostics += [
            missing(
                f"/materials/{index}",
                "PF_model",
                "/physics/damage/model",
                "Phase-field damage needs a damage law on every material.",
            )
            for index, card in bulk.items()
            if card.get("PF_model") is None
        ]
    if model == "gtn" and all(card.get("GTN") is None for card in bulk.values()):
        diagnostics += [
            missing(
                f"/materials/{index}",
                "GTN",
                "/physics/damage/model",
                "Void-growth (GTN) damage needs a GTN law on at least one material.",
            )
            for index in bulk
        ]
    if _enabled(resolve_pointer(authored, "/physics/thermal", default=None)):
        diagnostics += [
            missing(
                f"/materials/{index}",
                "Thermal",
                "/physics/thermal/enabled",
                "The heat equation needs thermal properties on every material.",
            )
            for index, card in cards_by_index.items()
            if card.get("Thermal") is None
        ]
    interface = next(
        (
            key
            for key in ("cohesive_block", "precrack_block")
            if resolve_pointer(authored, f"/mesh/{key}", default=None)
        ),
        None,
    )
    # A generated law (Law) can be a cohesive one, which only the material factory can tell.
    if interface is not None and all(
        card.get("Cohesive") is None and card.get("Law") is None for card in cards_by_index.values()
    ):
        diagnostics.append(
            Diagnostic(
                code="tifem.validation.material_block_missing",
                severity=Severity.ERROR,
                message=(
                    f"mesh.{interface} names a cohesive interface, which needs a material of its "
                    "own. Add a material with a Cohesive block."
                ),
                source=DiagnosticSource.PROVIDER,
                pointer="/materials",
                details={"block": "Cohesive", "required_by": f"/mesh/{interface}"},
            )
        )
    return tuple(diagnostics)


def evaluate_document(document: DocumentEnvelope) -> EvaluationResult:
    """Validate the document, and report the material blocks that only the run would miss."""
    result = _validate_document(document)
    if not isinstance(document.authored, dict):
        return result
    missing_blocks = _material_block_diagnostics(document.authored)
    if not missing_blocks:
        return result
    return result.model_copy(
        update={"valid": False, "diagnostics": (*result.diagnostics, *missing_blocks)}
    )


def _validate_document(document: DocumentEnvelope) -> EvaluationResult:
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


def _validated_config(document: DocumentEnvelope) -> SimConfig:
    """The document as ``SimConfig``; refuses what the schema or ``SimConfig`` refuses.

    A missing material block is left to the check and to run preparation, so that a case can
    be saved before it is complete.
    """
    evaluation = _validate_document(document)
    if not evaluation.valid:
        raise DocumentRefusedError(
            "TiFEM configuration is not valid", evaluation.blocking_diagnostics
        )
    return ConfigLoader.from_dict(document.authored)


def canonical_data(config: SimConfig) -> dict[str, Any]:
    """The configuration with every value spelled out, so that it runs as the case itself does.

    A field of ``_COUNTS_WHEN_WRITTEN`` is left out when the case does not set it: its default,
    once written, would read as a choice of the author.
    """
    data = config.model_dump(mode="json")
    for path, names in _COUNTS_WHEN_WRITTEN.items():
        block: Any = config
        written: Any = data
        for part in path:
            block = getattr(block, part, None)
            written = written.get(part) if isinstance(written, dict) else None
        if block is None or not isinstance(written, dict):
            continue
        for name in names:
            if name not in block.model_fields_set:
                written.pop(name, None)
    return data


def normalize_document(
    document: DocumentEnvelope,
    *,
    repository_root: Path,
) -> DocumentEnvelope:
    config = _validated_config(document)
    normalized = canonical_data(config)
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
        raise DocumentRefusedError("TiFEM configuration rendering supports YAML only")
    if profile is RenderProfile.MINIMAL:
        data = document.authored
    elif document.normalized is not None:
        data = document.normalized
    else:
        data = canonical_data(_validated_config(document))
    return RenderResult(
        profile=profile,
        provider_revision=PROVIDER_REVISION,
        format=format,
        text=dump_config(data),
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
    "canonical_data",
    "evaluate_document",
    "normalize_document",
    "parse_document",
    "recognize_document",
    "render_document",
    "resolve_resource_path",
    "resource_path_evidence",
    "schema_bundle",
]
