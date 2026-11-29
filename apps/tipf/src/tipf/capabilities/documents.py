"""TiPF schema-v2 and legacy document lifecycle implementation."""

from __future__ import annotations

import hashlib
import json
import re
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
    JsonPatch,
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
    SuggestedFix,
    SupportState,
    UiStateRef,
    escape_token,
    format_pointer,
)
from tipf.Models.registry import capabilities_of
from tipf.Sim_managers.config.loader import ConfigError, ConfigLoader
from tipf.Sim_managers.config.schema import SimConfig

APP_ID = "tipf"
PROVIDER_ID = "tipf-capability-provider"
PROVIDER_REVISION = "tipf-capability-provider-0.1.0"
SCHEMA_ID = "https://numerixweave.invalid/schemas/tipf/sim-config"
LEGACY_SCHEMA_ID = "https://numerixweave.invalid/schemas/tipf/legacy-flat-case"
DOCUMENT_VERSION = SemanticVersion(major=2, minor=0, patch=0)
LEGACY_VERSION = SemanticVersion(major=1, minor=0, patch=0)

_V2_SIGNATURE = frozenset({"version", "grid", "bc", "materials", "time"})
_LEGACY_SIGNATURE = frozenset(
    {
        "time_step",
        "number_of_steps",
        "space_step",
        "physical_domain",
        "number_of_phases",
        "number_of_species",
    }
)
_BOUNDARY_MESSAGE = re.compile(
    r"bc\.fields\[(?P<quote>['\"])(?P<field>.+?)(?P=quote)\](?:\.(?P<face>[a-z_]+))?"
)


def _revision(root: dict[str, Any]) -> str:
    encoded = json.dumps(root, sort_keys=True, separators=(",", ":")).encode()
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def schema_bundle() -> SchemaBundle:
    """Generate the authoritative self-contained SimConfig schema-v2 bundle."""
    root = SimConfig.model_json_schema(mode="validation")
    root["$schema"] = JSON_SCHEMA_2020_12
    root["$id"] = SCHEMA_ID
    root["x-numerixweave-app-id"] = APP_ID
    root["x-numerixweave-document-schema"] = str(DOCUMENT_VERSION)
    version = dict(root["properties"]["version"])
    version["const"] = "2.0"
    root["properties"]["version"] = version
    return SchemaBundle(
        schema_id=SCHEMA_ID,
        version=DOCUMENT_VERSION,
        revision=_revision(root),
        root=root,
    )


def legacy_schema_bundle() -> SchemaBundle:
    """Describe only enough legacy shape for explicit provider recognition/migration."""
    root: dict[str, Any] = {
        "$schema": JSON_SCHEMA_2020_12,
        "$id": LEGACY_SCHEMA_ID,
        "title": "Archived flat TiPF case",
        "type": "object",
        "required": sorted(_LEGACY_SIGNATURE),
        "properties": {name: {} for name in sorted(_LEGACY_SIGNATURE)},
        "additionalProperties": True,
        "x-numerixweave-app-id": APP_ID,
        "x-numerixweave-document-schema": str(LEGACY_VERSION),
        "x-numerixweave-migration-only": True,
    }
    return SchemaBundle(
        schema_id=LEGACY_SCHEMA_ID,
        version=LEGACY_VERSION,
        revision=_revision(root),
        root=root,
    )


def _decode(content: bytes, source_format: SourceFormat) -> Any:
    text = content.decode("utf-8")
    if source_format is SourceFormat.JSON:
        return json.loads(text)
    return yaml.safe_load(text)


def _guess_format(content: bytes, source: DocumentSource | None) -> SourceFormat:
    if source is not None:
        return source.format
    return SourceFormat.JSON if content.lstrip().startswith((b"{", b"[")) else SourceFormat.YAML


def recognize_document(
    content: bytes,
    source: DocumentSource | None = None,
) -> RecognitionCandidate:
    """Recognize current, legacy, and scaffold TiPF content with explicit evidence."""
    try:
        parsed = _decode(content, _guess_format(content, source))
    except (UnicodeDecodeError, json.JSONDecodeError, yaml.YAMLError) as exception:
        return RecognitionCandidate(
            app_id=APP_ID,
            provider_id=PROVIDER_ID,
            score=0.0,
            confidence=RecognitionConfidence.LOW,
            reasons=(f"content is not parseable YAML/JSON: {type(exception).__name__}",),
            schema_id=SCHEMA_ID,
            schema_version=DOCUMENT_VERSION,
        )
    if not isinstance(parsed, dict):
        return RecognitionCandidate(
            app_id=APP_ID,
            provider_id=PROVIDER_ID,
            score=0.0,
            confidence=RecognitionConfidence.LOW,
            reasons=("top level is not a mapping",),
            schema_id=SCHEMA_ID,
            schema_version=DOCUMENT_VERSION,
        )

    v2_present = sorted(_V2_SIGNATURE.intersection(parsed))
    legacy_present = sorted(_LEGACY_SIGNATURE.intersection(parsed))
    version_is_v2 = str(parsed.get("version")) == "2.0"
    reasons: list[str] = []
    if version_is_v2:
        reasons.append("version == 2.0")
    reasons.append(f"TiPF schema-v2 key coverage {len(v2_present)}/{len(_V2_SIGNATURE)}")
    if parsed.get("physics_complete") is False:
        reasons.append("physics_complete: false marks a non-runnable TiPF scaffold")

    if version_is_v2 and len(v2_present) == len(_V2_SIGNATURE):
        return RecognitionCandidate(
            app_id=APP_ID,
            provider_id=PROVIDER_ID,
            score=0.99,
            confidence=RecognitionConfidence.HIGH,
            reasons=tuple(reasons),
            schema_id=SCHEMA_ID,
            schema_version=DOCUMENT_VERSION,
        )
    if len(legacy_present) == len(_LEGACY_SIGNATURE):
        return RecognitionCandidate(
            app_id=APP_ID,
            provider_id=PROVIDER_ID,
            score=0.94,
            confidence=RecognitionConfidence.HIGH,
            reasons=(
                f"archived TiPF flat-key coverage {len(legacy_present)}/{len(_LEGACY_SIGNATURE)}",
                "requires explicit migration to schema version 2.0",
            ),
            schema_id=LEGACY_SCHEMA_ID,
            schema_version=LEGACY_VERSION,
        )
    coverage = len(v2_present) / len(_V2_SIGNATURE)
    return RecognitionCandidate(
        app_id=APP_ID,
        provider_id=PROVIDER_ID,
        score=min(0.55, coverage * 0.55),
        confidence=RecognitionConfidence.LOW,
        reasons=(*reasons, "partial TiPF shape; explicit provider selection remains required"),
        schema_id=SCHEMA_ID,
        schema_version=DOCUMENT_VERSION,
    )


def _parse_diagnostic(exception: Exception, source_format: SourceFormat) -> Diagnostic:
    line = getattr(exception, "lineno", None)
    column = getattr(exception, "colno", None)
    mark = getattr(exception, "problem_mark", None)
    if mark is not None:
        line, column = int(mark.line) + 1, int(mark.column) + 1
    span = None
    if isinstance(line, int) and isinstance(column, int):
        span = SourceSpan(
            start_line=line,
            start_column=column,
            end_line=line,
            end_column=column,
        )
    return Diagnostic(
        code=f"tipf.{source_format.value}.parse",
        severity=Severity.ERROR,
        message=str(exception),
        source=DiagnosticSource.PROVIDER,
        span=span,
        details={"exception_type": type(exception).__name__},
    )


def parse_document(content: bytes, source: DocumentSource) -> ParseResult:
    try:
        authored = _decode(content, source.format)
    except (UnicodeDecodeError, json.JSONDecodeError, yaml.YAMLError) as exception:
        return ParseResult(ok=False, diagnostics=(_parse_diagnostic(exception, source.format),))
    if not isinstance(authored, dict):
        return ParseResult(
            ok=False,
            diagnostics=(
                Diagnostic(
                    code="tipf.document.root",
                    severity=Severity.ERROR,
                    message="TiPF configuration must contain a mapping at the top level",
                    source=DiagnosticSource.SCHEMA,
                ),
            ),
        )
    legacy = len(_LEGACY_SIGNATURE.intersection(authored)) == len(_LEGACY_SIGNATURE)
    schema_id = LEGACY_SCHEMA_ID if legacy and str(authored.get("version")) != "2.0" else SCHEMA_ID
    schema_version = LEGACY_VERSION if schema_id == LEGACY_SCHEMA_ID else DOCUMENT_VERSION
    return ParseResult(
        ok=True,
        document=DocumentEnvelope(
            app_id=APP_ID,
            schema_id=schema_id,
            schema_version=schema_version,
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


def _semantic_pointer(message: str, location: tuple[Any, ...]) -> str:
    if location:
        return format_pointer(str(token) for token in location)
    boundary = _BOUNDARY_MESSAGE.search(message)
    if boundary is not None:
        tokens = ("bc", "fields", boundary.group("field"))
        if boundary.group("face"):
            tokens += (boundary.group("face"),)
        return format_pointer(tokens)
    for text, pointer in (
        ("materials.n_phases", "/materials/n_phases"),
        ("materials.n_species", "/materials/n_species"),
        ("physics.initial_condition", "/physics/initial_condition"),
        ("physics.temperature", "/physics/temperature"),
        ("physics.anisotropy.kind", "/physics/anisotropy/kind"),
        ("physics.model", "/physics/model"),
    ):
        if text in message:
            return pointer
    return ""


def _validation_diagnostics(
    exception: ValidationError,
    *,
    model_requirements: dict[str, Any] | None = None,
) -> tuple[Diagnostic, ...]:
    diagnostics: list[Diagnostic] = []
    for error in exception.errors(include_url=False):
        location = tuple(error.get("loc", ()))
        message = str(error.get("msg", "invalid TiPF configuration"))
        diagnostics.append(
            Diagnostic(
                code=f"tipf.validation.{error.get('type', 'value_error')}",
                severity=Severity.ERROR,
                message=message,
                source=DiagnosticSource.SCHEMA,
                pointer=_semantic_pointer(message, location),
                details={
                    "loc": list(location),
                    "type": str(error.get("type", "value_error")),
                    "input": _json_compatible(error.get("input")),
                    "context": _json_compatible(error.get("ctx") or {}),
                    **(
                        {"model_requirements": model_requirements}
                        if model_requirements is not None
                        else {}
                    ),
                },
            )
        )
    return tuple(diagnostics)


def _model_requirements(authored: dict[str, Any]) -> dict[str, Any] | None:
    physics = authored.get("physics")
    if not isinstance(physics, dict) or not isinstance(physics.get("model"), str):
        return None
    model = physics["model"]
    try:
        capabilities = capabilities_of(model)
    except ValueError:
        return None
    materials = authored.get("materials")
    n_phases = materials.get("n_phases") if isinstance(materials, dict) else None
    n_species = materials.get("n_species") if isinstance(materials, dict) else None
    resolved_n_phases = capabilities.n_phases if capabilities.n_phases is not None else n_phases
    resolved_n_species = capabilities.n_species if capabilities.n_species is not None else n_species
    boundary_fields = tuple(
        {
            "name": spec.name,
            "components": (
                spec.components
                if isinstance(spec.components, int)
                else resolved_n_phases
                if spec.components == "n_phases"
                else resolved_n_species
            ),
            "component_source": spec.components,
            "simplex": spec.simplex,
            "unit_interval": spec.unit_interval,
            "allowed_kinds": ("periodic", "neumann", "dirichlet"),
        }
        for spec in capabilities.boundary_fields
    )
    return {
        "model": model,
        "n_phases": capabilities.n_phases,
        "n_species": capabilities.n_species,
        "supports_anisotropy": capabilities.supports_anisotropy,
        "boundary_fields": boundary_fields,
        "initial_conditions": capabilities.initial_conditions,
        "default_initial_condition": capabilities.default_initial_condition,
        "uses_temperature": capabilities.isothermal,
    }


def _active_faces(authored: dict[str, Any]) -> tuple[str, ...]:
    grid = authored.get("grid")
    dims = grid.get("dims") if isinstance(grid, dict) else None
    faces = ("x_min", "x_max", "y_min", "y_max")
    return (*faces, "z_min", "z_max") if dims == 3 else faces


def _model_ui_state(
    authored: dict[str, Any],
    requirements: dict[str, Any] | None,
) -> tuple[UiStateRef, ...]:
    if requirements is None:
        return ()
    states: list[UiStateRef] = [
        UiStateRef(
            pointer="/materials/n_phases",
            state=SupportState.SUPPORTED,
            expected_value=requirements["n_phases"],
            source_pointer="/physics/model",
        ),
        UiStateRef(
            pointer="/materials/n_species",
            state=SupportState.SUPPORTED,
            expected_value=requirements["n_species"],
            source_pointer="/physics/model",
        ),
    ]
    physics = authored.get("physics")
    states.append(
        UiStateRef(
            pointer="/physics/initial_condition",
            state=SupportState.SUPPORTED,
            allowed_values=requirements["initial_conditions"],
            default_value=requirements["default_initial_condition"],
            source_pointer="/physics/model",
        )
    )
    requested_temperature = physics.get("temperature") if isinstance(physics, dict) else None
    if requirements["uses_temperature"]:
        states.append(
            UiStateRef(
                pointer="/physics/temperature",
                state=SupportState.SUPPORTED,
                source_pointer="/physics/model",
            )
        )
    else:
        states.append(
            UiStateRef(
                pointer="/physics/temperature",
                state=SupportState.UNSUPPORTED,
                reason="The selected model carries no temperature field.",
                enabled=requested_temperature is not None,
                requested_value=requested_temperature,
                source_pointer="/physics/model",
            )
        )
    anisotropy = physics.get("anisotropy") if isinstance(physics, dict) else None
    requested = anisotropy.get("kind") if isinstance(anisotropy, dict) else "isotropic"
    if requested != "isotropic":
        reason = (
            "The selected model declares no anisotropy support."
            if not requirements["supports_anisotropy"]
            else "Config-driven non-isotropic construction is not wired in this release."
        )
        states.append(
            UiStateRef(
                pointer="/physics/anisotropy/kind",
                state=SupportState.UNSUPPORTED,
                reason=reason,
                enabled=True,
                requested_value=requested,
                supported_value="isotropic",
            )
        )
    else:
        states.append(
            UiStateRef(
                pointer="/physics/anisotropy/kind",
                state=SupportState.SUPPORTED,
                supported_value="isotropic",
            )
        )
    for field in requirements["boundary_fields"]:
        states.append(
            UiStateRef(
                pointer=f"/bc/fields/{escape_token(field['name'])}",
                state=SupportState.SUPPORTED,
                reason="",
                components=field["components"],
                component_source=field["component_source"],
                simplex=field["simplex"],
                unit_interval=field["unit_interval"],
                allowed_kinds=field["allowed_kinds"],
                active_faces=_active_faces(authored),
                source_pointer="/physics/model",
            )
        )
    return tuple(states)


def _replace_fix(
    *,
    title: str,
    pointer: str,
    current: Any,
    value: Any,
    safe: bool,
) -> SuggestedFix:
    return SuggestedFix(
        title=title,
        description=f"Use the selected model's declared requirement at {pointer}.",
        safe=safe,
        patch=JsonPatch.model_validate(
            [
                {"op": "test", "path": pointer, "value": current},
                {"op": "replace", "path": pointer, "value": value},
            ]
        ),
    )


def _model_suggested_fixes(
    authored: dict[str, Any],
    requirements: dict[str, Any] | None,
) -> tuple[SuggestedFix, ...]:
    if requirements is None:
        return ()
    fixes: list[SuggestedFix] = []
    materials = authored.get("materials")
    if isinstance(materials, dict):
        for key, label in (("n_phases", "phase"), ("n_species", "species")):
            expected = requirements[key]
            current = materials.get(key)
            if expected is not None and current is not None and current != expected:
                fixes.append(
                    _replace_fix(
                        title=f"Set the model-required {label} count to {expected}",
                        pointer=f"/materials/{key}",
                        current=current,
                        value=expected,
                        safe=False,
                    )
                )

    physics = authored.get("physics")
    anisotropy = physics.get("anisotropy") if isinstance(physics, dict) else None
    requested = anisotropy.get("kind") if isinstance(anisotropy, dict) else None
    if requested is not None and requested != "isotropic":
        fixes.append(
            _replace_fix(
                title="Use supported isotropic construction",
                pointer="/physics/anisotropy/kind",
                current=requested,
                value="isotropic",
                safe=True,
            )
        )

    required_fields = {
        field["name"]: {face: {"kind": "periodic"} for face in _active_faces(authored)}
        for field in requirements["boundary_fields"]
    }
    bc = authored.get("bc")
    fields = bc.get("fields") if isinstance(bc, dict) else None
    missing = {
        name: policy
        for name, policy in required_fields.items()
        if not isinstance(fields, dict) or name not in fields
    }
    if missing:
        if not isinstance(bc, dict):
            operations = [{"op": "add", "path": "/bc", "value": {"fields": required_fields}}]
        elif not isinstance(fields, dict):
            operations = [{"op": "add", "path": "/bc/fields", "value": required_fields}]
        else:
            operations = [
                {
                    "op": "add",
                    "path": f"/bc/fields/{escape_token(name)}",
                    "value": policy,
                }
                for name, policy in missing.items()
            ]
        fixes.append(
            SuggestedFix(
                title="Add model-required periodic boundary fields",
                description=(
                    "Add only missing field policies; existing boundary content is preserved."
                ),
                safe=True,
                patch=JsonPatch.model_validate(operations),
            )
        )
    return tuple(fixes)


def _scaffold_diagnostics(authored: dict[str, Any]) -> tuple[Diagnostic, ...]:
    diagnostics: list[Diagnostic] = []
    if authored.get("physics_complete") is False:
        diagnostics.append(
            Diagnostic(
                code="tipf.scaffold.physics_incomplete",
                severity=Severity.ERROR,
                message=(
                    "This document is an authoring scaffold, not a runnable case; complete the "
                    "physics and remove the physics_complete: false sentinel."
                ),
                source=DiagnosticSource.PROVIDER,
                pointer="/physics_complete",
            )
        )
    return tuple(diagnostics)


def evaluate_document(document: DocumentEnvelope) -> EvaluationResult:
    if document.schema_version == LEGACY_VERSION:
        return EvaluationResult(
            valid=False,
            document=document,
            diagnostics=(
                Diagnostic(
                    code="tipf.migration.required",
                    severity=Severity.ERROR,
                    message="Archived flat TiPF cases require explicit migration to schema 2.0.",
                    source=DiagnosticSource.MIGRATION,
                    pointer="",
                ),
            ),
        )
    if not isinstance(document.authored, dict):
        return EvaluationResult(
            valid=False,
            document=document,
            diagnostics=(
                Diagnostic(
                    code="tipf.validation.root",
                    severity=Severity.ERROR,
                    message="TiPF configuration must be a mapping",
                    source=DiagnosticSource.SCHEMA,
                ),
            ),
        )
    requirements = _model_requirements(document.authored)
    ui_state = _model_ui_state(document.authored, requirements)
    suggested_fixes = _model_suggested_fixes(document.authored, requirements)
    scaffold = _scaffold_diagnostics(document.authored)
    if scaffold:
        return EvaluationResult(
            valid=False,
            document=document,
            diagnostics=scaffold,
            suggested_fixes=suggested_fixes,
            ui_state=ui_state,
            model_requirements=requirements,
            runnable=False,
        )
    try:
        ConfigLoader.from_dict(
            document.authored,
            source=document.source.path if document.source else "<document>",
        )
    except ConfigError as exception:
        return EvaluationResult(
            valid=False,
            document=document,
            diagnostics=(
                Diagnostic(
                    code="tipf.validation.config",
                    severity=Severity.ERROR,
                    message=str(exception),
                    source=DiagnosticSource.SCHEMA,
                    pointer="/version" if "version" in str(exception).lower() else "",
                ),
            ),
            suggested_fixes=suggested_fixes,
            ui_state=ui_state,
            model_requirements=requirements,
            runnable=False,
        )
    except ValidationError as exception:
        return EvaluationResult(
            valid=False,
            document=document,
            diagnostics=_validation_diagnostics(
                exception,
                model_requirements=requirements,
            ),
            suggested_fixes=suggested_fixes,
            ui_state=ui_state,
            model_requirements=requirements,
            runnable=False,
        )
    return EvaluationResult(
        valid=True,
        document=document,
        ui_state=ui_state,
        model_requirements=requirements,
        runnable=True,
    )


def normalize_document(document: DocumentEnvelope) -> DocumentEnvelope:
    if not isinstance(document.authored, dict):
        raise ValueError("TiPF configuration must be a mapping before normalization")
    config = ConfigLoader.from_dict(
        document.authored,
        source=document.source.path if document.source else "<document>",
    )
    return document.model_copy(
        update={
            "normalized": config.model_dump(mode="json"),
            "provider_revision": PROVIDER_REVISION,
        }
    )


def render_document(
    document: DocumentEnvelope,
    profile: RenderProfile,
    source_format: SourceFormat,
) -> RenderResult:
    if profile is RenderProfile.MINIMAL:
        data = document.authored
    elif document.normalized is not None:
        data = document.normalized
    else:
        data = normalize_document(document).normalized
    if source_format is SourceFormat.JSON:
        text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    else:
        text = yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    return RenderResult(
        profile=profile,
        provider_revision=PROVIDER_REVISION,
        format=source_format,
        text=text,
    )


__all__ = [
    "APP_ID",
    "DOCUMENT_VERSION",
    "LEGACY_SCHEMA_ID",
    "LEGACY_VERSION",
    "PROVIDER_ID",
    "PROVIDER_REVISION",
    "SCHEMA_ID",
    "evaluate_document",
    "legacy_schema_bundle",
    "normalize_document",
    "parse_document",
    "recognize_document",
    "render_document",
    "schema_bundle",
]
