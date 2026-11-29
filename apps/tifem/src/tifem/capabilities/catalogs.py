"""Catalog and demo-template projections over current TiFEM authorities."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from nw_capabilities.contracts import (
    Catalog,
    CatalogEntry,
    CompatibilityPredicate,
    CompatibilityRange,
    DocumentBody,
    EvidenceKind,
    EvidenceRef,
    SemanticVersion,
    SupportMaturity,
    Template,
    VersionDomain,
)

from .authoring import (
    coerce_schema_value,
    dotted_path_to_json_pointer,
    experimental_patch_paths,
    typed_json_patch,
    with_experimental_opt_in,
)
from .documents import APP_ID, DOCUMENT_VERSION, schema_bundle
from .workflows import load_workflow_cards


def _compatibility() -> CompatibilityPredicate:
    return CompatibilityPredicate(
        app_id=APP_ID,
        schema_version=CompatibilityRange(
            domain=VersionDomain.DOCUMENT_SCHEMA,
            min_inclusive=DOCUMENT_VERSION,
            max_exclusive=SemanticVersion(major=2, minor=0, patch=0),
        ),
    )


def _revision(entries: Sequence[CatalogEntry]) -> str:
    payload = [entry.model_dump(mode="json") for entry in entries]
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def _catalog(
    catalog_id: str,
    title: str,
    entries: Sequence[CatalogEntry],
    *,
    description: str,
) -> Catalog:
    values = tuple(entries)
    return Catalog(
        id=catalog_id,
        title=title,
        revision=_revision(values),
        entries=values,
        description=description,
    )


def _reference_kind(reference: str) -> EvidenceKind:
    if "examples/fem/demos/" in reference:
        return EvidenceKind.DEMO
    if "/tests/" in reference or reference.startswith("apps/tifem/tests/"):
        return EvidenceKind.TEST
    return EvidenceKind.DOCUMENT


def _workflow_evidence(card: Any) -> tuple[EvidenceRef, ...]:
    return tuple(
        EvidenceRef(
            kind=_reference_kind(seed.path),
            reference=seed.path,
            note=seed.note or f"Current evidence level: {seed.evidence}.",
            evidence_level=seed.evidence,
            seed_kind=seed.kind,
        )
        for seed in card.seed_configs
    )


def _is_experimental_value(schema: Mapping[str, Any], pointer: str, value: Any) -> bool:
    return bool(experimental_patch_paths(((pointer, value),), schema=schema))


def _experimental_maturity(experimental: bool) -> dict[str, str]:
    """``maturity: experimental`` for an entry that selects a schema-marked option, else nothing."""
    return {"maturity": SupportMaturity.EXPERIMENTAL.value} if experimental else {}


def _workflow_entries(cards: Sequence[Any], schema: Mapping[str, Any]) -> tuple[CatalogEntry, ...]:
    entries: list[CatalogEntry] = []
    for card in cards:
        reasons = tuple(card.notes)
        if not card.gate_satisfied:
            reasons += (f"Evidence gate {card.gate!r} is not yet satisfied.",)
        default_patch = (
            typed_json_patch(
                with_experimental_opt_in(card.default_patch, schema=schema), schema=schema
            )
            if card.default_patch
            else None
        )
        experimental = bool(experimental_patch_paths(card.default_patch, schema=schema))
        entries.append(
            CatalogEntry(
                value=card.id,
                label=card.title,
                description=card.description,
                available=True,
                evidence=_workflow_evidence(card),
                ui_status=card.ui_status,
                confidence=card.confidence.slug,
                strongest_evidence=(
                    card.strongest_evidence.slug if card.strongest_evidence is not None else None
                ),
                gate=card.gate,
                gate_satisfied=card.gate_satisfied,
                reasons=reasons,
                field_exposure=card.exposure_groups(),
                default_patch=default_patch,
                seed_configs=tuple(seed.to_dict() for seed in card.seed_configs),
                **_experimental_maturity(experimental),
            )
        )
    return tuple(entries)


def _rule_entries(manifest: Any, schema: Mapping[str, Any]) -> tuple[CatalogEntry, ...]:
    entries: list[CatalogEntry] = []
    for rule in manifest.rules:
        source = f"apps/tifem/src/tifem/Sim_managers/config/schema.py#{rule.source_validator}"
        entries.append(
            CatalogEntry(
                value=rule.id,
                label=rule.id.replace("_", " ").title(),
                description=rule.message,
                evidence=(
                    EvidenceRef(
                        kind=EvidenceKind.DOCUMENT,
                        reference=source,
                        note="Current validator-backed constraint guidance.",
                    ),
                ),
                severity=rule.severity,
                scope=rule.scope,
                kind=rule.kind,
                source_path=rule.field_path,
                pointer=dotted_path_to_json_pointer(rule.field_path),
                when=dict(rule.when),
                requires=dict(rule.requires),
                source_validator=rule.source_validator,
                suggested_fix=(
                    typed_json_patch(rule.suggested_patch, schema=schema)
                    if rule.suggested_patch
                    else None
                ),
            )
        )
    return tuple(entries)


def _disabled_entries(manifest: Any, schema: Mapping[str, Any]) -> tuple[CatalogEntry, ...]:
    entries: list[CatalogEntry] = []
    for option in manifest.disabled_options:
        pointer = dotted_path_to_json_pointer(option.path)
        value = coerce_schema_value(option.value, pointer=pointer, schema=schema)
        entries.append(
            CatalogEntry(
                value={"path": pointer, "value": value},
                label=f"{option.path} = {option.value}",
                description=option.reason,
                available=False,
                unavailable_reason=option.reason,
                evidence=(
                    EvidenceRef(
                        kind=EvidenceKind.DOCUMENT,
                        reference=option.source,
                        note=f"Disable policy: {option.policy}.",
                    ),
                ),
                source_path=option.path,
                pointer=pointer,
                policy=option.policy,
                revisit_when=option.revisit_when,
                suggested_fix=(
                    typed_json_patch(option.suggested_patch, schema=schema)
                    if option.suggested_patch
                    else None
                ),
            )
        )
    return tuple(entries)


def _allowed_entries(manifest: Any, schema: Mapping[str, Any]) -> tuple[CatalogEntry, ...]:
    entries: list[CatalogEntry] = []
    for option in manifest.allowed_options:
        pointer = dotted_path_to_json_pointer(option.path)
        value = coerce_schema_value(option.value, pointer=pointer, schema=schema)
        entries.append(
            CatalogEntry(
                value={"path": pointer, "value": value},
                label=f"{option.path} = {option.value}",
                description=option.corrects_claim,
                available=True,
                evidence=tuple(
                    EvidenceRef(
                        kind=_reference_kind(reference),
                        reference=reference,
                        note="Current source-backed allowed option.",
                    )
                    for reference in option.evidence
                ),
                source_path=option.path,
                pointer=pointer,
                status=option.status,
                corrects_claim=option.corrects_claim,
                **_experimental_maturity(_is_experimental_value(schema, pointer, value)),
            )
        )
    return tuple(entries)


def _exposure_entries(manifest: Any, schema: Mapping[str, Any]) -> tuple[CatalogEntry, ...]:
    entries: list[CatalogEntry] = []
    for rule in manifest.exposure_levels:
        pointer = dotted_path_to_json_pointer(rule.path)
        value = coerce_schema_value(rule.value, pointer=pointer, schema=schema)
        entries.append(
            CatalogEntry(
                value={"path": pointer, "value": value},
                label=f"{rule.path} = {rule.value}",
                description=rule.note,
                available=rule.exposure != "disabled",
                unavailable_reason=rule.note if rule.exposure == "disabled" else "",
                source_path=rule.path,
                pointer=pointer,
                exposure=rule.exposure,
                **_experimental_maturity(_is_experimental_value(schema, pointer, value)),
            )
        )
    return tuple(entries)


def _lesson_entries() -> tuple[CatalogEntry, ...]:
    # The lesson authority is currently a no-op shim, so this catalog is empty.
    from tifem.capabilities.support.lessons import load_lessons

    return tuple(
        CatalogEntry(
            value=lesson.id,
            label=lesson.title,
            description=lesson.message,
            available=lesson.severity != "error",
            unavailable_reason=lesson.message if lesson.severity == "error" else "",
            evidence=(
                EvidenceRef(
                    kind=EvidenceKind.LESSON,
                    reference=f"tifem.capabilities.support.lessons#{lesson.id}",
                ),
            ),
            severity=lesson.severity,
            trigger=lesson.trigger,
            affected_demos=tuple(lesson.affected_demos),
        )
        for lesson in load_lessons()
    )


def build_catalogs(
    *,
    cards: Sequence[Any] | None = None,
    constraint_manifest: Any | None = None,
) -> tuple[Catalog, ...]:
    """Build app-owned catalogs directly from generated model authorities."""
    current_cards = tuple(cards) if cards is not None else load_workflow_cards()
    if constraint_manifest is None:
        from tifem.capabilities.authoring_data.authority import (
            build_tifem_constraint_manifest_model,
        )

        constraint_manifest = build_tifem_constraint_manifest_model()
    schema = schema_bundle().root
    workflow_entries = _workflow_entries(current_cards, schema)
    rule_entries = _rule_entries(constraint_manifest, schema)
    disabled_entries = _disabled_entries(constraint_manifest, schema)
    allowed_entries = _allowed_entries(constraint_manifest, schema)
    exposure_entries = _exposure_entries(constraint_manifest, schema)
    lesson_entries = _lesson_entries()
    return (
        _catalog(
            "tifem.workflows",
            "TiFEM workflows",
            workflow_entries,
            description="Current generated workflow cards, evidence, exposure, and reasons.",
        ),
        _catalog(
            "tifem.constraints.rules",
            "TiFEM constraint guidance",
            rule_entries,
            description="Validator-backed guidance; provider evaluation remains authoritative.",
        ),
        _catalog(
            "tifem.constraints.disabled-options",
            "Unavailable TiFEM options",
            disabled_entries,
            description="Disabled and not-yet-implemented values with explicit reasons and fixes.",
        ),
        _catalog(
            "tifem.constraints.allowed-options",
            "Source-backed TiFEM options",
            allowed_entries,
            description="Current options that supersede retired lesson claims.",
        ),
        _catalog(
            "tifem.constraints.exposure",
            "TiFEM option exposure",
            exposure_entries,
            description="Current generated option exposure guidance.",
        ),
        _catalog(
            "tifem.lessons",
            "TiFEM lessons",
            lesson_entries,
            description="Current lesson authority projected as guidance, never structural truth.",
        ),
    )


def _portable_path(path: str, repository_root: Path) -> str:
    candidate = Path(path).expanduser()
    try:
        return candidate.resolve().relative_to(repository_root.resolve()).as_posix()
    except ValueError:
        return candidate.as_posix()


def build_templates() -> tuple[Template, ...]:
    """Discover demo recipes and classify every full-document template."""
    from tifem.capabilities.authoring_data.source_inventory import find_repo_root
    from tifem.capabilities.support import recipes as recipe_authority

    repository_root = find_repo_root()
    templates: list[Template] = []
    for recipe in recipe_authority.load_recipe_catalogue():
        status = str(recipe.get("status", "scaffolded"))
        if status == "working":
            validation_status = "valid"
        elif status == "broken":
            validation_status = "broken"
        else:
            validation_status = "scaffolded"
        diagnostics = tuple(str(item) for item in recipe.get("errors", ()))
        if validation_status != "valid" and not diagnostics:
            diagnostics = (f"Recipe authority classified this template as {status!r}.",)
        path = _portable_path(str(recipe.get("path", recipe["id"])), repository_root)
        templates.append(
            Template(
                id=str(recipe["id"]),
                title=str(recipe.get("label", recipe["id"])),
                description=f"Discovered TiFEM demo template from {path}.",
                applies_to=_compatibility(),
                body=DocumentBody(document=recipe.get("config", {})),
                evidence=(
                    EvidenceRef(
                        kind=EvidenceKind.DEMO,
                        reference=path,
                        note=f"Demo recipe classification: {validation_status}.",
                    ),
                ),
                validation_status=validation_status,
                diagnostics=diagnostics,
                runnable=validation_status == "valid",
                source="demo discovery",
                source_path=path,
                demo=recipe.get("demo", ""),
            )
        )
    return tuple(templates)


__all__ = ["build_catalogs", "build_templates"]
