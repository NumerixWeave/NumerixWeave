"""Harvest TiPF demo documents as classified templates and guided workflows."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

from nw_capabilities.contracts import (
    CompatibilityPredicate,
    CompatibilityRange,
    CompletionHint,
    DocumentBody,
    DocumentEnvelope,
    DocumentSource,
    EvidenceKind,
    EvidenceRef,
    SemanticVersion,
    SourceFormat,
    Template,
    VersionDomain,
    Workflow,
    WorkflowStep,
)

from .documents import APP_ID, DOCUMENT_VERSION, SCHEMA_ID, evaluate_document

_SLUG = re.compile(r"[^a-z0-9]+")


def _compatibility() -> CompatibilityPredicate:
    return CompatibilityPredicate(
        app_id=APP_ID,
        schema_version=CompatibilityRange(
            domain=VersionDomain.DOCUMENT_SCHEMA,
            min_inclusive=DOCUMENT_VERSION,
            max_exclusive=SemanticVersion(major=3, minor=0, patch=0),
        ),
    )


def _template_id(relative: Path) -> str:
    stem = _SLUG.sub("-", relative.with_suffix("").as_posix().lower()).strip("-")
    return f"tipf.demo.{stem}"


def _demo_paths(repository_root: Path) -> tuple[Path, ...]:
    demo_root = repository_root / "examples" / "pf" / "demos"
    if not demo_root.is_dir():
        raise FileNotFoundError(
            "TiPF template discovery requires an explicit repository root containing "
            f"examples/pf/demos; no demo tree exists under {repository_root}. "
            "Packaged installs do not bundle repository demos."
        )
    return tuple(sorted(demo_root.glob("*/config*.yaml")))


def build_templates(*, repository_root: str | Path) -> tuple[Template, ...]:
    """Discover every schema-v2 demo and preserve runnable/scaffold classification."""
    root = Path(repository_root).expanduser().resolve()
    templates: list[Template] = []
    for path in _demo_paths(root):
        authored = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(authored, dict) or str(authored.get("version")) != "2.0":
            continue
        relative = path.relative_to(root)
        evaluation = evaluate_document(
            DocumentEnvelope(
                app_id=APP_ID,
                schema_id=SCHEMA_ID,
                schema_version=DOCUMENT_VERSION,
                authored=authored,
                source=DocumentSource(
                    format=SourceFormat.YAML,
                    path=relative.as_posix(),
                    byte_length=path.stat().st_size,
                ),
            )
        )
        scaffold = any(item.code.startswith("tipf.scaffold.") for item in evaluation.diagnostics)
        if evaluation.valid:
            status = "valid"
        elif scaffold:
            status = "scaffolded"
        else:
            status = "broken"
        diagnostics = tuple(item.message for item in evaluation.diagnostics)
        if status != "valid" and not diagnostics:
            diagnostics = (f"Provider evaluation classified this template as {status}.",)
        title = str(authored.get("name") or path.parent.name).replace("_", " ").title()
        templates.append(
            Template(
                id=_template_id(relative),
                title=title,
                description=f"Discovered TiPF schema-v2 demo from {relative.as_posix()}.",
                applies_to=_compatibility(),
                body=DocumentBody(document=authored),
                evidence=(
                    EvidenceRef(
                        kind=EvidenceKind.DEMO,
                        reference=relative.as_posix(),
                        note=f"Provider evaluation classification: {status}.",
                    ),
                ),
                validation_status=status,
                diagnostics=diagnostics,
                runnable=status == "valid",
                source_path=relative.as_posix(),
                scaffold=bool(scaffold),
            )
        )
    return tuple(templates)


def build_workflows(*, repository_root: str | Path) -> tuple[Workflow, ...]:
    """Expose the seven-page guided flow with runnable mixed-BC evidence."""
    templates = build_templates(repository_root=repository_root)
    mixed = next(
        (
            item
            for item in templates
            if item.model_extra
            and str(item.model_extra.get("source_path", "")).endswith(
                "05_binary_allen_cahn_mixed_bc_3d/config.yaml"
            )
        ),
        None,
    )
    seed = mixed.body if mixed is not None and mixed.runnable else None
    evidence = mixed.evidence if mixed is not None else ()
    page_specs = (
        ("grid-domain", "Grid / Domain", "/grid"),
        ("model", "Model", "/physics/model"),
        ("materials-species", "Materials / Species", "/materials"),
        ("boundaries", "Boundary Conditions", "/bc/fields"),
        ("initial-state", "Initial State", "/physics/initial_condition"),
        ("time-solver", "Time / Solver", "/time"),
        ("output", "Output", "/output"),
    )
    return (
        Workflow(
            id="tipf.schema-v2.guided",
            title="Guided TiPF schema-v2 case",
            description=(
                "Seven provider-defined pages using generic widgets and live model evaluation."
            ),
            applies_to=_compatibility(),
            steps=tuple(
                WorkflowStep(
                    id=step_id,
                    title=title,
                    view_id="tipf-guided",
                    completion=(CompletionHint(pointer=pointer, message=f"Complete {title}."),),
                    page_id=f"tipf-{step_id}",
                )
                for step_id, title, pointer in page_specs
            ),
            seed=seed,
            evidence=evidence,
        ),
    )


__all__ = ["build_templates", "build_workflows"]
