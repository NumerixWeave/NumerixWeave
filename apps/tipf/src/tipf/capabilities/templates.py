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
from nw_capabilities.strict_yaml import about_case

from .demo_sources import demo_tree
from .documents import APP_ID, DOCUMENT_VERSION, SCHEMA_ID, evaluate_document
from .guided_setup import seed_groups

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


def _demo_paths(repository_root: Path) -> tuple[tuple[Path, str], ...]:
    tree = demo_tree(repository_root)
    return tuple(
        (path, tree.logical_path(path)) for path in sorted(tree.demos_dir.glob("*/config*.yaml"))
    )


def build_templates(*, repository_root: str | Path) -> tuple[Template, ...]:
    """Discover every schema-v2 demo and preserve runnable/scaffold classification."""
    root = Path(repository_root).expanduser().resolve()
    templates: list[Template] = []
    for path, relative_text in _demo_paths(root):
        authored = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(authored, dict) or str(authored.get("version")) != "2.0":
            continue
        relative = Path(relative_text)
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
            diagnostics = (f"The check of this case gave the status {status}.",)
        title = str(authored.get("name") or path.parent.name).replace("_", " ").title()
        templates.append(
            Template(
                id=_template_id(relative),
                title=title,
                description=about_case(path) or f"Demonstration case {relative.as_posix()}.",
                applies_to=_compatibility(),
                body=DocumentBody(document=authored),
                evidence=(
                    EvidenceRef(
                        kind=EvidenceKind.DEMO,
                        reference=relative.as_posix(),
                        note=f"Status of this case when checked: {status}.",
                    ),
                ),
                validation_status=status,
                diagnostics=diagnostics,
                runnable=status == "valid",
                source_path=relative.as_posix(),
                source_file=str(path),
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
            title="Interface between two phases or grains",
            description=(
                "One phase field with the Allen-Cahn model. The example is a small 3-D box with the "
                "field held at 0 and 1 on two opposite faces, where a flat interface relaxes to its "
                "steady shape."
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
            **seed_groups(seed.document if seed is not None else None),
        ),
    )


__all__ = ["build_templates", "build_workflows"]
