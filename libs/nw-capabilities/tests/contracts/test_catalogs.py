"""Catalogs, templates, and workflows: revisioned, attributable, applicable."""

from __future__ import annotations

from collections.abc import Callable

import pytest
from pydantic import ValidationError

from nw_capabilities.contracts import (
    AppManifest,
    Catalog,
    CatalogEntry,
    CompatibilityPredicate,
    CompatibilityRange,
    DocumentBody,
    EvidenceKind,
    EvidenceRef,
    PatchBody,
    SemanticVersion,
    Template,
    VersionDomain,
    Workflow,
    WorkflowStep,
    apply_patch,
)

ManifestFactory = Callable[..., AppManifest]

V1 = SemanticVersion(major=1, minor=0, patch=0)
V2 = SemanticVersion(major=2, minor=0, patch=0)


def _catalog(**overrides: object) -> Catalog:
    payload: dict[str, object] = {
        "id": "solver-kinds",
        "title": "Linear solvers",
        "revision": "2026-08-17.1",
        "entries": (
            CatalogEntry(value="cg", label="Conjugate gradient"),
            CatalogEntry(value="gmres", label="GMRES"),
        ),
    }
    payload.update(overrides)
    return Catalog(**payload)


def test_a_catalog_is_revisioned_so_a_client_can_cache() -> None:
    catalog = _catalog()
    assert catalog.revision
    with pytest.raises(ValidationError, match="revision"):
        _catalog(revision="  ")


def test_an_unavailable_entry_says_why_it_is_greyed_out() -> None:
    with pytest.raises(ValidationError, match="needs a reason"):
        _catalog(entries=(CatalogEntry(value="pardiso", label="PARDISO", available=False),))
    catalog = _catalog(
        entries=(
            CatalogEntry(value="cg", label="Conjugate gradient"),
            CatalogEntry(
                value="pardiso",
                label="PARDISO",
                available=False,
                unavailable_reason="the direct-solver extra is not installed",
            ),
        )
    )
    assert [entry.value for entry in catalog.available_entries] == ["cg"]


def test_catalog_values_are_distinct_even_when_they_are_objects() -> None:
    with pytest.raises(ValidationError, match="same value twice"):
        _catalog(
            entries=(
                CatalogEntry(value={"kind": "cg", "restart": 30}, label="One"),
                CatalogEntry(value={"restart": 30, "kind": "cg"}, label="Two"),
            )
        )


def test_entries_can_cite_where_they_have_been_run() -> None:
    entry = CatalogEntry(
        value="cg",
        label="Conjugate gradient",
        evidence=(
            EvidenceRef(kind=EvidenceKind.DEMO, reference="examples/mockapp/demos/01_cg"),
            EvidenceRef(kind=EvidenceKind.TEST, reference="tests/unit/test_cg.py"),
        ),
    )
    assert len(entry.evidence) == 2
    with pytest.raises(ValidationError, match="point at something"):
        EvidenceRef(kind=EvidenceKind.DEMO, reference="  ")


def test_a_predicate_decides_applicability_from_the_manifest(
    mock_manifest: ManifestFactory,
) -> None:
    manifest = mock_manifest()
    assert CompatibilityPredicate().matches(manifest)
    assert CompatibilityPredicate(app_id="mockapp").matches(manifest)
    assert not CompatibilityPredicate(app_id="otherapp").matches(manifest)
    assert CompatibilityPredicate(
        schema_version=CompatibilityRange(
            domain=VersionDomain.DOCUMENT_SCHEMA, min_inclusive=V1, max_exclusive=V2
        )
    ).matches(manifest)
    assert not CompatibilityPredicate(
        schema_version=CompatibilityRange(domain=VersionDomain.DOCUMENT_SCHEMA, min_inclusive=V2)
    ).matches(manifest)
    assert CompatibilityPredicate(required_capabilities=("document.evaluate",)).matches(manifest)
    # Declared but unavailable does not count as support.
    assert not CompatibilityPredicate(required_capabilities=("run.execute",)).matches(manifest)


def test_a_template_seeds_either_a_document_or_a_patch() -> None:
    whole = Template(
        id="minimal",
        title="Minimal case",
        applies_to=CompatibilityPredicate(app_id="mockapp"),
        body=DocumentBody(document={"mode": "explicit"}),
        validation_status="valid",
        runnable=True,
        diagnostics=(),
    )
    assert whole.body.kind == "document"

    incremental = Template.model_validate(
        {
            "id": "to-implicit",
            "title": "Switch to implicit",
            "applies_to": {"app_id": "mockapp"},
            "body": {
                "kind": "patch",
                "patch": [{"op": "replace", "path": "/mode", "value": "implicit"}],
            },
            "validation_status": "valid",
            "runnable": True,
            "diagnostics": [],
        }
    )
    assert incremental.body.kind == "patch"
    assert apply_patch({"mode": "explicit"}, incremental.body.patch) == {"mode": "implicit"}


def test_a_non_runnable_template_explains_its_shared_status() -> None:
    with pytest.raises(ValidationError, match="needs a diagnostic"):
        Template(
            id="hidden",
            title="Hidden",
            applies_to=CompatibilityPredicate(app_id="mockapp"),
            body=DocumentBody(document={}),
            validation_status="scaffolded",
            runnable=False,
            diagnostics=(),
        )
    with pytest.raises(ValidationError, match="cannot be runnable"):
        Template(
            id="broken",
            title="Broken",
            applies_to=CompatibilityPredicate(app_id="mockapp"),
            body=DocumentBody(document={}),
            validation_status="broken",
            runnable=True,
            diagnostics=("Document evaluation failed.",),
        )


def test_a_patch_body_must_change_something() -> None:
    with pytest.raises(ValidationError, match="at least one operation"):
        PatchBody(patch=[])


def test_a_workflow_step_points_at_existing_surface() -> None:
    with pytest.raises(ValidationError, match="must reference a view, an operation, or an action"):
        WorkflowStep(id="orphan", title="Orphan")
    step = WorkflowStep(id="pick", title="Pick a mesh", view_id="setup")
    workflow = Workflow(id="first-run", title="First run", steps=(step,))
    assert workflow.steps[0].view_id == "setup"
    with pytest.raises(ValidationError, match="no steps"):
        Workflow(id="empty", title="Empty", steps=())
    with pytest.raises(ValidationError, match="repeats a step id"):
        Workflow(id="dupes", title="Dupes", steps=(step, step))
