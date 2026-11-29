"""The mock-app fixture corpus validates, and the negative corpus is refused.

`fixtures/contracts/mock_app/` is a complete application described entirely in
protocol terms — manifest, schema bundle, authoring profile, catalogs,
templates, operations, and one run. It is the executable form of the C1-3
checkpoint "a mock app can describe authoring, one resource operation, and one
run without app-specific contract fields".
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from pydantic import ValidationError

import nw_capabilities.contracts as contracts
from nw_capabilities.contracts import (
    AppManifest,
    AuthoringProfile,
    Catalog,
    OperationRequest,
    OperationResult,
    OperationSpec,
    RunEvent,
    RunSpec,
    SchemaBundle,
    Template,
    Workflow,
    check_authoring_references,
    check_profile_matches_manifest,
    find_executable_payloads,
    validate_run_event_order,
)

FixtureLoader = Callable[[str], Any]
MOCK = "contracts/mock_app"


def test_the_manifest_describes_a_partly_degraded_application(
    load_fixture: FixtureLoader,
) -> None:
    manifest = AppManifest.model_validate(load_fixture(f"{MOCK}/manifest.json"))
    assert manifest.app_id == "mockapp"
    assert manifest.supports("document.evaluate")
    # Declared, unavailable, and honest about why.
    migrate = manifest.capability("document.migrate")
    assert migrate is not None
    assert not migrate.available
    assert migrate.unavailable_reason
    assert not manifest.supports("document.migrate")


def test_the_schema_bundle_is_self_contained(load_fixture: FixtureLoader) -> None:
    bundle = SchemaBundle.model_validate(load_fixture(f"{MOCK}/schema_bundle.json"))
    manifest = AppManifest.model_validate(load_fixture(f"{MOCK}/manifest.json"))
    assert bundle.ref.schema_id in manifest.schema_ids
    assert bundle.ref.version == manifest.versions.document_schema


def test_the_authoring_profile_agrees_with_the_manifest(load_fixture: FixtureLoader) -> None:
    manifest = AppManifest.model_validate(load_fixture(f"{MOCK}/manifest.json"))
    profile = AuthoringProfile.model_validate(load_fixture(f"{MOCK}/authoring_profile.json"))
    assert check_profile_matches_manifest(profile, manifest) == ()
    assert profile.profile_version == manifest.versions.authoring_profile


def test_every_authoring_reference_resolves(load_fixture: FixtureLoader) -> None:
    manifest = AppManifest.model_validate(load_fixture(f"{MOCK}/manifest.json"))
    profile = AuthoringProfile.model_validate(load_fixture(f"{MOCK}/authoring_profile.json"))
    catalogs = [
        Catalog.model_validate(item) for item in load_fixture(f"{MOCK}/catalogs.json")["catalogs"]
    ]
    specs = [
        OperationSpec.model_validate(item)
        for item in load_fixture(f"{MOCK}/operations.json")["specs"]
    ]
    # The widget vocabulary is the *client's*, so it is stated here rather than
    # harvested from the profile: passing `profile.widget_refs` back in would
    # make the widget half of this assertion unfalsifiable.
    client_widgets = {"file-picker@1"}
    assert {ref.id for ref in profile.widget_refs} <= client_widgets

    violations = check_authoring_references(
        profile,
        schema_ids=set(manifest.schema_ids),
        catalog_ids={catalog.id for catalog in catalogs},
        operation_ids={spec.id for spec in specs},
        widget_ids=client_widgets,
        capability_ids=set(manifest.capability_ids),
    )
    assert violations == ()

    # ... and the same call reports the widget when the client does not have it.
    unknown_widget = check_authoring_references(
        profile,
        schema_ids=set(manifest.schema_ids),
        catalog_ids={catalog.id for catalog in catalogs},
        operation_ids={spec.id for spec in specs},
        widget_ids=set(),
        capability_ids=set(manifest.capability_ids),
    )
    assert [v.kind for v in unknown_widget] == ["widget"]
    assert unknown_widget[0].missing_id == "file-picker@1"
    # Optional fallback, so the client degrades to the generic editor instead
    # of refusing the document.
    assert not unknown_widget[0].fatal


def test_the_catalogs_are_revisioned_and_honest(load_fixture: FixtureLoader) -> None:
    catalogs = [
        Catalog.model_validate(item) for item in load_fixture(f"{MOCK}/catalogs.json")["catalogs"]
    ]
    assert {catalog.id for catalog in catalogs} == {"solver-kinds", "length-units"}
    solvers = next(catalog for catalog in catalogs if catalog.id == "solver-kinds")
    assert solvers.revision
    unavailable = [entry for entry in solvers.entries if not entry.available]
    assert unavailable and all(entry.unavailable_reason for entry in unavailable)
    assert len(solvers.available_entries) == len(solvers.entries) - len(unavailable)


def test_the_templates_and_workflows_apply_to_this_manifest(load_fixture: FixtureLoader) -> None:
    manifest = AppManifest.model_validate(load_fixture(f"{MOCK}/manifest.json"))
    fixture = load_fixture(f"{MOCK}/templates.json")
    templates = [Template.model_validate(item) for item in fixture["templates"]]
    workflows = [Workflow.model_validate(item) for item in fixture["workflows"]]
    assert templates and all(template.applies_to.matches(manifest) for template in templates)
    assert workflows and all(workflow.applies_to.matches(manifest) for workflow in workflows)
    assert {template.body.kind for template in templates} == {"document", "patch"}


def test_the_operation_fixture_answers_with_facts_and_tables(
    load_fixture: FixtureLoader,
) -> None:
    fixture = load_fixture(f"{MOCK}/operations.json")
    specs = [OperationSpec.model_validate(item) for item in fixture["specs"]]
    request = OperationRequest.model_validate(fixture["request"])
    result = OperationResult.model_validate(fixture["result"])
    assert request.operation_id in {spec.id for spec in specs}
    assert result.ok
    assert result.inspection is not None
    assert result.inspection.tables[0].rows
    units = {fact.unit for fact in result.inspection.facts if fact.unit}
    assert units == {"mm"}

    # One referenced resource has a kind this contract version does not name.
    # It validates and is carried through, exactly like the unknown run event.
    unknown = [
        ref
        for ref in result.inspection.references
        if ref.handle is not None and not ref.handle.is_known_kind
    ]
    assert len(unknown) == 1
    assert unknown[0].handle is not None
    assert unknown[0].handle.kind == "point_cloud"
    assert unknown[0].title


def test_the_run_fixture_is_structured_and_ordered(load_fixture: FixtureLoader) -> None:
    fixture = load_fixture(f"{MOCK}/run.json")
    spec = RunSpec.model_validate(fixture["run_spec"])
    events = [RunEvent.model_validate(item) for item in fixture["events"]]
    assert spec.argv[0] == "python"
    assert {entry.action.value for entry in spec.staging} == {"mkdir", "write", "copy"}
    assert validate_run_event_order(events) == ()
    # One event kind this contract version does not know, carried through intact.
    unknown = [event for event in events if not event.is_known_kind]
    assert len(unknown) == 1
    assert unknown[0].details


def test_no_mock_app_fixture_carries_an_executable_payload(
    load_fixture: FixtureLoader,
) -> None:
    for name in (
        "manifest.json",
        "schema_bundle.json",
        "authoring_profile.json",
        "catalogs.json",
        "templates.json",
        "operations.json",
        "run.json",
    ):
        assert find_executable_payloads(load_fixture(f"{MOCK}/{name}")) == (), name


def test_every_rejected_payload_is_refused_for_the_stated_reason(
    load_fixture: FixtureLoader,
) -> None:
    fixture = load_fixture("contracts/invalid/rejected_payloads.json")
    assert len(fixture["cases"]) >= 25
    for case in fixture["cases"]:
        model = getattr(contracts, case["model"])
        with pytest.raises(ValidationError) as raised:
            model.model_validate(case["payload"])
        assert case["message"] in str(raised.value), case["name"]
