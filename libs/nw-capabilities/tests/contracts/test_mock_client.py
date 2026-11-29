"""A command-line client drives the whole surface knowing nothing about the app.

:func:`walk_application` is the check, not the assertions around it. It renders
an authoring session, resolves a catalog, applies a template, reads an
operation result, and consumes a run stream — using only
``nw_capabilities.contracts``. Its own source is asserted to contain no domain
vocabulary at all: if a client ever needs to special-case ``mesh`` or
``solver`` to be useful, the contract has failed and this test says so.
"""

from __future__ import annotations

import inspect
import subprocess
import sys
import textwrap
from collections.abc import Callable
from pathlib import Path
from typing import Any

from nw_capabilities.contracts import (
    AppManifest,
    AuthoringProfile,
    Catalog,
    CoreCapability,
    DomainVersions,
    OperationResult,
    RunEvent,
    RunSpec,
    SemanticVersion,
    Template,
    apply_patch,
    check_manifest_compatibility,
    check_widget_support,
    evaluate_condition,
    resolve_pointer,
    validate_run_event_order,
)

FixtureLoader = Callable[[str], Any]
MOCK = "contracts/mock_app"

# What this client itself implements. Nothing app-specific.
CLIENT_VERSIONS = DomainVersions(
    protocol=SemanticVersion(major=1, minor=0, patch=0),
    provider=SemanticVersion(major=1, minor=0, patch=0),
    document_schema=SemanticVersion(major=1, minor=0, patch=0),
    authoring_profile=SemanticVersion(major=2, minor=1, patch=0),
    run_event=SemanticVersion(major=1, minor=0, patch=0),
    widget=SemanticVersion(major=1, minor=0, patch=0),
)
CLIENT_WIDGETS = frozenset({"file-picker@1"})

# Vocabulary that must never appear in a generic client's source (F9).
DOMAIN_WORDS = ("mesh", "solver", "mockapp", "tifem", "tifft", "tipf", "studio")


def walk_application(
    manifest: AppManifest,
    profile: AuthoringProfile,
    catalogs: dict[str, Catalog],
    document: Any,
) -> list[str]:
    """Render one authoring session as text, driven entirely by the profile."""
    transcript = [f"app={manifest.app_id} schema={manifest.versions.document_schema}"]
    for view in profile.views:
        transcript.append(f"view {view.id}: {view.title}")
        for page in view.pages:
            if page.visible_when is not None and not evaluate_condition(
                page.visible_when, document
            ):
                continue
            transcript.append(f"  page {page.id}: {page.title}")
            for block in page.blocks:
                if block.visible_when is not None and not evaluate_condition(
                    block.visible_when, document
                ):
                    continue
                transcript.append(f"    block {block.id} [{block.exposure.value}]")
                for field in block.fields:
                    if field.visible_when is not None and not evaluate_condition(
                        field.visible_when, document
                    ):
                        continue
                    enabled = field.enabled_when is None or evaluate_condition(
                        field.enabled_when, document
                    )
                    widget = "generic"
                    if field.widget is not None:
                        supported = (
                            check_widget_support(
                                field.widget,
                                CLIENT_WIDGETS,
                                producer_version=manifest.versions.provider,
                            )
                            is None
                            and field.widget.id in CLIENT_WIDGETS
                        )
                        widget = field.widget.id if supported else "generic (fallback)"
                    value = resolve_pointer(document, field.pointer, default=None)
                    choices = ""
                    if field.catalog_id:
                        catalog = catalogs[field.catalog_id]
                        choices = " choices=" + ",".join(
                            str(entry.value) for entry in catalog.available_entries
                        )
                    transcript.append(
                        f"      {field.pointer} = {value!r} widget={widget} "
                        f"enabled={enabled}{choices}"
                    )
                for hint in block.completion:
                    transcript.append(f"      todo {hint.pointer}: {hint.message}")
            for action in page.actions:
                offered = not action.requires_capability or manifest.supports(
                    action.requires_capability
                )
                transcript.append(f"    action {action.action_id} offered={offered}")
    return transcript


def _load_application(load_fixture: FixtureLoader) -> tuple[Any, ...]:
    manifest = AppManifest.model_validate(load_fixture(f"{MOCK}/manifest.json"))
    profile = AuthoringProfile.model_validate(load_fixture(f"{MOCK}/authoring_profile.json"))
    catalogs = {
        catalog["id"]: Catalog.model_validate(catalog)
        for catalog in load_fixture(f"{MOCK}/catalogs.json")["catalogs"]
    }
    templates = {
        item["id"]: Template.model_validate(item)
        for item in load_fixture(f"{MOCK}/templates.json")["templates"]
    }
    return manifest, profile, catalogs, templates


def test_a_client_negotiates_versions_before_it_reads_anything(
    load_fixture: FixtureLoader,
) -> None:
    manifest, *_ = _load_application(load_fixture)
    errors = check_manifest_compatibility(
        manifest, CLIENT_VERSIONS, producer_version=manifest.versions.provider
    )
    # The client implements authoring-profile 2.1 while the app publishes 2.0,
    # and document-schema 1.0 against the app's 1.2: compatible minors on both
    # sides, so no synchronised release is needed (D-014).
    assert errors == ()


def test_a_client_renders_an_authoring_session_it_does_not_understand(
    load_fixture: FixtureLoader,
) -> None:
    manifest, profile, catalogs, templates = _load_application(load_fixture)
    document = templates["minimal-explicit"].body.document

    transcript = walk_application(manifest, profile, catalogs, document)
    text = "\n".join(transcript)
    assert "widget=generic (fallback)" not in text  # the one widget used is implemented
    assert "choices=mm,m" in text  # the catalog resolved
    assert "block iteration" not in text  # hidden while the condition is false

    # Applying the provider's own template patch changes what is shown.
    switched = apply_patch(document, templates["switch-to-implicit"].body.patch)
    after = "\n".join(walk_application(manifest, profile, catalogs, switched))
    assert "block iteration" in after
    assert "choices=cg,gmres" in after  # the unavailable entry is not offered
    assert "pardiso" not in after
    assert "enabled=True" in after


def test_a_client_reads_an_operation_result_without_knowing_the_domain(
    load_fixture: FixtureLoader,
) -> None:
    result = OperationResult.model_validate(load_fixture(f"{MOCK}/operations.json")["result"])
    assert result.inspection is not None
    lines = [
        f"{fact.label}: {fact.value}{' ' + fact.unit if fact.unit else ''}"
        for fact in result.inspection.facts
    ]
    assert len(lines) == 5
    table = result.inspection.tables[0]
    header = [column.label for column in table.columns]
    assert len(header) == len(table.rows[0])


def test_a_client_consumes_a_run_stream_and_survives_an_unknown_event(
    load_fixture: FixtureLoader,
) -> None:
    fixture = load_fixture(f"{MOCK}/run.json")
    spec = RunSpec.model_validate(fixture["run_spec"])
    events = [RunEvent.model_validate(item) for item in fixture["events"]]
    assert validate_run_event_order(events) == ()

    last_fraction = None
    seen_unknown = 0
    exit_code = None
    for event in events:
        if event.progress is not None:
            last_fraction = event.progress.fraction
        if not event.is_known_kind:
            seen_unknown += 1  # carried through, not fatal
        if event.is_terminal:
            exit_code = event.exit_code
    assert last_fraction == 0.5
    assert seen_unknown == 1
    assert exit_code == 0
    assert spec.artifacts  # the client knows what to collect without parsing argv


def test_the_client_source_carries_no_domain_vocabulary() -> None:
    """F9: a generic client must not branch on a specific application."""
    source = inspect.getsource(walk_application).lower()
    present = [word for word in DOMAIN_WORDS if word in source]
    assert present == [], present


def test_driving_the_protocol_never_imports_an_application(fixtures_root: Path) -> None:
    """Consuming the whole fixture corpus pulls in no app and no server stack.

    Run in a subprocess: asserting on this interpreter's ``sys.modules`` would
    measure whatever else the session imported first, which makes the check
    pass or fail on test ordering rather than on the import graph.
    """
    script = textwrap.dedent(
        """
        import json, sys
        from pathlib import Path

        from nw_capabilities.contracts import (
            AppManifest, AuthoringProfile, Catalog, OperationResult, RunEvent,
            RunSpec, SchemaBundle, Template, Workflow,
        )

        root = Path(sys.argv[1]) / "contracts" / "mock_app"
        load = lambda name: json.loads((root / name).read_text(encoding="utf-8"))

        AppManifest.model_validate(load("manifest.json"))
        SchemaBundle.model_validate(load("schema_bundle.json"))
        AuthoringProfile.model_validate(load("authoring_profile.json"))
        [Catalog.model_validate(c) for c in load("catalogs.json")["catalogs"]]
        templates = load("templates.json")
        [Template.model_validate(t) for t in templates["templates"]]
        [Workflow.model_validate(w) for w in templates["workflows"]]
        OperationResult.model_validate(load("operations.json")["result"])
        run = load("run.json")
        RunSpec.model_validate(run["run_spec"])
        [RunEvent.model_validate(e) for e in run["events"]]

        forbidden = ["tifem", "tifft", "tipf", "fastapi", "uvicorn", "taichi", "torch"]
        loaded = [name for name in forbidden if name in sys.modules]
        assert not loaded, loaded
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script, str(fixtures_root)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout


def test_the_core_capability_ids_the_client_relies_on_are_declared(
    load_fixture: FixtureLoader,
) -> None:
    manifest, *_ = _load_application(load_fixture)
    for capability in (
        CoreCapability.DOCUMENT_EVALUATE,
        CoreCapability.AUTHORING_PROFILE,
        CoreCapability.CATALOG_LIST,
        CoreCapability.OPERATION_INVOKE,
    ):
        assert manifest.supports(capability), capability
