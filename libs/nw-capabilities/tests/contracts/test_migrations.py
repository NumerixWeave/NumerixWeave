"""Migration must state exact versions, declare identity changes, and announce loss."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from pydantic import ValidationError

from nw_capabilities.contracts import (
    Diagnostic,
    DiagnosticSource,
    DocumentEnvelope,
    ErrorCode,
    JsonPatch,
    MigrationOutcome,
    MigrationResult,
    SemanticVersion,
    Severity,
    fails_before_document_mutation,
    fails_before_run,
    refuse_incompatible_major,
)

FixtureLoader = Callable[[str], Any]

SCHEMA_ID = "https://numerixweave.invalid/schemas/mockapp/case"
V1_0 = SemanticVersion(major=1, minor=0, patch=0)
V1_1 = SemanticVersion(major=1, minor=1, patch=0)
V2_0 = SemanticVersion(major=2, minor=0, patch=0)


def _document(version: SemanticVersion, app_id: str = "mockapp") -> DocumentEnvelope:
    return DocumentEnvelope(
        app_id=app_id,
        schema_id=SCHEMA_ID,
        schema_version=version,
        authored={"solver": {"max_iterations": 100}},
    )


def test_negative_fixture_payloads_are_all_refused(load_fixture: FixtureLoader) -> None:
    fixture = load_fixture("documents/migrations/negative_cases.json")
    assert len(fixture["cases"]) >= 7
    for case in fixture["cases"]:
        with pytest.raises(ValidationError):
            MigrationResult.model_validate(case["payload"])


def test_a_completed_migration_carries_the_new_document() -> None:
    result = MigrationResult(
        outcome=MigrationOutcome.MIGRATED,
        from_app_id="mockapp",
        to_app_id="mockapp",
        from_version=V1_0,
        to_version=V1_1,
        document=_document(V1_1),
        patch=JsonPatch.model_validate([{"op": "add", "path": "/solver/rtol", "value": 1e-10}]),
    )
    assert result.changed
    assert result.document is not None
    assert result.document.schema_version == V1_1


def test_an_unchanged_migration_touches_nothing() -> None:
    result = MigrationResult(
        outcome=MigrationOutcome.UNCHANGED,
        from_app_id="mockapp",
        to_app_id="mockapp",
        from_version=V1_1,
        to_version=V1_1,
        document=_document(V1_1),
    )
    assert not result.changed
    with pytest.raises(ValidationError, match="must not carry patch operations"):
        MigrationResult(
            outcome=MigrationOutcome.UNCHANGED,
            from_app_id="mockapp",
            to_app_id="mockapp",
            from_version=V1_1,
            to_version=V1_1,
            patch=JsonPatch.model_validate([{"op": "remove", "path": "/solver"}]),
        )


def test_app_identity_changes_are_never_silent() -> None:
    payload = {
        "outcome": MigrationOutcome.MIGRATED,
        "from_app_id": "mockapp",
        "to_app_id": "renamedapp",
        "from_version": V1_0,
        "to_version": V1_1,
        "document": _document(V1_1, app_id="renamedapp"),
    }
    with pytest.raises(ValidationError, match="silently change app identity"):
        MigrationResult(**payload)
    declared = MigrationResult(
        **payload, identity_change_reason="mockapp was renamed to renamedapp in 1.1"
    )
    assert declared.to_app_id == "renamedapp"


def test_a_lossy_migration_announces_the_loss() -> None:
    payload = {
        "outcome": MigrationOutcome.MIGRATED,
        "from_app_id": "mockapp",
        "to_app_id": "mockapp",
        "from_version": V1_0,
        "to_version": V1_1,
        "document": _document(V1_1),
        "lossless": False,
    }
    with pytest.raises(ValidationError, match="at least one warning"):
        MigrationResult(**payload)
    MigrationResult(
        **payload,
        warnings=(
            Diagnostic(
                code="dropped_key",
                severity=Severity.WARNING,
                message="legacy key /solver/legacy_flag has no equivalent in 1.1",
                source=DiagnosticSource.MIGRATION,
                pointer="/solver/legacy_flag",
            ),
        ),
    )


def test_an_incompatible_major_is_refused_without_a_document() -> None:
    result = refuse_incompatible_major(
        app_id="mockapp",
        from_version=V1_0,
        to_version=V2_0,
        producer_version=SemanticVersion(major=0, minor=1, patch=0),
    )
    assert result.outcome is MigrationOutcome.UNSUPPORTED
    assert result.document is None
    assert result.error is not None
    assert result.error.code == ErrorCode.INCOMPATIBLE_DOCUMENT_SCHEMA_MAJOR
    assert result.error.recovery_hints[0].action == "install-compatible-provider"
    # The refusal returns no document, and the code says the same thing to a
    # client that asks the gate directly: a document-schema major mismatch must
    # stop the document being opened, because migrating it is the only way in.
    assert fails_before_document_mutation(result.error.code)
    # It is not a *run* gate — that is a separate question with a separate
    # answer (a run-event major would block a run and not this).
    assert not fails_before_run(result.error.code)


def test_the_refusal_helper_rejects_a_compatible_pair() -> None:
    with pytest.raises(ValueError, match="share a major"):
        refuse_incompatible_major(
            app_id="mockapp",
            from_version=V1_0,
            to_version=V1_1,
            producer_version=V1_0,
        )


def test_migration_json_round_trip() -> None:
    result = refuse_incompatible_major(
        app_id="mockapp",
        from_version=V1_0,
        to_version=V2_0,
        producer_version=V1_0,
    )
    assert MigrationResult.model_validate(result.model_dump(mode="json")) == result
