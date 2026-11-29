"""Error-envelope taxonomy: fail-closed majors, per-app degradation, install."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from nw_capabilities.contracts import (
    ErrorCode,
    ErrorEnvelope,
    SemanticVersion,
    VersionDomain,
    fails_before_document_mutation,
    fails_before_run,
    incompatible_major_code,
    is_install_error,
    is_per_app_degradation,
)


def test_incompatible_major_codes_fail_before_document_mutation() -> None:
    for code in (
        ErrorCode.INCOMPATIBLE_PROTOCOL_MAJOR,
        ErrorCode.INCOMPATIBLE_WIDGET_MAJOR,
        ErrorCode.INCOMPATIBLE_PROVIDER_MAJOR,
    ):
        assert fails_before_document_mutation(code)
        assert not is_per_app_degradation(code)
        assert not is_install_error(code)


def test_provider_degraded_is_per_app_only() -> None:
    assert is_per_app_degradation(ErrorCode.PROVIDER_DEGRADED)
    assert not fails_before_document_mutation(ErrorCode.PROVIDER_DEGRADED)
    envelope = ErrorEnvelope(
        code=ErrorCode.PROVIDER_DEGRADED,
        message="tifem provider crashed during load",
        details={"app_id": "tifem", "distribution": "nw-tifem"},
        producer_version=SemanticVersion(major=0, minor=1, patch=0),
    )
    assert envelope.details["app_id"] == "tifem"


def test_duplicate_provider_id_is_install_error() -> None:
    assert is_install_error(ErrorCode.DUPLICATE_PROVIDER_ID)
    assert not is_per_app_degradation(ErrorCode.DUPLICATE_PROVIDER_ID)
    envelope = ErrorEnvelope(
        code=ErrorCode.DUPLICATE_PROVIDER_ID,
        message="duplicate provider id",
        details={"provider_id": "tifem", "distributions": ["nw-tifem", "nw-tifem-fork"]},
        producer_version=SemanticVersion(major=0, minor=1, patch=0),
    )
    assert envelope.details["distributions"] == ["nw-tifem", "nw-tifem-fork"]


def test_unknown_error_code_is_accepted_as_string() -> None:
    envelope = ErrorEnvelope(
        code="new_minor_code",
        message="forward-compatible code from a newer producer",
        producer_version=SemanticVersion(major=1, minor=1, patch=0),
    )
    assert envelope.code == "new_minor_code"


def test_pointer_rejects_dotted_paths() -> None:
    with pytest.raises(ValidationError):
        ErrorEnvelope(
            code=ErrorCode.PROVIDER_DEGRADED,
            message="bad pointer",
            pointer="spec.mesh.path",
            producer_version=SemanticVersion(major=1, minor=0, patch=0),
        )


def test_the_document_gate_covers_every_major_that_makes_opening_unsafe() -> None:
    """A client asks this before parsing, evaluating, rendering, or patching.

    Document-schema and authoring-profile majors are in the set because both
    make *editing* unsafe: the first needs a migration before the document can
    be opened at all, and the second means wrong pages, wrong widgets, and
    patches aimed at the wrong pointers.
    """
    for code in (
        ErrorCode.INCOMPATIBLE_PROTOCOL_MAJOR,
        ErrorCode.INCOMPATIBLE_WIDGET_MAJOR,
        ErrorCode.INCOMPATIBLE_PROVIDER_MAJOR,
        ErrorCode.INCOMPATIBLE_DOCUMENT_SCHEMA_MAJOR,
        ErrorCode.INCOMPATIBLE_AUTHORING_PROFILE_MAJOR,
    ):
        assert fails_before_document_mutation(code), code


def test_a_run_event_major_blocks_a_run_and_not_a_document() -> None:
    """The two gates differ, which is why they are two functions."""
    assert fails_before_run(ErrorCode.INCOMPATIBLE_RUN_EVENT_MAJOR)
    assert not fails_before_document_mutation(ErrorCode.INCOMPATIBLE_RUN_EVENT_MAJOR)

    # A widget major stops the document being opened but does not, on its own,
    # stop a run: the run stream carries no widgets.
    assert fails_before_document_mutation(ErrorCode.INCOMPATIBLE_WIDGET_MAJOR)
    assert not fails_before_run(ErrorCode.INCOMPATIBLE_WIDGET_MAJOR)


def test_the_run_gate_still_closes_on_the_majors_that_block_everything() -> None:
    for code in (
        ErrorCode.INCOMPATIBLE_PROTOCOL_MAJOR,
        ErrorCode.INCOMPATIBLE_PROVIDER_MAJOR,
    ):
        assert fails_before_run(code), code


def test_neither_gate_closes_on_a_recoverable_condition() -> None:
    for code in (
        ErrorCode.PROVIDER_DEGRADED,
        ErrorCode.DUPLICATE_PROVIDER_ID,
        ErrorCode.CAPABILITY_UNAVAILABLE,
        ErrorCode.RUN_FAILED,
        "some_code_a_newer_producer_invented",
    ):
        assert not fails_before_document_mutation(code), code
        assert not fails_before_run(code), code


def test_every_domain_has_a_code_and_every_code_has_a_gate() -> None:
    """No version domain may fall through both gates unnoticed."""
    ungated = []
    for domain in VersionDomain:
        code = incompatible_major_code(domain)
        if not (fails_before_document_mutation(code) or fails_before_run(code)):
            ungated.append(domain.value)
    assert ungated == []
