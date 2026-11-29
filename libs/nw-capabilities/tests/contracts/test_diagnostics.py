"""Diagnostics point at the authored document; fixes are applicable patches."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from nw_capabilities.contracts import (
    Diagnostic,
    DiagnosticSource,
    JsonPatch,
    Severity,
    SourceSpan,
    SuggestedFix,
    apply_patch,
    has_blocking_diagnostics,
)


def _fix() -> SuggestedFix:
    return SuggestedFix(
        title="Raise the iteration cap to the supported minimum",
        patch=JsonPatch.model_validate(
            [
                {"op": "test", "path": "/solver/max_iterations", "value": 5},
                {"op": "replace", "path": "/solver/max_iterations", "value": 50},
            ]
        ),
    )


def test_a_suggested_fix_is_machine_applicable() -> None:
    document = {"solver": {"max_iterations": 5}}
    assert apply_patch(document, _fix().patch) == {"solver": {"max_iterations": 50}}


def test_a_suggested_fix_is_independently_reviewable() -> None:
    """Title plus an explicit patch — nothing opaque a reviewer has to run to read."""
    fix = _fix()
    wire = fix.model_dump(mode="json")
    assert wire["title"]
    assert wire["patch"] == [
        {"op": "test", "path": "/solver/max_iterations", "value": 5},
        {"op": "replace", "path": "/solver/max_iterations", "value": 50},
    ]


def test_a_fix_must_do_something_and_say_what() -> None:
    with pytest.raises(ValidationError):
        SuggestedFix(title="does nothing", patch=JsonPatch.model_validate([]))
    with pytest.raises(ValidationError):
        SuggestedFix(
            title="   ",
            patch=JsonPatch.model_validate([{"op": "remove", "path": "/a"}]),
        )


def test_diagnostic_pointers_are_json_pointers() -> None:
    with pytest.raises(ValidationError):
        Diagnostic(
            code="unsupported_option",
            severity=Severity.ERROR,
            message="not supported",
            source=DiagnosticSource.PROVIDER,
            pointer="solver.max_iterations",
        )
    with pytest.raises(ValidationError):
        Diagnostic(
            code="unsupported_option",
            severity=Severity.ERROR,
            message="not supported",
            source=DiagnosticSource.PROVIDER,
            normalized_pointer="solver.max_iterations",
        )


def test_a_normalized_finding_still_points_at_the_authored_document() -> None:
    diagnostic = Diagnostic(
        code="default_out_of_range",
        severity=Severity.WARNING,
        message="the resolved default is outside the supported range",
        source=DiagnosticSource.PROVIDER,
        pointer="/solver",
        normalized_pointer="/solver/rtol",
    )
    assert diagnostic.pointer == "/solver"
    assert diagnostic.normalized_pointer == "/solver/rtol"


def test_diagnostics_carry_a_code_and_a_message() -> None:
    for field in ("code", "message"):
        payload = {
            "code": "x",
            "severity": Severity.ERROR,
            "message": "y",
            "source": DiagnosticSource.SCHEMA,
            field: "  ",
        }
        with pytest.raises(ValidationError):
            Diagnostic(**payload)


def test_span_end_must_not_precede_its_start() -> None:
    SourceSpan(start_line=3, start_column=1, end_line=3, end_column=9)
    with pytest.raises(ValidationError):
        SourceSpan(start_line=3, start_column=9, end_line=3, end_column=1)


def test_blocking_is_error_severity_only() -> None:
    warning = Diagnostic(
        code="deprecated",
        severity=Severity.WARNING,
        message="deprecated key",
        source=DiagnosticSource.MIGRATION,
    )
    error = warning.model_copy(update={"severity": Severity.ERROR})
    assert not has_blocking_diagnostics((warning,))
    assert has_blocking_diagnostics((warning, error))
    assert error.is_blocking


def test_diagnostic_json_round_trip() -> None:
    diagnostic = Diagnostic(
        code="unsupported_option",
        severity=Severity.ERROR,
        message="AT1 phase-field is not supported by this build",
        source=DiagnosticSource.PROVIDER,
        pointer="/phase_field/xi",
        span=SourceSpan(start_line=12, start_column=3, end_line=12, end_column=8),
        fixes=(_fix(),),
        details={"supported": [1.0]},
    )
    restored = Diagnostic.model_validate(diagnostic.model_dump(mode="json"))
    assert restored == diagnostic
