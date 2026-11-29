"""Document lifecycle: authored vs normalized, recognition, evaluation, render."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
from pydantic import ValidationError

from nw_capabilities.contracts import (
    Diagnostic,
    DiagnosticSource,
    DocumentEnvelope,
    DocumentRole,
    EvaluationResult,
    ParseResult,
    RecognitionCandidate,
    RecognitionConfidence,
    RecognitionResult,
    RenderProfile,
    RenderResult,
    SemanticVersion,
    Severity,
    SourceFormat,
    SupportState,
    UiStateRef,
    pointer_exists,
)

FixtureLoader = Callable[[str], Any]


def _envelope(load_fixture: FixtureLoader) -> DocumentEnvelope:
    return DocumentEnvelope.model_validate(
        load_fixture("documents/envelopes/authored_vs_normalized.json")["envelope"]
    )


def _error(pointer: str = "/solver") -> Diagnostic:
    return Diagnostic(
        code="invalid_value",
        severity=Severity.ERROR,
        message="value out of range",
        source=DiagnosticSource.SCHEMA,
        pointer=pointer,
    )


def test_authored_and_normalized_are_separately_addressable(
    load_fixture: FixtureLoader,
) -> None:
    fixture = load_fixture("documents/envelopes/authored_vs_normalized.json")
    envelope = _envelope(load_fixture)
    for pointer in fixture["authored_only_pointers"]:
        assert envelope.resolve(pointer) == envelope.resolve(pointer, DocumentRole.AUTHORED)
        assert pointer_exists(envelope.authored, pointer)
    for pointer in fixture["normalized_only_pointers"]:
        # Present in the provider's normalization, absent from what the user typed.
        assert pointer_exists(envelope.normalized, pointer)
        assert not pointer_exists(envelope.authored, pointer)
        envelope.resolve(pointer, DocumentRole.NORMALIZED)


def test_the_authored_document_is_the_default_role(load_fixture: FixtureLoader) -> None:
    envelope = _envelope(load_fixture)
    assert envelope.document_for() is envelope.authored
    assert envelope.document_for(DocumentRole.NORMALIZED) is envelope.normalized


def test_normalization_must_name_the_provider_revision() -> None:
    base = {
        "app_id": "mockapp",
        "schema_id": "https://numerixweave.invalid/schemas/mockapp/case",
        "schema_version": {"major": 1, "minor": 0, "patch": 0},
        "authored": {"a": 1},
    }
    DocumentEnvelope.model_validate(base)
    with pytest.raises(ValidationError, match="provider_revision"):
        DocumentEnvelope.model_validate({**base, "normalized": {"a": 1}})
    DocumentEnvelope.model_validate(
        {**base, "normalized": {"a": 1}, "provider_revision": "mockapp 0.1.0"}
    )


def test_an_envelope_without_a_normalization_says_so() -> None:
    envelope = DocumentEnvelope(
        app_id="mockapp",
        schema_id="https://numerixweave.invalid/schemas/mockapp/case",
        schema_version=SemanticVersion(major=1, minor=0, patch=0),
        authored={},
    )
    assert not envelope.has_normalized
    with pytest.raises(ValueError, match="no normalized document"):
        envelope.document_for(DocumentRole.NORMALIZED)


def test_envelope_json_round_trip(load_fixture: FixtureLoader) -> None:
    envelope = _envelope(load_fixture)
    assert DocumentEnvelope.model_validate(envelope.model_dump(mode="json")) == envelope
    assert envelope.source is not None
    assert envelope.source.format is SourceFormat.YAML


def _candidate(app: str, score: float, provider: str = "") -> RecognitionCandidate:
    return RecognitionCandidate(
        app_id=app,
        provider_id=provider or f"{app}-provider",
        score=score,
        confidence=RecognitionConfidence.HIGH,
        reasons=("top-level 'mesh' key", "schema id matched"),
    )


def test_recognition_must_explain_itself() -> None:
    with pytest.raises(ValidationError):
        RecognitionCandidate(
            app_id="mockapp",
            provider_id="mockapp-provider",
            score=1.0,
            confidence=RecognitionConfidence.HIGH,
            reasons=(),
        )


def test_recognition_candidates_are_ranked() -> None:
    with pytest.raises(ValidationError, match="descending score"):
        RecognitionResult(candidates=(_candidate("a", 0.2), _candidate("b", 0.9)))
    with pytest.raises(ValidationError, match="once"):
        RecognitionResult(candidates=(_candidate("a", 0.9, "same"), _candidate("b", 0.2, "same")))


def test_a_close_second_candidate_is_ambiguous() -> None:
    clear = RecognitionResult(candidates=(_candidate("a", 0.9), _candidate("b", 0.2)))
    assert not clear.is_ambiguous
    assert clear.best is not None and clear.best.app_id == "a"
    close = RecognitionResult(candidates=(_candidate("a", 0.55), _candidate("b", 0.5)))
    assert close.is_ambiguous
    assert close.margin == pytest.approx(0.05)
    only = RecognitionResult(candidates=(_candidate("a", 0.4),))
    assert not only.is_ambiguous
    assert only.margin == 1.0
    nothing = RecognitionResult()
    assert not nothing.is_recognized
    assert nothing.best is None


def test_parse_results_cannot_lie_about_their_outcome() -> None:
    with pytest.raises(ValidationError, match="must carry a document"):
        ParseResult(ok=True)
    with pytest.raises(ValidationError, match="error diagnostic"):
        ParseResult(ok=False)
    ParseResult(ok=False, diagnostics=(_error(),))


def test_an_unsupported_option_needs_a_user_facing_reason() -> None:
    UiStateRef(pointer="/phase_field/xi", state=SupportState.SUPPORTED)
    for state in (SupportState.EXPERIMENTAL, SupportState.UNAVAILABLE, SupportState.UNSUPPORTED):
        with pytest.raises(ValidationError, match="user-facing reason"):
            UiStateRef(pointer="/phase_field/xi", state=state)
        UiStateRef(pointer="/phase_field/xi", state=state, reason="AT1 pending issue #264")


def test_structural_validity_and_runtime_support_are_independent(
    load_fixture: FixtureLoader,
) -> None:
    """D-007: a schema-valid document may still contain an unsupported option."""
    evaluation = EvaluationResult(
        valid=True,
        document=_envelope(load_fixture),
        ui_state=(
            UiStateRef(pointer="/mesh/path", state=SupportState.SUPPORTED),
            UiStateRef(
                pointer="/solver/max_iterations",
                state=SupportState.UNAVAILABLE,
                reason="this build was compiled without the iterative solver extra",
                enabled=False,
            ),
        ),
    )
    assert evaluation.valid
    assert evaluation.unsupported_pointers == ("/solver/max_iterations",)


def test_an_invalid_document_must_say_why(load_fixture: FixtureLoader) -> None:
    envelope = _envelope(load_fixture)
    with pytest.raises(ValidationError, match="error diagnostic"):
        EvaluationResult(valid=False, document=envelope)
    evaluation = EvaluationResult(valid=False, document=envelope, diagnostics=(_error(),))
    assert evaluation.blocking_diagnostics == (_error(),)
    assert evaluation.diagnostics_at("/solver") == (_error(),)
    assert evaluation.diagnostics_at("/mesh") == ()


def test_a_render_names_its_profile_and_provider() -> None:
    render = RenderResult(
        profile=RenderProfile.CANONICAL,
        provider_revision="mockapp-provider 0.1.0+abc1234",
        format=SourceFormat.YAML,
        text="mesh:\n  path: beam.msh\n",
    )
    assert render.profile is RenderProfile.CANONICAL
    with pytest.raises(ValidationError, match="provider revision"):
        RenderResult(
            profile=RenderProfile.MINIMAL,
            provider_revision="  ",
            format=SourceFormat.YAML,
            text="",
        )


def test_a_lossy_render_must_warn() -> None:
    kwargs = {
        "profile": RenderProfile.MINIMAL,
        "provider_revision": "mockapp-provider 0.1.0",
        "format": SourceFormat.YAML,
        "text": "mesh: {}\n",
        "lossless": False,
    }
    with pytest.raises(ValidationError, match="at least one warning"):
        RenderResult(**kwargs)
    RenderResult(
        **kwargs,
        warnings=(
            Diagnostic(
                code="comments_dropped",
                severity=Severity.WARNING,
                message="YAML comments are not preserved by the minimal profile",
                source=DiagnosticSource.PROVIDER,
            ),
        ),
    )
