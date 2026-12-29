"""B1-4 document orchestration and provider-boundary tests."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest

from nw_capabilities.contracts import (
    DocumentSource,
    RenderProfile,
    SemanticVersion,
    SourceFormat,
)
from nw_capabilities.registry import ProviderUnavailableError
from nw_capabilities.services import ServiceBoundaryError, ServicePolicy
from nw_capabilities.services.documents import DocumentService


def _registry(registry_for: Any, target: str = "mock_registration") -> Any:
    app_id = {"mock_registration": "mockapp"}.get(target, target.removesuffix("_registration"))
    return registry_for((app_id, f"service_provider_targets:{target}"))


def test_mock_provider_document_lifecycle_round_trips_without_semantic_drift(
    registry_for: Any,
) -> None:
    service = DocumentService(_registry(registry_for))
    content = b'{"mode":"demo"}'
    source = DocumentSource(format=SourceFormat.JSON, path="case.json")

    recognition = service.recognize(content, source)
    parsed = service.parse("mockapp", content, source)
    normalized = service.normalize("mockapp", parsed.document)
    evaluated = service.evaluate("mockapp", normalized)
    rendered = service.render(
        "mockapp",
        evaluated.document,
        RenderProfile.CANONICAL,
        SourceFormat.JSON,
        use_normalized=True,
    )
    reparsed = service.parse("mockapp", rendered.text.encode(), source)

    assert recognition.best is not None
    assert recognition.best.app_id == "mockapp"
    assert recognition.is_ambiguous is False
    assert parsed.document is not None
    assert normalized.authored == parsed.document.authored
    assert normalized.normalized == {"mode": "demo"}
    assert evaluated.document.authored == parsed.document.authored
    assert evaluated.document.normalized == normalized.normalized
    assert reparsed.document is not None
    assert reparsed.document.authored == normalized.normalized


def test_recognition_sorts_candidates_and_exposes_explicit_ambiguity(
    registry_for: Any,
) -> None:
    registry = registry_for(
        ("second", "service_provider_targets:second_registration"),
        ("first", "service_provider_targets:first_registration"),
    )

    result = DocumentService(registry).recognize(b"{}")

    assert [candidate.app_id for candidate in result.candidates] == ["first", "second"]
    assert result.ambiguity_threshold == pytest.approx(0.15)
    assert result.margin == pytest.approx(0.08)
    assert result.is_ambiguous is True


@pytest.mark.parametrize(
    ("target", "operation", "expected_code"),
    [
        ("invalid_recognition_registration", "recognize", "provider_output_invalid"),
        ("invalid_parse_registration", "parse", "provider_output_invalid"),
        ("rewriting_evaluate_registration", "evaluate", "authored_document_replaced"),
    ],
)
def test_invalid_provider_document_outputs_are_contained(
    registry_for: Any,
    target: str,
    operation: str,
    expected_code: str,
) -> None:
    app_id = target.removesuffix("_registration").replace("_evaluate", "")
    app_id = {
        "invalid_recognition": "invalid-recognition",
        "invalid_parse": "invalid-parse",
        "rewriting": "rewriting",
    }.get(app_id, app_id)
    registry = registry_for((app_id, f"service_provider_targets:{target}"))
    service = DocumentService(registry)
    source = DocumentSource(format=SourceFormat.JSON, path="case.json")

    with pytest.raises(ServiceBoundaryError) as raised:
        if operation == "recognize":
            service.recognize(b"{}")
        elif operation == "parse":
            service.parse(app_id, b"{}", source)
        else:
            document = (
                DocumentService(_registry(registry_for))
                .parse("mockapp", b'{"mode":"demo"}', source)
                .document
            )
            service.evaluate(app_id, document.model_copy(update={"app_id": app_id}))

    assert raised.value.error.code == expected_code


def test_invalid_json_schema_bundle_is_rejected_at_registry_boundary(registry_for: Any) -> None:
    registry = registry_for(
        ("invalid-schema", "service_provider_targets:invalid_schema_registration")
    )

    with pytest.raises(ProviderUnavailableError) as raised:
        registry.schemas("invalid-schema")

    assert raised.value.error.code == "provider_degraded"
    assert raised.value.error.details["stage"] == "metadata-schemas"


def test_document_policy_rejects_large_traversing_and_outside_paths(
    registry_for: Any, tmp_path: Path
) -> None:
    service = DocumentService(
        _registry(registry_for),
        policy=ServicePolicy(max_request_bytes=8, allowed_roots=(tmp_path,)),
    )

    with pytest.raises(ServiceBoundaryError) as large:
        service.recognize(b"012345678")
    with pytest.raises(ServiceBoundaryError) as traversal:
        service.parse(
            "mockapp",
            b"{}",
            DocumentSource(format=SourceFormat.JSON, path="../escape.json"),
        )
    with pytest.raises(ServiceBoundaryError) as outside:
        service.parse(
            "mockapp",
            b"{}",
            DocumentSource(format=SourceFormat.JSON, path="/outside/escape.json"),
        )

    assert large.value.error.code == "request_too_large"
    assert traversal.value.error.code == "path_outside_allowed_root"
    assert outside.value.error.code == "path_outside_allowed_root"


def test_provider_timeout_returns_stable_error_without_waiting_for_completion(
    registry_for: Any,
    start_worker: Any,
) -> None:
    service = DocumentService(
        _registry(registry_for, "slow_registration"),
        policy=ServicePolicy(provider_timeout_seconds=0.01),
    )
    start_worker(service.registry, "slow")

    started = time.monotonic()
    with pytest.raises(ServiceBoundaryError) as raised:
        service.recognize(b"{}")
    elapsed = time.monotonic() - started

    assert raised.value.error.code == "provider_timeout"
    assert elapsed < 0.08


def test_timed_out_provider_cannot_perform_delayed_side_effect(
    registry_for: Any,
    start_worker: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    marker = tmp_path / "escaped.txt"
    monkeypatch.setenv("NW_CAPABILITIES_RUNTIME_SIDE_EFFECT", str(marker))
    service = DocumentService(
        registry_for(
            (
                "delayed-side-effect",
                "service_provider_targets:delayed_side_effect_registration",
            )
        ),
        policy=ServicePolicy(provider_timeout_seconds=0.02),
    )
    start_worker(service.registry, "delayed-side-effect")

    started = time.monotonic()
    with pytest.raises(ServiceBoundaryError) as raised:
        service.recognize(b"{}")
    elapsed = time.monotonic() - started
    time.sleep(0.2)

    assert raised.value.error.code == "provider_timeout"
    assert elapsed < 0.1
    assert not marker.exists()


def test_contained_provider_exception_preserves_runtime_error_envelope(
    registry_for: Any,
) -> None:
    service = DocumentService(
        registry_for(
            (
                "crashing-runtime",
                "service_provider_targets:crashing_runtime_registration",
            )
        )
    )

    with pytest.raises(ServiceBoundaryError) as raised:
        service.recognize(b"{}")

    assert raised.value.status_code == 503
    assert raised.value.error.code == "provider_degraded"
    assert raised.value.error.details["stage"] == "runtime-recognize"
    assert raised.value.error.details["exception_type"] == "ValueError"
    assert "runtime exploded" in raised.value.error.message


def test_migration_target_and_render_selection_are_explicit(registry_for: Any) -> None:
    service = DocumentService(_registry(registry_for))
    source = DocumentSource(format=SourceFormat.JSON, path="case.json")
    document = service.parse("mockapp", b'{"mode":"demo"}', source).document
    normalized = service.normalize("mockapp", document)

    migrated = service.migrate("mockapp", normalized, SemanticVersion(major=1, minor=1, patch=0))
    authored_render = service.render(
        "mockapp",
        normalized,
        RenderProfile.MINIMAL,
        SourceFormat.JSON,
        use_normalized=False,
    )

    assert migrated.to_version == SemanticVersion(major=1, minor=1, patch=0)
    assert migrated.document is not None
    assert migrated.document.schema_version == migrated.to_version
    assert '"mode": "demo"' in authored_render.text
