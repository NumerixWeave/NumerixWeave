"""Provider-neutral run preparation through the contained runtime boundary."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest

from nw_capabilities.contracts import (
    DocumentEnvelope,
    DocumentSource,
    SemanticVersion,
    SourceFormat,
)
from nw_capabilities.services import ServiceBoundaryError, ServicePolicy
from nw_capabilities.services.runs import RunPreparationService

V1 = SemanticVersion(major=1, minor=0, patch=0)


def _document(app_id: str = "mockapp", *, authored: object = None) -> DocumentEnvelope:
    return DocumentEnvelope(
        app_id=app_id,
        schema_id="https://numerixweave.invalid/mockapp/case",
        schema_version=V1,
        authored={"mode": "demo"} if authored is None else authored,
    )


def _service(registry_for: Any, app_id: str, target: str, **policy: Any) -> RunPreparationService:
    registry = registry_for((app_id, f"service_provider_targets:{target}"))
    return RunPreparationService(registry, policy=ServicePolicy(**policy))


def test_mock_provider_prepares_a_structured_run_spec(registry_for: Any) -> None:
    service = _service(registry_for, "mockapp", "mock_registration")

    spec = service.prepare_run("mockapp", _document())

    assert spec.argv
    assert spec.staging[0].target == "case.json"
    assert spec.staging[0].content == '{"mode": "demo"}'


def test_prepare_run_rejects_mismatched_documents_and_embedded_path_escape(
    registry_for: Any,
) -> None:
    service = _service(registry_for, "mockapp", "mock_registration")

    with pytest.raises(ServiceBoundaryError) as mismatch:
        service.prepare_run("mockapp", _document("other"))
    with pytest.raises(ServiceBoundaryError) as escape:
        service.prepare_run(
            "mockapp",
            _document(authored={"mode": "demo", "resource_path": "../secret.dat"}),
        )

    assert mismatch.value.status_code == 409
    assert mismatch.value.error.code == "document_app_mismatch"
    assert escape.value.error.code == "path_outside_allowed_root"


def test_prepare_run_applies_request_and_response_size_limits(registry_for: Any) -> None:
    request_limited = _service(
        registry_for,
        "mockapp",
        "mock_registration",
        max_request_bytes=16,
    )
    response_limited = _service(
        registry_for,
        "mockapp",
        "mock_registration",
        max_response_bytes=32,
    )

    with pytest.raises(ServiceBoundaryError) as request_error:
        request_limited.prepare_run("mockapp", _document())
    with pytest.raises(ServiceBoundaryError) as response_error:
        response_limited.prepare_run("mockapp", _document())

    assert request_error.value.status_code == 413
    assert request_error.value.error.code == "request_too_large"
    assert response_error.value.status_code == 502
    assert response_error.value.error.code == "response_too_large"


def test_invalid_prepare_run_output_is_contained(registry_for: Any) -> None:
    service = _service(
        registry_for,
        "invalid-prepare-run",
        "invalid_prepare_run_registration",
    )

    with pytest.raises(ServiceBoundaryError) as raised:
        service.prepare_run("invalid-prepare-run", _document("invalid-prepare-run"))

    assert raised.value.status_code == 502
    assert raised.value.error.code == "provider_output_invalid"


def test_unknown_prepare_run_app_uses_the_shared_capability_error(registry_for: Any) -> None:
    service = RunPreparationService(registry_for())

    with pytest.raises(ServiceBoundaryError) as raised:
        service.prepare_run("missing", _document("missing"))

    assert raised.value.status_code == 404
    assert raised.value.error.code == "capability_unavailable"
    assert raised.value.error.details == {"app_id": "missing", "stage": "provider-selection"}


def test_prepare_run_crash_uses_the_stable_provider_envelope(registry_for: Any) -> None:
    service = _service(
        registry_for,
        "crashing-prepare-run",
        "crashing_prepare_run_registration",
    )

    with pytest.raises(ServiceBoundaryError) as raised:
        service.prepare_run("crashing-prepare-run", _document("crashing-prepare-run"))

    assert raised.value.status_code == 503
    assert raised.value.error.code == "provider_degraded"
    assert raised.value.error.details["stage"] == "runtime-prepare_run"
    assert raised.value.error.details["exception_type"] == "ValueError"


def test_a_refused_document_answers_422_and_leaves_the_app_available(registry_for: Any) -> None:
    service = _service(
        registry_for,
        "refusing-prepare-run",
        "refusing_prepare_run_registration",
    )
    before = service.registry.inventory()

    with pytest.raises(ServiceBoundaryError) as raised:
        service.prepare_run("refusing-prepare-run", _document("refusing-prepare-run"))

    error = raised.value.error
    assert raised.value.status_code == 422
    assert error.code == "run_refused"
    assert error.pointer == ""
    assert error.details["reason"] == "the mesh file is missing"
    assert error.details["request_pointer"] == "/document/authored/mesh/file"
    (finding,) = error.details["diagnostics"]
    assert finding["code"] == "mock.run.input_missing"
    assert finding["pointer"] == "/mesh/file"
    assert finding["scope"] == "document"
    assert service.registry.inventory() == before


def test_run_preparation_has_a_time_limit_of_its_own(registry_for: Any, start_worker: Any) -> None:
    service = _service(
        registry_for,
        "slow-prepare-run",
        "slow_prepare_run_registration",
        provider_timeout_seconds=0.02,
    )
    start_worker(service.registry, "slow-prepare-run")

    assert service.prepare_run("slow-prepare-run", _document("slow-prepare-run")).argv
    default = ServicePolicy()
    assert default.run_preparation_timeout_seconds > default.provider_timeout_seconds


def test_a_path_with_dots_is_judged_by_where_it_leads(registry_for: Any, tmp_path: Path) -> None:
    (tmp_path / "cases/meshes").mkdir(parents=True)
    (tmp_path / "cases/study").mkdir()
    service = _service(
        registry_for,
        "mockapp",
        "mock_registration",
        allowed_roots=(tmp_path / "cases",),
        provider_directory=tmp_path / "cases",
    )

    def prepare(resource: str) -> Any:
        document = _document(authored={"mode": "demo", "resource_path": resource})
        source = DocumentSource(
            format=SourceFormat.JSON, path=str(tmp_path / "cases/study/case.json")
        )
        return service.prepare_run("mockapp", document.model_copy(update={"source": source}))

    assert prepare("../meshes/part.inp").argv
    for outside in ("../../part.inp", "../../cases-of-others/part.inp"):
        with pytest.raises(ServiceBoundaryError) as raised:
            prepare(outside)
        assert raised.value.error.code == "path_outside_allowed_root", outside


def test_timed_out_prepare_run_cannot_complete_a_delayed_side_effect(
    registry_for: Any,
    start_worker: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    marker = tmp_path / "escaped.txt"
    monkeypatch.setenv("NW_CAPABILITIES_PREPARE_RUN_SIDE_EFFECT", str(marker))
    service = _service(
        registry_for,
        "delayed-prepare-run-side-effect",
        "delayed_prepare_run_side_effect_registration",
        run_preparation_timeout_seconds=0.02,
    )
    start_worker(service.registry, "delayed-prepare-run-side-effect")

    started = time.monotonic()
    with pytest.raises(ServiceBoundaryError) as raised:
        service.prepare_run(
            "delayed-prepare-run-side-effect",
            _document("delayed-prepare-run-side-effect"),
        )
    elapsed = time.monotonic() - started
    time.sleep(0.2)

    assert raised.value.status_code == 504
    assert raised.value.error.code == "provider_timeout"
    assert elapsed < 0.1
    assert not marker.exists()
