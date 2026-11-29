"""Production route coverage and lifecycle-free OpenAPI generation."""

from __future__ import annotations

from typing import Any

from nw_capabilities.openapi import generate_openapi, render_openapi
from nw_capabilities.server import app as app_module


def test_openapi_contains_document_operation_and_run_routes() -> None:
    schema = generate_openapi()
    paths = schema["paths"]

    assert "/api/documents/recognize" in paths
    assert "/api/apps/{app_id}/documents/parse" in paths
    assert "/api/apps/{app_id}/documents/evaluate" in paths
    assert "/api/apps/{app_id}/documents/migrate" in paths
    assert "/api/apps/{app_id}/documents/render" in paths
    assert "/api/apps/{app_id}/operations" in paths
    assert "/api/apps/{app_id}/operations/{operation_id}" in paths
    assert paths["/api/runs"]["post"]["operationId"] == "startCapabilityRun"
    assert paths["/api/runs/{run_id}"]["get"]["operationId"] == "getCapabilityRunStatus"
    assert paths["/api/runs/{run_id}/events"]["get"]["operationId"] == "streamCapabilityRunEvents"


def test_openapi_generation_does_not_enter_lifespan_or_create_a_temporary_directory(
    monkeypatch: Any,
) -> None:
    def fail_temporary_directory(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise AssertionError("OpenAPI generation entered the runtime lifespan")

    monkeypatch.setattr(app_module, "TemporaryDirectory", fail_temporary_directory)

    first = render_openapi()
    second = render_openapi()

    assert first == second
