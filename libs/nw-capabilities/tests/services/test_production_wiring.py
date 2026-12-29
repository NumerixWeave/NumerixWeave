"""Production app wiring for document, operation, and run services."""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from nw_capabilities.contracts import DocumentEnvelope, SemanticVersion
from nw_capabilities.process_supervisor import DisconnectPolicy
from nw_capabilities.server import AUTH_HEADER, create_app
from nw_capabilities.services import ServicePolicy

TOKEN = "production-wiring-token"
HEADERS = {AUTH_HEADER: TOKEN}
V1 = SemanticVersion(major=1, minor=0, patch=0)


def _document(app_id: str) -> dict[str, Any]:
    return DocumentEnvelope(
        app_id=app_id,
        schema_id="https://numerixweave.invalid/mockapp/case",
        schema_version=V1,
        authored={"mode": "demo"},
    ).model_dump(mode="json")


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def test_create_app_registers_the_complete_provider_neutral_route_surface() -> None:
    app = create_app(TOKEN)
    paths = {route.path for route in app.routes}

    assert {
        "/api/apps",
        "/api/apps/{app_id}/run-options",
        "/api/documents/recognize",
        "/api/apps/{app_id}/documents/parse",
        "/api/apps/{app_id}/documents/evaluate",
        "/api/apps/{app_id}/documents/normalize",
        "/api/apps/{app_id}/documents/migrate",
        "/api/apps/{app_id}/documents/render",
        "/api/apps/{app_id}/operations",
        "/api/apps/{app_id}/operations/{operation_id}",
        "/api/runs",
        "/api/runs/{run_id}",
        "/api/runs/{run_id}/events",
    } <= paths


def test_ephemeral_run_root_exists_only_during_app_lifespan() -> None:
    app = create_app(TOKEN)
    assert getattr(app.state, "run_supervisor", None) is None

    with TestClient(app):
        run_root = app.state.run_supervisor.run_root
        assert app.state.run_supervisor.env_allowlist == frozenset({"HOME"})
        assert app.state.run_supervisor.disconnect_policy is DisconnectPolicy.CANCEL
        assert run_root.exists()

    assert not run_root.exists()


def test_configured_run_root_is_preserved_after_app_shutdown(tmp_path: Path) -> None:
    run_root = tmp_path / "persistent-runs"
    app = create_app(TOKEN, run_root=run_root)

    with TestClient(app):
        assert app.state.run_supervisor.run_root == run_root.resolve()
        assert run_root.exists()

    assert run_root.exists()


def test_app_shutdown_reaps_an_active_provider_run_and_then_removes_ephemeral_root(
    registry_for: Any,
) -> None:
    registry = registry_for(("long-run", "service_provider_targets:long_run_registration"))
    app = create_app(TOKEN, provider_registry=registry)
    pid = 0

    with TestClient(app) as client:
        response = client.post(
            "/api/runs",
            headers=HEADERS,
            json={"app_id": "long-run", "document": _document("long-run")},
        )
        assert response.status_code == 202, response.text
        pid = response.json()["pid"]
        run_root = app.state.run_supervisor.run_root
        assert pid and _pid_exists(pid)

    deadline = time.monotonic() + 3
    while _pid_exists(pid) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not _pid_exists(pid)
    assert not run_root.exists()


@pytest.mark.anyio
async def test_slow_prepare_run_keeps_health_responsive(registry_for: Any) -> None:
    registry = registry_for(
        ("slow-prepare-run", "service_provider_targets:slow_prepare_run_registration")
    )
    app = create_app(TOKEN, provider_registry=registry)

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            started = time.monotonic()
            preparing = asyncio.create_task(
                client.post(
                    "/api/runs",
                    headers=HEADERS,
                    json={
                        "app_id": "slow-prepare-run",
                        "document": _document("slow-prepare-run"),
                    },
                )
            )
            await asyncio.sleep(0.01)
            health = await client.get("/api/healthz")
            health_elapsed = time.monotonic() - started
            response = await preparing

    assert health.status_code == 200
    assert health_elapsed < 0.15
    assert response.status_code == 202, response.text


def test_run_route_preserves_prepare_run_timeout_envelope(
    registry_for: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    marker = tmp_path / "escaped.txt"
    monkeypatch.setenv("NW_CAPABILITIES_PREPARE_RUN_SIDE_EFFECT", str(marker))
    registry = registry_for(
        (
            "delayed-prepare-run-side-effect",
            "service_provider_targets:delayed_prepare_run_side_effect_registration",
        )
    )
    app = create_app(
        TOKEN,
        provider_registry=registry,
        service_policy=ServicePolicy(run_preparation_timeout_seconds=0.02),
    )

    with TestClient(app) as client:
        response = client.post(
            "/api/runs",
            headers=HEADERS,
            json={
                "app_id": "delayed-prepare-run-side-effect",
                "document": _document("delayed-prepare-run-side-effect"),
            },
        )
    time.sleep(0.2)

    assert response.status_code == 504
    assert response.json()["code"] == "provider_timeout"
    assert response.json()["details"]["method"] == "prepare_run"
    assert not marker.exists()
