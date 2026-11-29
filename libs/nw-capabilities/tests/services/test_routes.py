"""B1-4 route adapters without shared app/OpenAPI wiring."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from nw_capabilities.server import AUTH_HEADER, create_app

TOKEN = "b1-4-route-token"
HEADERS = {AUTH_HEADER: TOKEN}


def _client(registry: Any) -> TestClient:
    return TestClient(create_app(TOKEN, provider_registry=registry))


def test_document_routes_complete_explicit_mock_lifecycle(registry_for: Any) -> None:
    client = _client(registry_for(("mockapp", "service_provider_targets:mock_registration")))
    source = {"format": "json", "path": "case.json"}
    content = '{"mode":"demo"}'

    recognized = client.post(
        "/api/documents/recognize",
        headers=HEADERS,
        json={"content": content, "source": source},
    )
    parsed = client.post(
        "/api/apps/mockapp/documents/parse",
        headers=HEADERS,
        json={"content": content, "source": source},
    )
    normalized = client.post(
        "/api/apps/mockapp/documents/normalize",
        headers=HEADERS,
        json={"document": parsed.json()["document"]},
    )
    rendered = client.post(
        "/api/apps/mockapp/documents/render",
        headers=HEADERS,
        json={
            "document": normalized.json(),
            "profile": "canonical",
            "format": "json",
            "use_normalized": True,
        },
    )

    assert recognized.status_code == 200
    assert recognized.json()["candidates"][0]["app_id"] == "mockapp"
    assert parsed.status_code == 200
    assert normalized.status_code == 200
    assert normalized.json()["authored"] == parsed.json()["document"]["authored"]
    assert normalized.json()["normalized"] == {"mode": "demo"}
    assert rendered.status_code == 200
    assert '"mode": "demo"' in rendered.json()["text"]


def test_routes_are_app_scoped_and_never_fall_back_to_tifem(registry_for: Any) -> None:
    client = _client(registry_for(("mockapp", "service_provider_targets:mock_registration")))

    missing = client.post(
        "/api/apps/not-installed/documents/parse",
        headers=HEADERS,
        json={"content": "{}", "source": {"format": "json", "path": "case.json"}},
    )
    operations = client.get("/api/apps/mockapp/operations", headers=HEADERS)
    invoked = client.post(
        "/api/apps/mockapp/operations/document.inspect",
        headers=HEADERS,
        json={"input": {"question": "ready"}},
    )

    assert missing.status_code == 404
    assert missing.json()["code"] == "capability_unavailable"
    assert missing.json()["details"]["app_id"] == "not-installed"
    assert operations.status_code == 200
    assert operations.json()[0]["id"] == "document.inspect"
    assert invoked.status_code == 200
    assert invoked.json()["output"] == {"received": {"question": "ready"}}


@pytest.mark.anyio
async def test_slow_provider_call_does_not_block_health(registry_for: Any) -> None:
    app = create_app(
        TOKEN,
        provider_registry=registry_for(("slow", "service_provider_targets:slow_registration")),
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        started = time.monotonic()
        provider_call = asyncio.create_task(
            client.post(
                "/api/documents/recognize",
                headers=HEADERS,
                json={"content": "{}"},
            )
        )
        await asyncio.sleep(0.01)
        health = await client.get("/api/healthz")
        health_elapsed = time.monotonic() - started
        provider_response = await provider_call

    assert health.status_code == 200
    assert health_elapsed < 0.15
    assert provider_response.status_code == 200
