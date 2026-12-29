"""Metadata calls keep the service responsive, and one bad call does not mark an app for good."""

from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from nw_capabilities import provider_loader, registry
from nw_capabilities.server import AUTH_HEADER, create_app

TOKEN = "metadata-call-token"
HEADERS = {AUTH_HEADER: TOKEN}
MANIFEST = "/api/apps/mockapp/manifest"


@pytest.fixture
def mood(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """What the next ``manifest`` call does: empty, ``slow`` or ``broken``."""
    file = tmp_path / "mood.txt"
    file.write_text("")
    monkeypatch.setenv("NW_CAPABILITIES_MOOD", str(file))
    return file


@pytest.fixture
def providers(registry_for: Any, mood: Path) -> Any:
    found = registry_for(("mockapp", "service_provider_targets:moody_metadata_registration"))
    yield found
    found.close()


def _state(client: TestClient) -> str:
    (app,) = client.get("/api/apps", headers=HEADERS).json()["apps"]
    return app["state"]


@pytest.mark.anyio
async def test_a_slow_metadata_call_does_not_block_health(providers: Any, mood: Path) -> None:
    mood.write_text("slow")
    app = create_app(TOKEN, provider_registry=providers)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        asked = asyncio.create_task(client.get(MANIFEST, headers=HEADERS))
        await asyncio.sleep(0.01)
        started = time.monotonic()
        health = await client.get("/api/healthz")
        elapsed = time.monotonic() - started
        manifest = await asked

    assert health.status_code == 200 and elapsed < 0.3
    assert manifest.status_code == 200


def test_a_timeout_is_reported_for_that_call_only(
    providers: Any, mood: Path, start_worker: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = TestClient(create_app(TOKEN, provider_registry=providers))
    start_worker(providers, "mockapp")
    usual = registry.DEFAULT_METADATA_TIMEOUT_SECONDS

    mood.write_text("slow")
    monkeypatch.setattr(registry, "DEFAULT_METADATA_TIMEOUT_SECONDS", 0.05)
    late = client.get(MANIFEST, headers=HEADERS)
    assert late.status_code == 504 and late.json()["code"] == "provider_timeout"
    assert late.json()["details"]["method"] == "manifest"
    assert _state(client) == "available"

    mood.write_text("")
    monkeypatch.setattr(registry, "DEFAULT_METADATA_TIMEOUT_SECONDS", usual)
    assert client.get(MANIFEST, headers=HEADERS).status_code == 200


def test_the_next_answer_ends_a_reported_failure(providers: Any, mood: Path) -> None:
    client = TestClient(create_app(TOKEN, provider_registry=providers))
    mood.write_text("broken")
    failed = client.get(MANIFEST, headers=HEADERS)
    assert failed.status_code == 503 and "manifest exploded" in failed.json()["message"]
    assert _state(client) == "degraded"

    mood.write_text("")
    assert client.get(MANIFEST, headers=HEADERS).status_code == 200
    assert _state(client) == "available"


def test_metadata_calls_of_one_app_share_a_process(providers: Any, mood: Path) -> None:
    with ThreadPoolExecutor(4) as pool:
        answers = list(pool.map(providers.manifest, ["mockapp"] * 4))
    assert len(answers) == 4
    assert len(mood.with_name("processes.txt").read_text().splitlines()) == 1


def test_a_descriptor_that_ran_out_of_time_is_read_again(
    registry_for: Any, mood: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(provider_loader, "DESCRIPTOR_RETRY_SECONDS", 0.5)
    providers = registry_for(("mockapp", "service_provider_targets:moody_metadata_registration"))
    loader = providers._loader
    usual = loader.max_descriptor_seconds
    loader.max_descriptor_seconds = 0.005
    assert providers.inventory().apps[0].state.value == "failed"

    loader.max_descriptor_seconds = usual
    # Within the pause the listing answers at once, from the first attempt.
    assert providers.inventory().apps[0].state.value == "failed"
    time.sleep(0.6)
    assert providers.inventory().apps[0].state.value == "available"
