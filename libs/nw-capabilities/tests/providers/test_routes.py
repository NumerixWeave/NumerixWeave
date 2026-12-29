"""B1-3 provider listing and app-scoped metadata route coverage."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient

from nw_capabilities.contracts import ProviderDescriptor, SemanticVersion
from nw_capabilities.provider import ProviderRegistration
from nw_capabilities.registry import ProviderRegistry
from nw_capabilities.server import AUTH_HEADER, HEALTH_PATH, create_app

TOKEN = "provider-route-token"
HEADERS = {AUTH_HEADER: TOKEN}
V1 = SemanticVersion(major=1, minor=0, patch=0)
REPO_ROOT = Path(__file__).resolve().parents[4]
MOCK_PROVIDER_SRC = REPO_ROOT / "libs/nw-capabilities/examples/mock_provider/src"
CAPABILITIES_SRC = REPO_ROOT / "libs/nw-capabilities/src"


@dataclass
class FakeEntryPoint:
    name: str
    target: Any
    distribution: str = "nw-mock-provider"
    version: str = "0.1.0"
    value: str = "nw_mock_provider:registration"
    group: str = "numerixweave.capability_providers"

    @property
    def dist(self) -> Any:
        return SimpleNamespace(name=self.distribution, version=self.version)

    def load(self) -> Any:
        if isinstance(self.target, BaseException):
            raise self.target
        return self.target


def _load_mock_provider() -> object:
    from nw_mock_provider.implementation import MockProvider

    return MockProvider()


def _registration(provider_factory: Any = _load_mock_provider) -> ProviderRegistration:
    return ProviderRegistration(
        app_id="mockapp",
        descriptor=ProviderDescriptor(
            provider_id="mockapp-provider",
            distribution="nw-mock-provider",
            distribution_version="0.1.0",
            provider_api_version=V1,
        ),
        provider_factory=provider_factory,
    )


def _client(*entries: FakeEntryPoint) -> TestClient:
    registry = ProviderRegistry(entry_points=lambda: entries)
    return TestClient(create_app(TOKEN, provider_registry=registry))


def test_mock_provider_metadata_routes_are_app_scoped() -> None:
    client = _client(FakeEntryPoint("mockapp", _registration))

    listing = client.get("/api/apps", headers=HEADERS)
    manifest = client.get("/api/apps/mockapp/manifest", headers=HEADERS)
    schemas = client.get("/api/apps/mockapp/schemas", headers=HEADERS)
    presentation = client.get("/api/apps/mockapp/presentation", headers=HEADERS)
    templates = client.get("/api/apps/mockapp/templates", headers=HEADERS)
    workflows = client.get("/api/apps/mockapp/workflows", headers=HEADERS)
    catalogs = client.get("/api/apps/mockapp/catalogs", headers=HEADERS)

    assert listing.status_code == 200
    assert listing.json()["apps"][0]["app_id"] == "mockapp"
    assert listing.json()["apps"][0]["state"] == "available"
    assert manifest.status_code == 200
    assert manifest.json()["app_id"] == "mockapp"
    assert schemas.status_code == 200
    assert schemas.json()[0]["schema_id"].endswith("/mockapp/case")
    assert presentation.status_code == 200
    assert presentation.json()["app_id"] == "mockapp"
    assert templates.status_code == 200
    assert templates.json()[0]["id"] == "minimal"
    assert workflows.status_code == 200
    assert {"id", "answers", "identity", "starting_values"} <= workflows.json()[0].keys()
    assert catalogs.status_code == 200
    assert catalogs.json()[0]["id"] == "modes"


def test_every_unknown_app_metadata_route_returns_the_same_structured_404() -> None:
    client = _client(FakeEntryPoint("mockapp", _registration))

    responses = [
        client.get(f"/api/apps/missing/{resource}", headers=HEADERS)
        for resource in (
            "manifest",
            "schemas",
            "presentation",
            "templates",
            "workflows",
            "catalogs",
        )
    ]

    assert {response.status_code for response in responses} == {404}
    payloads = [response.json() for response in responses]
    assert all(payload == payloads[0] for payload in payloads)
    assert payloads[0]["code"] == "capability_unavailable"
    assert payloads[0]["details"] == {"app_id": "missing", "stage": "provider-selection"}


def test_provider_failure_degrades_only_that_app_and_health_remains_available() -> None:
    client = _client(
        FakeEntryPoint(
            "broken",
            RuntimeError("descriptor exploded"),
            "broken-dist",
            value="provider_targets:broken_registration",
        ),
        FakeEntryPoint(
            "mockapp",
            _registration,
            value="provider_targets:crashing_provider_registration",
        ),
    )

    before = client.get("/api/apps", headers=HEADERS)
    failed = client.get("/api/apps/mockapp/manifest", headers=HEADERS)
    after = client.get("/api/apps", headers=HEADERS)
    health = client.get(HEALTH_PATH)

    assert before.status_code == 200
    assert [(item["app_id"], item["state"]) for item in before.json()["apps"]] == [
        ("broken", "failed"),
        ("mockapp", "available"),
    ]
    assert failed.status_code == 503
    assert failed.json()["code"] == "provider_degraded"
    assert "implementation exploded" in failed.json()["message"]
    assert [(item["app_id"], item["state"]) for item in after.json()["apps"]] == [
        ("broken", "failed"),
        ("mockapp", "degraded"),
    ]
    assert health.status_code == 200


def _labels(client: TestClient) -> dict[str, str]:
    listing = client.get("/api/apps", headers=HEADERS)
    assert listing.status_code == 200
    return {item["app_id"]: item["label"] for item in listing.json()["apps"]}


def test_the_label_is_listed_before_and_after_the_provider_is_loaded() -> None:
    client = _client(FakeEntryPoint("mockapp", _registration))

    assert _labels(client) == {"mockapp": "Mock application"}
    assert client.get("/api/apps/mockapp/manifest", headers=HEADERS).status_code == 200
    assert _labels(client) == {"mockapp": "Mock application"}


def test_a_failed_provider_keeps_its_label_and_a_failed_descriptor_has_none() -> None:
    client = _client(
        FakeEntryPoint("broken", _registration, value="provider_targets:broken_registration"),
        FakeEntryPoint("future", _registration, value="provider_targets:future_registration"),
        FakeEntryPoint(
            "mockapp", _registration, value="provider_targets:crashing_provider_registration"
        ),
        FakeEntryPoint("working", _registration, value="provider_targets:working_registration"),
    )
    expected = {
        "broken": "",
        "future": "Future application",
        "mockapp": "Mock application",
        "working": "",  # its registration gives none
    }

    assert _labels(client) == expected
    assert client.get("/api/apps/mockapp/manifest", headers=HEADERS).status_code == 503
    assert _labels(client) == expected


def test_duplicate_installation_is_a_structured_deterministic_conflict() -> None:
    client = _client(
        FakeEntryPoint("mockapp", _registration, "z-dist"),
        FakeEntryPoint("mockapp", _registration, "a-dist"),
    )

    response = client.get("/api/apps", headers=HEADERS)

    assert response.status_code == 409
    assert response.json()["code"] == "duplicate_provider_id"
    assert response.json()["details"]["distributions"] == sorted(
        response.json()["details"]["distributions"]
    )


def test_package_metadata_added_after_server_startup_is_discovered() -> None:
    script = textwrap.dedent(
        """
        import importlib
        import sys
        import tempfile
        from pathlib import Path

        from fastapi.testclient import TestClient
        from nw_capabilities.server import AUTH_HEADER, create_app

        token = "provider-route-token"
        app = create_app(token)
        with tempfile.TemporaryDirectory() as temporary:
            site = Path(temporary) / "site-packages"
            dist_info = site / "nw_mock_provider-0.1.0.dist-info"
            dist_info.mkdir(parents=True)
            (dist_info / "METADATA").write_text(
                "Metadata-Version: 2.4\\nName: nw-mock-provider\\nVersion: 0.1.0\\n",
                encoding="utf-8",
            )
            (dist_info / "entry_points.txt").write_text(
                "[numerixweave.capability_providers]\\n"
                "mockapp = nw_mock_provider:registration\\n",
                encoding="utf-8",
            )
            sys.path.insert(0, str(site))
            importlib.invalidate_caches()

            with TestClient(app) as client:
                listing = client.get("/api/apps", headers={AUTH_HEADER: token})
                assert listing.status_code == 200
                assert any(item["app_id"] == "mockapp" for item in listing.json()["apps"])
                assert "nw_mock_provider.implementation" not in sys.modules
                assert "taichi" not in sys.modules

                manifest = client.get(
                    "/api/apps/mockapp/manifest", headers={AUTH_HEADER: token}
                )
                assert manifest.status_code == 200
                assert manifest.json()["app_id"] == "mockapp"
                # The implementation runs in its own process, never in the service.
                assert "nw_mock_provider.implementation" not in sys.modules
        """
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        (
            str(MOCK_PROVIDER_SRC),
            str(CAPABILITIES_SRC),
            environment.get("PYTHONPATH", ""),
        )
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
        cwd=REPO_ROOT,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout
