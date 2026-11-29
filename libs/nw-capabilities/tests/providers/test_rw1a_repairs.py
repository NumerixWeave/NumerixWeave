"""Hostile regressions for the six findings from RW1-A at 888b1c36."""

from __future__ import annotations

import importlib.metadata
import sys
import time
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
from fastapi.testclient import TestClient

from nw_capabilities import cli
from nw_capabilities.contracts import (
    AppInventory,
    ErrorEnvelope,
    InstalledApp,
    SemanticVersion,
)
from nw_capabilities.registry import ProviderRegistry
from nw_capabilities.server import AUTH_HEADER, SYSTEM_PATH, create_app

TOKEN = "rw1a-repair-token"


@dataclass
class ImportableEntryPoint:
    name: str
    value: str
    distribution: str
    version: str = "0.1.0"
    group: str = "numerixweave.capability_providers"

    @property
    def dist(self) -> Any:
        return SimpleNamespace(name=self.distribution, version=self.version)

    def load(self) -> Any:
        return importlib.metadata.EntryPoint(
            name=self.name,
            value=self.value,
            group=self.group,
        ).load()


def test_cli_probe_uses_registry_and_provider_api_version_independent_of_protocol(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, SemanticVersion] = {}
    provider_version = SemanticVersion(major=7, minor=0)
    protocol_version = SemanticVersion(major=9, minor=0)

    class FakeRegistry:
        def __init__(self, *, required_provider_api_version: SemanticVersion) -> None:
            captured["required"] = required_provider_api_version

        def inventory(self) -> AppInventory:
            return AppInventory()

    monkeypatch.setattr(cli, "PROVIDER_API_VERSION", provider_version)
    monkeypatch.setattr(cli, "SERVICE_PROTOCOL_VERSION", protocol_version)
    monkeypatch.setattr("nw_capabilities.registry.ProviderRegistry", FakeRegistry)

    records = cli._discover_provider_records()

    assert records == ()
    assert captured["required"] == provider_version
    assert captured["required"].major != protocol_version.major


def test_actual_401_and_openapi_use_the_authoritative_error_envelope() -> None:
    client = TestClient(create_app(TOKEN))

    response = client.get(SYSTEM_PATH)
    payload = ErrorEnvelope.model_validate(response.json())
    openapi = client.get("/api/openapi.json", headers={AUTH_HEADER: TOKEN}).json()

    assert response.status_code == 401
    assert payload.code == "authentication_required"
    assert "detail" not in response.json()
    response_schema = openapi["paths"][SYSTEM_PATH]["get"]["responses"]["401"]
    assert response_schema["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/ErrorEnvelope"
    }


def test_descriptor_timeout_terminates_before_delayed_side_effect(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    side_effect = tmp_path / "escaped.txt"
    monkeypatch.setenv("NW_CAPABILITIES_TEST_SIDE_EFFECT", str(side_effect))
    entry = ImportableEntryPoint(
        "slow",
        "provider_targets:delayed_side_effect_registration",
        "slow-dist",
    )
    registry = ProviderRegistry(
        entry_points=lambda: (entry,),
        max_descriptor_seconds=0.03,
    )

    app = registry.inventory().apps[0]
    time.sleep(0.25)

    assert app.state == "failed"
    assert app.error is not None
    assert "time budget" in app.error.message
    assert not side_effect.exists()


@pytest.mark.parametrize("blocked_root", ["taichi", "torch", "tifem", "tifft", "tipf"])
def test_descriptor_guard_rejects_heavy_and_application_imports_even_if_parent_has_module(
    blocked_root: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, blocked_root, ModuleType(blocked_root))
    monkeypatch.setenv("NW_CAPABILITIES_TEST_BLOCKED_IMPORT", blocked_root)
    entry = ImportableEntryPoint(
        "heavy",
        "provider_targets:blocked_import_registration",
        "heavy-dist",
    )

    app = ProviderRegistry(entry_points=lambda: (entry,)).inventory().apps[0]

    assert app.state == "failed"
    assert app.error is not None
    assert blocked_root in app.error.message


def test_registry_inventory_reuses_shared_compatible_contract_models() -> None:
    entry = ImportableEntryPoint(
        "mockapp",
        "nw_mock_provider:registration",
        "nw-mock-provider",
    )

    inventory = ProviderRegistry(entry_points=lambda: (entry,)).inventory()

    assert isinstance(inventory, AppInventory)
    assert isinstance(inventory.apps[0], InstalledApp)
    assert AppInventory.model_config["extra"] == "allow"
    assert InstalledApp.model_config["extra"] == "allow"
    assert inventory.apps[0].state == "available"
    assert inventory.apps[0].manifest is None
    assert not inventory.apps[0].can_author
    assert not inventory.apps[0].can_run


def test_non_importable_provider_factory_is_a_structured_descriptor_failure() -> None:
    entry = ImportableEntryPoint(
        "local",
        "provider_targets:local_factory_registration",
        "local-dist",
    )

    app = ProviderRegistry(entry_points=lambda: (entry,)).inventory().apps[0]

    assert app.state == "failed"
    assert app.error is not None
    assert app.error.details["stage"] == "descriptor-load"
    assert "importable module-level callable" in app.error.message
