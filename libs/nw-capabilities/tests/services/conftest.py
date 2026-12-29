"""B1-4 service fixtures using the separately packaged mock provider."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from nw_capabilities.registry import ProviderRegistry


@pytest.fixture(scope="session", autouse=True)
def _mock_provider_source_on_path() -> None:
    source = Path(__file__).resolve().parents[2] / "examples" / "mock_provider" / "src"
    service_targets = Path(__file__).resolve().parent
    sys.path.insert(0, str(service_targets))
    sys.path.insert(0, str(source))
    yield
    sys.path.remove(str(source))
    sys.path.remove(str(service_targets))


@dataclass
class _EntryPoint:
    name: str
    value: str
    distribution: str = "nw-service-test-provider"
    version: str = "0.1.0"
    group: str = "numerixweave.capability_providers"

    @property
    def dist(self) -> Any:
        return SimpleNamespace(name=self.distribution, version=self.version)


@pytest.fixture
def registry_for() -> Any:
    def make(*providers: tuple[str, str]) -> ProviderRegistry:
        entries = tuple(_EntryPoint(app_id, target) for app_id, target in providers)
        return ProviderRegistry(entry_points=lambda: entries)

    return make


@pytest.fixture
def start_worker() -> Any:
    """Start an app's provider process, so that a test can time the call alone."""

    def start(registry: ProviderRegistry, app_id: str) -> None:
        registry.workers.invoke(
            registry.invocation_target(app_id),
            "manifest",
            timeout_seconds=10.0,
            start_timeout_seconds=60.0,
        )

    return start
