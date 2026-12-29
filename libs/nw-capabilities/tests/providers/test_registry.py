"""B1-3 registry isolation, deterministic identity, and cache behavior."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from nw_capabilities.contracts import ProviderDescriptor, SemanticVersion
from nw_capabilities.discovery import DuplicateProviderIdError
from nw_capabilities.provider import ProviderRegistration
from nw_capabilities.registry import ProviderRegistry, ProviderState

V1 = SemanticVersion(major=1, minor=0, patch=0)
REPO_ROOT = Path(__file__).resolve().parents[4]
PROVIDER_TESTS = Path(__file__).resolve().parent
MOCK_PROVIDER_SRC = REPO_ROOT / "libs/nw-capabilities/examples/mock_provider/src"
CAPABILITIES_SRC = REPO_ROOT / "libs/nw-capabilities/src"


def _run_isolated_registry_script(script: str, **environment_overrides: str) -> None:
    environment = os.environ.copy()
    environment.update(environment_overrides)
    environment["PYTHONPATH"] = os.pathsep.join(
        (
            str(PROVIDER_TESTS),
            str(MOCK_PROVIDER_SRC),
            str(CAPABILITIES_SRC),
            environment.get("PYTHONPATH", ""),
        )
    )
    completed = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    assert completed.returncode == 0, completed.stderr or completed.stdout


@dataclass
class FakeEntryPoint:
    name: str
    target: Any
    distribution: str = "nw-mock-provider"
    version: str = "0.1.0"
    value: str = "nw_mock_provider:registration"
    group: str = "numerixweave.capability_providers"
    load_calls: int = 0

    @property
    def dist(self) -> Any:
        return SimpleNamespace(name=self.distribution, version=self.version)

    def load(self) -> Any:
        self.load_calls += 1
        if isinstance(self.target, BaseException):
            raise self.target
        return self.target


def _load_mock_provider() -> object:
    from nw_mock_provider.implementation import MockProvider

    return MockProvider()


def _registration(
    app_id: str = "mockapp",
    distribution: str = "nw-mock-provider",
    version: str = "0.1.0",
    provider_factory: Any = _load_mock_provider,
) -> ProviderRegistration:
    return ProviderRegistration(
        app_id=app_id,
        descriptor=ProviderDescriptor(
            provider_id=f"{app_id}-provider",
            distribution=distribution,
            distribution_version=version,
            provider_api_version=V1,
        ),
        provider_factory=provider_factory,
    )


def test_listing_loads_only_descriptor_and_never_imports_taichi() -> None:
    _run_isolated_registry_script(
        """
        import sys
        from types import SimpleNamespace

        from nw_capabilities.registry import ProviderRegistry, ProviderState

        class EntryPoint:
            name = "mockapp"
            group = "numerixweave.capability_providers"
            value = "nw_mock_provider:registration"
            dist = SimpleNamespace(name="nw-mock-provider", version="0.1.0")

        assert "taichi" not in sys.modules
        assert "nw_mock_provider.implementation" not in sys.modules
        inventory = ProviderRegistry(entry_points=lambda: (EntryPoint(),)).inventory()
        assert [app.app_id for app in inventory.apps] == ["mockapp"]
        assert inventory.apps[0].state is ProviderState.AVAILABLE
        assert "nw_mock_provider.implementation" not in sys.modules
        assert "taichi" not in sys.modules
        """
    )


def test_descriptor_and_provider_caches_use_full_entry_point_identity(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    count_file = tmp_path / "loads.txt"
    monkeypatch.setenv("NW_CAPABILITIES_TEST_COUNT_FILE", str(count_file))
    entry = FakeEntryPoint(
        "mockapp",
        _registration,
        value="provider_targets:counted_registration",
    )
    registry = ProviderRegistry(entry_points=lambda: (entry,))

    registry.inventory()
    registry.inventory()
    registry.manifest("mockapp")
    registry.manifest("mockapp")

    # The descriptor is read once for the listing and once by the process that loads the
    # provider; the second manifest call reuses both.
    first = ["descriptor", "descriptor", "provider"]
    assert count_file.read_text(encoding="utf-8").splitlines() == first
    assert entry.load_calls == 0

    entry.version = "0.2.0"
    registry.inventory()
    registry.manifest("mockapp")

    assert count_file.read_text(encoding="utf-8").splitlines() == first * 2
    assert entry.load_calls == 0


def test_duplicate_app_ids_are_rejected_with_sorted_full_provenance() -> None:
    entries = (
        FakeEntryPoint(
            "mockapp",
            lambda: _registration(distribution="z-dist"),
            distribution="z-dist",
        ),
        FakeEntryPoint(
            "mockapp",
            lambda: _registration(distribution="a-dist"),
            distribution="a-dist",
        ),
    )
    registry = ProviderRegistry(entry_points=lambda: reversed(entries))

    with pytest.raises(DuplicateProviderIdError) as raised:
        registry.inventory()

    provenance = raised.value.error.details["distributions"]
    assert provenance == sorted(provenance)
    assert "a-dist==0.1.0" in provenance[0]
    assert "z-dist==0.1.0" in provenance[1]
    assert all("numerixweave.capability_providers:mockapp" in item for item in provenance)


def test_broken_incompatible_and_available_descriptors_are_isolated() -> None:
    entries = (
        FakeEntryPoint(
            "working",
            _registration,
            value="provider_targets:working_registration",
        ),
        FakeEntryPoint(
            "broken",
            RuntimeError("descriptor exploded"),
            "broken-dist",
            value="provider_targets:broken_registration",
        ),
        FakeEntryPoint(
            "future",
            _registration,
            distribution="future-dist",
            version="2.0.0",
            value="provider_targets:future_registration",
        ),
    )

    inventory = ProviderRegistry(entry_points=lambda: entries).inventory()

    assert [(app.app_id, app.state) for app in inventory.apps] == [
        ("broken", ProviderState.FAILED),
        ("future", ProviderState.INCOMPATIBLE),
        ("working", ProviderState.AVAILABLE),
    ]
    broken = inventory.apps[0]
    assert broken.error is not None
    assert broken.error.details["distribution"] == "broken-dist"
    assert broken.error.recovery_hints


def test_descriptor_guard_blocks_heavy_imports_and_marks_provider_failed() -> None:
    _run_isolated_registry_script(
        """
        import sys
        from types import SimpleNamespace

        from nw_capabilities.registry import ProviderRegistry, ProviderState

        class EntryPoint:
            name = "heavy"
            group = "numerixweave.capability_providers"
            value = "provider_targets:blocked_import_registration"
            dist = SimpleNamespace(name="heavy-dist", version="0.1.0")

        assert "taichi" not in sys.modules
        app = ProviderRegistry(entry_points=lambda: (EntryPoint(),)).inventory().apps[0]
        assert app.state is ProviderState.FAILED
        assert app.error is not None
        assert app.error.details["stage"] == "descriptor-load"
        assert "taichi" in app.error.message
        assert "taichi" not in sys.modules
        """,
        NW_CAPABILITIES_TEST_BLOCKED_IMPORT="taichi",
    )


def test_template_contract_is_uniform_across_all_app_providers() -> None:
    entries = (
        FakeEntryPoint(
            "tifem",
            _registration,
            distribution="nw-tifem",
            version="0.5.0",
            value="tifem_capability_descriptor:registration",
        ),
        FakeEntryPoint(
            "tifft",
            _registration,
            distribution="nw-tifft",
            value="tifft_capability_descriptor:registration",
        ),
        FakeEntryPoint(
            "tipf",
            _registration,
            distribution="nw-tipf",
            value="tipf_capability_descriptor:registration",
        ),
    )
    registry = ProviderRegistry(entry_points=lambda: entries)

    for app_id in ("tifem", "tifft", "tipf"):
        templates = registry.templates(app_id)
        assert templates, app_id
        assert {template.validation_status.value for template in templates} <= {
            "valid",
            "broken",
            "scaffolded",
        }
        assert all(isinstance(template.runnable, bool) for template in templates)
        assert all(template.runnable or template.diagnostics for template in templates)
        assert all(
            not ({"validation_status", "runnable", "diagnostics"} & set(template.model_extra or {}))
            for template in templates
        )


def test_every_application_gives_its_name_before_it_is_loaded() -> None:
    entries = tuple(
        FakeEntryPoint(
            app_id,
            _registration,
            distribution=f"nw-{app_id}",
            value=f"{app_id}_capability_descriptor:registration",
        )
        for app_id in ("tifem", "tifft", "tipf")
    )
    apps = ProviderRegistry(entry_points=lambda: entries).inventory().apps
    assert {app.app_id: app.label for app in apps} == {
        "tifem": "TiFEM",
        "tifft": "TiFFT",
        "tipf": "TiPF",
    }
    assert all(app.manifest is None for app in apps)


def test_descriptor_time_budget_classifies_slow_factories_as_failed() -> None:
    entry = FakeEntryPoint(
        "slow",
        _registration,
        distribution="slow-dist",
        value="provider_targets:delayed_side_effect_registration",
    )
    registry = ProviderRegistry(
        entry_points=lambda: (entry,),
        max_descriptor_seconds=0.005,
    )

    started = time.monotonic()
    app = registry.inventory().apps[0]
    elapsed = time.monotonic() - started

    assert app.state is ProviderState.FAILED
    assert app.error is not None
    assert app.error.details["stage"] == "descriptor-load"
    assert "time budget" in app.error.message
    assert elapsed < 0.1
