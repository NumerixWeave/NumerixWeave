"""Importable hostile entry-point targets for provider-boundary tests."""

from __future__ import annotations

import os
import time
from pathlib import Path

from nw_capabilities.contracts import ProviderDescriptor, SemanticVersion
from nw_capabilities.provider import ProviderRegistration

V1 = SemanticVersion(major=1, minor=0, patch=0)
V2 = SemanticVersion(major=2, minor=0, patch=0)


def _load_mock_provider() -> object:
    from nw_mock_provider.implementation import MockProvider

    return MockProvider()


def _registration(
    app_id: str,
    distribution: str,
    version: str = "0.1.0",
    *,
    provider_api_version: SemanticVersion = V1,
    provider_factory: object = _load_mock_provider,
    label: str = "",
) -> ProviderRegistration:
    return ProviderRegistration(
        app_id=app_id,
        descriptor=ProviderDescriptor(
            provider_id=f"{app_id}-provider",
            distribution=distribution,
            distribution_version=version,
            provider_api_version=provider_api_version,
        ),
        provider_factory=provider_factory,  # type: ignore[arg-type]
        label=label,
    )


def working_registration() -> ProviderRegistration:
    return _registration("working", "nw-mock-provider")


def future_registration() -> ProviderRegistration:
    return _registration(
        "future",
        "future-dist",
        "2.0.0",
        provider_api_version=V2,
        label="Future application",
    )


def broken_registration() -> ProviderRegistration:
    raise RuntimeError("descriptor exploded")


def blocked_import_registration() -> ProviderRegistration:
    blocked_root = os.environ["NW_CAPABILITIES_TEST_BLOCKED_IMPORT"]
    __import__(blocked_root)
    return _registration("heavy", "heavy-dist")


def delayed_side_effect_registration() -> ProviderRegistration:
    time.sleep(0.2)
    Path(os.environ["NW_CAPABILITIES_TEST_SIDE_EFFECT"]).write_text(
        "descriptor survived timeout",
        encoding="utf-8",
    )
    return _registration("slow", "slow-dist")


def counted_registration() -> ProviderRegistration:
    path = Path(os.environ["NW_CAPABILITIES_TEST_COUNT_FILE"])
    with path.open("a", encoding="utf-8") as stream:
        stream.write("descriptor\n")
    return _registration("mockapp", "nw-mock-provider", provider_factory=_counted_provider)


def _counted_provider() -> object:
    path = Path(os.environ["NW_CAPABILITIES_TEST_COUNT_FILE"])
    with path.open("a", encoding="utf-8") as stream:
        stream.write("provider\n")
    return _load_mock_provider()


def _crashing_provider() -> object:
    raise RuntimeError("implementation exploded")


def crashing_provider_registration() -> ProviderRegistration:
    return _registration(
        "mockapp",
        "nw-mock-provider",
        provider_factory=_crashing_provider,
        label="Mock application",
    )


def local_factory_registration() -> ProviderRegistration:
    def local_factory() -> object:
        return _load_mock_provider()

    return _registration("local", "local-dist", provider_factory=local_factory)
