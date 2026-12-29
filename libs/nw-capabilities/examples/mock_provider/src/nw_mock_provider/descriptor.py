"""Cheap entry-point target for the reference provider."""

from __future__ import annotations

from nw_capabilities.contracts import ProviderDescriptor, SemanticVersion
from nw_capabilities.provider import ProviderRegistration

_V1 = SemanticVersion(major=1, minor=0, patch=0)


def _load_provider() -> object:
    from .implementation import MockProvider

    return MockProvider()


def registration() -> ProviderRegistration:
    return ProviderRegistration(
        app_id="mockapp",
        descriptor=ProviderDescriptor(
            provider_id="mockapp-provider",
            distribution="nw-mock-provider",
            distribution_version="0.1.0",
            provider_api_version=_V1,
            revision="mockapp-provider-0.1.0",
        ),
        provider_factory=_load_provider,
        label="Mock application",
    )


def conformance_fixture() -> object:
    from .implementation import make_conformance_fixture

    return make_conformance_fixture()
