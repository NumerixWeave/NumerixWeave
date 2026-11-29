"""Import-light TiPF capability-provider entry-point descriptor."""

from __future__ import annotations

from nw_capabilities.contracts import ProviderDescriptor, SemanticVersion
from nw_capabilities.provider import ProviderRegistration

_V1 = SemanticVersion(major=1, minor=0, patch=0)


def _load_provider() -> object:
    from tipf.capabilities.provider import TipfCapabilityProvider

    return TipfCapabilityProvider()


def registration() -> ProviderRegistration:
    """Return cheap distribution metadata and a lazy implementation factory."""
    return ProviderRegistration(
        app_id="tipf",
        descriptor=ProviderDescriptor(
            provider_id="tipf-capability-provider",
            distribution="nw-tipf",
            distribution_version="0.1.3",
            provider_api_version=_V1,
            revision="tipf-capability-provider-0.1.0",
        ),
        provider_factory=_load_provider,
    )


__all__ = ["registration"]
