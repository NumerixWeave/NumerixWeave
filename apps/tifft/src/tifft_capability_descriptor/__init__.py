"""Import-light TiFFT capability-provider entry point: ``registration()``.

Must not import tifft, Taichi or Torch; the provider is loaded lazily on selection.
"""

from __future__ import annotations

from nw_capabilities.contracts import ProviderDescriptor, SemanticVersion
from nw_capabilities.provider import ProviderRegistration

_V1 = SemanticVersion(major=1, minor=0, patch=0)


def _load_provider() -> object:
    from tifft.capabilities.provider import TifftCapabilityProvider

    return TifftCapabilityProvider()


def registration() -> ProviderRegistration:
    """Return cheap distribution metadata and a lazy provider factory."""
    return ProviderRegistration(
        app_id="tifft",
        descriptor=ProviderDescriptor(
            provider_id="tifft-capability-provider",
            distribution="nw-tifft",
            distribution_version="0.3.1",
            provider_api_version=_V1,
            revision="tifft-capability-provider-0.1.0",
        ),
        provider_factory=_load_provider,
    )


__all__ = ["registration"]
