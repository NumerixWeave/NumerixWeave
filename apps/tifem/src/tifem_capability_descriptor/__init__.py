"""Import-light TiFEM capability-provider entry-point descriptor.

Lives outside :mod:`tifem` so discovery imports neither TiFEM nor Taichi; the
provider is imported only when ``_load_provider`` is called.
"""

from __future__ import annotations

from nw_capabilities.contracts import ProviderDescriptor, SemanticVersion
from nw_capabilities.provider import ProviderRegistration

_V1 = SemanticVersion(major=1, minor=0, patch=0)


def _load_provider() -> object:
    from tifem.capabilities.provider import TifemCapabilityProvider

    return TifemCapabilityProvider()


def registration() -> ProviderRegistration:
    """Return cheap installed-distribution metadata and a lazy provider factory."""
    return ProviderRegistration(
        app_id="tifem",
        descriptor=ProviderDescriptor(
            provider_id="tifem-capability-provider",
            distribution="nw-tifem",
            distribution_version="0.8.0",
            provider_api_version=_V1,
            revision="tifem-capability-provider-0.4.0",
        ),
        provider_factory=_load_provider,
    )


__all__ = ["registration"]
