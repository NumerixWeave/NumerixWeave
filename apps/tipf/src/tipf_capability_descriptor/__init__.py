"""Import-light TiPF capability-provider entry-point descriptor."""

from __future__ import annotations

from importlib import metadata

from nw_capabilities.contracts import ProviderDescriptor, SemanticVersion
from nw_capabilities.provider import ProviderRegistration

# Minor version 1 added run options.
_PROVIDER_API_VERSION = SemanticVersion(major=1, minor=1, patch=0)


def _distribution_version() -> str:
    """The installed version, as ``tipf.__version__``; reading it does not import tipf."""
    try:
        return metadata.version("nw-tipf")
    except metadata.PackageNotFoundError:
        return "0+unknown"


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
            distribution_version=_distribution_version(),
            provider_api_version=_PROVIDER_API_VERSION,
            revision="tipf-capability-provider-0.1.0",
        ),
        provider_factory=_load_provider,
        label="TiPF",
    )


__all__ = ["registration"]
