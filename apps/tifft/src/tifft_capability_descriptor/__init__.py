"""Import-light TiFFT capability-provider entry point: ``registration()``.

Must not import tifft, Taichi or Torch; the provider is loaded lazily on selection.
"""

from __future__ import annotations

from importlib import metadata

from nw_capabilities.contracts import ProviderDescriptor, SemanticVersion
from nw_capabilities.provider import ProviderRegistration

# Minor version 1 added run options.
_PROVIDER_API_VERSION = SemanticVersion(major=1, minor=1, patch=0)


def _distribution_version() -> str:
    """The installed version, as ``tifft.__version__``; reading it does not import tifft."""
    try:
        return metadata.version("nw-tifft")
    except metadata.PackageNotFoundError:
        return "0+unknown"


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
            distribution_version=_distribution_version(),
            provider_api_version=_PROVIDER_API_VERSION,
            revision="tifft-capability-provider-0.1.0",
        ),
        provider_factory=_load_provider,
        label="TiFFT",
    )


__all__ = ["registration"]
