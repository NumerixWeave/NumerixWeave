"""Import-light TiFEM capability-provider entry-point descriptor.

Lives outside :mod:`tifem` so discovery imports neither TiFEM nor Taichi; the
provider is imported only when ``_load_provider`` is called.
"""

from __future__ import annotations

from importlib import metadata

from nw_capabilities.contracts import ProviderDescriptor, SemanticVersion
from nw_capabilities.provider import ProviderRegistration

# Minor version 1 added run options.
_PROVIDER_API_VERSION = SemanticVersion(major=1, minor=1, patch=0)


def _distribution_version() -> str:
    """The installed version, as ``tifem.__version__``; reading it does not import tifem."""
    try:
        return metadata.version("nw-tifem")
    except metadata.PackageNotFoundError:
        return "0+unknown"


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
            distribution_version=_distribution_version(),
            provider_api_version=_PROVIDER_API_VERSION,
            revision="tifem-capability-provider-0.4.0",
        ),
        provider_factory=_load_provider,
        label="TiFEM",
    )


__all__ = ["registration"]
