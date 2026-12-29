"""Import-light entry-point discovery for capability providers.

Enumeration reads installed metadata only.  Descriptor discovery imports the
entry-point's deliberately small registration target, while implementation
loading remains a separate, selected-provider operation.  Failures are data:
one broken distribution produces one unavailable record rather than aborting
the whole inventory.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from importlib import metadata
from typing import Any

from .contracts import (
    PROVIDER_ENTRY_POINT_GROUP,
    ErrorCode,
    ErrorEnvelope,
    ProviderDescriptor,
    SemanticVersion,
    duplicate_provider_error,
    is_incompatible_major,
)
from .provider import ProviderRegistration, SimulationCapabilityProvider

_DISCOVERY_VERSION = SemanticVersion(major=1, minor=0, patch=0)


class DuplicateProviderIdError(ValueError):
    """Two installed distributions claim the same stable application id."""

    def __init__(self, app_id: str, distributions: tuple[str, ...]) -> None:
        self.app_id = app_id
        self.distributions = distributions
        self.error = duplicate_provider_error(
            app_id=app_id,
            distributions=distributions,
            producer_version=_DISCOVERY_VERSION,
        )
        joined = ", ".join(distributions)
        super().__init__(f"duplicate app id {app_id!r} is claimed by distributions: {joined}")


@dataclass(frozen=True)
class DiscoveredProvider:
    """A cheap provider record, including records whose descriptor failed."""

    app_id: str
    distribution: str
    distribution_version: str
    entry_point: str
    registration: ProviderRegistration | None = None
    error: ErrorEnvelope | None = None

    @property
    def available(self) -> bool:
        return self.registration is not None and self.error is None

    @property
    def incompatible(self) -> bool:
        return self.error is not None and self.error.code == ErrorCode.INCOMPATIBLE_PROVIDER_MAJOR

    @property
    def descriptor(self) -> ProviderDescriptor | None:
        return self.registration.descriptor if self.registration is not None else None

    @property
    def label(self) -> str:
        """The name the application gives itself; empty when its descriptor failed."""
        return self.registration.label if self.registration is not None else ""

    def load(self) -> ProviderLoadResult:
        return load_provider(self)


@dataclass(frozen=True)
class ProviderLoadResult:
    """Selected-provider result that contains implementation import failures."""

    app_id: str
    descriptor: ProviderDescriptor | None
    provider: SimulationCapabilityProvider | None = None
    error: ErrorEnvelope | None = None

    @property
    def available(self) -> bool:
        return self.provider is not None and self.error is None


def _distribution_identity(entry_point: Any) -> tuple[str, str]:
    distribution = getattr(entry_point, "dist", None)
    name = getattr(distribution, "name", "") or "<unknown-distribution>"
    version = getattr(distribution, "version", "") or "<unknown-version>"
    return str(name), str(version)


def _entry_point_sort_key(entry_point: Any) -> tuple[str, str, str]:
    distribution, _ = _distribution_identity(entry_point)
    return (
        str(getattr(entry_point, "name", "")),
        distribution,
        str(getattr(entry_point, "value", "")),
    )


def enumerate_provider_entry_points(
    entry_points: Iterable[Any] | None = None,
) -> tuple[Any, ...]:
    """Return provider entry-point metadata without loading any target."""
    if entry_points is None:
        installed = metadata.entry_points()
        if hasattr(installed, "select"):
            selected = installed.select(group=PROVIDER_ENTRY_POINT_GROUP)
        else:  # pragma: no cover - compatibility with Python 3.10 metadata API
            selected = installed.get(PROVIDER_ENTRY_POINT_GROUP, ())
    else:
        selected = (
            item
            for item in entry_points
            if getattr(item, "group", PROVIDER_ENTRY_POINT_GROUP) == PROVIDER_ENTRY_POINT_GROUP
        )
    return tuple(sorted(selected, key=_entry_point_sort_key))


def _failure_error(
    *,
    app_id: str,
    distribution: str,
    distribution_version: str,
    entry_point: str,
    stage: str,
    exception: Exception,
    producer_version: SemanticVersion = _DISCOVERY_VERSION,
) -> ErrorEnvelope:
    return ErrorEnvelope(
        code=ErrorCode.PROVIDER_DEGRADED,
        message=(f"provider {app_id!r} from {distribution!r} failed during {stage}: {exception}"),
        details={
            "app_id": app_id,
            "distribution": distribution,
            "distribution_version": distribution_version,
            "entry_point": entry_point,
            "stage": stage,
            "exception_type": type(exception).__name__,
        },
        producer_version=producer_version,
    )


def _load_registration(entry_point: Any) -> DiscoveredProvider:
    app_id = str(getattr(entry_point, "name", ""))
    distribution, distribution_version = _distribution_identity(entry_point)
    value = str(getattr(entry_point, "value", ""))
    try:
        factory = entry_point.load()
        if not callable(factory):
            raise TypeError("the entry-point target must be a descriptor factory")
        registration = factory()
        if not isinstance(registration, ProviderRegistration):
            raise TypeError("the descriptor factory must return ProviderRegistration")
        if registration.app_id != app_id:
            raise ValueError(
                f"entry-point name {app_id!r} does not match registration app id "
                f"{registration.app_id!r}"
            )
    except Exception as exception:
        return DiscoveredProvider(
            app_id=app_id,
            distribution=distribution,
            distribution_version=distribution_version,
            entry_point=value,
            error=_failure_error(
                app_id=app_id,
                distribution=distribution,
                distribution_version=distribution_version,
                entry_point=value,
                stage="descriptor-load",
                exception=exception,
            ),
        )
    return DiscoveredProvider(
        app_id=registration.app_id,
        distribution=distribution,
        distribution_version=distribution_version,
        entry_point=value,
        registration=registration,
    )


def _raise_on_collisions(records: tuple[DiscoveredProvider, ...]) -> None:
    claims: dict[str, list[str]] = {}
    for record in records:
        claims.setdefault(record.app_id, []).append(record.distribution)
    duplicates = sorted(
        app_id for app_id, distributions in claims.items() if len(distributions) > 1
    )
    if duplicates:
        app_id = duplicates[0]
        raise DuplicateProviderIdError(app_id, tuple(sorted(claims[app_id])))


def _classify_compatibility(
    record: DiscoveredProvider,
    required_provider_api_version: SemanticVersion,
) -> DiscoveredProvider:
    descriptor = record.descriptor
    if descriptor is None or not is_incompatible_major(
        descriptor.provider_api_version, required_provider_api_version
    ):
        return record
    error = ErrorEnvelope(
        code=ErrorCode.INCOMPATIBLE_PROVIDER_MAJOR,
        message=(
            f"provider {record.app_id!r} API major {descriptor.provider_api_version.major} "
            f"is incompatible with required major {required_provider_api_version.major}"
        ),
        details={
            "app_id": record.app_id,
            "distribution": record.distribution,
            "provided": str(descriptor.provider_api_version),
            "required": str(required_provider_api_version),
        },
        producer_version=_DISCOVERY_VERSION,
    )
    return DiscoveredProvider(
        app_id=record.app_id,
        distribution=record.distribution,
        distribution_version=record.distribution_version,
        entry_point=record.entry_point,
        registration=record.registration,
        error=error,
    )


def discover_provider_descriptors(
    entry_points: Iterable[Any] | None = None,
    *,
    required_provider_api_version: SemanticVersion = _DISCOVERY_VERSION,
) -> tuple[DiscoveredProvider, ...]:
    """Load only cheap registrations and return deterministic provider records."""
    records = tuple(
        _classify_compatibility(_load_registration(entry_point), required_provider_api_version)
        for entry_point in enumerate_provider_entry_points(entry_points)
    )
    _raise_on_collisions(records)
    return records


def discover_providers(
    entry_points: Iterable[Any] | None = None,
    *,
    required_provider_api_version: SemanticVersion = _DISCOVERY_VERSION,
) -> tuple[DiscoveredProvider, ...]:
    """Short public name for descriptor-only discovery.

    Despite the name, this function never constructs provider implementations.
    Call :func:`load_provider` for the selected record.
    """
    return discover_provider_descriptors(
        entry_points,
        required_provider_api_version=required_provider_api_version,
    )


def find_provider(records: Iterable[DiscoveredProvider], app_id: str) -> DiscoveredProvider | None:
    """Return one discovered app without guessing or falling back to another."""
    return next((record for record in records if record.app_id == app_id), None)


def load_provider(record: DiscoveredProvider) -> ProviderLoadResult:
    """Load one selected implementation and contain its failure in the result."""
    if not record.available:
        return ProviderLoadResult(
            app_id=record.app_id,
            descriptor=record.descriptor,
            error=record.error,
        )
    try:
        provider = record.registration.load()
    except Exception as exception:
        return ProviderLoadResult(
            app_id=record.app_id,
            descriptor=record.descriptor,
            error=_failure_error(
                app_id=record.app_id,
                distribution=record.distribution,
                distribution_version=record.distribution_version,
                entry_point=record.entry_point,
                stage="implementation-load",
                exception=exception,
                producer_version=record.registration.descriptor.provider_api_version,
            ),
        )
    return ProviderLoadResult(
        app_id=record.app_id,
        descriptor=record.descriptor,
        provider=provider,
    )


def load_provider_by_app_id(
    records: Iterable[DiscoveredProvider], app_id: str
) -> ProviderLoadResult:
    """Select by stable id and represent an unknown id as unavailable data."""
    record = find_provider(records, app_id)
    if record is not None:
        return load_provider(record)
    return ProviderLoadResult(
        app_id=app_id,
        descriptor=None,
        error=ErrorEnvelope(
            code=ErrorCode.CAPABILITY_UNAVAILABLE,
            message=f"no installed capability provider claims app id {app_id!r}",
            details={"app_id": app_id, "stage": "provider-selection"},
            producer_version=_DISCOVERY_VERSION,
        ),
    )


__all__ = [
    "DiscoveredProvider",
    "DuplicateProviderIdError",
    "ProviderLoadResult",
    "discover_provider_descriptors",
    "discover_providers",
    "enumerate_provider_entry_points",
    "find_provider",
    "load_provider",
    "load_provider_by_app_id",
]
