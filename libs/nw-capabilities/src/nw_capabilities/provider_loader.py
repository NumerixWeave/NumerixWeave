"""Guarded, identity-keyed loading for capability-provider entry points."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from threading import RLock
from typing import Any

from .contracts import (
    ErrorCode,
    ErrorEnvelope,
    ProviderDescriptor,
    RecoveryHint,
    SemanticVersion,
    is_incompatible_major,
)
from .discovery import DiscoveredProvider, ProviderLoadResult
from .provider import ProviderRegistration

PROVIDER_API_VERSION = SemanticVersion(major=1, minor=0, patch=0)
# Each descriptor loads in a fresh Python process, so the measured time includes
# interpreter start-up, which alone can take about half a second on a loaded machine or a
# network file system. The budget only has to catch a descriptor that hangs.
DEFAULT_DESCRIPTOR_TIME_BUDGET_SECONDS = 30.0
DEFAULT_BLOCKED_DESCRIPTOR_IMPORTS = frozenset({"taichi", "torch", "tifem", "tifft", "tipf"})


@dataclass(frozen=True, order=True)
class EntryPointIdentity:
    """Cache identity derived exclusively from installed package metadata."""

    distribution: str
    distribution_version: str
    group: str
    name: str
    value: str

    @classmethod
    def from_entry_point(cls, entry_point: Any) -> EntryPointIdentity:
        distribution = getattr(entry_point, "dist", None)
        return cls(
            distribution=str(getattr(distribution, "name", "") or "<unknown-distribution>"),
            distribution_version=str(getattr(distribution, "version", "") or "<unknown-version>"),
            group=str(getattr(entry_point, "group", "")),
            name=str(getattr(entry_point, "name", "")),
            value=str(getattr(entry_point, "value", "")),
        )

    @property
    def provenance(self) -> str:
        return (
            f"{self.distribution}=={self.distribution_version} "
            f"[{self.group}:{self.name} -> {self.value}]"
        )


class DescriptorTimeBudgetError(TimeoutError):
    """A descriptor did not complete within the descriptor time budget."""


class DescriptorProbeError(RuntimeError):
    """A contained descriptor subprocess rejected or failed its target."""


def _resolve_provider_factory(module_name: str, qualname: str) -> Any:
    factory: Any = importlib.import_module(module_name)
    for segment in qualname.split("."):
        factory = getattr(factory, segment)
    if not callable(factory):
        raise TypeError("the contained provider factory reference is not callable")
    return factory


def _probe_environment() -> dict[str, str]:
    environment = os.environ.copy()
    paths = tuple(dict.fromkeys(os.path.abspath(path or os.getcwd()) for path in sys.path))
    environment["PYTHONPATH"] = os.pathsep.join(paths)
    return environment


def _load_registration_under_guard(
    identity: EntryPointIdentity,
    *,
    max_seconds: float,
    blocked_import_roots: frozenset[str],
) -> ProviderRegistration:
    specification = {
        "name": identity.name,
        "value": identity.value,
        "group": identity.group,
        "blocked_import_roots": sorted(blocked_import_roots),
    }
    started = time.monotonic()
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "nw_capabilities.provider_probe",
            json.dumps(specification, sort_keys=True, separators=(",", ":")),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_probe_environment(),
    )
    try:
        stdout, stderr = process.communicate(timeout=max_seconds)
    except subprocess.TimeoutExpired as exception:
        # Descriptor code is untrusted at this boundary. Kill rather than
        # offering a graceful signal handler more execution time, then wait so
        # no code in the timed-out process can run after this method returns.
        process.kill()
        process.communicate()
        elapsed = time.monotonic() - started
        raise DescriptorTimeBudgetError(
            f"descriptor load exceeded its {max_seconds:.3f}s time budget ({elapsed:.3f}s elapsed)"
        ) from exception
    elapsed = time.monotonic() - started
    if elapsed > max_seconds:
        raise DescriptorTimeBudgetError(
            f"descriptor load exceeded its {max_seconds:.3f}s time budget ({elapsed:.3f}s elapsed)"
        )
    try:
        payload = json.loads(stdout)
    except (json.JSONDecodeError, TypeError) as exception:
        message = stderr.strip() or stdout.strip() or "descriptor subprocess returned no result"
        raise DescriptorProbeError(message) from exception
    if process.returncode != 0 or not payload.get("ok"):
        exception_type = payload.get("exception_type", "DescriptorProbeError")
        message = payload.get("message", stderr.strip() or "descriptor subprocess failed")
        raise DescriptorProbeError(f"{exception_type}: {message}")

    descriptor = ProviderDescriptor.model_validate(payload["descriptor"])
    module_name = str(payload["provider_factory_module"])
    qualname = str(payload["provider_factory_qualname"])

    def load_selected_provider() -> Any:
        return _resolve_provider_factory(module_name, qualname)()

    return ProviderRegistration(
        app_id=str(payload["app_id"]),
        descriptor=descriptor,
        provider_factory=load_selected_provider,
    )


def _failure_error(
    identity: EntryPointIdentity,
    *,
    stage: str,
    exception: Exception,
    producer_version: SemanticVersion = PROVIDER_API_VERSION,
) -> ErrorEnvelope:
    return ErrorEnvelope(
        code=ErrorCode.PROVIDER_DEGRADED,
        message=(
            f"provider {identity.name!r} from {identity.distribution!r} "
            f"failed during {stage}: {exception}"
        ),
        details={
            "app_id": identity.name,
            "distribution": identity.distribution,
            "distribution_version": identity.distribution_version,
            "entry_point_group": identity.group,
            "entry_point_name": identity.name,
            "entry_point": identity.value,
            "stage": stage,
            "exception_type": type(exception).__name__,
        },
        producer_version=producer_version,
        recovery_hints=(
            RecoveryHint(
                action="repair_provider_installation",
                message=(
                    f"Repair or reinstall {identity.distribution}=="
                    f"{identity.distribution_version}, then restart the capability service."
                ),
            ),
        ),
    )


def _incompatible_error(
    identity: EntryPointIdentity,
    descriptor: ProviderDescriptor,
    required: SemanticVersion,
) -> ErrorEnvelope:
    return ErrorEnvelope(
        code=ErrorCode.INCOMPATIBLE_PROVIDER_MAJOR,
        message=(
            f"provider {identity.name!r} API major {descriptor.provider_api_version.major} "
            f"is incompatible with required major {required.major}"
        ),
        details={
            "app_id": identity.name,
            "distribution": identity.distribution,
            "distribution_version": identity.distribution_version,
            "entry_point_group": identity.group,
            "entry_point_name": identity.name,
            "entry_point": identity.value,
            "provided": str(descriptor.provider_api_version),
            "required": str(required),
        },
        producer_version=PROVIDER_API_VERSION,
        recovery_hints=(
            RecoveryHint(
                action="install_compatible_provider",
                message=f"Install a {identity.distribution} release for provider API major {required.major}.",
            ),
        ),
    )


class ProviderLoader:
    """Own descriptor/provider caches and contain every provider-side failure."""

    def __init__(
        self,
        *,
        required_provider_api_version: SemanticVersion = PROVIDER_API_VERSION,
        max_descriptor_seconds: float = DEFAULT_DESCRIPTOR_TIME_BUDGET_SECONDS,
        blocked_descriptor_imports: frozenset[str] = DEFAULT_BLOCKED_DESCRIPTOR_IMPORTS,
    ) -> None:
        if max_descriptor_seconds < 0:
            raise ValueError("max_descriptor_seconds must be non-negative")
        self.required_provider_api_version = required_provider_api_version
        self.max_descriptor_seconds = max_descriptor_seconds
        self.blocked_descriptor_imports = blocked_descriptor_imports
        self._descriptor_cache: dict[EntryPointIdentity, DiscoveredProvider] = {}
        self._provider_cache: dict[EntryPointIdentity, ProviderLoadResult] = {}
        self._runtime_errors: dict[EntryPointIdentity, ErrorEnvelope] = {}
        self._lock = RLock()

    def load_descriptor(self, entry_point: Any) -> tuple[EntryPointIdentity, DiscoveredProvider]:
        identity = EntryPointIdentity.from_entry_point(entry_point)
        with self._lock:
            cached = self._descriptor_cache.get(identity)
            if cached is not None:
                return identity, cached
            try:
                registration = _load_registration_under_guard(
                    identity,
                    max_seconds=self.max_descriptor_seconds,
                    blocked_import_roots=self.blocked_descriptor_imports,
                )
                if registration.app_id != identity.name:
                    raise ValueError(
                        f"entry-point name {identity.name!r} does not match registration "
                        f"app id {registration.app_id!r}"
                    )
            except Exception as exception:
                record = DiscoveredProvider(
                    app_id=identity.name,
                    distribution=identity.distribution,
                    distribution_version=identity.distribution_version,
                    entry_point=identity.value,
                    error=_failure_error(
                        identity,
                        stage="descriptor-load",
                        exception=exception,
                    ),
                )
            else:
                error = None
                if is_incompatible_major(
                    registration.descriptor.provider_api_version,
                    self.required_provider_api_version,
                ):
                    error = _incompatible_error(
                        identity,
                        registration.descriptor,
                        self.required_provider_api_version,
                    )
                record = DiscoveredProvider(
                    app_id=identity.name,
                    distribution=identity.distribution,
                    distribution_version=identity.distribution_version,
                    entry_point=identity.value,
                    registration=registration,
                    error=error,
                )
            self._descriptor_cache[identity] = record
            return identity, record

    def load_provider(
        self,
        identity: EntryPointIdentity,
        record: DiscoveredProvider,
    ) -> ProviderLoadResult:
        if not record.available:
            return ProviderLoadResult(
                app_id=record.app_id,
                descriptor=record.descriptor,
                error=record.error,
            )
        with self._lock:
            cached = self._provider_cache.get(identity)
            if cached is not None:
                return cached
            try:
                provider = record.registration.load()
            except Exception as exception:
                result = ProviderLoadResult(
                    app_id=record.app_id,
                    descriptor=record.descriptor,
                    error=_failure_error(
                        identity,
                        stage="implementation-load",
                        exception=exception,
                        producer_version=record.registration.descriptor.provider_api_version,
                    ),
                )
            else:
                result = ProviderLoadResult(
                    app_id=record.app_id,
                    descriptor=record.descriptor,
                    provider=provider,
                )
            self._provider_cache[identity] = result
            return result

    def cached_error(self, identity: EntryPointIdentity) -> ErrorEnvelope | None:
        with self._lock:
            runtime_error = self._runtime_errors.get(identity)
            if runtime_error is not None:
                return runtime_error
            loaded = self._provider_cache.get(identity)
            return loaded.error if loaded is not None else None

    def record_runtime_failure(
        self,
        identity: EntryPointIdentity,
        *,
        stage: str,
        exception: Exception,
        producer_version: SemanticVersion,
    ) -> ErrorEnvelope:
        error = _failure_error(
            identity,
            stage=stage,
            exception=exception,
            producer_version=producer_version,
        )
        with self._lock:
            self._runtime_errors[identity] = error
        return error


__all__ = [
    "DEFAULT_BLOCKED_DESCRIPTOR_IMPORTS",
    "DEFAULT_DESCRIPTOR_TIME_BUDGET_SECONDS",
    "PROVIDER_API_VERSION",
    "DescriptorProbeError",
    "DescriptorTimeBudgetError",
    "EntryPointIdentity",
    "ProviderLoader",
]
