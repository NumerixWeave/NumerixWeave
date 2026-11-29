"""Dynamic provider registry with lazy application metadata access."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, TypeVar

from pydantic import BaseModel

from .contracts import (
    AppInventory,
    AppManifest,
    AppStatus,
    AuthoringProfile,
    Catalog,
    ErrorCode,
    ErrorEnvelope,
    InstalledApp,
    ProviderHealth,
    ProviderProvenance,
    ProviderState,
    RecoveryHint,
    SchemaBundle,
    SemanticVersion,
    Template,
)
from .discovery import (
    DiscoveredProvider,
    DuplicateProviderIdError,
    enumerate_provider_entry_points,
)
from .provider import SimulationCapabilityProvider
from .provider_loader import (
    DEFAULT_DESCRIPTOR_TIME_BUDGET_SECONDS,
    PROVIDER_API_VERSION,
    EntryPointIdentity,
    ProviderLoader,
)
from .provider_runtime import ProviderInvocationTarget

_ModelT = TypeVar("_ModelT", bound=BaseModel)

_JSON_SCHEMA_TYPES = frozenset(
    {"array", "boolean", "integer", "null", "number", "object", "string"}
)
_SCHEMA_MAPS = frozenset({"$defs", "dependentSchemas", "patternProperties", "properties"})
_SCHEMA_VALUES = frozenset(
    {
        "additionalProperties",
        "contains",
        "else",
        "if",
        "items",
        "not",
        "propertyNames",
        "then",
        "unevaluatedItems",
        "unevaluatedProperties",
    }
)
_SCHEMA_ARRAYS = frozenset({"allOf", "anyOf", "oneOf", "prefixItems"})

# Compatibility aliases for B1-3 callers. The models themselves are the shared
# protocol contracts; the server no longer owns a divergent inventory schema.
ProviderSummary = InstalledApp
ProviderInventory = AppInventory


class UnknownAppError(LookupError):
    def __init__(self, error: ErrorEnvelope) -> None:
        self.error = error
        super().__init__(error.message)


class ProviderUnavailableError(RuntimeError):
    def __init__(self, error: ErrorEnvelope) -> None:
        self.error = error
        super().__init__(error.message)


@dataclass(frozen=True)
class _RegistryEntry:
    identity: EntryPointIdentity
    record: DiscoveredProvider


def unknown_app_error(app_id: str) -> ErrorEnvelope:
    """Build the one wire-stable unknown-app failure used by every app route."""
    return ErrorEnvelope(
        code=ErrorCode.CAPABILITY_UNAVAILABLE,
        message=f"no installed capability provider claims app id {app_id!r}",
        details={"app_id": app_id, "stage": "provider-selection"},
        producer_version=PROVIDER_API_VERSION,
        recovery_hints=(
            RecoveryHint(
                action="install_provider",
                message=f"Install a capability provider that claims app id {app_id!r}.",
            ),
        ),
    )


def _validate_json_schema_node(node: Any, pointer: str = "") -> None:
    """Validate the structural core of a Draft 2020-12 schema without I/O."""
    if isinstance(node, bool):
        return
    if not isinstance(node, dict):
        raise ValueError(f"JSON Schema at {pointer or '/'} must be an object or boolean")
    for keyword in ("$id", "$ref", "$schema"):
        if keyword in node and not isinstance(node[keyword], str):
            raise ValueError(f"JSON Schema keyword {keyword!r} must be a string")
    declared_type = node.get("type")
    if declared_type is not None:
        types = (declared_type,) if isinstance(declared_type, str) else declared_type
        if (
            not isinstance(types, (list, tuple))
            or not types
            or not all(isinstance(item, str) and item in _JSON_SCHEMA_TYPES for item in types)
            or len(set(types)) != len(types)
        ):
            raise ValueError(f"JSON Schema at {pointer or '/'} has an invalid type vocabulary")
    required = node.get("required")
    if required is not None and (
        not isinstance(required, list)
        or not all(isinstance(item, str) for item in required)
        or len(set(required)) != len(required)
    ):
        raise ValueError(f"JSON Schema at {pointer}/required has invalid required names")
    enum = node.get("enum")
    if enum is not None and (not isinstance(enum, list) or not enum):
        raise ValueError(f"JSON Schema at {pointer or '/enum'} must contain enum choices")

    for keyword in _SCHEMA_MAPS:
        children = node.get(keyword)
        if children is None:
            continue
        if not isinstance(children, dict):
            raise ValueError(f"JSON Schema keyword {keyword!r} must be an object")
        for key, child in children.items():
            _validate_json_schema_node(child, f"{pointer}/{keyword}/{key}")
    for keyword in _SCHEMA_VALUES:
        if keyword in node:
            _validate_json_schema_node(node[keyword], f"{pointer}/{keyword}")
    for keyword in _SCHEMA_ARRAYS:
        children = node.get(keyword)
        if children is None:
            continue
        if not isinstance(children, list):
            raise ValueError(f"JSON Schema keyword {keyword!r} must be an array")
        for index, child in enumerate(children):
            _validate_json_schema_node(child, f"{pointer}/{keyword}/{index}")


def _validated_schema_bundle(bundle: SchemaBundle) -> SchemaBundle:
    validated = SchemaBundle.model_validate(
        bundle.model_dump(mode="python", round_trip=True, warnings=False)
    )
    _validate_json_schema_node(validated.root)
    return validated


class ProviderRegistry:
    """Enumerate metadata on demand and load only a selected app implementation."""

    def __init__(
        self,
        *,
        entry_points: Callable[[], Iterable[Any]] | None = None,
        required_provider_api_version: SemanticVersion = PROVIDER_API_VERSION,
        max_descriptor_seconds: float = DEFAULT_DESCRIPTOR_TIME_BUDGET_SECONDS,
    ) -> None:
        self._entry_points_source = entry_points
        self._loader = ProviderLoader(
            required_provider_api_version=required_provider_api_version,
            max_descriptor_seconds=max_descriptor_seconds,
        )

    def _entry_points(self) -> tuple[Any, ...]:
        if self._entry_points_source is None:
            return enumerate_provider_entry_points()
        return enumerate_provider_entry_points(self._entry_points_source())

    @staticmethod
    def _reject_duplicates(identities: tuple[EntryPointIdentity, ...]) -> None:
        claims: dict[str, list[EntryPointIdentity]] = {}
        for identity in identities:
            claims.setdefault(identity.name, []).append(identity)
        duplicate_ids = sorted(app_id for app_id, items in claims.items() if len(items) > 1)
        if not duplicate_ids:
            return
        app_id = duplicate_ids[0]
        provenance = tuple(sorted(item.provenance for item in claims[app_id]))
        error = DuplicateProviderIdError(app_id, provenance)
        error.error = error.error.model_copy(
            update={
                "recovery_hints": (
                    RecoveryHint(
                        action="remove_duplicate_provider",
                        message=(
                            f"Keep exactly one installed provider for app id {app_id!r}; "
                            "the conflicting entry points are listed in details.distributions."
                        ),
                    ),
                )
            }
        )
        raise error

    def _snapshot(self) -> tuple[_RegistryEntry, ...]:
        entry_points = self._entry_points()
        identities = tuple(EntryPointIdentity.from_entry_point(item) for item in entry_points)
        self._reject_duplicates(identities)
        return tuple(
            _RegistryEntry(*self._loader.load_descriptor(entry_point))
            for entry_point in entry_points
        )

    def inventory(self) -> AppInventory:
        summaries: list[InstalledApp] = []
        for entry in self._snapshot():
            record = entry.record
            cached_error = self._loader.cached_error(entry.identity)
            if record.incompatible:
                state = ProviderState.INCOMPATIBLE
                error = record.error
                status = AppStatus.UNAVAILABLE
                health = ProviderHealth.FAILED
                reason = "Provider API major is incompatible with this capability service."
            elif record.descriptor is None:
                state = ProviderState.FAILED
                error = record.error
                status = AppStatus.UNAVAILABLE
                health = ProviderHealth.FAILED
                reason = "Provider descriptor discovery failed."
            elif cached_error is not None:
                state = ProviderState.DEGRADED
                error = cached_error
                status = AppStatus.UNAVAILABLE
                health = ProviderHealth.DEGRADED
                reason = "Provider implementation or metadata loading failed."
            else:
                state = ProviderState.AVAILABLE
                error = None
                status = AppStatus.DEGRADED
                health = ProviderHealth.OK
                reason = "Provider descriptor is available; implementation has not been loaded."
            summaries.append(
                InstalledApp(
                    app_id=record.app_id,
                    status=status,
                    health=health,
                    state=state,
                    provenance=ProviderProvenance(
                        distribution=entry.identity.distribution,
                        distribution_version=entry.identity.distribution_version,
                        entry_point_group=entry.identity.group,
                        entry_point_name=entry.identity.name,
                        entry_point_value=entry.identity.value,
                    ),
                    descriptor=record.descriptor,
                    reason=reason,
                    error=error,
                )
            )
        return AppInventory(apps=tuple(summaries))

    def _resolve(self, app_id: str) -> _RegistryEntry:
        for entry in self._snapshot():
            if entry.record.app_id == app_id:
                return entry
        raise UnknownAppError(unknown_app_error(app_id))

    def _provider(self, entry: _RegistryEntry) -> SimulationCapabilityProvider:
        loaded = self._loader.load_provider(entry.identity, entry.record)
        if loaded.provider is None:
            if loaded.error is None:  # pragma: no cover - defensive invariant
                raise RuntimeError("an unavailable provider result must carry an error")
            raise ProviderUnavailableError(loaded.error)
        return loaded.provider

    def _invoke(self, app_id: str, method_name: str) -> tuple[_RegistryEntry, Any]:
        entry = self._resolve(app_id)
        try:
            value = getattr(self._provider(entry), method_name)()
        except (UnknownAppError, ProviderUnavailableError):
            raise
        except Exception as exception:
            descriptor = entry.record.descriptor
            producer_version = (
                descriptor.provider_api_version if descriptor is not None else PROVIDER_API_VERSION
            )
            error = self._loader.record_runtime_failure(
                entry.identity,
                stage=f"metadata-{method_name}",
                exception=exception,
                producer_version=producer_version,
            )
            raise ProviderUnavailableError(error) from exception
        return entry, value

    def invocation_target(self, app_id: str) -> ProviderInvocationTarget:
        """Resolve selected-provider metadata without loading its implementation."""
        entry = self._resolve(app_id)
        if not entry.record.available:
            if entry.record.error is None:  # pragma: no cover - defensive invariant
                raise RuntimeError("an unavailable provider record must carry an error")
            raise ProviderUnavailableError(entry.record.error)
        descriptor = entry.record.descriptor
        if descriptor is None:  # pragma: no cover - guarded by record.available
            raise RuntimeError("an available provider record must carry a descriptor")
        return ProviderInvocationTarget(
            app_id=app_id,
            provider_id=descriptor.provider_id,
            entry_point_group=entry.identity.group,
            entry_point_name=entry.identity.name,
            entry_point_value=entry.identity.value,
        )

    def record_runtime_failure(
        self,
        app_id: str,
        method_name: str,
        exception: Exception,
    ) -> ErrorEnvelope:
        """Record one contained runtime failure using registry provenance."""
        entry = self._resolve(app_id)
        descriptor = entry.record.descriptor
        producer_version = (
            descriptor.provider_api_version if descriptor is not None else PROVIDER_API_VERSION
        )
        return self._loader.record_runtime_failure(
            entry.identity,
            stage=f"runtime-{method_name}",
            exception=exception,
            producer_version=producer_version,
        )

    def _model(self, app_id: str, method_name: str, model: type[_ModelT]) -> _ModelT:
        entry, value = self._invoke(app_id, method_name)
        if isinstance(value, model):
            return value
        error = self._loader.record_runtime_failure(
            entry.identity,
            stage=f"metadata-{method_name}",
            exception=TypeError(f"{method_name}() must return {model.__name__}"),
            producer_version=entry.record.descriptor.provider_api_version,
        )
        raise ProviderUnavailableError(error)

    def _models(
        self,
        app_id: str,
        method_name: str,
        model: type[_ModelT],
    ) -> tuple[_ModelT, ...]:
        entry, value = self._invoke(app_id, method_name)
        if isinstance(value, tuple) and all(isinstance(item, model) for item in value):
            return value
        error = self._loader.record_runtime_failure(
            entry.identity,
            stage=f"metadata-{method_name}",
            exception=TypeError(f"{method_name}() must return tuple[{model.__name__}, ...]"),
            producer_version=entry.record.descriptor.provider_api_version,
        )
        raise ProviderUnavailableError(error)

    def manifest(self, app_id: str) -> AppManifest:
        manifest = self._model(app_id, "manifest", AppManifest)
        if manifest.app_id != app_id:
            entry = self._resolve(app_id)
            error = self._loader.record_runtime_failure(
                entry.identity,
                stage="metadata-manifest",
                exception=ValueError(
                    f"manifest app id {manifest.app_id!r} does not match selected app {app_id!r}"
                ),
                producer_version=entry.record.descriptor.provider_api_version,
            )
            raise ProviderUnavailableError(error)
        return manifest

    def schemas(self, app_id: str) -> tuple[SchemaBundle, ...]:
        bundles = self._models(app_id, "schemas", SchemaBundle)
        try:
            return tuple(_validated_schema_bundle(bundle) for bundle in bundles)
        except Exception as exception:
            entry = self._resolve(app_id)
            error = self._loader.record_runtime_failure(
                entry.identity,
                stage="metadata-schemas",
                exception=exception,
                producer_version=entry.record.descriptor.provider_api_version,
            )
            raise ProviderUnavailableError(error) from exception

    def presentation(self, app_id: str) -> AuthoringProfile:
        profile = self._model(app_id, "authoring_profile", AuthoringProfile)
        if profile.app_id != app_id:
            entry = self._resolve(app_id)
            error = self._loader.record_runtime_failure(
                entry.identity,
                stage="metadata-authoring_profile",
                exception=ValueError(
                    f"authoring profile app id {profile.app_id!r} does not match selected "
                    f"app {app_id!r}"
                ),
                producer_version=entry.record.descriptor.provider_api_version,
            )
            raise ProviderUnavailableError(error)
        return profile

    def templates(self, app_id: str) -> tuple[Template, ...]:
        return self._models(app_id, "templates", Template)

    def catalogs(self, app_id: str) -> tuple[Catalog, ...]:
        return self._models(app_id, "catalogs", Catalog)


__all__ = [
    "ProviderInventory",
    "ProviderProvenance",
    "ProviderRegistry",
    "ProviderState",
    "ProviderSummary",
    "ProviderUnavailableError",
    "UnknownAppError",
    "unknown_app_error",
]
