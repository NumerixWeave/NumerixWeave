"""App manifests, provider descriptors, and the installed-app inventory.

The inventory is where a client learns what exists, and it is deliberately
built so that degraded installations are describable *honestly*:

* an app whose provider failed to load is still listed, with an error envelope
  and no manifest — it does not silently disappear (design/02 §3);
* an app that can author but cannot run is ``authoring_only`` with a stated
  reason, not ``ready`` with a surprise at run time;
* two distributions claiming one app id is an install error, never a silent
  overwrite.

A client asks this inventory. It never infers installed apps from imports, file
paths, or source inspection (F6).
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from .capabilities import CapabilitySpec, SchemaRef
from .documents import SourceFormat
from .errors import ErrorCode, ErrorEnvelope, incompatible_major_code
from .versioning import DomainVersions, SemanticVersion, VersionDomain, is_incompatible_major

#: Entry-point group every provider distribution registers under (D-003).
PROVIDER_ENTRY_POINT_GROUP = "numerixweave.capability_providers"


class ProviderHealth(str, Enum):
    """Closed vocabulary."""

    OK = "ok"
    DEGRADED = "degraded"
    FAILED = "failed"


class ProviderState(str, Enum):
    """Import-light provider discovery state, independent of app readiness."""

    AVAILABLE = "available"
    DEGRADED = "degraded"
    INCOMPATIBLE = "incompatible"
    FAILED = "failed"


class AppStatus(str, Enum):
    """What a client may do with this app right now. Closed vocabulary."""

    #: Authoring and runs are both available.
    READY = "ready"
    #: Documents can be authored and validated; runs are not available here.
    AUTHORING_ONLY = "authoring_only"
    #: Known, but not confirmed ready; capabilities are unavailable or the
    #: implementation has deliberately not been loaded yet.
    DEGRADED = "degraded"
    #: The provider could not be loaded at all.
    UNAVAILABLE = "unavailable"


class ProviderDescriptor(BaseModel):
    """Which installed distribution provides an app, and under which contract."""

    model_config = ConfigDict(frozen=True, extra="allow")

    provider_id: str
    distribution: str
    distribution_version: str
    provider_api_version: SemanticVersion
    entry_point_group: str = PROVIDER_ENTRY_POINT_GROUP
    #: Provider build marker, echoed by renders and normalizations.
    revision: str = ""

    @field_validator("provider_id", "distribution", "distribution_version")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("a provider descriptor must name its id, distribution, and version")
        return value


class ProviderProvenance(BaseModel):
    """Installed distribution metadata that identifies one provider cache entry."""

    model_config = ConfigDict(frozen=True, extra="allow")

    distribution: str
    distribution_version: str
    entry_point_group: str
    entry_point_name: str
    entry_point_value: str


class AppManifest(BaseModel):
    """Everything a client needs to interpret an application generically."""

    model_config = ConfigDict(frozen=True, extra="allow")

    app_id: str
    title: str
    #: All six domain numbers, independently (D-014).
    versions: DomainVersions
    provider: ProviderDescriptor
    document_formats: tuple[SourceFormat, ...]
    #: The first entry is the primary schema and must match
    #: ``versions.document_schema``.
    document_schemas: tuple[SchemaRef, ...]
    capabilities: tuple[CapabilitySpec, ...] = ()
    description: str = ""
    authoring_profile_id: str = ""

    @field_validator("app_id", "title")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("a manifest must carry an app id and a title")
        return value

    @model_validator(mode="after")
    def _consistent(self) -> AppManifest:
        if not self.document_formats:
            raise ValueError("a manifest must declare at least one document format")
        if not self.document_schemas:
            raise ValueError("a manifest must declare at least one document schema")
        primary = self.document_schemas[0]
        if primary.version.as_tuple() != self.versions.document_schema.as_tuple():
            raise ValueError(
                "the primary document schema version must equal versions.document_schema "
                f"({primary.version} != {self.versions.document_schema})"
            )
        ids = [capability.id for capability in self.capabilities]
        if len(set(ids)) != len(ids):
            raise ValueError("capability ids must be unique within a manifest")
        return self

    def capability(self, capability_id: str) -> CapabilitySpec | None:
        for spec in self.capabilities:
            if spec.id == capability_id:
                return spec
        return None

    def supports(self, capability_id: str) -> bool:
        """Declared *and* available. Declaring a capability is not offering it."""
        spec = self.capability(capability_id)
        return spec is not None and spec.available

    @property
    def capability_ids(self) -> tuple[str, ...]:
        return tuple(spec.id for spec in self.capabilities)

    @property
    def schema_ids(self) -> tuple[str, ...]:
        return tuple(ref.schema_id for ref in self.document_schemas)


class InstalledApp(BaseModel):
    """One row of the inventory, including the rows that are bad news."""

    model_config = ConfigDict(frozen=True, extra="allow")

    app_id: str
    #: Name of the application for a reader. Known before the provider is loaded and after it
    #: failed; empty when the descriptor gave none, and a client then shows ``app_id``.
    label: str = ""
    status: AppStatus
    health: ProviderHealth = ProviderHealth.OK
    manifest: AppManifest | None = None
    #: User-facing explanation for anything short of ``ready``.
    reason: str = ""
    error: ErrorEnvelope | None = None
    # These optional fields are a compatible protocol-v1 extension. Existing
    # clients keep using the closed AppStatus vocabulary and ignore them via
    # extra="allow"; registry-aware clients can distinguish descriptor-only,
    # incompatible, and failed providers without treating them as ready.
    state: ProviderState | None = None
    descriptor: ProviderDescriptor | None = None
    provenance: ProviderProvenance | None = None

    @model_validator(mode="after")
    def _status_matches_payload(self) -> InstalledApp:
        if self.status is AppStatus.UNAVAILABLE:
            if self.error is None:
                raise ValueError("an unavailable app must carry the error that made it unavailable")
            return self
        if self.manifest is None:
            if (
                self.status is AppStatus.DEGRADED
                and self.state is ProviderState.AVAILABLE
                and self.descriptor is not None
                and self.provenance is not None
                and self.reason.strip()
            ):
                return self
            raise ValueError(f"status {self.status.value!r} requires a manifest")
        if self.manifest.app_id != self.app_id:
            raise ValueError("the manifest app id must match the inventory row")
        if self.status is AppStatus.DEGRADED and self.error is None and not self.reason.strip():
            raise ValueError("a degraded app must carry an error or a reason")
        if self.status is AppStatus.AUTHORING_ONLY and not self.reason.strip():
            raise ValueError("an authoring-only app must say why it cannot run")
        return self

    @property
    def can_author(self) -> bool:
        return self.manifest is not None and self.status is not AppStatus.UNAVAILABLE

    @property
    def can_run(self) -> bool:
        return self.manifest is not None and self.status in (AppStatus.READY, AppStatus.DEGRADED)


class AppInventory(BaseModel):
    """Everything discovered in one workspace environment."""

    model_config = ConfigDict(frozen=True, extra="allow")

    apps: tuple[InstalledApp, ...] = ()

    @field_validator("apps")
    @classmethod
    def _unique_app_ids(cls, value: tuple[InstalledApp, ...]) -> tuple[InstalledApp, ...]:
        ids = [app.app_id for app in value]
        duplicates = sorted({name for name in ids if ids.count(name) > 1})
        if duplicates:
            raise ValueError(
                f"duplicate app ids in one inventory: {duplicates}; a duplicate provider id is "
                "an install error, not a silent overwrite"
            )
        return value

    def app(self, app_id: str) -> InstalledApp | None:
        for installed in self.apps:
            if installed.app_id == app_id:
                return installed
        return None

    @property
    def ready(self) -> tuple[InstalledApp, ...]:
        return tuple(app for app in self.apps if app.status is AppStatus.READY)


def duplicate_provider_error(
    *, app_id: str, distributions: tuple[str, ...], producer_version: SemanticVersion
) -> ErrorEnvelope:
    """The install error two distributions claiming one app id must produce."""
    return ErrorEnvelope(
        code=ErrorCode.DUPLICATE_PROVIDER_ID,
        message=f"app id {app_id!r} is claimed by {len(distributions)} installed distributions",
        details={"app_id": app_id, "distributions": list(distributions)},
        producer_version=producer_version,
    )


def check_manifest_compatibility(
    manifest: AppManifest,
    required: DomainVersions,
    *,
    producer_version: SemanticVersion,
    domains: tuple[VersionDomain, ...] = tuple(VersionDomain),
) -> tuple[ErrorEnvelope, ...]:
    """One error envelope per domain whose major does not match.

    Each domain is checked on its own (D-014): a document-schema major mismatch
    does not condemn the protocol, and vice versa.
    """
    field_names = {
        VersionDomain.PROTOCOL: "protocol",
        VersionDomain.PROVIDER: "provider",
        VersionDomain.DOCUMENT_SCHEMA: "document_schema",
        VersionDomain.AUTHORING_PROFILE: "authoring_profile",
        VersionDomain.RUN_EVENT: "run_event",
        VersionDomain.WIDGET: "widget",
    }
    errors: list[ErrorEnvelope] = []
    for domain in domains:
        provided = manifest.versions.version_for(domain)
        wanted = required.version_for(domain)
        if not is_incompatible_major(provided, wanted):
            continue
        errors.append(
            ErrorEnvelope(
                code=incompatible_major_code(domain),
                message=(
                    f"{manifest.app_id} {domain.value} major {provided.major} is not compatible "
                    f"with the required major {wanted.major}"
                ),
                pointer=f"/versions/{field_names[domain]}",
                details={
                    "app_id": manifest.app_id,
                    "domain": domain.value,
                    "provided": str(provided),
                    "required": str(wanted),
                },
                producer_version=producer_version,
            )
        )
    return tuple(errors)
