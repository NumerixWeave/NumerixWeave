"""Independent semantic versions for the six capability domains (D-014 / PV-2).

Unknown compatible-minor fields are allowed (``extra='allow'``) and remain
present through JSON round-trips. :func:`is_incompatible_major` detects a major
mismatch; :mod:`nw_capabilities.contracts.errors` decides which gate that
mismatch closes, because it differs per domain.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class VersionDomain(str, Enum):
    """The six independently versioned domains. Never one coupled number."""

    PROTOCOL = "protocol"
    PROVIDER = "provider"
    DOCUMENT_SCHEMA = "document-schema"
    AUTHORING_PROFILE = "authoring-profile"
    RUN_EVENT = "run-event"
    WIDGET = "widget"


# Stable aliases matching the design vocabulary.
PROTOCOL = VersionDomain.PROTOCOL
PROVIDER = VersionDomain.PROVIDER
DOCUMENT_SCHEMA = VersionDomain.DOCUMENT_SCHEMA
AUTHORING_PROFILE = VersionDomain.AUTHORING_PROFILE
RUN_EVENT = VersionDomain.RUN_EVENT
WIDGET = VersionDomain.WIDGET


class SemanticVersion(BaseModel):
    """A three-part semantic version. Domains never share this object."""

    model_config = ConfigDict(frozen=True, extra="allow")

    major: int = Field(ge=0)
    minor: int = Field(ge=0)
    patch: int = Field(default=0, ge=0)

    def as_tuple(self) -> tuple[int, int, int]:
        return (self.major, self.minor, self.patch)

    def __str__(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"

    @classmethod
    def parse(cls, text: str) -> SemanticVersion:
        parts = text.strip().split(".")
        if len(parts) not in (2, 3) or not all(p.isdigit() for p in parts):
            raise ValueError(f"expected MAJOR.MINOR or MAJOR.MINOR.PATCH, got {text!r}")
        major, minor = int(parts[0]), int(parts[1])
        patch = int(parts[2]) if len(parts) == 3 else 0
        return cls(major=major, minor=minor, patch=patch)


class CompatibilityRange(BaseModel):
    """Inclusive-min range for one domain.

    A provided version is compatible when it shares ``min_inclusive.major``,
    is at least ``min_inclusive``, and (if set) is strictly below
    ``max_exclusive``. A missing ``max_exclusive`` is open-ended inside that
    major. Different majors are never in range.
    """

    model_config = ConfigDict(frozen=True, extra="allow")

    domain: VersionDomain
    min_inclusive: SemanticVersion
    max_exclusive: SemanticVersion | None = None

    @model_validator(mode="after")
    def _ordered(self) -> CompatibilityRange:
        if self.max_exclusive is not None and (
            self.max_exclusive.as_tuple() <= self.min_inclusive.as_tuple()
        ):
            raise ValueError("max_exclusive must be greater than min_inclusive")
        return self

    def contains(self, version: SemanticVersion) -> bool:
        if version.major != self.min_inclusive.major:
            return False
        if version.as_tuple() < self.min_inclusive.as_tuple():
            return False
        return not (
            self.max_exclusive is not None and version.as_tuple() >= self.max_exclusive.as_tuple()
        )


class DomainVersions(BaseModel):
    """All six domain versions, stored as separate fields on purpose.

    Bumping one field must not require bumping the others. There is no
    combined version field.
    """

    model_config = ConfigDict(frozen=True, extra="allow")

    protocol: SemanticVersion
    provider: SemanticVersion
    document_schema: SemanticVersion
    authoring_profile: SemanticVersion
    run_event: SemanticVersion
    widget: SemanticVersion

    def version_for(self, domain: VersionDomain) -> SemanticVersion:
        return {
            VersionDomain.PROTOCOL: self.protocol,
            VersionDomain.PROVIDER: self.provider,
            VersionDomain.DOCUMENT_SCHEMA: self.document_schema,
            VersionDomain.AUTHORING_PROFILE: self.authoring_profile,
            VersionDomain.RUN_EVENT: self.run_event,
            VersionDomain.WIDGET: self.widget,
        }[domain]

    def replace_domain(self, domain: VersionDomain, version: SemanticVersion) -> DomainVersions:
        """Return a copy with exactly one domain changed."""
        field = {
            VersionDomain.PROTOCOL: "protocol",
            VersionDomain.PROVIDER: "provider",
            VersionDomain.DOCUMENT_SCHEMA: "document_schema",
            VersionDomain.AUTHORING_PROFILE: "authoring_profile",
            VersionDomain.RUN_EVENT: "run_event",
            VersionDomain.WIDGET: "widget",
        }[domain]
        return self.model_copy(update={field: version})

    def compatibility(self, required: DomainVersions) -> dict[VersionDomain, bool]:
        """Independently check each domain against ``required``."""
        return {
            domain: is_compatible_minor(self.version_for(domain), required.version_for(domain))
            for domain in VersionDomain
        }


def is_incompatible_major(provided: SemanticVersion, required: SemanticVersion) -> bool:
    """True when the two majors differ. Says nothing about which gate closes.

    Which action a mismatch blocks depends on the *domain*, not on this
    comparison: a document-schema, authoring-profile, or widget major stops
    the document being opened; a run-event major stops a run starting;
    protocol and provider majors stop both. Ask
    :func:`~nw_capabilities.contracts.errors.fails_before_document_mutation` or
    :func:`~nw_capabilities.contracts.errors.fails_before_run` with the code
    from :func:`~nw_capabilities.contracts.errors.incompatible_major_code`.
    """
    return provided.major != required.major


def is_compatible_minor(provided: SemanticVersion, required: SemanticVersion) -> bool:
    """True when majors match. Minor and patch may differ independently."""
    return not is_incompatible_major(provided, required)
