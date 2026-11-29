"""Document migration between document-schema versions.

Three rules, all enforced by validators rather than documentation:

* **Exact versions.** ``from_version`` and ``to_version`` are required and are
  compared against the migrated envelope. A migration that will not say what it
  migrated between cannot be constructed.
* **No silent identity change.** If the app id changes, the migration must say
  why. Renaming an application out from under a document is allowed; doing it
  quietly is not.
* **Loss is announced.** A migration that drops authored content must carry at
  least one warning.

An incompatible document-schema major is refused (``UNSUPPORTED``) with an
error envelope and no document — the fail-before-mutation rule from design/02
§3, applied to the one domain that legitimately migrates instead of failing
outright.
"""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from .diagnostics import Diagnostic
from .documents import DocumentEnvelope
from .errors import ErrorCode, ErrorEnvelope, RecoveryHint
from .patches import JsonPatch
from .versioning import SemanticVersion, is_incompatible_major


class MigrationOutcome(str, Enum):
    """Closed vocabulary."""

    #: Already at the target version; nothing was touched.
    UNCHANGED = "unchanged"
    #: The document was migrated; ``document`` holds the result.
    MIGRATED = "migrated"
    #: The provider will not migrate this document; ``error`` says why.
    UNSUPPORTED = "unsupported"


class MigrationResult(BaseModel):
    """The outcome of one migration attempt."""

    model_config = ConfigDict(frozen=True, extra="allow")

    outcome: MigrationOutcome
    from_app_id: str
    to_app_id: str
    from_version: SemanticVersion
    to_version: SemanticVersion
    #: Required whenever ``from_app_id`` and ``to_app_id`` differ.
    identity_change_reason: str = ""
    document: DocumentEnvelope | None = None
    #: The edit as a reviewable patch against the authored document, when the
    #: provider can express it that way.
    patch: JsonPatch | None = None
    warnings: tuple[Diagnostic, ...] = ()
    lossless: bool = True
    error: ErrorEnvelope | None = None

    @field_validator("from_app_id", "to_app_id")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("a migration must name both the source and target app id")
        return value

    @model_validator(mode="after")
    def _identity_change_is_declared(self) -> MigrationResult:
        if self.from_app_id != self.to_app_id and not self.identity_change_reason.strip():
            raise ValueError(
                "a migration must not silently change app identity: "
                f"{self.from_app_id!r} -> {self.to_app_id!r} requires identity_change_reason"
            )
        return self

    @model_validator(mode="after")
    def _outcome_matches_payload(self) -> MigrationResult:
        if self.outcome is MigrationOutcome.UNCHANGED:
            if self.from_version.as_tuple() != self.to_version.as_tuple():
                raise ValueError("an unchanged migration must report identical from/to versions")
            if self.from_app_id != self.to_app_id:
                raise ValueError("an unchanged migration must not change app identity")
            if self.patch is not None and len(self.patch) > 0:
                raise ValueError("an unchanged migration must not carry patch operations")
            if not self.lossless:
                raise ValueError("an unchanged migration cannot be lossy")
        elif self.outcome is MigrationOutcome.MIGRATED:
            if self.document is None:
                raise ValueError("a completed migration must carry the migrated document")
            unchanged_version = self.from_version.as_tuple() == self.to_version.as_tuple()
            if unchanged_version and self.from_app_id == self.to_app_id:
                raise ValueError(
                    "a completed migration must change the schema version or the app identity"
                )
            if self.document.schema_version.as_tuple() != self.to_version.as_tuple():
                raise ValueError(
                    "the migrated document must carry to_version as its schema version"
                )
            if self.document.app_id != self.to_app_id:
                raise ValueError("the migrated document must carry to_app_id as its app id")
        elif self.outcome is MigrationOutcome.UNSUPPORTED:
            if self.document is not None:
                raise ValueError("a refused migration must not return a document")
            if self.error is None:
                raise ValueError("a refused migration must carry an error envelope")
        if not self.lossless and not self.warnings:
            raise ValueError("a lossy migration must carry at least one warning")
        return self

    @property
    def changed(self) -> bool:
        return self.outcome is MigrationOutcome.MIGRATED


def refuse_incompatible_major(
    *,
    app_id: str,
    from_version: SemanticVersion,
    to_version: SemanticVersion,
    producer_version: SemanticVersion,
    message: str = "",
) -> MigrationResult:
    """Build the standard refusal for a document-schema major the provider cannot cross.

    Returns ``UNSUPPORTED`` with no document, so nothing is opened or mutated.
    """
    if not is_incompatible_major(from_version, to_version):
        raise ValueError(
            f"{from_version} and {to_version} share a major — this is not an incompatible-major "
            "refusal"
        )
    return MigrationResult(
        outcome=MigrationOutcome.UNSUPPORTED,
        from_app_id=app_id,
        to_app_id=app_id,
        from_version=from_version,
        to_version=to_version,
        error=ErrorEnvelope(
            code=ErrorCode.INCOMPATIBLE_DOCUMENT_SCHEMA_MAJOR,
            message=message
            or (
                f"{app_id} document-schema major {from_version.major} cannot be migrated to "
                f"major {to_version.major} by this provider"
            ),
            details={
                "app_id": app_id,
                "from_version": str(from_version),
                "to_version": str(to_version),
            },
            producer_version=producer_version,
            recovery_hints=(
                RecoveryHint(
                    action="install-compatible-provider",
                    message=f"install a provider that supports document-schema "
                    f"major {to_version.major}",
                ),
            ),
        ),
    )
