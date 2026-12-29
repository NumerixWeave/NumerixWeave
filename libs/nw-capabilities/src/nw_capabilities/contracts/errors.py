"""PV-3 wire error envelope and compatibility-error taxonomy.

Every failure uses :class:`ErrorEnvelope`. Named codes are strings so a
compatible-minor producer may introduce a new code without breaking older
consumers. This module names the taxonomy; it does not implement document
lifecycle, discovery, or the HTTP server.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .pointers import validate_json_pointer
from .versioning import SemanticVersion, VersionDomain


class ErrorCode:
    """Wire ``code`` values for the compatibility-error taxonomy."""

    INCOMPATIBLE_PROTOCOL_MAJOR = "incompatible_protocol_major"
    INCOMPATIBLE_WIDGET_MAJOR = "incompatible_widget_major"
    INCOMPATIBLE_PROVIDER_MAJOR = "incompatible_provider_major"
    PROVIDER_DEGRADED = "provider_degraded"
    DUPLICATE_PROVIDER_ID = "duplicate_provider_id"
    # Added by C1-2/C1-3 for the three remaining version domains and for the
    # operation/run surface. New codes are a compatible-minor change (codes are
    # strings, and an older consumer treats an unknown code as an opaque error).
    INCOMPATIBLE_DOCUMENT_SCHEMA_MAJOR = "incompatible_document_schema_major"
    INCOMPATIBLE_AUTHORING_PROFILE_MAJOR = "incompatible_authoring_profile_major"
    INCOMPATIBLE_RUN_EVENT_MAJOR = "incompatible_run_event_major"
    CAPABILITY_UNAVAILABLE = "capability_unavailable"
    RUN_FAILED = "run_failed"
    #: The provider works and refuses this document; ``details["diagnostics"]`` says why.
    DOCUMENT_REFUSED = "document_refused"
    #: The provider works, but this document cannot run; ``details.diagnostics`` say why.
    RUN_REFUSED = "run_refused"
    RUN_OPTIONS_INVALID = "run_options_invalid"
    RUN_OPTIONS_UNSUPPORTED = "run_options_unsupported"
    #: Valid options that this machine cannot serve; the message is the reason in the
    #: run options descriptor.
    RUN_OPTION_UNAVAILABLE = "run_option_unavailable"


#: Codes that must stop a client *before* it opens or edits a document
#: (design/02 §3). This is the gate a client asks "may I open this?", so it
#: names every major mismatch that makes opening unsafe, not only the three the
#: frozen sentence enumerates:
#:
#: * document-schema — the document must be migrated first. The migration path
#:   already refuses with ``UNSUPPORTED`` and no document
#:   (:func:`nw_capabilities.contracts.migrations.refuse_incompatible_major`);
#:   leaving the code out of this set let a client take the helper's word for it
#:   and open the document anyway.
#: * authoring-profile — a major mismatch means wrong pages, wrong widgets and
#:   wrong patch targets, which is a mutation risk, not a display glitch.
#:
#: Run-event majors are *not* here: they block starting a run, not opening a
#: document. See :func:`fails_before_run`.
_FAIL_BEFORE_DOCUMENT_MUTATION = frozenset(
    {
        ErrorCode.INCOMPATIBLE_PROTOCOL_MAJOR,
        ErrorCode.INCOMPATIBLE_WIDGET_MAJOR,
        ErrorCode.INCOMPATIBLE_PROVIDER_MAJOR,
        ErrorCode.INCOMPATIBLE_DOCUMENT_SCHEMA_MAJOR,
        ErrorCode.INCOMPATIBLE_AUTHORING_PROFILE_MAJOR,
    }
)

#: Codes that must stop a client before it *starts a run*. A run-event major
#: mismatch means the client cannot read the stream it is about to be sent.
#: Protocol and provider majors are here too: a helper named "fails before run"
#: that answered ``False`` for an incompatible protocol major would be the same
#: trap this set exists to close.
_FAIL_BEFORE_RUN = frozenset(
    {
        ErrorCode.INCOMPATIBLE_RUN_EVENT_MAJOR,
        ErrorCode.INCOMPATIBLE_PROTOCOL_MAJOR,
        ErrorCode.INCOMPATIBLE_PROVIDER_MAJOR,
    }
)

_INCOMPATIBLE_MAJOR_CODES = {
    VersionDomain.PROTOCOL: ErrorCode.INCOMPATIBLE_PROTOCOL_MAJOR,
    VersionDomain.PROVIDER: ErrorCode.INCOMPATIBLE_PROVIDER_MAJOR,
    VersionDomain.DOCUMENT_SCHEMA: ErrorCode.INCOMPATIBLE_DOCUMENT_SCHEMA_MAJOR,
    VersionDomain.AUTHORING_PROFILE: ErrorCode.INCOMPATIBLE_AUTHORING_PROFILE_MAJOR,
    VersionDomain.RUN_EVENT: ErrorCode.INCOMPATIBLE_RUN_EVENT_MAJOR,
    VersionDomain.WIDGET: ErrorCode.INCOMPATIBLE_WIDGET_MAJOR,
}


def incompatible_major_code(domain: VersionDomain) -> str:
    """The wire code for an incompatible major in one version domain."""
    return _INCOMPATIBLE_MAJOR_CODES[domain]


class RecoveryHint(BaseModel):
    """A machine-readable recovery suggestion."""

    model_config = ConfigDict(frozen=True, extra="allow")

    action: str
    message: str = ""


class ErrorEnvelope(BaseModel):
    """Stable failure envelope: code, message, pointer, details, producer, hints."""

    model_config = ConfigDict(frozen=True, extra="allow")

    code: str
    message: str
    pointer: str = ""
    details: dict[str, Any] = Field(default_factory=dict)
    producer_version: SemanticVersion
    recovery_hints: tuple[RecoveryHint, ...] = ()

    @field_validator("pointer")
    @classmethod
    def _pointer_is_json_pointer(cls, value: str) -> str:
        return validate_json_pointer(value)


def fails_before_document_mutation(code: str) -> bool:
    """True when a client must refuse to open or edit the document.

    Ask this before parsing, evaluating, rendering, or patching. It is not the
    gate for starting a run — see :func:`fails_before_run`.
    """
    return code in _FAIL_BEFORE_DOCUMENT_MUTATION


def fails_before_run(code: str) -> bool:
    """True when a client must refuse to start a run.

    Separate from :func:`fails_before_document_mutation` because the two gates
    genuinely differ: a run-event major mismatch does not stop the user editing
    a document, and a widget major mismatch does not stop a run.
    """
    return code in _FAIL_BEFORE_RUN


def is_per_app_degradation(code: str) -> bool:
    """One crashing provider degrades that app record only."""
    return code == ErrorCode.PROVIDER_DEGRADED


def is_install_error(code: str) -> bool:
    """Duplicate provider ids are an install error, not a silent overwrite."""
    return code == ErrorCode.DUPLICATE_PROVIDER_ID
