"""Document lifecycle: recognize → parse → evaluate → render.

The authored document is the only editable truth. ``normalized`` is a provider
output that must always be attributable to the provider revision that produced
it, and it is addressed separately (:class:`DocumentRole`) so a client can
never quietly start editing it — the second principal risk C1-2 exists to
close. Migration lives in :mod:`nw_capabilities.contracts.migrations`.

D-007 is the reason there are two independent answers in
:class:`EvaluationResult`: ``valid`` says whether the document is structurally
a document of this schema; ``ui_state`` says whether each option is actually
supported at runtime. Neither one implies the other.

D-013: recognition is content-based and explains itself through ``reasons``.
No document is required to grow a top-level ``app:`` discriminator.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .diagnostics import Diagnostic, Severity, SuggestedFix, has_blocking_diagnostics
from .pointers import resolve_pointer, validate_json_pointer
from .versioning import SemanticVersion

#: Default minimum score gap between the top two recognition candidates below
#: which the service must ask the user instead of guessing.
DEFAULT_AMBIGUITY_THRESHOLD = 0.15


class SourceFormat(str, Enum):
    """Document formats. An application takes only those in its ``document_formats``."""

    YAML = "yaml"
    JSON = "json"


class DocumentRole(str, Enum):
    """Which of the two documents in an envelope a pointer addresses."""

    AUTHORED = "authored"
    NORMALIZED = "normalized"


class RecognitionConfidence(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


class SupportState(str, Enum):
    """Runtime support for one option in one document (D-007).

    Distinct from :class:`~nw_capabilities.contracts.capabilities.SupportMaturity`,
    which describes a capability across all documents.
    """

    SUPPORTED = "supported"
    EXPERIMENTAL = "experimental"
    UNAVAILABLE = "unavailable"
    UNSUPPORTED = "unsupported"


class RenderProfile(str, Enum):
    """How much of the document a canonical render writes back out."""

    #: Only what the user authored, normalized in place.
    MINIMAL = "minimal"
    #: The provider's canonical form: ordered, commented, defaults resolved.
    CANONICAL = "canonical"
    #: Every effective value, including defaults the user never typed.
    EXPANDED = "expanded"


class DocumentSource(BaseModel):
    """Where the authored bytes came from. ``path`` is empty for an unsaved buffer."""

    model_config = ConfigDict(frozen=True, extra="allow")

    format: SourceFormat
    path: str = ""
    byte_length: int | None = Field(default=None, ge=0)
    sha256: str = ""


class DocumentEnvelope(BaseModel):
    """One document, in both of its forms, with its identity attached."""

    model_config = ConfigDict(frozen=True, extra="allow")

    app_id: str
    schema_id: str
    #: The ``document-schema`` domain version this document is expressed in.
    schema_version: SemanticVersion
    #: Exactly what the user's file parses to. The only editable truth.
    authored: Any
    #: Provider-normalized form, or ``None`` when nothing has normalized it yet.
    normalized: Any = None
    source: DocumentSource | None = None
    #: Which provider build produced ``normalized``. Required whenever it exists.
    provider_revision: str = ""

    @field_validator("app_id", "schema_id")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("a document envelope must name its app and schema")
        return value

    @model_validator(mode="after")
    def _normalization_is_attributable(self) -> DocumentEnvelope:
        if self.normalized is not None and not self.provider_revision.strip():
            raise ValueError(
                "a normalized document must name the provider_revision that produced it"
            )
        return self

    @property
    def has_normalized(self) -> bool:
        return self.normalized is not None

    def document_for(self, role: DocumentRole = DocumentRole.AUTHORED) -> Any:
        if role is DocumentRole.NORMALIZED:
            if self.normalized is None:
                raise ValueError("this envelope carries no normalized document")
            return self.normalized
        return self.authored

    def resolve(
        self,
        pointer: str,
        role: DocumentRole = DocumentRole.AUTHORED,
        **kwargs: Any,
    ) -> Any:
        """Resolve an RFC 6901 pointer against one of the two documents."""
        return resolve_pointer(self.document_for(role), pointer, **kwargs)


class RecognitionCandidate(BaseModel):
    """One provider's claim on a set of bytes, with its reasons."""

    model_config = ConfigDict(frozen=True, extra="allow")

    app_id: str
    provider_id: str
    score: float = Field(ge=0.0, le=1.0)
    confidence: RecognitionConfidence
    #: Why this provider thinks so. Never empty — a claim without a reason is a guess.
    reasons: tuple[str, ...]
    schema_id: str = ""
    schema_version: SemanticVersion | None = None

    @field_validator("reasons")
    @classmethod
    def _reasons_are_present(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if not value or not all(reason.strip() for reason in value):
            raise ValueError("a recognition candidate must state at least one non-empty reason")
        return value


class RecognitionResult(BaseModel):
    """Ranked candidates plus an explicit ambiguity rule."""

    model_config = ConfigDict(frozen=True, extra="allow")

    candidates: tuple[RecognitionCandidate, ...] = ()
    ambiguity_threshold: float = Field(default=DEFAULT_AMBIGUITY_THRESHOLD, ge=0.0, le=1.0)

    @field_validator("candidates")
    @classmethod
    def _ranked(cls, value: tuple[RecognitionCandidate, ...]) -> tuple[RecognitionCandidate, ...]:
        scores = [candidate.score for candidate in value]
        if scores != sorted(scores, reverse=True):
            raise ValueError("recognition candidates must be ordered by descending score")
        if len({candidate.provider_id for candidate in value}) != len(value):
            raise ValueError("each provider may claim a document once")
        return value

    @property
    def best(self) -> RecognitionCandidate | None:
        return self.candidates[0] if self.candidates else None

    @property
    def margin(self) -> float:
        """Score gap between the top two candidates. ``1.0`` when only one claims it."""
        if not self.candidates:
            return 0.0
        if len(self.candidates) == 1:
            return 1.0
        return self.candidates[0].score - self.candidates[1].score

    @property
    def is_recognized(self) -> bool:
        return bool(self.candidates)

    @property
    def is_ambiguous(self) -> bool:
        """True when the client must ask the user rather than pick the top score."""
        return len(self.candidates) > 1 and self.margin < self.ambiguity_threshold


class ParseResult(BaseModel):
    """Bytes → envelope, or diagnostics explaining why not."""

    model_config = ConfigDict(frozen=True, extra="allow")

    ok: bool
    document: DocumentEnvelope | None = None
    diagnostics: tuple[Diagnostic, ...] = ()

    @model_validator(mode="after")
    def _outcome_matches_payload(self) -> ParseResult:
        if self.ok and self.document is None:
            raise ValueError("a successful parse must carry a document envelope")
        if not self.ok and not has_blocking_diagnostics(self.diagnostics):
            raise ValueError("a failed parse must carry at least one error diagnostic")
        return self


class UiStateRef(BaseModel):
    """Resolved support state for one location in one document (D-007).

    Anything other than ``supported`` needs a user-facing reason — the same rule
    the capability contract applies to unavailable capabilities.
    """

    model_config = ConfigDict(frozen=True, extra="allow")

    pointer: str
    state: SupportState
    reason: str = ""
    enabled: bool = True
    visible: bool = True

    @field_validator("pointer")
    @classmethod
    def _pointer_is_json_pointer(cls, value: str) -> str:
        return validate_json_pointer(value)

    @model_validator(mode="after")
    def _degraded_states_explain_themselves(self) -> UiStateRef:
        if self.state is not SupportState.SUPPORTED and not self.reason.strip():
            raise ValueError(f"state {self.state.value!r} requires a user-facing reason")
        return self


class EvaluationResult(BaseModel):
    """Structural validity, runtime support, and how to fix what is wrong."""

    model_config = ConfigDict(frozen=True, extra="allow")

    #: Structural validity against the JSON Schema. Not a statement about support.
    valid: bool
    document: DocumentEnvelope
    diagnostics: tuple[Diagnostic, ...] = ()
    suggested_fixes: tuple[SuggestedFix, ...] = ()
    ui_state: tuple[UiStateRef, ...] = ()

    @model_validator(mode="after")
    def _invalid_documents_say_why(self) -> EvaluationResult:
        if not self.valid and not has_blocking_diagnostics(self.diagnostics):
            raise ValueError("an invalid document must carry at least one error diagnostic")
        return self

    @property
    def unsupported_pointers(self) -> tuple[str, ...]:
        return tuple(
            ref.pointer for ref in self.ui_state if ref.state is not SupportState.SUPPORTED
        )

    def diagnostics_at(self, pointer: str) -> tuple[Diagnostic, ...]:
        return tuple(item for item in self.diagnostics if item.pointer == pointer)

    @property
    def blocking_diagnostics(self) -> tuple[Diagnostic, ...]:
        return tuple(item for item in self.diagnostics if item.severity is Severity.ERROR)


class RenderResult(BaseModel):
    """Provider-rendered document text.

    Both ``profile`` and ``provider_revision`` are required: a client that
    writes this text to disk must be able to say which profile and which
    provider build produced it (D-009 — clients never emit application YAML
    from their own templates).
    """

    model_config = ConfigDict(frozen=True, extra="allow")

    profile: RenderProfile
    provider_revision: str
    format: SourceFormat
    text: str
    lossless: bool = True
    warnings: tuple[Diagnostic, ...] = ()

    @field_validator("provider_revision")
    @classmethod
    def _attributable(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("a render must name the provider revision that produced it")
        return value

    @model_validator(mode="after")
    def _lossy_renders_warn(self) -> RenderResult:
        if not self.lossless and not self.warnings:
            raise ValueError("a lossy render must carry at least one warning")
        return self
