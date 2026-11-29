"""Diagnostics and machine-applicable suggested fixes.

Two rules make the rest of the document lifecycle honest:

* **Every diagnostic points at the authored document.** ``pointer`` addresses
  what the user can actually edit. When a diagnostic was produced against the
  normalized form, ``normalized_pointer`` records where it was found and
  ``pointer`` records where the user must fix it. A provider that cannot map it
  back leaves ``pointer`` empty rather than pointing the user at a document
  they do not own (design/01 §3, D-009).
* **A suggested fix is a patch, not a promise.** It carries an executable JSON
  Patch a client can apply verbatim, and a title a reviewer can read without
  applying anything.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .patches import JsonPatch
from .pointers import validate_json_pointer


class Severity(str, Enum):
    """Closed vocabulary: a client must handle every member, so adding one is a major."""

    ERROR = "error"
    WARNING = "warning"
    INFO = "info"
    HINT = "hint"


class DiagnosticSource(str, Enum):
    """Who produced it. D-007 lives here: schema validity is not runtime support."""

    SCHEMA = "schema"
    PROVIDER = "provider"
    MIGRATION = "migration"
    SERVICE = "service"


class SourceSpan(BaseModel):
    """1-based line/column span in the *authored* source text."""

    model_config = ConfigDict(frozen=True, extra="allow")

    start_line: int = Field(ge=1)
    start_column: int = Field(ge=1)
    end_line: int = Field(ge=1)
    end_column: int = Field(ge=1)

    @model_validator(mode="after")
    def _ordered(self) -> SourceSpan:
        if (self.end_line, self.end_column) < (self.start_line, self.start_column):
            raise ValueError("span end must not precede span start")
        return self


class SuggestedFix(BaseModel):
    """A machine-applicable, independently reviewable fix.

    ``patch`` always targets the **authored** document — normalization is a
    provider output, never the client's editable source of truth.
    """

    model_config = ConfigDict(frozen=True, extra="allow")

    title: str
    patch: JsonPatch
    description: str = ""
    #: False when applying it can lose authored content (a client must confirm).
    safe: bool = True

    @field_validator("title")
    @classmethod
    def _title_is_present(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("a suggested fix must carry a human-readable title")
        return value

    @model_validator(mode="after")
    def _patch_does_something(self) -> SuggestedFix:
        if len(self.patch) == 0:
            raise ValueError("a suggested fix must carry at least one patch operation")
        return self


class Diagnostic(BaseModel):
    """One finding about one document."""

    model_config = ConfigDict(frozen=True, extra="allow")

    code: str
    severity: Severity
    message: str
    source: DiagnosticSource
    #: Authored-document pointer. Empty means "not attributable to one location".
    pointer: str = ""
    #: Where it was found, when the finding came from the normalized document.
    normalized_pointer: str | None = None
    span: SourceSpan | None = None
    fixes: tuple[SuggestedFix, ...] = ()
    details: dict[str, Any] = Field(default_factory=dict)

    @field_validator("pointer")
    @classmethod
    def _pointer_is_json_pointer(cls, value: str) -> str:
        return validate_json_pointer(value)

    @field_validator("normalized_pointer")
    @classmethod
    def _normalized_pointer_is_json_pointer(cls, value: str | None) -> str | None:
        return None if value is None else validate_json_pointer(value)

    @field_validator("code", "message")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("diagnostics must carry a non-empty code and message")
        return value

    @property
    def is_blocking(self) -> bool:
        return self.severity is Severity.ERROR


def has_blocking_diagnostics(diagnostics: tuple[Diagnostic, ...]) -> bool:
    """True when at least one diagnostic is an error."""
    return any(diagnostic.is_blocking for diagnostic in diagnostics)
