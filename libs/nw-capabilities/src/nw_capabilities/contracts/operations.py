"""Operations and resource inspection.

An operation is how a client asks a domain question it cannot answer itself —
"what is in this mesh?", "how many voxels?", "what does this dataset contain?".
The answers come back as *facts, tables, references, and previews*: structured
values with units, never rendered markup and never raw bytes inline.

Resources are addressed by opaque handles. A client passes a handle back; it
does not parse it, and it does not read the underlying file itself (F6).
"""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .capabilities import SchemaRef, validate_capability_id
from .diagnostics import Diagnostic, has_blocking_diagnostics
from .errors import ErrorEnvelope
from .pointers import validate_json_pointer

_SCALAR = (str, int, float, bool, type(None))


class OperationSafety(str, Enum):
    """Whether invoking it can change the user's workspace. Closed vocabulary."""

    READ_ONLY = "read_only"
    MUTATES_WORKSPACE = "mutates_workspace"


#: The operation with which an application summarizes one of its own runs. Its input is
#: ``{"path": <run folder>}``; the answer is an inspection with facts and tables.
SUMMARIZE_RUN_OPERATION_ID = "resource.run.summarize"


#: Operations with this prefix write the input files of a new case and return the case itself:
#: a template with parameters. The input is ``{"path": <case file>, "parameters": {...}}``; the
#: output holds the document as ``authored`` and the names of the written ``files``.
GENERATE_CASE_PREFIX = "case.generate."


class ResourceKind:
    """What a handle refers to. Producer-extensible, like
    :class:`~nw_capabilities.contracts.runs.RunEventKind`.

    A string rather than an ``Enum`` on purpose: a newer provider inspecting a
    resource this contract version has no word for (``point_cloud``,
    ``histogram``, ``time_series``) must not fail validation on an older
    client. An unknown kind is carried through and shown as a labelled handle.
    ``OTHER`` only helps when the producer lies about what it has; adding a
    member to a closed enum would make that lie the compatible option.
    """

    FILE = "file"
    MESH = "mesh"
    VOXEL_GRID = "voxel_grid"
    DATASET = "dataset"
    DOCUMENT = "document"
    OTHER = "other"


KNOWN_RESOURCE_KINDS = frozenset(
    {
        ResourceKind.FILE,
        ResourceKind.MESH,
        ResourceKind.VOXEL_GRID,
        ResourceKind.DATASET,
        ResourceKind.DOCUMENT,
        ResourceKind.OTHER,
    }
)


class PreviewKind:
    """What kind of cheap preview a provider can produce.

    Producer-extensible for the same reason as :class:`ResourceKind`.
    """

    SUMMARY = "summary"
    THUMBNAIL = "thumbnail"
    SAMPLE = "sample"


KNOWN_PREVIEW_KINDS = frozenset({PreviewKind.SUMMARY, PreviewKind.THUMBNAIL, PreviewKind.SAMPLE})


def is_known_resource_kind(kind: str) -> bool:
    return kind in KNOWN_RESOURCE_KINDS


def is_known_preview_kind(kind: str) -> bool:
    return kind in KNOWN_PREVIEW_KINDS


class OperationSpec(BaseModel):
    """One declared operation, with its own input and output schemas."""

    model_config = ConfigDict(frozen=True, extra="allow")

    id: str
    title: str
    safety: OperationSafety = OperationSafety.READ_ONLY
    description: str = ""
    input_schema: SchemaRef | None = None
    output_schema: SchemaRef | None = None
    requires_capability: str = ""
    available: bool = True
    unavailable_reason: str = ""

    @field_validator("id")
    @classmethod
    def _namespaced(cls, value: str) -> str:
        return validate_capability_id(value)

    @field_validator("title")
    @classmethod
    def _titled(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("an operation must carry a human-readable title")
        return value

    @model_validator(mode="after")
    def _unavailable_operations_explain_themselves(self) -> OperationSpec:
        if not self.available and not self.unavailable_reason.strip():
            raise ValueError(f"operation {self.id!r} is unavailable and needs a reason")
        return self


class ResourceHandle(BaseModel):
    """An opaque reference to something the service can read on the client's behalf."""

    model_config = ConfigDict(frozen=True, extra="allow")

    handle: str
    kind: str = ResourceKind.FILE
    label: str = ""
    media_type: str = ""
    byte_length: int | None = Field(default=None, ge=0)

    @field_validator("handle", "kind")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("a resource handle must carry a handle and a kind")
        return value

    @property
    def is_known_kind(self) -> bool:
        """False for a kind a newer provider introduced. Still a valid handle."""
        return is_known_resource_kind(self.kind)


class ResourceFact(BaseModel):
    """One labelled scalar, with units when it is a physical quantity."""

    model_config = ConfigDict(frozen=True, extra="allow")

    label: str
    value: Any
    unit: str = ""
    #: Where in the document this fact came from, when it came from one.
    pointer: str = ""

    @field_validator("pointer")
    @classmethod
    def _pointer_is_json_pointer(cls, value: str) -> str:
        return validate_json_pointer(value)

    @model_validator(mode="after")
    def _facts_are_scalars(self) -> ResourceFact:
        if not isinstance(self.value, _SCALAR):
            raise ValueError(
                f"fact {self.label!r} must be a JSON scalar; use a table or a handle for structure"
            )
        return self


class ResourceColumn(BaseModel):
    model_config = ConfigDict(frozen=True, extra="allow")

    key: str
    label: str
    unit: str = ""


class ResourceTable(BaseModel):
    """A small table. Rows are positional against ``columns``."""

    model_config = ConfigDict(frozen=True, extra="allow")

    title: str
    columns: tuple[ResourceColumn, ...]
    rows: tuple[tuple[Any, ...], ...] = ()

    @model_validator(mode="after")
    def _rows_match_columns(self) -> ResourceTable:
        if not self.columns:
            raise ValueError(f"table {self.title!r} has no columns")
        width = len(self.columns)
        for index, row in enumerate(self.rows):
            if len(row) != width:
                raise ValueError(
                    f"table {self.title!r} row {index} has {len(row)} cells for {width} columns"
                )
        return self


class ResourceReference(BaseModel):
    """A pointer to somewhere else: another resource, or a place in the document."""

    model_config = ConfigDict(frozen=True, extra="allow")

    title: str
    handle: ResourceHandle | None = None
    pointer: str = ""
    note: str = ""

    @field_validator("pointer")
    @classmethod
    def _pointer_is_json_pointer(cls, value: str) -> str:
        return validate_json_pointer(value)

    @model_validator(mode="after")
    def _references_something(self) -> ResourceReference:
        if self.handle is None and not self.pointer:
            raise ValueError(f"reference {self.title!r} points at nothing")
        return self


class ResourcePreview(BaseModel):
    """A cheap look at a resource — always a handle, never inline bytes."""

    model_config = ConfigDict(frozen=True, extra="allow")

    kind: str
    handle: ResourceHandle
    note: str = ""

    @field_validator("kind")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("a preview must carry a kind")
        return value

    @property
    def is_known_kind(self) -> bool:
        return is_known_preview_kind(self.kind)


class ResourceInspection(BaseModel):
    """The structured answer to "what is in this?"."""

    model_config = ConfigDict(frozen=True, extra="allow")

    resource: ResourceHandle
    facts: tuple[ResourceFact, ...] = ()
    tables: tuple[ResourceTable, ...] = ()
    references: tuple[ResourceReference, ...] = ()
    preview: ResourcePreview | None = None
    diagnostics: tuple[Diagnostic, ...] = ()

    def fact(self, label: str) -> ResourceFact | None:
        for item in self.facts:
            if item.label == label:
                return item
        return None


class OperationRequest(BaseModel):
    """What a client sends to invoke an operation."""

    model_config = ConfigDict(frozen=True, extra="allow")

    operation_id: str
    app_id: str
    input: Any = None

    @field_validator("operation_id")
    @classmethod
    def _namespaced(cls, value: str) -> str:
        return validate_capability_id(value)


class OperationResult(BaseModel):
    """What comes back. A failure carries an envelope, not an empty success."""

    model_config = ConfigDict(frozen=True, extra="allow")

    operation_id: str
    ok: bool
    output: Any = None
    inspection: ResourceInspection | None = None
    diagnostics: tuple[Diagnostic, ...] = ()
    error: ErrorEnvelope | None = None

    @model_validator(mode="after")
    def _failures_say_why(self) -> OperationResult:
        if not self.ok and self.error is None and not has_blocking_diagnostics(self.diagnostics):
            raise ValueError(
                "a failed operation must carry an error envelope or an error diagnostic"
            )
        return self
