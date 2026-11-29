"""Capabilities and JSON Schema bundles.

A capability id is namespaced (``document.evaluate``, ``mesh.inspect``) so an
application can express *partial* support by declaring the ids it actually has
instead of one coarse "supported" flag. Runtime support for a specific option
inside a document is a different question, answered by
:class:`~nw_capabilities.contracts.documents.UiStateRef` (D-007).

Two rules with teeth:

* **An unavailable capability states a user-facing reason.** A client shows
  that sentence; it never invents one from the id.
* **Schema bundles are self-contained.** Every ``$ref`` is a local fragment.
  Remote ``$ref`` fetch is deferred out of v1 (design/01 §6.2, F14), and a
  bundle that needs the network to be understood would make that deferral
  meaningless.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .pointers import escape_token
from .versioning import SemanticVersion

#: The only JSON Schema dialect protocol v1 speaks (D-006).
JSON_SCHEMA_2020_12 = "https://json-schema.org/draft/2020-12/schema"

#: ``namespace.name``, at least one dot, lowercase. Subdividing a namespace is
#: how an app expresses partial support without a protocol change.
CAPABILITY_ID = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$")


def validate_capability_id(value: str) -> str:
    if not CAPABILITY_ID.match(value):
        raise ValueError(
            f"capability id {value!r} must be lowercase and namespaced, e.g. 'document.evaluate'"
        )
    return value


class CoreCapability:
    """Capability ids the protocol itself gives meaning to.

    Advisory, not exhaustive: an application may declare any namespaced id, and
    a new one is a compatible-minor change.
    """

    DOCUMENT_RECOGNIZE = "document.recognize"
    DOCUMENT_PARSE = "document.parse"
    DOCUMENT_EVALUATE = "document.evaluate"
    DOCUMENT_MIGRATE = "document.migrate"
    DOCUMENT_RENDER = "document.render"
    AUTHORING_PROFILE = "authoring.profile"
    CATALOG_LIST = "catalog.list"
    TEMPLATE_LIST = "template.list"
    OPERATION_INVOKE = "operation.invoke"
    RUN_EXECUTE = "run.execute"


class SupportMaturity(str, Enum):
    """How settled a capability's contract is. Closed vocabulary."""

    EXPERIMENTAL = "experimental"
    BETA = "beta"
    STABLE = "stable"
    DEPRECATED = "deprecated"


def find_external_refs(node: Any, prefix: str = "") -> tuple[str, ...]:
    """Every ``$ref`` that is not a local fragment, as pointers into the schema."""
    found: list[str] = []
    if isinstance(node, dict):
        for key, value in node.items():
            child = f"{prefix}/{escape_token(key)}"
            if key == "$ref" and isinstance(value, str) and not value.startswith("#"):
                found.append(child)
            else:
                found.extend(find_external_refs(value, child))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            found.extend(find_external_refs(value, f"{prefix}/{index}"))
    return tuple(found)


class SchemaRef(BaseModel):
    """A pointer to one schema bundle, by id, revision, and document-schema version."""

    model_config = ConfigDict(frozen=True, extra="allow")

    schema_id: str
    version: SemanticVersion
    #: Provider-generated build marker. Changes whenever the bytes change, even
    #: when the version does not.
    revision: str = ""

    @field_validator("schema_id")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("a schema reference must carry a schema id")
        return value


class SchemaBundle(BaseModel):
    """One self-contained JSON Schema 2020-12 document plus its revision metadata."""

    model_config = ConfigDict(frozen=True, extra="allow")

    schema_id: str
    version: SemanticVersion
    root: dict[str, Any]
    dialect: str = JSON_SCHEMA_2020_12
    revision: str = ""

    @field_validator("dialect")
    @classmethod
    def _dialect_is_2020_12(cls, value: str) -> str:
        if value != JSON_SCHEMA_2020_12:
            raise ValueError(f"protocol v1 speaks {JSON_SCHEMA_2020_12} only, got {value!r}")
        return value

    @model_validator(mode="after")
    def _self_contained_and_consistent(self) -> SchemaBundle:
        declared = self.root.get("$schema")
        if declared is not None and declared != self.dialect:
            raise ValueError(
                f"the bundle declares $schema {declared!r} but dialect {self.dialect!r}"
            )
        external = find_external_refs(self.root)
        if external:
            raise ValueError(
                f"schema bundle {self.schema_id!r} has non-local $ref at {list(external)}; "
                "protocol v1 does not fetch remote schemas"
            )
        return self

    @property
    def ref(self) -> SchemaRef:
        return SchemaRef(schema_id=self.schema_id, version=self.version, revision=self.revision)


class CapabilitySpec(BaseModel):
    """One capability an application declares, with its own contract version."""

    model_config = ConfigDict(frozen=True, extra="allow")

    id: str
    title: str
    contract_version: SemanticVersion
    maturity: SupportMaturity = SupportMaturity.STABLE
    #: Whether it can be used *right now* in this installation.
    available: bool = True
    #: Required whenever ``available`` is false. Shown to the user verbatim.
    unavailable_reason: str = ""
    input_schema: SchemaRef | None = None
    output_schema: SchemaRef | None = None
    details: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id")
    @classmethod
    def _namespaced(cls, value: str) -> str:
        return validate_capability_id(value)

    @field_validator("title")
    @classmethod
    def _titled(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("a capability must carry a human-readable title")
        return value

    @model_validator(mode="after")
    def _unavailable_capabilities_explain_themselves(self) -> CapabilitySpec:
        if not self.available and not self.unavailable_reason.strip():
            raise ValueError(
                f"capability {self.id!r} is unavailable and must state a user-facing reason"
            )
        return self

    @property
    def namespace(self) -> str:
        return self.id.split(".", 1)[0]
