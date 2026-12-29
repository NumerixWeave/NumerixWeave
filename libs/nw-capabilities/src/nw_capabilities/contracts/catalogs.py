"""Catalogs, templates, and workflow seeds — the provider's *content*.

A catalog is a revisioned list of choices (element types, material models,
solver kinds) that the client renders as an enum without knowing the domain. A
template seeds a document, either as a whole document or as a typed JSON Patch,
and says which applications and schema versions it applies to.

Every entry can carry evidence: which demo, test, lesson, or publication backs
it. A student picking "hex8 + viscoplastic" from a list deserves to know where
that combination has actually been run, and a client cannot invent that.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from copy import deepcopy
from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .apps import AppManifest
from .authoring import CompletionHint, reject_executable_payloads
from .capabilities import SchemaRef
from .patches import JsonPatch, PatchApplicationError
from .pointers import parent_pointer, parse_pointer, resolve_pointer
from .versioning import CompatibilityRange


class EvidenceKind(str, Enum):
    """Where a claim comes from. Closed vocabulary."""

    DEMO = "demo"
    DOCUMENT = "document"
    LESSON = "lesson"
    TEST = "test"
    BENCHMARK = "benchmark"
    PUBLICATION = "publication"


class TemplateValidationStatus(str, Enum):
    """Provider-owned validation result for a template document."""

    VALID = "valid"
    BROKEN = "broken"
    SCAFFOLDED = "scaffolded"


class EvidenceRef(BaseModel):
    """A citation for a catalog entry, template, or workflow."""

    model_config = ConfigDict(frozen=True, extra="allow")

    kind: EvidenceKind
    reference: str
    note: str = ""

    @field_validator("reference")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("evidence must point at something")
        return value


class CatalogEntry(BaseModel):
    """One choice. ``value`` is the JSON that lands in the document."""

    model_config = ConfigDict(frozen=True, extra="allow")

    value: Any
    label: str
    description: str = ""
    available: bool = True
    unavailable_reason: str = ""
    evidence: tuple[EvidenceRef, ...] = ()

    @field_validator("label")
    @classmethod
    def _labelled(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("a catalog entry must carry a label")
        return value

    @model_validator(mode="after")
    def _unavailable_entries_explain_themselves(self) -> CatalogEntry:
        if not self.available and not self.unavailable_reason.strip():
            raise ValueError(f"catalog entry {self.label!r} is unavailable and needs a reason")
        return self


class Catalog(BaseModel):
    """A revisioned list of choices, resolved at runtime rather than hard-coded."""

    model_config = ConfigDict(frozen=True, extra="allow")

    id: str
    title: str
    #: Changes whenever the entries change, so a client can cache safely.
    revision: str
    entries: tuple[CatalogEntry, ...] = ()
    description: str = ""
    #: Schema for the parameters an entry expects, when it takes any.
    parameter_schema: SchemaRef | None = None

    @field_validator("id", "title", "revision")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("a catalog must carry an id, a title, and a revision")
        return value

    @model_validator(mode="after")
    def _entries_are_distinct(self) -> Catalog:
        seen = [
            json.dumps(entry.value, sort_keys=True, ensure_ascii=False) for entry in self.entries
        ]
        if len(set(seen)) != len(seen):
            raise ValueError(f"catalog {self.id!r} lists the same value twice")
        reject_executable_payloads(self, f"catalog {self.id!r}")
        return self

    @property
    def available_entries(self) -> tuple[CatalogEntry, ...]:
        return tuple(entry for entry in self.entries if entry.available)


class CompatibilityPredicate(BaseModel):
    """Which installations a template or workflow applies to."""

    model_config = ConfigDict(frozen=True, extra="allow")

    app_id: str = ""
    schema_version: CompatibilityRange | None = None
    required_capabilities: tuple[str, ...] = ()

    def matches(self, manifest: AppManifest) -> bool:
        if self.app_id and self.app_id != manifest.app_id:
            return False
        if self.schema_version is not None and not self.schema_version.contains(
            manifest.versions.document_schema
        ):
            return False
        return all(manifest.supports(capability) for capability in self.required_capabilities)


class DocumentBody(BaseModel):
    """A whole starting document."""

    model_config = ConfigDict(frozen=True, extra="allow")

    kind: Literal["document"] = "document"
    document: Any


class PatchBody(BaseModel):
    """A typed JSON Patch applied to whatever the user already has."""

    model_config = ConfigDict(frozen=True, extra="allow")

    kind: Literal["patch"] = "patch"
    patch: JsonPatch

    @model_validator(mode="after")
    def _patch_does_something(self) -> PatchBody:
        if len(self.patch) == 0:
            raise ValueError("a patch body must carry at least one operation")
        return self


TemplateBody = Annotated[DocumentBody | PatchBody, Field(discriminator="kind")]


class Template(BaseModel):
    """A named starting point for a document."""

    model_config = ConfigDict(frozen=True, extra="allow")

    id: str
    title: str
    applies_to: CompatibilityPredicate
    body: TemplateBody
    description: str = ""
    evidence: tuple[EvidenceRef, ...] = ()
    validation_status: TemplateValidationStatus
    runnable: bool
    diagnostics: tuple[str, ...]

    @field_validator("id", "title")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("a template must carry an id and a title")
        return value

    @model_validator(mode="after")
    def _no_executable_payload(self) -> Template:
        if self.runnable and self.validation_status is not TemplateValidationStatus.VALID:
            raise ValueError(
                f"template {self.id!r} cannot be runnable when validation status is "
                f"{self.validation_status.value!r}"
            )
        if not self.runnable and not any(message.strip() for message in self.diagnostics):
            raise ValueError(f"non-runnable template {self.id!r} needs a diagnostic")
        reject_executable_payloads(self, f"template {self.id!r}")
        return self


class WorkflowStep(BaseModel):
    """One step of a guided workflow. Points at existing surface; adds no new UI."""

    model_config = ConfigDict(frozen=True, extra="allow")

    id: str
    title: str
    description: str = ""
    view_id: str = ""
    operation_id: str = ""
    action_id: str = ""
    completion: tuple[CompletionHint, ...] = ()

    @model_validator(mode="after")
    def _points_somewhere(self) -> WorkflowStep:
        if not (self.view_id or self.operation_id or self.action_id):
            raise ValueError(
                f"workflow step {self.id!r} must reference a view, an operation, or an action"
            )
        return self


class Workflow(BaseModel):
    """An ordered set of steps, optionally seeding a document.

    ``seed`` starts a new document. ``identity`` and ``starting_values`` turn a document that
    already has content into this workflow; :func:`apply_workflow_seed` is the reference for
    how a client applies them.
    """

    model_config = ConfigDict(frozen=True, extra="allow")

    id: str
    title: str
    steps: tuple[WorkflowStep, ...]
    applies_to: CompatibilityPredicate = CompatibilityPredicate()
    description: str = ""
    seed: TemplateBody | None = None
    evidence: tuple[EvidenceRef, ...] = ()
    #: Question id -> the option ids that lead here. Empty: no answers lead to this workflow.
    answers: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    #: What makes the workflow: set in the document whatever is there.
    identity: JsonPatch = JsonPatch(())
    #: Values to start from: added only where the document has none.
    starting_values: JsonPatch = JsonPatch(())

    @model_validator(mode="after")
    def _answers_name_options(self) -> Workflow:
        for question_id, option_ids in self.answers.items():
            if not option_ids or len(set(option_ids)) != len(option_ids):
                raise ValueError(
                    f"workflow {self.id!r} needs distinct option ids for question {question_id!r}"
                )
        return self

    @model_validator(mode="after")
    def _seed_groups_only_add(self) -> Workflow:
        """Both groups only set values, and never the same one twice."""
        operations = (*self.identity, *self.starting_values)
        if any(operation.op != "add" for operation in operations):
            raise ValueError(
                f"workflow {self.id!r}: identity and starting_values take 'add' operations only"
            )
        paths = [operation.path for operation in operations]
        if len(set(paths)) != len(paths):
            raise ValueError(f"workflow {self.id!r} seeds the same path twice")
        return self

    @model_validator(mode="after")
    def _ordered_and_distinct(self) -> Workflow:
        if not self.steps:
            raise ValueError(f"workflow {self.id!r} has no steps")
        ids = [step.id for step in self.steps]
        if len(set(ids)) != len(ids):
            raise ValueError(f"workflow {self.id!r} repeats a step id")
        reject_executable_payloads(self, f"workflow {self.id!r}")
        return self


def matching_workflows(
    answers: Mapping[str, str], workflows: Iterable[Workflow]
) -> tuple[Workflow, ...]:
    """Return the workflows that list the chosen option of every question they name.

    ``answers`` maps a question id to the chosen option id. A workflow without ``answers``
    never matches, and a provider lists its workflows so that at most one does.
    """
    return tuple(
        workflow
        for workflow in workflows
        if workflow.answers
        and all(
            answers.get(question_id) in option_ids
            for question_id, option_ids in workflow.answers.items()
        )
    )


def apply_workflow_seed(document: Any, workflow: Workflow) -> Any:
    """Turn ``document`` into ``workflow`` and return the new document.

    ``identity`` is set first, whatever the document holds there. Each starting value is then
    added only where the document has nothing. An absent member and a ``null`` both count as
    nothing, and the objects on the way to a path are created, which a plain JSON Patch does
    not do. ``document`` is never mutated.
    """
    result = deepcopy(document) if document is not None else {}
    for operation in workflow.identity:
        parent, token = _object_to_set_in(result, operation.path)
        parent[token] = deepcopy(operation.value)
    for operation in workflow.starting_values:
        if resolve_pointer(result, operation.path, default=None) is not None:
            continue
        parent, token = _object_to_set_in(result, operation.path)
        parent[token] = deepcopy(operation.value)
    return result


def _object_to_set_in(document: Any, path: str) -> tuple[dict[str, Any], str]:
    """Return the object that holds ``path`` and its last token, creating missing objects."""
    parent_path, token = parent_pointer(path)
    node = document
    for parent in parse_pointer(parent_path):
        if isinstance(node, dict) and node.get(parent) is None:
            node[parent] = {}
        node = node.get(parent) if isinstance(node, dict) else None
    if not isinstance(node, dict):
        raise PatchApplicationError(f"cannot set {path!r}: its parent is not an object")
    return node, token
