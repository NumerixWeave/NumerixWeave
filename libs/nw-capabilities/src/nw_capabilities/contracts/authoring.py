"""The bounded authoring profile: provider *data*, never provider code (D-008).

The profile says which pages, field groups, fields, widgets and actions an
application wants shown, and which pointers they edit. The client owns every
visual decision — there is no layout, styling, or markup vocabulary here, and
:func:`find_executable_payloads` refuses any that arrives through the
``extra="allow"`` door (D-012 / F5).

**Why the condition AST is closed and depth-limited.** The stated risk for this
package is "the authoring profile becomes a general programming language". The
guard is structural rather than editorial: a condition is one of three shapes,
comparison operands are JSON scalars (never expressions), groups hold at most
:data:`MAX_CONDITION_TERMS` terms, and nesting stops at
:data:`MAX_CONDITION_DEPTH`. :func:`evaluate_condition` is the whole evaluator —
if it fits in one screen, the profile is not a language.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .apps import AppManifest
from .capabilities import SchemaRef
from .errors import ErrorCode, ErrorEnvelope, incompatible_major_code
from .patches import json_equal
from .pointers import escape_token, pointer_exists, resolve_pointer, validate_json_pointer
from .versioning import SemanticVersion, VersionDomain, is_incompatible_major

#: Deepest a condition may nest. Four is enough for "show when A and (B or not C)".
MAX_CONDITION_DEPTH = 4
#: Most terms one ``all_of``/``any_of`` may hold.
MAX_CONDITION_TERMS = 16

#: ``name@major`` (D-012). The major is the widget vocabulary version.
WIDGET_REF = re.compile(r"^[a-z][a-z0-9]*(-[a-z0-9]+)*@\d+$")

#: Object keys that would carry executable or presentational payload.
FORBIDDEN_PAYLOAD_KEYS = frozenset(
    {
        "bundle",
        "cmd",
        "command",
        "css",
        "eval",
        "exec",
        "html",
        "iframe",
        "innerhtml",
        "javascript",
        "js",
        "jsx",
        "markup",
        "script",
        "scripts",
        "shell",
        "style",
        "styles",
        "stylesheet",
        "template_html",
        "webview",
    }
)

_EXECUTABLE_VALUE = re.compile(
    r"<\s*(script|style|iframe|html|body|link|object|embed|svg)\b"
    r"|javascript:"
    r"|data:text/html"
    r"|\bon(click|load|error|mouseover|focus)\s*=",
    re.IGNORECASE,
)


def find_executable_payloads(data: Any, prefix: str = "") -> tuple[str, ...]:
    """Pointers at every executable or presentational payload in a JSON tree.

    Runs over ``model_dump()`` output, so it sees unknown extra fields too — the
    ``extra="allow"`` policy that buys minor-version tolerance must not become a
    smuggling route for markup.
    """
    found: list[str] = []
    if isinstance(data, dict):
        for key, value in data.items():
            child = f"{prefix}/{escape_token(str(key))}"
            if str(key).strip().lower().replace("-", "_") in FORBIDDEN_PAYLOAD_KEYS:
                found.append(child)
            found.extend(find_executable_payloads(value, child))
    elif isinstance(data, list):
        for index, value in enumerate(data):
            found.extend(find_executable_payloads(value, f"{prefix}/{index}"))
    elif isinstance(data, str) and _EXECUTABLE_VALUE.search(data):
        found.append(prefix)
    return tuple(found)


def reject_executable_payloads(model: BaseModel, label: str) -> None:
    offenders = find_executable_payloads(model.model_dump(mode="json"))
    if offenders:
        raise ValueError(
            f"{label} carries executable or presentational payload at {list(offenders)}; "
            "providers send data, and the client owns the interface (D-012)"
        )


class ExposureLevel(str, Enum):
    """How prominent a field or block is. Semantic emphasis, not styling."""

    ESSENTIAL = "essential"
    COMMON = "common"
    ADVANCED = "advanced"
    EXPERT = "expert"


class FallbackPolicy(str, Enum):
    """What a client does when it does not know a widget (D-012)."""

    #: Fall back to the generic JSON Schema editor.
    OPTIONAL = "optional"
    #: Refuse, with a compatibility error, before the document is mutated.
    MANDATORY = "mandatory"


class WidgetRef(BaseModel):
    """``name@major`` plus its fallback policy. Never a payload."""

    model_config = ConfigDict(frozen=True, extra="allow")

    name: str
    major: int = Field(ge=0)
    fallback: FallbackPolicy = FallbackPolicy.OPTIONAL

    @model_validator(mode="after")
    def _well_formed(self) -> WidgetRef:
        if not WIDGET_REF.match(self.id):
            raise ValueError(f"widget id {self.id!r} must look like 'mesh-picker@1'")
        return self

    @property
    def id(self) -> str:
        return f"{self.name}@{self.major}"

    @classmethod
    def parse(cls, text: str, fallback: FallbackPolicy = FallbackPolicy.OPTIONAL) -> WidgetRef:
        if not WIDGET_REF.match(text):
            raise ValueError(f"widget id {text!r} must look like 'mesh-picker@1'")
        name, _, major = text.rpartition("@")
        return cls(name=name, major=int(major), fallback=fallback)

    def __str__(self) -> str:
        return self.id


class ConditionOp(str, Enum):
    """The whole condition vocabulary. Closed on purpose."""

    EQUALS = "equals"
    NOT_EQUALS = "not_equals"
    IN = "in"
    NOT_IN = "not_in"
    EXISTS = "exists"
    NOT_EXISTS = "not_exists"
    ALL_OF = "all_of"
    ANY_OF = "any_of"
    NOT = "not"


_SCALAR = (str, int, float, bool, type(None))


class Comparison(BaseModel):
    """One pointer against one JSON scalar (or a list of them, for ``in``)."""

    model_config = ConfigDict(frozen=True, extra="allow")

    op: Literal["equals", "not_equals", "in", "not_in", "exists", "not_exists"]
    pointer: str
    value: Any = None

    @field_validator("pointer")
    @classmethod
    def _pointer_is_json_pointer(cls, value: str) -> str:
        return validate_json_pointer(value)

    @model_validator(mode="after")
    def _operands_are_data(self) -> Comparison:
        if self.op in ("exists", "not_exists"):
            if self.value is not None:
                raise ValueError(f"{self.op!r} takes no value")
        elif self.op in ("in", "not_in"):
            if not isinstance(self.value, (list, tuple)) or not all(
                isinstance(item, _SCALAR) for item in self.value
            ):
                raise ValueError(f"{self.op!r} takes a list of JSON scalars")
        elif not isinstance(self.value, _SCALAR):
            raise ValueError(
                f"{self.op!r} compares against a JSON scalar; an object or expression here would "
                "make the profile a language"
            )
        return self


class ConditionGroup(BaseModel):
    """``all_of`` / ``any_of`` over a bounded number of conditions."""

    model_config = ConfigDict(frozen=True, extra="allow")

    op: Literal["all_of", "any_of"]
    conditions: tuple[Condition, ...]

    @model_validator(mode="after")
    def _bounded(self) -> ConditionGroup:
        if not self.conditions:
            raise ValueError(f"{self.op!r} needs at least one condition")
        if len(self.conditions) > MAX_CONDITION_TERMS:
            raise ValueError(
                f"{self.op!r} holds {len(self.conditions)} terms; the limit is {MAX_CONDITION_TERMS}"
            )
        _check_depth(self)
        return self


class ConditionNot(BaseModel):
    """Negation of exactly one condition."""

    model_config = ConfigDict(frozen=True, extra="allow")

    op: Literal["not"]
    condition: Condition

    @model_validator(mode="after")
    def _bounded(self) -> ConditionNot:
        _check_depth(self)
        return self


Condition = Annotated[
    Comparison | ConditionGroup | ConditionNot,
    Field(discriminator="op"),
]

ConditionGroup.model_rebuild()
ConditionNot.model_rebuild()


def condition_depth(condition: Any) -> int:
    """1 for a comparison; one more for each level of grouping or negation."""
    if isinstance(condition, ConditionGroup):
        return 1 + max(condition_depth(child) for child in condition.conditions)
    if isinstance(condition, ConditionNot):
        return 1 + condition_depth(condition.condition)
    return 1


def _check_depth(condition: Any) -> None:
    depth = condition_depth(condition)
    if depth > MAX_CONDITION_DEPTH:
        raise ValueError(
            f"condition nests {depth} levels deep; the limit is {MAX_CONDITION_DEPTH}. "
            "Deeper logic belongs in provider evaluation, not in the authoring profile"
        )


def condition_pointers(condition: Any) -> tuple[str, ...]:
    """Every document pointer a condition reads."""
    if isinstance(condition, ConditionGroup):
        return tuple(p for child in condition.conditions for p in condition_pointers(child))
    if isinstance(condition, ConditionNot):
        return condition_pointers(condition.condition)
    return (condition.pointer,)


_ABSENT = object()


def evaluate_condition(condition: Any, document: Any) -> bool:
    """Total, side-effect-free evaluation against an authored document.

    A missing pointer is not an error: the condition is simply false (except for
    ``not_exists``/``not_equals``, where absence is the point).
    """
    if isinstance(condition, ConditionGroup):
        results = (evaluate_condition(child, document) for child in condition.conditions)
        return all(results) if condition.op == "all_of" else any(results)
    if isinstance(condition, ConditionNot):
        return not evaluate_condition(condition.condition, document)

    if condition.op == "exists":
        return pointer_exists(document, condition.pointer)
    if condition.op == "not_exists":
        return not pointer_exists(document, condition.pointer)

    actual = resolve_pointer(document, condition.pointer, default=_ABSENT)
    present = actual is not _ABSENT
    if condition.op == "equals":
        return present and json_equal(actual, condition.value)
    if condition.op == "not_equals":
        return not present or not json_equal(actual, condition.value)
    if condition.op == "in":
        return present and any(json_equal(actual, item) for item in condition.value)
    return not present or not any(json_equal(actual, item) for item in condition.value)


class ActionRef(BaseModel):
    """A named action a page offers. Points at an operation; carries no code."""

    model_config = ConfigDict(frozen=True, extra="allow")

    action_id: str
    title: str
    operation_id: str = ""
    requires_capability: str = ""
    confirm: bool = False

    @field_validator("action_id", "title")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("an action must carry an id and a title")
        return value


class CompletionHint(BaseModel):
    """What still has to be filled in before a block or page is done."""

    model_config = ConfigDict(frozen=True, extra="allow")

    pointer: str
    message: str
    required: bool = True

    @field_validator("pointer")
    @classmethod
    def _pointer_is_json_pointer(cls, value: str) -> str:
        return validate_json_pointer(value)


class AuthoringField(BaseModel):
    """One editable location in the authored document."""

    model_config = ConfigDict(frozen=True, extra="allow")

    pointer: str
    label: str
    description: str = ""
    exposure: ExposureLevel = ExposureLevel.COMMON
    widget: WidgetRef | None = None
    #: Dynamic enum source, resolved through the catalog contract.
    catalog_id: str = ""
    visible_when: Condition | None = None
    enabled_when: Condition | None = None

    @field_validator("pointer")
    @classmethod
    def _pointer_is_json_pointer(cls, value: str) -> str:
        return validate_json_pointer(value)

    @field_validator("label")
    @classmethod
    def _labelled(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("an authoring field must carry a label")
        return value


class AuthoringBlock(BaseModel):
    """A bounded group of fields — the "field group" of D-008."""

    model_config = ConfigDict(frozen=True, extra="allow")

    id: str
    title: str
    fields: tuple[AuthoringField, ...]
    description: str = ""
    exposure: ExposureLevel = ExposureLevel.COMMON
    visible_when: Condition | None = None
    completion: tuple[CompletionHint, ...] = ()

    @model_validator(mode="after")
    def _has_fields(self) -> AuthoringBlock:
        if not self.fields:
            raise ValueError(f"block {self.id!r} has no fields")
        return self


class QuestionOption(BaseModel):
    """One answer to a question of a page, with a one-sentence description."""

    model_config = ConfigDict(frozen=True, extra="allow")

    id: str
    label: str
    description: str

    @field_validator("id", "label", "description")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("a question option must carry an id, a label, and a description")
        return value


class AuthoringQuestion(BaseModel):
    """A question about the user's problem; the answers of a page choose a workflow.

    ``Workflow.answers`` lists the option ids that lead to a workflow, by question id.
    """

    model_config = ConfigDict(frozen=True, extra="allow")

    id: str
    text: str
    options: tuple[QuestionOption, ...]

    @field_validator("id", "text")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("a question must carry an id and a text")
        return value

    @model_validator(mode="after")
    def _options_are_distinct(self) -> AuthoringQuestion:
        if not self.options:
            raise ValueError(f"question {self.id!r} has no options")
        ids = [option.id for option in self.options]
        if len(set(ids)) != len(ids):
            raise ValueError(f"question {self.id!r} repeats an option id")
        return self


class AuthoringPage(BaseModel):
    """A page of blocks, plus the questions asked and the actions offered on it."""

    model_config = ConfigDict(frozen=True, extra="allow")

    id: str
    title: str
    blocks: tuple[AuthoringBlock, ...]
    description: str = ""
    actions: tuple[ActionRef, ...] = ()
    visible_when: Condition | None = None
    questions: tuple[AuthoringQuestion, ...] = ()
    #: Shown when no workflow has the chosen combination of answers.
    questions_unmatched: str = ""

    @model_validator(mode="after")
    def _has_blocks(self) -> AuthoringPage:
        if not self.blocks:
            raise ValueError(f"page {self.id!r} has no blocks")
        return self

    @model_validator(mode="after")
    def _questions_are_distinct(self) -> AuthoringPage:
        ids = [question.id for question in self.questions]
        if len(set(ids)) != len(ids):
            raise ValueError(f"page {self.id!r} repeats a question id")
        if self.questions and not self.questions_unmatched.strip():
            raise ValueError(
                f"page {self.id!r} asks questions and needs a text for unmatched answers"
            )
        return self


class AuthoringView(BaseModel):
    """One coherent authoring flow (for example "set up a case")."""

    model_config = ConfigDict(frozen=True, extra="allow")

    id: str
    title: str
    pages: tuple[AuthoringPage, ...]
    description: str = ""

    @model_validator(mode="after")
    def _has_pages(self) -> AuthoringView:
        if not self.pages:
            raise ValueError(f"view {self.id!r} has no pages")
        return self


class AuthoringProfile(BaseModel):
    """The versioned authoring data for one application."""

    model_config = ConfigDict(frozen=True, extra="allow")

    app_id: str
    profile_version: SemanticVersion
    document_schema: SchemaRef
    views: tuple[AuthoringView, ...]
    #: Widget vocabulary this profile was written against (D-014).
    widget_vocabulary_version: SemanticVersion

    @model_validator(mode="after")
    def _structural_rules(self) -> AuthoringProfile:
        if not self.views:
            raise ValueError("an authoring profile must declare at least one view")
        ids = [view.id for view in self.views]
        ids += [page.id for view in self.views for page in view.pages]
        ids += [block.id for view in self.views for page in view.pages for block in page.blocks]
        if len(set(ids)) != len(ids):
            raise ValueError("view, page, and block ids must be unique within a profile")
        reject_executable_payloads(self, f"authoring profile {self.app_id!r}")
        return self

    @property
    def widget_refs(self) -> tuple[WidgetRef, ...]:
        return tuple(
            field.widget
            for view in self.views
            for page in view.pages
            for block in page.blocks
            for field in block.fields
            if field.widget is not None
        )

    @property
    def edited_pointers(self) -> tuple[str, ...]:
        return tuple(
            field.pointer
            for view in self.views
            for page in view.pages
            for block in page.blocks
            for field in block.fields
        )


class ReferenceViolation(BaseModel):
    """An authoring reference that points at something the app never declared."""

    model_config = ConfigDict(frozen=True, extra="allow")

    pointer: str
    kind: str
    missing_id: str
    message: str
    #: True when the client must refuse rather than degrade (mandatory widgets).
    fatal: bool = False


def check_widget_support(
    ref: WidgetRef,
    known_widget_ids: frozenset[str] | set[str],
    *,
    producer_version: SemanticVersion,
) -> ErrorEnvelope | None:
    """``None`` when the client can proceed (known, or optional and falling back).

    A *mandatory* unknown widget returns the compatibility error that must be
    raised before the document is opened or mutated (D-012).
    """
    if ref.id in known_widget_ids:
        return None
    if ref.fallback is FallbackPolicy.OPTIONAL:
        return None
    return ErrorEnvelope(
        code=ErrorCode.INCOMPATIBLE_WIDGET_MAJOR,
        message=(
            f"widget {ref.id!r} is required by this profile and is not implemented by this client"
        ),
        details={"widget": ref.id, "fallback": ref.fallback.value},
        producer_version=producer_version,
    )


def check_authoring_references(
    profile: AuthoringProfile,
    *,
    schema_ids: frozenset[str] | set[str],
    catalog_ids: frozenset[str] | set[str] = frozenset(),
    operation_ids: frozenset[str] | set[str] = frozenset(),
    widget_ids: frozenset[str] | set[str] = frozenset(),
    capability_ids: frozenset[str] | set[str] = frozenset(),
) -> tuple[ReferenceViolation, ...]:
    """Every id the profile mentions must be one the application declared.

    Returned rather than raised: a client shows a degraded app honestly instead
    of refusing to start, and a conformance run reports all violations at once.
    """
    violations: list[ReferenceViolation] = []

    def add(pointer: str, kind: str, missing: str, message: str, *, fatal: bool = False) -> None:
        violations.append(
            ReferenceViolation(
                pointer=pointer, kind=kind, missing_id=missing, message=message, fatal=fatal
            )
        )

    if profile.document_schema.schema_id not in schema_ids:
        add(
            "/document_schema/schema_id",
            "schema",
            profile.document_schema.schema_id,
            "the profile edits a schema the manifest does not declare",
        )

    for v, view in enumerate(profile.views):
        for p, page in enumerate(view.pages):
            page_at = f"/views/{v}/pages/{p}"
            for a, action in enumerate(page.actions):
                if action.operation_id and action.operation_id not in operation_ids:
                    add(
                        f"{page_at}/actions/{a}/operation_id",
                        "operation",
                        action.operation_id,
                        "action targets an operation the app does not declare",
                    )
                if action.requires_capability and action.requires_capability not in capability_ids:
                    add(
                        f"{page_at}/actions/{a}/requires_capability",
                        "capability",
                        action.requires_capability,
                        "action requires a capability the app does not declare",
                    )
            for b, block in enumerate(page.blocks):
                for f, field in enumerate(block.fields):
                    field_at = f"{page_at}/blocks/{b}/fields/{f}"
                    if field.catalog_id and field.catalog_id not in catalog_ids:
                        add(
                            f"{field_at}/catalog_id",
                            "catalog",
                            field.catalog_id,
                            "field reads a catalog the app does not publish",
                        )
                    if field.widget is not None and field.widget.id not in widget_ids:
                        add(
                            f"{field_at}/widget",
                            "widget",
                            field.widget.id,
                            "widget is not in the client's vocabulary",
                            fatal=field.widget.fallback is FallbackPolicy.MANDATORY,
                        )
    return tuple(violations)


def check_profile_matches_manifest(
    profile: AuthoringProfile, manifest: AppManifest
) -> tuple[ErrorEnvelope, ...]:
    """The profile and the manifest must agree on identity and both majors.

    ``profile_version`` is checked against ``manifest.versions.authoring_profile``
    and ``widget_vocabulary_version`` against ``manifest.versions.widget``. A
    widget-vocabulary major mismatch is a document-open refusal (D-012 / D-014),
    not a display glitch: the profile was written against a different widget
    contract than the one the manifest advertises.
    """
    producer_version = manifest.versions.provider
    errors: list[ErrorEnvelope] = []
    if profile.app_id != manifest.app_id:
        errors.append(
            ErrorEnvelope(
                code=ErrorCode.PROVIDER_DEGRADED,
                message=(
                    f"authoring profile for {profile.app_id!r} was served for app "
                    f"{manifest.app_id!r}"
                ),
                pointer="/app_id",
                producer_version=producer_version,
            )
        )
    if is_incompatible_major(profile.profile_version, manifest.versions.authoring_profile):
        errors.append(
            ErrorEnvelope(
                code=incompatible_major_code(VersionDomain.AUTHORING_PROFILE),
                message=(
                    f"authoring-profile major {profile.profile_version.major} does not match the "
                    f"manifest major {manifest.versions.authoring_profile.major}"
                ),
                pointer="/profile_version",
                producer_version=producer_version,
            )
        )
    if is_incompatible_major(profile.widget_vocabulary_version, manifest.versions.widget):
        errors.append(
            ErrorEnvelope(
                code=incompatible_major_code(VersionDomain.WIDGET),
                message=(
                    f"widget vocabulary major {profile.widget_vocabulary_version.major} does not "
                    f"match the manifest major {manifest.versions.widget.major}"
                ),
                pointer="/widget_vocabulary_version",
                producer_version=producer_version,
            )
        )
    if profile.document_schema.schema_id not in manifest.schema_ids:
        errors.append(
            ErrorEnvelope(
                code=ErrorCode.PROVIDER_DEGRADED,
                message=(
                    f"the profile edits schema {profile.document_schema.schema_id!r}, which the "
                    "manifest does not declare"
                ),
                pointer="/document_schema/schema_id",
                producer_version=producer_version,
            )
        )
    return tuple(errors)
