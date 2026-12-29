"""Experimental configuration options: schema marker, collector, opt-in check and run warning.

An application marks a configuration option as experimental in its Pydantic schema, in the
section where the option will live once it is stable:

* a whole field: ``Field(default=False, json_schema_extra=experimental_field())``
  (any value other than the field's default is experimental);
* some values of an otherwise stable field:
  ``Field(default="none", json_schema_extra=experimental_values("crack_normal"))``.

The marker is plain field metadata, so the same source feeds the JSON Schema a provider
publishes (``"maturity": "experimental"`` / ``"experimental_values": [...]`` on the property),
the guided authoring view (:func:`hide_experimental_fields`) and the run-time collector
(:func:`experimental_options_in_use`).

A configuration that sets an experimental option to a non-default value must also carry the
run-level opt-in ``allow_experimental: true`` (:func:`require_experimental_opt_in`). A run that
uses experimental options warns once (:func:`warn_experimental_options`) and lists them in its
output metadata.

Only Pydantic and the neutral authoring contracts are imported, so applications can call this
from their configuration schemas without loading any server or simulation stack.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, TypeAdapter, ValidationError
from pydantic.fields import FieldInfo

from .contracts.authoring import AuthoringView
from .contracts.capabilities import SupportMaturity
from .contracts.pointers import parse_pointer

#: Field-metadata key that marks a whole field.
MATURITY_KEY = "maturity"
#: Field-metadata key that lists the experimental values of a field.
EXPERIMENTAL_VALUES_KEY = "experimental_values"
#: Spelling of the run-level opt-in, the same at the top level of every application config.
OPT_IN_FIELD = "allow_experimental"

_EXPERIMENTAL = SupportMaturity.EXPERIMENTAL.value
_OPT_IN = TypeAdapter(bool)


class ExperimentalOptionWarning(UserWarning):
    """A run uses configuration options that may change or be removed in any minor release."""


def experimental_field(**extra: Any) -> dict[str, Any]:
    """``json_schema_extra`` for a field whose every non-default value is experimental."""
    return {MATURITY_KEY: _EXPERIMENTAL, **extra}


def experimental_values(*values: Any, **extra: Any) -> dict[str, Any]:
    """``json_schema_extra`` for a field where only ``values`` are experimental."""
    if not values:
        raise ValueError("experimental_values() needs at least one value")
    return {EXPERIMENTAL_VALUES_KEY: list(values), **extra}


@dataclass(frozen=True)
class ExperimentalUse:
    """One experimental option found in a validated configuration.

    ``path`` is the dotted config path as the user writes it (``materials[0].PF_model.pf_type``).
    ``kind`` is ``"field"`` for a marked field set away from its default and ``"value"`` for a
    marked value of a field.
    """

    path: str
    value: Any
    kind: Literal["field", "value"]

    @property
    def label(self) -> str:
        """``path`` for a marked field, ``path='value'`` for a marked value."""
        if self.kind == "value":
            return f"{self.path}={self.value!r}"
        return self.path


def _field_extra(info: FieldInfo) -> Mapping[str, Any]:
    extra = info.json_schema_extra
    return extra if isinstance(extra, Mapping) else {}


def _config_key(name: str, info: FieldInfo) -> str:
    return info.alias if isinstance(info.alias, str) and info.alias else name


def _same(left: Any, right: Any) -> bool:
    """Equality that never raises; ``True == 1`` does not count as the same value."""
    if type(left) is not type(right) and not (
        isinstance(left, BaseModel) and isinstance(right, BaseModel)
    ):
        return False
    try:
        result = left == right
        return result if isinstance(result, bool) else bool(result)
    except Exception:
        return False


def _differs_from_default(info: FieldInfo, value: Any) -> bool:
    if info.is_required():
        return True
    return not _same(value, info.get_default(call_default_factory=True))


def _walk_value(value: Any, path: str, found: list[ExperimentalUse]) -> None:
    if isinstance(value, BaseModel):
        _walk_model(value, path, found)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _walk_value(item, f"{path}[{index}]", found)
    elif isinstance(value, Mapping):
        for key, item in value.items():
            _walk_value(item, f"{path}.{key}" if path else str(key), found)


def _walk_model(model: BaseModel, prefix: str, found: list[ExperimentalUse]) -> None:
    for name, info in type(model).model_fields.items():
        key = _config_key(name, info)
        path = f"{prefix}.{key}" if prefix else key
        # Read the stored value: getattr would fire deprecation warnings on deprecated fields.
        value = model.__dict__.get(name)
        extra = _field_extra(info)
        if extra.get(MATURITY_KEY) == _EXPERIMENTAL:
            # The whole field is experimental: report it once and do not descend into it.
            if _differs_from_default(info, value):
                found.append(ExperimentalUse(path, value, "field"))
            continue
        marked_values = extra.get(EXPERIMENTAL_VALUES_KEY) or ()
        if marked_values:
            if isinstance(value, (list, tuple)):
                for index, item in enumerate(value):
                    if any(_same(item, marked) for marked in marked_values):
                        found.append(ExperimentalUse(f"{path}[{index}]", item, "value"))
            elif any(_same(value, marked) for marked in marked_values):
                found.append(ExperimentalUse(path, value, "value"))
        _walk_value(value, path, found)


def find_experimental_uses(model: BaseModel) -> tuple[ExperimentalUse, ...]:
    """Every marked option of a validated model that is in use, in field order."""
    found: list[ExperimentalUse] = []
    _walk_model(model, "", found)
    return tuple(found)


def experimental_options_in_use(model: BaseModel) -> tuple[str, ...]:
    """Labels of the experimental options in use (see :attr:`ExperimentalUse.label`)."""
    return tuple(use.label for use in find_experimental_uses(model))


def opt_in_error_message(labels: Sequence[str]) -> str:
    """The validation message for experimental options set without the opt-in."""
    listed = ", ".join(labels)
    return (
        f"experimental options are set: {listed}. Experimental options are not covered by "
        "the release gate and may change or be removed in any minor release without a "
        f"deprecation period. To use them, add '{OPT_IN_FIELD}: true' at the top level of "
        "the configuration."
    )


def asks_for_opt_in(message: str) -> bool:
    """Whether a validation message is the one of :func:`opt_in_error_message`."""
    return f"add '{OPT_IN_FIELD}: true'" in message


def opts_in(document: Any) -> bool:
    """Whether an authored document carries the opt-in, in any spelling a configuration accepts.

    The configurations read the field as a pydantic ``bool``, which also takes ``1``, ``"yes"``
    and ``"on"``. This reads it the same way.
    """
    if not isinstance(document, Mapping):
        return False
    try:
        return _OPT_IN.validate_python(document.get(OPT_IN_FIELD, False))
    except ValidationError:
        return False


def require_experimental_opt_in(model: BaseModel, *, allowed: bool) -> tuple[str, ...]:
    """Return the experimental options in use; raise ``ValueError`` if any are set without opt-in.

    Call it from the root configuration's ``model_validator(mode="after")`` with
    ``allowed=self.allow_experimental``. Nested validators have already run by then, so a
    configuration that is invalid for another reason reports that reason first.
    """
    labels = experimental_options_in_use(model)
    if labels and not allowed:
        raise ValueError(opt_in_error_message(labels))
    return labels


def warn_experimental_options(
    labels: Sequence[str], *, app: str, stacklevel: int = 2
) -> tuple[str, ...]:
    """Emit one :class:`ExperimentalOptionWarning` listing ``labels``; do nothing when empty.

    Applications call it once at the start of a run. Returns the labels as a tuple so the
    caller can write the same list into the run's output metadata.
    """
    labels = tuple(labels)
    if labels:
        warnings.warn(
            f"{app}: this run uses experimental options: {', '.join(labels)}. They may change "
            "or be removed in any minor release without a deprecation period.",
            ExperimentalOptionWarning,
            stacklevel=stacklevel + 1,
        )
    return labels


# --- JSON Schema side --------------------------------------------------------------------------


def _resolve_ref(root: Mapping[str, Any], node: Any) -> Any:
    hops = 0
    while isinstance(node, Mapping) and isinstance(node.get("$ref"), str):
        ref = node["$ref"]
        if not ref.startswith("#"):
            return node
        target: Any = root
        for token in parse_pointer(ref[1:]):
            if not isinstance(target, Mapping) or token not in target:
                return node
            target = target[token]
        node = target
        hops += 1
        if hops > 64:
            raise ValueError(f"schema reference cycle at {ref!r}")
    return node


def _expand(root: Mapping[str, Any], node: Any) -> list[Mapping[str, Any]]:
    """The schema node plus the branches of any ``anyOf``/``oneOf``/``allOf``, refs resolved."""
    out: list[Mapping[str, Any]] = []
    pending = [node]
    while pending:
        current = _resolve_ref(root, pending.pop(0))
        if not isinstance(current, Mapping):
            continue
        out.append(current)
        for key in ("anyOf", "oneOf", "allOf"):
            branches = current.get(key)
            if isinstance(branches, list):
                pending.extend(branches)
    return out


def _children(node: Mapping[str, Any], token: str) -> list[Any]:
    properties = node.get("properties")
    if isinstance(properties, Mapping) and token in properties:
        return [properties[token]]
    if token.isdigit():
        items = node.get("items")
        if isinstance(items, Mapping):
            return [items]
        prefix = node.get("prefixItems")
        if isinstance(prefix, list) and int(token) < len(prefix):
            return [prefix[int(token)]]
    additional = node.get("additionalProperties")
    if isinstance(additional, Mapping):
        return [additional]
    return []


def _schema_steps(root: Mapping[str, Any], pointer: str) -> list[list[Mapping[str, Any]]]:
    """For each token of ``pointer``, the schema nodes (unresolved and resolved) it reaches."""
    frontier: list[Mapping[str, Any]] = _expand(root, root)
    steps: list[list[Mapping[str, Any]]] = []
    for token in parse_pointer(pointer):
        raw: list[Any] = [child for node in frontier for child in _children(node, token)]
        if not raw:
            return steps
        reached = [node for node in raw if isinstance(node, Mapping)]
        for node in raw:
            reached.extend(_expand(root, node))
        steps.append(reached)
        frontier = reached
    return steps


def schema_marks_experimental(root: Mapping[str, Any], pointer: str) -> bool:
    """True when the schema marks the field at ``pointer``, or a field above it, experimental."""
    return any(
        node.get(MATURITY_KEY) == _EXPERIMENTAL
        for step in _schema_steps(root, pointer)
        for node in step
    )


def schema_experimental_values(root: Mapping[str, Any], pointer: str) -> frozenset[Any]:
    """The values the schema marks experimental for the field at ``pointer``."""
    steps = _schema_steps(root, pointer)
    if len(steps) != len(parse_pointer(pointer)):
        return frozenset()
    values: set[Any] = set()
    for node in steps[-1] if steps else ():
        marked = node.get(EXPERIMENTAL_VALUES_KEY)
        if isinstance(marked, list):
            values.update(marked)
    return frozenset(values)


def schema_experimental_pointers(root: Mapping[str, Any]) -> tuple[str, ...]:
    """Pointer templates of every marked property (``/materials/0/...``; arrays as ``0``)."""
    found: list[str] = []

    def visit(node: Any, pointer: str, stack: frozenset[int]) -> None:
        for current in _expand(root, node):
            if id(current) in stack:
                continue
            inner = stack | {id(current)}
            properties = current.get("properties")
            if isinstance(properties, Mapping):
                for name, child in properties.items():
                    child_pointer = f"{pointer}/{name}"
                    if isinstance(child, Mapping) and (
                        child.get(MATURITY_KEY) == _EXPERIMENTAL
                        or child.get(EXPERIMENTAL_VALUES_KEY)
                    ):
                        found.append(child_pointer)
                    visit(child, child_pointer, inner)
            items = current.get("items")
            if isinstance(items, Mapping):
                visit(items, f"{pointer}/0", inner)

    visit(root, "", frozenset())
    return tuple(dict.fromkeys(found))


def hide_experimental_fields(view: AuthoringView, schema_root: Mapping[str, Any]) -> AuthoringView:
    """Return ``view`` without the fields whose pointer the schema marks experimental.

    Guided views call this so experimental fields stay out of sight by default; the
    complete-document view keeps them, and the schema it edits carries the marker. A block
    left without fields, and a page left without blocks, is dropped too.
    """
    pages = []
    for page in view.pages:
        blocks = []
        for block in page.blocks:
            fields = tuple(
                field
                for field in block.fields
                if not schema_marks_experimental(schema_root, field.pointer)
            )
            if fields:
                blocks.append(block.model_copy(update={"fields": fields}))
        if blocks:
            pages.append(page.model_copy(update={"blocks": tuple(blocks)}))
    return view.model_copy(update={"pages": tuple(pages)})


__all__ = [
    "EXPERIMENTAL_VALUES_KEY",
    "MATURITY_KEY",
    "OPT_IN_FIELD",
    "ExperimentalOptionWarning",
    "ExperimentalUse",
    "asks_for_opt_in",
    "experimental_field",
    "experimental_options_in_use",
    "experimental_values",
    "find_experimental_uses",
    "hide_experimental_fields",
    "opt_in_error_message",
    "opts_in",
    "require_experimental_opt_in",
    "schema_experimental_pointers",
    "schema_experimental_values",
    "schema_marks_experimental",
    "warn_experimental_options",
]
