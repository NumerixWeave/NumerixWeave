"""RFC 6902 JSON Patch — the one mutation language on the wire (D-006).

**Frozen v1 subset.** ``add``, ``remove``, ``replace``, ``test``. ``move`` and
``copy`` are deliberately excluded: both are expressible as ``remove`` +
``add``, and both make a suggested fix harder to review independently
(acceptance "a suggested fix is machine-applicable and independently
reviewable") because the reviewer has to resolve a second pointer to know what
the edit does. D-006 left the subset "as later frozen in C1-2"; this module is
that freeze. A newer protocol major may widen it.

Values are full typed JSON. ``true``, ``0``, ``null``, ``[]`` and ``{}`` travel
as themselves — nothing is coerced to a string on the way through.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from enum import Enum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, RootModel, field_validator, model_validator

from .pointers import (
    ARRAY_APPEND_TOKEN,
    PointerResolutionError,
    parent_pointer,
    parse_array_index,
    resolve_pointer,
    validate_json_pointer,
)


class PatchOp(str, Enum):
    """The frozen v1 operation vocabulary. A closed set: adding one is a major."""

    ADD = "add"
    REMOVE = "remove"
    REPLACE = "replace"
    TEST = "test"


#: RFC 6902 operations that exist but are not part of protocol v1.
EXCLUDED_OPERATIONS = frozenset({"move", "copy"})


class PatchApplicationError(ValueError):
    """A patch could not be applied. The target document is left untouched."""


class PatchTestFailed(PatchApplicationError):
    """A ``test`` operation did not match — the whole patch fails (RFC 6902 §5)."""


class _Operation(BaseModel):
    """Shared config and pointer validation. ``op``/``path`` are declared by each
    subclass so the wire order stays ``{"op": ..., "path": ..., "value": ...}``."""

    model_config = ConfigDict(frozen=True, extra="allow")

    @field_validator("path", check_fields=False)
    @classmethod
    def _path_is_json_pointer(cls, value: str) -> str:
        return validate_json_pointer(value)


class AddOperation(_Operation):
    """Insert into an array (index or ``-``) or set an object member."""

    op: Literal["add"] = "add"
    path: str
    value: Any


class RemoveOperation(_Operation):
    """Remove an existing member. The target must exist."""

    op: Literal["remove"] = "remove"
    path: str


class ReplaceOperation(_Operation):
    """Replace an existing member. The target must exist."""

    op: Literal["replace"] = "replace"
    path: str
    value: Any


class TestOperation(_Operation):
    """Assert a value. Guards a suggested fix against a document that moved on."""

    # Not a pytest test class — conformance suites import this name directly.
    __test__ = False

    op: Literal["test"] = "test"
    path: str
    value: Any


PatchOperation = Annotated[
    AddOperation | RemoveOperation | ReplaceOperation | TestOperation,
    Field(discriminator="op"),
]


class JsonPatch(RootModel[tuple[PatchOperation, ...]]):
    """A JSON Patch document: a bare JSON array of operations, as in RFC 6902."""

    model_config = ConfigDict(frozen=True)

    root: tuple[PatchOperation, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def _reject_operations_outside_the_frozen_subset(cls, data: Any) -> Any:
        if isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
            for item in data:
                op = item.get("op") if isinstance(item, dict) else getattr(item, "op", None)
                if isinstance(op, str) and op in EXCLUDED_OPERATIONS:
                    raise ValueError(
                        f"operation {op!r} is outside the frozen protocol v1 subset "
                        f"{sorted(member.value for member in PatchOp)}; express it as "
                        "remove + add so the edit is reviewable on its own"
                    )
        return data

    def __iter__(self):  # type: ignore[override]
        return iter(self.root)

    def __len__(self) -> int:
        return len(self.root)

    def __getitem__(self, index: int) -> Any:
        return self.root[index]

    @property
    def operations(self) -> tuple[Any, ...]:
        return self.root


def json_equal(left: Any, right: Any) -> bool:
    """RFC 6902 §4.6 equality.

    Numbers compare numerically (``1`` equals ``1.0``); ``true`` is a JSON
    literal and never equals ``1``, which Python's ``==`` would happily accept.
    """
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left is right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(json_equal(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, (dict, list)) or isinstance(right, (dict, list)):
        return False
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if type(left) is not type(right):
        return False
    return bool(left == right)


def _add(document: Any, operation: Any) -> Any:
    if operation.path == "":
        return deepcopy(operation.value)
    parent_path, token = parent_pointer(operation.path)
    parent = resolve_pointer(document, parent_path)
    value = deepcopy(operation.value)
    if isinstance(parent, list):
        parent.insert(parse_array_index(token, len(parent), allow_append=True), value)
    elif isinstance(parent, dict):
        parent[token] = value
    else:
        raise PatchApplicationError(f"cannot add to {type(parent).__name__} at {parent_path!r}")
    return document


def _remove(document: Any, operation: Any) -> Any:
    if operation.path == "":
        raise PatchApplicationError("cannot remove the whole document")
    parent_path, token = parent_pointer(operation.path)
    parent = resolve_pointer(document, parent_path)
    if isinstance(parent, list):
        if token == ARRAY_APPEND_TOKEN:
            raise PatchApplicationError("'-' is not a removable array index")
        del parent[parse_array_index(token, len(parent))]
    elif isinstance(parent, dict):
        if token not in parent:
            raise PatchApplicationError(f"object has no member {token!r} at {operation.path!r}")
        del parent[token]
    else:
        raise PatchApplicationError(
            f"cannot remove from {type(parent).__name__} at {parent_path!r}"
        )
    return document


def _replace(document: Any, operation: Any) -> Any:
    if operation.path == "":
        return deepcopy(operation.value)
    # RFC 6902: replace is remove-then-add, so the target must already exist.
    resolve_pointer(document, operation.path)
    return _add(_remove(document, operation), operation)


def _test(document: Any, operation: Any) -> Any:
    actual = resolve_pointer(document, operation.path)
    if not json_equal(actual, operation.value):
        raise PatchTestFailed(
            f"test at {operation.path!r} failed: expected {operation.value!r}, found {actual!r}"
        )
    return document


_HANDLERS = {
    PatchOp.ADD: _add,
    PatchOp.REMOVE: _remove,
    PatchOp.REPLACE: _replace,
    PatchOp.TEST: _test,
}


def apply_patch(document: Any, patch: JsonPatch | Sequence[Any]) -> Any:
    """Apply a patch and return a new document. ``document`` is never mutated.

    All-or-nothing (RFC 6902 §5): the work happens on a deep copy, so a failing
    operation leaves the caller's document exactly as it was.
    """
    operations = patch.operations if isinstance(patch, JsonPatch) else tuple(patch)
    result = deepcopy(document)
    for index, operation in enumerate(operations):
        try:
            result = _HANDLERS[PatchOp(operation.op)](result, operation)
        except PointerResolutionError as exc:
            raise PatchApplicationError(f"operation {index} ({operation.op}): {exc}") from None
        except PatchApplicationError as exc:
            raise type(exc)(f"operation {index} ({operation.op}): {exc}") from None
    return result
