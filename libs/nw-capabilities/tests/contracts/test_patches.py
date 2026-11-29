"""RFC 6902 subset: typed values, atomicity, and the frozen operation set.

The "property" tests here sweep a deterministic corpus (every pointer in a
document crossed with every JSON value kind) rather than pulling in a
random-generation dependency. The properties are the same; the failures are
reproducible.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from copy import deepcopy
from typing import Any

import pytest
from pydantic import ValidationError

from nw_capabilities.contracts import (
    EXCLUDED_OPERATIONS,
    AddOperation,
    JsonPatch,
    PatchApplicationError,
    PatchOp,
    PatchTestFailed,
    RemoveOperation,
    TestOperation,
    apply_patch,
    json_equal,
    parent_pointer,
    resolve_pointer,
)

FixtureLoader = Callable[[str], Any]
PointerWalker = Callable[[Any], list[str]]

# One of every JSON value kind, including the ones a string-coercing
# implementation loses.
VALUE_CORPUS: tuple[Any, ...] = (
    None,
    True,
    False,
    0,
    -1,
    1.5,
    1e-10,
    "",
    "text",
    "\u03c3_yield",  # escaped: keeps ruff's ambiguous-unicode rules on for this package
    [],
    [1, "two", None, False],
    {},
    {"nested": {"deep": [1, 2]}},
)

DOCUMENT_CORPUS: tuple[Any, ...] = (
    {"a": 1, "b": {"c": [1, 2, 3]}, "": 0},
    {"a/b": {"a~b": [{"x": None}]}},
    {"materials": [{"name": "\u03c3", "unit": "MPa"}], "flags": [True, False]},
)


def test_typed_value_cases_apply(load_fixture: FixtureLoader) -> None:
    fixture = load_fixture("documents/patches/typed_values.json")
    for case in fixture["cases"]:
        patch = JsonPatch.model_validate(case["patch"])
        result = apply_patch(case["document"], patch)
        assert json_equal(result, case["expect"]), case["name"]


def test_failing_cases_fail_and_change_nothing(load_fixture: FixtureLoader) -> None:
    fixture = load_fixture("documents/patches/typed_values.json")
    errors = {"PatchTestFailed": PatchTestFailed, "PatchApplicationError": PatchApplicationError}
    for case in fixture["failing_cases"]:
        document = case["document"]
        before = deepcopy(document)
        patch = JsonPatch.model_validate(case["patch"])
        with pytest.raises(errors[case["error"]]):
            apply_patch(document, patch)
        assert document == before, case["name"]


def test_rejected_patch_documents_never_validate(load_fixture: FixtureLoader) -> None:
    fixture = load_fixture("documents/patches/rejected.json")
    for case in fixture["cases"]:
        with pytest.raises(ValidationError):
            JsonPatch.model_validate(case["patch"])


def test_move_and_copy_are_named_in_the_rejection() -> None:
    for op in sorted(EXCLUDED_OPERATIONS):
        with pytest.raises(ValidationError, match="frozen protocol v1 subset"):
            JsonPatch.model_validate([{"op": op, "from": "/a", "path": "/b"}])


def test_frozen_subset_is_exactly_four_operations() -> None:
    assert {member.value for member in PatchOp} == {"add", "remove", "replace", "test"}
    assert sorted(EXCLUDED_OPERATIONS) == ["copy", "move"]


def test_add_requires_a_value_but_accepts_json_null() -> None:
    with pytest.raises(ValidationError):
        AddOperation(path="/a")
    assert AddOperation(path="/a", value=None).value is None


def test_patch_json_round_trip_preserves_types() -> None:
    patch = JsonPatch.model_validate(
        [
            {"op": "add", "path": "/flag", "value": True},
            {"op": "add", "path": "/count", "value": 0},
            {"op": "add", "path": "/nothing", "value": None},
            {"op": "add", "path": "/nested", "value": {"xs": [1, 2.5]}},
        ]
    )
    wire = json.loads(json.dumps(patch.model_dump(mode="json")))
    assert wire == [
        {"op": "add", "path": "/flag", "value": True},
        {"op": "add", "path": "/count", "value": 0},
        {"op": "add", "path": "/nothing", "value": None},
        {"op": "add", "path": "/nested", "value": {"xs": [1, 2.5]}},
    ]
    assert JsonPatch.model_validate(wire).model_dump(mode="json") == wire


# --- deterministic property sweeps ----------------------------------------- #


def test_property_test_then_replace_holds_at_every_pointer(all_pointers: PointerWalker) -> None:
    """``test`` at a pointer always matches what resolves there, and ``replace``
    puts back exactly the value it was given, for every value kind."""
    for document in DOCUMENT_CORPUS:
        for pointer in all_pointers(document):
            if pointer == "":
                continue
            actual = resolve_pointer(document, pointer)
            apply_patch(document, [TestOperation(path=pointer, value=actual)])
            for value in VALUE_CORPUS:
                patched = apply_patch(
                    document,
                    JsonPatch.model_validate([{"op": "replace", "path": pointer, "value": value}]),
                )
                assert json_equal(resolve_pointer(patched, pointer), value), (pointer, value)


def test_property_add_then_remove_restores_the_document(all_pointers: PointerWalker) -> None:
    for document in DOCUMENT_CORPUS:
        for pointer in all_pointers(document):
            if pointer == "":
                continue
            parent_path, _ = parent_pointer(pointer)
            parent = resolve_pointer(document, parent_path)
            if not isinstance(parent, dict):
                continue
            for value in VALUE_CORPUS:
                added = f"{parent_path}/injected"
                patched = apply_patch(
                    document,
                    JsonPatch.model_validate(
                        [
                            {"op": "add", "path": added, "value": value},
                            {"op": "remove", "path": added},
                        ]
                    ),
                )
                assert patched == document


def test_property_apply_patch_never_mutates_its_input(all_pointers: PointerWalker) -> None:
    for document in DOCUMENT_CORPUS:
        for pointer in all_pointers(document):
            if pointer == "":
                continue
            before = deepcopy(document)
            apply_patch(document, [RemoveOperation(path=pointer)])
            assert document == before, pointer


def test_property_values_are_deep_copied_into_the_result() -> None:
    """A caller's object must not be aliased into the patched document."""
    shared = {"mutable": True}
    result = apply_patch({}, [AddOperation(path="/x", value=shared)])
    shared["mutable"] = False
    assert result["x"] == {"mutable": True}


def test_json_equality_is_json_equality_not_python_equality() -> None:
    assert json_equal(1, 1.0)
    assert not json_equal(True, 1)
    assert not json_equal(False, 0)
    assert not json_equal("1", 1)
    assert not json_equal({"a": 1}, {"a": 1, "b": 2})
    assert not json_equal([1, 2], [2, 1])
    assert json_equal({"a": [1, {"b": None}]}, {"a": [1, {"b": None}]})
    assert not json_equal({}, [])
