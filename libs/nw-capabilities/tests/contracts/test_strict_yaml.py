"""Repeated keys are refused; everything else loads as the standard parsers load it."""

from __future__ import annotations

import json

import pytest
import yaml

from nw_capabilities.strict_yaml import (
    MAX_DEPTH,
    DuplicateKeyError,
    load_json,
    load_yaml,
    non_finite_pointer,
)


def test_a_repeated_nested_key_names_its_pointer_and_both_lines() -> None:
    text = "loading:\n  components:\n    - field: eps_xy\n      value: 0.0005\n      value: 0.01\n"

    with pytest.raises(DuplicateKeyError) as raised:
        load_yaml(text)

    assert raised.value.pointer == "/loading/components/0/value"
    assert (raised.value.first_line, raised.value.line) == (4, 5)
    assert "'value'" in str(raised.value)


@pytest.mark.parametrize("text", ["a: 1\n'a': 2\n", "1: x\n0x1: y\n", "{a: 1, a: 1}"])
def test_keys_are_compared_as_the_loaded_mapping_compares_them(text: str) -> None:
    with pytest.raises(DuplicateKeyError):
        load_yaml(text)


def test_a_repeated_key_inside_an_anchor_is_found() -> None:
    with pytest.raises(DuplicateKeyError) as raised:
        load_yaml("base: &b {k: 1, k: 2}\nuse: *b\n")
    assert raised.value.pointer == "/base/k"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "a: 1\nb: [1, 2.5, null, text]\n",
        "base: &b {k: 1, m: 2}\nuse:\n  <<: *b\n  k: 3\n",
        "same: {k: 1}\nother: {k: 1}\n",
        "- {k: 1}\n- {k: 2}\n",
    ],
)
def test_valid_documents_load_as_safe_load_does(text: str) -> None:
    assert load_yaml(text) == yaml.safe_load(text)


def test_yaml_errors_stay_yaml_errors() -> None:
    with pytest.raises(yaml.YAMLError):
        load_yaml("a: [1\n")
    with pytest.raises(yaml.YAMLError):
        load_yaml("a: !!python/object:os.system {}\n")


def test_json_objects_refuse_a_repeated_key() -> None:
    assert load_json('{"a": {"b": 1}}') == {"a": {"b": 1}}
    with pytest.raises(DuplicateKeyError, match="'b'"):
        load_json('{"a": {"b": 1, "b": 2}}')
    with pytest.raises(json.JSONDecodeError):
        load_json("{")


def test_non_finite_values_are_located() -> None:
    assert non_finite_pointer(load_yaml("a: [1.0, .inf]\n")) == "/a/1"
    assert non_finite_pointer({"a/b": float("nan")}) == "/a~1b"
    assert non_finite_pointer({"a": [1, 2.0, "nan", None, True]}) is None


_ALIASES = "a0: &a0 [x, x, x, x, x, x, x, x, x, x]\n" + "".join(
    f"a{n}: &a{n} [{', '.join([f'*a{n - 1}'] * 10)}]\n" for n in range(1, 9)
)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("a: " + "[" * 3000 + "]" * 3000, "nested deeper"),
        ("".join(" " * n + "a:\n" for n in range(MAX_DEPTH + 5)), "nested deeper"),
        (_ALIASES, "once its aliases are written out"),
        ("a: &a [*a]\n", "line 1 contains an alias of itself"),
        ("&a a: &b {c: *b}\n", "contains an alias of itself"),
        ("a: " + "9" * 5000 + "\n", "a value cannot be read"),
        ("a: 2026-13-45\n", "a value cannot be read"),
        ('a: "\\ud800"\n', "half of a character pair"),
        ('a: ["b\\0"]\n', "null character"),
    ],
    ids=[
        "deep lists",
        "deep mappings",
        "aliases",
        "alias of itself in a list",
        "alias of itself in a mapping",
        "digits",
        "date",
        "surrogate",
        "null",
    ],
)
def test_yaml_that_no_configuration_needs_is_refused_as_yaml(text: str, message: str) -> None:
    for allow in (False, True):
        with pytest.raises(yaml.YAMLError, match=message):
            load_yaml(text, allow_repeated_keys=allow)


@pytest.mark.parametrize(
    "text", ["[" * 100_000, "[" * 200 + "]" * 200, "[" + "9" * 5000 + "]", '["\\ud800"]']
)
def test_json_that_no_configuration_needs_is_refused_as_yaml_is(text: str) -> None:
    with pytest.raises((yaml.YAMLError, json.JSONDecodeError)):
        load_json(text)


def test_repeated_keys_can_be_allowed_to_recognize_a_document() -> None:
    assert load_yaml("a: 1\na: 2\n", allow_repeated_keys=True) == {"a": 2}
    assert load_json('{"a": 1, "a": 2}', allow_repeated_keys=True) == {"a": 2}


def test_shared_values_and_long_lists_are_ordinary() -> None:
    text = "base: &b [1, 2]\n" + "".join(f"u{n}: *b\n" for n in range(500))
    assert load_yaml(text) == yaml.safe_load(text)
