"""RFC 6901 conformance: escaping, arrays, resolution, and dotted-path rejection."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from nw_capabilities.contracts import (
    PointerResolutionError,
    PointerSyntaxError,
    escape_token,
    format_pointer,
    is_valid_pointer,
    looks_like_dotted_path,
    parent_pointer,
    parse_array_index,
    parse_pointer,
    pointer_exists,
    resolve_pointer,
    unescape_token,
)

FixtureLoader = Callable[[str], Any]
PointerWalker = Callable[[Any], list[str]]


def test_rfc6901_section_5_resolves(load_fixture: FixtureLoader) -> None:
    fixture = load_fixture("documents/pointers/rfc6901.json")
    document = fixture["document"]
    for pointer in fixture["whole_document_pointers"]:
        assert resolve_pointer(document, pointer) == document
    for case in fixture["resolve"]:
        assert resolve_pointer(document, case["pointer"]) == case["value"], case["pointer"]


def test_rfc6901_invalid_syntax_is_rejected(load_fixture: FixtureLoader) -> None:
    fixture = load_fixture("documents/pointers/rfc6901.json")
    for case in fixture["invalid_syntax"]:
        assert not is_valid_pointer(case["pointer"]), case
        with pytest.raises(PointerSyntaxError):
            resolve_pointer(fixture["document"], case["pointer"])


def test_rfc6901_unresolvable_pointers_are_syntactically_fine(
    load_fixture: FixtureLoader,
) -> None:
    fixture = load_fixture("documents/pointers/rfc6901.json")
    for case in fixture["unresolvable"]:
        assert is_valid_pointer(case["pointer"]), case
        with pytest.raises(PointerResolutionError):
            resolve_pointer(fixture["document"], case["pointer"])
        assert not pointer_exists(fixture["document"], case["pointer"])


def test_escaped_and_unicode_keys_resolve(load_fixture: FixtureLoader) -> None:
    fixture = load_fixture("documents/pointers/escaping_and_unicode.json")
    document = fixture["document"]
    for case in fixture["resolve"]:
        assert resolve_pointer(document, case["pointer"]) == case["value"], case["pointer"]


def test_tokens_round_trip_through_escaping(load_fixture: FixtureLoader) -> None:
    fixture = load_fixture("documents/pointers/escaping_and_unicode.json")
    for tokens in fixture["round_trip_tokens"]:
        pointer = format_pointer(tokens)
        assert parse_pointer(pointer) == tuple(tokens)


def test_every_pointer_in_a_document_round_trips(
    load_fixture: FixtureLoader, all_pointers: PointerWalker
) -> None:
    """Enumerate the document's own pointer space instead of hand-picking cases."""
    for name in ("documents/pointers/rfc6901.json", "documents/pointers/escaping_and_unicode.json"):
        document = load_fixture(name)["document"]
        pointers = all_pointers(document)
        assert len(pointers) > 10
        for pointer in pointers:
            assert format_pointer(parse_pointer(pointer)) == pointer
            assert pointer_exists(document, pointer)


def test_a_json_null_exists() -> None:
    document = {"a": None}
    assert resolve_pointer(document, "/a") is None
    assert pointer_exists(document, "/a")
    assert not pointer_exists(document, "/b")


def test_default_is_returned_instead_of_raising() -> None:
    sentinel = object()
    assert resolve_pointer({}, "/missing", default=sentinel) is sentinel


def test_escaping_order_is_not_reversible_by_accident() -> None:
    # "~1" escaped must survive: ~ first, then /, and unescape in the reverse order.
    assert escape_token("~1") == "~01"
    assert unescape_token("~01") == "~1"
    assert escape_token("a/b~c") == "a~1b~0c"
    assert unescape_token("a~1b~0c") == "a/b~c"


def test_dotted_paths_are_named_as_such() -> None:
    assert looks_like_dotted_path("solver.max_iterations")
    assert not looks_like_dotted_path("/solver/max_iterations")
    with pytest.raises(PointerSyntaxError, match="legacy dotted path"):
        parse_pointer("solver.max_iterations")


def test_array_index_syntax() -> None:
    assert parse_array_index("0", 3) == 0
    assert parse_array_index("2", 3) == 2
    assert parse_array_index("-", 3, allow_append=True) == 3
    assert parse_array_index("3", 3, allow_append=True) == 3
    for bad in ("01", "-1", "1.0", "", "x", "\u0661"):  # \u0661 is an Arabic-Indic digit
        with pytest.raises(PointerResolutionError):
            parse_array_index(bad, 3)
    with pytest.raises(PointerResolutionError):
        parse_array_index("-", 3)
    with pytest.raises(PointerResolutionError):
        parse_array_index("3", 3)


def test_parent_pointer_splits_the_last_token() -> None:
    assert parent_pointer("/a/b") == ("/a", "b")
    assert parent_pointer("/a~1b") == ("", "a/b")
    with pytest.raises(PointerSyntaxError):
        parent_pointer("")


def test_resolution_error_names_the_failing_prefix() -> None:
    with pytest.raises(PointerResolutionError, match=r"failed at '/a/b/c'"):
        resolve_pointer({"a": {"b": {}}}, "/a/b/c/d")
