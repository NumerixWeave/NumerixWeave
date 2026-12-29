"""Answers stay small, and a schema is read by the place in the document."""

from __future__ import annotations

from typing import Any

import pytest

from nw_capabilities.cases import CaseToolError
from nw_capabilities.cases.pages import page, size
from nw_capabilities.cases.schema_fields import fields_at

SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["grid"],
    "properties": {
        "grid": {"$ref": "#/$defs/Grid"},
        "materials": {
            "type": "array",
            "items": {"anyOf": [{"$ref": "#/$defs/Elastic"}, {"$ref": "#/$defs/Plastic"}]},
        },
        "tables": {"type": "object", "additionalProperties": {"$ref": "#/$defs/Elastic"}},
        "parent": {"anyOf": [{"$ref": "#"}, {"type": "null"}]},
    },
    "$defs": {
        "Grid": {
            "type": "object",
            "properties": {
                "dims": {"type": "array", "prefixItems": [{"type": "integer"}] * 2},
                "scheme": {"enum": ["rotated", "standard"], "default": "rotated"},
                "a/b": {"type": "number", "exclusiveMinimum": 0},
            },
        },
        "Elastic": {
            "title": "Elastic",
            "type": "object",
            "required": ["E"],
            "properties": {"E": {"type": "number", "description": "Young's modulus"}},
        },
        "Plastic": {
            "title": "Plastic",
            "type": "object",
            "properties": {"Y": {"type": "number", "maturity": "experimental"}},
        },
    },
}


def test_the_top_level_names_what_has_fields_below() -> None:
    grid, materials, tables, parent = fields_at(SCHEMA, "")
    assert grid == {"field": "grid", "type": "section", "required": True, "has_fields": True}
    assert materials["type"] == "list of (Elastic | Plastic)" and materials["has_fields"]
    assert tables["has_fields"] and parent["has_fields"]


def test_types_limits_and_defaults_are_shown() -> None:
    assert fields_at(SCHEMA, "/grid") == [
        {"field": "dims", "type": "list of (integer, integer)"},
        {"field": "scheme", "type": "'rotated' or 'standard'", "default": "rotated"},
        {"field": "a~1b", "type": "number", "exclusiveMinimum": 0},
    ]


@pytest.mark.parametrize("pointer", ["/materials/0", "/materials/*"])
def test_alternatives_name_their_section(pointer: str) -> None:
    elastic, plastic = fields_at(SCHEMA, pointer)
    assert (elastic["section"], elastic["field"], elastic["required"]) == ("Elastic", "E", True)
    assert (plastic["section"], plastic["maturity"]) == ("Plastic", "experimental")


def test_names_chosen_by_the_author_and_plain_values_are_reached() -> None:
    assert [item["field"] for item in fields_at(SCHEMA, "/tables/steel")] == ["E"]
    assert fields_at(SCHEMA, "/grid/a~1b")[0]["type"] == "number"
    assert fields_at(SCHEMA, "/parent/grid/scheme")[0]["default"] == "rotated"


def test_an_unknown_place_is_refused_by_name() -> None:
    with pytest.raises(CaseToolError, match="'spacing'"):
        fields_at(SCHEMA, "/grid/spacing")


def test_pages_cover_everything_once_and_stay_below_the_limit() -> None:
    items = [{"id": index, "text": "x" * 90} for index in range(100)]
    seen: list[Any] = []
    start: int | None = 0
    while start is not None:
        part = page(items, start, limit=1_000)
        assert part["items"] and size(part["items"]) <= 1_100 and part["total"] == 100
        seen += part["items"]
        start = part.get("next_start")
    assert seen == items
    assert page(items, 500) == {"items": [], "total": 100}


def test_one_oversized_item_does_not_stop_the_page() -> None:
    part = page([{"rows": list(range(5_000))}, {"id": 1}], limit=1_000)
    assert "omitted" in part["items"][0] and part["items"][1] == {"id": 1}
    assert size(page([{"text": "x" * 9_000}])) < 2_100


def test_a_section_is_introduced_by_what_the_schema_says_of_it() -> None:
    law = {
        "title": "PowerLaw",
        "description": "sigma_y = sigma0 + K * eps^n",
        "type": "object",
        "properties": {"K": {"type": "number", "description": "Hardening coefficient"}},
    }
    root = {"type": "object", "properties": {"law": law}}
    about, field = fields_at(root, "/law")
    assert about == {"about": "sigma_y = sigma0 + K * eps^n"}
    assert field["field"] == "K"


def test_a_list_of_sections_shows_the_fields_of_its_entries() -> None:
    entry = {"title": "Load", "type": "object", "properties": {"region": {"type": "string"}}}
    root = {
        "type": "object",
        "properties": {
            "loads": {"type": "array", "items": entry},
            "names": {"type": "array", "items": {"type": "string"}},
        },
    }
    assert [item["field"] for item in fields_at(root, "/loads")] == ["region"]
    assert fields_at(root, "/loads") == fields_at(root, "/loads/0")
    assert [item["type"] for item in fields_at(root, "/names")] == ["list of (string)"]
