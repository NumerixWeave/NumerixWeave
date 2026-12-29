"""Readable names go into an exported schema, and a bad table is reported line by line."""

from __future__ import annotations

from copy import deepcopy

import pytest
from pydantic import BaseModel, Field

from nw_capabilities.field_titles import apply_field_titles, label_problems, title_problems


class _Grid(BaseModel):
    dx: float
    n_max: int = 1


class _Case(BaseModel):
    grid: _Grid = Field(description="The grid.")
    coarse: _Grid | None = None
    name: str


TITLES = {
    "_Grid.dx": "Voxel spacing",
    "_Grid.n_max": "Largest number of voxels",
    "_Case.grid": "Grid",
    "_Case.coarse": "Coarse grid",
    "_Case.name": "Case name",
}


def _schema() -> dict:
    return _Case.model_json_schema()


def _problems(**changes: str) -> list[str]:
    titles = TITLES | {key.replace("__", "."): title for key, title in changes.items()}
    return title_problems(_schema(), titles, root_name="_Case")


def test_the_names_are_written_in_place_also_beside_a_reference() -> None:
    root = _schema()
    before = deepcopy(root)
    assert apply_field_titles(root, TITLES, root_name="_Case") is None

    assert root["$defs"]["_Grid"]["properties"]["dx"]["title"] == "Voxel spacing"
    assert root["$defs"]["_Grid"]["properties"]["n_max"]["title"] == "Largest number of voxels"
    assert root["properties"]["name"]["title"] == "Case name"
    grid = root["properties"]["grid"]
    assert grid == {**before["properties"]["grid"], "title": "Grid"}
    assert grid["$ref"] == "#/$defs/_Grid"
    assert root["properties"]["coarse"] == {
        **before["properties"]["coarse"],
        "title": "Coarse grid",
    }
    # The names of the classes stay.
    assert root["$defs"]["_Grid"]["title"] == before["$defs"]["_Grid"]["title"]
    assert root["title"] == before["title"]


def test_a_field_without_a_name_keeps_its_title() -> None:
    root = _schema()
    before = deepcopy(root)
    apply_field_titles(root, {"_Grid.unknown": "Nothing"}, root_name="_Case")
    assert root == before


def test_a_complete_table_has_no_problems() -> None:
    assert _problems() == []


def test_a_missing_name_and_an_unknown_field_are_reported() -> None:
    titles = {key: title for key, title in TITLES.items() if key != "_Grid.dx"}
    titles["_Grid.dy"] = "Spacing in y"
    assert title_problems(_schema(), titles, root_name="_Case") == [
        "_Grid.dx: no name",
        "_Grid.dy: no such field",
    ]


@pytest.mark.parametrize("title", ["", " Voxel spacing", "voxel_spacing", "Voxel spacing."])
def test_an_unreadable_name_is_reported(title: str) -> None:
    assert _problems(_Grid__dx=title) == [f"_Grid.dx: {title!r} is not a readable name"]


def test_a_name_has_at_most_sixty_characters() -> None:
    assert _problems(_Grid__dx="x" * 60) == []
    assert _problems(_Grid__dx="x" * 61) == ["_Grid.dx: the name has 61 characters, at most 60"]


def test_a_name_is_used_once_in_a_class_whatever_its_case() -> None:
    assert _problems(_Grid__n_max="Voxel Spacing") == ["_Grid.n_max: has the same name as _Grid.dx"]
    # Another class may use it again.
    assert _problems(_Case__name="Voxel spacing") == []


def test_a_label_that_differs_from_the_schema_is_reported() -> None:
    root = {
        "$defs": {
            "_A": {"title": "_A", "properties": {"x": {"title": "Width"}}},
            "_B": {"title": "_B", "properties": {"x": {"title": "Height"}}},
        },
        "properties": {
            "parts": {
                "title": "Parts",
                "items": {"anyOf": [{"$ref": "#/$defs/_A"}, {"$ref": "#/$defs/_B"}]},
            }
        },
    }
    good = {"/parts": {"Parts", "Count of the parts"}, "/parts/0/x": {"Width"}, "/other": {"Any"}}
    assert label_problems(good, root, other={"Count of the parts"}) == []
    assert label_problems({"/parts/0/x": {"Depth"}}, root) == [
        "/parts/0/x: 'Depth' on the page, ['Height', 'Width'] in the schema"
    ]
