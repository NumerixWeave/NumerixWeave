"""Contract of the experimental-option marker, collector, opt-in check and guided-view filter."""

from __future__ import annotations

import warnings
from typing import Literal

import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from nw_capabilities.contracts import (
    AuthoringBlock,
    AuthoringField,
    AuthoringPage,
    AuthoringView,
)
from nw_capabilities.experimental import (
    OPT_IN_FIELD,
    ExperimentalOptionWarning,
    experimental_field,
    experimental_options_in_use,
    experimental_values,
    find_experimental_uses,
    hide_experimental_fields,
    opts_in,
    require_experimental_opt_in,
    schema_experimental_pointers,
    schema_experimental_values,
    schema_marks_experimental,
    warn_experimental_options,
)


class Split(BaseModel):
    model_config = ConfigDict(extra="forbid")

    drive: Literal["asb", "spall", "modal"] = Field(
        default="asb", json_schema_extra=experimental_values("modal")
    )
    escape_hatch: bool = Field(default=False, json_schema_extra=experimental_field())
    stable_knob: float = 1.0


class Section(BaseModel):
    model_config = ConfigDict(extra="forbid")

    level: int = 0


class Root(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "case"
    split: Split = Field(default_factory=Split)
    splits: list[Split] = Field(default_factory=list)
    by_name: dict[str, Split] = Field(default_factory=dict)
    optional_split: Split | None = None
    section: Section = Field(default_factory=Section, json_schema_extra=experimental_field())
    tags: list[Literal["a", "b", "beta"]] = Field(
        default_factory=list, json_schema_extra=experimental_values("beta")
    )
    allow_experimental: bool = False

    @model_validator(mode="after")
    def _opt_in(self) -> Root:
        require_experimental_opt_in(self, allowed=self.allow_experimental)
        return self


def _unchecked(**data) -> Root:
    return Root.model_validate({**data, OPT_IN_FIELD: True})


@pytest.mark.parametrize(
    "value",
    [True, 1, 1.0, "true", "yes", "on", "1", "t", "Y", False, 0, "off", "no", 2, None, "maybe", []],
)
def test_the_opt_in_is_read_as_a_configuration_reads_it(value: object) -> None:
    try:
        expected = Root.model_validate({OPT_IN_FIELD: value}).allow_experimental
    except ValidationError:
        expected = False
    assert opts_in({OPT_IN_FIELD: value}) is expected


def test_a_document_without_the_opt_in_does_not_opt_in() -> None:
    assert not any(opts_in(document) for document in ({}, None, [OPT_IN_FIELD], "text"))


def test_markers_are_plain_json_schema_metadata() -> None:
    assert experimental_field() == {"maturity": "experimental"}
    assert experimental_values("x", "y") == {"experimental_values": ["x", "y"]}
    with pytest.raises(ValueError):
        experimental_values()


def test_defaults_are_not_experimental_uses() -> None:
    assert experimental_options_in_use(Root()) == ()


def test_field_marker_reports_a_non_default_value_only() -> None:
    assert experimental_options_in_use(_unchecked(split={"escape_hatch": True})) == (
        "split.escape_hatch",
    )
    assert experimental_options_in_use(_unchecked(split={"escape_hatch": False})) == ()


def test_value_marker_reports_only_the_marked_value() -> None:
    assert experimental_options_in_use(_unchecked(split={"drive": "modal"})) == (
        "split.drive='modal'",
    )
    assert experimental_options_in_use(_unchecked(split={"drive": "spall"})) == ()


def test_nested_lists_dicts_and_optionals_use_config_paths() -> None:
    root = _unchecked(
        splits=[{}, {"drive": "modal"}],
        by_name={"left": {"escape_hatch": True}},
        optional_split={"drive": "modal", "escape_hatch": True},
    )
    assert experimental_options_in_use(root) == (
        "splits[1].drive='modal'",
        "by_name.left.escape_hatch",
        "optional_split.drive='modal'",
        "optional_split.escape_hatch",
    )


def test_marked_section_is_reported_once_and_not_descended() -> None:
    assert experimental_options_in_use(_unchecked(section={"level": 3})) == ("section",)
    assert experimental_options_in_use(_unchecked(section={"level": 0})) == ()


def test_value_marker_on_a_list_field_names_each_element() -> None:
    uses = find_experimental_uses(_unchecked(tags=["a", "beta", "beta"]))
    assert [use.label for use in uses] == ["tags[1]='beta'", "tags[2]='beta'"]
    assert {use.kind for use in uses} == {"value"}


def test_missing_opt_in_fails_naming_every_path() -> None:
    with pytest.raises(ValidationError) as caught:
        Root.model_validate({"split": {"drive": "modal"}, "section": {"level": 1}})
    message = str(caught.value)
    assert "split.drive='modal'" in message
    assert "section" in message
    assert "allow_experimental: true" in message


def test_opt_in_without_experimental_options_is_accepted_silently() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        root = Root.model_validate({OPT_IN_FIELD: True})
    assert experimental_options_in_use(root) == ()


def test_run_warning_is_one_warning_listing_every_option() -> None:
    labels = experimental_options_in_use(_unchecked(split={"drive": "modal", "escape_hatch": True}))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        returned = warn_experimental_options(labels, app="demo")
    assert returned == labels
    assert len(caught) == 1
    assert issubclass(caught[0].category, ExperimentalOptionWarning)
    assert all(label in str(caught[0].message) for label in labels)


def test_no_options_no_warning() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert warn_experimental_options((), app="demo") == ()


def test_schema_queries_follow_refs_unions_and_arrays() -> None:
    schema = Root.model_json_schema(mode="validation")
    assert schema_marks_experimental(schema, "/split/escape_hatch")
    assert schema_marks_experimental(schema, "/splits/0/escape_hatch")
    assert schema_marks_experimental(schema, "/optional_split/escape_hatch")
    assert schema_marks_experimental(schema, "/section/level")
    assert not schema_marks_experimental(schema, "/split/drive")
    assert not schema_marks_experimental(schema, "/split/stable_knob")
    assert not schema_marks_experimental(schema, "/no/such/field")
    assert schema_experimental_values(schema, "/split/drive") == {"modal"}
    assert schema_experimental_values(schema, "/by_name/left/drive") == {"modal"}
    assert schema_experimental_values(schema, "/split/stable_knob") == frozenset()
    pointers = schema_experimental_pointers(schema)
    for expected in (
        "/split/drive",
        "/split/escape_hatch",
        "/splits/0/drive",
        "/optional_split/escape_hatch",
        "/section",
        "/tags",
    ):
        assert expected in pointers


def test_guided_view_filter_drops_marked_fields_and_empty_blocks() -> None:
    schema = Root.model_json_schema(mode="validation")
    view = AuthoringView(
        id="guided",
        title="Guided",
        pages=(
            AuthoringPage(
                id="p1",
                title="P1",
                blocks=(
                    AuthoringBlock(
                        id="b1",
                        title="B1",
                        fields=(
                            AuthoringField(pointer="/split/drive", label="Drive"),
                            AuthoringField(pointer="/split/escape_hatch", label="Escape"),
                        ),
                    ),
                    AuthoringBlock(
                        id="b2",
                        title="B2",
                        fields=(AuthoringField(pointer="/section/level", label="Level"),),
                    ),
                ),
            ),
        ),
    )
    filtered = hide_experimental_fields(view, schema)
    assert [block.id for block in filtered.pages[0].blocks] == ["b1"]
    assert [field.pointer for field in filtered.pages[0].blocks[0].fields] == ["/split/drive"]
