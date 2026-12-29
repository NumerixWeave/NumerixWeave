"""Every configuration field of TiFEM has a readable name, in the schema and on the pages."""

from __future__ import annotations

import pytest

from nw_capabilities.contracts import parse_pointer
from nw_capabilities.field_titles import label_problems, page_labels, title_problems
from tifem.capabilities.authoring import _label, build_authoring_profile
from tifem.capabilities.documents import schema_bundle
from tifem.capabilities.field_titles import FIELD_TITLES


def _fields(view_id: str) -> list:
    view = next(view for view in build_authoring_profile().views if view.id == view_id)
    return [field for page in view.pages for block in page.blocks for field in block.fields]


def test_every_field_has_one_readable_name() -> None:
    assert title_problems(schema_bundle().root, FIELD_TITLES, root_name="SimConfig") == []


@pytest.mark.parametrize(
    ("model", "field", "title"),
    [
        ("ArcLengthConfig", "dlam0", "First load factor increment"),
        ("AdaptiveTimeConfig", "dt_min", "Smallest time step"),
        ("ElasticParams", "E", "Young's modulus E"),
        ("PFParams", "ell", "Length scale ell"),
        # A field that refers to another class has the name of the field, not of the class.
        ("SolverConfig", "time", "Time stepping"),
    ],
)
def test_the_exported_schema_carries_the_names(model: str, field: str, title: str) -> None:
    assert schema_bundle().root["$defs"][model]["properties"][field]["title"] == title


def test_the_fields_of_the_root_have_names_too() -> None:
    properties = schema_bundle().root["properties"]
    assert properties["name"]["title"] == "Simulation name"
    # The version is copied when it is pinned, and keeps its name.
    assert properties["version"]["title"] == "Case format version"
    assert properties["version"]["const"] == "1.0"


def test_no_label_on_a_page_is_the_key() -> None:
    for view_id in ("tifem-guided", "tifem-expert"):
        fields = _fields(view_id)
        assert fields
        raw = [field.pointer for field in fields if field.label == parse_pointer(field.pointer)[-1]]
        assert raw == [], view_id


def test_a_field_has_the_same_name_on_a_page_and_in_the_schema() -> None:
    labels = page_labels(build_authoring_profile())
    other = {"Mesh inspection", "Region assignments", "Prepare and run"}
    assert label_problems(labels, schema_bundle().root, other=other) == []


def test_pages_take_the_names_of_the_schema() -> None:
    fields = _fields("tifem-guided")
    labels = {field.pointer: field.label for field in fields}
    assert labels["/solver/time/dt"] == "Time step"
    assert labels["/solver/mechanical/nk_krylov_maxiter"] == "Krylov limit per Newton step"
    assert labels["/materials/0/Elastic/model"] == "Elastic model"
    assert labels["/materials/0/PF_model"] == "Phase-field fracture"


def test_a_label_does_not_choose_between_sections_that_disagree() -> None:
    root = schema_bundle().root
    assert _label("/materials/0/Plastic/n", root) == "Hardening exponent n"
    # Thermal softening in Johnson-Cook, rate sensitivity in the power law and in Voce.
    assert _label("/materials/0/Plastic/m", root) == "M"
    # An entry of a list is no field, and the name of its class is no label.
    assert _label("/materials/0", root) == "0"
