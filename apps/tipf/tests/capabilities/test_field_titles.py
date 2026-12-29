"""Every field of a TiPF case has a readable name, and the texts describe the case."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from nw_capabilities.field_titles import label_problems, page_labels, title_problems
from tipf.capabilities.documents import schema_bundle
from tipf.capabilities.field_titles import FIELD_TITLES
from tipf.capabilities.provider import TipfCapabilityProvider

#: Keys of a dumped workflow or view that hold text for a reader.
TEXT_KEYS = frozenset({"title", "description", "label", "message", "note", "text"})


def _texts(node: Any) -> Iterator[str]:
    if isinstance(node, dict):
        for key, value in node.items():
            if key in TEXT_KEYS and isinstance(value, str):
                yield value
            elif key != "seed":  # the document itself
                yield from _texts(value)
    elif isinstance(node, list):
        for item in node:
            yield from _texts(item)


def test_every_field_has_one_readable_name() -> None:
    assert title_problems(schema_bundle().root, FIELD_TITLES, root_name="SimConfig") == []


def test_a_field_has_the_same_name_on_a_page_and_in_the_schema() -> None:
    labels = page_labels(TipfCapabilityProvider().authoring_profile())
    assert label_problems(labels, schema_bundle().root, other={"Temperature [K]"}) == []


def test_the_exported_schema_carries_the_names() -> None:
    root = schema_bundle().root
    definitions = root["$defs"]
    assert definitions["TimeConfig"]["properties"]["dt"]["title"] == "Time step"
    assert (
        definitions["GridConfig"]["properties"]["n_cells_interface"]["title"]
        == "Cells across the interface"
    )
    assert definitions["FieldBCConfig"]["properties"]["x_min"]["title"] == "Face at minimum x"
    # A section that is a reference, and the one that the export rewrites.
    assert root["properties"]["bc"]["title"] == "Boundary conditions"
    assert root["properties"]["version"]["title"] == "Case format version"


def test_the_workflow_and_the_forms_describe_the_case_not_the_software() -> None:
    provider = TipfCapabilityProvider()
    (workflow,) = provider.workflows()
    assert workflow.id == "tipf.schema-v2.guided"
    assert workflow.title == "Interface between two phases or grains"
    for model in (workflow, provider.authoring_profile()):
        texts = list(_texts(model.model_dump(mode="json")))
        assert texts
        for text in texts:
            assert "schema-v2" not in text.lower(), text
            assert "provider" not in text.lower(), text
