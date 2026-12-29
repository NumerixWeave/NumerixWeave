"""The TiPF schema's experimental markers are pinned, hidden from the guided view, and opt-in."""

from __future__ import annotations

from pathlib import Path

import yaml

from nw_capabilities.contracts import DocumentEnvelope, DocumentSource, SourceFormat
from nw_capabilities.experimental import (
    schema_experimental_pointers,
    schema_experimental_values,
    schema_marks_experimental,
)
from tipf.capabilities.documents import (
    DOCUMENT_VERSION,
    SCHEMA_ID,
    evaluate_document,
    schema_bundle,
)
from tipf.capabilities.provider import TipfCapabilityProvider

REPO_ROOT = Path(__file__).resolve().parents[4]
VALID_CASE = REPO_ROOT / "examples/pf/demos/05_binary_allen_cahn_mixed_bc_3d/config.yaml"


#: Whole fields marked experimental (any non-default value). A new marker must be listed
#: here and in the Experimental tier of docs/apps/tipf/api/stability.md.
MARKED_FIELDS = {
    "/parallel/decomposition",
    "/restart/checkpoint_frequency",
    "/restart/restart_from",
    "/solver/implicit/fallback",
}
#: Fields of which only some values are experimental; same listing rule.
MARKED_VALUES = {
    "/physics/anisotropy/kind": frozenset({"cubic"}),
    "/parallel/transport": frozenset({"nccl", "nccl_native"}),
    "/solver/implicit/concentration_update": frozenset({"linearly_implicit"}),
}


def test_marker_inventory_is_pinned() -> None:
    root = schema_bundle().root
    assert set(schema_experimental_pointers(root)) == MARKED_FIELDS | set(MARKED_VALUES)
    for pointer in MARKED_FIELDS:
        assert schema_marks_experimental(root, pointer), pointer
        assert not schema_experimental_values(root, pointer), pointer
    for pointer, values in MARKED_VALUES.items():
        assert schema_experimental_values(root, pointer) == values, pointer
        assert not schema_marks_experimental(root, pointer), pointer


def test_guided_view_carries_no_experimental_field() -> None:
    root = schema_bundle().root
    profile = TipfCapabilityProvider(repository_root=REPO_ROOT).authoring_profile()
    guided = next(view for view in profile.views if view.id == "tipf-guided")
    pointers = [
        field.pointer for page in guided.pages for block in page.blocks for field in block.fields
    ]
    assert pointers
    assert not [pointer for pointer in pointers if schema_marks_experimental(root, pointer)]


def test_document_with_the_opt_in_and_nothing_experimental_is_valid() -> None:
    authored = yaml.safe_load(VALID_CASE.read_text(encoding="utf-8"))
    authored["allow_experimental"] = True
    result = evaluate_document(
        DocumentEnvelope(
            app_id="tipf",
            schema_id=SCHEMA_ID,
            schema_version=DOCUMENT_VERSION,
            authored=authored,
            source=DocumentSource(format=SourceFormat.YAML, path=str(VALID_CASE)),
        )
    )
    assert result.valid is True, [d.message for d in result.diagnostics]
