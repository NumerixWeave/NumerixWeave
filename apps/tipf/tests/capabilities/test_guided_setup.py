"""The question of the model page leads to the guided workflow, which keeps the user's document."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import yaml

from nw_capabilities.contracts import (
    DocumentEnvelope,
    DocumentSource,
    SourceFormat,
    apply_workflow_seed,
    matching_workflows,
)
from tipf.capabilities.documents import APP_ID, DOCUMENT_VERSION, SCHEMA_ID
from tipf.capabilities.provider import TipfCapabilityProvider

DEMOS = Path(__file__).resolve().parents[4] / "examples/pf/demos"
MIXED_BC = DEMOS / "05_binary_allen_cahn_mixed_bc_3d/config.yaml"
THREE_PHASE = DEMOS / "01a_three_phase_liquid_layer_gb_2d/config.yaml"
#: What a user has before the model page: the case, the grid, the materials and the boundaries.
OWN_SECTIONS = ("version", "name", "grid", "materials", "bc")


def _load(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _evaluate(authored: dict):
    return TipfCapabilityProvider().evaluate(
        DocumentEnvelope(
            app_id=APP_ID,
            schema_id=SCHEMA_ID,
            schema_version=DOCUMENT_VERSION,
            authored=authored,
            source=DocumentSource(format=SourceFormat.YAML),
        )
    )


def test_each_answer_leads_to_one_workflow_or_to_the_text() -> None:
    provider = TipfCapabilityProvider()
    pages = provider.authoring_profile().views[0].pages
    page = next(page for page in pages if page.questions)
    assert page.id == "tipf-model"
    assert "multiphase_kks" in page.questions_unmatched

    (question,) = page.questions
    workflows = provider.workflows()
    matches = {
        option.id: [w.id for w in matching_workflows({question.id: option.id}, workflows)]
        for option in question.options
    }
    assert matches == {"two_phase": ["tipf.schema-v2.guided"], "three_phase": []}
    assert all(workflow.answers.keys() == {question.id} for workflow in workflows)


def test_the_groups_leave_the_grid_the_materials_and_the_boundaries_alone() -> None:
    (workflow,) = TipfCapabilityProvider().workflows()
    for operation in (*workflow.identity, *workflow.starting_values):
        assert operation.path.split("/")[1] not in OWN_SECTIONS, operation.path


def test_a_document_with_the_users_sections_becomes_a_valid_case() -> None:
    (workflow,) = TipfCapabilityProvider().workflows()
    own = {key: value for key, value in _load(MIXED_BC).items() if key in OWN_SECTIONS}
    own["output"] = {"frequency": 7}
    before = deepcopy(own)

    document = apply_workflow_seed(own, workflow)

    assert own == before
    assert {key: document[key] for key in OWN_SECTIONS} == {key: own[key] for key in OWN_SECTIONS}
    assert document["output"]["frequency"] == 7
    assert document["physics"]["model"] == "binary_allen_cahn"
    result = _evaluate(document)
    assert result.valid, [item.message for item in result.diagnostics]
    assert apply_workflow_seed(document, workflow) == document


def test_after_another_model_only_the_users_sections_are_left_to_change() -> None:
    (workflow,) = TipfCapabilityProvider().workflows()
    three_phase = _load(THREE_PHASE)

    document = apply_workflow_seed(three_phase, workflow)

    assert document["physics"]["initial_condition"] is None
    assert document["physics"]["temperature"] is None
    for section in (*OWN_SECTIONS, "time", "solver", "output"):
        assert document[section] == three_phase[section], section
    pointers = {item.pointer for item in _evaluate(document).diagnostics}
    assert "/materials/n_phases" in pointers
    assert all(p.startswith(("/materials", "/bc")) for p in pointers), pointers
