"""The answers of the Physics page lead to one workflow, and any workflow can follow any other."""

from __future__ import annotations

from copy import deepcopy
from itertools import product
from pathlib import Path
from typing import Any

import pytest

from nw_capabilities.contracts import (
    DocumentEnvelope,
    DocumentSource,
    RenderProfile,
    SourceFormat,
    Workflow,
    apply_workflow_seed,
    matching_workflows,
    resolve_pointer,
)
from nw_capabilities.provider import DocumentRefusedError
from tifem.capabilities.authoring import build_authoring_profile
from tifem.capabilities.documents import (
    DOCUMENT_VERSION,
    SCHEMA_ID,
    evaluate_document,
    normalize_document,
    render_document,
)
from tifem.capabilities.runs import prepare_tifem_run
from tifem.capabilities.workflows import build_workflows

WORKFLOWS = {workflow.id: workflow for workflow in build_workflows()}
SEEDED = {key: workflow for key, workflow in WORKFLOWS.items() if len(workflow.identity)}
EXPERIMENTAL = {"thermal_mcv"}
MISSING_BLOCK = "tifem.validation.material_block_missing"

#: The card's block that a workflow needs and a card without a damage law does not have.
NEEDED_BLOCK = {
    "pff_spall_history_seeded": "PF_model",
    "pff_spall_damage_solver": "PF_model",
    "pff_coupled_damage_solver": "PF_model",
    "pff_spall_explicit_forward_euler": "PF_model",
    "pff_coupled_explicit_forward_euler": "PF_model",
    "gtn_explicit": "GTN",
    "gtn_quasi_static": "GTN",
}

_PF_PARAMS = {"model": "canonical", "Gc": 1.0, "ell": 5.0e-4, "xi": 1.0, "a1": 1.0, "a2": 0.0}
SPALL = {"pf_type": "spall", "params": _PF_PARAMS}
COUPLED = {"pf_type": "coupled", "params": {"asb": _PF_PARAMS, "spall": _PF_PARAMS}}


def _card(**blocks: Any) -> dict[str, Any]:
    """A Johnson-Cook card with every property that heat and dynamics need, and no damage law."""
    return {
        "id": 0,
        "regions": [0],
        "type": "JohnsonCook",
        "Physical": {"rho": 7850.0, "cp": 450.0, "taylor_quinney": 0.9},
        "Elastic": {"E": 210.0e9, "nu": 0.30},
        "Plastic": {
            "A": 792.0e6,
            "B": 510.0e6,
            "n": 0.26,
            "C": 0.014,
            "m": 1.03,
            "edot0": 1.0,
            "T_ref": 293.0,
            "T_melt": 1793.0,
        },
        "Thermal": {"conductivity": 40.0, "tau_relaxation": 1.0e-9},
        **blocks,
    }


def _gtn_card() -> dict[str, Any]:
    """The card of demo 04_gtn_round_bar."""
    return {
        "id": 0,
        "regions": [0],
        "type": "VoceHardening",
        "Elastic": {"E": 210.0e9, "nu": 0.3, "rho": 7800.0},
        "Plastic": {
            "sigma0": 400.0e6,
            "Q_inf": 200.0e6,
            "b": 10.0,
            "m": 0.0,
            "edot0": 1.0,
            "alpha": 0.0,
            "T_ref": 293.0,
        },
        "Thermal": {"thermal_expansion": 0.0, "specific_heat": 460.0, "QT_factor": 0.0},
        "GTN": {
            "q1": 1.5,
            "q2": 1.0,
            "fc": 0.15,
            "ff": 0.25,
            "f_N": 0.04,
            "nucleation_strain": 0.3,
            "gaussian_width": 0.1,
            "initial_void_fraction": 0.001,
        },
    }


def _document(*cards: dict[str, Any], **sections: Any) -> dict[str, Any]:
    """A user's document before the Physics page: a mesh, materials and nothing of the physics."""
    return {
        "mesh": {"file": "unused.inp", "element_type": "hex8", "dim": 3},
        "materials": list(cards) or [_card()],
        "boundary_conditions": {
            "dirichlet": [
                {"field": "displacement", "region": "fixed", "components": ["z"], "value": 0.0}
            ]
        },
        # The canonical phase-field card below has its onset under the AT1 floor.
        "allow_pfczm_nonconvex_onset": True,
        **sections,
    }


def _envelope(authored: Any) -> DocumentEnvelope:
    return DocumentEnvelope(
        app_id="tifem",
        schema_id=SCHEMA_ID,
        schema_version=DOCUMENT_VERSION,
        source=DocumentSource(format=SourceFormat.YAML),
        authored=authored,
    )


def _evaluate(authored: Any):
    return evaluate_document(_envelope(authored))


def _missing_blocks(authored: Any) -> set[tuple[str, str]]:
    return {
        (item.pointer, item.details["block"])
        for item in _evaluate(authored).diagnostics
        if item.code == MISSING_BLOCK
    }


def _questions():
    guided = next(view for view in build_authoring_profile().views if view.id == "tifem-guided")
    asked = [page for page in guided.pages if page.questions]
    assert [page.id for page in asked] == ["tifem-physics"]
    assert asked[0].questions_unmatched
    return asked[0].questions


def test_no_combination_of_answers_matches_two_workflows() -> None:
    questions = _questions()
    reached = set()
    for choice in product(*(question.options for question in questions)):
        answers = {question.id: option.id for question, option in zip(questions, choice)}
        matches = matching_workflows(answers, WORKFLOWS.values())
        assert len(matches) <= 1, (answers, [workflow.id for workflow in matches])
        reached |= {workflow.id for workflow in matches}
    assert reached == {key for key, workflow in WORKFLOWS.items() if workflow.answers}


def test_answers_name_every_question_and_only_known_options() -> None:
    options = {question.id: {o.id for o in question.options} for question in _questions()}
    for workflow in WORKFLOWS.values():
        if not workflow.answers:
            assert workflow.no_answers_reason, workflow.id
            continue
        assert not hasattr(workflow, "no_answers_reason"), workflow.id
        assert workflow.answers.keys() == options.keys(), workflow.id
        for question_id, option_ids in workflow.answers.items():
            assert set(option_ids) <= options[question_id], (workflow.id, question_id)


def test_an_experimental_workflow_is_recognisable_and_alone_opts_in() -> None:
    marked = {key for key, workflow in WORKFLOWS.items() if getattr(workflow, "maturity", "") != ""}
    assert marked == EXPERIMENTAL
    for key, workflow in SEEDED.items():
        values = {operation.path: operation.value for operation in workflow.identity}
        assert values.get("/allow_experimental") is (True if key in EXPERIMENTAL else None), key

    labels = {o.id: o.label for question in _questions() for o in question.options}
    assert "experimental" in labels["wave"]
    assert WORKFLOWS["thermal_mcv"].answers["heat"] == ("wave",)


def test_groups_leave_the_mesh_and_the_materials_alone() -> None:
    for workflow in WORKFLOWS.values():
        for operation in (*workflow.identity, *workflow.starting_values):
            assert not operation.path.startswith(("/mesh", "/materials")), workflow.id


def test_every_identity_sets_every_switch() -> None:
    assert set(WORKFLOWS) - set(SEEDED) == {"expert_yaml"}
    switches = {operation.path for operation in WORKFLOWS["elastic_smoke"].identity}
    for key, workflow in SEEDED.items():
        paths = {operation.path for operation in workflow.identity}
        # The formulation is no question; a workflow that runs in one formulation only sets it.
        # The opt-in is set where it is needed.
        own = {"/physics/mechanics/formulation", "/allow_experimental"}
        assert paths - own == switches, key


def _switch_values(document: Any, workflow: Workflow) -> dict[str, Any]:
    return {o.path: resolve_pointer(document, o.path) for o in workflow.identity}


@pytest.mark.parametrize("second", SEEDED)
def test_a_workflow_replaces_every_other_one(second: str) -> None:
    workflow = SEEDED[second]
    expected = {("/materials/0", NEEDED_BLOCK[second])} if second in NEEDED_BLOCK else set()
    for first in SEEDED.values():
        start = _document()
        before = deepcopy(start)
        document = apply_workflow_seed(apply_workflow_seed(start, first), workflow)

        assert start == before
        identity = {operation.path: operation.value for operation in workflow.identity}
        assert _switch_values(document, workflow) == identity, first.id
        for section in before:
            assert document[section] == before[section], (first.id, section)

        result = _evaluate(document)
        messages = [item.message for item in result.diagnostics]
        assert {(i.pointer, i.details.get("block")) for i in result.diagnostics} == expected, (
            first.id,
            messages,
        )
        assert result.valid is not bool(expected), first.id


@pytest.mark.parametrize("workflow_id", SEEDED)
def test_the_values_of_the_user_stay(workflow_id: str) -> None:
    own = {
        "name": "my case",
        "output": {"frequency": 7},
        "solver": {"time": {"total": 2.0, "dt": 0.5}},
    }
    document = apply_workflow_seed(_document(**deepcopy(own)), SEEDED[workflow_id])
    assert document["name"] == own["name"]
    assert document["output"] == own["output"]
    assert document["solver"]["time"] == own["solver"]["time"]

    viscosity = {"physics": {"damage": {"pf_viscosity": 3.0e-8, "pf_viscosity_asb": 4.0e-8}}}
    document = apply_workflow_seed(_document(**viscosity), SEEDED[workflow_id])
    assert document["physics"]["damage"]["pf_viscosity"] == 3.0e-8
    assert document["physics"]["damage"]["pf_viscosity_asb"] == 4.0e-8


@pytest.mark.parametrize("workflow_id", NEEDED_BLOCK)
def test_a_damage_workflow_is_valid_once_the_card_has_its_law(workflow_id: str) -> None:
    if NEEDED_BLOCK[workflow_id] == "GTN":
        card = _gtn_card()
    else:
        card = _card(PF_model=COUPLED if "coupled" in workflow_id else SPALL)
    result = _evaluate(apply_workflow_seed(_document(card), SEEDED[workflow_id]))
    assert result.valid, [item.message for item in result.diagnostics]


def test_a_missing_block_is_reported_at_every_card_that_lacks_it() -> None:
    second = _card(PF_model=SPALL, id=1, regions=[1])
    phase_field = {"damage": {"enabled": True, "model": "phase_field", "pf_type": "spall"}}
    document = _document(_card(), second, physics=phase_field)
    assert _missing_blocks(document) == {("/materials/0", "PF_model")}
    # 'auto' takes cards without a law, and damage that is off needs none.
    for changed in ({"model": "auto"}, {"enabled": False}):
        physics = {"damage": {**phase_field["damage"], **changed}}
        assert not _missing_blocks(_document(_card(), second, physics=physics))


def test_a_case_without_a_needed_block_can_be_saved_but_not_run(tmp_path: Path) -> None:
    physics = {"damage": {"enabled": True, "model": "phase_field", "pf_type": "spall"}}
    whole = {
        "name": "unfinished",
        "solver": {"time": {"total": 1.0, "dt": 1.0}},
    }
    document = _envelope({**whole, **_document(_card(), physics=physics)})
    evaluation = evaluate_document(document)
    assert {item.code for item in evaluation.blocking_diagnostics} == {MISSING_BLOCK}

    normalized = normalize_document(document, repository_root=tmp_path)
    for profile in (RenderProfile.MINIMAL, RenderProfile.CANONICAL):
        text = render_document(normalized, profile, SourceFormat.YAML).text
        assert "phase_field" in text
    with pytest.raises(DocumentRefusedError) as refused:
        prepare_tifem_run(document, repository_root=tmp_path)
    assert MISSING_BLOCK in {item.code for item in refused.value.diagnostics}

    # What the configuration itself refuses is still refused at once.
    wrong = _envelope(
        {**whole, **_document(_card(), physics={"damage": {"model": "no such model"}})}
    )
    with pytest.raises(DocumentRefusedError):
        normalize_document(wrong, repository_root=tmp_path)


def test_one_gtn_law_is_enough_and_none_is_reported_at_every_card() -> None:
    physics = {"damage": {"enabled": True, "model": "gtn"}}
    plain = _card(id=1, regions=[1])
    assert _missing_blocks(_document(_card(), plain, physics=physics)) == {
        ("/materials/0", "GTN"),
        ("/materials/1", "GTN"),
    }
    assert not _missing_blocks(_document(_gtn_card(), plain, physics=physics))


def test_missing_thermal_and_cohesive_blocks_are_reported() -> None:
    card = _card()
    del card["Thermal"]
    heated = _document(card, physics={"thermal": {"enabled": True}})
    assert _missing_blocks(heated) == {("/materials/0", "Thermal")}

    mesh = {**_document()["mesh"], "cohesive_block": "interface"}
    assert _missing_blocks(_document(mesh=mesh)) == {("/materials", "Cohesive")}


def test_the_block_check_reads_any_document() -> None:
    physics = {"damage": {"enabled": True, "model": "phase_field"}, "thermal": {"enabled": True}}
    for materials in (None, "steel", [], [None], {}):
        assert not _missing_blocks({"physics": physics, "materials": materials})
    # The blocks are named while the rest of the document is still empty.
    assert _missing_blocks({"physics": physics, "materials": [{}]}) == {
        ("/materials/0", "PF_model"),
        ("/materials/0", "Thermal"),
    }
