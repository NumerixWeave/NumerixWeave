"""The answers of the physics page lead to one workflow, and any workflow can follow any other."""

from __future__ import annotations

from copy import deepcopy
from itertools import product
from pathlib import Path
from typing import Any

import pytest
import yaml

from nw_capabilities.contracts import (
    DocumentEnvelope,
    DocumentSource,
    SourceFormat,
    SupportMaturity,
    apply_workflow_seed,
    matching_workflows,
    resolve_pointer,
)
from tifft.capabilities.catalogs import build_workflows
from tifft.capabilities.documents import DOCUMENT_VERSION, SCHEMA_ID, evaluate_document
from tifft.capabilities.guided_setup import ANSWERS, NO_ANSWERS_REASONS, seed_groups
from tifft.capabilities.provider import TifftCapabilityProvider

REPO_ROOT = Path(__file__).resolve().parents[4]
CRACK_DEMO = REPO_ROOT / "examples/fft/demos/01_elastic_pff_random_spheres/config.yaml"
WORKFLOWS = {w.id: w for w in build_workflows(repository_root=REPO_ROOT)}
HELD_CRACK = "tifft.demo.01_elastic_pff_random_spheres.config.guided"
OWN_SECTIONS = ("name", "grid", "microstructure", "materials")
USER_DOCUMENT = {
    key: value
    for key, value in yaml.safe_load(CRACK_DEMO.read_text(encoding="utf-8")).items()
    if key in OWN_SECTIONS
}


def _evaluate(authored: dict[str, Any]):
    return evaluate_document(
        DocumentEnvelope(
            app_id="tifft",
            schema_id=SCHEMA_ID,
            schema_version=DOCUMENT_VERSION,
            source=DocumentSource(format=SourceFormat.YAML),
            authored=authored,
        )
    )


def _identity(workflow_id: str) -> dict[str, Any]:
    return {operation.path: operation.value for operation in WORKFLOWS[workflow_id].identity}


def _questions():
    views = TifftCapabilityProvider(repository_root=REPO_ROOT).authoring_profile().views
    guided = next(view for view in views if view.id == "tifft-guided")
    (page,) = (page for page in guided.pages if page.questions)
    assert page.id == "tifft-physics-materials"
    assert page.questions_unmatched
    return page.questions


def test_no_combination_of_answers_matches_two_workflows() -> None:
    questions = _questions()
    reached = set()
    for choice in product(*(question.options for question in questions)):
        answers = {question.id: option.id for question, option in zip(questions, choice)}
        matches = matching_workflows(answers, WORKFLOWS.values())
        assert len(matches) <= 1, (answers, [workflow.id for workflow in matches])
        reached |= {workflow.id for workflow in matches}
    assert reached == {f"{template_id}.guided" for template_id in ANSWERS}


def test_every_workflow_has_known_answers_or_a_reason_for_none() -> None:
    options = {question.id: {o.id for o in question.options} for question in _questions()}
    for workflow in WORKFLOWS.values():
        if not workflow.answers:
            assert workflow.no_answers_reason, workflow.id
            continue
        assert workflow.answers.keys() == options.keys(), workflow.id
        for question_id, option_ids in workflow.answers.items():
            assert set(option_ids) <= options[question_id], (workflow.id, question_id)
    # Every demo is decided on: one that is new, renamed or removed shows up here.
    decided = {f"{template_id}.guided" for template_id in (*ANSWERS, *NO_ANSWERS_REASONS)}
    assert decided == set(WORKFLOWS)


def test_a_demo_that_is_not_listed_still_gets_its_groups() -> None:
    groups = seed_groups("tifft.demo.99_new.config", {"solver": {"mechanical": {"rtol": 1e-5}}})
    assert groups["answers"] == {}
    assert groups["no_answers_reason"]
    assert [(o.path, o.value) for o in groups["starting_values"]] == [
        ("/solver/mechanical/rtol", 1e-5)
    ]


def test_an_experimental_workflow_is_recognisable_and_alone_opts_in() -> None:
    for workflow_id, workflow in WORKFLOWS.items():
        opts_in = _identity(workflow_id).get("/allow_experimental")
        assert opts_in is (True if workflow_id == HELD_CRACK else None), workflow_id
        if opts_in:
            assert workflow.maturity == SupportMaturity.EXPERIMENTAL.value
    labels = {o.id: o.label for question in _questions() for o in question.options}
    assert "experimental" in labels["held"]
    assert WORKFLOWS[HELD_CRACK].answers["cracks"] == ("held",)


def test_groups_leave_the_users_sections_alone_and_identities_set_the_same_switches() -> None:
    own = {"/solver/damage", "/allow_experimental"}
    switches = set(_identity(HELD_CRACK)) - own
    for workflow_id, workflow in WORKFLOWS.items():
        for operation in (*workflow.identity, *workflow.starting_values):
            assert operation.path.split("/")[1] not in OWN_SECTIONS, workflow_id
            assert "initial_damage" not in operation.path, workflow_id
        assert set(_identity(workflow_id)) - own == switches, workflow_id


@pytest.mark.parametrize("second", WORKFLOWS)
def test_a_workflow_replaces_every_other_one(second: str) -> None:
    identity = _identity(second)
    for first in WORKFLOWS:
        once = apply_workflow_seed(USER_DOCUMENT, WORKFLOWS[first])
        before = deepcopy(once)
        document = apply_workflow_seed(once, WORKFLOWS[second])

        assert once == before
        assert {path: resolve_pointer(document, path) for path in identity} == identity, first
        for section in OWN_SECTIONS:
            assert document[section] == USER_DOCUMENT[section], (first, section)

        # Left to the user: the load after a change of its kind, and the crack that is held.
        expected = set()
        if _identity(first)["/loading/control"] != identity["/loading/control"]:
            expected.add("/loading")
        if second == HELD_CRACK:
            expected.add("/physics/damage")
        result = _evaluate(document)
        messages = [item.message for item in result.diagnostics]
        assert {item.pointer for item in result.diagnostics} == expected, (first, messages)
        assert result.valid is not bool(expected), first


def test_the_held_crack_is_valid_once_the_crack_is_described() -> None:
    document = apply_workflow_seed(USER_DOCUMENT, WORKFLOWS[HELD_CRACK])
    crack = yaml.safe_load(CRACK_DEMO.read_text(encoding="utf-8"))["physics"]["damage"]
    document["physics"]["damage"]["initial_damage"] = crack["initial_damage"]
    result = _evaluate(document)
    assert result.valid, [item.message for item in result.diagnostics]


@pytest.mark.parametrize("workflow_id", WORKFLOWS)
def test_the_values_of_the_user_stay(workflow_id: str) -> None:
    own = {
        **USER_DOCUMENT,
        "loading": {"components": [{"field": "eps_xx", "value": 0.002}]},
        "solver": {
            "time": {"total": 2.0, "n_steps": 4, "dt": 0.5},
            "mechanical": {"rtol": 1.0e-5, "maxiter": 77},
        },
        "output": {"frequency": 3, "directory": "mine"},
    }
    document = apply_workflow_seed(own, WORKFLOWS[workflow_id])
    assert document["loading"]["components"] == own["loading"]["components"]
    assert document["solver"]["time"] == own["solver"]["time"]
    assert document["solver"]["mechanical"]["rtol"] == 1.0e-5
    assert document["solver"]["mechanical"]["maxiter"] == 77
    assert document["output"]["frequency"] == 3
    assert document["output"]["directory"] == "mine"
