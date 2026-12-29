"""Questions on a page, the answers of a workflow, and how a workflow seeds a document."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest
from pydantic import ValidationError

from nw_capabilities.contracts import (
    AuthoringPage,
    AuthoringQuestion,
    PatchApplicationError,
    QuestionOption,
    Workflow,
    apply_workflow_seed,
    matching_workflows,
)

YES = {"id": "yes", "label": "Yes", "description": "It does."}
NO = {"id": "no", "label": "No", "description": "It does not."}
#: The payloads of a service that does not know the questions.
OLD_PAGE = {
    "id": "physics",
    "title": "Physics",
    "blocks": [{"id": "b", "title": "B", "fields": [{"pointer": "/a", "label": "A"}]}],
}
OLD_WORKFLOW = {
    "id": "first",
    "title": "First",
    "steps": [{"id": "pick", "title": "Pick", "view_id": "setup"}],
}


def _workflow(**fields: Any) -> Workflow:
    return Workflow.model_validate({**OLD_WORKFLOW, **fields})


def _add(path: str, value: Any) -> dict[str, Any]:
    return {"op": "add", "path": path, "value": value}


def test_a_question_has_distinct_options_that_are_all_explained() -> None:
    question = AuthoringQuestion(id="hot", text="Does it heat up?", options=(YES, NO))
    assert question.options[0] == QuestionOption(**YES)
    with pytest.raises(ValidationError, match="repeats an option id"):
        AuthoringQuestion(id="hot", text="Does it heat up?", options=(YES, YES))
    with pytest.raises(ValidationError, match="no options"):
        AuthoringQuestion(id="hot", text="Does it heat up?", options=())
    with pytest.raises(ValidationError, match="an id and a text"):
        AuthoringQuestion(id="hot", text=" ", options=(YES,))
    with pytest.raises(ValidationError, match="a description"):
        QuestionOption(id="yes", label="Yes", description="")


def test_a_page_with_questions_says_what_unmatched_answers_mean() -> None:
    question = {"id": "hot", "text": "Does it heat up?", "options": [YES, NO]}
    page = AuthoringPage.model_validate(
        {**OLD_PAGE, "questions": [question], "questions_unmatched": "Fill in the page."}
    )
    assert page.model_dump(mode="json")["questions"] == [question]
    assert AuthoringPage.model_validate_json(page.model_dump_json()) == page
    with pytest.raises(ValidationError, match="needs a text for unmatched answers"):
        AuthoringPage.model_validate({**OLD_PAGE, "questions": [question]})
    with pytest.raises(ValidationError, match="repeats a question id"):
        AuthoringPage.model_validate(
            {**OLD_PAGE, "questions": [question, question], "questions_unmatched": "No."}
        )


def test_payloads_without_the_new_fields_still_load() -> None:
    page = AuthoringPage.model_validate(OLD_PAGE)
    assert (page.questions, page.questions_unmatched) == ((), "")
    workflow = _workflow()
    assert (workflow.answers, len(workflow.identity), len(workflow.starting_values)) == ({}, 0, 0)
    assert workflow.seed is None
    assert matching_workflows({"hot": "yes"}, [workflow]) == ()


def test_the_groups_travel_as_plain_json_patches_beside_the_seed() -> None:
    workflow = _workflow(
        answers={"hot": ["yes"]},
        identity=[_add("/heat", True)],
        starting_values=[_add("/steps", 10)],
        seed={"kind": "patch", "patch": [_add("/heat", True)]},
    )
    data = workflow.model_dump(mode="json")
    assert data["answers"] == {"hot": ["yes"]}
    assert data["identity"] == [_add("/heat", True)]
    assert data["starting_values"] == [_add("/steps", 10)]
    assert data["seed"] == {"kind": "patch", "patch": [_add("/heat", True)]}
    assert Workflow.model_validate_json(workflow.model_dump_json()) == workflow


def test_a_workflow_refuses_ambiguous_answers_and_groups() -> None:
    for option_ids in ([], ["yes", "yes"]):
        with pytest.raises(ValidationError, match="distinct option ids"):
            _workflow(answers={"hot": option_ids})
    with pytest.raises(ValidationError, match="'add' operations only"):
        _workflow(identity=[{"op": "remove", "path": "/heat"}])
    with pytest.raises(ValidationError, match="the same path twice"):
        _workflow(identity=[_add("/heat", True)], starting_values=[_add("/heat", False)])


def test_a_workflow_matches_when_it_lists_every_chosen_option() -> None:
    hot = _workflow(id="hot", answers={"hot": ["yes"], "fast": ["yes", "no"]})
    cold = _workflow(id="cold", answers={"hot": ["no"], "fast": ["no"]})
    workflows = (hot, cold, _workflow(id="expert"))
    assert matching_workflows({"hot": "yes", "fast": "no"}, workflows) == (hot,)
    assert matching_workflows({"hot": "no", "fast": "no"}, workflows) == (cold,)
    assert matching_workflows({"hot": "no", "fast": "yes"}, workflows) == ()
    # A question that is still open keeps every workflow that names it out.
    assert matching_workflows({"hot": "yes"}, workflows) == ()


def test_identity_is_always_set_and_starting_values_only_fill_gaps() -> None:
    workflow = _workflow(
        identity=[_add("/physics/heat/on", False), _add("/solver/heat", None)],
        starting_values=[_add("/solver/steps", 10), _add("/solver/size", {"dt": 0.1})],
    )
    document = {
        "mesh": "part.inp",
        "physics": {"heat": {"on": True, "source": 5.0}},
        "solver": {"steps": 3, "size": None, "heat": {"tol": 1e-6}},
    }
    before = deepcopy(document)

    result = apply_workflow_seed(document, workflow)

    assert document == before
    assert result == {
        "mesh": "part.inp",
        "physics": {"heat": {"on": False, "source": 5.0}},
        "solver": {"steps": 3, "size": {"dt": 0.1}, "heat": None},
    }
    assert apply_workflow_seed(result, workflow) == result


def test_false_zero_and_empty_are_values_of_the_user() -> None:
    workflow = _workflow(starting_values=[_add(f"/{key}", 1) for key in ("a", "b", "c", "d")])
    document = {"a": False, "b": 0, "c": [], "d": ""}
    assert apply_workflow_seed(document, workflow) == document


@pytest.mark.parametrize("document", [None, {}, {"physics": None}, {"physics": {"heat": None}}])
def test_missing_and_null_parents_are_created(document: Any) -> None:
    workflow = _workflow(
        identity=[_add("/physics/heat/on", True)], starting_values=[_add("/solver/steps", 10)]
    )
    assert apply_workflow_seed(document, workflow) == {
        "physics": {"heat": {"on": True}},
        "solver": {"steps": 10},
    }


def test_the_groups_do_not_share_values_with_the_document() -> None:
    workflow = _workflow(starting_values=[_add("/fields", ["stress"])])
    apply_workflow_seed({}, workflow)["fields"].append("strain")
    assert apply_workflow_seed({}, workflow) == {"fields": ["stress"]}


@pytest.mark.parametrize("document", [{"physics": "none"}, {"physics": [1]}, [1]])
def test_a_parent_that_is_no_object_is_an_error(document: Any) -> None:
    with pytest.raises(PatchApplicationError, match="its parent is not an object"):
        apply_workflow_seed(document, _workflow(identity=[_add("/physics/heat", True)]))
