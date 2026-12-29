"""A workflow is found by the engineer's answers, shown, and applied to a case, with TiFEM."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from nw_capabilities import cases, cli
from nw_capabilities.cases import CaseEditor, CaseToolError

#: A Johnson-Cook case with no damage law on its card.
CASE: dict[str, Any] = {
    "name": "bar",
    "mesh": {"file": "unused.inp", "element_type": "hex8", "dim": 3},
    "materials": [
        {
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
        }
    ],
    "physics": {"mechanics": {"analysis_type": "explicit_dynamic"}},
    "boundary_conditions": {
        "dirichlet": [
            {"field": "displacement", "region": "fixed", "components": ["z"], "value": 0.0}
        ]
    },
}
SLOW = {"loading": "slow", "damage": "none", "damage_rate": "at_once", "heat": "none"}
CRACKS = {**SLOW, "damage": "tension"}
WAVE = {**SLOW, "loading": "fast", "heat": "wave"}
NO_SETUP = {**CRACKS, "loading": "fast", "heat": "conduction"}


@pytest.fixture
def bar(editor: CaseEditor, case_folder: Path) -> tuple[Path, str]:
    """The case file and its sha256."""
    file = case_folder / "bar.yaml"
    file.write_text(yaml.safe_dump(CASE))
    return file, editor.case_check("bar.yaml", "tifem")["sha256"]


def test_the_replaced_values_are_named_before_anything_is_written(
    editor: CaseEditor, bar: tuple[Path, str]
) -> None:
    file, sha256 = bar
    before = file.read_bytes()
    shown = editor.case_workflow("bar.yaml", sha256, SLOW, app="tifem")

    assert shown["workflow"] == "elastic_smoke" and shown["possible"] and not shown["written"]
    assert shown["replaced"] == [
        {
            "path": "/physics/mechanics/analysis_type",
            "from": "explicit_dynamic",
            "to": "quasi_static",
        }
    ]
    assert "/physics/damage/enabled" in {item["path"] for item in shown["added"]}
    assert file.read_bytes() == before and shown["sha256"] == sha256

    written = editor.case_workflow("bar.yaml", sha256, SLOW, write=True, app="tifem")
    after = yaml.safe_load(file.read_text())
    assert written["written"] and written["replaced"] == shown["replaced"]
    assert after["physics"]["mechanics"]["analysis_type"] == "quasi_static"
    assert after["materials"] == CASE["materials"]
    assert editor.case_check("bar.yaml", "tifem")["sha256"] == written["sha256"]

    again = editor.case_workflow(
        "bar.yaml", written["sha256"], workflow="elastic_smoke", write=True, app="tifem"
    )
    assert again["possible"] and not again["written"]
    assert again["replaced"] == again["added"] == [] and again["sha256"] == written["sha256"]


def test_a_workflow_is_written_before_its_material_block_is_there(
    editor: CaseEditor, bar: tuple[Path, str]
) -> None:
    file, sha256 = bar
    answer = editor.case_workflow("bar.yaml", sha256, CRACKS, write=True, app="tifem")

    assert answer["written"] and not answer["ready"]
    assert "/materials/0" in {
        item.get("pointer") for item in answer["findings"] if item["level"] == "block"
    }
    assert yaml.safe_load(file.read_text())["physics"]["damage"]["model"] == "phase_field"


def test_a_workflow_that_needs_the_opt_in_is_the_engineers_decision(
    editor: CaseEditor, bar: tuple[Path, str]
) -> None:
    file, sha256 = bar
    before = file.read_bytes()
    for write in (False, True):
        with pytest.raises(CaseToolError, match="thermal_mcv") as raised:
            editor.case_workflow("bar.yaml", sha256, WAVE, write=write, app="tifem")
        assert raised.value.code == "engineer_decides"
    assert file.read_bytes() == before

    file.write_text(file.read_text() + "allow_experimental: yes\n")
    current = editor.case_check("bar.yaml", "tifem")["sha256"]
    assert editor.case_workflow("bar.yaml", current, WAVE, app="tifem")["possible"]


def test_no_workflow_or_several_are_reported_and_none_is_chosen(
    editor: CaseEditor, bar: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    file, sha256 = bar
    before = file.read_bytes()
    none = editor.case_workflow("bar.yaml", sha256, NO_SETUP, write=True, app="tifem")
    assert not none["possible"] and not none["written"]
    assert none["matching_workflows"] == [] and none["unanswered"] == []
    assert "no ready setup" in none["questions_unmatched"]

    open_question = editor.case_workflow("bar.yaml", sha256, {"loading": "slow"}, app="tifem")
    assert open_question["unanswered"] == ["damage", "damage_rate", "heat"]
    # The application's text is about answers that no workflow has; here some still have them.
    assert "questions_unmatched" not in open_question and open_question["note"]

    workflows = editor.registry.workflows("tifem")
    twins = (*workflows, *(item.model_copy(update={"id": f"{item.id}-2"}) for item in workflows))
    monkeypatch.setattr(editor.registry, "workflows", lambda app: twins)
    several = editor.case_workflow("bar.yaml", sha256, SLOW, write=True, app="tifem")
    assert several["matching_workflows"] == ["elastic_smoke", "elastic_smoke-2"]
    assert "questions_unmatched" not in several and "more than one" in several["note"]
    assert not several["possible"] and not several["written"]
    assert file.read_bytes() == before


def test_a_question_that_changes_nothing_is_not_asked(
    editor: CaseEditor, bar: tuple[Path, str]
) -> None:
    """Without damage, no workflow depends on how fast the damage grows."""

    def ask(answers: dict[str, str]) -> dict[str, Any]:
        return editor.case_workflow("bar.yaml", bar[1], answers, app="tifem")

    assert ask({"loading": "slow", "damage": "none"})["unanswered"] == ["heat"]
    decided = ask({"loading": "slow", "damage": "none", "heat": "none"})
    assert decided["possible"] and decided["workflow"] == "elastic_smoke"
    # Pores grow at once in the only workflow left, so the other answer would rule it out.
    assert ask({"loading": "slow", "damage": "voids"})["unanswered"] == ["damage_rate", "heat"]


def test_starting_values_that_the_case_has_already_are_shown_with_both_values(
    editor: CaseEditor, case_folder: Path
) -> None:
    delayed = {**CRACKS, "loading": "fast", "damage_rate": "delayed"}
    own = {**CASE, "physics": {**CASE["physics"], "damage": {"pf_viscosity": 3.0e-7}}}
    file = case_folder / "own.yaml"
    file.write_text(yaml.safe_dump(own))
    sha256 = editor.case_check("own.yaml", "tifem")["sha256"]

    answer = editor.case_workflow("own.yaml", sha256, delayed, write=True, app="tifem")
    assert answer["written"]
    assert answer["kept"] == [
        {"path": "/physics/damage/pf_viscosity", "value": 3.0e-7, "starting_value": 1.0e-7}
    ]
    assert yaml.safe_load(file.read_text())["physics"]["damage"]["pf_viscosity"] == 3.0e-7

    # A value that is kept is not a change, so there is nothing to write.
    again = editor.case_workflow("own.yaml", answer["sha256"], delayed, write=True, app="tifem")
    assert again["kept"] == answer["kept"] and not again["written"]
    assert again["sha256"] == answer["sha256"]


def test_a_case_that_does_not_fit_is_told_what_to_change_first(
    editor: CaseEditor, case_folder: Path
) -> None:
    """From six small strains to large ones: the load is then a deformation gradient, and the
    run writes other fields."""
    pytest.importorskip("torch")
    new = editor.case_new(
        "tifft", "tifft.demo.03_linear_elasticity_homogenization.config", "cell.yaml"
    )
    file = case_folder / "cell.yaml"
    before = file.read_bytes()
    large = {"deformation": "large", "behaviour": "elastic", "cracks": "none"}

    refused = editor.case_workflow("cell.yaml", new["sha256"], large, write=True, app="tifft")
    assert not refused["possible"] and not refused["written"] and file.read_bytes() == before
    assert refused["change_first"] == ["/loading"]
    assert "/loading" in refused["note"] and "case_patch" in refused["note"]
    (load,) = [item for item in refused["kept"] if item["path"] == "/loading/components"]
    assert next(item["field"] for item in load["value"]) == "eps_xx"
    assert len(load["starting_value"]) == 9

    components = [
        {"field": f"F_{row}{column}", "value": 1.0 if row == column else 0.0}
        for row in "xyz"
        for column in "xyz"
    ]
    loading = {"control": "deformation_gradient", "components": components}
    patch = [{"op": "replace", "path": "/loading", "value": loading}]
    patched = editor.case_patch("cell.yaml", new["sha256"], patch, "tifft")
    refused = editor.case_workflow("cell.yaml", patched["sha256"], large, write=True, app="tifft")
    assert not refused["possible"] and not refused["written"]
    assert "Change output.fields together with" in refused["findings"][0]["message"]

    patch = [
        {"op": "replace", "path": "/physics/mechanics/formulation", "value": "finite_strain"},
        {"op": "replace", "path": "/output/fields", "value": ["P", "F"]},
    ]
    patched = editor.case_patch("cell.yaml", patched["sha256"], patch, "tifft")
    assert patched["written"], patched["findings"]
    fits = editor.case_workflow("cell.yaml", patched["sha256"], large, write=True, app="tifft")
    assert fits["possible"] and fits["written"] and "change_first" not in fits
    after = yaml.safe_load(file.read_text())
    assert after["physics"]["mechanics"]["formulation"] == "finite_strain"
    assert after["loading"] == loading


@pytest.mark.parametrize(
    ("choice", "code"),
    [
        ({}, "workflow_unnamed"),
        ({"answers": SLOW, "workflow": "elastic_smoke"}, "workflow_unnamed"),
        ({"answers": {"colour": "red"}}, "answer_unknown"),
        ({"answers": {**SLOW, "heat": "maybe"}}, "answer_unknown"),
        ({"workflow": "no such workflow"}, "item_unknown"),
    ],
)
def test_an_unusable_choice_is_refused(
    editor: CaseEditor, bar: tuple[Path, str], choice: dict[str, Any], code: str
) -> None:
    with pytest.raises(CaseToolError) as raised:
        editor.case_workflow("bar.yaml", bar[1], **choice, write=True, app="tifem")
    assert raised.value.code == code


def test_questions_and_workflows_are_described_as_the_application_gives_them(
    editor: CaseEditor,
) -> None:
    questions = editor.app_describe("tifem", "questions")["items"]
    assert [item["id"] for item in questions] == ["loading", "damage", "damage_rate", "heat"]
    assert all(item["questions_unmatched"] and item["options"] for item in questions)
    (heat,) = editor.app_describe("tifem", "questions", "heat")["items"]
    assert [option["id"] for option in heat["options"]] == ["none", "conduction", "wave"]

    listed = {item["id"]: item for item in editor.app_describe("tifem", "workflows")["items"]}
    workflows = editor.registry.workflows("tifem")
    assert listed.keys() == {workflow.id for workflow in workflows}
    for workflow in workflows:
        item = listed[workflow.id]
        assert bool(item["answers"]) != bool(item.get("no_answers_reason")), workflow.id
        assert item["needs_experimental_opt_in"] is (workflow.id == "thermal_mcv")
        about, identity, starting_values, *steps = editor.app_describe(
            "tifem", "workflows", workflow.id
        )["items"]
        assert about == item
        for group, values in (("identity", identity), ("starting_values", starting_values)):
            expected = [{"path": o.path, "value": o.value} for o in getattr(workflow, group)]
            assert values == {group: expected}, workflow.id
        assert len(steps) == len(workflow.steps)


def test_the_command_shows_and_writes(
    editor: CaseEditor,
    bar: tuple[Path, str],
    case_folder: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(case_folder)
    monkeypatch.setattr(cases, "CaseEditor", lambda base: editor)
    call = ["workflow", "bar.yaml", bar[1], "--app", "tifem", "--answers"]

    assert cli.main([*call, json.dumps(SLOW)]) == 0
    assert not json.loads(capsys.readouterr().out)["written"]
    assert cli.main([*call, json.dumps(NO_SETUP), "--write"]) == 1
    assert not json.loads(capsys.readouterr().out)["written"]
    assert cli.main([*call, json.dumps(SLOW), "--write"]) == 0
    assert json.loads(capsys.readouterr().out)["written"]
