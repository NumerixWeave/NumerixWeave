"""A template with parameters: the application builds the case and its input files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from nw_capabilities import cli
from nw_capabilities.cases import CaseEditor, CaseToolError

pytest.importorskip("torch")

TEMPLATE = "case.generate.laminate_cell"
PARAMETERS: dict[str, Any] = {
    "angles_deg": [0, 90],
    "ply_thickness": 0.125,
    "ply": {"E1": 140, "E2": 10, "G12": 5, "nu12": 0.3, "nu23": 0.4},
}


def test_the_parameters_are_described_down_to_each_value(editor: CaseEditor) -> None:
    listed = {item["id"] for item in editor.app_describe("tifft", "templates")["items"]}
    assert TEMPLATE in listed
    fields = editor.app_describe("tifft", "templates", TEMPLATE)["items"]
    assert {"angles_deg", "ply_thickness", "ply"} <= {item.get("field") for item in fields}
    ply = json.dumps(editor.app_describe("tifft", "templates", f"{TEMPLATE}/ply")["items"])
    assert "Young's modulus along the fibre" in ply


def test_a_case_from_parameters_is_ready_and_freezes(editor: CaseEditor, case_folder: Path) -> None:
    case = editor.case_new("tifft", TEMPLATE, "study/laminate.yaml", PARAMETERS)
    assert case["ready"], case["findings"]
    assert case["files"] == [str(case_folder / "study/laminate.npz")]
    assert [phase["name"] for phase in case["phases"]] == ["ply at 0 deg", "ply at 90 deg"]
    frozen = editor.case_freeze("study/laminate.yaml", case["sha256"])
    assert frozen["frozen"]
    assert "laminate.npz" in Path(frozen["lock_file"]).read_text("utf-8")


def test_nothing_is_written_for_wrong_parameters_or_over_a_file(
    editor: CaseEditor, case_folder: Path
) -> None:
    with pytest.raises(CaseToolError, match="ply_thickness") as refused:
        editor.case_new("tifft", TEMPLATE, "a.yaml", {**PARAMETERS, "ply_thickness": -1})
    assert refused.value.code == "not_generated"
    (case_folder / "b.npz").write_text("mine")
    with pytest.raises(CaseToolError):
        editor.case_new("tifft", TEMPLATE, "b.yaml", PARAMETERS)
    assert [file.name for file in case_folder.iterdir()] == ["b.npz"]
    assert (case_folder / "b.npz").read_text() == "mine"


def test_a_plain_example_takes_no_parameters(editor: CaseEditor, case_folder: Path) -> None:
    example = next(
        item["id"]
        for item in editor.app_describe("tifft", "templates")["items"]
        if not item["id"].startswith("case.generate.")
    )
    with pytest.raises(CaseToolError):
        editor.case_new("tifft", example, "a.yaml", PARAMETERS)
    assert not (case_folder / "a.yaml").exists()


def test_the_command_takes_the_parameters_as_json(
    case_folder: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(case_folder)
    call = ["new", "tifft", TEMPLATE, "laminate.yaml", "--parameters"]
    assert cli.main([*call, json.dumps(PARAMETERS)]) == 0
    assert json.loads(capsys.readouterr().out)["ready"]
    assert yaml.safe_load((case_folder / "laminate.yaml").read_text())["name"] == "laminate"
    assert cli.main([*call, "[1]"]) != 0
