"""Mesh and voxel files: what they include is covered, and an unusable one says why."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest
import yaml

from nw_capabilities.cases import CaseEditor, CaseToolError
from nw_capabilities.cases.lock import LOCK_NAME, ExperimentLock
from nw_capabilities.cases.running import _cause, run_frozen_case
from nw_capabilities.input_files import included_files

np = pytest.importorskip("numpy")

TIPF_TEMPLATE = "tipf.demo.examples-pf-demos-05-binary-allen-cahn-mixed-bc-3d-config"
ELEMENT = """*NODE
1, 0, 0, 0
2, 1, 0, 0
3, 1, 1, 0
4, 0, 1, 0
5, 0, 0, 1
6, 1, 0, 1
7, 1, 1, 1
8, 0, 1, 1
*ELEMENT, TYPE=C3D8
1, 1, 2, 3, 4, 5, 6, 7, 8
"""


def test_included_files_are_looked_for_from_the_first_file_and_then_beside(tmp_path: Path) -> None:
    (tmp_path / "parts").mkdir()
    (tmp_path / "mesh.inp").write_text("*HEADING\n*Include, Input = parts/a.inp\n")
    (tmp_path / "parts/a.inp").write_text("*INCLUDE,INPUT=b.inp\n*INCLUDE,INPUT=../mesh.inp\n")

    def found() -> tuple[tuple[str, Path], ...]:
        return included_files(tmp_path / "mesh.inp")

    first = ("parts/a.inp", (tmp_path / "parts/a.inp").resolve())
    assert found() == (first, ("b.inp", (tmp_path / "b.inp").resolve()))
    (tmp_path / "parts/b.inp").touch()
    assert found() == (first, ("b.inp", (tmp_path / "parts/b.inp").resolve()))
    (tmp_path / "b.inp").touch()
    assert found() == (first, ("b.inp", (tmp_path / "b.inp").resolve()))
    assert included_files(tmp_path / "mesh.npz") == ()


def test_a_mesh_cannot_bring_in_a_file_from_outside(editor: CaseEditor, case_folder: Path) -> None:
    outside = case_folder.parent / "outside.inp"
    outside.write_text(ELEMENT)
    (case_folder / "mesh.inp").write_text("*INCLUDE, INPUT=../outside.inp\n")
    with pytest.raises(CaseToolError) as raised:
        editor.resource_inspect("mesh.inp", "tifem")
    assert raised.value.code == "folder_not_listed"


def test_the_check_and_the_lock_cover_an_included_file(
    editor: CaseEditor, case_folder: Path
) -> None:
    new = editor.case_new("tifem", "demo_00_elastic_smoke", "bar/case.yaml")
    (mesh,) = new["inputs"]
    main = Path(mesh["resolved"])
    main.parent.mkdir(exist_ok=True)
    main.with_name("nodes.inp").write_text(ELEMENT)
    main.write_text("*INCLUDE, INPUT=nodes.inp\n")
    checked = editor.case_check("bar/case.yaml", "tifem")
    assert [Path(item["resolved"]).name for item in checked["inputs"]] == [main.name, "nodes.inp"]

    main.with_name("nodes.inp").unlink()
    checked = editor.case_check("bar/case.yaml", "tifem")
    assert not checked["ready"]
    assert "nodes.inp does not exist" in " ".join(item["message"] for item in checked["findings"])


def test_a_restart_folder_is_an_input_of_the_case(editor: CaseEditor, case_folder: Path) -> None:
    parameters = {
        "size": [1.0, 1.0, 1.0],
        "elements": [1, 1, 1],
        "material": {"E": 200.0, "nu": 0.3, "rho": 1.0},
        "strain": 1.0e-3,
    }
    new = editor.case_new("tifem", "case.generate.block", "block.yaml", parameters)
    restart = {"op": "add", "path": "/restart", "value": {"restart_from": "checkpoints"}}
    (case_folder / "checkpoints").write_text("a file\n")
    changed = editor.case_patch("block.yaml", new["sha256"], [restart], "tifem")
    assert changed["written"] and not changed["ready"]

    (case_folder / "checkpoints").unlink()
    (case_folder / "checkpoints/step_00000001").mkdir(parents=True)
    checked = editor.case_check("block.yaml", "tifem")
    assert checked["ready"], checked["findings"]
    assert {item["pointer"] for item in checked["inputs"]} == {
        "/mesh/file",
        "/restart/restart_from",
    }


def test_a_freeze_and_its_run_name_a_mesh_from_the_start_folder(
    editor: CaseEditor, case_folder: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The applications work in the listed folder, so that is the start folder of the tools."""
    parameters = {
        "size": [1.0, 1.0, 1.0],
        "elements": [1, 1, 1],
        "material": {"E": 200.0, "nu": 0.3},
        "formulation": "small_strain",
        "strain": 1.0e-3,
    }
    new = editor.case_new("tifem", "case.generate.block", "study/block.yaml", parameters)
    code = "input_from_start_folder"
    assert code not in [item["code"] for item in new["findings"]]
    expected, used = case_folder / "study/block.inp", case_folder / "block.inp"
    expected.rename(used)

    checked = editor.case_check("study/block.yaml", "tifem")
    (remark,) = [item for item in checked["findings"] if item["code"] == code]
    assert checked["ready"] and (remark["level"], remark["pointer"]) == ("warn", "/mesh/file")

    frozen = editor.case_freeze("study/block.yaml", checked["sha256"], "tifem")
    assert frozen["frozen"], frozen["findings"]
    lock_file = Path(frozen["lock_file"])
    (warning,) = [
        text for text in ExperimentLock.load(lock_file).warnings if "start folder" in text
    ]
    assert str(expected.resolve()) in warning and str(used.resolve()) in warning

    assert run_frozen_case(editor, lock_file, confirmed=lambda: False) == 1
    assert f"Warning   {warning}" in capsys.readouterr().out


def _voxels(path: Path, name: str) -> None:
    if name == "text":
        path.write_text("hello")
    elif name == "none":
        np.savez(path)
    elif name == "words":
        np.savez(path, phase=np.array(["a", "b"]))
    elif name == "objects":
        np.savez(path, phase=np.array([{}], dtype=object))
    else:
        with zipfile.ZipFile(path, "w") as archive, archive.open("phase.npy", "w") as member:
            header = {"descr": "<i8", "fortran_order": False, "shape": (100_000, 100_000, 1000)}
            np.lib.format.write_array_header_1_0(member, header)


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("text", "not an .npz archive"),
        ("none", "contains no arrays"),
        ("words", "not phase numbers"),
        ("objects", "Object arrays cannot be loaded"),
        ("huge", "declares 10000000000000 values"),
    ],
)
def test_an_unusable_voxel_file_says_why(
    editor: CaseEditor, case_folder: Path, name: str, reason: str
) -> None:
    _voxels(case_folder / "cell.npz", name)
    with pytest.raises(CaseToolError, match=reason) as raised:
        editor.resource_inspect("cell.npz", "tifft")
    assert raised.value.code == "inspection_failed"
    states = {item.app_id: item.state.value for item in editor.registry.inventory().apps}
    assert states["tifft"] == "available"


def test_voxels_that_are_not_whole_numbers_are_reported(
    editor: CaseEditor, case_folder: Path
) -> None:
    np.savez(case_folder / "cell.npz", phase=np.array([[[0.0, 1.0, 1.5, np.nan]]]))
    answer = editor.resource_inspect("cell.npz", "tifft")
    assert any("2 of 4 values are not whole numbers" in note for note in answer["notes"])


def test_the_cause_of_a_failed_run_is_shown(tmp_path: Path) -> None:
    assert _cause(tmp_path, ["", "ValueError: no steps"]) == "ValueError: no steps"
    (tmp_path / "failure.txt").write_text("Traceback ...\nKeyError: 'displacement'\n")
    shown = _cause(tmp_path, ["noise"])
    assert shown.startswith("KeyError: 'displacement'\n") and "failure.txt" in shown


def test_a_case_file_shows_its_text(editor: CaseEditor, case_folder: Path) -> None:
    new = editor.case_new("tipf", TIPF_TEMPLATE, "case.yaml")
    shown = editor.resource_inspect("case.yaml")
    assert shown["app"] == "tipf" and shown["sha256"] == new["sha256"]
    lines = shown["lines"]
    assert lines["items"] == (case_folder / "case.yaml").read_text().splitlines()
    assert editor.resource_inspect("case.yaml", start=2)["lines"]["items"] == lines["items"][2:]
    # A file that is no case of an application stays closed.
    (case_folder / "notes.yaml").write_text("secret: 1\n")
    with pytest.raises(CaseToolError):
        editor.resource_inspect("notes.yaml")


def test_a_run_from_elsewhere_is_read_without_its_frozen_case(
    editor: CaseEditor, case_folder: Path
) -> None:
    editor.case_new("tipf", TIPF_TEMPLATE, "case.yaml")
    run = case_folder / "from_a_colleague"
    run.mkdir()
    (case_folder / "case.yaml").rename(run / "config.yaml")
    name = "05_binary_allen_cahn_mixed_bc_3d"
    config = yaml.safe_load((run / "config.yaml").read_text())
    config["name"], config["output"]["directory"] = name, "results"
    (run / "config.yaml").write_text(yaml.safe_dump(config))
    output = run / "results" / name
    output.mkdir(parents=True)
    np.savez(output / f"{name}_t000000.npz", phis=np.full((3, 3, 3, 1), 0.5))
    summary = editor.result_summarize("from_a_colleague")
    assert summary["app"] == "tipf" and summary["tables"]
    assert "does not stand below a frozen case" in summary["notes"][0]
    for inside in ("results", f"results/{name}/{name}_t000000.npz", "config.yaml"):
        assert editor.result_summarize(f"from_a_colleague/{inside}") == summary
    # A lock file is looked for two folders above the run. That folder is not listed here.
    (case_folder.parent / LOCK_NAME).write_text("{}")
    notes = editor.result_summarize("from_a_colleague")["notes"]
    assert f"{LOCK_NAME} is not in a listed folder, so it was not read" in notes[0]
    with pytest.raises(CaseToolError) as raised:
        editor.result_summarize(".")
    assert raised.value.code == "run_missing"


def test_every_template_says_what_it_is_for(editor: CaseEditor) -> None:
    for app in ("tifem", "tipf"):
        for item in editor.app_describe(app, "templates")["items"]:
            assert 10 < len(item["description"]) <= 240, item


def test_a_schema_path_needs_no_exact_slashes(editor: CaseEditor) -> None:
    pages = [
        editor.app_describe("tipf", "schema", item)["items"] for item in ("/time", "time", "/time/")
    ]
    assert pages[0] == pages[1] == pages[2] and pages[0]
