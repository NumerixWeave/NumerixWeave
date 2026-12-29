"""Cases are started, changed and frozen by the application, with TiPF as the lightest one."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from nw_capabilities import cases, cli
from nw_capabilities.cases import CaseEditor, CaseToolError
from nw_capabilities.cases.files import file_sha256
from nw_capabilities.cases.lock import ExperimentLock
from nw_capabilities.input_files import folder_files

TEMPLATE = "tipf.demo.examples-pf-demos-05-binary-allen-cahn-mixed-bc-3d-config"


@pytest.fixture
def case(editor: CaseEditor) -> dict[str, Any]:
    return editor.case_new("tipf", TEMPLATE, "study/case.yaml")


def _replace(path: str, value: Any) -> list[dict[str, Any]]:
    return [{"op": "replace", "path": path, "value": value}]


def test_a_new_case_is_ready_and_its_hash_is_the_one_on_disk(
    editor: CaseEditor, case: dict[str, Any], case_folder: Path
) -> None:
    assert case["ready"] and case["file"] == str(case_folder / "study/case.yaml")
    assert editor.case_check("study/case.yaml")["sha256"] == case["sha256"]


def test_nothing_is_overwritten_or_written_elsewhere(
    editor: CaseEditor, case: dict[str, Any], tmp_path: Path, case_folder: Path
) -> None:
    (case_folder / "out").symlink_to(tmp_path)
    for path, code in (
        ("study/case.yaml", "file_exists"),
        ("../case.yaml", "outside_case_folder"),
        (str(tmp_path / "case.yaml"), "outside_case_folder"),
        ("out/case.yaml", "outside_case_folder"),
        ("case.py", "format_unknown"),
    ):
        with pytest.raises(CaseToolError) as raised:
            editor.case_new("tipf", TEMPLATE, path)
        assert raised.value.code == code, path
    assert not (tmp_path / "case.yaml").exists()


def test_a_patch_changes_the_named_field_only(
    editor: CaseEditor, case: dict[str, Any], case_folder: Path
) -> None:
    before = yaml.safe_load(Path(case["file"]).read_text())
    answer = editor.case_patch("study/case.yaml", case["sha256"], _replace("/name", "thin film"))
    after = yaml.safe_load(Path(case["file"]).read_text())

    assert answer["written"] and answer["sha256"] != case["sha256"]
    assert after == {**before, "name": "thin film"}
    assert editor.case_check("study/case.yaml")["sha256"] == answer["sha256"]


def test_an_outdated_hash_changes_nothing(editor: CaseEditor, case: dict[str, Any]) -> None:
    editor.case_patch("study/case.yaml", case["sha256"], _replace("/name", "first"))
    content = Path(case["file"]).read_bytes()
    for call in (
        lambda: editor.case_patch("study/case.yaml", case["sha256"], _replace("/name", "second")),
        lambda: editor.case_freeze("study/case.yaml", case["sha256"]),
    ):
        with pytest.raises(CaseToolError) as raised:
            call()
        assert raised.value.code == "case_changed"
    assert Path(case["file"]).read_bytes() == content


def test_an_invalid_change_is_not_written_and_names_the_field(
    editor: CaseEditor, case: dict[str, Any]
) -> None:
    content = Path(case["file"]).read_bytes()
    answer = editor.case_patch("study/case.yaml", case["sha256"], _replace("/grid/dims", [0, 8, 8]))

    assert not answer["written"] and not answer["ready"] and answer["sha256"] == case["sha256"]
    assert any(item["pointer"].startswith("/grid/dims") for item in answer["findings"])
    assert Path(case["file"]).read_bytes() == content


@pytest.mark.parametrize(
    ("patch", "code"),
    [
        ([], "patch_invalid"),
        ([{"op": "move", "from": "/a", "path": "/b"}], "patch_invalid"),
        (_replace("/no/such/field", 1), "patch_failed"),
        (
            [{"op": "test", "path": "/name", "value": "other"}, *_replace("/name", "new")],
            "patch_failed",
        ),
    ],
)
def test_an_unusable_patch_is_refused(
    editor: CaseEditor, case: dict[str, Any], patch: list[dict[str, Any]], code: str
) -> None:
    with pytest.raises(CaseToolError) as raised:
        editor.case_patch("study/case.yaml", case["sha256"], patch)
    assert raised.value.code == code


def test_only_the_engineer_allows_experimental_options(
    editor: CaseEditor, case: dict[str, Any]
) -> None:
    switch_on = [{"op": "add", "path": "/allow_experimental", "value": True}]
    with pytest.raises(CaseToolError) as raised:
        editor.case_patch("study/case.yaml", case["sha256"], switch_on)
    assert raised.value.code == "engineer_decides"

    file = Path(case["file"])
    file.write_text(file.read_text() + "allow_experimental: true\n")
    current = editor.case_check("study/case.yaml")
    assert editor.case_patch("study/case.yaml", current["sha256"], _replace("/name", "a"))[
        "written"
    ]


@pytest.mark.parametrize("value", [1, 1.0, "true", "yes", "on", "1", "t", "Y"])
def test_every_spelling_of_the_opt_in_is_the_engineers_decision(
    editor: CaseEditor, case: dict[str, Any], value: Any
) -> None:
    content = Path(case["file"]).read_bytes()
    with pytest.raises(CaseToolError) as raised:
        editor.case_patch(
            "study/case.yaml",
            case["sha256"],
            [{"op": "add", "path": "/allow_experimental", "value": value}],
        )
    assert raised.value.code == "engineer_decides"
    assert Path(case["file"]).read_bytes() == content


def test_a_template_that_opts_in_leaves_the_decision_to_the_engineer(
    editor: CaseEditor, case_folder: Path
) -> None:
    template = next(
        item.id
        for item in editor.registry.templates("tifem")
        if any(
            evidence.reference.endswith("31_chaboche_cyclic_cube/config.yaml")
            for evidence in item.evidence
        )
    )
    new = editor.case_new("tifem", template, "cube.yaml")
    written = (case_folder / "cube.yaml").read_text()
    assert "allow_experimental" not in written and "allow_experimental" in new["note"]
    assert not new["ready"] and "ask" in {item["level"] for item in new["findings"]}

    (case_folder / "cube.yaml").write_text(written + "allow_experimental: true\n")
    allowed = editor.case_check("cube.yaml", "tifem")
    assert "ask" not in {item["level"] for item in allowed["findings"]}


def test_a_check_takes_the_options_of_the_run(editor: CaseEditor, case: dict[str, Any]) -> None:
    assert editor.case_check("study/case.yaml", options={"backend": "cpu"})["ready"]
    with pytest.raises(CaseToolError, match="/processes") as raised:
        editor.case_check("study/case.yaml", options={"processes": 0})
    assert raised.value.code == "run_options_invalid"


@pytest.mark.skipif(os.name == "nt", reason="needs symbolic links")
def test_a_freeze_does_not_follow_a_link_out_of_the_folder(
    editor: CaseEditor, case: dict[str, Any], tmp_path: Path, case_folder: Path
) -> None:
    (tmp_path / "elsewhere").mkdir()
    (case_folder / "study/frozen").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(CaseToolError) as raised:
        editor.case_freeze("study/case.yaml", case["sha256"])
    assert raised.value.code == "outside_case_folder"
    assert not any((tmp_path / "elsewhere").iterdir())


def test_a_hand_written_file_with_comments_is_kept_once(
    editor: CaseEditor, case: dict[str, Any]
) -> None:
    file = Path(case["file"])
    by_hand = "# do not lose this\n" + file.read_text()
    file.write_text(by_hand)
    sha256 = editor.case_check("study/case.yaml")["sha256"]

    first = editor.case_patch("study/case.yaml", sha256, _replace("/name", "a"))
    second = editor.case_patch("study/case.yaml", first["sha256"], _replace("/name", "b"))

    assert Path(first["original_with_comments"]).read_text() == by_hand
    assert "original_with_comments" not in second


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_a_rewritten_file_keeps_its_mode(editor: CaseEditor, case: dict[str, Any]) -> None:
    os.chmod(case["file"], 0o640)
    editor.case_patch("study/case.yaml", case["sha256"], _replace("/name", "a"))
    assert Path(case["file"]).stat().st_mode & 0o777 == 0o640


def test_a_freeze_writes_the_canonical_case_and_its_lock(
    editor: CaseEditor, case: dict[str, Any]
) -> None:
    answer = editor.case_freeze("study/case.yaml", case["sha256"])
    lock_file = Path(answer["lock_file"])
    lock = ExperimentLock.load(lock_file)

    assert answer["frozen"] and str(lock_file) in answer["run_command"]
    assert lock_file.parent.parent == Path(case["file"]).parent / "frozen"
    assert lock.changes(lock_file.parent) == []
    assert lock.frozen_from_sha256 == case["sha256"]
    warnings = json.loads(lock_file.read_text())["warnings"]
    assert isinstance(warnings, list)
    assert not any("not listed as supported" in text for text in warnings)
    # The same version again: the same files, untouched.
    written = lock_file.stat().st_mtime_ns
    assert editor.case_freeze("study/case.yaml", case["sha256"])["lock_file"] == str(lock_file)
    assert lock_file.stat().st_mtime_ns == written


def test_the_command_line_writes_the_same_way(
    editor: CaseEditor,
    case_folder: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(case_folder)
    monkeypatch.setattr(cases, "CaseEditor", lambda base: editor)

    def command(*words: str, status: int = 0) -> dict[str, Any]:
        assert cli.main(list(words)) == status
        return json.loads(capsys.readouterr().out)

    new = command("new", "tipf", TEMPLATE, "case.yaml")
    invalid = json.dumps(_replace("/grid/dims", [0, 8, 8]))
    command("patch", "case.yaml", new["sha256"], invalid, status=1)
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(_replace("/name", "typed"))))
    changed = command("patch", "case.yaml", new["sha256"], "-")
    assert command("freeze", "case.yaml", changed["sha256"])["frozen"]
    assert cli.main(["patch", "case.yaml", changed["sha256"], "not json"]) == 2
    assert "not JSON" in capsys.readouterr().err


def test_a_case_that_is_not_ready_is_not_frozen(editor: CaseEditor, case_folder: Path) -> None:
    (case_folder / "case.yaml").write_text("name: x\n")
    sha256 = editor.case_check("case.yaml", "tipf")["sha256"]
    answer = editor.case_freeze("case.yaml", sha256, "tipf")
    assert not answer["frozen"] and "lock_file" not in answer
    assert not (case_folder / "frozen").exists()


def test_every_change_after_the_freeze_is_named(tmp_path: Path) -> None:
    (tmp_path / "case.yaml").write_text("a: 1\n")
    (tmp_path / "mesh.inp").write_text("mesh")
    lock = ExperimentLock(
        app_id="app",
        package="nw-app",
        package_version="1",
        frozen_from=str(tmp_path / "case.yaml"),
        frozen_from_sha256="",
        case_sha256=file_sha256(tmp_path / "case.yaml"),
        run_revision="",
        inputs=(
            {
                "pointer": "/mesh",
                "path": str(tmp_path / "mesh.inp"),
                "sha256": file_sha256(tmp_path / "mesh.inp"),
            },
        ),
        frozen_at="2026-01-31T00:00:00Z",
    )
    assert lock.changes(tmp_path) == []
    (tmp_path / "mesh.inp").write_text("other mesh")
    assert lock.changes(tmp_path) == [f"{tmp_path / 'mesh.inp'} has changed."]
    (tmp_path / "case.yaml").unlink()
    assert f"{tmp_path / 'case.yaml'} is missing." in lock.changes(tmp_path)


def test_the_hash_of_a_folder_covers_names_and_content(tmp_path: Path) -> None:
    (tmp_path / "state/part").mkdir(parents=True)
    (tmp_path / "state/part/a.npz").write_text("1")
    first = file_sha256(tmp_path / "state")
    (tmp_path / "state/part/a.npz").rename(tmp_path / "state/part/b.npz")
    renamed = file_sha256(tmp_path / "state")
    (tmp_path / "state/part/b.npz").write_text("2")
    assert len({first, renamed, file_sha256(tmp_path / "state")}) == 3


@pytest.mark.skipif(os.name == "nt", reason="needs symbolic links")
def test_the_hash_of_a_folder_covers_the_folders_it_links_to(tmp_path: Path) -> None:
    (tmp_path / "steps/step_2").mkdir(parents=True)
    (tmp_path / "steps/step_2/a.npz").write_text("1")
    (tmp_path / "state").mkdir()
    empty = file_sha256(tmp_path / "state")
    (tmp_path / "state/step_2").symlink_to(tmp_path / "steps/step_2")
    linked = file_sha256(tmp_path / "state")
    assert linked == file_sha256(tmp_path / "steps") != empty

    (tmp_path / "steps/step_2/a.npz").write_text("2")
    changed = file_sha256(tmp_path / "state")
    assert changed != linked
    # A link back to a folder around it adds nothing and does not go on for ever.
    (tmp_path / "steps/step_2/again").symlink_to(tmp_path / "state")
    (tmp_path / "state/self").symlink_to("self")
    assert "a.npz" in str(folder_files(tmp_path / "state"))
    assert file_sha256(tmp_path / "state") == changed


def test_two_programs_with_the_same_version_cannot_both_write(
    editor: CaseEditor, case: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    target = editor.base / "study/case.yaml"
    prepare = editor._text

    def saved_meanwhile(*arguments: Any) -> bytes:
        text = prepare(*arguments)
        target.write_text(target.read_text("utf-8") + "# saved by the engineer\n", "utf-8")
        return text

    monkeypatch.setattr(editor, "_text", saved_meanwhile)
    with pytest.raises(CaseToolError, match="is not the version") as raised:
        editor.case_patch("study/case.yaml", case["sha256"], _replace("/name", "mine"))
    assert raised.value.code == "case_changed"
    assert target.read_text("utf-8").endswith("# saved by the engineer\n")


def test_one_process_at_a_time_changes_a_file(tmp_path: Path) -> None:
    file = tmp_path / "count"
    file.write_text("0")
    program = (
        "import sys, time, pathlib\n"
        "from nw_capabilities.cases.files import changing\n"
        "file = pathlib.Path(sys.argv[1])\n"
        "for _ in range(20):\n"
        "    with changing(file):\n"
        "        count = int(file.read_text())\n"
        "        time.sleep(0.001)\n"
        "        file.write_text(str(count + 1))\n"
    )
    workers = [subprocess.Popen([sys.executable, "-c", program, str(file)]) for _ in range(3)]
    assert [worker.wait(timeout=60) for worker in workers] == [0, 0, 0]
    assert file.read_text() == "60"
    assert [item.name for item in tmp_path.iterdir()] == ["count"]


@pytest.mark.parametrize(
    "path",
    ["a\0.yaml", "x" * 300 + ".yaml", ".github/workflows/x.yaml", "x\n.yaml", "\u202ex.yaml"],
    ids=["null", "long", "hidden", "line break", "direction mark"],
)
def test_an_unusable_name_is_refused_as_one(editor: CaseEditor, path: str) -> None:
    with pytest.raises(CaseToolError) as raised:
        editor.case_new("tipf", TEMPLATE, path)
    assert raised.value.code == "path_unusable"


@pytest.mark.skipif(os.name == "nt", reason="needs symbolic links")
def test_links_that_lead_to_each_other_are_refused(editor: CaseEditor) -> None:
    (editor.base / "loop.yaml").symlink_to("loop.yaml")
    with pytest.raises(CaseToolError) as raised:
        editor.case_check("loop.yaml")
    assert raised.value.code == "path_unusable"
