"""What the run command says about a frozen case, and what it compares before the start."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from nw_capabilities.cases import CaseEditor, CaseToolError, running, software
from nw_capabilities.cases.lock import CASE_NAME, ExperimentLock
from nw_capabilities.cases.running import run_frozen_case
from nw_capabilities.cases.software import PackageRecord, package_differences

TEMPLATE = "tipf.demo.examples-pf-demos-05-binary-allen-cahn-mixed-bc-3d-config"


@pytest.fixture
def lock_file(editor: CaseEditor) -> Path:
    case = editor.case_new("tipf", TEMPLATE, "study/case.yaml")
    return Path(editor.case_freeze("study/case.yaml", case["sha256"])["lock_file"])


def _shown(editor: CaseEditor, lock_file: Path, capsys: Any) -> str:
    assert run_frozen_case(editor, lock_file, confirmed=lambda: False) == 1
    return capsys.readouterr().out


def test_unchanged_is_said_of_what_was_compared_only(
    editor: CaseEditor, lock_file: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    shown = _shown(editor, lock_file, capsys)
    (line,) = [line for line in shown.splitlines() if line.startswith("Unchanged")]
    assert line == "Unchanged the frozen case, the configuration made of it"
    assert "Differs" not in shown and "Nothing was started." in shown


def test_other_program_files_and_a_changed_original_are_shown_first(
    editor: CaseEditor,
    lock_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    recorded = ExperimentLock.load(lock_file).packages
    assert {"nw-capabilities", "nw-tipf"} <= {item.name for item in recorded}
    assert all(item.files_sha256 for item in recorded if item.name == "nw-tipf")

    changed = tuple(
        item.model_copy(update={"files_sha256": "0"}) if item.name == "nw-tipf" else item
        for item in recorded
    )
    monkeypatch.setattr(running, "installed_packages", lambda: changed)
    original = editor.base / "study/case.yaml"
    original.write_text(original.read_text() + "# a later thought\n")
    shown = _shown(editor, lock_file, capsys)
    assert "Differs   The program files of nw-tipf" in shown
    assert f"Differs   {original} has changed since the freeze" in shown


def test_a_change_during_the_question_stops_the_start(editor: CaseEditor, lock_file: Path) -> None:
    def confirmed_after_an_edit() -> bool:
        (lock_file.parent / CASE_NAME).write_text("name: other\n")
        return True

    with pytest.raises(CaseToolError, match="has changed") as raised:
        run_frozen_case(editor, lock_file, confirmed=confirmed_after_an_edit)
    assert raised.value.code == "lock_broken"
    assert not (lock_file.parent / "runs").exists()


def _lead_out(editor: CaseEditor, file: Path) -> None:
    """Put a link to a file outside the listed folder in the place of ``file``."""
    outside = editor.base.parent / file.name
    file.rename(outside)
    file.symlink_to(outside)


@pytest.mark.skipif(os.name == "nt", reason="needs symbolic links")
@pytest.mark.parametrize("during_the_question", [False, True])
def test_a_frozen_case_that_leads_out_of_the_folders_is_not_read(
    editor: CaseEditor, lock_file: Path, during_the_question: bool
) -> None:
    def confirmed() -> bool:
        assert during_the_question
        _lead_out(editor, lock_file.parent / CASE_NAME)
        return True

    if not during_the_question:
        _lead_out(editor, lock_file.parent / CASE_NAME)
    with pytest.raises(CaseToolError) as raised:
        run_frozen_case(editor, lock_file, confirmed=confirmed)
    assert raised.value.code == "folder_not_listed"
    assert not (lock_file.parent / "runs").exists()


@pytest.mark.skipif(os.name == "nt", reason="needs symbolic links")
def test_a_second_freeze_reads_no_lock_file_outside_the_folders(
    editor: CaseEditor, lock_file: Path
) -> None:
    sha256 = editor.case_check("study/case.yaml")["sha256"]
    assert editor.case_freeze("study/case.yaml", sha256)["lock_file"] == str(lock_file)
    _lead_out(editor, lock_file)
    with pytest.raises(CaseToolError) as raised:
        editor.case_freeze("study/case.yaml", sha256)
    assert raised.value.code == "folder_not_listed"


def test_every_difference_between_the_packages_is_named() -> None:
    def package(name: str, version: str = "1", files: str = "a") -> PackageRecord:
        return PackageRecord(name=name, version=version, files_sha256=files)

    before = (package("nw-a"), package("nw-b"), package("nw-c"), package("nw-d"))
    now = (package("nw-a"), package("nw-b", files="b"), package("nw-c", "2"), package("nw-e"))
    found = " ".join(package_differences(before, now))
    assert "nw-a" not in found
    for expected in (
        "The program files of nw-b 1 differ",
        "nw-c is version 2; at the freeze it was 1",
        "nw-d was installed at the freeze and is not now",
        "nw-e was not installed at the freeze",
    ):
        assert expected in found
    assert package_differences(before, before) == []
    assert "does not say" in package_differences((), now)[0]


def test_the_hash_of_a_package_covers_its_source_and_not_what_python_writes(
    tmp_path: Path,
) -> None:
    (tmp_path / "part").mkdir()
    (tmp_path / "part/law.py").write_text("x = 1\n")
    first = software._files_sha256(tmp_path)
    (tmp_path / "part/__pycache__").mkdir()
    (tmp_path / "part/__pycache__/law.pyc").write_bytes(b"0")
    assert software._files_sha256(tmp_path) == first
    (tmp_path / "part/law.py").write_text("x = 2\n")
    assert software._files_sha256(tmp_path) != first
