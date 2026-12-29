"""``mcp --start-in``: the second place for the input files of a case, from check to run."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from nw_capabilities.cases import CaseEditor, CaseFolders, CaseToolError
from nw_capabilities.cases.lock import ExperimentLock
from nw_capabilities.cases.running import run_frozen_case
from nw_capabilities.registry import ProviderRegistry
from nw_capabilities.server import AUTH_HEADER
from nw_capabilities.server.app import create_app
from nw_capabilities.services import ServicePolicy

CASE = "study/block.yaml"
REMARK = "input_from_start_folder"


@pytest.fixture
def starting(
    start_folder: Path, case_folder: Path, shared_registry: ProviderRegistry
) -> CaseEditor:
    return CaseEditor(case_folder, registry=shared_registry, start_in=start_folder)


def _codes(answer: dict[str, Any]) -> list[str]:
    return [item["code"] for item in answer["findings"]]


def _over_http(registry: ProviderRegistry, case: Path, listed: Path, start: Path) -> dict[str, Any]:
    """The check of a service that was started in ``start``."""
    policy = ServicePolicy(allowed_roots=(listed,), provider_directory=start)
    service = create_app("test-token", provider_registry=registry, service_policy=policy)
    with TestClient(service, headers={AUTH_HEADER: "test-token"}) as client:
        response = client.post(
            "/api/apps/tifem/documents/check",
            json={
                "content": case.read_text(encoding="utf-8"),
                "source": {"format": "yaml", "path": str(case)},
            },
        )
    assert response.status_code == 200, response.text
    return response.json()


def _assert_same(by_tool: dict[str, Any], by_http: dict[str, Any]) -> None:
    for name in ("ready", "sha256", "inputs"):
        assert by_tool[name] == by_http[name], name
    shown = [
        {key: value for key, value in item.items() if value not in ("", None)}
        for item in by_http["findings"]
    ]
    assert by_tool["findings"] == shown


def test_a_case_elsewhere_finds_its_mesh_as_in_the_service(
    editor: CaseEditor, starting: CaseEditor, start_folder: Path, case_folder: Path
) -> None:
    without = editor.case_check(CASE, "tifem")
    assert not without["ready"] and "input_missing" in _codes(without)

    checked = starting.case_check(CASE, "tifem")
    assert checked["ready"], checked["findings"]
    mesh = start_folder / "meshes/block.inp"
    assert [item["resolved"] for item in checked["inputs"]] == [str(mesh)]
    (remark,) = [item for item in checked["findings"] if item["code"] == REMARK]
    assert str(mesh) in remark["message"]
    assert str(case_folder / "study/meshes/block.inp") in remark["message"]

    case = case_folder / CASE
    _assert_same(checked, _over_http(editor.registry, case, case_folder, start_folder))


def test_an_example_whose_own_folder_is_listed_finds_its_mesh(
    start_folder: Path, case_folder: Path, tmp_path: Path, shared_registry: ProviderRegistry
) -> None:
    own = start_folder / "examples/own"
    own.mkdir(parents=True)
    (start_folder / "apps").mkdir()
    shutil.copy(case_folder / CASE, own / "block.yaml")
    list_file = tmp_path / "own-list.txt"
    list_file.write_text(f"{own}\n", encoding="utf-8")
    folders = CaseFolders(list_file, checkout=start_folder)

    def check(start_in: Path | None) -> dict[str, Any]:
        tools = CaseEditor(own, folders=folders, registry=shared_registry, start_in=start_in)
        return tools.case_check("block.yaml", "tifem")

    assert not check(None)["ready"]
    checked = check(start_folder)
    assert checked["ready"], checked["findings"]
    assert REMARK not in _codes(checked)
    _assert_same(checked, _over_http(shared_registry, own / "block.yaml", own, start_folder))


def test_the_start_folder_is_not_readable(
    starting: CaseEditor, start_folder: Path, case_folder: Path
) -> None:
    mesh = start_folder / "meshes/block.inp"
    shutil.copy(case_folder / CASE, start_folder / "block.yaml")
    (case_folder / "around.inp").write_text(f"*INCLUDE, INPUT={mesh}\n", encoding="utf-8")
    sha256 = starting.case_check(CASE, "tifem")["sha256"]
    other = str(start_folder / "block.yaml")
    rename = [{"op": "replace", "path": "/name", "value": "other"}]
    calls = [
        (lambda: starting.case_check(other, "tifem"), "folder_not_listed"),
        (lambda: starting.resource_inspect(other, "tifem"), "folder_not_listed"),
        (lambda: starting.resource_inspect(str(mesh), "tifem"), "folder_not_listed"),
        (lambda: starting.resource_inspect("around.inp", "tifem"), "folder_not_listed"),
        (lambda: starting.result_summarize(str(start_folder)), "folder_not_listed"),
        (lambda: starting.case_patch(other, sha256, rename), "outside_case_folder"),
        (lambda: starting.case_freeze(other, sha256), "outside_case_folder"),
    ]
    if os.name != "nt":
        (case_folder / "link.inp").symlink_to(mesh)
        calls.append((lambda: starting.resource_inspect("link.inp", "tifem"), "folder_not_listed"))
    for number, (call, code) in enumerate(calls):
        with pytest.raises(CaseToolError) as raised:
            call()
        assert raised.value.code == code, number

    listed = starting.apps_list()
    assert str(start_folder) not in listed["readable_folders"]
    assert listed["start_folder"]["path"] == str(start_folder)


def test_a_new_case_copies_no_file_of_the_start_folder(
    start_folder: Path, case_folder: Path, tmp_path: Path, shared_registry: ProviderRegistry
) -> None:
    demo = start_folder / "examples/fem/demos/00_elastic_smoke/config.yaml"
    demo.parent.mkdir(parents=True)
    shutil.copy(case_folder / CASE, demo)
    folders = CaseFolders(checkout=start_folder)
    tools = CaseEditor(
        case_folder, folders=folders, registry=shared_registry, start_in=start_folder
    )
    made = tools.case_new("tifem", "demo_00_elastic_smoke", "new/case.yaml")
    assert made["copied_inputs"] == []
    assert not (case_folder / "new/meshes").exists()
    assert made["ready"], made["findings"]


@pytest.fixture
def lock_file(starting: CaseEditor) -> Path:
    checked = starting.case_check(CASE, "tifem")
    frozen = starting.case_freeze(CASE, checked["sha256"], "tifem")
    assert frozen["frozen"], frozen["findings"]
    return Path(frozen["lock_file"])


@pytest.fixture
def engineer(case_folder: Path, tmp_path: Path, shared_registry: ProviderRegistry) -> CaseEditor:
    """The tools of the ``run`` command, typed in some other folder."""
    return CaseEditor(tmp_path, registry=shared_registry)


def test_a_run_takes_the_mesh_of_the_freeze(
    engineer: CaseEditor,
    lock_file: Path,
    start_folder: Path,
    case_folder: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mesh = start_folder / "meshes/block.inp"
    lock = ExperimentLock.load(lock_file)
    assert lock.start_folder == str(start_folder)
    assert [item.path for item in lock.inputs] == [str(mesh)]
    # Without the start folder, the run would find this one.
    (case_folder / "meshes").mkdir()
    shutil.copy(mesh, case_folder / "meshes/block.inp")

    assert run_frozen_case(engineer, lock_file, confirmed=lambda: False) == 1
    shown = capsys.readouterr().out
    assert f"Start in  {start_folder}" in shown and f"Input     {mesh}" in shown
    (warning,) = [text for text in lock.warnings if "start folder" in text]
    assert f"Warning   {warning}" in shown


def _change_the_mesh(start: Path, study: Path) -> None:
    with (start / "meshes/block.inp").open("a", encoding="utf-8") as file:
        file.write("** changed\n")


def _put_another_beside_the_case(start: Path, study: Path) -> None:
    (study / "meshes").mkdir()
    shutil.copy(start / "meshes/block.inp", study / "meshes/block.inp")


def _move_the_start_folder(start: Path, study: Path) -> None:
    start.rename(start.with_name("moved"))


@pytest.mark.parametrize(
    ("change", "code", "reason"),
    [
        (_change_the_mesh, "lock_broken", "block.inp has changed"),
        (_put_another_beside_the_case, "lock_broken", "another configuration"),
        (_move_the_start_folder, "start_folder_unusable", "is not an existing folder"),
    ],
)
def test_a_run_refuses_any_other_mesh(
    engineer: CaseEditor,
    lock_file: Path,
    start_folder: Path,
    case_folder: Path,
    change: Any,
    code: str,
    reason: str,
) -> None:
    change(start_folder, case_folder / "study")
    with pytest.raises(CaseToolError, match=reason) as raised:
        run_frozen_case(engineer, lock_file, confirmed=lambda: pytest.fail("must not ask"))
    assert raised.value.code == code and "Not started" in str(raised.value)


def test_a_lock_without_a_start_folder_says_nothing_of_it(
    editor: CaseEditor, start_folder: Path, case_folder: Path
) -> None:
    shutil.copytree(start_folder / "meshes", case_folder / "study/meshes")
    checked = editor.case_check(CASE, "tifem")
    frozen = editor.case_freeze(CASE, checked["sha256"], "tifem")
    written = json.loads(Path(frozen["lock_file"]).read_text(encoding="utf-8"))
    assert written["inputs"] and "start_folder" not in written
