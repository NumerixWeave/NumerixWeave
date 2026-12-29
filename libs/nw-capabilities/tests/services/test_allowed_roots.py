"""The folders of ``serve --allowed-root``: what a client may name, over the HTTP routes."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from nw_capabilities.server import AUTH_HEADER, SYSTEM_PATH, create_app
from nw_capabilities.services import (
    ServiceBoundaryError,
    ServicePolicy,
    ensure_contained_inputs,
)

DOCUMENTS = "/api/apps/mockapp/documents"
OUTSIDE = "path_outside_allowed_root"
needs_links = pytest.mark.skipif(os.name == "nt", reason="needs symbolic links")


class Service:
    """The routes of one service, asked about cases that name a mesh."""

    def __init__(self, client: TestClient) -> None:
        self.client = client

    def post(self, path: str, **body: Any) -> tuple[int, dict[str, Any]]:
        answer = self.client.post(path, json=body)
        return answer.status_code, answer.json()

    def document(self, source: str, mesh: str) -> dict[str, Any]:
        status, parsed = self.post(
            f"{DOCUMENTS}/parse",
            content=json.dumps({"mode": "demo", "mesh": {"file": mesh}}),
            source={"format": "json", "path": source},
        )
        assert status == 200, parsed
        return parsed["document"]

    def check(self, source: str, mesh: str) -> dict[str, Any]:
        content = json.dumps({"mode": "demo", "mesh": {"file": mesh}})
        status, answer = self.post(
            f"{DOCUMENTS}/check", content=content, source={"format": "json", "path": source}
        )
        assert status == 200, answer
        return answer

    def inspect(self, path: str) -> tuple[int, dict[str, Any]]:
        return self.post("/api/apps/mockapp/operations/document.inspect", input={"path": path})

    def answers(self, source: str, mesh: str) -> dict[str, tuple[int, dict[str, Any]]]:
        """What evaluate, normalize and the start of a run say about a case."""
        document = self.document(source, mesh)
        return {
            "evaluate": self.post(f"{DOCUMENTS}/evaluate", document=document),
            "normalize": self.post(f"{DOCUMENTS}/normalize", document=document),
            "prepare": self.post("/api/runs", app_id="mockapp", document=document),
        }


@pytest.fixture
def folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A checkout in which the service works, a folder with cases, and a folder of others."""
    for name in ("checkout/examples", "cases/study", "others"):
        (tmp_path / name).mkdir(parents=True)
    (tmp_path / "checkout/examples/mesh.inp").write_text("example")
    (tmp_path / "cases/study/mesh.inp").write_text("case")
    (tmp_path / "others/mesh.inp").write_text("other")
    monkeypatch.chdir(tmp_path / "checkout")
    return tmp_path


@pytest.fixture
def start(registry_for: Any, folders: Path) -> Iterator[Callable[..., Service]]:
    clients: list[TestClient] = []

    def make(*roots: Path, run_root: Path | None = folders / "runs") -> Service:
        app = create_app(
            "folder-token",
            provider_registry=registry_for(
                ("mockapp", "service_provider_targets:mesh_registration")
            ),
            service_policy=ServicePolicy(allowed_roots=roots),
            run_root=run_root,
        )
        client = TestClient(app, headers={AUTH_HEADER: "folder-token"})
        client.__enter__()
        clients.append(client)
        return Service(client)

    yield make
    for client in clients:
        client.__exit__(None, None, None)


@pytest.fixture
def service(start: Callable[..., Service], folders: Path) -> Service:
    return start(folders / "cases")


def _accepted(answers: dict[str, tuple[int, dict[str, Any]]]) -> bool:
    return {name: status for name, (status, _) in answers.items()} == {
        "evaluate": 200,
        "normalize": 200,
        "prepare": 202,
    }


def _assert_refused(service: Service, source: str, mesh: str, folder: Path) -> None:
    """Every call refuses the mesh, names its field and folder, and calls it by no other name."""
    for name, (status, error) in service.answers(source, mesh).items():
        assert (status, error["code"]) == (422, OUTSIDE), name
        assert error["pointer"] == "/mesh/file", name
        assert error["details"]["pointer"] == "/authored/mesh/file", name
        assert str(folder.resolve()) in error["message"], name
        assert "has to be added to the allowed folders" in error["message"], name
    check = service.check(source, mesh)
    assert not check["ready"] and check["inputs"] == []
    (finding,) = check["findings"]
    assert (finding["code"], finding["pointer"]) == (OUTSIDE, "/mesh/file")
    assert finding["folder"] == error["details"]["folder"] == str(folder.resolve())


def test_a_mesh_beside_the_case_is_found_in_every_call(service: Service, folders: Path) -> None:
    source = str(folders / "cases/study/case.json")
    mesh = folders / "cases/study/mesh.inp"

    answers = service.answers(source, "mesh.inp")
    assert _accepted(answers), answers
    (found,) = answers["normalize"][1]["resource_resolutions"]
    assert found["resolved"] == str(mesh.resolve())

    normalized = answers["normalize"][1]
    status, rendered = service.post(
        f"{DOCUMENTS}/render",
        document=normalized,
        profile="canonical",
        format="json",
        use_normalized=True,
    )
    assert status == 200 and json.loads(rendered["text"])["mesh"] == {"file": "mesh.inp"}

    check = service.check(source, "mesh.inp")
    assert check["ready"], check["findings"]
    assert [item["resolved"] for item in check["inputs"]] == [str(mesh.resolve())]


def test_the_folder_of_the_case_goes_before_the_checkout(service: Service, folders: Path) -> None:
    (folders / "checkout/mesh.inp").write_text("checkout")
    (folders / "checkout/only-here.inp").write_text("checkout")
    source = str(folders / "cases/study/case.json")
    found = {
        name: service.check(source, name)["inputs"][0]["resolved"]
        for name in ("mesh.inp", "only-here.inp")
    }
    assert found == {
        "mesh.inp": str((folders / "cases/study/mesh.inp").resolve()),
        "only-here.inp": str((folders / "checkout/only-here.inp").resolve()),
    }
    answer = service.check(source, "only-here.inp")
    (remark,) = [item for item in answer["findings"] if item["code"] == "input_from_start_folder"]
    assert answer["ready"] and (remark["level"], remark["pointer"]) == ("warn", "/mesh/file")
    for folder in ("checkout", "cases/study"):
        assert str((folders / folder).resolve() / "only-here.inp") in remark["message"]


def test_a_case_outside_is_refused(service: Service, folders: Path) -> None:
    source = {"format": "json", "path": str(folders / "others/case.json")}
    for call in ("/api/documents/recognize", f"{DOCUMENTS}/parse", f"{DOCUMENTS}/check"):
        status, error = service.post(call, content='{"mode": "demo"}', source=source)
        assert (status, error["code"]) == (422, OUTSIDE), call
        assert error["details"]["pointer"] == "/source/path"
        assert str((folders / "others").resolve()) in error["message"]

    document = service.document(str(folders / "cases/study/case.json"), "mesh.inp")
    document["source"] = source
    for call in ("evaluate", "normalize"):
        status, error = service.post(f"{DOCUMENTS}/{call}", document=document)
        assert (status, error["code"]) == (422, OUTSIDE), call


@pytest.mark.parametrize("mesh", ["absolute", "../../others/mesh.inp", "../../others/gone.inp"])
def test_a_mesh_outside_is_refused_and_never_called_missing(
    service: Service, folders: Path, mesh: str
) -> None:
    named = str(folders / "others/mesh.inp") if mesh == "absolute" else mesh
    source = str(folders / "cases/study/case.json")
    _assert_refused(service, source, named, folders / "others")


@needs_links
def test_a_link_counts_as_the_place_it_leads_to(service: Service, folders: Path) -> None:
    study = folders / "cases/study"
    (study / "out.inp").symlink_to(folders / "others/mesh.inp")
    (study / "gone.inp").symlink_to(folders / "others/gone.inp")
    for link in ("out.inp", "gone.inp"):
        _assert_refused(service, str(study / "case.json"), link, folders / "others")

    # The case itself can be a link as well. Its mesh is looked for where the case really is.
    (folders / "cases/case.json").symlink_to(study / "case.json")
    (study / "case.json").touch()
    assert _accepted(service.answers(str(folders / "cases/case.json"), "mesh.inp"))


def test_dots_that_stay_inside_are_accepted(service: Service, folders: Path) -> None:
    (folders / "cases/meshes").mkdir()
    (folders / "cases/meshes/part.inp").write_text("part")
    source = str(folders / "cases/study/../study/case.json")
    assert _accepted(service.answers(source, "../meshes/part.inp"))
    assert service.check(source, "../meshes/part.inp")["ready"]


@pytest.mark.parametrize(
    "lines",
    [
        "*INCLUDE, INPUT=../../others/mesh.inp",
        "*NODE, NSET=all, INPUT=../../others/mesh.inp",
        '*ELEMENT, TYPE=C3D8,\n INPUT="../../others/mesh.inp"',
    ],
    ids=["include", "nodes", "continued and quoted"],
)
def test_a_mesh_cannot_include_a_file_from_outside(
    service: Service, folders: Path, lines: str
) -> None:
    study = folders / "cases/study"
    (study / "parts.inp").write_text(f"{lines}\n")
    source = str(study / "case.json")
    status, error = service.answers(source, "parts.inp")["prepare"]
    assert (status, error["code"], error["pointer"]) == (422, OUTSIDE, "/mesh/file")
    assert not service.check(source, "parts.inp")["ready"]
    status, error = service.inspect(str(study / "parts.inp"))
    assert (status, error["code"]) == (422, OUTSIDE)


def test_an_operation_reads_the_allowed_folders_and_no_others(
    service: Service, folders: Path
) -> None:
    (folders / "runs/run-1").mkdir(parents=True)
    (folders / "runs/run-1/result.txt").write_text("result")
    for path, text in (
        (str(folders / "cases/study/mesh.inp"), "case"),
        (str(folders / "runs/run-1/result.txt"), "result"),
        (str(folders / "checkout/examples/mesh.inp"), "example"),
        ("examples/mesh.inp", "example"),
    ):
        status, answer = service.inspect(path)
        assert status == 200 and answer["output"] == {"inside": True, "text": text}, path

    status, error = service.inspect(str(folders / "others/mesh.inp"))
    assert (status, error["code"]) == (422, OUTSIDE)
    assert error["details"]["pointer"] == "/input/path"


@needs_links
def test_an_operation_refuses_a_folder_with_a_link_that_leads_out(
    service: Service, folders: Path
) -> None:
    (folders / "cases/run").mkdir()
    assert service.inspect(str(folders / "cases/run"))[0] == 200
    (folders / "cases/run/fields.npz").symlink_to(folders / "others/mesh.inp")
    status, error = service.inspect(str(folders / "cases/run"))
    assert (status, error["code"]) == (422, OUTSIDE)


def test_examples_and_the_run_root_need_no_listing(service: Service, folders: Path) -> None:
    source = "examples/case.json"
    answers = service.answers(source, "mesh.inp")
    assert _accepted(answers)
    assert _accepted(service.answers(source, "examples/mesh.inp"))
    run = folders / "runs" / answers["prepare"][1]["run_id"]
    assert (run / "case.json").is_file()
    # Neither opens the folder around it.
    _assert_refused(service, source, "../../others/mesh.inp", folders / "others")
    assert service.inspect(str(folders / "mesh.inp"))[1]["code"] == OUTSIDE


def test_the_temporary_run_root_can_be_read(
    start: Callable[..., Service], folders: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    temporary = folders / "temporary"
    temporary.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temporary))
    service = start(folders / "cases", run_root=None)
    (run_root,) = temporary.glob("nw-capabilities-runs-*")
    (run_root / "result.txt").write_text("result")
    status, answer = service.inspect(str(run_root / "result.txt"))
    assert status == 200 and answer["output"] == {"inside": True, "text": "result"}
    # A run can also start from what another one has written there.
    source = str(folders / "cases/study/case.json")
    assert _accepted(service.answers(source, str(run_root / "result.txt")))
    assert service.inspect(str(temporary / "other.txt"))[1]["code"] == OUTSIDE


@needs_links
def test_a_place_outside_that_was_not_chosen_is_not_told(
    start: Callable[..., Service], folders: Path
) -> None:
    (folders / "checkout/mesh.inp").symlink_to(folders / "others/mesh.inp")
    beside = str((folders / "cases/study/mesh.inp").resolve())

    def candidates(service: Service, source: str) -> list[str]:
        document = service.document(source, "mesh.inp")
        status, normalized = service.post(f"{DOCUMENTS}/normalize", document=document)
        assert status == 200, normalized
        return normalized["resource_resolutions"][0]["candidates"]

    source = str(folders / "cases/study/case.json")
    assert candidates(start(folders / "cases"), source) == [beside]
    # Without allowed folders the answer of the provider stays as it is.
    example = str((folders / "checkout/examples/mesh.inp").resolve())
    outside = str((folders / "others/mesh.inp").resolve())
    assert candidates(start(), "examples/case.json") == [example, outside]


@needs_links
def test_a_missing_mesh_does_not_tell_of_a_place_outside(service: Service, folders: Path) -> None:
    (folders / "checkout/lost.inp").symlink_to(folders / "others/lost.inp")
    document = service.document(str(folders / "cases/study/case.json"), "lost.inp")
    status, error = service.post("/api/runs", app_id="mockapp", document=document)
    assert status == 422
    (finding,) = error["details"]["diagnostics"]
    assert finding["details"]["candidates"] == [str((folders / "cases/study/lost.inp").resolve())]


@needs_links
def test_dots_are_resolved_before_a_file_is_looked_for(service: Service, folders: Path) -> None:
    """``missing`` exists in the checkout only, and beside the case the name leads outside."""
    (folders / "checkout/missing").mkdir()
    (folders / "checkout/mesh.inp").write_text("checkout")
    (folders / "cases/study/mesh.inp").unlink()
    (folders / "cases/study/mesh.inp").symlink_to(folders / "others/mesh.inp")
    source = str(folders / "cases/study/case.json")
    _assert_refused(service, source, "missing/../mesh.inp", folders / "others")


def test_names_in_an_included_file_start_from_the_folder_of_the_mesh(
    service: Service, folders: Path
) -> None:
    study = folders / "cases/study"
    (study / "parts").mkdir()
    (study / "mesh.inp").write_text("*INCLUDE, INPUT=parts/a.inp\n")
    (study / "parts/a.inp").write_text("*INCLUDE, INPUT=nodes.inc\n")
    (study / "nodes.inc").write_text("*NODE\n")
    check = service.check(str(study / "case.json"), "mesh.inp")
    names = [Path(item["resolved"]).name for item in check["inputs"]]
    assert check["ready"] and names == ["mesh.inp", "a.inp", "nodes.inc"]
    (study / "nodes.inc").unlink()
    missing = service.check(str(study / "case.json"), "mesh.inp")["findings"]
    assert [item["code"] for item in missing if item["level"] == "block"] == ["input_missing"]


def test_a_choice_that_is_called_path_is_no_input(folders: Path) -> None:
    policy = ServicePolicy(allowed_roots=(folders / "cases",))
    outside = str(folders / "others/mesh.inp")
    ensure_contained_inputs({"solver": {"path": outside}}, policy=policy, pointer="/authored")
    with pytest.raises(ServiceBoundaryError) as raised:
        ensure_contained_inputs({"seed": {"path": outside}}, policy=policy, pointer="/authored")
    assert raised.value.error.pointer == "/seed/path"


def test_a_client_sees_the_folders_that_were_given(
    start: Callable[..., Service], folders: Path
) -> None:
    service = start(folders / "cases", folders / "others")
    expected = [str((folders / name).resolve()) for name in ("cases", "others")]
    assert service.client.get(SYSTEM_PATH).json()["allowed_roots"] == expected
    assert start().client.get(SYSTEM_PATH).json()["allowed_roots"] == []


def test_without_allowed_folders_nothing_changes(
    start: Callable[..., Service], folders: Path
) -> None:
    service = start()
    for path in (str(folders / "cases/study/case.json"), "../case.json"):
        status, error = service.post(
            f"{DOCUMENTS}/parse",
            content='{"mode": "demo"}',
            source={"format": "json", "path": path},
        )
        assert (status, error["code"]) == (422, OUTSIDE)
    assert "not permitted without an allowed root" in service.inspect(str(folders))[1]["message"]

    assert _accepted(service.answers("examples/case.json", "mesh.inp"))
    # The field of a mesh was never judged, so a case with an absolute one still starts.
    assert _accepted(service.answers("case.json", str(folders / "others/mesh.inp")))
