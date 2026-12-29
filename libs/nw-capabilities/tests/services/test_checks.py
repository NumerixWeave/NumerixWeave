"""One answer for a case, whichever provider call knows about the problem."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from nw_capabilities.contracts import DocumentSource, RunOptions, SourceFormat
from nw_capabilities.server import AUTH_HEADER, create_app
from nw_capabilities.services import ServiceBoundaryError, ServicePolicy
from nw_capabilities.services.checks import CaseCheck, CaseCheckService, FindingLevel
from nw_capabilities.supported_studies import SupportedStudies

STUDIES = SupportedStudies.model_validate(
    {
        "studies": [
            {
                "app_id": "mockapp",
                "study": "Plain demo",
                "applies_when": {"/mode": ["demo"]},
                "decided_on": "2026-01-31",
                "reason": "for this test",
            }
        ]
    }
)


@pytest.fixture
def check(registry_for: Any) -> Any:
    registry = registry_for(("mockapp", "service_provider_targets:checked_registration"))

    def run(policy: ServicePolicy | None = None, **document: Any) -> CaseCheck:
        service = CaseCheckService(registry, policy=policy, studies=STUDIES)
        content = json.dumps(document).encode()
        return service.check("mockapp", content, DocumentSource(format=SourceFormat.JSON))

    yield run
    registry.close()


def _found(result: CaseCheck) -> list[tuple[str, str]]:
    return [(item.level.value, item.pointer) for item in result.findings]


def test_a_supported_case_is_ready_without_findings(check: Any) -> None:
    result = check(mode="demo")

    assert result.ready and result.findings == () and result.supported_study == "Plain demo"


def test_a_study_that_is_not_listed_is_a_warning_and_does_not_block(check: Any) -> None:
    result = check(mode="other")

    assert result.ready and result.supported_study == ""
    assert [item.code for item in result.findings] == ["study_not_listed"]
    assert result.findings[0].level is FindingLevel.WARN


def test_remarks_keep_their_level(check: Any) -> None:
    result = check(mode="remarks")

    assert result.ready
    assert _found(result)[:2] == [("warn", "/mode"), ("suggest", "")]


def test_an_option_blocks_only_where_the_document_uses_it(check: Any) -> None:
    assert _found(check(mode="demo", unsupported=1)) == [("block", "/unsupported")]
    assert check(mode="demo", unsupported=None).ready


def test_an_experimental_option_without_the_opt_in_is_a_decision(check: Any) -> None:
    result = check(mode="needs opt-in")

    assert not result.valid and not result.ready
    assert _found(result) == [("ask", "/mode")]


def test_the_opt_in_itself_is_pointed_out(check: Any) -> None:
    result = check(mode="demo", allow_experimental=True)

    assert result.ready
    assert _found(result) == [("warn", "/allow_experimental")]


def test_run_preparation_has_a_say(check: Any) -> None:
    result = check(mode="refused")

    assert result.valid and not result.ready
    assert _found(result)[0] == ("block", "/mode")
    assert result.findings[0].message == "no backend"


def test_every_input_file_is_listed_and_missing_ones_block(check: Any, tmp_path: Path) -> None:
    (tmp_path / "mesh.inp").touch()
    policy = ServicePolicy(provider_directory=tmp_path, allowed_roots=(tmp_path,))
    result = check(policy, mode="demo", files=["mesh.inp", "gone.inp", "gone too.inp"])

    assert _found(result) == [("block", "/files/1"), ("block", "/files/2")]
    assert [item.exists for item in result.inputs] == [True, False, False]


def test_an_input_outside_the_allowed_folders_blocks_and_is_not_described(
    check: Any, tmp_path: Path
) -> None:
    inside = tmp_path / "cases"
    inside.mkdir()
    (tmp_path / "secret.inp").touch()
    (inside / "link.inp").symlink_to(tmp_path / "secret.inp")
    policy = ServicePolicy(provider_directory=inside, allowed_roots=(inside,))
    result = check(policy, mode="demo", files=["link.inp"])

    assert _found(result) == [("block", "/files/0")]
    assert result.inputs == ()


def test_a_file_that_a_mesh_includes_from_outside_is_not_opened(check: Any, tmp_path: Path) -> None:
    inside = tmp_path / "cases"
    inside.mkdir()
    (inside / "mesh.inp").write_text("*INCLUDE, INPUT=../secret.inp\n")
    (tmp_path / "secret.inp").write_text("*INCLUDE, INPUT=named-in-secret.inp\n")
    policy = ServicePolicy(provider_directory=inside, allowed_roots=(inside,))
    result = check(policy, mode="demo", files=["mesh.inp"])

    assert _found(result) == [("block", "/files/0")]
    assert "named-in-secret" not in result.model_dump_json()


def test_a_linked_step_of_a_checkpoint_counts_inside_the_allowed_folders_only(
    check: Any, tmp_path: Path
) -> None:
    inside = tmp_path / "cases"
    for step in (inside / "store/step_1", tmp_path / "private/step_2"):
        step.mkdir(parents=True)
        (step / "state.npz").touch()
    (inside / "checkpoints").mkdir()
    (inside / "checkpoints/step_1").symlink_to(inside / "store/step_1")
    policy = ServicePolicy(provider_directory=inside, allowed_roots=(inside,))
    result = check(policy, mode="demo", files=["checkpoints"])
    assert result.ready and [item.authored for item in result.inputs] == ["checkpoints"]

    (inside / "checkpoints/step_2").symlink_to(tmp_path / "private/step_2")
    result = check(policy, mode="demo", files=["checkpoints"])
    assert _found(result) == [("block", "/files/0")]
    assert result.inputs == () and "state.npz" not in result.model_dump_json()


def test_a_file_that_a_mesh_includes_is_an_input_whatever_its_name(
    check: Any, tmp_path: Path
) -> None:
    (tmp_path / "mesh.inp").write_text("*INCLUDE, INPUT=nodes.inc\n")
    (tmp_path / "nodes.inc").write_text("*INCLUDE, INPUT=part.inc\n")
    (tmp_path / "part.inc").touch()
    policy = ServicePolicy(provider_directory=tmp_path, allowed_roots=(tmp_path,))
    result = check(policy, mode="demo", files=["mesh.inp"])
    assert result.ready
    assert [item.authored for item in result.inputs] == ["mesh.inp", "nodes.inc", "part.inc"]


@pytest.fixture
def places(tmp_path: Path) -> Path:
    """A start folder with a mesh, and a folder with a case that has none beside it."""
    root = tmp_path.resolve()
    for name in ("start/examples/demo", "cases/study"):
        (root / name).mkdir(parents=True)
    (root / "start/mesh.inp").write_text("*NODE\n")
    return root


@pytest.fixture
def remarks(registry_for: Any, places: Path) -> Any:
    """Check a case that names a mesh, and return the check and its start-folder findings."""
    registry = registry_for(("mockapp", "service_provider_targets:mesh_registration"))
    policy = ServicePolicy(provider_directory=places / "start", allowed_roots=(places,))

    def run(path: str, mesh: str = "mesh.inp", mode: str = "demo") -> tuple[CaseCheck, list[Any]]:
        service = CaseCheckService(registry, policy=policy, studies=STUDIES)
        content = json.dumps({"mode": mode, "mesh": {"file": mesh}}).encode()
        source = DocumentSource(format=SourceFormat.JSON, path=path)
        result = service.check("mockapp", content, source)
        found = [item for item in result.findings if item.code == "input_from_start_folder"]
        return result, found

    yield run
    registry.close()


def test_an_input_from_the_start_folder_is_a_warning_that_names_both_places(
    remarks: Any, places: Path
) -> None:
    result, (finding,) = remarks(str(places / "cases/study/case.json"))

    assert result.ready
    assert (finding.level, finding.pointer) == (FindingLevel.WARN, "/mesh/file")
    assert str(places / "start/mesh.inp") in finding.message
    assert str(places / "cases/study/mesh.inp") in finding.message
    assert [item.resolved for item in result.inputs] == [str(places / "start/mesh.inp")]


def test_an_input_beside_the_case_needs_no_remark(remarks: Any, places: Path) -> None:
    (places / "cases/study/mesh.inp").write_text("*NODE\n")
    result, found = remarks(str(places / "cases/study/case.json"))
    assert result.ready and found == []


def test_a_missing_input_is_only_called_missing(remarks: Any, places: Path) -> None:
    result, found = remarks(str(places / "cases/study/case.json"), "gone.inp")
    assert not result.ready and found == []
    assert "input_missing" in [item.code for item in result.findings]


def test_an_absolute_name_needs_no_remark(remarks: Any, places: Path) -> None:
    source, mesh = places / "cases/study/case.json", places / "start/mesh.inp"
    result, found = remarks(str(source), str(mesh))
    assert result.ready and found == []


def test_a_case_in_the_start_folder_needs_no_remark(remarks: Any, places: Path) -> None:
    for source in (str(places / "start/case.json"), "case.json"):
        result, found = remarks(source)
        assert result.ready and found == [], source


def test_a_case_that_is_not_saved_needs_no_remark(check: Any, places: Path) -> None:
    policy = ServicePolicy(provider_directory=places / "start", allowed_roots=(places,))
    result = check(policy, mode="demo", files=["mesh.inp"])
    assert result.ready and result.findings == ()


def test_a_demo_of_the_checkout_may_name_files_from_its_top(remarks: Any, places: Path) -> None:
    demo = str(places / "start/examples/demo/case.json")
    # Without ``apps`` the start folder is no checkout, and a folder of examples is like any other.
    assert len(remarks(demo)[1]) == 1
    (places / "start/apps").mkdir()
    result, found = remarks(demo)
    assert result.ready and found == []
    assert remarks("examples/demo/case.json")[1] == []

    # Only the demonstration cases are left out, not every case in or beside the checkout.
    (places / "start/work").mkdir()
    for source in ("start/work/case.json", "cases/study/case.json"):
        assert len(remarks(str(places / source))[1]) == 1, source


def test_the_files_of_a_mesh_from_the_start_folder_get_no_remark_of_their_own(
    remarks: Any, places: Path
) -> None:
    (places / "start/mesh.inp").write_text("*INCLUDE, INPUT=nodes.inc\n")
    (places / "start/nodes.inc").touch()
    result, found = remarks(str(places / "cases/study/case.json"))
    assert [item.authored for item in result.inputs] == ["mesh.inp", "nodes.inc"]
    assert len(found) == 1 and "mesh.inp" in found[0].message

    # A file that a mesh beside the case names is not taken from the start folder.
    (places / "cases/study/mesh.inp").write_text("*INCLUDE, INPUT=nodes.inc\n")
    result, found = remarks(str(places / "cases/study/case.json"))
    assert not result.ready and found == []


def test_a_warning_about_a_field_does_not_hide_an_error_about_it(
    remarks: Any, places: Path
) -> None:
    result, found = remarks(str(places / "cases/study/case.json"), mode="refused")
    assert len(found) == 1 and not result.ready
    assert ("block", "/mesh/file") in _found(result)


def _check_with(registry: Any, options: RunOptions | None) -> CaseCheck:
    service = CaseCheckService(registry, studies=STUDIES)
    source = DocumentSource(format=SourceFormat.JSON)
    return service.check("mockapp", b'{"mode": "demo"}', source, options)


def test_run_options_are_judged_as_a_start_judges_them(registry_for: Any) -> None:
    registry = registry_for(("mockapp", "service_provider_targets:mock_run_options_registration"))
    try:
        assert _check_with(registry, None).ready
        assert _check_with(registry, RunOptions(backend="cpu")).ready
        refused = _check_with(registry, RunOptions(backend="metal"))
    finally:
        registry.close()

    assert refused.valid and not refused.ready
    (finding,) = refused.findings
    assert (finding.scope, finding.pointer) == ("run_options", "/backend")
    assert finding.message == "Metal exists on macOS only."


def test_an_app_without_run_options_blocks_a_check_with_them(registry_for: Any) -> None:
    registry = registry_for(("mockapp", "service_provider_targets:checked_registration"))
    try:
        result = _check_with(registry, RunOptions(processes=1))
    finally:
        registry.close()

    assert not result.ready
    assert [(item.code, item.scope) for item in result.findings] == [
        ("run_options_unsupported", "run_options")
    ]


def test_the_check_route_takes_the_options_of_a_start(registry_for: Any) -> None:
    registry = registry_for(("mockapp", "service_provider_targets:mock_run_options_registration"))
    app = create_app("check-token", provider_registry=registry)
    body = {"content": '{"mode": "demo"}', "source": {"format": "json", "path": "case.json"}}

    def ask(**extra: Any) -> Any:
        url = "/api/apps/mockapp/documents/check"
        return client.post(url, headers={AUTH_HEADER: "check-token"}, json={**body, **extra})

    with TestClient(app) as client:
        plain, chosen = ask(), ask(options={"backend": "metal"})
        malformed, unknown = ask(options={"processes": 0}), ask(option={})
    registry.close()

    assert plain.status_code == 200 and plain.json()["ready"]
    assert chosen.status_code == 200 and not chosen.json()["ready"]
    assert chosen.json()["findings"][0]["scope"] == "run_options"
    assert malformed.status_code == 422
    assert malformed.json()["code"] == "run_options_invalid"
    assert malformed.json()["details"]["request_pointer"] == "/options/processes"
    assert unknown.status_code == 422 and "detail" in unknown.json()


def test_the_check_route_without_allowed_folders_takes_no_absolute_path(
    registry_for: Any, tmp_path: Path
) -> None:
    source = {"format": "json", "path": str(tmp_path / "case.json")}
    codes = []
    for policy in (ServicePolicy(), ServicePolicy(allowed_roots=(tmp_path,))):
        registry = registry_for(("mockapp", "service_provider_targets:checked_registration"))
        app = create_app("check-token", provider_registry=registry, service_policy=policy)
        with TestClient(app, headers={AUTH_HEADER: "check-token"}) as client:
            answer = client.post(
                "/api/apps/mockapp/documents/check",
                json={"content": '{"mode": "demo"}', "source": source},
            )
        registry.close()
        codes.append((answer.status_code, answer.json().get("code", "")))
    assert codes == [(422, "path_outside_allowed_root"), (200, "")]


def test_a_provider_failure_is_not_a_finding(check: Any) -> None:
    with pytest.raises(ServiceBoundaryError) as raised:
        check(mode="exploding")
    assert raised.value.status_code == 503
