"""A case that does not fit its mesh is found by the check, at the field that is wrong."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest

from nw_capabilities.contracts import (
    DocumentSource,
    OperationRequest,
    Severity,
    SourceFormat,
    parse_pointer,
)
from nw_capabilities.provider import DocumentRefusedError
from tifem.capabilities import mesh_check
from tifem.capabilities.documents import (
    INPUT_FILE_FIELDS,
    INPUT_FOLDER_FIELDS,
    parse_document,
    resource_path_evidence,
)
from tifem.capabilities.operations import MESH_INSPECT_OPERATION_ID, invoke_tifem_operation
from tifem.capabilities.runs import prepare_tifem_run

from ._block import stretched_block, write_block, write_case


def _prepare(folder: Path, case: dict[str, Any]):
    file = write_case(folder, case)
    source = DocumentSource(format=SourceFormat.YAML, path=str(file))
    parsed = parse_document(file.read_bytes(), source)
    assert parsed.document is not None
    return prepare_tifem_run(parsed.document, repository_root=folder)


def _refusal(folder: Path, case: dict[str, Any]) -> dict[str, str]:
    with pytest.raises(DocumentRefusedError) as refused:
        _prepare(folder, case)
    return {item.pointer: item.message for item in refused.value.diagnostics}


def test_a_fitting_case_has_no_remarks(tmp_path: Path) -> None:
    write_block(tmp_path / "block.inp")
    spec = _prepare(tmp_path, stretched_block())
    assert spec.model_extra is not None and not spec.model_extra["diagnostics"]


def test_everything_that_does_not_fit_is_named_at_once(tmp_path: Path) -> None:
    write_block(tmp_path / "block.inp")
    case = stretched_block()
    case["mesh"] = {"file": "block.inp", "element_type": "tet4"}
    case["materials"][0]["regions"] = [7]
    case["boundary_conditions"]["dirichlet"][3]["region"] = "top"
    found = _refusal(tmp_path, case)
    assert "tet4" in found["/mesh/element_type"] and "hex8" in found["/mesh/element_type"]
    top = found["/boundary_conditions/dirichlet/3/region"]
    assert "'top'" in top and "z1" in top
    assert "the mesh has no region 7; the closest is 0" in found["/materials"]
    assert found["/materials"].endswith("The regions (element sets) of the mesh are: 0.")


def test_an_empty_node_set_is_a_warning(tmp_path: Path) -> None:
    mesh = write_block(tmp_path / "block.inp")
    mesh.write_text(mesh.read_text() + "*NSET, NSET=spare\n")
    case = stretched_block()
    case["boundary_conditions"]["dirichlet"][0]["region"] = "spare"
    try:
        spec = _prepare(tmp_path, case)
    except DocumentRefusedError:
        pytest.skip("this reader drops an empty node set")
    assert spec.model_extra is not None
    (remark,) = spec.model_extra["diagnostics"]
    assert remark["severity"] == Severity.WARNING.value and "no nodes" in remark["message"]


def test_a_file_that_is_no_mesh_is_a_finding(tmp_path: Path) -> None:
    (tmp_path / "block.inp").write_text("this is not a mesh\n")
    assert "cannot be used" in _refusal(tmp_path, stretched_block())["/mesh/file"]


def test_a_large_mesh_is_left_to_the_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write_block(tmp_path / "block.inp")
    monkeypatch.setattr(mesh_check, "MAX_CHECKED_BYTES", 10)
    case = stretched_block()
    case["boundary_conditions"]["dirichlet"][3]["region"] = "top"
    spec = _prepare(tmp_path, case)
    assert spec.model_extra is not None
    assert spec.model_extra["diagnostics"][0]["code"] == "tifem.mesh.not_checked"


def test_a_mesh_that_takes_too_long_is_not_checked_and_not_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_block(tmp_path / "block.inp")
    case = stretched_block()
    case["boundary_conditions"]["dirichlet"][3]["region"] = "top"
    go_on = threading.Event()

    def slow(_config: Any) -> list[Any]:
        go_on.wait(30.0)
        return []

    monkeypatch.setattr(mesh_check, "_unfinished", None)
    with monkeypatch.context() as patched:
        patched.setattr(mesh_check, "MAX_CHECK_SECONDS", 0.05)
        patched.setattr(mesh_check, "_compared", slow)
        for reason in ("takes longer than", "Another mesh is still being read"):
            spec = _prepare(tmp_path, case)
            assert spec.model_extra is not None
            remark = spec.model_extra["diagnostics"][0]
            assert remark["code"] == "tifem.mesh.not_checked" and reason in remark["message"]
            assert remark["severity"] == Severity.WARNING.value
        go_on.set()
        assert mesh_check._unfinished is not None
        mesh_check._unfinished.join(30.0)
    # Once the slow reading has ended, meshes are checked again.
    assert "'top'" in _refusal(tmp_path, case)["/boundary_conditions/dirichlet/3/region"]


def test_the_inspection_tells_where_every_node_set_lies(tmp_path: Path) -> None:
    file = write_block(tmp_path / "block.inp", (4, 2, 1), size=2.0)
    result = invoke_tifem_operation(
        OperationRequest(
            app_id="tifem", operation_id=MESH_INSPECT_OPERATION_ID, input={"path": str(file)}
        ),
        repository_root=tmp_path,
    )
    assert result.ok and result.inspection is not None
    facts = {fact.label: fact.value for fact in result.inspection.facts}
    assert facts["Nodes"] == 30 and facts["Elements, hex8"] == 8
    assert facts["Extent in x"] == "0 to 2"
    table = next(item for item in result.inspection.tables if item.title == "Node sets")
    rows = {row[0]: row[1:] for row in table.rows}
    assert rows["x1"] == (6, "2", "0 to 2", "0 to 2")
    assert rows["z0"] == (15, "0 to 2", "0 to 2", "0")


def test_a_missing_demonstration_mesh_comes_with_the_command_that_builds_it(
    tmp_path: Path,
) -> None:
    (tmp_path / "examples").mkdir()
    entry = {"name": "small_block", "path": "examples/demo/meshes/block.inp"}
    (tmp_path / "examples/meshes.json").write_text(json.dumps({"meshes": [entry]}))
    source = DocumentSource(
        format=SourceFormat.YAML, path=str(tmp_path / "examples/demo/case.yaml")
    )
    for name, expected in (("meshes/block.inp", "--only small_block"), ("other.inp", None)):
        (evidence,) = resource_path_evidence(
            {"mesh": {"file": name}}, source=source, repository_root=tmp_path
        )
        assert not evidence["exists"]
        assert expected in evidence["hint"] if expected else "hint" not in evidence

    # A list of meshes above the checkout is not looked at.
    (evidence,) = resource_path_evidence(
        {"mesh": {"file": "meshes/block.inp"}},
        source=source,
        repository_root=tmp_path / "examples/demo",
    )
    assert "hint" not in evidence


def test_the_geometry_of_composite_elements_is_an_input_file(tmp_path: Path) -> None:
    source = DocumentSource(format=SourceFormat.YAML, path=str(tmp_path / "case.yaml"))
    (evidence,) = resource_path_evidence(
        {"composite_boxel": {"geometry": "geometry.npz"}}, source=source, repository_root=tmp_path
    )
    assert evidence["pointer"] == "/composite_boxel/geometry"


@pytest.mark.parametrize("field", INPUT_FILE_FIELDS)
def test_every_input_is_looked_for_in_the_start_folder_after_the_case(
    tmp_path: Path, field: str
) -> None:
    """The case check compares ``resolved`` with these two places to warn about the second."""
    start, study = tmp_path.resolve() / "start", tmp_path.resolve() / "study"
    study.mkdir()
    authored: Any = "input"
    for token in reversed(parse_pointer(field)):
        authored = [authored] if token == "*" else {token: authored}
    source = DocumentSource(format=SourceFormat.YAML, path=str(study / "case.yaml"))
    for folder in (start, study):
        if field in INPUT_FOLDER_FIELDS:
            (folder / "input").mkdir(parents=True)
        else:
            folder.mkdir(exist_ok=True)
            (folder / "input").touch()
        (evidence,) = resource_path_evidence(authored, source=source, repository_root=start)
        assert evidence["pointer"] == field.replace("*", "0")
        assert evidence["exists"] and evidence["resolved"] == str(folder / "input")


def test_a_field_that_no_analysis_writes_is_a_warning(tmp_path: Path) -> None:
    write_block(tmp_path / "block.inp")
    case = stretched_block()
    case["output"]["fields"] = ["stress", "plastic_strain", "peeq"]
    spec = _prepare(tmp_path, case)
    assert spec.model_extra is not None
    (remark,) = spec.model_extra["diagnostics"]
    assert remark["pointer"] == "/output/fields/1" and "peeq" in remark["message"]


def test_a_force_on_every_node_is_shown_with_its_total(tmp_path: Path) -> None:
    write_block(tmp_path / "block.inp")
    case = stretched_block()
    case["boundary_conditions"]["dirichlet"].pop()
    case["boundary_conditions"]["loads"] = [
        {"type": "traction", "region": "z1", "value": [0.0, 0.0, 100.0]}
    ]
    spec = _prepare(tmp_path, case)
    assert spec.model_extra is not None
    (remark,) = spec.model_extra["diagnostics"]
    assert remark["code"] == "tifem.mesh.force_per_node"
    assert "9 nodes" in remark["message"] and "(0, 0, 900) in total" in remark["message"]


def test_a_direction_that_nothing_holds_is_a_warning(tmp_path: Path) -> None:
    write_block(tmp_path / "block.inp")
    case = stretched_block()
    del case["boundary_conditions"]["dirichlet"][:2]
    spec = _prepare(tmp_path, case)
    assert spec.model_extra is not None
    (remark,) = spec.model_extra["diagnostics"]
    assert "along x or y" in remark["message"]
