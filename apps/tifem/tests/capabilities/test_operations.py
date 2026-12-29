"""TiFEM mesh-inspection and flowtrace capability operations."""

from __future__ import annotations

from pathlib import Path

import pytest

from nw_capabilities.contracts import (
    SUMMARIZE_RUN_OPERATION_ID,
    ErrorCode,
    OperationRequest,
    OperationSafety,
    ResourceInspection,
    Severity,
)
from tifem.capabilities.operations import (
    FLOWTRACE_PREVIEW_OPERATION_ID,
    MESH_INSPECT_OPERATION_ID,
    invoke_tifem_operation,
    operation_schema_bundles,
    operation_specs,
)
from tifem.capabilities.provider import TifemCapabilityProvider
from tifem.capabilities.resources import project_mesh_facts
from tifem.capabilities.support.mesh import MeshFacts

_REPOSITORY_ROOT = Path(__file__).parents[4]


def _request(operation_id: str, value: object) -> OperationRequest:
    return OperationRequest(operation_id=operation_id, app_id="tifem", input=value)


def test_provider_exposes_operation_specs_and_their_schema_bundles() -> None:
    provider = TifemCapabilityProvider(repository_root=_REPOSITORY_ROOT)
    operation_ids = {item.id for item in provider.operations()}
    schema_ids = {item.schema_id for item in provider.schemas()}

    assert operation_ids == {
        MESH_INSPECT_OPERATION_ID,
        SUMMARIZE_RUN_OPERATION_ID,
        FLOWTRACE_PREVIEW_OPERATION_ID,
        "case.generate.block",
    }
    assert all(spec.input_schema.schema_id in schema_ids for spec in provider.operations())
    assert all(spec.output_schema.schema_id in schema_ids for spec in provider.operations())


def test_operation_descriptors_are_read_only_schema_backed_and_own_file_filters() -> None:
    specs = {item.id: item for item in operation_specs()}

    mesh = specs[MESH_INSPECT_OPERATION_ID]
    assert mesh.safety is OperationSafety.READ_ONLY
    assert mesh.input_schema is not None
    assert mesh.output_schema is not None
    assert mesh.model_extra is not None
    assert mesh.model_extra["side_effects"] is False
    assert mesh.model_extra["file_filters"] == (
        {
            "label": "Finite-element mesh",
            "extensions": (".inp", ".msh", ".vtu"),
            "media_types": ("application/vnd.abaqus", "application/vnd.gmsh", "model/vnd.vtu"),
        },
    )

    flowtrace = specs[FLOWTRACE_PREVIEW_OPERATION_ID]
    assert flowtrace.safety is OperationSafety.READ_ONLY
    assert flowtrace.input_schema is not None
    assert flowtrace.output_schema is not None
    assert flowtrace.model_extra is not None
    assert flowtrace.model_extra["side_effects"] is False
    assert flowtrace.model_extra["slow"] is True
    assert flowtrace.model_extra["timeout_seconds"] > 0

    bundle_ids = {bundle.schema_id for bundle in operation_schema_bundles()}
    assert mesh.input_schema.schema_id in bundle_ids
    assert mesh.output_schema.schema_id in bundle_ids
    assert flowtrace.input_schema.schema_id in bundle_ids
    assert flowtrace.output_schema.schema_id in bundle_ids


def test_mesh_inspection_projects_generic_facts_catalogs_references_and_warning_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mesh_path = tmp_path / "specimen.inp"
    mesh_path.write_text("placeholder", encoding="utf-8")

    def fake_probe(path: str | Path) -> MeshFacts:
        return MeshFacts(
            path=Path(path),
            element_type="hex8",
            volume_tags=[9, 2],
            node_sets=["top", "bottom"],
            warnings=["point-set provenance warning"],
        )

    monkeypatch.setattr("tifem.capabilities.support.mesh.probe", fake_probe)
    result = invoke_tifem_operation(
        _request(MESH_INSPECT_OPERATION_ID, {"path": "specimen.inp"}),
        repository_root=tmp_path,
    )

    assert result.ok is True
    assert result.inspection is not None
    inspection = ResourceInspection.model_validate(result.inspection.model_dump(mode="json"))
    assert inspection.resource.kind == "mesh"
    assert str(tmp_path) not in inspection.resource.handle
    assert inspection.fact("Element type").value == "hex8"  # type: ignore[union-attr]
    assert {reference.handle.kind for reference in inspection.references if reference.handle} == {
        "catalog"
    }
    diagnostic = inspection.diagnostics[0]
    assert diagnostic.severity is Severity.WARNING
    assert diagnostic.details["provenance"] == "tifem.capabilities.support.mesh.probe"
    assert str(tmp_path) not in str(diagnostic.model_dump(mode="json"))

    assert isinstance(result.output, dict)
    catalogs = result.output["catalogs"]
    assert {catalog["title"] for catalog in catalogs} == {"Mesh node sets", "Mesh volume tags"}
    assert all(catalog["resource_id"] == result.output["resource_id"] for catalog in catalogs)


@pytest.mark.requires_meshio
def test_mesh_inspection_wraps_the_real_probe_for_a_repository_demo(demo_meshes) -> None:
    demo_meshes("fem00_block")
    result = invoke_tifem_operation(
        _request(
            MESH_INSPECT_OPERATION_ID,
            {"path": "examples/fem/demos/00_elastic_smoke/meshes/block.inp"},
        ),
        repository_root=_REPOSITORY_ROOT,
    )

    assert result.ok is True
    assert result.inspection is not None
    assert result.inspection.fact("Element type").value == "hex8"  # type: ignore[union-attr]
    assert result.inspection.fact("Volume tag count").value > 0  # type: ignore[union-attr]
    node_sets = next(table for table in result.inspection.tables if table.title == "Node sets")
    assert "bottom" in {row[0] for row in node_sets.rows}
    assert "top" in {row[0] for row in node_sets.rows}


def test_resource_catalog_revisions_are_resource_scoped_and_large_catalogs_are_searchable(
    tmp_path: Path,
) -> None:
    path = tmp_path / "large.inp"
    facts = MeshFacts(
        path=path,
        element_type="tet4",
        volume_tags=list(range(1500)),
        node_sets=[f"set-{index:04d}" for index in range(2500)],
    )

    first = project_mesh_facts(facts, resource_id="mesh-a")
    repeated = project_mesh_facts(facts, resource_id="mesh-a")
    other = project_mesh_facts(facts, resource_id="mesh-b")

    assert [catalog.revision for catalog in first.catalogs] == [
        catalog.revision for catalog in repeated.catalogs
    ]
    assert [catalog.revision for catalog in first.catalogs] != [
        catalog.revision for catalog in other.catalogs
    ]
    node_sets = next(catalog for catalog in first.catalogs if catalog.title == "Mesh node sets")
    assert len(node_sets.entries) == 2500
    assert node_sets.model_extra is not None
    assert node_sets.model_extra["searchable"] is True
    assert node_sets.model_extra["total_entries"] == 2500
    assert node_sets.model_extra["page_size_hint"] == 100


@pytest.mark.parametrize("authored", ["../outside.inp", "nested/../../outside.inp"])
def test_mesh_inspection_rejects_relative_path_escape(
    tmp_path: Path, authored: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden_probe(path: str | Path) -> MeshFacts:
        pytest.fail(f"probe must not see escaped path {path}")

    monkeypatch.setattr("tifem.capabilities.support.mesh.probe", forbidden_probe)
    result = invoke_tifem_operation(
        _request(MESH_INSPECT_OPERATION_ID, {"path": authored}),
        repository_root=tmp_path,
    )

    assert result.ok is False
    assert result.error is not None
    assert result.error.code == "tifem.resource.outside_root"


def test_mesh_inspection_rejects_absolute_path_outside_provider_root(tmp_path: Path) -> None:
    outside = tmp_path.parent / "outside.inp"
    result = invoke_tifem_operation(
        _request(MESH_INSPECT_OPERATION_ID, {"path": str(outside)}),
        repository_root=tmp_path,
    )

    assert result.ok is False
    assert result.error is not None
    assert result.error.code == "tifem.resource.outside_root"


def test_mesh_inspection_classifies_unsupported_and_malformed_meshes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mesh_path = tmp_path / "bad.inp"
    mesh_path.write_text("placeholder", encoding="utf-8")

    monkeypatch.setattr(
        "tifem.capabilities.support.mesh.probe",
        lambda _path: (_ for _ in ()).throw(ValueError("Unsupported meshio cell type 'triangle'")),
    )
    unsupported = invoke_tifem_operation(
        _request(MESH_INSPECT_OPERATION_ID, {"path": "bad.inp"}),
        repository_root=tmp_path,
    )
    assert unsupported.ok is False
    assert unsupported.error is not None
    assert unsupported.error.code == "tifem.mesh.unsupported"

    monkeypatch.setattr(
        "tifem.capabilities.support.mesh.probe",
        lambda _path: (_ for _ in ()).throw(RuntimeError("parser exploded")),
    )
    malformed = invoke_tifem_operation(
        _request(MESH_INSPECT_OPERATION_ID, {"path": "bad.inp"}),
        repository_root=tmp_path,
    )
    assert malformed.ok is False
    assert malformed.error is not None
    assert malformed.error.code == "tifem.mesh.malformed"
    assert malformed.error.details["exception_type"] == "RuntimeError"


def test_mesh_file_extension_allowlist_is_derived_from_operation_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "mesh.obj"
    path.write_text("placeholder", encoding="utf-8")
    monkeypatch.setattr(
        "tifem.capabilities.support.mesh.probe",
        lambda _path: pytest.fail("unsupported filter reached probe"),
    )

    result = invoke_tifem_operation(
        _request(MESH_INSPECT_OPERATION_ID, {"path": "mesh.obj"}),
        repository_root=tmp_path,
    )

    assert result.ok is False
    assert result.error is not None
    assert result.error.code == "tifem.mesh.unsupported"
    assert result.error.details["allowed_extensions"] == [".inp", ".msh", ".vtu"]


def test_flowtrace_is_opt_in_and_reports_dependency_unavailability(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tifem.capabilities.support import flowtrace

    monkeypatch.setattr(flowtrace, "_AVAILABLE", False)
    specs = {item.id: item for item in operation_specs()}
    spec = specs[FLOWTRACE_PREVIEW_OPERATION_ID]
    assert spec.available is False
    assert "nw-flowtrace" in spec.unavailable_reason

    result = invoke_tifem_operation(
        _request(FLOWTRACE_PREVIEW_OPERATION_ID, {"document": {"version": "1.0"}}),
        repository_root=tmp_path,
    )
    assert result.ok is False
    assert result.error is not None
    assert result.error.code == ErrorCode.CAPABILITY_UNAVAILABLE


def test_flowtrace_timeout_is_contained_as_operation_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tifem.capabilities.support import flowtrace

    monkeypatch.setattr(flowtrace, "_AVAILABLE", True)
    monkeypatch.setattr(
        flowtrace,
        "preview",
        lambda _document: (_ for _ in ()).throw(TimeoutError("deadline exceeded")),
    )

    result = invoke_tifem_operation(
        _request(FLOWTRACE_PREVIEW_OPERATION_ID, {"document": {"version": "1.0"}}),
        repository_root=tmp_path,
    )

    assert result.ok is False
    assert result.error is not None
    assert result.error.code == "tifem.flowtrace.timeout"


def test_flowtrace_success_preserves_structured_preview(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tifem.capabilities.support import flowtrace

    monkeypatch.setattr(flowtrace, "_AVAILABLE", True)
    monkeypatch.setattr(
        flowtrace,
        "preview",
        lambda _document: {
            "mermaid_src": "flowchart LR\n  a --> b",
            "decisions": [{"choice": "explicit"}],
            "evidence": [{"node": "a", "labels": ["ast"]}],
        },
    )

    result = invoke_tifem_operation(
        _request(FLOWTRACE_PREVIEW_OPERATION_ID, {"document": {"version": "1.0"}}),
        repository_root=tmp_path,
    )

    assert result.ok is True
    assert result.output["mermaid_src"].startswith("flowchart LR")
    assert result.output["decisions"] == [{"choice": "explicit"}]
