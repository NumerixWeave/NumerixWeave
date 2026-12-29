"""TiPF authoring profile, templates, and operations exposed by the capability provider."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from nw_capabilities.contracts import (
    SUMMARIZE_RUN_OPERATION_ID,
    CoreCapability,
    DocumentEnvelope,
    DocumentSource,
    OperationRequest,
    SourceFormat,
    apply_patch,
    check_authoring_references,
)
from tipf.capabilities.documents import APP_ID, DOCUMENT_VERSION, SCHEMA_ID
from tipf.capabilities.operations import MICROSTRUCTURE_INSPECT_OPERATION_ID
from tipf.capabilities.provider import TipfCapabilityProvider

REPO_ROOT = Path(__file__).resolve().parents[4]
MIXED_BC = REPO_ROOT / "examples/pf/demos/05_binary_allen_cahn_mixed_bc_3d/config.yaml"


def _envelope(authored: dict) -> DocumentEnvelope:
    return DocumentEnvelope(
        app_id=APP_ID,
        schema_id=SCHEMA_ID,
        schema_version=DOCUMENT_VERSION,
        authored=authored,
        source=DocumentSource(format=SourceFormat.YAML, path=MIXED_BC.as_posix()),
    )


def _guided_fields(provider: TipfCapabilityProvider):
    guided = provider.authoring_profile().views[0]
    return {
        field.pointer: field
        for page in guided.pages
        for block in page.blocks
        for field in block.fields
    }


def test_profile_uses_seven_generic_pages_and_complete_schema_fallback() -> None:
    provider = TipfCapabilityProvider()
    profile = provider.authoring_profile()
    assert [page.id for page in profile.views[0].pages] == [
        "tipf-grid-domain",
        "tipf-model",
        "tipf-materials-species",
        "tipf-boundary-conditions",
        "tipf-initial-state",
        "tipf-time-solver",
        "tipf-output",
    ]
    assert profile.views[1].id == "tipf-complete"
    complete = {
        field.pointer
        for page in profile.views[1].pages
        for block in page.blocks
        for field in block.fields
    }
    assert {
        "/grid",
        "/physics",
        "/materials",
        "/bc",
        "/time",
        "/solver",
        "/output",
    } <= complete
    assert "/microstructure" not in complete
    assert "/debug" not in complete

    fields = _guided_fields(provider)
    assert fields["/bc/fields"].widget.id == "face-policy@1"
    assert fields["/materials/interactions"].widget.id == "key-value-table@1"
    assert fields["/materials/phase_species"].widget.id == "key-value-table@1"
    assert fields["/physics/initial_condition"].catalog_id == "tipf.initial-conditions"
    assert fields["/physics/temperature"].visible_when is not None
    assert not any(pointer.startswith("/microstructure") for pointer in fields)
    serialized = profile.model_dump_json()
    assert "node-set" not in serialized.lower()
    assert "loading" not in serialized.lower()


def test_profile_references_only_provider_catalogs_operations_and_optional_widgets() -> None:
    provider = TipfCapabilityProvider()
    manifest = provider.manifest()
    violations = check_authoring_references(
        provider.authoring_profile(),
        schema_ids=set(manifest.schema_ids),
        catalog_ids={catalog.id for catalog in provider.catalogs()},
        operation_ids={operation.id for operation in provider.operations()},
        capability_ids=set(manifest.capability_ids),
    )
    assert not [violation for violation in violations if violation.kind != "widget"]
    assert not [violation for violation in violations if violation.fatal]


def test_binary_mixed_bc_document_is_fully_described_by_guided_controls() -> None:
    provider = TipfCapabilityProvider()
    authored = yaml.safe_load(MIXED_BC.read_text(encoding="utf-8"))
    evaluation = provider.evaluate(_envelope(authored))
    assert evaluation.valid
    assert evaluation.model_extra["runnable"] is True
    requirements = evaluation.model_extra["model_requirements"]
    assert requirements["model"] == "binary_allen_cahn"
    assert requirements["n_phases"] == 1
    assert requirements["n_species"] == 0
    assert requirements["boundary_fields"] == (
        {
            "name": "phis",
            "components": 1,
            "component_source": 1,
            "simplex": False,
            "unit_interval": True,
            "allowed_kinds": ("periodic", "neumann", "dirichlet"),
        },
    )
    phis = next(state for state in evaluation.ui_state if state.pointer == "/bc/fields/phis")
    assert phis.model_extra["components"] == 1
    assert phis.model_extra["active_faces"] == (
        "x_min",
        "x_max",
        "y_min",
        "y_max",
        "z_min",
        "z_max",
    )


def test_model_switch_updates_arity_boundary_metadata_and_reviewable_fixes() -> None:
    provider = TipfCapabilityProvider()
    authored = yaml.safe_load(MIXED_BC.read_text(encoding="utf-8"))
    authored["physics"]["model"] = "multiphase_kks"
    evaluation = provider.evaluate(_envelope(authored))
    assert not evaluation.valid
    requirements = evaluation.model_extra["model_requirements"]
    assert (requirements["n_phases"], requirements["n_species"]) == (3, 1)
    assert [(field["name"], field["components"]) for field in requirements["boundary_fields"]] == [
        ("phis", 3),
        ("c", 1),
    ]
    assert {diagnostic.pointer for diagnostic in evaluation.diagnostics} >= {"/materials/n_phases"}
    titles = {fix.title for fix in evaluation.suggested_fixes}
    assert "Set the model-required phase count to 3" in titles
    assert "Set the model-required species count to 1" in titles
    assert "Add model-required periodic boundary fields" in titles
    phase_fix = next(fix for fix in evaluation.suggested_fixes if "phase count" in fix.title)
    assert phase_fix.safe is False
    patched = apply_patch(authored, phase_fix.patch)
    assert patched["materials"]["n_phases"] == 3


def test_face_and_indexed_widget_metadata_is_data_driven() -> None:
    provider = TipfCapabilityProvider()
    fields = _guided_fields(provider)
    face = fields["/bc/fields"].widget.model_extra
    assert face["modelPointer"] == "/physics/model"
    assert face["modelCatalogId"] == "tipf.models"
    assert face["faceCatalogsByDimension"] == {
        "2": "tipf.faces.2d",
        "3": "tipf.faces.3d",
    }
    assert face["preserveUnknownFields"] is True
    assert face["preserveInactiveFaces"] is True

    interactions = fields["/materials/interactions"].widget.model_extra
    species = fields["/materials/phase_species"].widget.model_extra
    assert interactions["combination"] == "unordered-distinct-pairs"
    assert interactions["axes"][0]["countPointer"] == "/materials/n_phases"
    assert species["combination"] == "cartesian-product"
    assert [axis["countPointer"] for axis in species["axes"]] == [
        "/materials/n_phases",
        "/materials/n_species",
    ]
    assert interactions["preserveUnknownKeys"] is True
    assert species["preserveUnknownKeys"] is True


def test_demo_template_discovery_preserves_scaffold_run_gate() -> None:
    provider = TipfCapabilityProvider()
    templates = provider.templates()
    source_files = sorted(
        path.relative_to(REPO_ROOT).as_posix()
        for path in (REPO_ROOT / "examples/pf/demos").glob("*/config*.yaml")
        if str(yaml.safe_load(path.read_text(encoding="utf-8")).get("version")) == "2.0"
    )
    assert sorted(item.model_extra["source_path"] for item in templates) == source_files
    assert len(templates) == 8
    assert sum(item.runnable for item in templates) == 7
    scaffold = next(item for item in templates if item.model_extra["scaffold"] is True)
    assert scaffold.validation_status == "scaffolded"
    assert scaffold.runnable is False
    assert scaffold.diagnostics
    assert "physics_complete" in scaffold.diagnostics[0]

    workflow = provider.workflows()[0]
    assert workflow.seed is not None
    assert len(workflow.steps) == 7
    assert all(step.view_id == "tipf-guided" for step in workflow.steps)


def test_template_discovery_falls_back_to_packaged_demos_outside_a_checkout(
    tmp_path: Path,
) -> None:
    provider = TipfCapabilityProvider(repository_root=tmp_path)
    templates = provider.templates()
    workflows = provider.workflows()
    assert templates
    assert workflows
    assert all(
        not Path(str(item.model_extra["source_file"])).is_relative_to(tmp_path)
        for item in templates
    )
    assert all(
        str(item.model_extra["source_path"]).startswith("examples/pf/demos/") for item in templates
    )


def test_microstructure_inspection_uses_opaque_resources(tmp_path: Path) -> None:
    provider = TipfCapabilityProvider(repository_root=tmp_path)
    source = tmp_path / "source.npz"
    np.savez_compressed(source, schema_version=np.array(1), phis=np.zeros((2, 3, 1)))
    inspected = provider.invoke_operation(
        OperationRequest(
            operation_id=MICROSTRUCTURE_INSPECT_OPERATION_ID,
            app_id=APP_ID,
            input={"path": source.name},
        )
    )
    assert inspected.ok
    assert inspected.inspection is not None
    assert inspected.inspection.resource.kind == "voxel_grid"
    assert inspected.inspection.resource.handle.startswith("resource:tipf-voxel-")
    assert inspected.inspection.fact("Schema version").value == 1
    assert inspected.inspection.tables[0].rows == (
        ("phis", "2x3x1", "float64"),
        ("schema_version", "scalar", "int64"),
    )

    escaped = provider.invoke_operation(
        OperationRequest(
            operation_id=MICROSTRUCTURE_INSPECT_OPERATION_ID,
            app_id=APP_ID,
            input={"path": "../outside.npz"},
        )
    )
    assert not escaped.ok
    assert escaped.error.code == "tipf.resource.outside_root"


def test_declared_operation_schemas_and_manifest_capabilities_are_closed() -> None:
    provider = TipfCapabilityProvider()
    manifest = provider.manifest()
    operations = provider.operations()
    schema_ids = {bundle.schema_id for bundle in provider.schemas()}
    assert {operation.id for operation in operations} == {
        MICROSTRUCTURE_INSPECT_OPERATION_ID,
        SUMMARIZE_RUN_OPERATION_ID,
    }
    assert all(operation.input_schema.schema_id in schema_ids for operation in operations)
    assert all(operation.output_schema.schema_id in schema_ids for operation in operations)
    assert {
        "template.list",
        "operation.invoke",
        "resource.microstructure.inspect",
    } <= set(manifest.capability_ids)
    assert "microstructure.random_spheres.generate" not in manifest.capability_ids
    execute = next(item for item in manifest.capabilities if item.id == CoreCapability.RUN_EXECUTE)
    assert execute.available is True
    assert execute.unavailable_reason == ""


@pytest.mark.parametrize("operation_id", ["resource.mesh.inspect", "run.execute"])
def test_unknown_or_foreign_operation_ids_fail_closed(operation_id: str) -> None:
    result = TipfCapabilityProvider().invoke_operation(
        OperationRequest(operation_id=operation_id, app_id=APP_ID, input={})
    )
    assert not result.ok
    assert result.error.code == "capability_unavailable"
