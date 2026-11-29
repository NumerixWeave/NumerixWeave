"""Operations answer domain questions as structured facts, not rendered output."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from nw_capabilities.contracts import (
    KNOWN_PREVIEW_KINDS,
    KNOWN_RESOURCE_KINDS,
    Diagnostic,
    DiagnosticSource,
    ErrorCode,
    ErrorEnvelope,
    OperationRequest,
    OperationResult,
    OperationSafety,
    OperationSpec,
    PreviewKind,
    ResourceColumn,
    ResourceFact,
    ResourceHandle,
    ResourceInspection,
    ResourceKind,
    ResourcePreview,
    ResourceReference,
    ResourceTable,
    SemanticVersion,
    Severity,
    is_known_preview_kind,
    is_known_resource_kind,
)

V1 = SemanticVersion(major=1, minor=0, patch=0)
HANDLE = ResourceHandle(handle="mesh:beam.msh", kind=ResourceKind.MESH, label="beam.msh")


def test_an_operation_declares_whether_it_changes_anything() -> None:
    read = OperationSpec(id="mesh.inspect", title="Inspect a mesh")
    assert read.safety is OperationSafety.READ_ONLY
    write = OperationSpec(
        id="case.export", title="Export", safety=OperationSafety.MUTATES_WORKSPACE
    )
    assert write.safety is OperationSafety.MUTATES_WORKSPACE


def test_an_unavailable_operation_states_a_reason() -> None:
    with pytest.raises(ValidationError, match="needs a reason"):
        OperationSpec(id="case.export", title="Export", available=False)
    OperationSpec(
        id="case.export",
        title="Export",
        available=False,
        unavailable_reason="the archive extra is not installed",
    )


def test_operation_ids_are_namespaced_like_capability_ids() -> None:
    with pytest.raises(ValidationError, match="namespaced"):
        OperationSpec(id="inspect", title="Inspect")
    with pytest.raises(ValidationError, match="namespaced"):
        OperationRequest(operation_id="inspect", app_id="mockapp")


def test_facts_carry_units_and_stay_scalar() -> None:
    fact = ResourceFact(label="Minimum edge length", value=0.75, unit="mm", pointer="/mesh/path")
    assert fact.unit == "mm"
    for scalar in (1, 1.5, "hex8", True, None):
        ResourceFact(label="x", value=scalar)
    with pytest.raises(ValidationError, match="JSON scalar"):
        ResourceFact(label="Bounds", value={"min": [0, 0, 0]})
    with pytest.raises(ValidationError, match="JSON scalar"):
        ResourceFact(label="Counts", value=[1, 2, 3])


def test_a_fact_pointer_is_a_json_pointer() -> None:
    with pytest.raises(ValidationError):
        ResourceFact(label="Units", value="mm", pointer="mesh.units")


def test_table_rows_line_up_with_their_columns() -> None:
    columns = (
        ResourceColumn(key="type", label="Type"),
        ResourceColumn(key="count", label="Count"),
        ResourceColumn(key="volume", label="Volume", unit="mm^3"),
    )
    table = ResourceTable(title="Element types", columns=columns, rows=(("hex8", 10240, 1.0),))
    assert table.columns[2].unit == "mm^3"
    with pytest.raises(ValidationError, match="2 cells for 3 columns"):
        ResourceTable(title="Element types", columns=columns, rows=(("hex8", 10240),))
    with pytest.raises(ValidationError, match="no columns"):
        ResourceTable(title="Empty", columns=())


def test_a_reference_points_somewhere() -> None:
    with pytest.raises(ValidationError, match="points at nothing"):
        ResourceReference(title="Nowhere")
    ResourceReference(title="Document field", pointer="/mesh/path")
    ResourceReference(title="Another resource", handle=HANDLE)


def test_a_preview_is_a_handle_not_inline_bytes() -> None:
    preview = ResourcePreview(
        kind=PreviewKind.THUMBNAIL,
        handle=ResourceHandle(handle="preview:beam#thumb", media_type="image/png"),
    )
    assert preview.handle.media_type == "image/png"
    assert "data" not in preview.model_dump()


def test_an_inspection_gathers_facts_tables_and_references() -> None:
    inspection = ResourceInspection(
        resource=HANDLE,
        facts=(ResourceFact(label="Nodes", value=12480),),
        tables=(
            ResourceTable(
                title="Element types",
                columns=(ResourceColumn(key="type", label="Type"),),
                rows=(("hex8",),),
            ),
        ),
        references=(ResourceReference(title="From", pointer="/mesh/path"),),
        diagnostics=(
            Diagnostic(
                code="unused_group",
                severity=Severity.INFO,
                message="physical group 'top' is not referenced by the case",
                source=DiagnosticSource.PROVIDER,
            ),
        ),
    )
    fact = inspection.fact("Nodes")
    assert fact is not None and fact.value == 12480
    assert inspection.fact("Missing") is None


def test_a_failed_operation_must_say_why() -> None:
    with pytest.raises(ValidationError, match="must carry an error envelope"):
        OperationResult(operation_id="mesh.inspect", ok=False)
    OperationResult(
        operation_id="mesh.inspect",
        ok=False,
        error=ErrorEnvelope(
            code=ErrorCode.CAPABILITY_UNAVAILABLE,
            message="meshio is not installed",
            producer_version=V1,
        ),
    )
    OperationResult(
        operation_id="mesh.inspect",
        ok=False,
        diagnostics=(
            Diagnostic(
                code="unreadable",
                severity=Severity.ERROR,
                message="the mesh file could not be read",
                source=DiagnosticSource.PROVIDER,
            ),
        ),
    )


def test_a_resource_kind_this_version_has_no_word_for_still_validates() -> None:
    """Producer-extensible, like run-event kinds: a newer provider inspecting a
    ``point_cloud`` must not fail validation on an older client."""
    handle = ResourceHandle(handle="pc:beam.ply", kind="point_cloud", label="beam.ply")
    assert handle.kind == "point_cloud"
    assert not handle.is_known_kind
    # It survives the wire intact, so a client can show it as a labelled handle.
    assert ResourceHandle.model_validate(handle.model_dump(mode="json")) == handle


def test_known_resource_kinds_are_the_ones_the_contract_names() -> None:
    assert {"file", "mesh", "voxel_grid", "dataset", "document", "other"} == KNOWN_RESOURCE_KINDS
    assert is_known_resource_kind(ResourceKind.MESH)
    assert not is_known_resource_kind("histogram")
    assert ResourceHandle(handle="h", kind=ResourceKind.MESH).is_known_kind


def test_an_unknown_preview_kind_still_validates() -> None:
    preview = ResourcePreview(
        kind="cross_section",
        handle=ResourceHandle(handle="preview:beam#slice", media_type="image/png"),
    )
    assert not preview.is_known_kind
    assert is_known_preview_kind(PreviewKind.THUMBNAIL)
    assert {"summary", "thumbnail", "sample"} == KNOWN_PREVIEW_KINDS


def test_a_kind_must_still_say_something() -> None:
    with pytest.raises(ValidationError):
        ResourceHandle(handle="h", kind="  ")
    with pytest.raises(ValidationError):
        ResourcePreview(kind="", handle=ResourceHandle(handle="h"))


def test_operation_safety_stays_closed() -> None:
    """Unlike the kinds: a client must handle every safety value exhaustively,
    so a new one is a major, not a compatible minor."""
    assert {member.value for member in OperationSafety} == {"read_only", "mutates_workspace"}
    with pytest.raises(ValidationError):
        OperationSpec(id="case.export", title="Export", safety="probably_fine")
