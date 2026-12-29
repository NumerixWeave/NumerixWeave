"""TiFFT authoring surface: guided profile, catalogs kept in step with the generated schema,
templates and voxel inspection."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from nw_capabilities.contracts import (
    CoreCapability,
    DocumentEnvelope,
    DocumentSource,
    OperationRequest,
    OperationSafety,
    ResourceInspection,
    SourceFormat,
    SupportMaturity,
    check_authoring_references,
)
from nw_capabilities.field_titles import label_problems, page_labels
from tifft.capabilities.catalogs import DEMO_TITLES, _title
from tifft.capabilities.documents import (
    DOCUMENT_VERSION,
    SCHEMA_ID,
    evaluate_document,
    schema_bundle,
)
from tifft.capabilities.operations import (
    VOXEL_INSPECT_OPERATION_ID,
    invoke_tifft_operation,
    operation_schema_bundles,
    operation_specs,
)
from tifft.capabilities.provider import TifftCapabilityProvider

REPO_ROOT = Path(__file__).resolve().parents[4]
PFF_DEMO = REPO_ROOT / "examples/fft/demos/01_elastic_pff_random_spheres/config.yaml"
GENERIC_WIDGET_IDS = frozenset(
    {
        "collection-card@1",
        "field-group@1",
        "resource-inspector@1",
        "resource-picker@1",
        "tensor@1",
        "vector@1",
    }
)


def _provider(repository_root: Path = REPO_ROOT) -> TifftCapabilityProvider:
    return TifftCapabilityProvider(repository_root=repository_root)


def _request(value: object) -> OperationRequest:
    return OperationRequest(
        operation_id=VOXEL_INSPECT_OPERATION_ID,
        app_id="tifft",
        input=value,
    )


def _catalog(provider: TifftCapabilityProvider, catalog_id: str):
    return next(catalog for catalog in provider.catalogs() if catalog.id == catalog_id)


def _catalog_values(catalog_id: str) -> tuple[Any, ...]:
    return tuple(entry.value for entry in _catalog(_provider(), catalog_id).entries)


def _schema_enum(definition: str, field: str) -> tuple[str, ...]:
    return tuple(schema_bundle().root["$defs"][definition]["properties"][field]["enum"])


def _guided_fields() -> dict[str, Any]:
    guided = next(
        view for view in _provider().authoring_profile().views if view.id == "tifft-guided"
    )
    return {
        field.pointer: field
        for page in guided.pages
        for block in page.blocks
        for field in block.fields
    }


def _pff_document(**pf_model: Any) -> DocumentEnvelope:
    authored = yaml.safe_load(PFF_DEMO.read_text(encoding="utf-8"))
    material = authored["materials"][0]
    material["PF_model"] = {**copy.deepcopy(material["PF_model"]), **pf_model}
    return DocumentEnvelope(
        app_id="tifft",
        schema_id=SCHEMA_ID,
        schema_version=DOCUMENT_VERSION,
        source=DocumentSource(
            path=PFF_DEMO.relative_to(REPO_ROOT).as_posix(),
            format=SourceFormat.YAML,
        ),
        authored=authored,
    )


def _diagnostic_text(document: DocumentEnvelope) -> str:
    result = evaluate_document(document)
    assert result.valid is False
    return " ".join(diagnostic.message for diagnostic in result.diagnostics)


def test_provider_exposes_a_generic_guided_profile_and_declared_references() -> None:
    provider = _provider()
    profile = provider.authoring_profile()
    guided = next(view for view in profile.views if view.id == "tifft-guided")

    assert [page.title for page in guided.pages] == [
        "Grid",
        "Microstructure",
        "Loading",
        "Physics and materials",
        "FFT and solver",
        "Output and run",
    ]
    widget_ids = {
        field.widget.id
        for page in guided.pages
        for block in page.blocks
        for field in block.fields
        if field.widget is not None
    }
    assert widget_ids <= GENERIC_WIDGET_IDS
    assert "run-panel@1" not in widget_ids

    material_cards = next(
        field.widget
        for block in next(
            page for page in guided.pages if page.id == "tifft-physics-materials"
        ).blocks
        for field in block.fields
        if field.pointer == "/materials"
    )
    assert material_cards is not None and material_cards.model_extra is not None
    assert material_cards.model_extra["itemWidgets"][0]["name"] == "resource-reference"
    assert material_cards.model_extra["itemWidgets"][0]["catalogMatch"] == "phase_ids"

    manifest = provider.manifest()
    violations = check_authoring_references(
        profile,
        schema_ids={bundle.schema_id for bundle in provider.schemas()},
        catalog_ids={catalog.id for catalog in provider.catalogs()},
        operation_ids={operation.id for operation in provider.operations()},
        widget_ids=GENERIC_WIDGET_IDS,
        capability_ids={capability.id for capability in manifest.capabilities},
    )
    assert violations == ()
    assert manifest.supports(CoreCapability.AUTHORING_PROFILE)
    assert manifest.supports("voxel.inspect")
    assert manifest.supports(CoreCapability.RUN_EXECUTE)


def test_catalogs_are_source_evidenced_and_honest_about_schema_only_options() -> None:
    provider = _provider()
    controls = _catalog(provider, "tifft.loading.controls")
    by_value = {entry.value: entry for entry in controls.entries}

    assert by_value["strain"].available
    assert by_value["deformation_gradient"].available
    for unsupported in ("stress", "mixed", "displacement"):
        assert by_value[unsupported].available is False
        assert "not implemented" in by_value[unsupported].unavailable_reason
    assert all(entry.evidence for catalog in provider.catalogs() for entry in catalog.entries)

    order_parameter = next(
        entry
        for entry in _catalog(provider, "tifft.microstructure.types").entries
        if entry.value == "order_parameter_voxel"
    )
    assert order_parameter.available is False
    assert order_parameter.maturity == SupportMaturity.EXPERIMENTAL.value
    for catalog in provider.catalogs():
        for entry in catalog.entries:
            for evidence in entry.evidence:
                source_path = evidence.reference.partition("#")[0]
                assert (REPO_ROOT / source_path).is_file(), evidence.reference


def test_templates_are_discovered_from_the_demo_tree_without_a_catalog_allowlist() -> None:
    provider = _provider()
    templates = provider.templates()
    sources = {template.model_extra["source_path"] for template in templates}
    expected = {
        path.relative_to(REPO_ROOT).as_posix()
        for path in (REPO_ROOT / "examples/fft/demos").glob("*/config*.yaml")
    }

    assert sources == expected
    assert len(provider.workflows()) == len(templates)
    assert any("specialized" in template.model_extra["classification"] for template in templates)
    for template in templates:
        assert template.evidence
        assert template.validation_status == "valid"
        assert template.runnable is True
        assert template.diagnostics == ()
        assert "scaffolded" not in template.model_extra["classification"]
        for evidence in template.evidence:
            source_path = evidence.reference.partition("#")[0]
            assert (REPO_ROOT / source_path).is_file(), evidence.reference


def test_a_field_has_the_same_name_on_a_page_and_in_the_schema() -> None:
    labels = page_labels(_provider().authoring_profile())
    assert label_problems(labels, schema_bundle().root, other={"Voxel inspection"}) == []


def test_every_demo_has_a_title_of_its_own() -> None:
    demos = {
        f"{path.parent.name}/{path.name}"
        for path in (REPO_ROOT / "examples/fft/demos").glob("*/config*.yaml")
    }
    assert set(DEMO_TITLES) == demos

    titles = [workflow.title for workflow in _provider().workflows()]
    assert len(set(titles)) == len(titles)
    assert set(titles) == set(DEMO_TITLES.values())


def test_a_demo_without_a_title_uses_its_readme_or_folder(tmp_path: Path) -> None:
    config = tmp_path / "99_new_case" / "config.yaml"
    config.parent.mkdir()
    assert _title(config) == "99 New Case"
    (config.parent / "README.md").write_text("# A new case\n", encoding="utf-8")
    assert _title(config) == "A new case"


def test_voxel_inspection_returns_generic_facts_and_a_resource_scoped_phase_catalog(
    tmp_path: Path,
) -> None:
    np.savez(
        tmp_path / "microstructure.npz",
        phase=np.array([[[0, 2], [2, 0]], [[1, 2], [1, 1]]], dtype=np.int32),
    )

    result = invoke_tifft_operation(
        _request({"path": "microstructure.npz"}), repository_root=tmp_path
    )

    assert result.ok is True
    assert result.inspection is not None
    inspection = ResourceInspection.model_validate(result.inspection.model_dump(mode="json"))
    assert inspection.resource.kind == "voxel_grid"
    assert str(tmp_path) not in str(inspection.model_dump(mode="json"))
    assert inspection.fact("Voxel count").value == 8  # type: ignore[union-attr]
    assert "not stored" in inspection.fact("Voxel spacing").value  # type: ignore[union-attr]
    phase_table = next(table for table in inspection.tables if table.title == "Voxel phases")
    assert phase_table.rows == ((0, 2, 0.25), (1, 3, 0.375), (2, 3, 0.375))

    assert result.output == {
        "resource_id": result.output["resource_id"],
        "dimensions": [2, 2, 2],
        "phases": [0, 1, 2],
        "spacing": None,
        "catalogs": result.output["catalogs"],
    }
    phase_catalog = result.output["catalogs"][0]
    assert phase_catalog["id"].endswith(".phase_ids")
    assert [entry["value"] for entry in phase_catalog["entries"]] == [0, 1, 2]
    assert phase_catalog["resource_id"] == result.output["resource_id"]


def test_voxel_operation_metadata_is_read_only_and_schema_backed() -> None:
    provider = _provider()
    spec = operation_specs()[0]
    schema_ids = {bundle.schema_id for bundle in operation_schema_bundles()}

    assert spec in provider.operations()
    assert spec.safety is OperationSafety.READ_ONLY
    assert spec.input_schema is not None and spec.input_schema.schema_id in schema_ids
    assert spec.output_schema is not None and spec.output_schema.schema_id in schema_ids
    assert spec.model_extra is not None
    assert spec.model_extra["resource_kind"] == "voxel_grid"
    assert spec.model_extra["side_effects"] is False


@pytest.mark.parametrize("authored", ["../outside.npz", "nested/../../outside.npz"])
def test_voxel_inspection_rejects_relative_resource_escape(tmp_path: Path, authored: str) -> None:
    result = invoke_tifft_operation(_request({"path": authored}), repository_root=tmp_path)

    assert result.ok is False
    assert result.error is not None
    assert result.error.code == "tifft.resource.outside_root"


def test_voxel_inspection_rejects_unsupported_and_malformed_archives(tmp_path: Path) -> None:
    (tmp_path / "not_a_voxel.txt").write_text("not an archive", encoding="utf-8")
    (tmp_path / "bad.npz").write_bytes(b"not an npz archive")

    unsupported = invoke_tifft_operation(
        _request({"path": "not_a_voxel.txt"}), repository_root=tmp_path
    )
    malformed = invoke_tifft_operation(_request({"path": "bad.npz"}), repository_root=tmp_path)

    assert unsupported.ok is False and unsupported.error is not None
    assert unsupported.error.code == "tifft.voxel.unsupported"
    assert malformed.ok is False and malformed.error is not None
    assert malformed.error.code == "tifft.voxel.malformed"


def test_cohesive_families_are_declared_available_experimental_and_authorable() -> None:
    manifest = _provider().manifest()
    by_id = {item.id: item for item in manifest.capabilities}
    for cap_id in (
        "phase_field.composite_smeared_cohesive",
        "phase_field.yarn_cohesive",
        "phase_field.fiber_rupture",
    ):
        assert by_id[cap_id].available is True
        assert by_id[cap_id].maturity is SupportMaturity.EXPERIMENTAL
    from tifft.Sim_managers.config.schema import SimConfig

    defs = SimConfig.model_json_schema(mode="validation")["$defs"]
    assert "YarnCohesiveParams" in defs
    assert "FiberRupturePlaneParams" in defs
    assert "smeared_cohesive" in defs["PFParams"]["properties"]["model"]["enum"]

    def _pointers(node) -> set[str]:
        found: set[str] = set()
        if isinstance(node, dict):
            if isinstance(node.get("pointer"), str):
                found.add(node["pointer"])
            for value in node.values():
                found |= _pointers(value)
        elif isinstance(node, (list, tuple)):
            for value in node:
                found |= _pointers(value)
        return found

    pointers = _pointers(_provider().authoring_profile().model_dump())
    for pointer in (
        "/materials/0/PF_model/params/model",
        "/materials/0/PF_model/params/yarn_cohesive/normal",
        "/materials/0/PF_model/params/yarn_cohesive/sigma_n",
        "/composite_boxel/pf/model",
        "/composite_boxel/pf/sigma_n",
    ):
        assert pointer in pointers, pointer
    # fiber_rupture is marked experimental in the schema, so the guided view hides its
    # fields by default; the complete-document view still edits them under /materials.
    for pointer in (
        "/materials/0/PF_model/params/yarn_cohesive/fiber_rupture/fiber_axis",
        "/materials/0/PF_model/params/yarn_cohesive/fiber_rupture/X_t",
    ):
        assert pointer not in pointers, pointer


def test_per_axis_ell_is_declared_available_and_experimental() -> None:
    capability = next(
        item
        for item in _provider().manifest().capabilities
        if item.id == "phase_field.anisotropic_ell"
    )

    assert capability.available is True
    assert capability.maturity is SupportMaturity.EXPERIMENTAL


def test_per_axis_ell_needs_one_grid_wide_ratio() -> None:
    params = {
        "Gc": 4.7,
        "ell": 0.125,
        "xi": 1.0,
        "a1": 1.0,
        "a2": 0.0,
        "kappa": 1.0e-3,
        "ell_axes": [0.125, 0.125, 0.25],
    }

    message = _diagnostic_text(_pff_document(params=params))

    assert "ell_axes" in message
    assert "every phase-field material must set it" in message


#: Every catalog backed by a schema literal, mapped to the ($defs model, field) it offers.
_CATALOG_SCHEMA_FIELDS = {
    "tifft.loading.controls": ("LoadingConfig", "control"),
    "tifft.loading.schedules": ("LoadingConfig", "schedule"),
    "tifft.microstructure.types": ("MicrostructureConfig", "type"),
    "tifft.physics.formulations": ("MechanicsPhysicsConfig", "formulation"),
    "tifft.damage.models": ("DamagePhysicsConfig", "model"),
    "tifft.damage.couplings": ("DamagePhysicsConfig", "coupling"),
    "tifft.fft.backends": ("FFTSolverConfig", "backend"),
    "tifft.fft.schemes": ("FFTSolverConfig", "mechanical_scheme"),
    "tifft.fft.phase-field-schemes": ("FFTSolverConfig", "phase_field_scheme"),
    "tifft.fft.nyquist": ("FFTSolverConfig", "nyquist"),
    "tifft.solver.mechanical.linear": ("MechanicalSolverConfig", "linear_solver"),
    "tifft.solver.preconditioners": ("MechanicalSolverConfig", "preconditioner"),
    "tifft.solver.mechanical.composite-jacobian": (
        "MechanicalSolverConfig",
        "composite_jacobian_policy",
    ),
    "tifft.solver.mechanical.nk-eta": ("MechanicalSolverConfig", "nk_eta_choice"),
    "tifft.pf.types": ("PFModelParams", "pf_type"),
    "tifft.pf.mechanical-degradations": ("PFModelParams", "mechanical_degradation"),
    "tifft.composite.pf-families": ("CompositeBoxelPFParams", "model"),
    "tifft.pf.material-families": ("PFParams", "model"),
    "tifft.output.formats": ("OutputConfig", "format"),
}

#: Catalogs whose values are free strings in the schema and are pinned against the runtime instead.
_RUNTIME_PINNED_CATALOGS = {"tifft.material.types", "tifft.output.fields"}


def _schema_values(definition: str, field: str) -> tuple[Any, ...]:
    prop = schema_bundle().root["$defs"][definition]["properties"][field]
    if "enum" in prop:
        return tuple(prop["enum"])
    if "const" in prop:
        return (prop["const"],)
    values: list[Any] = []
    for branch in prop.get("anyOf", ()):
        values.extend(branch.get("enum", ()))
        if "const" in branch:
            values.append(branch["const"])
    return tuple(values)


def test_every_catalog_is_pinned() -> None:
    ids = {catalog.id for catalog in _provider().catalogs()}
    assert ids == set(_CATALOG_SCHEMA_FIELDS) | _RUNTIME_PINNED_CATALOGS


@pytest.mark.parametrize("catalog_id", sorted(_CATALOG_SCHEMA_FIELDS))
def test_catalog_values_match_the_schema_literals(catalog_id: str) -> None:
    definition, field = _CATALOG_SCHEMA_FIELDS[catalog_id]
    assert set(_catalog_values(catalog_id)) == set(_schema_values(definition, field))


def test_material_type_catalog_matches_the_material_factory() -> None:
    from ticonstit import registry
    from tifft.Sim_managers.factories import material_factory

    accepted = (
        {"elastic", "j2finitestrain"}
        | set(material_factory._FINITE_STRAIN_ELASTIC_TYPES)
        | set(material_factory._FINITE_STRAIN_PLASTIC_TYPES)
        | {name.lower() for name in registry.list_laws("plasticity")}
    )
    values = set(_catalog_values("tifft.material.types"))
    assert {v.lower() for v in values} <= accepted
    required = {
        "Elastic",
        "J2FiniteStrain",
        "ElasticAnisotropic",
        "HyperElasticHGO",
        "LogStrainHill",
        "HyperElasticNeoHookeanLogJ",
    }
    assert required | set(registry.list_laws("plasticity")) <= values


def test_output_field_catalog_names_field_provider_keys() -> None:
    bridge_source = (
        REPO_ROOT / "apps/tifft/src/tifft/Sim_managers/wiring/sim_data_bridge.py"
    ).read_text(encoding="utf-8")
    for value in _catalog_values("tifft.output.fields"):
        assert f'"{value}":' in bridge_source or f'live_fields["{value}"]' in bridge_source, value


def _resolve_pointer(root: dict, node: dict, tokens: list[str]) -> bool:
    if "$ref" in node:
        node = root["$defs"][node["$ref"].rsplit("/", 1)[-1]]
    if not tokens:
        return True
    head, rest = tokens[0], tokens[1:]
    if head in node.get("properties", {}):
        return _resolve_pointer(root, node["properties"][head], rest)
    if "items" in node and (head.isdigit() or head == "-"):
        return _resolve_pointer(root, node["items"], rest)
    return any(
        _resolve_pointer(root, branch, tokens)
        for key in ("anyOf", "oneOf", "allOf")
        for branch in node.get(key, ())
    )


def test_every_authoring_field_resolves_to_a_schema_field() -> None:
    root = schema_bundle().root
    for view in _provider().authoring_profile().views:
        for page in view.pages:
            for block in page.blocks:
                for field in block.fields:
                    tokens = [t for t in field.pointer.split("/") if t]
                    assert _resolve_pointer(root, root, tokens), (view.id, field.pointer)
                    if field.catalog_id:
                        assert field.catalog_id in (
                            set(_CATALOG_SCHEMA_FIELDS) | _RUNTIME_PINNED_CATALOGS
                        )


def test_expert_view_covers_every_top_level_section() -> None:
    expert = next(v for v in _provider().authoring_profile().views if v.id == "tifft-expert")
    pointers = {field.pointer for page in expert.pages for b in page.blocks for field in b.fields}
    top_level = set(schema_bundle().root["properties"]) - {"version"}
    assert {f"/{key}" for key in top_level} <= pointers


def test_composite_jacobian_policy_and_floor_are_authored_together() -> None:
    fields = _guided_fields()
    policy = fields["/solver/mechanical/composite_jacobian_policy"]
    floor = fields["/solver/mechanical/composite_jacobian_floor"]

    assert policy.catalog_id == "tifft.solver.mechanical.composite-jacobian"
    assert floor.visible_when is not None
    assert floor.visible_when.pointer == "/solver/mechanical/composite_jacobian_policy"
    assert floor.visible_when.value == "floor"


def test_every_newton_krylov_knob_is_reachable_from_the_guided_profile() -> None:
    fields = _guided_fields()
    schema_fields = schema_bundle().root["$defs"]["MechanicalSolverConfig"]["properties"]

    for knob in (
        "nk_line_search",
        "nk_armijo_c1",
        "nk_armijo_rho",
        "nk_eta_choice",
        "nk_eta_constant",
        "nk_krylov_maxiter",
    ):
        assert f"/solver/mechanical/{knob}" in fields, knob
        assert knob in schema_fields, knob
    assert _catalog_values("tifft.solver.mechanical.nk-eta")[0] == "constant"


def test_pf_family_catalogs_fail_closed_on_composite_at2_and_cite_their_tests() -> None:
    composite = {e.value: e for e in _catalog(_provider(), "tifft.composite.pf-families").entries}
    assert composite["at2_miehe"].available is False
    assert composite["smeared_cohesive"].available is True
    assert "sigma_n" in composite["smeared_cohesive"].description
    assert any(
        ref.reference.endswith("test_combo_smeared_cohesive.py")
        for ref in composite["smeared_cohesive"].evidence
    )

    material = {e.value: e for e in _catalog(_provider(), "tifft.pf.material-families").entries}
    assert material["smeared_cohesive"].available is True
    assert "yarn_cohesive" in material["smeared_cohesive"].description
    assert any(
        ref.reference.endswith("test_yarn_cohesive.py")
        for ref in material["smeared_cohesive"].evidence
    )


def test_modal_amor_is_experimental_gated_and_refused_when_unmatched() -> None:
    entries = [
        entry
        for catalog in _provider().catalogs()
        if catalog.id in ("tifft.pf.types", "tifft.pf.mechanical-degradations")
        for entry in catalog.entries
        if entry.value == "modal_amor"
    ]
    assert len(entries) == 2
    for entry in entries:
        assert entry.maturity == SupportMaturity.EXPERIMENTAL.value
        assert "modal_amor" in entry.description
        assert entry.evidence

    fields = _guided_fields()
    for pointer in (
        "/materials/0/PF_model/combo_scalar_fallback",
        "/materials/0/PF_model/params/dev_degradation_beta",
    ):
        condition = fields[pointer].visible_when
        assert condition is not None
        assert condition.pointer == "/materials/0/PF_model/mechanical_degradation"
        assert condition.value == "modal_amor"

    assert "matched pair" in _diagnostic_text(_pff_document(pf_type="modal_amor"))
