"""TiFEM authoring profile, catalogs, templates and workflows stay app-owned and provider-neutral."""

from __future__ import annotations

from pathlib import Path

import yaml

from tifem.capabilities.authoring import (
    build_authoring_profile,
    dotted_path_to_json_pointer,
    schema_pointer_exists,
    typed_json_patch,
    validate_profile_schema_pointers,
)
from tifem.capabilities.authoring_data.authority import build_tifem_workflow_catalog_model
from tifem.capabilities.catalogs import build_catalogs, build_templates
from tifem.capabilities.documents import schema_bundle
from tifem.capabilities.provider import TifemCapabilityProvider
from tifem.capabilities.support.recipes import load_recipe_catalogue
from tifem.capabilities.workflows import build_workflows, match_workflow

_REPO_ROOT = Path(__file__).resolve().parents[4]


def _catalog(catalogs, catalog_id):
    return next(catalog for catalog in catalogs if catalog.id == catalog_id)


def test_provider_exposes_authoring_catalog_template_and_workflow_surfaces() -> None:
    provider = TifemCapabilityProvider(repository_root=_REPO_ROOT)

    assert provider.authoring_profile().app_id == "tifem"
    assert provider.catalogs()
    assert provider.templates()
    assert provider.workflows()


def test_dotted_paths_become_concrete_json_pointers() -> None:
    assert dotted_path_to_json_pointer("physics.damage.model") == "/physics/damage/model"
    assert dotted_path_to_json_pointer("materials[].Elastic.model") == (
        "/materials/0/Elastic/model"
    )
    assert dotted_path_to_json_pointer("materials[2].regions") == "/materials/2/regions"
    assert dotted_path_to_json_pointer("debug.*") == "/debug"
    assert dotted_path_to_json_pointer("a~b.c/d") == "/a~0b/c~1d"


def test_legacy_patch_translation_uses_schema_types() -> None:
    patch = typed_json_patch(
        {
            "physics.thermal.enabled": "true",
            "solver.time.total": "1.0",
            "solver.time.dt": "auto",
            "mesh.dim": "3",
            "name": "3",
        }
    )
    values = {operation.path: operation.value for operation in patch}
    assert values["/physics/thermal/enabled"] is True
    assert values["/solver/time/total"] == 1.0
    assert isinstance(values["/solver/time/total"], float)
    assert values["/solver/time/dt"] == "auto"
    assert values["/mesh/dim"] == 3
    assert isinstance(values["/mesh/dim"], int)
    assert values["/name"] == "3"


def test_authoring_profile_has_bounded_pages_and_valid_schema_pointers() -> None:
    bundle = schema_bundle()
    profile = build_authoring_profile()
    guided = next(view for view in profile.views if view.id == "tifem-guided")

    assert [page.title for page in guided.pages] == [
        "Choose",
        "Mesh",
        "Materials",
        "Physics",
        "Regions/BCs",
        "Solver",
        "Output/Run",
    ]
    assert validate_profile_schema_pointers(profile, bundle.root) == ()
    assert all(schema_pointer_exists(bundle.root, pointer) for pointer in profile.edited_pointers)

    # The unmatched expert view exposes every root section, so a workflow miss
    # never turns the document into a read-only or partial form.
    expert = next(view for view in profile.views if view.id == "tifem-expert")
    expert_pointers = {
        field.pointer for page in expert.pages for block in page.blocks for field in block.fields
    }
    assert {
        "/name",
        "/mesh",
        "/physics",
        "/materials",
        "/boundary_conditions",
        "/solver",
        "/output",
        "/optimization",
        "/restart",
        "/debug",
    } <= expert_pointers


def test_guided_pages_bind_reusable_studio_widgets() -> None:
    profile = build_authoring_profile()
    guided = next(view for view in profile.views if view.id == "tifem-guided")
    by_id = {page.id: page for page in guided.pages}

    def widgets(page_id: str) -> set[str]:
        return {
            field.widget.id
            for block in by_id[page_id].blocks
            for field in block.fields
            if field.widget is not None
        }

    def extras(page_id: str, widget_id: str) -> dict:
        for block in by_id[page_id].blocks:
            for field in block.fields:
                if field.widget is not None and field.widget.id == widget_id:
                    return field.widget.model_dump(mode="json")
        raise AssertionError(f"{widget_id} missing on {page_id}")

    assert "resource-picker@1" in widgets("tifem-mesh")
    assert "resource-inspector@1" in widgets("tifem-mesh")
    assert "collection-card@1" in widgets("tifem-materials")
    assert "assignment-matrix@1" in widgets("tifem-regions-bcs")
    assert "resource-reference@1" in widgets("tifem-regions-bcs")
    assert "collection-card@1" in widgets("tifem-regions-bcs")
    assert "field-group@1" in widgets("tifem-physics")
    assert "field-group@1" in widgets("tifem-solver")
    assert "field-group@1" in widgets("tifem-output-run")
    assert "run-panel@1" in widgets("tifem-output-run")

    matrix = extras("tifem-regions-bcs", "assignment-matrix@1")
    assert matrix["assignmentMode"] == "collection-columns"
    assert matrix["rowCatalogMatch"] == "volume_tags"
    assert matrix["assignmentField"] == "regions"
    cards = extras("tifem-materials", "collection-card@1")
    assert "Elastic" in cards["featureFields"]
    node_set = extras("tifem-regions-bcs", "resource-reference@1")
    assert node_set["catalogMatch"] == "node_sets"
    picker = extras("tifem-mesh", "resource-picker@1")
    assert picker["operationId"] == "resource.mesh.inspect"
    run = extras("tifem-output-run", "run-panel@1")
    assert run["ephemeral"] is True

    action_ids = [action.action_id for action in by_id["tifem-output-run"].actions]
    assert action_ids == ["save", "validate", "prepare-run"]


def test_workflows_preserve_current_card_metadata_and_typed_defaults() -> None:
    cards = build_tifem_workflow_catalog_model().workflows
    workflows = build_workflows(cards=cards)
    by_id = {workflow.id: workflow for workflow in workflows}

    assert set(by_id) == {card.id for card in cards}
    for card in cards:
        workflow = by_id[card.id]
        assert workflow.title == card.title
        assert workflow.ui_status == card.ui_status
        assert workflow.confidence == card.confidence.slug
        assert workflow.strongest_evidence == (
            card.strongest_evidence.slug if card.strongest_evidence is not None else None
        )
        assert workflow.gate == card.gate
        assert workflow.gate_satisfied == card.gate_satisfied
        assert workflow.field_exposure == card.exposure_groups()
        assert workflow.reasons == card.notes + (
            (f"Evidence gate {card.gate!r} is not yet satisfied.",)
            if not card.gate_satisfied
            else ()
        )

    thermal = by_id["thermal_fourier"]
    assert thermal.seed is not None and thermal.seed.kind == "patch"
    thermal_values = {operation.path: operation.value for operation in thermal.seed.patch}
    assert thermal_values["/physics/thermal/enabled"] is True
    assert isinstance(thermal_values["/solver/time/total"], float)


def test_catalogs_wrap_constraint_reasons_and_current_empty_lesson_authority() -> None:
    catalogs = build_catalogs()
    workflow_catalog = _catalog(catalogs, "tifem.workflows")
    disabled = _catalog(catalogs, "tifem.constraints.disabled-options")
    lessons = _catalog(catalogs, "tifem.lessons")

    cards = build_tifem_workflow_catalog_model().workflows
    assert {(entry.value, entry.label) for entry in workflow_catalog.entries} == {
        (card.id, card.title) for card in cards
    }
    updated_lagrangian = next(
        entry
        for entry in disabled.entries
        if entry.source_path == "physics.mechanics.formulation"
        and entry.value["value"] == "updated_lagrangian"
    )
    assert updated_lagrangian.available is False
    assert updated_lagrangian.unavailable_reason == "not planned yet"
    assert updated_lagrangian.suggested_fix is not None

    mcv_rule = next(
        entry
        for entry in _catalog(catalogs, "tifem.constraints.rules").entries
        if entry.value == "mcv_thermal_forbids_dsource_dt"
    )
    fix_values = {operation.path: operation.value for operation in mcv_rule.suggested_fix}
    assert fix_values["/solver/thermal/include_dsource_dt"] is False
    assert lessons.entries == ()


def test_demo_templates_are_discovered_and_explicitly_classified() -> None:
    from tifem.Sim_managers.config.schema import SimConfig

    recipes = load_recipe_catalogue()
    templates = build_templates()

    assert len(templates) == len(recipes)
    assert templates
    assert {template.validation_status for template in templates} <= {
        "valid",
        "broken",
        "scaffolded",
    }
    assert any(template.validation_status == "valid" for template in templates)
    for template in templates:
        if template.validation_status == "broken":
            assert template.diagnostics
        elif template.validation_status == "valid":
            SimConfig.model_validate(template.body.document)
        else:
            assert template.validation_status == "scaffolded"
            assert template.diagnostics


def test_new_demo_recipe_requires_no_frontend_or_catalog_edit(monkeypatch) -> None:
    from tifem.capabilities.support import recipes as recipe_authority

    valid_config = next(
        recipe["config"]
        for recipe in recipe_authority.load_recipe_catalogue()
        if recipe["status"] == "working"
    )
    synthetic = {
        "id": "demo_99_new_discovered_demo",
        "source": "demo",
        "demo": "99_new_discovered_demo",
        "path": str(_REPO_ROOT / "examples/fem/demos/99_new_discovered_demo/config.yaml"),
        "label": "New discovered demo",
        "status": "working",
        "config": valid_config,
    }
    monkeypatch.setattr(recipe_authority, "load_recipe_catalogue", lambda: [synthetic])

    templates = build_templates()
    assert [template.id for template in templates] == ["demo_99_new_discovered_demo"]
    assert templates[0].validation_status == "valid"


def test_workflow_matching_is_specific_and_ambiguous_documents_fall_back() -> None:
    demo = yaml.safe_load(
        (_REPO_ROOT / "examples/fem/demos/22_layered_ply_orientation/config.yaml").read_text(
            encoding="utf-8"
        )
    )
    match = match_workflow(demo)
    assert match.matched_workflow_id == "anisotropic_orientation"
    assert match.confidence == "probable"
    assert match.view_id == "tifem-guided"
    assert match.editable is True

    ambiguous = match_workflow({"physics": {"mechanics": {"analysis_type": "quasi_static"}}})
    assert ambiguous.matched_workflow_id is None
    assert ambiguous.confidence == "none"
    assert ambiguous.view_id == "tifem-expert"
    assert ambiguous.editable is True
    assert "fallback" in ambiguous.reason.lower() or "ambiguous" in ambiguous.reason.lower()


def test_the_solver_page_has_a_block_for_each_solver():
    """Fields of several solvers share a name, so no block may hold two of the same name."""
    views = build_authoring_profile().views
    page = next(page for view in views for page in view.pages if page.id == "tifem-solver")
    assert [block.title for block in page.blocks] == [
        "Time",
        "Mechanics",
        "Damage",
        "Heat",
        "Implicit dynamics",
    ]
    for block in page.blocks:
        labels = [field.label for field in block.fields]
        assert len(labels) == len(set(labels)), block.title
