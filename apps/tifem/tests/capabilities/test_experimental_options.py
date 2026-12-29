"""The schema's experimental markers and the TiFEM capability surface agree."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from _helpers.explicit_pf_bar import config
from pydantic import ValidationError

from nw_capabilities.contracts import (
    DocumentEnvelope,
    DocumentSource,
    SourceFormat,
    SupportMaturity,
)
from nw_capabilities.experimental import (
    experimental_options_in_use,
    schema_experimental_pointers,
    schema_experimental_values,
    schema_marks_experimental,
)
from tifem.capabilities.documents import (
    DOCUMENT_VERSION,
    SCHEMA_ID,
    evaluate_document,
    schema_bundle,
)
from tifem.capabilities.provider import TifemCapabilityProvider
from tifem.Sim_managers.config.schema import SimConfig

REPO_ROOT = Path(__file__).resolve().parents[4]
CLOSURE = "/materials/0/PF_model/deviatoric_spall_closure"
PHI_SOLVER = "/solver/damage/phi_solver/type"
THERMAL_SOLVER = "/solver/thermal/type"
DECOMPOSITION = "/parallel/decomposition"
TRANSPORT = "/parallel/transport"
DAMAGE_PF_TYPE = "/physics/damage/pf_type"
PF_TYPE = "/materials/0/PF_model/pf_type"
MECHANICAL_DEGRADATION = "/materials/0/PF_model/mechanical_degradation"
COHESIVE_TANGENT = "/mesh/cohesive_tangent"
COHESIVE_VISCOSITY = "/materials/0/Cohesive/eta_visc"
HOURGLASS_TANGENT = "/mesh/hourglass_tangent"
ELEMENT_TANGENT = "/physics/mechanics/element_tangent"
NATIVE_GTN_TANGENT_STORE = "/optimization/native_gtn_tangent_store"
NATIVE_GENERALIZED_GTN_LU = "/optimization/native_generalized_gtn_lu"
SPLITS = {"spectral", "modal_amor"}

#: Every experimental marker the TiFEM schema carries, with its marked values. A new marker
#: must be added here and to the Experimental tier of docs/apps/tifem/api/stability.md.
MARKED_VALUES = {
    DAMAGE_PF_TYPE: SPLITS,
    PF_TYPE: SPLITS,
    MECHANICAL_DEGRADATION: SPLITS,
    CLOSURE: {"crack_normal"},
    PHI_SOLVER: {"hybrid"},
    THERMAL_SOLVER: {"implicit_mcv"},
    TRANSPORT: {"nccl"},
    COHESIVE_TANGENT: {"matrix_free"},
    "/mesh/cohesive_tangent_variant": {"exact"},
    HOURGLASS_TANGENT: {"factored"},
    ELEMENT_TANGENT: {"quadrature"},
    "/physics/coupling_mode": {"monolithic"},
    "/solver/path": {"arc_length"},
    "/solver/arc_length/control/type": {"dissipation"},
    "/solver/arc_length/line_search": {"armijo", "armijo_on_cycle"},
    "/solver/mechanical/linear_solver": {"direct"},
    "/solver/mechanical/preconditioner": {"block_jacobi_coarse"},
    "/mesh/element_type": {"wedge6"},
}
#: Whole fields marked experimental (any non-default value).
MARKED_FIELDS = {
    f"/materials/0/PF_model/params{sub}/dev_degradation_beta" for sub in ("", "/asb", "/spall")
} | {
    "/solver/arc_length/time_per_length",
    "/solver/arc_length/eta_energy",
    "/solver/arc_length/time_per_energy",
    "/parallel/refresh_every",
    "/composite_boxel",
    "/contact/rollers",
    "/mesh/precrack_block",
    "/mesh/cohesive_regions",
    # The replacement card of a region is a cohesive card; its viscosity keeps its marker.
    "/mesh/cohesive_regions/0/law/eta_visc",
    "/materials/0/Law",
    "/mesh/table_element",
    DECOMPOSITION,
    "/solver/monolithic",
    "/solver/mechanical/residual_floor_factor",
    "/solver/time/cutback/max_cohesive_damage_fraction",
    "/solver/time/cutback/max_cohesive_driven_damage",
    "/solver/arc_length/control/max_driven_damage",
    NATIVE_GTN_TANGENT_STORE,
    NATIVE_GENERALIZED_GTN_LU,
    COHESIVE_VISCOSITY,
}
EXPERIMENTAL = SupportMaturity.EXPERIMENTAL.value


def _provider() -> TifemCapabilityProvider:
    return TifemCapabilityProvider(repository_root=REPO_ROOT)


def test_marker_inventory_is_pinned() -> None:
    root = schema_bundle().root
    assert set(schema_experimental_pointers(root)) == set(MARKED_VALUES) | MARKED_FIELDS
    for pointer, values in MARKED_VALUES.items():
        assert schema_experimental_values(root, pointer) == values, pointer
    for pointer in MARKED_FIELDS:
        assert schema_marks_experimental(root, pointer), pointer


def _selects_marked_value(path: str, value) -> bool:
    return value in MARKED_VALUES.get(path, ())


def _patch_values(patch) -> dict:
    return {op.path: op.value for op in patch.operations} if patch is not None else {}


def test_workflow_maturity_follows_the_markers_and_seeds_opt_in() -> None:
    catalogs = {catalog.id: catalog for catalog in _provider().catalogs()}
    workflows = {workflow.id: workflow for workflow in _provider().workflows()}
    flagged = set()
    for entry in catalogs["tifem.workflows"].entries:
        values = _patch_values(entry.default_patch)
        experimental = any(_selects_marked_value(p, v) for p, v in values.items())
        maturity = getattr(entry, "maturity", None)
        assert (maturity == EXPERIMENTAL) == experimental, entry.value
        assert getattr(workflows[entry.value], "maturity", None) == maturity, entry.value
        if experimental:
            flagged.add(entry.value)
            assert values.get("/allow_experimental") is True, entry.value
            assert _patch_values(workflows[entry.value].seed.patch)["/allow_experimental"] is True
        else:
            assert "/allow_experimental" not in values, entry.value
    assert "thermal_mcv" in flagged


def test_constraint_entries_for_marked_values_are_experimental() -> None:
    catalogs = {catalog.id: catalog for catalog in _provider().catalogs()}
    hybrid = None
    splits = set()
    for catalog_id in ("tifem.constraints.allowed-options", "tifem.constraints.exposure"):
        for entry in catalogs[catalog_id].entries:
            path, value = entry.value["path"], entry.value["value"]
            experimental = _selects_marked_value(path, value)
            assert (getattr(entry, "maturity", None) == EXPERIMENTAL) == experimental, entry.value
            if (path, value) == (PHI_SOLVER, "hybrid"):
                hybrid = entry
            if path == DAMAGE_PF_TYPE and value in SPLITS:
                assert entry.maturity == EXPERIMENTAL, value
                splits.add(value)
    assert hybrid is not None and hybrid.maturity == EXPERIMENTAL
    assert splits == SPLITS


def test_guided_view_carries_no_experimental_field() -> None:
    root = schema_bundle().root
    guided = next(view for view in _provider().authoring_profile().views if "guided" in view.id)
    pointers = [
        field.pointer for page in guided.pages for block in page.blocks for field in block.fields
    ]
    assert pointers
    assert not [pointer for pointer in pointers if schema_marks_experimental(root, pointer)]


def _document(*, opt_in: bool) -> DocumentEnvelope:
    return DocumentEnvelope(
        app_id="tifem",
        schema_id=SCHEMA_ID,
        schema_version=DOCUMENT_VERSION,
        source=DocumentSource(format=SourceFormat.YAML),
        authored=yaml.safe_load(yaml.safe_dump(config("crack_normal", opt_in=opt_in))),
    )


def test_document_evaluation_requires_the_opt_in_and_names_the_option() -> None:
    refused = evaluate_document(_document(opt_in=False))
    assert refused.valid is False
    text = " ".join(diagnostic.message for diagnostic in refused.diagnostics)
    assert "materials[0].PF_model.deviatoric_spall_closure='crack_normal'" in text
    assert "allow_experimental: true" in text

    accepted = evaluate_document(_document(opt_in=True))
    assert not [d.message for d in accepted.diagnostics if "experimental" in d.message]


def test_checkpoints_of_a_decomposed_run_need_the_opt_in_of_the_decomposition() -> None:
    """``restart`` is a stable block without a marker of its own; the run metadata names the
    decomposition."""
    authored = {
        "name": "ranks",
        "mesh": {"file": "unused.inp", "element_type": "hex8"},
        "physics": {
            "mechanics": {"formulation": "small_strain", "analysis_type": "quasi_static"},
        },
        "materials": [
            {
                "id": 0,
                "regions": [0],
                "type": "Elastic",
                "Elastic": {"E": 1.0, "nu": 0.3, "rho": 1.0},
            }
        ],
        "boundary_conditions": {},
        "solver": {"time": {"total": 1.0, "dt": 0.5}},
        "restart": {"checkpoint_frequency": 1},
        "parallel": {"decomposition": "recursive_bisection"},
    }
    config = SimConfig(**authored, allow_experimental=True)
    assert list(experimental_options_in_use(config)) == ["parallel.decomposition"]
    with pytest.raises(ValidationError, match="allow_experimental: true"):
        SimConfig(**authored)
    assert not any(p.startswith("/restart") for p in {*MARKED_VALUES, *MARKED_FIELDS})
