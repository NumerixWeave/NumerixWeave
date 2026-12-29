"""The schema's experimental markers and the TiFFT capability surface agree.

Catalog entry maturity, capability maturity and the guided view are all checked against the
``maturity`` / ``experimental_values`` markers in the published document schema.
"""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

from nw_capabilities.contracts import (
    DocumentEnvelope,
    DocumentSource,
    SourceFormat,
    SupportMaturity,
)
from nw_capabilities.experimental import (
    schema_experimental_pointers,
    schema_experimental_values,
    schema_marks_experimental,
)
from tifft.capabilities.documents import (
    DOCUMENT_VERSION,
    SCHEMA_ID,
    evaluate_document,
    schema_bundle,
)
from tifft.capabilities.provider import TifftCapabilityProvider

REPO_ROOT = Path(__file__).resolve().parents[4]
PFF_DEMO = REPO_ROOT / "examples/fft/demos/01_elastic_pff_random_spheres/config.yaml"
EXPERIMENTAL = SupportMaturity.EXPERIMENTAL.value

#: Catalogs whose values are the values of one schema field.
CATALOG_POINTERS = {
    "tifft.pf.types": "/materials/0/PF_model/pf_type",
    "tifft.pf.mechanical-degradations": "/materials/0/PF_model/mechanical_degradation",
    "tifft.pf.material-families": "/materials/0/PF_model/params/model",
    "tifft.composite.pf-families": "/composite_boxel/pf/model",
    "tifft.fft.backends": "/solver/fft/backend",
}

#: Every experimental marker the TiFFT schema carries. A new marker must be added here and
#: to the Experimental tier of docs/apps/tifft/api/stability.md.
# FP32 cuFFT is a cross-field exception. SimConfig validates the tensor and both field
# choices against FP32-specific markers after resolving precision.
MARKED_POINTERS = {
    "/materials/0/PF_model/pf_type",
    "/materials/0/PF_model/mechanical_degradation",
    "/materials/0/PF_model/allow_split_mismatch",
    "/materials/0/PF_model/params/model",
    "/materials/0/PF_model/params/yarn_cohesive/fiber_rupture",
    "/composite_boxel/pf/model",
    "/materials/0/PF_model/params/ell_axes",
    "/physics/damage/frozen",
    "/physics/damage/a1_latch",
    "/solver/damage/kkt_rms_tol",
    "/solver/damage/phi_solver/preconditioner",
    "/solver/damage/coupled_correction",
    "/solver/mechanical/nonlinear_mode",
    "/solver/mechanical/fixed_point",
    "/composite_boxel/bulk_pf",
    "/composite_boxel/interface/0/pair",
    "/composite_boxel/interface/0/bodies",
    "/solver/route",
    "/solver/variational_energy",
    "/optimization/cache_cohesive_jump_inverses",
    "/parallel/decomposition",
    "/restart/checkpoint_frequency",
    "/restart/restart_from",
}


def _provider() -> TifftCapabilityProvider:
    return TifftCapabilityProvider(repository_root=REPO_ROOT)


def _root() -> dict:
    return schema_bundle().root


def test_marker_inventory_is_pinned() -> None:
    found = set(schema_experimental_pointers(_root()))
    assert found >= MARKED_POINTERS
    # Other occurrences are the same marked definitions reached through another parent.
    for pointer in found - MARKED_POINTERS:
        assert pointer.rsplit("/", 1)[-1] in {"model", "fiber_rupture", "ell_axes"}, pointer


def test_catalog_entry_maturity_matches_the_schema_markers() -> None:
    catalogs = {catalog.id: catalog for catalog in _provider().catalogs()}
    root = _root()
    for catalog_id, pointer in CATALOG_POINTERS.items():
        marked = schema_experimental_values(root, pointer)
        values = {entry.value for entry in catalogs[catalog_id].entries}
        assert marked <= values, (catalog_id, marked - values)
        for entry in catalogs[catalog_id].entries:
            if not entry.available:
                continue
            assert (entry.maturity == EXPERIMENTAL) == (entry.value in marked), (
                catalog_id,
                entry.value,
                entry.maturity,
            )


def test_experimental_capabilities_match_the_schema_markers() -> None:
    root = _root()
    capabilities = {item.id: item for item in _provider().manifest().capabilities}
    assert "smeared_cohesive" in schema_experimental_values(
        root, "/materials/0/PF_model/params/model"
    )
    assert capabilities["phase_field.yarn_cohesive"].maturity is SupportMaturity.EXPERIMENTAL
    assert "smeared_cohesive" in schema_experimental_values(root, "/composite_boxel/pf/model")
    assert (
        capabilities["phase_field.composite_smeared_cohesive"].maturity
        is SupportMaturity.EXPERIMENTAL
    )
    assert schema_marks_experimental(
        root, "/materials/0/PF_model/params/yarn_cohesive/fiber_rupture"
    )
    assert capabilities["phase_field.fiber_rupture"].maturity is SupportMaturity.EXPERIMENTAL
    for pointer, capability in (
        ("/materials/0/PF_model/params/ell_axes", "phase_field.anisotropic_ell"),
        ("/physics/damage/frozen", "phase_field.frozen_damage"),
        ("/solver/damage/coupled_correction", "phase_field.coupled_corrections"),
        ("/solver/mechanical/fixed_point", "mechanics.anderson_fixed_point"),
        ("/composite_boxel/bulk_pf", "phase_field.composite_bulk_pf"),
        ("/solver/variational_energy", "solver.variational_energy"),
        ("/parallel/decomposition", "parallel.x_slab"),
    ):
        assert schema_marks_experimental(root, pointer)
        assert capabilities[capability].maturity is SupportMaturity.EXPERIMENTAL
    assert "monotone" in schema_experimental_values(root, "/physics/damage/a1_latch")
    assert capabilities["phase_field.a1_latch_monotone"].maturity is SupportMaturity.EXPERIMENTAL
    assert "anderson_fixed_point" in schema_experimental_values(
        root, "/solver/mechanical/nonlinear_mode"
    )
    assert schema_experimental_values(root, "/solver/route") == {"variational_energy"}


def test_guided_view_hides_experimental_fields_and_the_complete_view_keeps_them() -> None:
    root = _root()
    views = {view.id: view for view in _provider().authoring_profile().views}
    guided = [
        field.pointer
        for page in views["tifft-guided"].pages
        for block in page.blocks
        for field in block.fields
    ]
    assert guided
    assert not [pointer for pointer in guided if schema_marks_experimental(root, pointer)]
    assert "/materials/0/PF_model/allow_split_mismatch" not in guided
    expert = [
        field.pointer
        for page in views["tifft-expert"].pages
        for block in page.blocks
        for field in block.fields
    ]
    assert "/materials" in expert and "/composite_boxel" not in guided


def _modal_document(*, opt_in: bool) -> DocumentEnvelope:
    authored = yaml.safe_load(PFF_DEMO.read_text(encoding="utf-8"))
    pf = copy.deepcopy(authored["materials"][0]["PF_model"])
    pf.update(pf_type="modal_amor", mechanical_degradation="modal_amor")
    authored["materials"][0]["PF_model"] = pf
    # the demo itself opts in (its frozen damage is experimental)
    authored["allow_experimental"] = opt_in
    return DocumentEnvelope(
        app_id="tifft",
        schema_id=SCHEMA_ID,
        schema_version=DOCUMENT_VERSION,
        source=DocumentSource(
            path=PFF_DEMO.relative_to(REPO_ROOT).as_posix(), format=SourceFormat.YAML
        ),
        authored=authored,
    )


def test_document_evaluation_requires_the_opt_in_and_names_the_options() -> None:
    refused = evaluate_document(_modal_document(opt_in=False))
    assert refused.valid is False
    text = " ".join(diagnostic.message for diagnostic in refused.diagnostics)
    assert "materials[0].PF_model.pf_type='modal_amor'" in text
    assert "allow_experimental: true" in text

    accepted = evaluate_document(_modal_document(opt_in=True))
    assert accepted.valid is True, [d.message for d in accepted.diagnostics]
