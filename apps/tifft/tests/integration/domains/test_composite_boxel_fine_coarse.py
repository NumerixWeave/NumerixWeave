"""Composite boxels against fine and majority-vote coarse references.

On an oblique interface the composite-boxel ``C_eff`` is closer to the fine
ordinary reference than majority-vote coarsening, and the composite storage
stays compact (no full-lattice 6x6 tangent).
"""

from __future__ import annotations

import combo_fixtures
import pytest
from combo_builders import combo_output_bridge
from combo_campaign import (
    compact_composite_nbytes,
    dense_full_grid_tangent_shapes,
    frobenius_rel,
    load_fine_labels,
    majority_vote_coarse,
    ordinary_elastic_bridge,
    run_fine_coarse_combo_campaign,
    run_ordinary_six_load_cases,
    time_bundle_and_attach,
    voxel_population_report,
)


def test_planar_oblique_combo_beats_majority_coarse() -> None:
    combo_fixtures.requires("planar_oblique", "compact_k")
    record = run_fine_coarse_combo_campaign("planar_oblique")
    assert record.geometry_class == "oblique_in_plane"
    assert record.fine_shape == (8, 8, 4)
    assert record.coarse_shape == (4, 4, 2)
    assert record.block_shape == (2, 2, 2)
    assert record.err_combo_vs_fine < record.err_coarse_vs_fine, (
        f"err_combo={record.err_combo_vs_fine:.3e} err_coarse={record.err_coarse_vs_fine:.3e}"
    )

    # Extra coarsening of the ordinary path moves it farther from fine.
    fine = load_fine_labels("planar_oblique")
    coarser = majority_vote_coarse(fine, (4, 4, 4))
    assert coarser.shape == (2, 2, 1)
    coarser_report = run_ordinary_six_load_cases(
        ordinary_elastic_bridge(coarser, sim_name="majority_4x4x4_planar_oblique")
    )
    err_coarser = frobenius_rel(coarser_report["C_eff_mandel"], record.C_fine_mandel)
    assert err_coarser > record.err_coarse_vs_fine > record.err_combo_vs_fine
    assert record.populations["counts"]["fallback"] == 0


def test_multiphase_junction_reports_fallback_counts() -> None:
    combo_fixtures.requires("multiphase_junction", "voigt_fallback")
    pops = voxel_population_report(time_bundle_and_attach("multiphase_junction")["bundle"])
    assert pops["counts"]["fallback"] > 0
    assert pops["fractions"]["fallback"] > 0.0
    assert abs(sum(pops["fractions"].values()) - 1.0) <= 1.0e-15


@pytest.mark.parametrize(
    ("name", "capability"),
    [("planar_oblique", "compact_k"), ("multiphase_junction", "voigt_fallback")],
)
def test_composite_storage_is_compact(name: str, capability: str) -> None:
    combo_fixtures.requires(name, capability)
    bridge = combo_output_bridge(name, ["stress"])
    manager = bridge.domain_manager
    assert dense_full_grid_tangent_shapes(manager) == []
    nx, ny, nz = (int(s) for s in manager._shape)
    assert 0 < compact_composite_nbytes(manager) < nx * ny * nz * 6 * 6 * 8
