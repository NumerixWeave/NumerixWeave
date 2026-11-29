"""Finite composite-boxel physical phase averages and scattered combo diagnostics.

A 2x2x2 lattice carries all three boxel kinds and all four physical phases, so
``<P>_p`` and ``<sigma>_p`` must aggregate pure, pair and Taylor constituents of
the same phase together. Oracles are rebuilt from the flat layout and the host
laws, not read back from the domain objects the production path walks.
"""

# NOTE: no ``from __future__ import annotations`` — ti.template() modules.

from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti
from finite_combo_simdata import (
    DIMS,
    F_BAR,
    attached_manager,
    finite_models,
    finite_simdata,
    four_phases,
)

from ticonstit.CompositeBoxel import finite_phase_gradients
from tifft.domains.composite_boxel_finite_output import (
    FINITE_COMBO_DIAGNOSTIC_FIELDS,
    FINITE_COMBO_INT_SENTINEL,
    FINITE_COMBO_J_SENTINEL,
    PHYSICAL_PHASE_IDS,
    FinitePhaseReconstruction,
    cauchy_from_pk1,
    finite_combo_diagnostics_report,
    format_finite_phase_report,
    recover_finite_physical_phase_fields,
    scatter_finite_combo_diagnostic_fields,
)

RTOL = 1e-10
ATOL = 1e-13

#: flat index → physical phase, for the five pure voxels.
PURE_PHASE_BY_FLAT = {0: 0, 1: 0, 2: 1, 3: 2, 4: 3}
PAIR_FLAT = 5
PAIR_C_PLUS = 0.35
PAIR_NORMAL = (1.0, 0.0, 0.0)
TAYLOR_FLATS = (6, 7)
TAYLOR_FRACTIONS = ((0.4, 0.3, 0.2, 0.1), (0.5, 0.25, 0.25, 0.0))


def _build_all_kinds_lattice():
    phys = four_phases()
    models = finite_models(phys)

    phases = np.zeros(DIMS, dtype=np.int32)
    flat = phases.reshape(-1)
    for flat_idx, phase in PURE_PHASE_BY_FLAT.items():
        flat[flat_idx] = phase
    flat[PAIR_FLAT] = 4  # pair(0, 1)
    flat[list(TAYLOR_FLATS)] = 10

    c_plus = np.zeros(DIMS, dtype=np.float64)
    normals = np.zeros((*DIMS, 3), dtype=np.float64)
    c_plus.reshape(-1)[PAIR_FLAT] = PAIR_C_PLUS
    normals.reshape(-1, 3)[PAIR_FLAT] = PAIR_NORMAL
    fractions = np.zeros((*DIMS, 4), dtype=np.float64)
    fractions[..., 0] = 1.0
    for flat_idx, fracs in zip(TAYLOR_FLATS, TAYLOR_FRACTIONS, strict=True):
        fractions.reshape(-1, 4)[flat_idx] = fracs
    bundle = SimpleNamespace(c_plus=c_plus, normal_xyz=normals, physical_phase_fractions=fractions)

    dm = attached_manager(phys, models, phases, bundle)
    sd = finite_simdata(dm, models)
    uniform = np.zeros((*DIMS, 3, 3), dtype=np.float64)
    uniform[:] = F_BAR
    sd.strain.from_numpy(uniform)
    sd.Calc_Stress(sd.res1, sd.res2)
    ti.sync()

    pair_domain = next(d for d in dm.domains if d.constitutive_kind == "composite_pair")
    return SimpleNamespace(
        sd=sd,
        dm=dm,
        models=models,
        F=uniform,
        pair_domain=pair_domain,
        pair_cache=pair_domain.composite_finite_cache,
    )


@pytest.fixture
def lattice():
    return _build_all_kinds_lattice()


def _independent_phase_reference(lat):
    """Recompute ``⟨P⟩_p`` / ``⟨σ⟩_p`` from the flat layout, not the domains.

    Walks the lattice by flat index using the *test's own* knowledge of what
    sits where, so agreement with the production reconstruction is evidence
    about the aggregation and not about two readings of one data structure.
    """
    laws = [lat.models[p] for p in PHYSICAL_PHASE_IDS]
    pk1 = {p: np.zeros((3, 3)) for p in PHYSICAL_PHASE_IDS}
    pk1_mass = dict.fromkeys(PHYSICAL_PHASE_IDS, 0.0)
    cauchy = {p: np.zeros((3, 3)) for p in PHYSICAL_PHASE_IDS}
    cauchy_mass = dict.fromkeys(PHYSICAL_PHASE_IDS, 0.0)

    def add(p, weight, P, F):
        if weight <= 0.0:
            return
        pk1[p] += weight * P
        pk1_mass[p] += weight
        J = float(np.linalg.det(F))
        cauchy[p] += weight * J * ((P @ F.T) / J)
        cauchy_mass[p] += weight * J

    for _flat_idx, phase in PURE_PHASE_BY_FLAT.items():
        add(phase, 1.0, laws[phase].stress_pk1(F_BAR), F_BAR)

    # Pair boxel: the converged jump the residual pass wrote.
    idx = np.asarray(lat.pair_domain.voxel_indices.to_numpy(), dtype=np.int32)
    slot = int(np.flatnonzero(idx == PAIR_FLAT)[0])
    a = np.asarray(lat.pair_cache.a_cache.to_numpy(), dtype=np.float64)[slot]
    F_p, F_m = finite_phase_gradients(
        F_BAR, a, PAIR_C_PLUS, np.asarray(PAIR_NORMAL, dtype=np.float64)
    )
    add(0, PAIR_C_PLUS, laws[0].stress_pk1(F_p), F_p)
    add(1, 1.0 - PAIR_C_PLUS, laws[1].stress_pk1(F_m), F_m)

    for _flat_idx, fracs in zip(TAYLOR_FLATS, TAYLOR_FRACTIONS, strict=True):
        for p, weight in zip(PHYSICAL_PHASE_IDS, fracs, strict=True):
            add(p, float(weight), laws[p].stress_pk1(F_BAR), F_BAR)

    return pk1, pk1_mass, cauchy, cauchy_mass


def test_phase_pk1_averages_aggregate_pure_pair_and_taylor_boxels(lattice):
    """One reference-volume ``<P>_p`` per physical phase, over all three boxel kinds."""
    lat = lattice
    recon = recover_finite_physical_phase_fields(lat.dm, lat.models, lat.F)
    pk1, pk1_mass, _c, _cm = _independent_phase_reference(lat)

    assert recon.n_pure == len(PURE_PHASE_BY_FLAT)
    assert recon.n_pair == 1
    assert recon.n_taylor == len(TAYLOR_FLATS)

    assert sorted(recon.pk1_averages) == list(PHYSICAL_PHASE_IDS)
    for p in PHYSICAL_PHASE_IDS:
        assert recon.pk1_averages[p] is not None, f"phase {p} has zero mass"
        assert np.all(np.isfinite(recon.pk1_averages[p]))
        assert recon.pk1_mass[p] == pytest.approx(pk1_mass[p], rel=RTOL)
        np.testing.assert_allclose(
            recon.pk1_averages[p], pk1[p] / pk1_mass[p], rtol=RTOL, atol=ATOL
        )

    # Every phase really did draw mass from more than one boxel kind — a
    # pure-only aggregation would still pass a weaker version of this test.
    assert recon.pk1_mass[0] > 1.0 + PAIR_C_PLUS  # pure ×2 + pair⁺ + taylor
    assert recon.pk1_mass[3] > 1.0  # pure ×1 + taylor
    # Self-consistency of the reconstruction against the cached effective P.
    assert recon.pair_mixture_error < 1e-12
    assert recon.taylor_mixture_error < 1e-12


def test_cauchy_averages_use_current_volume_weights(lattice):
    """``sigma = P F^T / J`` per constituent, averaged with ``c_p J^(p)``."""
    lat = lattice
    recon = recover_finite_physical_phase_fields(lat.dm, lat.models, lat.F)
    _p, _pm, cauchy, cauchy_mass = _independent_phase_reference(lat)

    for p in PHYSICAL_PHASE_IDS:
        assert recon.cauchy_averages[p] is not None
        assert recon.cauchy_mass[p] == pytest.approx(cauchy_mass[p], rel=RTOL)
        np.testing.assert_allclose(
            recon.cauchy_averages[p], cauchy[p] / cauchy_mass[p], rtol=RTOL, atol=ATOL
        )

    # The two weight sets are genuinely different measures: J̄ != 1 here, so
    # a current-volume mass that equalled the reference one would mean the
    # Jacobian weight was dropped.
    J_bar = float(np.linalg.det(F_BAR))
    assert J_bar != pytest.approx(1.0, abs=1e-6)
    for p in PHYSICAL_PHASE_IDS:
        assert recon.cauchy_mass[p] != pytest.approx(recon.pk1_mass[p], rel=1e-6)

    # A pair constituent's σ uses ITS OWN F^±, never F̄. Pairing P⁺ with F̄
    # gives a different tensor, so the two cannot be confused silently.
    idx = np.asarray(lat.pair_domain.voxel_indices.to_numpy(), dtype=np.int32)
    slot = int(np.flatnonzero(idx == PAIR_FLAT)[0])
    a = np.asarray(lat.pair_cache.a_cache.to_numpy(), dtype=np.float64)[slot]
    F_p, _F_m = finite_phase_gradients(
        F_BAR, a, PAIR_C_PLUS, np.asarray(PAIR_NORMAL, dtype=np.float64)
    )
    P_p = lat.models[0].stress_pk1(F_p)
    assert not np.allclose(cauchy_from_pk1(P_p, F_p), cauchy_from_pk1(P_p, F_BAR))


def test_cauchy_from_pk1_rejects_an_inadmissible_phase_state():
    """A nonpositive ``J`` here means a caller paired the wrong gradient."""
    with pytest.raises(ValueError, match="finite and positive"):
        cauchy_from_pk1(np.eye(3), -np.eye(3))


def test_scattered_diagnostics_carry_the_frozen_names_and_sentinels(lattice):
    """The scattered views are pair-only, with documented sentinels elsewhere."""
    lat = lattice
    fields = scatter_finite_combo_diagnostic_fields(lat.dm, lat.F)
    assert tuple(fields) == FINITE_COMBO_DIAGNOSTIC_FIELDS

    pair_loc = np.unravel_index(PAIR_FLAT, DIMS)
    non_pair = [f for f in range(8) if f != PAIR_FLAT]

    for name in (
        "combo_local_iterations",
        "combo_backprojection_count",
        "combo_local_converged",
        "combo_failure_reason",
    ):
        flat_view = fields[name].reshape(-1)
        assert np.all(flat_view[non_pair] == FINITE_COMBO_INT_SENTINEL), name
        assert flat_view[PAIR_FLAT] != FINITE_COMBO_INT_SENTINEL, name

    assert fields["combo_local_converged"][pair_loc] == 1
    assert fields["combo_failure_reason"][pair_loc] == 0

    # J^± are recomputed from the converged jump and are strictly positive
    # where a pair lives, and exactly the impossible-value sentinel elsewhere.
    for name in ("combo_J_plus", "combo_J_minus"):
        flat_view = fields[name].reshape(-1)
        assert np.all(flat_view[non_pair] == FINITE_COMBO_J_SENTINEL), name
        assert flat_view[PAIR_FLAT] > 0.0, name

    idx = np.asarray(lat.pair_domain.voxel_indices.to_numpy(), dtype=np.int32)
    slot = int(np.flatnonzero(idx == PAIR_FLAT)[0])
    a = np.asarray(lat.pair_cache.a_cache.to_numpy(), dtype=np.float64)[slot]
    F_p, F_m = finite_phase_gradients(
        F_BAR, a, PAIR_C_PLUS, np.asarray(PAIR_NORMAL, dtype=np.float64)
    )
    assert fields["combo_J_plus"][pair_loc] == pytest.approx(float(np.linalg.det(F_p)), rel=RTOL)
    assert fields["combo_J_minus"][pair_loc] == pytest.approx(float(np.linalg.det(F_m)), rel=RTOL)
    np.testing.assert_allclose(fields["combo_a"].reshape(-1, 3)[PAIR_FLAT], a)
    assert np.all(fields["combo_a"].reshape(-1, 3)[non_pair] == 0.0)

    # Subsetting, and a clear error for an unknown name.
    subset = scatter_finite_combo_diagnostic_fields(lat.dm, lat.F, names=("combo_J_plus",))
    assert list(subset) == ["combo_J_plus"]
    with pytest.raises(KeyError, match="combo_nonsense"):
        scatter_finite_combo_diagnostic_fields(lat.dm, lat.F, names=("combo_nonsense",))


def test_diagnostics_report_carries_populations_and_distributions(lattice):
    """Iterations, projections, ``J^+-``, populations and failure reasons."""
    lat = lattice
    report = finite_combo_diagnostics_report(lat.dm, lat.F, lat.sd)

    assert report.populations == {
        "pure": len(PURE_PHASE_BY_FLAT),
        "pair": 1,
        "multiphase": len(TAYLOR_FLATS),
    }
    assert sum(report.local_iterations.values()) == 1
    assert sum(report.backprojection_counts.values()) == 1
    assert report.failure_reasons == {"none": 1}
    assert report.taylor_failed_reason == "none"
    assert report.J_plus_min > 0.0 and report.J_plus_max > 0.0
    assert report.J_minus_min > 0.0 and report.J_minus_max > 0.0

    assert report.as_dict()["populations"]["multiphase"] == 2

    recon = recover_finite_physical_phase_fields(lat.dm, lat.models, lat.F)
    text = format_finite_phase_report(recon, report)
    assert "phase 0:" in text and "phase 3:" in text


def test_phase_maps_refuse_synthetic_runtime_ids(lattice):
    """Runtime IDs 4-10 are never a phase key, in the maps, the record or the report."""
    lat = lattice
    recon = recover_finite_physical_phase_fields(lat.dm, lat.models, lat.F)
    for mapping in (
        recon.pk1_averages,
        recon.pk1_mass,
        recon.cauchy_averages,
        recon.cauchy_mass,
    ):
        assert sorted(mapping) == [0, 1, 2, 3]

    # The record itself refuses one, so a future caller cannot construct a
    # reconstruction that leaks the runtime partitioning into a report.
    leaked = dict(recon.pk1_averages)
    leaked[4] = np.zeros((3, 3))
    with pytest.raises(ValueError, match="synthetic runtime"):
        FinitePhaseReconstruction(
            pk1_averages=leaked,
            pk1_mass=recon.pk1_mass,
            cauchy_averages=recon.cauchy_averages,
            cauchy_mass=recon.cauchy_mass,
            P_bar=recon.P_bar,
            pair_mixture_error=0.0,
            taylor_mixture_error=0.0,
            n_pure=0,
            n_pair=0,
            n_taylor=0,
        )

    # And no runtime ID appears in the rendered report text either.
    text = format_finite_phase_report(recon)
    for runtime_id in range(4, 11):
        assert f"phase {runtime_id}" not in text


def test_unconverged_pair_boxel_refuses_to_report_a_stale_jump(lattice):
    """``a_cache`` is refreshed only after a successful solve, so it cannot be reported unconverged."""
    lat = lattice
    lat.pair_cache.local_converged.from_numpy(
        np.zeros_like(lat.pair_cache.local_converged.to_numpy())
    )
    with pytest.raises(ValueError, match="stale"):
        recover_finite_physical_phase_fields(lat.dm, lat.models, lat.F)
