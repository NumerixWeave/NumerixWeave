"""Finite-strain composite-boxel lattices with pure, pair and Taylor boxels, solved through SimDataBridge.

Homogeneous lattices reproduce the law's ``P(F̄)`` in every phase average,
contrast lattices replay the cached pair/Taylor tangents in GMRES and recombine
the four phase averages to ``P̄``, and the writer emits only the frozen
``combo_*`` diagnostic names.
"""

# NOTE: no ``from __future__ import annotations`` — ti.template() modules.

import gc
from types import SimpleNamespace

import combo_finite_campaign as CFC
import numpy as np
import pytest
import taichi as ti
import torch

from tifft.domains.composite_boxel_finite_output import (
    FINITE_COMBO_DIAGNOSTIC_FIELDS,
    PHYSICAL_PHASE_IDS,
    finite_combo_diagnostics_report,
    format_finite_phase_report,
    recover_finite_physical_phase_fields,
)

CONTRACT = CFC.load_frozen_finite_contract()
SYNTHETIC_RUNTIME_IDS = tuple(range(4, 11))

_DF_STEP = np.array([[0.02, 0.005, 0.0], [0.0, -0.01, 0.0], [0.0, 0.0, 0.005]], dtype=np.float64)


def _contrast_configs():
    return [
        CFC.neo_hookean_config(0, lam=1.2, mu=0.8),
        CFC.neo_hookean_config(1, lam=2.4, mu=1.6),  # 2x contrast
        CFC.neo_hookean_config(2, lam=0.6, mu=0.4),
        CFC.neo_hookean_config(3, lam=1.8, mu=1.1),
    ]


def _all_kinds_lattice(dims, taylor_fractions):
    """Pure voxels + one pair(0,1) boxel + Taylor boxels, on ``dims``."""
    n = int(np.prod(dims))
    phases = np.zeros(dims, dtype=np.int32)
    flat = phases.reshape(-1)
    pair_flat = n - 3
    taylor_flats = (n - 2, n - 1)
    flat[1] = 1  # a pure phase-1 voxel so phase 1 is not pair-only
    flat[pair_flat] = CFC.PAIR_01_RUNTIME_ID
    flat[list(taylor_flats)] = CFC.TAYLOR_RUNTIME_ID

    c_plus = np.zeros(dims, dtype=np.float64)
    normals = np.zeros((*dims, 3), dtype=np.float64)
    c_plus.reshape(-1)[pair_flat] = 0.4
    normals.reshape(-1, 3)[pair_flat] = (1.0, 1.0, 0.0)
    fractions = np.zeros((*dims, 4), dtype=np.float64)
    fractions[..., 0] = 1.0
    for flat_idx, fracs in zip(taylor_flats, taylor_fractions, strict=True):
        fractions.reshape(-1, 4)[flat_idx] = fracs
    bundle = SimpleNamespace(c_plus=c_plus, normal_xyz=normals, physical_phase_fractions=fractions)
    return phases, bundle, taylor_flats


def _bridge(dims, configs, phases, bundle, tmp_path, sim_name, **kwargs):
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    ti.set_logging_level("critical")
    return CFC.finite_bridge(
        dims,
        configs,
        phases,
        composite_bundle=bundle,
        sim_name=sim_name,
        output_folder=str(tmp_path),
        maxiter=300,
        **kwargs,
    )


def _count_calls(sd, name):
    counter = {"n": 0}
    original = getattr(sd, name)

    def counting(*args):
        counter["n"] += 1
        return original(*args)

    setattr(sd, name, counting)
    return counter


def test_identical_phase_lattice_reproduces_the_analytic_phase_stresses(tmp_path) -> None:
    dims = (2, 2, 2)
    configs = [CFC.neo_hookean_config(i, lam=1.2, mu=0.8) for i in range(4)]
    taylor_fractions = ((0.25, 0.25, 0.25, 0.25), (0.4, 0.3, 0.2, 0.1))
    phases, bundle, taylor_flats = _all_kinds_lattice(dims, taylor_fractions)
    bridge, models = _bridge(dims, configs, phases, bundle, tmp_path, "lattice_identical")

    dF = np.array([[0.05, 0.02, 0.0], [0.01, -0.03, 0.0], [0.0, 0.0, 0.02]], dtype=np.float64)
    out = bridge.mech_step(0, dF, dt=1.0)
    assert out["converged"] is True, out

    F_bar = np.eye(3) + dF
    P_expected = models[0].stress_pk1(F_bar)
    np.testing.assert_allclose(bridge.homogenize_P(), P_expected, rtol=1e-9)
    np.testing.assert_allclose(bridge.homogenize_F(), F_bar, rtol=1e-12)

    sd = bridge._sim_data
    F_field = np.asarray(sd.strain.to_numpy(), dtype=np.float64)
    recon = recover_finite_physical_phase_fields(bridge._dm, models, F_field)
    assert sorted(recon.pk1_averages) == list(PHYSICAL_PHASE_IDS)
    sigma_expected = (P_expected @ F_bar.T) / float(np.linalg.det(F_bar))
    for p in PHYSICAL_PHASE_IDS:
        assert recon.pk1_averages[p] is not None, f"phase {p} has zero mass"
        np.testing.assert_allclose(recon.pk1_averages[p], P_expected, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(recon.cauchy_averages[p], sigma_expected, rtol=1e-9, atol=1e-12)

    # A Taylor boxel's P is Σ c_p P_p(F̄) over its own weights.
    taylor_domain = next(
        d for d in bridge._dm.domains if d.constitutive_kind == "composite_multiphase"
    )
    idx = np.asarray(taylor_domain.voxel_indices.to_numpy(), dtype=np.int32)
    P_cache = np.asarray(taylor_domain.composite_finite_cache.P_cache.to_numpy(), dtype=np.float64)
    flat_fracs = bundle.physical_phase_fractions.reshape(-1, 4)
    assert len(idx) == len(taylor_flats)
    for slot, flat_idx in enumerate(idx):
        hand = sum(
            w * models[p].stress_pk1(F_bar)
            for p, w in zip(PHYSICAL_PHASE_IDS, flat_fracs[int(flat_idx)], strict=True)
        )
        np.testing.assert_allclose(P_cache[slot], hand, rtol=1e-9, atol=1e-12)


def test_contrast_lattice_replays_cached_tangents_and_recombines_phase_averages(
    tmp_path,
) -> None:
    dims = (3, 3, 3)
    taylor_fractions = ((0.4, 0.3, 0.2, 0.1), (0.25, 0.25, 0.3, 0.2))
    phases, bundle, _tf = _all_kinds_lattice(dims, taylor_fractions)
    bridge, models = _bridge(
        dims, _contrast_configs(), phases, bundle, tmp_path, "lattice_contrast"
    )
    sd = bridge._sim_data
    pair_applies = _count_calls(sd, "_apply_C_deps_composite_pair_cache")
    taylor_applies = _count_calls(sd, "_apply_C_deps_composite_multiphase_cache")

    for step in range(2):
        solves_before = sd.composite_pair_solve_launches
        evals_before = sd.composite_taylor_eval_launches
        pair_before, taylor_before = pair_applies["n"], taylor_applies["n"]
        out = bridge.mech_step(step, _DF_STEP, dt=1.0)
        assert out["converged"] is True, f"step {step} failed: {out}"
        assert 0 < out["newton_iterations"] <= 12, out
        # GMRES replays the cached tangents far more often than they are rebuilt.
        assert pair_applies["n"] - pair_before > sd.composite_pair_solve_launches - solves_before
        assert (
            taylor_applies["n"] - taylor_before > sd.composite_taylor_eval_launches - evals_before
        )

    # A burst of pure Krylov actions at the converged state rebuilds nothing.
    solves_before = sd.composite_pair_solve_launches
    evals_before = sd.composite_taylor_eval_launches
    pair_before = pair_applies["n"]
    x = torch.from_numpy(np.random.default_rng(7).standard_normal((*dims, 3, 3))).to(sd.res1.dtype)
    for _ in range(5):
        sd.Apply_C_deps(x, sd.res1, sd.res2)
    ti.sync()
    assert pair_applies["n"] == pair_before + 5
    assert sd.composite_pair_solve_launches == solves_before
    assert sd.composite_taylor_eval_launches == evals_before

    F_field = np.asarray(sd.strain.to_numpy(), dtype=np.float64)
    recon = recover_finite_physical_phase_fields(bridge._dm, models, F_field)
    assert recon.n_pure > 0 and recon.n_pair > 0 and recon.n_taylor > 0
    for p in PHYSICAL_PHASE_IDS:
        assert recon.pk1_averages[p] is not None, f"phase {p} has zero mass"
        assert np.all(np.isfinite(recon.pk1_averages[p]))
        assert np.all(np.isfinite(recon.cauchy_averages[p]))

    # Reference-volume identity: Σ_p m_p ⟨P⟩_p / Σ_p m_p = P̄, with Σ_p m_p = N.
    total_mass = sum(recon.pk1_mass[p] for p in PHYSICAL_PHASE_IDS)
    assert total_mass == pytest.approx(float(np.prod(dims)), rel=1e-12)
    recombined = (
        sum(recon.pk1_mass[p] * recon.pk1_averages[p] for p in PHYSICAL_PHASE_IDS) / total_mass
    )
    np.testing.assert_allclose(recombined, recon.P_bar, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(recombined, bridge.homogenize_P(), rtol=1e-8)
    assert recon.pair_mixture_error < 1e-11
    assert recon.taylor_mixture_error < 1e-11

    report = finite_combo_diagnostics_report(bridge._dm, F_field, sd)
    assert report.populations["pair"] > 0
    assert report.populations["multiphase"] > 0
    assert report.failure_reasons == {"none": report.populations["pair"]}
    assert report.J_plus_min > 0.0 and report.J_minus_min > 0.0

    # No synthetic runtime ID reaches a phase table or the rendered report.
    for mapping in (recon.pk1_averages, recon.cauchy_averages, recon.pk1_mass):
        assert sorted(mapping) == list(PHYSICAL_PHASE_IDS)
    text = format_finite_phase_report(recon, report)
    for runtime_id in SYNTHETIC_RUNTIME_IDS:
        assert f"phase {runtime_id}" not in text


def test_output_writer_keys_match_the_frozen_diagnostic_contract(tmp_path) -> None:
    output_fields = CONTRACT.OUTPUT_DIAGNOSTIC_FIELDS
    assert output_fields == FINITE_COMBO_DIAGNOSTIC_FIELDS
    assert not set(output_fields) & set(CONTRACT.PAIR_DOMAIN_FIELDS)

    dims = (2, 2, 2)
    taylor_fractions = ((0.25, 0.25, 0.25, 0.25), (0.4, 0.3, 0.2, 0.1))
    phases, bundle, _tf = _all_kinds_lattice(dims, taylor_fractions)
    bridge, _models = _bridge(
        dims,
        _contrast_configs(),
        phases,
        bundle,
        tmp_path,
        "lattice_writer_keys",
        output_field_names=output_fields,
    )
    bridge.mech_step(0, _DF_STEP, dt=1.0)

    snapshot = bridge.field_provider(0)
    assert set(snapshot) == set(output_fields)
    for name, view in snapshot.items():
        arr = np.asarray(view)
        assert arr.shape[:3] == dims, name
        assert np.all(np.isfinite(arr)), name
        assert name.startswith("combo_"), name
        for runtime_id in SYNTHETIC_RUNTIME_IDS:
            assert str(runtime_id) not in name
        for internal in ("plus_id", "minus_id", "runtime", "slot"):
            assert internal not in name

    bridge._formulation = "small_strain"
    with pytest.raises(KeyError, match="finite-strain composite-boxel"):
        bridge.field_provider(0)
