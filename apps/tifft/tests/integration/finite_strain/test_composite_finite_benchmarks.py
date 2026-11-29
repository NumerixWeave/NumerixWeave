"""Finite-strain ComBo against fine binary references: planar laminate, spherical inclusion, four-phase RVE, paper pure shear.

A resolved laminate and an all-pair ComBo lattice both reproduce
``eval_composite_pair``; on curved and four-phase geometries coarse ComBo
beats majority-vote coarsening against the fine reference and keeps the fine
volume fractions exactly.
"""

# NOTE: no ``from __future__ import annotations`` — ti.template() modules.

import gc

import combo_finite_campaign as CFC
import numpy as np
import pytest
import taichi as ti

from ticonstit.CompositeBoxel import eval_composite_pair
from ticonstit.HyperElasticNeoHookeanLogJ import HyperElasticNeoHookeanLogJ
from tifft.domains.composite_boxel_finite_output import (
    PHYSICAL_PHASE_IDS,
    finite_combo_diagnostics_report,
    recover_finite_physical_phase_fields,
)

CONTRACT = CFC.load_frozen_finite_contract()

# The FFT outer Newton stops at rtol=1e-8; 1e-9 relative is the tight end of
# what a converged lattice can claim against an algebraic oracle.
RTOL = 1.0e-9
ATOL = 1.0e-11

# 4x contrast, well inside the admissible range (no back-projection needed).
LAM_PLUS, MU_PLUS = 1.0, 1.0
LAM_MINUS, MU_MINUS = 4.0, 2.0

_LAMINATE_dF = np.array([[0.06, 0.02, 0.0], [0.01, -0.04, 0.0], [0.0, 0.0, 0.03]], dtype=np.float64)
_FOUR_PHASE_dF = np.array(
    [[0.05, 0.015, 0.0], [0.008, -0.03, 0.0], [0.0, 0.0, 0.02]], dtype=np.float64
)


def _two_phase_configs():
    return [
        CFC.neo_hookean_config(0, lam=LAM_PLUS, mu=MU_PLUS),
        CFC.neo_hookean_config(1, lam=LAM_MINUS, mu=MU_MINUS),
        CFC.neo_hookean_config(2, lam=0.6, mu=0.4),
        CFC.neo_hookean_config(3, lam=1.8, mu=1.1),
    ]


def _two_phase_laws():
    return (
        HyperElasticNeoHookeanLogJ(LAM_PLUS, MU_PLUS),
        HyperElasticNeoHookeanLogJ(LAM_MINUS, MU_MINUS),
    )


def _fresh_runtime():
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    ti.set_logging_level("critical")


def _report(bridge):
    sd = bridge._sim_data
    return finite_combo_diagnostics_report(
        bridge._dm, np.asarray(sd.strain.to_numpy(), dtype=np.float64), sd
    )


# c⁺ = 1/2 is an oracle but not a discriminator (a plus/minus swap is invisible there).
@pytest.mark.parametrize("c_plus", [0.25, 0.75])
def test_resolved_fine_laminate_reproduces_the_local_pair_solve(c_plus, tmp_path) -> None:
    _fresh_runtime()
    law_plus, law_minus = _two_phase_laws()
    normal = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    F_bar = np.eye(3) + _LAMINATE_dF
    local = eval_composite_pair(F_bar, c_plus, normal, None, law_plus, law_minus)
    assert local.converged, local.failure_reason
    assert local.J_plus > 0.0 and local.J_minus > 0.0

    # 8 voxels along x resolve c⁺ ∈ {1/4, 3/4} exactly.
    dims = (8, 2, 2)
    labels = CFC.laminate_labels(dims, c_plus, axis=0)
    bridge, _models = CFC.finite_bridge(
        dims,
        _two_phase_configs(),
        labels,
        sim_name=f"fine_laminate_{c_plus}",
        output_folder=str(tmp_path),
    )
    out = bridge.mech_step(0, _LAMINATE_dF, dt=1.0)
    assert out["converged"] is True, out
    np.testing.assert_allclose(bridge.homogenize_F(), F_bar, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(bridge.homogenize_P(), local.P_eff, rtol=RTOL, atol=ATOL)

    F_field = CFC.per_voxel_f(bridge)
    P_field = CFC.per_voxel_pk1(bridge)
    plus_mask, minus_mask = labels == 0, labels == 1
    for field, mask, expected in (
        (F_field, plus_mask, local.F_plus),
        (F_field, minus_mask, local.F_minus),
        (P_field, plus_mask, local.P_plus),
        (P_field, minus_mask, local.P_minus),
    ):
        actual = field[mask]
        np.testing.assert_allclose(
            actual, np.broadcast_to(expected, actual.shape), rtol=RTOL, atol=ATOL
        )
    traction_jump = (P_field[plus_mask][0] - P_field[minus_mask][0]) @ normal
    assert float(np.linalg.norm(traction_jump)) < 1e-9, traction_jump


@pytest.mark.parametrize("c_plus", [0.25, 0.75])
def test_coarse_combo_pair_lattice_matches_the_analytic_laminate(c_plus, tmp_path) -> None:
    _fresh_runtime()
    law_plus, law_minus = _two_phase_laws()
    normal = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    F_bar = np.eye(3) + _LAMINATE_dF
    local = eval_composite_pair(F_bar, c_plus, normal, None, law_plus, law_minus)
    assert local.converged

    dims = (2, 2, 2)
    phases, bundle = CFC.uniform_pair_lattice(dims, c_plus, normal)
    bridge, _models = CFC.finite_bridge(
        dims,
        _two_phase_configs(),
        phases,
        composite_bundle=bundle,
        sim_name=f"combo_laminate_{c_plus}",
        output_folder=str(tmp_path),
    )
    out = bridge.mech_step(0, _LAMINATE_dF, dt=1.0)
    assert out["converged"] is True, out
    np.testing.assert_allclose(bridge.homogenize_P(), local.P_eff, rtol=RTOL, atol=ATOL)

    report = _report(bridge)
    assert report.populations["pair"] == int(np.prod(dims))
    assert report.populations["multiphase"] == 0
    assert report.failure_reasons == {"none": report.populations["pair"]}
    np.testing.assert_allclose(report.J_plus_min, local.J_plus, rtol=RTOL)
    np.testing.assert_allclose(report.J_minus_min, local.J_minus, rtol=RTOL)

    # Majority vote collapses the boxel to one phase and loses the interface.
    majority_law = law_plus if c_plus > 0.5 else law_minus
    err_combo = CFC.frobenius_rel(bridge.homogenize_P(), local.P_eff)
    err_majority = CFC.frobenius_rel(majority_law.stress_pk1(F_bar), local.P_eff)
    assert err_combo < err_majority, f"err_combo={err_combo:.3e} err_majority={err_majority:.3e}"


def test_spherical_inclusion_combo_beats_majority_inside_the_documented_band(tmp_path) -> None:
    _fresh_runtime()
    fine_dims = (12, 12, 12)
    block = (3, 3, 3)
    configs = _two_phase_configs()
    fine_labels = CFC.sphere_labels(fine_dims, 0.3)
    volume_fraction = float(np.count_nonzero(fine_labels == 1)) / fine_labels.size
    assert 0.05 < volume_fraction < 0.30, volume_fraction
    dF = np.array([[0.04, 0.01, 0.0], [0.005, -0.02, 0.0], [0.0, 0.0, 0.015]], dtype=np.float64)

    def _solve(labels, sim_name, bundle=None):
        bridge, _models = CFC.finite_bridge(
            labels.shape,
            configs,
            labels,
            composite_bundle=bundle,
            sim_name=sim_name,
            output_folder=str(tmp_path),
        )
        out = bridge.mech_step(0, dF, dt=1.0)
        assert out["converged"] is True, (sim_name, out)
        return bridge

    P_fine = _solve(fine_labels, "sphere_fine").homogenize_P()
    coarse_labels = CFC.majority_vote_coarse(fine_labels, block)
    P_coarse = _solve(coarse_labels, "sphere_majority").homogenize_P()
    runtime, bundle = CFC.sphere_combo_bundle(fine_labels, block)
    assert coarse_labels.shape == runtime.shape
    n_pair = int(np.count_nonzero(runtime == CFC.PAIR_01_RUNTIME_ID))
    assert n_pair > 0, "the sphere produced no pair boxels"
    combo_bridge = _solve(runtime, "sphere_combo", bundle=bundle)

    err_coarse = CFC.frobenius_rel(P_coarse, P_fine)
    err_combo = CFC.frobenius_rel(combo_bridge.homogenize_P(), P_fine)
    assert err_combo < err_coarse, f"err_combo={err_combo:.3e} err_majority={err_coarse:.3e}"
    assert err_combo <= CFC.SPHERE_TOLERANCE_BAND
    report = _report(combo_bridge)
    assert report.populations["pair"] == n_pair
    assert report.failure_reasons == {"none": n_pair}
    assert report.J_plus_min > 0.0 and report.J_minus_min > 0.0


def test_paper_pure_shear_lattice_matches_the_frozen_fixture_local_solve(tmp_path) -> None:
    CONTRACT.requires("pure_shear_paper", "isochoric_macro_J")
    record = CONTRACT.load_expected("pure_shear_paper")
    F_bar = CONTRACT.f_bar(record)
    inputs = record["inputs"]
    derived = record["derived"]
    c_plus = float(inputs["c_plus"])
    normal_raw = np.asarray(inputs["normal_raw_xyz"], dtype=np.float64)
    mat_plus, mat_minus = inputs["material_plus"], inputs["material_minus"]
    assert mat_plus["parameterization"] == mat_minus["parameterization"] == "lame"
    law_plus = HyperElasticNeoHookeanLogJ(float(mat_plus["lam"]), float(mat_plus["mu"]))
    law_minus = HyperElasticNeoHookeanLogJ(float(mat_minus["lam"]), float(mat_minus["mu"]))

    assert float(np.linalg.det(F_bar)) == pytest.approx(float(derived["J_bar"]), rel=0.0, abs=1e-15)
    assert max(
        law_plus.reference_stress_scale(), law_minus.reference_stress_scale()
    ) == pytest.approx(float(derived["sigma0_pair"]))
    np.testing.assert_allclose(
        normal_raw / np.linalg.norm(normal_raw), CONTRACT.unit_normal(record), rtol=0.0, atol=1e-15
    )

    _fresh_runtime()
    local = eval_composite_pair(
        F_bar, c_plus, normal_raw, None, law_plus, law_minus, record["local_solver_options"]
    )
    assert local.converged, local
    assert local.J_plus > 0.0 and local.J_minus > 0.0

    configs = [
        CFC.neo_hookean_config(0, lam=float(mat_plus["lam"]), mu=float(mat_plus["mu"])),
        CFC.neo_hookean_config(1, lam=float(mat_minus["lam"]), mu=float(mat_minus["mu"])),
        CFC.neo_hookean_config(2, lam=0.6, mu=0.4),
        CFC.neo_hookean_config(3, lam=1.8, mu=1.1),
    ]
    dims = (2, 2, 2)
    phases, bundle = CFC.uniform_pair_lattice(dims, c_plus, normal_raw)
    bridge, _models = CFC.finite_bridge(
        dims,
        configs,
        phases,
        composite_bundle=bundle,
        sim_name="paper_pure_shear",
        output_folder=str(tmp_path),
    )
    out = bridge.mech_step(0, F_bar - np.eye(3), dt=1.0)
    assert out["converged"] is True, out
    np.testing.assert_allclose(bridge.homogenize_F(), F_bar, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(bridge.homogenize_P(), local.P_eff, rtol=RTOL, atol=ATOL)
    report = _report(bridge)
    assert report.J_plus_min > 0.0 and report.J_minus_min > 0.0


# ---------------------------------------------------------------------------
# Four-phase RVE (``four_phase_slabs``): fine 8×6×4 vs coarse 4×3×2 ordinary vs ComBo
# ---------------------------------------------------------------------------


def _rms(errors):
    return float(np.sqrt(np.mean([errors[p] ** 2 for p in PHYSICAL_PHASE_IDS])))


def test_four_phase_coarse_combo_beats_coarse_ordinary_against_the_fine_reference(
    tmp_path,
) -> None:
    _fresh_runtime()
    record = CFC.run_four_phase_finite_campaign(_FOUR_PHASE_dF, tmp_path=str(tmp_path))
    assert (record.fine_shape, record.coarse_shape, record.block_shape) == (
        (8, 6, 4),
        (4, 3, 2),
        (2, 2, 2),
    )
    assert record.err_combo_vs_fine < record.err_coarse_vs_fine
    assert _rms(record.phase_err_combo) < _rms(record.phase_err_coarse)
    # The phase majority vote serves worst must improve. (Phase 0, mostly pure
    # blocks, is slightly worse under ComBo — a uniform per-phase win is not claimed.)
    worst = max(PHYSICAL_PHASE_IDS, key=lambda p: record.phase_err_coarse[p])
    assert record.phase_margin(worst) > 0.0

    for key in ("fine", "coarse_ordinary", "coarse_combo"):
        assert record.newton_iterations[key] > 0
        assert record.krylov_iterations[key] is not None and record.krylov_iterations[key] > 0
        assert record.residuals[key] < 1e-8
    for stats in (record.cauchy_fine, record.cauchy_coarse, record.cauchy_combo):
        assert stats["J_min"] > 0.0
        assert np.isfinite(stats["sigma_von_mises_max"])
    assert record.populations["pair"] > 0
    assert record.local_iterations["n_pair"] == record.populations["pair"]
    assert record.diagnostics["failure_reasons"] == {"none": record.populations["pair"]}
    assert record.diagnostics["J_plus_min"] > 0.0
    assert record.diagnostics["J_minus_min"] > 0.0
    assert record.diagnostics["taylor_failed_reason"] == "none"
    for p in PHYSICAL_PHASE_IDS:
        assert np.all(np.isfinite(record.phase_averages_combo[p]))


def test_four_phase_combo_phase_masses_are_the_exact_fine_volume_fractions(tmp_path) -> None:
    from tiprpo.pre.microstructure.composite_boxel_bundle import (
        assemble_composite_boxel_bundle,
    )

    _fresh_runtime()
    fine = CFC.load_fine_labels("four_phase_slabs")
    params = CFC.params_for_fixture("four_phase_slabs")
    coarse = CFC.majority_vote_coarse(fine, tuple(int(s) for s in params.block_shape))
    bundle = assemble_composite_boxel_bundle(params)
    bridge, models = CFC.finite_bridge(
        tuple(int(s) for s in bundle.coarse_shape_xyz),
        CFC.four_neo_hookean(),
        bundle.runtime_material_id,
        composite_bundle=bundle,
        sim_name="four_phase_masses",
        output_folder=str(tmp_path),
    )
    assert bridge.mech_step(0, _FOUR_PHASE_dF, dt=1.0)["converged"] is True
    F_state = np.asarray(bridge._sim_data.strain.to_numpy(), dtype=np.float64)
    recon = recover_finite_physical_phase_fields(bridge._dm, models, F_state)

    n_fine, n_coarse = float(fine.size), float(coarse.size)
    lost = 0.0
    for p in PHYSICAL_PHASE_IDS:
        fine_fraction = float(np.count_nonzero(fine == p)) / n_fine
        assert recon.pk1_mass[p] / n_coarse == pytest.approx(fine_fraction, rel=1e-12, abs=1e-14)
        lost = max(lost, abs(float(np.count_nonzero(coarse == p)) / n_coarse - fine_fraction))
    # Majority vote genuinely loses a volume fraction, so the geometry discriminates.
    assert lost > 1e-3
    assert recon.pair_mixture_error < 1e-11
