"""Finite-strain composite pair local solve on a live lattice: warm-start cache and failure rejection.

``a_cache`` is a warm start, never history (path independence, fewer local
steps, poisoned seeds reset to zero); a failed local solve rejects the step
with the frozen reason code and first failing voxel, rolls the state back
and never continues as NaN.
"""

# NOTE: no ``from __future__ import annotations`` — ti.template() modules.

import gc
from types import SimpleNamespace

import combo_finite_campaign as CFC
import numpy as np
import pytest
import taichi as ti

from ticonstit.CompositeBoxel import (
    FINITE_LOCAL_FAILURE_REASONS,
    eval_composite_pair,
)
from ticonstit.HyperElasticNeoHookeanLogJ import HyperElasticNeoHookeanLogJ
from tifft.domains.composite_boxel_finite_output import (
    finite_combo_diagnostics_report,
)
from tifft.SimManager.SimData import _COMPOSITE_NO_FAILURE


def _init():
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    ti.set_logging_level("critical")


def _pair_domain(bridge):
    matches = [d for d in bridge._dm.domains if d.constitutive_kind == "composite_pair"]
    assert len(matches) == 1, f"expected exactly one pair domain, got {len(matches)}"
    return matches[0]


def _pair_bundle(dims, phases, pair_flats, c_values, normal_cycle):
    c_plus = np.zeros(dims, dtype=np.float64)
    c_plus.reshape(-1)[list(pair_flats)] = c_values
    normals = np.zeros((*dims, 3), dtype=np.float64)
    for slot, flat_idx in enumerate(pair_flats):
        normals.reshape(-1, 3)[flat_idx] = normal_cycle[slot % len(normal_cycle)]
    fractions = np.zeros((*dims, 4), dtype=np.float64)
    fractions[..., 0] = 1.0
    flat_fractions = fractions.reshape(-1, 4)
    flat_fractions[phases.reshape(-1) == 1] = (0.0, 1.0, 0.0, 0.0)
    for flat_idx in pair_flats:
        c = float(c_plus.reshape(-1)[flat_idx])
        flat_fractions[flat_idx] = (c, 1.0 - c, 0.0, 0.0)
    return SimpleNamespace(
        c_plus=c_plus,
        normal_xyz=normals,
        physical_phase_fractions=fractions,
        coarse_shape_xyz=dims,
        runtime_material_id=phases,
    )


# ---------------------------------------------------------------------------
# Warm-start cache on a 3×3×3 pure-0 / pure-1 / pair(0,1) lattice
# ---------------------------------------------------------------------------

#: Primary ramp ``dF`` and a non-proportional detour ``dG``.
dF = np.array([[0.04, 0.012, 0.0], [0.006, -0.025, 0.0], [0.0, 0.0, 0.015]], dtype=np.float64)
dG = np.array([[0.0, 0.0, 0.018], [0.0, 0.02, 0.0], [0.011, 0.0, -0.008]], dtype=np.float64)

#: Cumulative macro states ``F̄₁, I+2dF, F̄₁, F̄₁+dG, F̄₁``.
LOAD_PATH = (dF, dF, -dF, dG, -dG)
REVISIT_STEPS = (0, 2, 4)

PAIR_FLATS = (2, 6, 11, 17, 20, 25)
PHASE1_FLATS = (1, 5, 9, 14, 19, 23, 26)


def _graded_bridge(sim_name, tmp_path):
    """3×3×3 so the FFT correction is real (on 2×2×2 every non-DC mode is Nyquist)."""
    dims = (3, 3, 3)
    phases = np.zeros(dims, dtype=np.int32)
    phases.reshape(-1)[list(PHASE1_FLATS)] = 1
    phases.reshape(-1)[list(PAIR_FLATS)] = CFC.PAIR_01_RUNTIME_ID
    bundle = _pair_bundle(
        dims,
        phases,
        PAIR_FLATS,
        (0.30, 0.62, 0.21, 0.47, 0.71, 0.44),
        ((1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (2.0, 1.0, 2.0)),
    )
    configs = [
        CFC.neo_hookean_config(0, lam=1.0, mu=1.0),
        CFC.neo_hookean_config(1, lam=4.0, mu=2.0),
        CFC.neo_hookean_config(2, lam=0.6, mu=0.4),
        CFC.neo_hookean_config(3, lam=1.8, mu=1.1),
    ]
    bridge, _models = CFC.finite_bridge(
        dims,
        configs,
        phases,
        composite_bundle=bundle,
        sim_name=sim_name,
        output_folder=str(tmp_path),
    )
    return bridge


def _snapshot(bridge):
    cache = _pair_domain(bridge).composite_finite_cache
    return {
        "P_bar": bridge.homogenize_P(),
        "F": CFC.per_voxel_f(bridge),
        "P": CFC.per_voxel_pk1(bridge),
        "a": np.asarray(cache.a_cache.to_numpy(), dtype=np.float64),
        "converged": np.asarray(cache.local_converged.to_numpy(), dtype=np.int32),
        "reason": np.asarray(cache.failure_reason.to_numpy(), dtype=np.int32),
    }


def test_load_path_with_unloading_is_path_independent(tmp_path) -> None:
    _init()
    bridge = _graded_bridge("load_path", tmp_path)
    snapshots = {}
    for step, increment in enumerate(LOAD_PATH):
        out = bridge.mech_step(step, increment, dt=1.0)
        assert out["converged"] is True, f"path step {step} failed: {out}"
        snapshots[step] = _snapshot(bridge)

    F_bar_1 = np.eye(3) + dF
    for step in REVISIT_STEPS:
        np.testing.assert_allclose(
            snapshots[step]["F"].mean(axis=(0, 1, 2)), F_bar_1, rtol=1e-10, atol=1e-12
        )
    # The local F is genuinely non-uniform, so path independence is not vacuous.
    for step in (0, 1, 3):
        per_voxel = snapshots[step]["F"].reshape(-1, 3, 3)
        assert float(np.max(per_voxel.max(axis=0) - per_voxel.min(axis=0))) > 1e-4
    assert not np.allclose(snapshots[3]["P_bar"], snapshots[0]["P_bar"], rtol=1e-4, atol=1e-6)
    assert not np.allclose(snapshots[1]["P_bar"], snapshots[0]["P_bar"], rtol=1e-4, atol=1e-6)

    cold_bridge = _graded_bridge("load_path_cold", tmp_path)
    assert cold_bridge.mech_step(0, dF, dt=1.0)["converged"] is True
    cold = _snapshot(cold_bridge)
    for step in REVISIT_STEPS:
        warm = snapshots[step]
        label = f"revisit at step {step}"
        for key in ("P_bar", "F", "P"):
            np.testing.assert_allclose(warm[key], cold[key], rtol=1e-8, atol=1e-10, err_msg=label)
        np.testing.assert_allclose(warm["a"], cold["a"], rtol=1e-7, atol=1e-10, err_msg=label)
        assert warm["converged"].tolist() == cold["converged"].tolist()
        assert warm["reason"].tolist() == [0] * warm["reason"].size


def test_warm_seed_costs_fewer_local_newton_steps_and_lands_on_the_same_jump(tmp_path) -> None:
    _init()
    bridge = _graded_bridge("load_path_warm_cold", tmp_path)
    assert bridge.mech_step(0, dF, dt=1.0)["converged"] is True
    sd = bridge._sim_data
    cache = _pair_domain(bridge).composite_finite_cache

    cache.a_cache.fill(0.0)
    sd.Calc_Stress(sd.res1, sd.res2)
    ti.sync()
    cold_iters = int(np.asarray(cache.local_iterations.to_numpy()).sum())
    cold_a = np.asarray(cache.a_cache.to_numpy(), dtype=np.float64).copy()
    cold_P = np.asarray(cache.P_cache.to_numpy(), dtype=np.float64).copy()
    assert sd.local_constitutive_failed[None] == 0
    assert cache.local_converged.to_numpy().tolist() == [1] * cache.a_cache.shape[0]

    sd.Calc_Stress(sd.res1, sd.res2)
    ti.sync()
    warm_iters = int(np.asarray(cache.local_iterations.to_numpy()).sum())

    assert cold_iters > 0
    assert warm_iters < cold_iters, f"cold={cold_iters} warm={warm_iters}"
    np.testing.assert_allclose(cache.a_cache.to_numpy(), cold_a, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(cache.P_cache.to_numpy(), cold_P, rtol=1e-9, atol=1e-12)


def test_inadmissible_stale_seed_resets_to_zero_instead_of_poisoning_the_solve(tmp_path) -> None:
    _init()
    bridge = _graded_bridge("load_path_poison", tmp_path)
    assert bridge.mech_step(0, dF, dt=1.0)["converged"] is True
    sd = bridge._sim_data
    cache = _pair_domain(bridge).composite_finite_cache
    n_slots = cache.a_cache.shape[0]
    assert n_slots >= 4, n_slots

    clean_a = np.asarray(cache.a_cache.to_numpy(), dtype=np.float64).copy()
    clean_P = np.asarray(cache.P_cache.to_numpy(), dtype=np.float64).copy()
    clean_K4 = np.asarray(cache.K4_cache.to_numpy(), dtype=np.float64).copy()

    poisoned = clean_a.copy()
    poisoned[0] = (1.0e6, -2.0e6, 5.0e5)  # far outside (β_min, β_max)
    poisoned[1] = (np.nan, 0.0, 0.0)
    poisoned[2] = (np.inf, -np.inf, 0.0)
    poisoned[3] = -clean_a[3] * 1.0e4
    cache.a_cache.from_numpy(poisoned)
    ti.sync()
    sd.Calc_Stress(sd.res1, sd.res2)
    ti.sync()

    assert sd.local_constitutive_failed[None] == 0
    assert cache.local_converged.to_numpy().tolist() == [1] * n_slots
    assert cache.failure_reason.to_numpy().tolist() == [0] * n_slots
    np.testing.assert_allclose(cache.a_cache.to_numpy(), clean_a, rtol=1e-8, atol=1e-11)
    np.testing.assert_allclose(cache.P_cache.to_numpy(), clean_P, rtol=1e-8, atol=1e-11)
    np.testing.assert_allclose(cache.K4_cache.to_numpy(), clean_K4, rtol=1e-7, atol=1e-10)

    # A subsequent macro step still lands on the cold-start answer.
    assert bridge.mech_step(1, dG, dt=1.0)["converged"] is True
    cold_bridge = _graded_bridge("load_path_poison_cold", tmp_path)
    assert cold_bridge.mech_step(0, dF + dG, dt=1.0)["converged"] is True
    np.testing.assert_allclose(
        bridge.homogenize_P(), cold_bridge.homogenize_P(), rtol=1e-8, atol=1e-10
    )


# ---------------------------------------------------------------------------
# Failure rejection on a 2×2×2 pure-0 + three pair(0,1) lattice
# ---------------------------------------------------------------------------

#: Far from the zero seed, so one capped local Newton step cannot converge.
HARD_dF = np.array([[0.12, 0.04, 0.0], [0.02, -0.08, 0.0], [0.0, 0.0, 0.05]], dtype=np.float64)

#: 8x stiffness contrast between the two phases the pair boxels mix.
_TWO_PHASE_EN = ((50.0, 0.20), (400.0, 0.35))
_FAIL_PAIR_FLATS = (2, 5, 7)
_FAIL_C_PLUS = (0.35, 0.5, 0.65)
_FAIL_NORMALS = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0))


def _failure_bridge(sim_name, tmp_path, local_solver=None):
    """2×2×2: every non-DC mode is Nyquist, so each boxel sees exactly F̄."""
    dims = (2, 2, 2)
    phases = np.zeros(dims, dtype=np.int32)
    phases.reshape(-1)[list(_FAIL_PAIR_FLATS)] = CFC.PAIR_01_RUNTIME_ID
    bundle = _pair_bundle(dims, phases, _FAIL_PAIR_FLATS, _FAIL_C_PLUS, _FAIL_NORMALS)
    configs = [
        CFC.neo_hookean_config(0, E=_TWO_PHASE_EN[0][0], nu=_TWO_PHASE_EN[0][1]),
        CFC.neo_hookean_config(1, E=_TWO_PHASE_EN[1][0], nu=_TWO_PHASE_EN[1][1]),
        CFC.neo_hookean_config(2, lam=0.6, mu=0.4),
        CFC.neo_hookean_config(3, lam=1.8, mu=1.1),
    ]
    bridge, _models = CFC.finite_bridge(
        dims,
        configs,
        phases,
        composite_bundle=bundle,
        sim_name=sim_name,
        output_folder=str(tmp_path),
        local_solver=local_solver,
    )
    return bridge


def _as_numpy(carrier):
    """Host copy of a residual carrier (taichi field or torch tensor)."""
    if hasattr(carrier, "to_numpy"):
        return np.asarray(carrier.to_numpy(), dtype=np.float64)
    return np.asarray(carrier.detach().cpu().numpy(), dtype=np.float64)


def test_exhausted_local_newton_rejects_the_step_with_the_max_iter_code(tmp_path) -> None:
    _init()
    capped_opts = {"max_iter": 1, "rel_tol": 1.0e-14, "abs_tol": 0.0}
    # Host reference: every pair boxel needs more than one local step at this F̄.
    law_plus = HyperElasticNeoHookeanLogJ.from_E_nu(*_TWO_PHASE_EN[0])
    law_minus = HyperElasticNeoHookeanLogJ.from_E_nu(*_TWO_PHASE_EN[1])
    F_bar = np.eye(3) + HARD_dF
    for c, n in zip(_FAIL_C_PLUS, _FAIL_NORMALS, strict=True):
        default = eval_composite_pair(F_bar, c, n, None, law_plus, law_minus)
        capped = eval_composite_pair(F_bar, c, n, None, law_plus, law_minus, capped_opts)
        assert default.converged and default.iterations > 1
        assert not capped.converged
        assert capped.failure_reason == FINITE_LOCAL_FAILURE_REASONS["max_iter"]

    control_bridge = _failure_bridge("failure_control", tmp_path)
    assert control_bridge.mech_step(0, HARD_dF, dt=1.0)["converged"] is True
    control_F = CFC.per_voxel_f(control_bridge).reshape(-1, 3, 3)
    np.testing.assert_allclose(
        control_F, np.broadcast_to(F_bar, control_F.shape), rtol=1e-12, atol=1e-14
    )

    bridge = _failure_bridge("failure_max_iter", tmp_path, local_solver=capped_opts)
    sd = bridge._sim_data
    cache = _pair_domain(bridge).composite_finite_cache
    before = {
        "P": CFC.per_voxel_pk1(bridge).copy(),
        "F": CFC.per_voxel_f(bridge).copy(),
        "strain": np.asarray(sd.strain.to_numpy(), dtype=np.float64).copy(),
    }

    with pytest.warns(RuntimeWarning, match="local_constitutive_failed"):
        result = bridge.mech_step(0, HARD_dF, dt=1.0)

    assert result["converged"] is False, result
    assert {"converged", "newton_iterations", "residual", "applied_strain_norm"} <= set(result)
    # The reason code and voxel live on SimData and the report, not in the result.
    assert "failure_reason" not in result
    assert "voxel" not in result

    assert sd.local_constitutive_failed[None] == 1
    failed_voxel = int(sd.composite_failed_voxel[None])
    assert failed_voxel == min(_FAIL_PAIR_FLATS), "records the first failing flat index"
    reasons = np.asarray(cache.failure_reason.to_numpy(), dtype=np.int32).tolist()
    converged_flags = np.asarray(cache.local_converged.to_numpy(), dtype=np.int32)
    assert FINITE_LOCAL_FAILURE_REASONS["max_iter"] in reasons
    assert set(reasons) <= {
        FINITE_LOCAL_FAILURE_REASONS["none"],
        FINITE_LOCAL_FAILURE_REASONS["max_iter"],
    }
    for slot, reason in enumerate(reasons):
        if reason == FINITE_LOCAL_FAILURE_REASONS["max_iter"]:
            assert converged_flags[slot] == 0

    report = finite_combo_diagnostics_report(
        bridge._dm, np.asarray(sd.strain.to_numpy(), dtype=np.float64), sd
    )
    assert report.failure_reasons.get("max_iter", 0) > 0, report.as_dict()

    # Failed slots carry exact zeros, never NaN.
    P_cache = np.asarray(cache.P_cache.to_numpy(), dtype=np.float64)
    K4_cache = np.asarray(cache.K4_cache.to_numpy(), dtype=np.float64)
    assert np.all(np.isfinite(P_cache)) and np.all(np.isfinite(K4_cache))
    for slot, reason in enumerate(reasons):
        if reason != FINITE_LOCAL_FAILURE_REASONS["none"]:
            np.testing.assert_array_equal(P_cache[slot], np.zeros((3, 3)))
            np.testing.assert_array_equal(K4_cache[slot], np.zeros((9, 9)))

    # Rollback: the accepted state never saw the rejected step.
    np.testing.assert_array_equal(CFC.per_voxel_pk1(bridge), before["P"])
    np.testing.assert_array_equal(CFC.per_voxel_f(bridge), before["F"])
    np.testing.assert_array_equal(
        np.asarray(sd.strain.to_numpy(), dtype=np.float64), before["strain"]
    )


def test_nonpositive_macro_j_at_one_boxel_reports_the_frozen_reason_and_voxel(tmp_path) -> None:
    _init()
    bridge = _failure_bridge("failure_macro_j", tmp_path)
    assert bridge.mech_step(0, HARD_dF, dt=1.0)["converged"] is True
    sd = bridge._sim_data
    cache = _pair_domain(bridge).composite_finite_cache
    assert np.asarray(cache.failure_reason.to_numpy()).tolist() == [0] * len(_FAIL_PAIR_FLATS)
    healthy_P = np.asarray(cache.P_cache.to_numpy(), dtype=np.float64).copy()

    bad_flat = _FAIL_PAIR_FLATS[1]
    strain = np.asarray(sd.strain.to_numpy(), dtype=np.float64)
    flat_strain = strain.reshape(-1, 3, 3)
    assert float(np.linalg.det(flat_strain[bad_flat])) > 0.0
    flat_strain[bad_flat] = np.diag([-1.0, 1.0, 1.0])
    sd.strain.from_numpy(strain)
    ti.sync()
    sd.Calc_Stress(sd.res1, sd.res2)
    ti.sync()

    assert sd.local_constitutive_failed[None] == 1
    assert int(sd.composite_failed_voxel[None]) == bad_flat
    reasons = np.asarray(cache.failure_reason.to_numpy(), dtype=np.int32).tolist()
    converged_flags = np.asarray(cache.local_converged.to_numpy()).tolist()
    idx = np.asarray(_pair_domain(bridge).voxel_indices.to_numpy(), dtype=np.int32).tolist()
    bad_slot = idx.index(bad_flat)
    assert reasons[bad_slot] == FINITE_LOCAL_FAILURE_REASONS["nonpositive_macro_J"]
    assert converged_flags[bad_slot] == 0
    P_cache = np.asarray(cache.P_cache.to_numpy(), dtype=np.float64)
    assert np.all(np.isfinite(P_cache))
    np.testing.assert_array_equal(P_cache[bad_slot], np.zeros((3, 3)))
    for slot in range(len(reasons)):
        if slot != bad_slot:
            assert reasons[slot] == FINITE_LOCAL_FAILURE_REASONS["none"]
            assert converged_flags[slot] == 1
            np.testing.assert_allclose(P_cache[slot], healthy_P[slot], rtol=1e-12, atol=1e-14)
    res1 = _as_numpy(sd.res1)
    assert np.all(np.isfinite(res1))
    np.testing.assert_array_equal(res1.reshape(-1, 3, 3)[bad_flat], np.zeros((3, 3)))

    report = finite_combo_diagnostics_report(bridge._dm, strain, sd)
    assert report.failure_reasons.get("nonpositive_macro_J", 0) == 1

    # The latch clears on the next healthy evaluation.
    flat_strain[bad_flat] = np.eye(3) + HARD_dF
    sd.strain.from_numpy(strain)
    ti.sync()
    sd.Calc_Stress(sd.res1, sd.res2)
    ti.sync()
    assert sd.local_constitutive_failed[None] == 0
    assert int(sd.composite_failed_voxel[None]) == _COMPOSITE_NO_FAILURE
    assert np.asarray(cache.failure_reason.to_numpy()).tolist() == [0] * len(reasons)


def test_inverting_macro_step_is_rejected_and_leaves_no_nan_in_accepted_fields(tmp_path) -> None:
    _init()
    bridge = _failure_bridge("failure_inverting", tmp_path)
    assert bridge.mech_step(0, HARD_dF, dt=1.0)["converged"] is True
    sd = bridge._sim_data
    before_P = CFC.per_voxel_pk1(bridge).copy()
    before_F = CFC.per_voxel_f(bridge).copy()
    before_strain = np.asarray(sd.strain.to_numpy(), dtype=np.float64).copy()
    before_bar = bridge.homogenize_P().copy()

    inverting = -2.4 * np.eye(3) - HARD_dF
    assert float(np.linalg.det(np.eye(3) + HARD_dF + inverting)) < 0.0
    with pytest.warns(RuntimeWarning):
        result = bridge.mech_step(1, inverting, dt=1.0)
    assert result["converged"] is False, result

    after_P = CFC.per_voxel_pk1(bridge)
    after_F = CFC.per_voxel_f(bridge)
    assert np.all(np.isfinite(after_P)) and np.all(np.isfinite(after_F))
    np.testing.assert_array_equal(after_P, before_P)
    np.testing.assert_array_equal(after_F, before_F)
    np.testing.assert_array_equal(np.asarray(sd.strain.to_numpy(), dtype=np.float64), before_strain)
    np.testing.assert_array_equal(bridge.homogenize_P(), before_bar)
