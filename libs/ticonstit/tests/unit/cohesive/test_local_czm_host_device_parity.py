"""Host oracle vs device solver for the Chen-2021 surface-jump local CZM.

Two points share one device record: an axis-aligned normal under pure normal
opening and an oblique normal under mixed-mode opening. Each is driven along a
monotone path into softening, then unloaded and reloaded. At every step the
device result (``LocalCZMDeviceSolver``) must match the host oracle
``solve_local_czm`` (stress, separation, traction, damage) and the batched host
``solve_local_czm_batch`` (exact unsymmetrised tangent). Accepted damage is
promoted by the caller after each step, as an application does on step accept.

Unload and reload must not move ``z`` (irreversibility) and must be secant:
under a frozen ``z`` the homogenised response is linear through the origin.
"""

import gc

import numpy as np
import pytest
import taichi as ti

from ticonstit.CohesiveChen2021 import resolve_chen2021_params
from ticonstit.CompositeLocalCZM import solve_local_czm, solve_local_czm_batch
from ticonstit.CompositeLocalCZM_ti import (
    STATUS_CONVERGED,
    STATUS_NONFINITE,
    LocalCZMDeviceSolver,
    allocate_device_inputs,
    allocate_device_state,
    allocate_schur_sensitivity,
    pull_device_result,
    upload_device_inputs,
    upload_strain,
)
from ticonstit.utils.elastic_tensor import isotropic_C4_from_Ev

PARAMS_RAW = {"t0n": 53.0, "t0t": 105.0, "GIc": 0.5, "GIIc": 0.9, "eta": 0.99}
C_YARN = isotropic_C4_from_Ev(200000.0, 0.2)
C_MATRIX = isotropic_C4_from_Ev(41000.0, 0.3)
F_YARN = np.array([0.45, 0.62])
A_GAMMA = np.array([40.0, 25.0])
_N_OBLIQUE = np.array([1.0, 0.5, 0.25]) / np.linalg.norm([1.0, 0.5, 0.25])
NORMALS = np.array([[0.0, 1.0, 0.0], _N_OBLIQUE])

# Loading path in the scalar amplitude lambda: into softening, unload, reload past the max.
# No unload or reload point may land on the previous maximum (LOAD[-1]): there the trial
# damage equals the accepted damage exactly, the law's ``zhat >= z_n`` switch is a tie, and
# one ulp of rounding (CUDA contracts multiply-adds into FMA) picks the secant tangent on one
# side and the softening tangent on the other. Stress is continuous there; the tangent is not.
LOAD = np.linspace(0.0, 0.12, 25)[1:]
UNLOAD = np.array([0.09, 0.06, 0.03])
RELOAD = np.array([0.06, 0.09, 0.11, 0.14, 0.16])


def _tangent_vector(n):
    helper = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    t = np.cross(n, helper)
    return t / np.linalg.norm(t)


def _strain_directions():
    """Unit-amplitude macrostrains: pure normal opening, and opening plus shear."""
    n0 = NORMALS[0]
    d0 = np.outer(n0, n0)
    n1 = NORMALS[1]
    t1 = _tangent_vector(n1)
    d1 = np.outer(n1, n1) + 0.4 * (np.outer(n1, t1) + np.outer(t1, n1))
    return np.stack([d0, d1])


@pytest.fixture
def _ti_f64():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    yield
    gc.collect()
    ti.reset()


def _host_step(eps, z_acc, q_prev):
    """Per-point host oracle plus the batched exact tangent."""
    params = resolve_chen2021_params(PARAMS_RAW)
    pts = []
    for k in range(2):
        pts.append(
            solve_local_czm(
                eps[k],
                C_YARN,
                C_MATRIX,
                F_YARN[k],
                1.0 - F_YARN[k],
                A_GAMMA[k],
                NORMALS[k],
                z_acc[k],
                params,
                q_l=None if q_prev is None else q_prev[k],
                return_tangent=False,
            )
        )
    batch = solve_local_czm_batch(
        eps,
        C_YARN,
        C_MATRIX,
        F_YARN,
        1.0 - F_YARN,
        A_GAMMA,
        NORMALS,
        z_acc,
        params,
        q_l=None if q_prev is None else q_prev,
    )
    return pts, batch


def _run_path(record_errors):
    params = resolve_chen2021_params(PARAMS_RAW)
    solver = LocalCZMDeviceSolver(C_YARN, C_MATRIX, params)
    inputs = allocate_device_inputs(2)
    out = allocate_device_state(2, diagnostics=False)
    eps_field = ti.field(ti.f64, shape=(2, 3, 3))
    directions = _strain_directions()

    z_acc = np.zeros(2)
    q_host = None
    q_dev = np.zeros((2, 6))
    history = []
    for phase, lams in (("load", LOAD), ("unload", UNLOAD), ("reload", RELOAD)):
        for lam in lams:
            eps = lam * directions
            pts, batch = _host_step(eps, z_acc, q_host)
            assert all(p.converged for p in pts)
            assert bool(np.all(batch.converged))

            upload_device_inputs(
                inputs, NORMALS, A_GAMMA, F_YARN, 1.0 - F_YARN, z_acc, q_cache=q_dev
            )
            upload_strain(eps_field, eps)
            solver.solve(2, eps_field, inputs, out, use_q_cache=q_host is not None)
            dev = pull_device_result(out, 2)
            assert np.all(dev.status == STATUS_CONVERGED), dev.status

            for k in range(2):
                p = pts[k]
                stress_scale = max(float(np.max(np.abs(p.stress_bar))), 1.0)
                s_scale = max(float(np.max(np.abs(p.s))), 1.0e-12)
                t_scale = max(float(np.max(np.abs(p.t))), 1.0)
                c_scale = float(np.max(np.abs(batch.C_alg_p2[k])))
                record_errors["stress"].append(
                    float(np.max(np.abs(dev.stress_bar[k] - p.stress_bar))) / stress_scale
                )
                record_errors["s"].append(float(np.max(np.abs(dev.s[k] - p.s))) / s_scale)
                record_errors["t"].append(float(np.max(np.abs(dev.t[k] - p.t))) / t_scale)
                record_errors["z"].append(abs(float(dev.z[k]) - p.z))
                record_errors["C_alg"].append(
                    float(np.max(np.abs(dev.C_alg_p2[k] - batch.C_alg_p2[k]))) / c_scale
                )
            history.append(
                {
                    "phase": phase,
                    "lam": float(lam),
                    "z_acc": z_acc.copy(),
                    "z": np.array([p.z for p in pts]),
                    "stress": np.stack([p.stress_bar for p in pts]),
                }
            )
            # Step accepted: promote damage and keep the converged local unknowns as warm start.
            z_acc = np.array([p.z for p in pts])
            q_host = np.stack([p.q_l for p in pts])
            q_dev = dev.q_l.copy()
    return history


def test_device_matches_host_oracle_along_softening_unload_reload(_ti_f64):
    errors = {"stress": [], "s": [], "t": [], "z": [], "C_alg": []}
    history = _run_path(errors)
    # Measured maxima on CPU f64: stress 4.5e-11, s 2.0e-12, t 2.3e-12, z 1.8e-13, C_alg 5.1e-14.
    # Both sides stop at the same residual tolerance (1e-10 * t0), not at round-off, so
    # the converged iterates differ at that level; the bounds keep a 20-200x margin.
    assert max(errors["stress"]) < 1.0e-9
    assert max(errors["s"]) < 1.0e-10
    assert max(errors["t"]) < 1.0e-10
    assert max(errors["z"]) < 1.0e-11
    assert max(errors["C_alg"]) < 1.0e-11
    # The path really reaches softening on both points.
    z_peak = history[len(LOAD) - 1]["z"]
    assert np.all(z_peak > 0.5)


def test_unload_reload_is_secant_and_leaves_damage_unchanged(_ti_f64):
    errors = {"stress": [], "s": [], "t": [], "z": [], "C_alg": []}
    history = _run_path(errors)
    z_peak = history[len(LOAD) - 1]["z"]
    elastic = [h for h in history if h["phase"] == "unload"]
    elastic += [h for h in history if h["phase"] == "reload" and h["lam"] <= LOAD[-1] + 1e-15]
    for h in elastic:
        # Irreversibility: no growth below the previous maximum, and no healing.
        assert np.array_equal(h["z"], z_peak)
        assert np.array_equal(h["z_acc"], z_peak)
    # Secant: stress / lambda is the same at every elastic state (linear through the origin).
    ref = history[len(LOAD) - 1]
    for h in elastic:
        ratio = h["stress"] / h["lam"]
        assert ratio == pytest.approx(ref["stress"] / ref["lam"], rel=1e-9, abs=1e-6)
    # Reloading past the previous maximum resumes softening.
    beyond = [h for h in history if h["phase"] == "reload" and h["lam"] > LOAD[-1] + 1e-15]
    assert np.all(beyond[-1]["z"] > z_peak)


def test_nonfinite_residual_and_schur_derivatives(_ti_f64):
    solver = LocalCZMDeviceSolver(C_YARN, C_MATRIX, resolve_chen2021_params(PARAMS_RAW))
    inputs = allocate_device_inputs(2)
    out = allocate_device_state(2, diagnostics=False)
    sens = allocate_schur_sensitivity(2)
    strain = ti.field(ti.f64, shape=(2, 3, 3))
    upload_device_inputs(inputs, NORMALS, A_GAMMA, F_YARN, 1.0 - F_YARN, np.zeros(2))
    solver.solve(2, strain, inputs, out, return_tangent=False)
    np.testing.assert_array_equal(out.status.to_numpy(), STATUS_CONVERGED)
    inputs.dg_yarn.from_numpy(np.array([np.nan, np.inf]))
    solver.schur_sensitivity(2, strain, inputs, out, sens, strict=False)
    assert sens.failure_count() == 2
    np.testing.assert_array_equal(sens.ok.to_numpy(), 0)
    np.testing.assert_array_equal(sens.dsig_bar_dd.to_numpy(), 0)
    bad_strain = np.zeros((2, 3, 3))
    bad_strain[:, 0, 0] = [np.nan, np.inf]
    strain.from_numpy(bad_strain)
    solver.solve(2, strain, inputs, out, return_tangent=False)
    np.testing.assert_array_equal(out.status.to_numpy(), STATUS_NONFINITE)


def test_nonfinite_drive_derivatives_keep_zero_fallback(_ti_f64):
    solver = LocalCZMDeviceSolver(C_YARN, C_MATRIX, resolve_chen2021_params(PARAMS_RAW))
    inputs = allocate_device_inputs(2)
    out = allocate_device_state(2)
    strain = ti.field(ti.f64, shape=(2, 3, 3))
    upload_strain(strain, 1e-5 * _strain_directions())
    upload_device_inputs(inputs, NORMALS, A_GAMMA, F_YARN, 1.0 - F_YARN, np.zeros(2))
    inputs.dg_yarn.from_numpy(np.array([np.nan, np.inf]))
    inputs.dg_matrix.fill(1.0)
    solver.solve(2, strain, inputs, out, drive_derivative=True, return_tangent=False)
    np.testing.assert_array_equal(out.status.to_numpy(), STATUS_CONVERGED)
    for field in (out.dtrace_yarn, out.dtrace_matrix, out.dpsi_plus_yarn, out.dpsi_plus_matrix):
        np.testing.assert_array_equal(field.to_numpy(), 0)
