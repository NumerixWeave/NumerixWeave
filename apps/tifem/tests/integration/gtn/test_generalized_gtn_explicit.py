"""Registered generalized GTN explicit FEM contract and runtime regressions."""

import gc
import os
from types import SimpleNamespace

import pytest

from tifem.Sim_managers.factories.operator_factory import _import_integrator


def config(analysis="explicit_dynamic", formulation="total_lagrangian", thermal=False):
    return SimpleNamespace(
        materials=[SimpleNamespace(Behaviour=SimpleNamespace(model="GeneralizedAnisotropicGTN"))],
        physics=SimpleNamespace(
            mechanics=SimpleNamespace(analysis_type=analysis, formulation=formulation),
            thermal=SimpleNamespace(enabled=thermal),
        ),
    )


@pytest.mark.regression
def test_explicit_generalized_selector_loads_separate_integrator():
    cls = _import_integrator("disp_gtn", config())
    assert cls.__module__.endswith("FE_integrator_Disp_Generalized_GTN")


@pytest.mark.regression
@pytest.mark.parametrize("analysis", ["quasi_static", "implicit_dynamic"])
def test_generalized_implicit_geometry_is_rejected_before_construction(analysis):
    with pytest.raises(NotImplementedError, match="explicit"):
        _import_integrator("disp_gtn", config(analysis))


@pytest.mark.regression
def test_generalized_small_strain_and_thermal_pde_are_rejected_before_construction():
    with pytest.raises(NotImplementedError, match="total_lagrangian"):
        _import_integrator("disp_gtn", config(formulation="small_strain"))
    with pytest.raises(NotImplementedError, match="thermal PDE"):
        _import_integrator("disp_gtn", config(thermal=True))


# Production entry points are tested against independent tensor/GTN calculations.
import importlib.util
import sys
from pathlib import Path

import _helpers.gtn_single_element as gtn_rig
import numpy as np
import taichi as ti
from _helpers.gtn_single_element import build_gtn_sim, set_homogeneous_F

from ticonstit.Mat_Obj_builder import build_material

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_ROOT = Path(__file__).resolve().parents[5]


def load_support(name, relative):
    spec = importlib.util.spec_from_file_location(name, _ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


core_support = load_support(
    "_porous_core_ref", "libs/ticonstit/tests/unit/gtn/test_generalized_stress_return.py"
)
orc = core_support.orc
PF = {
    "Gc": 2700.0,
    "ell": 0.01,
    "kappa": 1e-4,
    "xi": 1.0,
    "m": 2.0,
    "a1": 1.0,
    "a2": 0.0,
    "a3": 0.0,
    "eta_d": 0.0,
}
METRICS = {}


def material(pf=True):
    m = {
        "id": "porous",
        "type": "VoceHardening",
        "Elastic": {"E": 200000.0, "nu": 0.3, "rho": 7800.0},
        "Thermal": {"alpha": 0.0},
        "Plastic": {
            "sigma0": 300.0,
            "Q_inf": 0.0,
            "b": 6.0,
            "edot0": 1e-3,
            "m": 0.0,
            "alpha": 0.0,
            "T_ref": 293.0,
        },
        "GTN": {"q1": 1.5, "q2": 1.0, "fc": 0.15, "ff": 0.25, "f_N": 0.0},
        "Criterion": {
            "model": "hill48",
            "params": dict(
                zip(("F", "G", "H", "L", "M", "N"), core_support.HILL_COEFFS, strict=True)
            ),
        },
        "Behaviour": {
            "model": "GeneralizedAnisotropicGTN",
            "options": {"mode": "explicit", "max_iter": 60, "rel_tol": 1e-12},
        },
    }
    if pf:
        m["PF_model"] = {"pf_type": "coupled", "params": {"asb": PF, "spall": {**PF, "a1": 2.0}}}
    return m


@pytest.fixture
def system(monkeypatch):
    gc.collect()
    ti.reset()
    ti.init(
        arch=ti.cpu,
        default_fp=ti.f64,
        **_TI_CACHE,
        cfg_optimization=False,
        advanced_optimization=False,
    )
    monkeypatch.setattr(
        gtn_rig, "make_gtn_constit", lambda *_args, **_kwargs: build_material(material())
    )
    sim = build_gtn_sim(allocate_committed=False)
    sim.Vol0.fill(0.125)
    sim.PEEQ.fill(0.25)
    sim.VolFrc.fill(0.04)
    sim.El_Temp.fill(293.0)
    sim.SNUMX = ti.field(ti.f64, shape=(1, sim.nGP))
    sim.R_palette = ti.Matrix.field(3, 3, ti.f64, shape=1)
    angle = 0.37
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
    )
    sim.R_palette[0] = rotation
    sim.orient_id = ti.field(ti.i32, shape=1)
    sim.Phi0 = ti.field(ti.f64, shape=8)
    sim.Phi0_shear = ti.field(ti.f64, shape=8)
    cls = _import_integrator("disp_gtn", config())
    integrator = cls(sim)
    integrator.set_committed_damage(0.15, 0.25)
    yield sim, integrator, rotation
    print("\nGeneralized FEM metrics:", METRICS)
    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)


def g(d, a):
    intact = (1.0 - d) ** 2
    return 1e-4 + (1.0 - 1e-4) * intact / (intact + a * d)


def rotate(raw, matrix):
    return orc.to_raw(matrix @ orc.to_tensor(raw) @ matrix.T)


def reference_step(hist, F0, F1, Q, R, ds=0.15, dt=0.25, failure=False):
    L = (F1 - F0) @ np.linalg.inv(0.5 * (F0 + F1))
    D, W = (L + L.T) / 2, (L - L.T) / 2
    half = np.linalg.solve(np.eye(3) - W / 4, np.eye(3) + W / 4)
    midR = half @ Q @ R
    sigma_mid = rotate(hist["sig"], half)
    local = {**hist, "sig": rotate(sigma_mid, midR.T)}
    deps = orc.to_raw(midR.T @ D @ midR)
    ws, wt = g(ds, 1.0), g(dt, 2.0)
    mat = orc.base_material(
        C=core_support.C_ISO,
        crit=core_support.CRIT_HILL48,
        S0=300.0,
        h=0.0,
        m=0.0,
        ws=ws,
        fNe=0.0,
        fNs=0.0,
        kw=0.0,
    )
    if failure:
        new, ref = orc.step_with_failure(mat, local, deps, 1.0, probe_max_iter=60)
        assert ref["status"] == "physical_failure"
        assert 0 < ref["beta"] < 1
    else:
        new, ref = orc.integrate_step(mat, local, deps, 1.0)
        assert ref["status"] in ("elastic", "plastic")
    sigma_pre = rotate(new["sig"], midR)
    p = np.mean(sigma_pre[:3])
    split = ws * (sigma_pre - p * orc.DELTA) + (wt if p >= 0 else 1.0) * p * orc.DELTA
    new["sig"] = rotate(sigma_pre, half)
    return new, rotate(split, half), half @ half @ Q


def snapshot(sim, integ):
    data = {
        "pre": integ._sigma_pre.to_numpy(),
        "frame": integ._frame.to_numpy(),
        "stress": sim.Stress.to_numpy(),
        "strain": sim.Strain.to_numpy(),
        "f": sim.VolFrc.to_numpy(),
    }
    data.update({"state_" + k: v.copy() for k, v in integ._history.to_numpy().items()})
    return data


@pytest.mark.regression
def test_real_update_force_and_two_step_pf_history_against_independent_roots(system):
    sim, integ, rotation = system
    hist = dict(
        orc.make_hist(alpha=0.25, f=0.04, alphadot=0.0, chi_max=g(0.15, 1.0) * 300.0, isnuc=0),
        T=293.0,
    )
    F0, Q = np.eye(3), np.eye(3)
    for F1 in (
        np.array([[1.004, 0.001, 0], [0, 0.999, 0.0003], [0, 0, 1.001]]),
        np.array([[1.006, 0.0014, 0.0002], [0, 0.9985, 0.0004], [0, 0, 1.0015]]),
    ):
        set_homogeneous_F(sim, F1)
        hist, sigma, Q = reference_step(hist, F0, F1, Q, rotation)
        integ.Update()
        np.testing.assert_allclose(
            sim.Stress.to_numpy()[0], np.broadcast_to(sigma, (sim.nGP, 6)), rtol=2e-9, atol=1e-8
        )
        np.testing.assert_allclose(
            integ._sigma_pre.to_numpy()[0],
            np.broadcast_to(hist["sig"], (sim.nGP, 6)),
            rtol=2e-9,
            atol=1e-8,
        )
        for key in core_support.STATE_FIELDS:
            np.testing.assert_allclose(
                integ._history.to_numpy()[key][0], hist[key], rtol=2e-9, atol=1e-10
            )
        np.testing.assert_allclose(
            integ._frame.to_numpy()[0], np.broadcast_to(Q, (sim.nGP, 3, 3)), rtol=1e-12, atol=1e-12
        )
        sim.Force.fill(0.0)
        integ.Force_update()
        P = np.linalg.det(F1) * orc.to_tensor(sigma) @ np.linalg.inv(F1).T
        expected = (P @ (2 * sim.position.to_numpy() - 1).T / 4).T
        METRICS["force absolute"] = float(np.max(np.abs(sim.Force.to_numpy() - expected)))
        np.testing.assert_allclose(sim.Force.to_numpy(), expected, rtol=2e-9, atol=1e-8)
        sim.Displacement0.copy_from(sim.Displacement)
        sim.Stress0.copy_from(sim.Stress)
        F0 = F1
    assert np.linalg.norm(integ._sigma_pre.to_numpy() - sim.Stress.to_numpy()) > 1.0


@pytest.mark.regression
def test_mixed_success_batch_rolls_back_every_history_and_frame(system):
    sim, integ, _ = system
    integ.initialize_history()
    state = integ._history.to_numpy()
    state["T"][0, 0] = np.nan
    integ._history.from_numpy(state)
    before = snapshot(sim, integ)
    set_homogeneous_F(sim, np.diag([1.004, 1.0, 1.0]))
    with pytest.raises(RuntimeError, match="no history committed"):
        integ.Update()
    after = snapshot(sim, integ)
    for key in before:
        np.testing.assert_array_equal(after[key], before[key])


@pytest.mark.regression
def test_invalid_nodal_old_damage_refuses_before_history(system):
    sim, integ, _ = system
    integ._damage_supplied = False
    sim.Phi0.fill(1.2)
    with pytest.raises(ValueError, match="nodal PF"):
        integ.Update()
    assert not integ._initialized


@pytest.mark.regression
def test_pure_rigid_spin_transports_fixed_material_frame_and_freezes_scalars(system):
    sim, integ, rotation = system
    initial = np.array([5.0, -2.0, 1.0, 0.4, 0.3, -0.2])
    sim.Stress0.from_numpy(np.broadcast_to(initial, (1, sim.nGP, 6)).copy())
    integ.initialize_history()
    original = integ._history.to_numpy()
    F0, Q = np.eye(3), np.eye(3)
    hist = dict(
        orc.make_hist(
            sig=initial,
            alpha=0.25,
            f=0.04,
            alphadot=0.0,
            chi_max=g(0.15, 1.0) * 300.0 + np.mean(initial[:3]),
            isnuc=0,
        ),
        T=293.0,
    )
    for angle in (0.1, 0.2, 0.3):
        F1 = np.array(
            [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
        )
        set_homogeneous_F(sim, F1)
        hist, sigma, Q = reference_step(hist, F0, F1, Q, rotation)
        integ.Update()
        np.testing.assert_allclose(
            integ._sigma_pre.to_numpy()[0],
            np.broadcast_to(rotate(initial, Q), (sim.nGP, 6)),
            rtol=1e-9,
            atol=1e-8,
        )
        np.testing.assert_allclose(
            sim.Stress.to_numpy()[0], np.broadcast_to(sigma, (sim.nGP, 6)), rtol=1e-9, atol=1e-8
        )
        for key in ("alpha", "f", "W", "material_failed"):
            np.testing.assert_allclose(integ._history.to_numpy()[key], original[key], atol=1e-12)
        sim.Displacement0.copy_from(sim.Displacement)
        sim.Stress0.copy_from(sim.Stress)
        F0 = F1
    np.testing.assert_array_equal(sim.R_palette.to_numpy()[0], rotation)


@pytest.mark.regression
def test_valid_nodal_committed_damage_reaches_real_update(system):
    sim, integ, rotation = system
    integ._damage_supplied = False
    sim.Phi0_shear.fill(0.15)
    sim.Phi0.fill(0.25)
    F = np.diag([1.004, 0.999, 1.001])
    set_homogeneous_F(sim, F)
    hist = dict(
        orc.make_hist(alpha=0.25, f=0.04, alphadot=0.0, chi_max=g(0.15, 1.0) * 300.0, isnuc=0),
        T=293.0,
    )
    _, expected, _ = reference_step(hist, np.eye(3), F, np.eye(3), rotation)
    integ.Update()
    np.testing.assert_allclose(
        sim.Stress.to_numpy()[0], np.broadcast_to(expected, (sim.nGP, 6)), rtol=2e-9, atol=1e-8
    )


@pytest.mark.regression
def test_nonfinite_kinematics_cannot_commit(system):
    sim, integ, _ = system
    integ.initialize_history()
    before = snapshot(sim, integ)
    set_homogeneous_F(sim, np.diag([np.nan, 1.0, 1.0]))
    with pytest.raises(RuntimeError, match="no history committed"):
        integ.Update()
    for key, expected in before.items():
        np.testing.assert_array_equal(snapshot(sim, integ)[key], expected)


@pytest.mark.regression
def test_physical_failure_latches_and_existing_force_ramp_runs_to_zero(system):
    sim, integ, rotation = system
    # Start below the failure surface and localize a real crossing this step.
    sim.VolFrc.fill(0.23)
    integ._ramp_window = 3
    F = np.array([[1.016, 0.0032, 0.0], [0.0, 1.016, 0.0], [0.0, 0.0, 1.016]])
    set_homogeneous_F(sim, F)
    hist = orc.make_hist(alpha=0.25, f=0.23, alphadot=0.0, chi_max=g(0.15, 1.0) * 300.0, isnuc=0)
    expected_history, sigma, _ = reference_step(
        hist, np.eye(3), F, np.eye(3), rotation, failure=True
    )
    integ.Update()
    for key in core_support.STATE_FIELDS:
        np.testing.assert_allclose(
            integ._history.to_numpy()[key], expected_history[key], rtol=1e-8, atol=1e-9
        )
    np.testing.assert_allclose(
        sim.Stress.to_numpy()[0], np.broadcast_to(sigma, (sim.nGP, 6)), rtol=1e-8, atol=1e-8
    )
    assert np.all(integ._history.to_numpy()["material_failed"] == 1)
    integ.Check_Element_Failure()
    assert np.all(sim.is_vanished.to_numpy() == 1)
    assert int(sim.Frac[0]) == sim.nGP
    forces = []
    for _ in range(4):
        sim.Force.fill(0.0)
        integ.Force_update()
        forces.append(sim.Force.to_numpy().copy())
    assert np.linalg.norm(forces[0]) > 1e-5
    P = np.linalg.det(F) * orc.to_tensor(sigma) @ np.linalg.inv(F).T
    initial_force = (P @ (2 * sim.position.to_numpy() - 1).T / 4).T
    np.testing.assert_allclose(forces[0], initial_force * 2 / 3, rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(forces[1], forces[0] / 2, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(forces[2], 0.0, atol=1e-12)
    np.testing.assert_allclose(forces[3], 0.0, atol=1e-12)
    committed = integ._history.to_numpy()
    sim.Displacement0.copy_from(sim.Displacement)
    sim.Stress0.copy_from(sim.Stress)
    set_homogeneous_F(sim, np.diag([1.004, 1.0, 1.0]))
    integ.Update()
    for key, expected in committed.items():
        np.testing.assert_array_equal(integ._history.to_numpy()[key], expected)
    np.testing.assert_array_equal(sim.Stress.to_numpy(), 0.0)


@pytest.mark.regression
def test_fresh_history_peak_uses_old_nodal_pf_and_initial_pressure(system):
    sim, integ, _ = system
    integ._damage_supplied = False
    sim.Phi0_shear.fill(0.4)
    sim.Phi0.fill(0.3)
    initial = np.array([-40.0, -25.0, -10.0, 1.0, 0.0, 0.0])
    sim.Stress0.from_numpy(np.broadcast_to(initial, (1, sim.nGP, 6)).copy())
    integ.initialize_history()
    expected = g(0.4, 1.0) * 300.0 + np.mean(initial[:3])
    np.testing.assert_allclose(integ._history.to_numpy()["chi_max"], expected, rtol=1e-14)
    assert abs(expected) > 1.0
    np.testing.assert_array_equal(integ._history.to_numpy()["isnuc"], 0)
