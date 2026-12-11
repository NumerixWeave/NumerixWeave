"""PF drive and damage on the implicit plastic PF route (``MechanicalPFIntegrator``).

A tiny quasi-static HEX8 shear of a perfectly plastic (``sigma_y`` constant) ASB material: the
deviatoric plastic work is ``sigma_y peeq`` at every GP (one accumulation per accepted increment,
never per Newton iterate), the shear drive equals ``psi_e(Stress_eff) + W_p``, a re-evaluated
increment rebuilds the drive state from its archive, and a damaged GP returns the degraded stress
with an undegraded drive and an FD-consistent tangent.
"""

import gc
import os
from typing import Any

import numpy as np
import pytest
from _helpers.tiny_hex8_mesh import hex8_box

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_E, _NU, _RHO = 210.0e9, 0.30, 7850.0
_MU = _E / (2.0 * (1.0 + _NU))
_SIGMA_Y = 250.0e6
# High Gc keeps the damage at zero over the run (the drive is checked at g(d) = 1).
_PF = {"model": "canonical", "Gc": 1.0e9, "ell": 5.0e-4, "xi": 1.0, "a1": 1.0, "a2": 0.0}
_DRIVE = {"elastic": True, "plastic": True}


def _config(tmp_path) -> dict[str, Any]:
    return {
        "name": "pf_plastic_implicit_drive",
        # canonical default a1 = 1 is below the AT1 onset floor m + a2 = 2
        "allow_pfczm_nonconvex_onset": True,
        "mesh": {"file": "unused.inp", "element_type": "hex8", "dim": 3},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "small_strain",
                "analysis_type": "quasi_static",
            },
            "damage": {
                "enabled": True,
                "model": "phase_field",
                "pf_type": "asb",
                "solver_approach": "damage_solver",
            },
        },
        "materials": [
            {
                "id": 0,
                "regions": [0],
                "type": "PowerLawSimp",
                "Elastic": {"E": _E, "nu": _NU, "rho": _RHO},
                # K = 1 Pa (the schema needs K > 0): sigma_y constant to ~1e-11.
                "Plastic": {"sigma0": _SIGMA_Y, "K": 1.0, "n": 1.0},
                "Thermal": {"specific_heat": 460.0, "QT_factor": 0.0},
                "PF_model": {"pf_type": "asb", "params": {**_PF, "drive": dict(_DRIVE)}},
            }
        ],
        "boundary_conditions": {
            "dirichlet": [
                {"field": "displacement", "region": "zmin", "value": 0.0},
                {"field": "displacement", "region": "zmax", "components": ["z"], "value": 0.0},
                {
                    "field": "displacement",
                    "region": "zmax",
                    "components": ["x"],
                    "value": {
                        "type": "ramp",
                        "start": 0.0,
                        "end": 1.0e-5,
                        "t_start": 0.0,
                        "t_end": 1.0,
                    },
                },
            ]
        },
        "solver": {
            "time": {"total": 1.0, "dt": 0.25, "n_steps": 4},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "rtol": 1.0e-10,
                "atol": 1.0e-12,
            },
            "damage": {
                "type": "staggered_iteration",
                "max_stagger": 2,
                "phi_solver": {"type": "fista", "rtol": 1.0e-8, "maxiter": 100},
            },
        },
        "output": {"directory": str(tmp_path / "out"), "mode": "step_count", "frequency": 1000},
        "optimization": {"ti_type": "f64"},
    }


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    gc.collect()  # see lesson L507
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    config = SimConfig(**_config(tmp_path_factory.mktemp("pf_plastic_drive")))
    mp = pytest.MonkeyPatch()
    mp.setattr(
        MeshFactory,
        "create",
        staticmethod(
            lambda _c: hex8_box((1, 1, 1), (1.0e-3, 1.0e-3, 1.0e-3), {"zmin": "z-", "zmax": "z+"})
        ),
    )
    try:
        manager = UnifiedSimManager(config=config)
        manager.run()
        sim = manager.strategy._sim
        yield {"ti": ti, "manager": manager, "sim": sim, "pf": manager.strategy._pf_op.integrator}
    finally:
        mp.undo()
        manager = None
        gc.collect()


def _drive(ti, sim, pf) -> np.ndarray:
    H = ti.field(ti.f64, shape=(sim.NELM, sim.element.nGP))
    pf.drive_at_gp(H)
    return H.to_numpy()


def _dev_energy(stress: np.ndarray) -> np.ndarray:
    dev = stress.copy()
    dev[..., :3] -= stress[..., :3].mean(axis=-1, keepdims=True)
    return ((dev[..., :3] ** 2).sum(-1) + 2.0 * (dev[..., 3:] ** 2).sum(-1)) / (4.0 * _MU)


def _inner_force(sim, pf) -> np.ndarray:
    sim.Force.fill(0.0)
    pf.Calc_Inner_Force()
    return sim.Force.to_numpy()


def test_the_route_is_the_implicit_plastic_pf_integrator(run):
    from tifem.FE_integrators.FE_integrator_Disp_PF_Plastic import MechanicalPFIntegrator

    assert isinstance(run["pf"], MechanicalPFIntegrator)
    assert run["pf"]._acc_from_archive and run["pf"]._drive_reads_stress_eff


def test_plastic_work_is_sigma_y_times_peeq_once_per_increment(run):
    sim = run["sim"]
    peeq = sim.PEEQ.to_numpy()
    W = sim.W_p_dev.to_numpy()
    assert np.max(peeq) > 1.0e-3, "the shear must yield the cube"
    # One accumulation per accepted increment: per-iterate accumulation would exceed sigma_y peeq.
    np.testing.assert_allclose(W, _SIGMA_Y * peeq, rtol=1e-10, atol=0.0)
    np.testing.assert_array_equal(sim.W_p_dev0.to_numpy(), W)  # archived with the step


def test_shear_drive_equals_the_formula(run):
    sim = run["sim"]
    H = _drive(run["ti"], sim, run["pf"])
    expected = _dev_energy(sim.Stress_eff.to_numpy()) + sim.W_p_dev.to_numpy()
    np.testing.assert_allclose(H, expected, rtol=1e-12, atol=0.0)
    # Undamaged: the effective and the physical stress coincide.
    np.testing.assert_allclose(sim.Stress.to_numpy(), sim.Stress_eff.to_numpy(), rtol=1e-14)


def _save(sim, names):
    return {n: getattr(sim, n).to_numpy().copy() for n in names}


def _restore(sim, saved):
    for n, a in saved.items():
        getattr(sim, n).from_numpy(a)


_STATE = ("Displacement", "Stress", "Stress_eff", "PEEQ", "EPrate", "El_Temp", "Strain", "Phi")
_STATE += ("W_p_dev", "Force")


def test_a_re_evaluated_increment_rebuilds_the_drive_state(run):
    sim, pf = run["sim"], run["pf"]
    saved = _save(sim, _STATE)
    try:
        u = saved["Displacement"].copy()
        u[:, 0] *= 1.3  # a further (trial) shear increment from the archived state
        sim.Displacement.from_numpy(u)
        _inner_force(sim, pf)
        W1 = sim.W_p_dev.to_numpy().copy()
        _inner_force(sim, pf)  # a second iterate at the same displacement
        W2 = sim.W_p_dev.to_numpy()
        np.testing.assert_array_equal(W2, W1)
        dpeeq = sim.PEEQ.to_numpy() - sim.PEEQ0.to_numpy()
        assert np.max(dpeeq) > 0.0
        np.testing.assert_allclose(
            W1, sim.W_p_dev0.to_numpy() + _SIGMA_Y * dpeeq, rtol=1e-10, atol=0.0
        )
        # Rejected: back at the converged displacement the accepted value returns.
        sim.Displacement.from_numpy(saved["Displacement"])
        _inner_force(sim, pf)
        np.testing.assert_allclose(sim.W_p_dev.to_numpy(), saved["W_p_dev"], rtol=1e-12)
    finally:
        _restore(sim, saved)


def _ws(ti, pf, d):
    @ti.kernel
    def ws(x: ti.f64) -> ti.f64:
        return pf.Sim.Constit.PF_ASB.degradation(x)

    return ws(d)


def test_a_damaged_gp_degrades_the_stress_and_not_the_drive(run):
    ti, sim, pf = run["ti"], run["sim"], run["pf"]
    saved = _save(sim, _STATE)
    try:
        sim.Phi.fill(0.0)
        _inner_force(sim, pf)
        s_eff_intact = sim.Stress_eff.to_numpy().copy()
        H_intact = _drive(ti, sim, pf)
        d = 0.4
        ws = _ws(ti, pf, d)
        assert 0.1 < ws < 0.9
        sim.Phi.fill(d)
        _inner_force(sim, pf)
        s = sim.Stress.to_numpy()
        s_eff = sim.Stress_eff.to_numpy()
        # The effective state (and the plastic flow) does not see the damage ...
        np.testing.assert_allclose(s_eff, s_eff_intact, rtol=1e-12, atol=1e-3)
        # ... the physical deviator is ws times it, the mean stress is intact (ASB only) ...
        h = s[..., :3].mean(-1, keepdims=True)
        h_eff = s_eff[..., :3].mean(-1, keepdims=True)
        dev = s.copy()
        dev[..., :3] -= h
        dev_eff = s_eff.copy()
        dev_eff[..., :3] -= h_eff
        np.testing.assert_allclose(dev, ws * dev_eff, rtol=1e-12, atol=1e-3)
        np.testing.assert_allclose(h, h_eff, rtol=1e-12, atol=1e-3)
        # ... and the drive the PF residual assembles stays undegraded.
        np.testing.assert_allclose(_drive(ti, sim, pf), H_intact, rtol=1e-12, atol=0.0)
    finally:
        _restore(sim, saved)


def test_damaged_tangent_matches_finite_differences(run):
    import taichi as ti

    sim, pf = run["sim"], run["pf"]
    saved = _save(sim, _STATE)
    try:
        sim.Phi.fill(0.4)
        # A further, plastically loading shear increment from the archived state (smooth there).
        u0 = saved["Displacement"].copy()
        u0[:, 0] *= 1.3
        free = np.ones_like(u0)
        rng = np.random.default_rng(7)
        du = rng.standard_normal(u0.shape) * free * 1.0e-7
        sim.Displacement.from_numpy(u0)
        pf.Calc_Element_Stiffness()
        sim.dU.from_numpy(du)
        kdu_field = ti.Vector.field(3, ti.f64, shape=sim.Displacement.shape)
        pf.Mat_Vec_Ku(sim.dU, kdu_field)
        Kdu = kdu_field.to_numpy()
        eps = 1.0e-3
        sim.Displacement.from_numpy(u0 + eps * du)
        fp = _inner_force(sim, pf)
        sim.Displacement.from_numpy(u0 - eps * du)
        fm = _inner_force(sim, pf)
        fd = (fp - fm) / (2.0 * eps)
        mask = free != 0.0
        np.testing.assert_allclose(Kdu[mask], fd[mask], rtol=1e-5, atol=1e-5 * np.abs(fd).max())
    finally:
        _restore(sim, saved)
