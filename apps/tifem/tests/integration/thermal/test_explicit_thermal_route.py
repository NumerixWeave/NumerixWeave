"""Explicit (forward-Euler, lumped-capacity) thermal step through the real demo-05 stack.

The lumped capacity integrates to rho c_p V, the returned step is the stable bound times
``cfl_factor`` (not a fixed default), uniform heating of an insulated block follows
dT = Q dt / (rho c_p), and noise relaxes at that step without growth while conserving heat.
"""

import copy
import os
from pathlib import Path

import numpy as np
import pytest
import yaml

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

ti = pytest.importorskip("taichi")

REPO_ROOT = Path(__file__).resolve().parents[5]
DEMO05 = REPO_ROOT / "examples" / "fem" / "demos" / "05_quench_block"
RHO, CP, K = 7800.0, 460.0, 45.0  # demo 05 steel


@pytest.fixture(scope="module")
def explicit_thermal(demo_meshes):
    import gc

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.strategies.sub_solvers.thermal import ThermalSubSolver
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    demo_meshes("fem05_block_eighth")
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    raw = yaml.safe_load((DEMO05 / "coarse_config.yaml").read_text(encoding="utf-8"))
    raw["mesh"]["file"] = str(DEMO05 / "meshes" / "block_eighth.inp")
    raw["physics"]["thermal"]["coupling"] = "sequential"
    raw["physics"]["thermal"]["initial_temperature"] = 300.0
    # Insulated: drop the surface-temperature ramp.
    raw["boundary_conditions"]["dirichlet"] = [
        bc for bc in raw["boundary_conditions"]["dirichlet"] if bc.get("field") != "temperature"
    ]
    raw["solver"]["thermal"] = {"type": "explicit", "linear_solver": "cg", "rtol": 1e-11}
    cfg = SimConfig(**copy.deepcopy(raw))
    mgr = UnifiedSimManager(config=cfg)
    op = mgr.components.fe_operators["thermal"]
    sub = ThermalSubSolver(op, mgr.components.solvers, cfg, op.sim)
    dt = sub.initialize()
    return sub, op.sim, cfg, dt


def test_lumped_capacity_and_stable_step(explicit_thermal):
    sub, sim, cfg, dt = explicit_thermal
    cap = sim.Lumped_Capacity.to_numpy()
    volume = sim.Vol0.to_numpy().sum()
    assert cap.min() > 0.0
    np.testing.assert_allclose(cap.sum(), RHO * CP * volume, rtol=1e-10)
    dt_crit = sub._operator.integrator.compute_dt_cfl_thermal()
    assert np.isfinite(dt_crit)
    assert dt == pytest.approx(cfg.solver.time.cfl_factor * dt_crit, rel=1e-14)
    # Diffusive time of the smallest element edge, h^2 rho c_p / k (hex8 2x2x2: 8 GPs/element).
    h = (8.0 * sim.Vol0.to_numpy().min()) ** (1.0 / 3.0)
    assert 0.1 * h * h * RHO * CP / K < dt_crit < h * h * RHO * CP / K


def test_uniform_source_heats_an_insulated_block_at_q_over_rho_cp(explicit_thermal):
    sub, sim, _cfg, _dt = explicit_thermal
    q = 1.0e9  # W/m^3
    step = 1.0e-3  # s
    sim.Temperature.from_numpy(np.full(sim.Nnodes, 300.0))
    sim.Heat_Source.from_numpy(np.full(sim.Heat_Source.to_numpy().shape, q))
    sub.step(0.0, step)
    np.testing.assert_allclose(
        sim.Temperature.to_numpy() - 300.0, q * step / (RHO * CP), rtol=1e-10
    )


def test_noise_relaxes_at_the_returned_step_and_conserves_heat(explicit_thermal):
    sub, sim, _cfg, dt = explicit_thermal
    rng = np.random.default_rng(0)
    t0 = 300.0 + rng.uniform(-1.0, 1.0, sim.Nnodes)
    sim.Temperature.from_numpy(t0)
    sim.Heat_Source.from_numpy(np.zeros(sim.Heat_Source.to_numpy().shape))
    cap = sim.Lumped_Capacity.to_numpy()
    for n in range(100):
        sub.step(n * dt, dt)
    t = sim.Temperature.to_numpy()
    # Maximum principle of the lumped forward-Euler scheme below the stable step: no overshoot.
    assert t0.min() <= t.min() and t.max() <= t0.max()
    assert t.max() - t.min() < 0.5 * (t0.max() - t0.min())
    np.testing.assert_allclose((cap * t).sum(), (cap * t0).sum(), rtol=1e-12)
