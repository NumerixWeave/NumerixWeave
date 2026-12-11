"""Demo 01 holds its seeded crack fixed; demo 02 evolves it with the PDAS-CG phase solver.

Both cards state the quadratic AT1 law. Demo 01 sets ``physics.damage.frozen``: the penny seed is
installed once and never solved for, so the damage field equals the seed at every step and the
normal stresses of each voxel are ``g(d) C : eps`` with ``g = kappa + (1 - kappa)(1 - d)^2``.
Demo 02 solves the bounded phase-field problem on the same seed, so its damage stays in
``[d_n, 1]`` at every step.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import yaml

from tifft.Sim_managers.config.schema import SimConfig
from tifft.Sim_managers.unified_manager import UnifiedSimManager

REPO_ROOT = Path(__file__).resolve().parents[5]
DEMO01 = REPO_ROOT / "examples/fft/demos/01_elastic_pff_random_spheres/config.yaml"
DEMO02 = REPO_ROOT / "examples/fft/demos/02_constrained_damage/config.yaml"
N_STEPS = 2


def test_demo01_frozen_crack_stays_the_seed_and_degrades_the_stress_quadratically(
    tmp_path: Path,
) -> None:
    raw = copy.deepcopy(yaml.safe_load(DEMO01.read_text(encoding="utf-8")))
    raw["output"] = {"directory": str(tmp_path / "out"), "format": "npz", "fields": ["damage"]}
    cfg = SimConfig.model_validate(raw)
    assert cfg.physics.damage.frozen and cfg.solver.damage is None

    manager = UnifiedSimManager(config=cfg)
    bridge = manager._bridge
    sim = bridge.sim_data
    seed = sim.damage.to_numpy().copy()
    assert 0.0 < float(seed.max()) < 1.0

    moduli = {m.id: (float(m.Elastic.K), float(m.Elastic.G)) for m in cfg.materials}
    kappa = {m.id: float(m.PF_model.params.kappa) for m in cfg.materials}
    phases = np.asarray(bridge._microstructure_phases)
    K = np.vectorize(lambda p: moduli[int(p)][0])(phases)
    G = np.vectorize(lambda p: moduli[int(p)][1])(phases)
    kap = np.vectorize(lambda p: kappa[int(p)])(phases)
    d = seed.reshape(phases.shape)
    g = kap + (1.0 - kap) * (1.0 - d) ** 2
    g_rational = kap + (1.0 - kap) * (1.0 - d) ** 2 / ((1.0 - d) ** 2 + d)  # a1 = 1, a2 = 0

    for step, _result in enumerate(manager.strategy.execute()):
        np.testing.assert_array_equal(sim.damage.to_numpy(), seed)
        eps = sim.strain.to_numpy()
        sigma = sim.stress.to_numpy()
        tr = np.trace(eps, axis1=-2, axis2=-1)
        scale = float(np.max(np.abs(sigma)))
        assert scale > 0.0
        for i in range(3):
            undegraded = (K - 2.0 * G / 3.0) * tr + 2.0 * G * eps[..., i, i]
            np.testing.assert_allclose(
                sigma[..., i, i], g * undegraded, rtol=0.0, atol=1e-12 * scale
            )
            # the frozen crack is strong enough that the law is visible in the stress
            assert np.max(np.abs(sigma[..., i, i] - g_rational * undegraded)) > 1e-3 * scale
        if step + 1 == N_STEPS:
            break


def test_demo02_evolving_crack_grows_bounded_and_solved_by_pdas_cg(tmp_path: Path) -> None:
    # demo 02's deck on a short ramp: 4 steps to eps_xx = 0.024, before the snap at localisation;
    # the measured damage outside the seed reaches about 0.25 at the last step
    raw = copy.deepcopy(yaml.safe_load(DEMO02.read_text(encoding="utf-8")))
    raw["loading"]["components"][0]["value"]["end"] = 0.024
    raw["solver"]["time"].update(n_steps=4, dt=0.25)
    raw["output"] = {"directory": str(tmp_path / "out"), "format": "npz", "fields": ["damage"]}
    cfg = SimConfig.model_validate(raw)
    assert not cfg.physics.damage.frozen
    assert cfg.solver.damage.phi_solver.type == "pdas_cg"
    assert cfg.solver.damage.resolved_irreversibility == "bounds"

    manager = UnifiedSimManager(config=cfg)
    sim = manager._bridge.sim_data
    seed = sim.damage.to_numpy().copy()
    assert 0.0 < float(seed.max()) < 1.0
    outside_seed = seed < 0.01
    previous = seed

    for step, result in enumerate(manager.strategy.execute()):
        pff = result.diagnostics["pff"]
        assert pff["solver_kind"] == "pdas_cg"
        assert pff["solver_converged"] and pff["phase_inner_converged"], (step, pff["stop_reason"])
        damage = sim.damage.to_numpy()
        assert np.all(np.isfinite(damage))
        assert damage.min() >= 0.0 and damage.max() <= 1.0
        assert np.all(damage >= previous)  # irreversibility through the lower bound
        previous = damage.copy()
        if step + 1 == 4:
            break
    assert float(previous[outside_seed].max()) > 0.1
