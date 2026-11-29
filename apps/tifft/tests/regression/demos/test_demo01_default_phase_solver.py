"""Demo 01's deck with the default phase solver: damage stays in [d_n, 1] and every solve converges.

Demo 01 is canonical AT1 (``xi = 1``). Its phase update needs the lower bound in the elastic stage,
so the default solver must be a bound-constrained one: without the bound the minimiser is negative
wherever ``2 H < Gc/(c_alpha ell)``, i.e. almost everywhere in the first load steps.
"""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import yaml

from tifft.Sim_managers.config.schema import SimConfig
from tifft.Sim_managers.unified_manager import UnifiedSimManager

REPO_ROOT = Path(__file__).resolve().parents[5]
DEMO01 = REPO_ROOT / "examples" / "fft" / "demos" / "01_elastic_pff_random_spheres" / "config.yaml"
N_STEPS = 3


def test_demo01_with_default_phase_solver_keeps_damage_bounded(tmp_path: Path) -> None:
    raw = copy.deepcopy(yaml.safe_load(DEMO01.read_text(encoding="utf-8")))
    raw["solver"]["damage"].pop("phi_solver")
    raw["output"] = {"directory": str(tmp_path / "out"), "format": "npz", "fields": ["damage"]}
    cfg = SimConfig.model_validate(raw)
    assert cfg.solver.damage.phi_solver.type == "pdas_cg"
    assert cfg.solver.damage.resolved_irreversibility == "bounds"

    manager = UnifiedSimManager(config=cfg)
    sim = manager._bridge.sim_data
    previous = sim.damage.to_numpy().copy()
    seed_max = float(previous.max())
    assert 0.0 < seed_max < 1.0

    for step, result in enumerate(manager.strategy.execute()):
        damage = sim.damage.to_numpy()
        pff = result.diagnostics["pff"]
        assert pff["solver_converged"], (step, pff["stop_reason"])
        assert np.all(np.isfinite(damage))
        assert damage.min() >= 0.0 and damage.max() <= 1.0
        assert np.all(damage >= previous)  # irreversibility through the lower bound
        previous = damage.copy()
        if step + 1 == N_STEPS:
            break
    assert previous.max() >= seed_max
