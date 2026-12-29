"""History-route phase field: ``History`` holds the running maximum of the PF drive.

Demo 17 shrunk to a 4 x 4 x 8 mm bar of 1 mm HEX8 cells (Zhang spall PF-CZM, explicit TL,
``solver_approach: history``), without the penny seed so ``History`` starts at zero. After every
step the GP drive ``PF_R`` assembles (``drive_at_gp``) must not exceed ``History``, and after the
run ``History`` equals the running maximum of that drive: the drive is irreversible.
"""

import os
from pathlib import Path

import numpy as np
import yaml
from _helpers.tiny_hex8_mesh import hex8_box

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_REPO_ROOT = Path(__file__).resolve().parents[5]
_DEMO17 = _REPO_ROOT / "examples" / "fem" / "demos" / "17_expdyn_jc_pff_seeded_penny"
_STEPS = 30  # the reflected wave first pulls the bar at step 20


def test_history_is_the_running_max_of_the_pf_drive(tmp_path, monkeypatch):
    import gc

    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    raw = yaml.safe_load((_DEMO17 / "config.yaml").read_text(encoding="utf-8"))
    raw["mesh"]["file"] = str(tmp_path / "bar.inp")  # MeshFactory is patched; never read
    raw["mesh"]["scale_factor"] = 1.0
    raw["physics"]["damage"].pop("initial_damage")
    raw["solver"]["time"]["n_steps"] = _STEPS
    raw["output"]["directory"] = str(tmp_path / "out")
    raw["output"]["fields"] = []
    raw.pop("debug", None)

    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    mesh = hex8_box((4, 4, 8), (4.0e-3, 4.0e-3, 8.0e-3), {"impact_face": "z-"})
    monkeypatch.setattr(MeshFactory, "create", staticmethod(lambda _config: mesh))
    strategy = UnifiedSimManager(config=SimConfig(**raw)).strategy
    strategy.initialize()
    sim = strategy._sim
    integrator = strategy._pf_op.integrator
    drive = ti.field(ti.f64, shape=sim.History.shape)
    assert np.all(sim.History.to_numpy() == 0.0)

    running_max = np.zeros(sim.History.shape)
    for step in range(_STEPS):
        strategy._step_count = step + 1  # the run loop's bookkeeping
        strategy._time = strategy._step().time
        integrator.drive_at_gp(drive)
        d = drive.to_numpy()
        running_max = np.maximum(running_max, d)
        # The drive PF_R sees never exceeds the stored history.
        assert np.all(d <= sim.History.to_numpy() * (1.0 + 1e-12))

    history = sim.History.to_numpy()
    assert history.max() > 1e5  # Pa; a drive from round-off would be far below
    np.testing.assert_allclose(history, running_max, rtol=1e-10, atol=0.0)
