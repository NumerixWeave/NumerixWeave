"""History-route phase field with a box ``phi_solver`` stays in [phi_seed, 1], either HEX8 rule.

Demo 17 shrunk to a 4 x 4 x 8 mm bar of 1 mm HEX8 cells (Zhang spall PF-CZM, explicit TL,
``solver_approach: history``, penny seed on the z = 4 mm node layer). The PF-CZM local term
is non-convex, so the unconstrained linear increment (``phi_solver.type: cg``) has no upper
bound: with the 2x2x2 rule the seeded history drove it to phi = 4.9. With the demo's
``phi_solver.type: fista`` the history route solves the same increment with the tisolvers box
solver on [phi_old, 1].
"""

import gc
import os
from pathlib import Path

import numpy as np
import pytest
import yaml
from _helpers.tiny_hex8_mesh import hex8_box

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

_REPO_ROOT = Path(__file__).resolve().parents[5]
_DEMO17 = _REPO_ROOT / "examples" / "fem" / "demos" / "17_expdyn_jc_pff_seeded_penny"
_STEPS = 3


def _raw(tmp_path: Path, integration: str) -> dict:
    raw = yaml.safe_load((_DEMO17 / "config.yaml").read_text(encoding="utf-8"))
    raw["mesh"]["file"] = str(tmp_path / "bar.inp")  # MeshFactory is patched; never read
    raw["mesh"]["scale_factor"] = 1.0
    raw["mesh"]["integration"] = integration
    seed = raw["physics"]["damage"]["initial_damage"][0]
    seed["center"] = [2.0e-3, 2.0e-3, 4.0e-3]
    # 1 mm cells: the seed guard needs ell0/h >= 1, so ell0 = b = 1 mm (demo 17: 0.5 mm).
    seed["ell0"] = 1.0e-3
    seed["spacing"] = seed["ell0"] / 3.0
    raw["materials"][0]["PF_model"]["params"]["b"] = seed["ell0"]
    seed["grid_size"] = [96, 96, 96]
    raw["solver"]["time"]["n_steps"] = _STEPS
    raw["output"]["directory"] = str(tmp_path / "out")
    raw["output"]["fields"] = []
    raw.pop("debug", None)
    return raw


def test_demo17_uses_a_box_phi_solver_and_cg_warns(tmp_path):
    """The shipped config selects the box solve; the linear cg increment is flagged for PF-CZM."""
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.solver_factory import _history_uses_box_solver

    raw = _raw(tmp_path, "full")
    assert _history_uses_box_solver(SimConfig(**raw).solver.damage)
    raw["solver"]["damage"]["phi_solver"]["type"] = "cg"
    with pytest.warns(UserWarning, match=r"leave \[0, 1\]"):
        cfg = SimConfig(**raw)
    assert not _history_uses_box_solver(cfg.solver.damage)


@pytest.mark.parametrize("integration", ["full", "reduced"])
def test_seeded_history_route_phase_field_is_bounded(tmp_path, monkeypatch, integration):
    """0 <= phi_seed <= phi <= 1 after each explicit step; the seed itself is not lost."""
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager
    from tisolvers.damage import FISTASolver

    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    mesh = hex8_box((4, 4, 8), (4.0e-3, 4.0e-3, 8.0e-3), {"impact_face": "z-"})
    monkeypatch.setattr(MeshFactory, "create", staticmethod(lambda _config: mesh))
    manager = UnifiedSimManager(config=SimConfig(**_raw(tmp_path, integration)))
    assert manager.element.nGP == (8 if integration == "full" else 1)
    strategy = manager.strategy
    assert isinstance(strategy.components.solvers.damage, FISTASolver)
    strategy.initialize()
    sim = strategy._sim
    seed = sim.Phi.to_numpy().copy()
    assert 0.9 < seed.max() < 1.0  # the penny seed is in place
    for _ in range(_STEPS):
        strategy._step()
        phi = sim.Phi.to_numpy()
        assert np.isfinite(phi).all()
        assert phi.min() >= 0.0
        assert phi.max() <= 1.0
        assert np.all(phi >= seed - 1e-12)  # irreversibility keeps the seed
