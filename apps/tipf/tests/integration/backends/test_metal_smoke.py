"""Opt-in Metal smoke lane for tipf: explicit_fd and imex_fd on Metal f32 vs CPU f64.

Runs only on macOS arm64 with ``TI_BACKEND=metal`` or ``NW_METAL_LANE=1`` (see
docs/testing_strategy.md, "Metal smoke lane"). Each case runs the CPU f64 reference
and the Metal f32 run in the same process (``ti.reset`` between them) and compares the
final ``phis``. Tolerances are f32 ones: the measured agreement is ~1e-6 relative.
"""

from __future__ import annotations

import copy
import gc
import importlib.util
import os
import platform
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

REPO_ROOT = Path(__file__).resolve().parents[5]
DEMO_01A = REPO_ROOT / "examples" / "pf" / "demos" / "01a_three_phase_liquid_layer_gb_2d"


def _metal_lane_enabled() -> bool:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return False
    return (
        os.environ.get("TI_BACKEND", "").strip().lower() == "metal"
        or os.environ.get("NW_METAL_LANE", "") == "1"
    )


pytestmark = [
    pytest.mark.metal,
    pytest.mark.skipif(
        not _metal_lane_enabled(),
        reason="Metal lane: macOS arm64 with TI_BACKEND=metal or NW_METAL_LANE=1",
    ),
]


@pytest.fixture(autouse=True)
def _restore_cpu_f64():
    """Leave the session's CPU f64 runtime in place for the tests that follow."""
    import taichi as ti

    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)


def _raw(name: str) -> dict:
    return yaml.safe_load((DEMO_01A / name).read_text(encoding="utf-8"))


def _run(raw: dict, *, arch: str, ti_type: str, n_steps: int, out: Path) -> np.ndarray:
    """Run ``raw`` for ``n_steps`` on ``arch``/``ti_type``; return the final phis (f64 copy)."""
    import taichi as ti

    from tipf.Sim_managers.config.loader import ConfigLoader
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    gc.collect()
    ti.reset()
    ti.init(
        arch=getattr(ti, arch),
        default_fp=getattr(ti, ti_type),
        **_TI_CACHE,
        log_level=ti.ERROR,
    )
    raw = copy.deepcopy(raw)
    raw["time"]["n_steps"] = int(n_steps)
    raw["optimization"]["ti_type"] = ti_type
    raw["output"]["directory"] = str(out) + "/"
    raw["output"]["frequency"] = int(n_steps)
    manager = UnifiedSimManager(config=ConfigLoader.from_dict(raw))
    manager.run()
    phis = manager._legacy_model.phis.to_numpy().astype(np.float64)
    assert np.isfinite(phis).all()
    return phis


def _rel(ref: np.ndarray, got: np.ndarray) -> float:
    return float(np.linalg.norm(ref - got) / np.linalg.norm(ref))


def test_explicit_binary_ac_periodic_metal_f32_matches_cpu_f64(tmp_path):
    raw = _raw("config_binary_ac_periodic.yaml")
    ref = _run(raw, arch="cpu", ti_type="f64", n_steps=40, out=tmp_path / "cpu")
    got = _run(raw, arch="metal", ti_type="f32", n_steps=40, out=tmp_path / "metal")
    assert _rel(ref, got) < 1e-5  # measured 5.7e-7


def test_explicit_kks_three_phase_metal_f32_matches_cpu_f64(tmp_path):
    raw = _raw("config.yaml")
    ref = _run(raw, arch="cpu", ti_type="f64", n_steps=100, out=tmp_path / "cpu")
    got = _run(raw, arch="metal", ti_type="f32", n_steps=100, out=tmp_path / "metal")
    assert _rel(ref, got) < 1e-5


def test_imex_binary_ac_periodic_metal_f32_matches_cpu_f64(tmp_path):
    # solver.imex.tol unset: f64 takes 1e-8, f32 the reachable 1e-5.
    raw = _raw("config_binary_ac_periodic.yaml")
    raw["solver"]["kind"] = "imex_fd"
    ref = _run(raw, arch="cpu", ti_type="f64", n_steps=40, out=tmp_path / "cpu")
    got = _run(raw, arch="metal", ti_type="f32", n_steps=40, out=tmp_path / "metal")
    # Each step solves to rtol 1e-5 in f32; the accumulated gap stays at that level.
    assert _rel(ref, got) < 2e-5


def test_demo_01a_run_py_first_steps_on_metal(tmp_path, monkeypatch):
    """The shipped run.py picks f32 on Metal (it aborted with f64 before)."""
    raw = _raw("config.yaml")
    raw["time"]["n_steps"] = 5
    raw["output"]["directory"] = str(tmp_path / "out") + "/"
    raw["output"]["frequency"] = 5
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(raw))

    spec = importlib.util.spec_from_file_location("demo_01a_run", DEMO_01A / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    import taichi as ti

    gc.collect()
    ti.reset()
    monkeypatch.setenv("TI_BACKEND", "metal")
    module.main(cfg_path)
    assert ti.lang.impl.current_cfg().default_fp == ti.f32
    dumps = sorted((tmp_path / "out").rglob("*.npz"))
    assert dumps, "the demo wrote no output"
    with np.load(dumps[-1]) as data:
        for key in data.files:
            if np.issubdtype(data[key].dtype, np.floating):
                assert np.isfinite(data[key]).all(), key
