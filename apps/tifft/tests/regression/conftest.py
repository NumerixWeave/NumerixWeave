"""Fixtures that run a shipped demo's ``config.yaml`` through ``UnifiedSimManager`` (CPU, f64).

Driving the demo config keeps each demo and its golden test in lockstep.
see lesson L376
"""

from __future__ import annotations

import gc
from pathlib import Path

import numpy as np
import pytest
import yaml


def _load_demo_config(demo_dir: Path, out_dir: Path) -> dict:
    """Read a demo ``config.yaml`` and retarget it for an E2E npz comparison.

    Resolves the relative ``voxel_file`` microstructure path against the demo
    directory and redirects output to ``out_dir`` as npz (stress + strain).
    """
    raw = yaml.safe_load((demo_dir / "config.yaml").read_text(encoding="utf-8"))
    params = raw["microstructure"]["params"]
    path = Path(params["path"])
    if not path.is_absolute():
        params["path"] = str((demo_dir / path).resolve())
    raw["output"]["directory"] = str(out_dir)
    raw["output"]["format"] = "npz"
    raw["output"]["fields"] = ["stress", "strain"]
    return raw


@pytest.fixture
def run_homogenization():
    """Return a callable ``run(demo_dir, out_dir) -> dict`` (one FFT solve)."""

    def _run(demo_dir: Path, out_dir: Path) -> dict:
        import taichi as ti

        pytest.importorskip("torch")
        import torch

        torch.use_deterministic_algorithms(True)
        gc.collect()
        ti.init(arch=ti.cpu, default_fp=ti.f64)
        ti.set_logging_level("critical")

        from tifft.Sim_managers.config.schema import SimConfig
        from tifft.Sim_managers.unified_manager import UnifiedSimManager

        raw = _load_demo_config(demo_dir, out_dir)
        UnifiedSimManager(config=SimConfig(**raw)).run()

        files = sorted(Path(out_dir).rglob("*.npz"))
        assert files, f"no npz output written under {out_dir}"
        with np.load(files[-1]) as a:
            stress = np.asarray(a["stress"])  # (N,N,N,3,3)
            strain = np.asarray(a["strain"])  # (N,N,N,3,3)
        return {
            "sig": stress.mean(axis=(0, 1, 2)),  # (3,3) homogenized stress
            "eps": strain.mean(axis=(0, 1, 2)),  # (3,3) homogenized strain
        }

    return _run


@pytest.fixture
def run_homogenization_pk1():
    """Return ``run(demo_dir, out_dir) -> {"P", "F"}``: homogenized PK1 and F of a finite-strain demo."""

    def _run(demo_dir: Path, out_dir: Path) -> dict:
        import taichi as ti
        import yaml as _yaml

        pytest.importorskip("torch")
        import torch

        torch.use_deterministic_algorithms(True)
        gc.collect()
        ti.init(arch=ti.cpu, default_fp=ti.f64)
        ti.set_logging_level("critical")

        from tifft.Sim_managers.config.schema import SimConfig
        from tifft.Sim_managers.unified_manager import UnifiedSimManager

        raw = _yaml.safe_load((demo_dir / "config.yaml").read_text(encoding="utf-8"))
        # Resolve the relative microstructure path against the demo dir.
        params = raw["microstructure"]["params"]
        path = Path(params["path"])
        if not path.is_absolute():
            params["path"] = str((demo_dir / path).resolve())
        raw["output"]["directory"] = str(out_dir)

        manager = UnifiedSimManager(config=SimConfig(**raw))
        manager.run()

        bridge = manager._bridge
        assert bridge is not None, "finite-strain run produced no SimDataBridge"
        P_hom = np.asarray(bridge.homogenize_P())  # (3, 3) <P>
        F_hom = np.asarray(bridge.homogenize_F())  # (3, 3) <F>
        return {"P": P_hom, "F": F_hom}

    return _run
