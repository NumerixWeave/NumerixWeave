"""Demo 01: Elastic + Phase-Field Fracture, Random-Spheres Microstructure.

Runs a quasi-static FFT-Galerkin homogenization on a 32x32x16 voxel grid
with a two-phase random-spheres microstructure, strain control on a
single axis, and staggered phase-field damage coupling.

Usage:
    TI_BACKEND=cpu uv run python run.py
    TI_BACKEND=cuda uv run python run.py path/to/config.yaml
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml


def main(config_path: Path | None = None) -> None:
    import taichi as ti

    from tifft.Sim_managers.config.schema import SimConfig
    from tifft.Sim_managers.unified_manager import UnifiedSimManager

    backend = {
        "cpu": ti.cpu,
        "cuda": ti.cuda,
        "metal": ti.metal,
        "vulkan": ti.vulkan,
    }[os.environ.get("TI_BACKEND", "cpu").lower()]
    ti.init(arch=backend, default_fp=ti.f64)
    ti.set_logging_level("critical")

    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    config = SimConfig(**raw)

    manager = UnifiedSimManager(config=config)
    manager.debug.print_solver_diagnostics = True
    manager.run()


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    main(path)
