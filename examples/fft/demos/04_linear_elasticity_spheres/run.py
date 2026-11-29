"""Demo 04: Small-Strain Linear Elasticity, Random Spheres, EVEN grid.

Runs a pure-elastic quasi-static FFT-Galerkin homogenization on a 32^3 (even)
voxel grid with random spherical inclusions under macroscopic shear. The
microstructure (a deterministic snapshot of the GooseFFT seeded spheres),
material parameters, and loading mirror the GooseFFT reference example
``small-strain/spherical-inclusions/linear_elasticity_even.py``; the
homogenized stress is golden-checked in
``apps/tifft/tests/regression/goose/test_goose_linear_elasticity_spheres.py``.

The even grid exercises the Nyquist-handling FFT path (distinct from the odd
31^3 demo 03).

Usage:
    TI_BACKEND=cpu uv run python run.py
    TI_BACKEND=cuda uv run python run.py path/to/config.yaml
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml


def _resolve_microstructure_path(raw: dict, config_path: Path) -> None:
    """Resolve a relative ``voxel_file`` path against the config directory.

    ``tiprpo``'s ``voxel_file`` loader opens the path as given (CWD-relative),
    so a ``./microstructure.npz`` in the YAML would only resolve when run from
    this directory. Rewriting it to an absolute path here lets the demo run
    from anywhere (e.g. the repo root, as the README documents).
    """
    params = raw.get("microstructure", {}).get("params", {})
    path = params.get("path")
    if path and not Path(path).is_absolute():
        params["path"] = str((config_path.parent / path).resolve())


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
    _resolve_microstructure_path(raw, Path(config_path))
    config = SimConfig(**raw)

    manager = UnifiedSimManager(config=config)
    manager.run()


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    main(path)
