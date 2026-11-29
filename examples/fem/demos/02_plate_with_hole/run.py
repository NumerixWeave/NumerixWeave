"""Demo 02: Plate with Hole — Elastic Stress Concentration.

Runs a quasi-static simulation of a quarter-symmetry plate with a
central circular hole under uniaxial tension.  Validates the stress
concentration factor Kt ≈ 3.0 against the Kirsch analytical solution.

Usage:
    python run.py                         # uses config.yaml in this directory
    python run.py path/to/config.yaml     # custom config
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import yaml

GEN_ALL_MESHES = Path(__file__).resolve().parents[4] / "tools" / "gen_all_meshes.py"


def ensure_mesh(config_path: Path) -> None:
    """Build the config's mesh with ``tools/gen_all_meshes.py`` if it is missing.

    The demo meshes are generated, not committed (``examples/meshes.json``).
    """
    spec = importlib.util.spec_from_file_location("gen_all_meshes", GEN_ALL_MESHES)
    gen = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("gen_all_meshes", gen)
    spec.loader.exec_module(gen)
    gen.ensure_for_config(Path(config_path))


def main(config_path: Path | None = None) -> None:
    """Load config, build simulation, and run."""
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    ti.init(arch=ti.cpu, default_fp=ti.f64)

    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"
    ensure_mesh(config_path)

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config = SimConfig(**raw)

    manager = UnifiedSimManager(config=config)
    manager.run()


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    main(path)
