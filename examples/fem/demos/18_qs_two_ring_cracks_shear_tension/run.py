"""Generic QS implicit power-law phase-field fracture driver with two
pre-seeded full ring cracks under combined xy-shear and z-tension.

Loads ``config.yaml`` and dispatches through ``UnifiedSimManager`` which
routes ``analysis_type=quasi_static`` + ``damage.enabled=True`` to the
quasi-static phase-field strategy. ``physics.damage.initial_damage``
plants the two ring cracks before the first Newton step.

``mesh.file`` is resolved against the config's directory. A missing
``meshes/cube_n<N>.inp`` (the refined config's 64^3 cube is not committed)
is built by demo 15's ``gen_mesh.py`` first.

Usage:
    uv run python run.py                       # config.yaml
    uv run python run.py refined_config.yaml
    TI_BACKEND=cuda uv run python run.py
"""

from __future__ import annotations

import importlib.util
import os
import re
import sys
from pathlib import Path

import yaml

GEN_MESH = (
    Path(__file__).resolve().parent.parent / "15_qs_two_ring_cracks_shear_tension" / "gen_mesh.py"
)


def ensure_mesh(raw: dict, config_dir: Path) -> None:
    """Resolve ``mesh.file`` against ``config_dir``; build a missing ``cube_n<N>.inp``."""
    mesh_path = Path(raw["mesh"]["file"])
    if not mesh_path.is_absolute():
        mesh_path = config_dir / mesh_path
    raw["mesh"]["file"] = str(mesh_path)
    match = re.fullmatch(r"cube_n(\d+)\.inp", mesh_path.name)
    if mesh_path.exists() or match is None:
        return
    spec = importlib.util.spec_from_file_location("ring_demo_gen_mesh", GEN_MESH)
    gen_mesh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen_mesh)
    gen_mesh.main_build(int(match.group(1)), mesh_path)


def main(config_path: Path | None = None) -> None:
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    backend_name = os.environ.get("TI_BACKEND", "cpu").lower()
    backend = {
        "cpu": ti.cpu,
        "cuda": ti.cuda,
        "metal": ti.metal,
        "vulkan": ti.vulkan,
    }.get(backend_name, ti.cpu)
    ti.init(arch=backend, default_fp=ti.f64)  # matches optimization.ti_type

    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"
    config_path = Path(config_path).resolve()

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ensure_mesh(raw, config_path.parent)
    config = SimConfig(**raw)

    manager = UnifiedSimManager(config=config)
    manager.run()


if __name__ == "__main__":
    cfg = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    main(cfg)
