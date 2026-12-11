"""Demo 05: Quench of a Hot Block — Thermo-Mechanical Residual Stresses.

Runs a staggered thermo-mechanical simulation of one eighth of a steel
cube whose free surfaces are cooled from 800 °C to 20 °C in 10 s. The
thermal gradient drives differential contraction; the surface yields in
tension while the core goes into compression.

Usage:
    python run.py                         # config.yaml
    python run.py coarse_config.yaml      # 16^3 mesh, quick look
    TI_BACKEND=cuda python run.py         # Taichi backend: cpu (default), cuda, metal, vulkan
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import yaml

GEN_ALL_MESHES = Path(__file__).resolve().parents[4] / "tools" / "gen_all_meshes.py"


def ensure_mesh(config_path: Path) -> Path | None:
    """Build the config's mesh with ``tools/gen_all_meshes.py`` if it is missing.

    The demo meshes are generated, not committed (``examples/meshes.json``).
    Returns the mesh path resolved against the config's folder (None when the
    config names no mesh); tifem reads a relative ``mesh.file`` against the
    working directory, so ``main`` passes this path on.
    """
    spec = importlib.util.spec_from_file_location("gen_all_meshes", GEN_ALL_MESHES)
    gen = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("gen_all_meshes", gen)
    spec.loader.exec_module(gen)
    return gen.ensure_for_config(Path(config_path))


def main(config_path: Path | None = None) -> None:
    """Load config, build simulation, and run."""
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
    ti.init(arch=backend, default_fp=ti.f64)

    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"

    mesh_path = ensure_mesh(config_path)
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if mesh_path is not None:
        raw["mesh"]["file"] = str(mesh_path)
    config = SimConfig(**raw)

    manager = UnifiedSimManager(config=config)
    manager.run()


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    main(path)
