"""Taylor-tube spall demo driver (demo 19).

Runs any one of the suite's YAML configs through the explicit-dynamic
Johnson-Cook / history-PFF spall path (same execution path as demos 12/17),
with ``physics.damage.initial_damage`` seeding a penny crack into
``Phi`` / ``Phi0`` / ``History`` before the time-stepping loop.

The suite is config-only: every case shares one hex8 tube mesh per bore
(``meshes/taylor_tube_bore{25,30,42}.inp``, gitignored and built on first
run by ``make_tube_meshes.py``);
defect orientation / location vary by config alone.

Usage:
    # one named case (CPU)
    uv run python run.py sim_taylorA1_orient_axial.yaml

    # production backend
    TI_BACKEND=cuda uv run python run.py sim_taylorB2_thin_bore42.yaml

    # default case (sub-study A1, the headline axial-FAIL prediction)
    uv run python run.py
"""

from __future__ import annotations

import importlib.util
import os
import re
import sys
from pathlib import Path

import yaml

DEFAULT_CONFIG = "sim_taylorA1_orient_axial.yaml"
DEMO_DIR = Path(__file__).resolve().parent
_TUBE_MESH = re.compile(r"taylor_tube_bore(\d+)\.inp")


def ensure_tube_mesh(raw: dict, config_dir: Path) -> None:
    """Build the config's hex8 tube mesh if it is missing.

    The meshes (17-29 MB) are gitignored. ``make_tube_meshes.py`` rebuilds
    them deterministically (byte-identical output) in about a second, so a
    fresh clone runs without a manual generation step. A relative mesh path
    is resolved against the config's directory and pinned as absolute so the
    run does not depend on the current working directory.
    """
    mesh_path = Path(raw["mesh"]["file"])
    if not mesh_path.is_absolute():
        mesh_path = config_dir / mesh_path
    raw["mesh"]["file"] = str(mesh_path)
    if mesh_path.exists():
        return
    match = _TUBE_MESH.fullmatch(mesh_path.name)
    if match is None:
        raise FileNotFoundError(f"mesh {mesh_path} not found and not a generated tube mesh")
    spec = importlib.util.spec_from_file_location(
        "make_tube_meshes", DEMO_DIR / "make_tube_meshes.py"
    )
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    print(f"Mesh {mesh_path.name} missing: generating it with make_tube_meshes.py")
    generator.write_inp(int(match.group(1)), mesh_path.parent)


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
    ti.init(arch=backend, default_fp=ti.f64)

    if config_path is None:
        config_path = Path(__file__).parent / DEFAULT_CONFIG
    config_path = Path(config_path)
    if not config_path.is_absolute():
        # resolve relative to this demo directory so the cwd doesn't matter
        candidate = Path(__file__).parent / config_path
        if candidate.exists():
            config_path = candidate

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ensure_tube_mesh(raw, config_path.resolve().parent)
    config = SimConfig(**raw)

    manager = UnifiedSimManager(config=config)
    manager.run()


if __name__ == "__main__":
    cfg = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    main(cfg)
