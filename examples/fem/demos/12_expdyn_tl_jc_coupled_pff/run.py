"""Sim 3 driver: explicit dynamic TL JC + coupled PFF (spall + ASB).

Loads ``config.yaml`` and dispatches through ``UnifiedSimManager``, which
(given analysis_type=explicit_dynamic + damage.enabled=True, pf_type=coupled)
is routed to ``ExplicitDynamicPFFStrategy``.

``mesh.file`` is resolved against the config's directory. No mesh is committed: a
missing ``meshes/impact_bar_n<N>.inp`` is built by ``tools/gen_fem_meshes.py`` first,
any other missing mesh by ``tools/gen_all_meshes.py`` from ``examples/meshes.json``.

Usage:
    uv run python run.py
    TI_BACKEND=cuda uv run python run.py
"""

from __future__ import annotations

import importlib.util
import os
import re
import sys
from pathlib import Path

import yaml

GEN_FEM_MESHES = Path(__file__).resolve().parents[4] / "tools" / "gen_fem_meshes.py"
GEN_ALL_MESHES = Path(__file__).resolve().parents[4] / "tools" / "gen_all_meshes.py"
_IMPACT_BAR_N = re.compile(r"impact_bar_n(\d+)\.inp")


def ensure_mesh(raw: dict, config_dir: Path) -> None:
    """Resolve ``mesh.file`` against ``config_dir``; build the mesh if it is missing.

    ``impact_bar_n<N>.inp`` is the 5 x 5 x 50 mm bar in cubes of edge ``5/N`` mm
    (``N x N x 10N`` HEX8), built by ``tools/gen_fem_meshes.py``. It is not committed
    (N = 52 is ~220 MB). Any other missing mesh is built by ``tools/gen_all_meshes.py``
    from ``examples/meshes.json``.
    """
    mesh_path = Path(raw["mesh"]["file"])
    if not mesh_path.is_absolute():
        mesh_path = config_dir / mesh_path
    raw["mesh"]["file"] = str(mesh_path)
    if mesh_path.exists():
        return
    match = _IMPACT_BAR_N.fullmatch(mesh_path.name)
    if match is None:
        # Any other demo mesh is a manifest entry (examples/meshes.json).
        spec = importlib.util.spec_from_file_location("gen_all_meshes", GEN_ALL_MESHES)
        gen_all = importlib.util.module_from_spec(spec)
        sys.modules.setdefault("gen_all_meshes", gen_all)
        spec.loader.exec_module(gen_all)
        gen_all.ensure_path(mesh_path)
        return
    import gmsh

    spec = importlib.util.spec_from_file_location("gen_fem_meshes", GEN_FEM_MESHES)
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    print(f"Mesh {mesh_path.name} missing: generating it with tools/gen_fem_meshes.py")
    try:
        gen.gen_impact_bar(5.0 / int(match.group(1)), mesh_path)
    finally:
        if gmsh.isInitialized():
            gmsh.finalize()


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
    # f32 default to match config.optimization.ti_type
    ti.init(
        arch=backend,
        default_fp=ti.f64,
        log_level=ti.CRITICAL,
        fast_math=False,
        kernel_profiler=True,
        offline_cache=True,
    )

    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"

    config_path = Path(config_path).resolve()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    ensure_mesh(raw, config_path.parent)
    config = SimConfig(**raw)

    manager = UnifiedSimManager(config=config)
    manager.run()
    ti.profiler.print_scoped_profiler_info()
    ti.profiler.print_kernel_profiler_info("trace")


if __name__ == "__main__":
    cfg = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    main(cfg)
