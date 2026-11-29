"""Demo 20: explicit forward-Euler spall phase-field on OFHC copper plate impact.

Exercises the ``solver_approach="explicit"`` path (P1-4/P1-5) on a 1-D-like
plate-impact spall problem: OFHC copper, Johnson-Cook plasticity with an elastic
bulk response (no EOS; the EOS version is demo fem/25), Zhang 2021 PF-CZM spall
criterion.

The strategy is dispatched by ``SolveStrategyOrchestrator.create()`` as
``ExplicitForwardEulerPFFStrategy`` when it finds::

    analysis_type    = "explicit_dynamic"
    damage.model     = "phase_field"
    damage.solver_approach = "explicit"

One forward-Euler nodal damage sweep replaces the implicit inner CG/FISTA
solve that the base ``ExplicitDynamicPFFStrategy`` uses.

Usage::

    uv run python run.py                         # CPU, config.yaml next to this file
    uv run python run.py path/to/config.yaml     # custom config
    TI_BACKEND=cuda uv run python run.py         # GPU backend

For the full OFHC plate-impact reproduction (h = 5/2/1 µm, Zhang 2021
Fig.5-7), see README.md.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

import yaml

DEMO_DIR = Path(__file__).resolve().parent
# Default quick-run mesh, built on first run (gitignored): a 10 mm OFHC plate
# (impact axis z, SI metres) with 200 um cubic HEX8 elements, so h < b/2 = 250 um
# resolves the PF length b = 500 um. 2 x 2 x 50 elements, 459 nodes.
DEFAULT_MESH = "ofhc_plate_10mm.inp"
DEFAULT_MESH_DIMS = {
    "lx": 4.0e-4,
    "ly": 4.0e-4,
    "lz": 1.0e-2,
    "ncx": 2,
    "ncy": 2,
    "ncz": 50,
}


def ensure_plate_mesh(raw: dict, config_dir: Path) -> None:
    """Build the default plate mesh with ``reproduction/gen_mesh.py`` if missing.

    A relative mesh path is resolved against the config's directory and pinned
    as absolute so the run does not depend on the current working directory.
    """
    mesh_path = Path(raw["mesh"]["file"])
    if not mesh_path.is_absolute():
        mesh_path = config_dir / mesh_path
    raw["mesh"]["file"] = str(mesh_path)
    if mesh_path.exists():
        return
    if mesh_path.name != DEFAULT_MESH:
        raise FileNotFoundError(
            f"mesh {mesh_path} not found; build it with reproduction/gen_mesh.py"
        )
    import meshio

    spec = importlib.util.spec_from_file_location(
        "gen_mesh", DEMO_DIR / "reproduction" / "gen_mesh.py"
    )
    gen_mesh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen_mesh)
    mesh = gen_mesh.build(**DEFAULT_MESH_DIMS)
    mesh_path.parent.mkdir(parents=True, exist_ok=True)
    meshio.write(str(mesh_path), mesh, file_format="abaqus")
    print(f"Mesh {mesh_path.name} missing: generated it with reproduction/gen_mesh.py")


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

    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    ensure_plate_mesh(raw, Path(config_path).resolve().parent)
    config = SimConfig(**raw)

    manager = UnifiedSimManager(config=config)
    manager.run()

    ti.profiler.print_scoped_profiler_info()
    ti.profiler.print_kernel_profiler_info("trace")


if __name__ == "__main__":
    cfg = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    main(cfg)
