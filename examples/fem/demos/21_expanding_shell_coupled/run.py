"""Demo 21 — SS304L coupled spall+ASB explicit PFF runner (Zhang et al. 2023).

Loads ``config.yaml`` (next to this file) into ``SimConfig`` and runs it via
``UnifiedSimManager``.

This is a MANUAL / HPC reproduction run — NOT a CI test. The CI regression
lives in ``apps/tifem/tests/regression/test_demo21_coupled_explicit.py``.

Generate the mesh first (b=10 um => need h_z < b/2 = 5 um)::

    # Fine-mesh production run (h_z = 2.5 um over 5 mm specimen)
    uv run python gen_mesh.py --lz 5e-3 --hz 2.5e-6 \\
        --out meshes/ss304l_fine_hz2p5um.inp

    # Update config.yaml: mesh.file: meshes/ss304l_fine_hz2p5um.inp
    # (or pass a custom config on the command line)

Then run (GPU strongly recommended — fine mesh + small explicit dt = large step count)::

    TI_BACKEND=cuda uv run python run.py                # tifem does not run on Apple Metal
    uv run python run.py path/to/other_config.yaml      # alternate config

Outputs land in ``results/demo21_ss304l_coupled/`` (configurable via
``output.directory``) as VTU files + a ``step_diagnostics.csv``.

See README.md for:
  - The full paper-reproduction recipe (h_z sweep, mesh convergence)
  - Post-processing steps (free-surface velocity pullback, spall-plane location)
  - Randomized yield strength recipe for ASB nucleation realism
  - Degeneration check (suppress d_s -> matches single-field spall)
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
    config names no mesh). tifem reads a relative ``mesh.file`` against the
    working directory, so ``main`` passes this path on and the demo runs from
    any directory.
    """
    spec = importlib.util.spec_from_file_location("gen_all_meshes", GEN_ALL_MESHES)
    gen = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("gen_all_meshes", gen)
    spec.loader.exec_module(gen)
    return gen.ensure_for_config(Path(config_path))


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

    here = Path(__file__).parent
    if config_path is None:
        config_path = here / "config.yaml"

    mesh_path = ensure_mesh(config_path)
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    if mesh_path is not None:
        raw["mesh"]["file"] = str(mesh_path)
    config = SimConfig(**raw)

    # Friendly check: config references a mesh by relative path.
    mesh_file = (Path(config_path).parent / config.mesh.file).resolve()
    if not mesh_file.is_file():
        raise SystemExit(
            f"Mesh not found: {mesh_file}\n"
            f"Generate it first, e.g.:\n"
            f"  uv run python {here / 'gen_mesh.py'} --lz 5e-3 --hz 2.5e-6 \\\n"
            f"      --out {here / 'meshes' / 'ss304l_fine_hz2p5um.inp'}\n"
            f"Then update config.yaml: mesh.file: meshes/ss304l_fine_hz2p5um.inp"
        )

    manager = UnifiedSimManager(config=config)
    manager.run()

    ti.profiler.print_scoped_profiler_info()
    ti.profiler.print_kernel_profiler_info("trace")


if __name__ == "__main__":
    cfg = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    main(cfg)
