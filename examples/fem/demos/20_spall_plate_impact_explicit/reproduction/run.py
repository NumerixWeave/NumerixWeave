"""Demo 20 — fine-mesh OFHC spall reproduction runner (Zhang 2021 Fig. 5-7).

Loads ``config.yaml`` (next to this file) into ``SimConfig`` and runs it via
``UnifiedSimManager``. This is the MANUAL / HPC reproduction — not a CI test.

Generate the mesh first (the config points at ``meshes/ofhc_plate_hz5um.inp``)::

    uv run python gen_mesh.py --hz 5e-6 --out meshes/ofhc_plate_hz5um.inp

Then run (GPU strongly recommended — the fine mesh + small explicit dt means a
large step count)::

    TI_BACKEND=cuda uv run python run.py
    uv run python run.py path/to/other_config.yaml     # e.g. the hz2um / hz1um sweep

Outputs land in ``results/demo20_reproduction/`` as VTU + a ``step_diagnostics.csv``.
See README.md for what to extract (free-surface velocity pullback, z_spall,
eta- and mesh-convergence).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml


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

    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    config = SimConfig(**raw)

    # Friendly check: the config references a generated mesh by relative path.
    mesh_file = (Path(config_path).parent / config.mesh.file).resolve()
    if not mesh_file.is_file():
        raise SystemExit(
            f"Mesh not found: {mesh_file}\n"
            f"Generate it first, e.g.:\n"
            f"  uv run python {here / 'gen_mesh.py'} --hz 5e-6 "
            f"--out {here / config.mesh.file}"
        )

    manager = UnifiedSimManager(config=config)
    manager.run()

    ti.profiler.print_scoped_profiler_info()
    ti.profiler.print_kernel_profiler_info("trace")


if __name__ == "__main__":
    cfg = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    main(cfg)
