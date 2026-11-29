"""Demo 04b: Notched Round Bar — GTN Ductile Damage, QUASI-STATIC.

Quasi-static companion to demo-04 (explicit dynamic GTN). Solves the same
quarter-symmetry notched round bar with the GTN void model under a
Newton-Krylov quasi-static load-stepping scheme. The implicit Aravas return
map (``GTN.update_flag: implicit``) stalls at nucleation onset on this
geometry, so — per the calibration cascade in ``config.yaml`` / ``README.md`` —
the demo ships the rate-tangent path with the PHICHK σ̄-Newton corrector
(``GTN.update_flag: rate_tangent`` + ``corrector: newton_sbar``), which
converges with monotonic sub-coalescence porosity growth (peak f < 0.10).

Thin shim: load ``config.yaml`` (co-located), validate through ``SimConfig``,
and dispatch via ``UnifiedSimManager(config=cfg).run()``.

``mesh.file`` is resolved relative to the current working directory by
``MeshFactory``, so this shim ``chdir``s to its own directory first — that lets
the run command work from anywhere::

    uv run python examples/fem/demos/04b_gtn_round_bar_quasistatic/run.py
    uv run python run.py                  # from the demo directory
    TI_BACKEND=cuda uv run python run.py  # override Taichi backend
"""

from __future__ import annotations

import importlib.util
import os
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
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    # MeshFactory resolves ``mesh.file`` relative to CWD; chdir to the demo dir
    # so the relative ``meshes/round_bar_quarter.inp`` path always resolves.
    demo_dir = Path(__file__).resolve().parent
    os.chdir(demo_dir)

    backend_name = os.environ.get("TI_BACKEND", "cpu").lower()
    backend = {
        "cpu": ti.cpu,
        "cuda": ti.cuda,
        "metal": ti.metal,
        "vulkan": ti.vulkan,
    }.get(backend_name, ti.cpu)
    ti.init(arch=backend, default_fp=ti.f64)

    if config_path is None:
        config_path = demo_dir / "config.yaml"
    ensure_mesh(Path(config_path))

    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    config = SimConfig(**raw)

    manager = UnifiedSimManager(config=config)
    manager.run()


if __name__ == "__main__":
    cfg = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    main(cfg)
