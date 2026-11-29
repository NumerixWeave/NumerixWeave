"""Demo 23 driver: single-material HGO fibre-reinforced block, 30° fibre orientation.

Loads ``config.yaml`` (co-located with this script), validates it through
``SimConfig`` (Pydantic v2), and dispatches the run via ``UnifiedSimManager``.

Demonstrates the oriented HGO route:
  * A single HGO (Holzapfel-Gasser-Ogden) fibre-reinforced hyperelastic
    material (``type: HyperElastic``, ``HyperElastic.model: hgo``).
  * Fibre direction ``a0=[1,0,0]`` in the **material frame**.
  * A two-entry orientation palette with ``palette[1] = Rz(30°)`` so the
    global fibre direction is ``a_global = R·a0 = [cos30°, sin30°, 0]``.
  * All elements in region 0 receive ``orient_id=1`` — the 30° rotation.
  * Branch-free per-element rotate-in / rotate-out in the Total-Lagrangian
    integrator: ``F_mat = Rᵀ F R``, ``eval_pk2(F_mat)`` in the
    material frame, push ``(S, C)`` back to the global frame.

The oriented fibre produces a non-trivial shear coupling in the global frame
(σ_xz ≠ 0 under pure Z-stretch), distinguishing it from the unoriented
baseline where the fibre is aligned with Z.

Usage:
    uv run python examples/fem/demos/23_oriented_fibre_hgo/run.py
    uv run python run.py                   # from inside the demo directory
    uv run python run.py path/to/cfg.yaml  # override config
    TI_BACKEND=cuda uv run python run.py   # GPU backend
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
    ti.init(arch=backend, default_fp=ti.f64)

    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"
    config_path = Path(config_path).resolve()

    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    # tifem reads a relative mesh.file against the working directory; resolve it
    # against the config's folder so the demo runs from any directory.
    mesh_file = Path(raw["mesh"]["file"])
    if not mesh_file.is_absolute():
        raw["mesh"]["file"] = str(config_path.parent / mesh_file)
    config = SimConfig(**raw)

    manager = UnifiedSimManager(config=config)
    manager.run()


if __name__ == "__main__":
    cfg = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    main(cfg)
