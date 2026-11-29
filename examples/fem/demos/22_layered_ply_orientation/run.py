"""Demo 22 driver: 4-ply laminate, orthotropic elastic, per-ply orientation.

Loads ``config.yaml`` (co-located with this script), validates it through
``SimConfig`` (Pydantic v2), and dispatches the run via ``UnifiedSimManager``.

Demonstrates the anisotropic orientation pipeline:
  * A single orthotropic material (``type: Elastic``, ``model: anisotropic``,
    ``C_voigt`` 6×6 stiffness tensor) shared across all four ply regions.
  * A palette of four ply angles (0° / 45° / 90° / 135°≡−45°), each expressed
    as ``axis_angle`` about Z in the ``orientation`` block.
  * Per-element ``orient_id`` assigned from mesh ELSETs (regions 1–4) to the
    palette entries via ``orientation.assignments``.
  * Branch-free per-element rotate-in / rotate-out in the Total-Lagrangian
    elastic integrator: ``F_mat = Rᵀ F R``, ``eval_pk2(F_mat)`` in the
    material frame, push ``(S, C)`` back to the global frame.

The per-ply oriented response manifests as distinct stress/strain fields in
each ply layer: ply 1 (0°) is stiffer along global X; ply 3 (90°) is stiffer
along global Y; plies 2 and 4 (±45°) show coupled shear–normal response.

Usage:
    uv run python examples/fem/demos/22_layered_ply_orientation/run.py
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
