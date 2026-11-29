"""Demo 01b: Three-phase liquid layer at grain boundary, 3D (z-periodic).

Same physics as demo 01a (Case_1 / CASE_2 initialisation) but extruded into
3D with a periodic z axis.  Purpose: verify the 3D grid + periodic-BC code
path without introducing a spurious z-face artefact.

Domain: 60x30x16 nm.  Steps: 5 000.

Usage::

    TI_BACKEND=cpu uv run python examples/pf/demos/01b_three_phase_liquid_layer_gb_3d/run.py
"""

from __future__ import annotations

import sys
from pathlib import Path


def main(config_path: Path | None = None) -> None:
    from tipf.backend import init_taichi_from_env, with_working_precision
    from tipf.Sim_managers.config.loader import load_sim_config
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    # Metal runs in f32 (experimental; no f64 there), CPU/CUDA in f64.
    _, ti_type = init_taichi_from_env()

    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"

    cfg = load_sim_config(config_path)
    cfg = with_working_precision(cfg, ti_type)
    manager = UnifiedSimManager(config=cfg)
    manager.run()


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    main(path)
