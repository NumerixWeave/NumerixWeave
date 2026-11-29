"""Demo 01a: Three-phase liquid layer at grain boundary, 2D.

Physics from ``examples/pf/legacy_analysis/cases/Case_1.yaml`` (CASE_2 initialisation):
three-phase KKS model with equal interface energies (gamma_ij = 1.0 for
all pairs) and antitrapping current on solid-liquid pairs.  The initial
condition places a thin liquid film along the grain boundary between two
solid grains.

Domain: 60x30 nm (shrunk from the legacy 1000x100 nm for CI tractability).
Steps:  5 000 (vs. 10^9 in the upstream case).

Usage::

    TI_BACKEND=cpu uv run python examples/pf/demos/01a_three_phase_liquid_layer_gb_2d/run.py
    # Metal (Apple Silicon) is experimental and runs in f32, not f64:
    TI_BACKEND=metal uv run python examples/pf/demos/01a_three_phase_liquid_layer_gb_2d/run.py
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
