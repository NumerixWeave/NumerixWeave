"""Demo 02a: Three-phase grooving with anisotropic interface energies, 2D.

Physics from ``examples/pf/legacy_analysis/cases/Case_18.yaml`` (CASE_5 initialisation):
three-phase KKS model with γ₁₂ = 3.0 (solid-solid pair) and
γ₁₃ = γ₂₃ = 1.0 (solid-liquid pairs).  The asymmetry drives a
triple-junction grooving geometry whose equilibrium dihedral angle is
given by Young's equation.

Domain: 250x100 nm (shrunk from the legacy 1000x100 nm).  Steps: 20 000.

Usage::

    TI_BACKEND=cpu uv run python examples/pf/demos/02a_three_phase_grooving_dihedral_2d/run.py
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
