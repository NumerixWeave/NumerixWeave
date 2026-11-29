"""Demo 05: Binary Allen-Cahn, 3D, mixed Dirichlet/Neumann boundary.

A single order-parameter (species-free) binary Allen-Cahn model on a small
8x8x8 grid, exercising schema-version-2 field-keyed boundary conditions with a
MIXED policy on the scalar ``phis`` field:

* x axis -> Dirichlet (phi = 1 at x_min, phi = 0 at x_max);
* y axis -> homogeneous Neumann;
* z axis -> homogeneous Neumann.

Purpose: demonstrate a mixed Dirichlet/Neumann 3D configuration end-to-end
(construction + a short explicit-FD run) for the boundary-conditions phase.

Usage::

    TI_BACKEND=cpu uv run python examples/pf/demos/05_binary_allen_cahn_mixed_bc_3d/run.py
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
