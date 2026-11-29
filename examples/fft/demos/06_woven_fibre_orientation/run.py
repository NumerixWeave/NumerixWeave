"""Demo 06: Woven fibre-HGO ply with per-tow local orientation (finite strain).

Runs a finite-strain FFT-Galerkin homogenization of a plain-weave composite on a
24^3 voxel grid. Three phases — an isotropic Neo-Hookean matrix, warp tows, and
weft tows — where the warp and weft tows are the SAME oriented HGO fibre material
differing ONLY by their local orientation (a palette entry per tow family). The
macroscopic load is an off-axis shear (F_xy) so the in-plane-tilted fibres carry
asymmetric stress and the per-tow orientation is visible in the PK1 field <P>.

A second config, ``config_hill.yaml``, swaps the stateless HGO tows for
finite-strain anisotropic (Hill 1948) PLASTIC tows (the P4-3 oriented history
route, MINRES inner solve).

Usage:
    # HGO variant (default):
    TI_BACKEND=cpu uv run python examples/fft/demos/06_woven_fibre_orientation/run.py
    # oriented-Hill variant:
    TI_BACKEND=cpu uv run python examples/fft/demos/06_woven_fibre_orientation/run.py \
        examples/fft/demos/06_woven_fibre_orientation/config_hill.yaml
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import yaml


def _resolve_microstructure_path(raw: dict, config_path: Path) -> None:
    """Resolve a relative ``voxel_file`` path against the config directory.

    ``tifft``'s ``voxel_file`` loader opens the path as given (CWD-relative), so
    rewriting it to an absolute path here lets the demo run from anywhere (e.g.
    the repo root, as the README documents).
    """
    params = raw.get("microstructure", {}).get("params", {})
    path = params.get("path")
    if path and not Path(path).is_absolute():
        params["path"] = str((config_path.parent / path).resolve())


def main(config_path: Path | None = None) -> None:
    import taichi as ti

    from tifft.Sim_managers.config.schema import SimConfig
    from tifft.Sim_managers.unified_manager import UnifiedSimManager

    backend = {
        "cpu": ti.cpu,
        "cuda": ti.cuda,
        "metal": ti.metal,
        "vulkan": ti.vulkan,
    }[os.environ.get("TI_BACKEND", "cpu").lower()]
    ti.init(arch=backend, default_fp=ti.f64)
    ti.set_logging_level("critical")

    if config_path is None:
        config_path = Path(__file__).parent / "config.yaml"
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    _resolve_microstructure_path(raw, Path(config_path))
    config = SimConfig(**raw)

    manager = UnifiedSimManager(config=config)
    manager.run()


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    main(path)
