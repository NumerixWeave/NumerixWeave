"""Demo 28: composite boxels with a Chen (2021) cohesive interface on a voxel HEX8 bar.

A two-phase bar (8 x 2 x 2 elements of 1 mm, 4^3 fine voxels each) is cut by the oblique plane
``x + 0.5 z = 4 mm``. tiprpo writes the voxel HEX8 mesh and the per-element geometry; tifem's
``composite_boxel`` route runs the cut elements with ticonstit's surface-jump laminate, whose
interface follows the frictionless Chen-2021 traction-separation law with damage per Gauss
point. The end of the bar is pulled past the interface strength, unloaded and reloaded.

The route is experimental (``allow_experimental: true``): quasi-static small strain, full
HEX8, f64.

Usage:
    uv run python examples/fem/demos/28_composite_boxel_chen_interface/run.py
"""

from __future__ import annotations

import glob
import os
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
ELEMENT_MM = 1.0
BLOCK = 4
SHAPE = (8, 2, 2)


def labels_xyz() -> np.ndarray:
    """Fine phase labels: phase 0 below the plane x + 0.5 z = 4 mm, phase 1 above."""
    h = ELEMENT_MM * 1.0e-3
    fine = [n * BLOCK for n in SHAPE]
    axes = [(np.arange(n) + 0.5) * h / BLOCK for n in fine]
    X, _Y, Z = np.meshgrid(*axes, indexing="ij")
    return np.where(X + 0.5 * Z < 4.0e-3, 0, 1).astype(np.int64)


def ensure_mesh(raw: dict, config_dir: Path) -> None:
    """Write ``mesh.file`` and ``composite_boxel.geometry`` (relative to ``config_dir``) if missing."""
    from tiprpo.pre.mesh.voxel_hex8 import write_voxel_hex8_mesh
    from tiprpo.pre.microstructure.composite_boxel_mesh import (
        composite_boxel_hex8_mesh,
        write_composite_boxel_geometry,
    )

    mesh_path = Path(config_dir) / raw["mesh"]["file"]
    geometry_path = Path(config_dir) / raw["composite_boxel"]["geometry"]
    if mesh_path.is_file() and geometry_path.is_file():
        return
    mesh, geom = composite_boxel_hex8_mesh(labels_xyz(), BLOCK, ELEMENT_MM * 1.0e-3)
    write_voxel_hex8_mesh(mesh_path, mesh)
    write_composite_boxel_geometry(geometry_path, geom)


def summarize(out_dir: Path) -> list[dict]:
    """Per step: end displacement (m), mean axial stress (Pa), max and committed-max damage."""
    rows = []
    for step in sorted(glob.glob(str(out_dir / "step_*"))):
        u = np.load(Path(step) / "displacement.npy")
        s = np.load(Path(step) / "stress.npy")
        z = np.load(Path(step) / "interface_z.npy")
        rows.append(
            {
                "u_end": float(u[:, 0].max()),
                "sigma_xx": float(s[..., 0].mean()),
                "z_max": float(z.max()),
                "n_damaged": int(np.count_nonzero(z > 0.0)),
            }
        )
    return rows


def main(config_path: Path | None = None, *, n_steps: int | None = None) -> list[dict]:
    import taichi as ti

    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    backend = {"cpu": ti.cpu, "cuda": ti.cuda}.get(os.environ.get("TI_BACKEND", "cpu"), ti.cpu)
    ti.init(arch=backend, default_fp=ti.f64)

    config_path = Path(config_path or HERE / "config.yaml")
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if n_steps is not None:
        raw["solver"]["time"]["n_steps"] = n_steps
        raw["solver"]["time"]["dt"] = raw["solver"]["time"]["total"] / n_steps
    os.chdir(config_path.parent)
    ensure_mesh(raw, config_path.parent)
    (config_path.parent / raw["output"]["directory"]).mkdir(parents=True, exist_ok=True)
    manager = UnifiedSimManager(config=SimConfig(**raw))
    manager.run()

    rows = summarize(Path(raw["output"]["directory"]))
    n_cut = int(np.count_nonzero(np.load(raw["composite_boxel"]["geometry"])["kind"] == 1))
    print(f"elements: {int(np.prod(SHAPE))} ({n_cut} cut by the interface)")
    print(
        f"{'step':>4} {'u_end [um]':>11} {'<sigma_xx> [MPa]':>17} {'z_max':>7} {'damaged GPs':>12}"
    )
    for i, row in enumerate(rows, 1):
        print(
            f"{i:>4} {row['u_end'] * 1e6:>11.3f} {row['sigma_xx'] / 1e6:>17.4f} "
            f"{row['z_max']:>7.4f} {row['n_damaged']:>12d}"
        )
    return rows


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else None)
