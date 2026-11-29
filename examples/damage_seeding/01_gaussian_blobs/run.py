"""Gaussian-blob damage seeding example.

Plants a stochastic population of anisotropic Gaussian defect blobs into a
phase-field damage variable defined on a regular 3D node grid, then writes
the result as a VTI for ParaView inspection.

This is the natural choice when the simulation needs distributed initial
damage (porosity, inclusions, microcracks) rather than a single sharp
crack. The seeder runs on Taichi GPU kernels and is essentially free
once the parameter array is built.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import taichi as ti

from tiprpo.post.voxel.vti_writer import VTIWriter
from tiprpo.pre.damage_seeding import (
    draw_gaussians_with_poisson,
    seed_damage_with_gaussians,
)


def main() -> Path:
    ti.init(arch=ti.cpu)

    nx, ny, nz = 64, 64, 64
    h = 1.0  # node spacing
    n_nodes = nx * ny * nz

    position = ti.Vector.field(3, dtype=ti.f32, shape=n_nodes)
    damage = ti.field(dtype=ti.f32, shape=n_nodes)

    ix = np.arange(nx, dtype=np.float32)
    iy = np.arange(ny, dtype=np.float32)
    iz = np.arange(nz, dtype=np.float32)
    Xg, Yg, Zg = np.meshgrid(ix, iy, iz, indexing="ij")
    coords = np.stack([Xg, Yg, Zg], axis=-1).reshape(n_nodes, 3) * h
    position.from_numpy(coords.astype(np.float32))

    bbox_min = np.array([4.0 * h, 4.0 * h, 4.0 * h], dtype=np.float32)
    bbox_max = np.array([(nx - 4) * h, (ny - 4) * h, (nz - 4) * h], dtype=np.float32)
    params = draw_gaussians_with_poisson(
        K=40,
        min_corner=bbox_min,
        max_corner=bbox_max,
        min_distance=6.0 * h,
        ranges={
            "cx": (2.0 * h, 4.0 * h),  # flat-top cutoff radii
            "cy": (2.0 * h, 4.0 * h),
            "cz": (2.0 * h, 4.0 * h),
            "dx": (1.5 * h, 3.5 * h),  # Gaussian decay scales
            "dy": (1.5 * h, 3.5 * h),
            "dz": (1.5 * h, 3.5 * h),
            "steepness": (12.0, 18.0),
        },
        seed=2025,
    )
    print(f"sampled {params.shape[0]} Gaussian defect centres")

    seed_damage_with_gaussians(
        position=position,
        damage=damage,
        params_np=params,
        grid_cell_size=max(4.0 * h, 1e-3),
        default_steepness=15.0,
        gaussian_threshold=1e-4,
        pad=2.0 * h,
    )

    damage_np = damage.to_numpy().reshape((nx, ny, nz))
    damage_np = np.clip(damage_np, 0.0, 1.0)
    print(
        f"damage stats: min={damage_np.min():.4f}, max={damage_np.max():.4f}, "
        f"mean={damage_np.mean():.4f}, frac>0.1={(damage_np > 0.1).mean():.4f}"
    )

    out_dir = Path(__file__).resolve().parent
    out_path = out_dir / "damage.vti"
    # VTI cell data: arrays must match the cell extent (nx-1, ny-1, nz-1).
    # Trim the node-valued damage by averaging onto cell centres.
    cell_damage = 0.125 * (
        damage_np[:-1, :-1, :-1]
        + damage_np[1:, :-1, :-1]
        + damage_np[:-1, 1:, :-1]
        + damage_np[:-1, :-1, 1:]
        + damage_np[1:, 1:, :-1]
        + damage_np[1:, :-1, 1:]
        + damage_np[:-1, 1:, 1:]
        + damage_np[1:, 1:, 1:]
    )
    VTIWriter.write(
        path=out_path,
        origin=(0.0, 0.0, 0.0),
        spacing=(h, h, h),
        dims=(nx - 1, ny - 1, nz - 1),
        fields={"damage": cell_damage.astype(np.float32)},
    )
    print(f"wrote {out_path}")
    return out_path


if __name__ == "__main__":
    main()
