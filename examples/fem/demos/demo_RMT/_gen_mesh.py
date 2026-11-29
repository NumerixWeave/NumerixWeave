"""Generate the structured HEX8 mesh for demo_RMT.

A rectangular bar of L=12mm, W=4mm, t=0.05mm, meshed with 0.05mm
HEX8 elements. Geometry centered on the y/z midspan so:
    x ∈ [0, L],    y ∈ [-W/2, +W/2],    z ∈ [0, t]
and the centerline of the bar lies on z = t/2, y = 0.

Element layout (defaults to 240 x 80 x 1):
    NEX = L/h = 240    along x  (length)
    NEY = W/h =  80    along y  (width)
    NEZ = 1            along z  (thickness -- single element through)

Imperfection (seed): the width is narrowed about midspan,
    y -> y * (1 - a * exp(-((x - L/2) / w)^2)),
with a = 0.02 (2 % width reduction at x = L/2) and w = 0.5 mm by default.
A perfectly uniform bar pulled from the demo's start ramp stays uniform
(nothing selects where a neck should form); the seed fixes the neck at
midspan. ``--seed-amp 0`` writes the uniform bar.

Point sets written to the Abaqus .inp:
    end_x_neg   -- nodes on x = 0       (left end)
    end_x_pos   -- nodes on x = L       (right end)
    thickness_low   -- nodes on z = 0
    thickness_high  -- nodes on z = t

Mesh is written in mm (SI-mm). The YAML loader's ``mesh.scale_factor:
1.0e-3`` converts to metres at load time so the rest of the pipeline
runs in SI-m.

Usage:
    uv run python _gen_mesh.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import meshio
import numpy as np

HERE = Path(__file__).parent


def build(
    NEX: int,
    NEY: int,
    NEZ: int,
    Lx_mm: float,
    Ly_mm: float,
    Lz_mm: float,
    seed_amp: float = 0.0,
    seed_width_mm: float = 0.5,
) -> meshio.Mesh:
    """Return a meshio.Mesh of structured HEX8 elements + point sets, width-seeded at midspan."""
    nx, ny, nz = NEX + 1, NEY + 1, NEZ + 1
    xs = np.linspace(0.0, Lx_mm, nx)
    ys = np.linspace(-0.5 * Ly_mm, +0.5 * Ly_mm, ny)
    zs = np.linspace(0.0, Lz_mm, nz)

    # Lexicographic node ordering: i + nx*(j + ny*k)
    points = np.empty((nx * ny * nz, 3), dtype=np.float64)
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                idx = i + nx * (j + ny * k)
                points[idx] = (xs[i], ys[j], zs[k])
    x_rel = (points[:, 0] - 0.5 * Lx_mm) / seed_width_mm
    points[:, 1] *= 1.0 - seed_amp * np.exp(-(x_rel**2))

    def nid(i: int, j: int, k: int) -> int:
        return i + nx * (j + ny * k)

    # Standard CCW HEX8 node ordering (bottom face, then top face).
    cells = np.empty((NEX * NEY * NEZ, 8), dtype=np.int64)
    e = 0
    for k in range(NEZ):
        for j in range(NEY):
            for i in range(NEX):
                cells[e] = [
                    nid(i, j, k),
                    nid(i + 1, j, k),
                    nid(i + 1, j + 1, k),
                    nid(i, j + 1, k),
                    nid(i, j, k + 1),
                    nid(i + 1, j, k + 1),
                    nid(i + 1, j + 1, k + 1),
                    nid(i, j + 1, k + 1),
                ]
                e += 1

    # Point sets (1-based for Abaqus .inp).
    eps = 1e-9 * max(Lx_mm, Ly_mm, Lz_mm)
    end_x_neg = np.where(np.abs(points[:, 0] - 0.0) < eps)[0]
    end_x_pos = np.where(np.abs(points[:, 0] - Lx_mm) < eps)[0]
    z_low = np.where(np.abs(points[:, 2] - 0.0) < eps)[0]
    z_high = np.where(np.abs(points[:, 2] - Lz_mm) < eps)[0]

    return meshio.Mesh(
        points=points,
        cells=[("hexahedron", cells)],
        point_sets={
            "end_x_neg": end_x_neg,
            "end_x_pos": end_x_pos,
            "thickness_low": z_low,
            "thickness_high": z_high,
        },
        cell_sets={"bulk": [np.arange(cells.shape[0], dtype=np.int64)]},
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=HERE / "meshes" / "bar_12x4x0p05.inp")
    p.add_argument("--Lx-mm", type=float, default=12.0)
    p.add_argument("--Ly-mm", type=float, default=4.0)
    p.add_argument("--Lz-mm", type=float, default=0.05)
    p.add_argument(
        "--h-mm", type=float, default=0.05, help="Edge length in mm (default 0.05 -> 240 x 80 x 1)"
    )
    p.add_argument(
        "--seed-amp",
        type=float,
        default=0.02,
        help="Relative width reduction at midspan (default 0.02; 0 = uniform bar)",
    )
    p.add_argument(
        "--seed-width-mm", type=float, default=0.5, help="Gaussian width w of the seed [mm]"
    )
    a = p.parse_args()

    NEX = round(a.Lx_mm / a.h_mm)
    NEY = round(a.Ly_mm / a.h_mm)
    NEZ = max(round(a.Lz_mm / a.h_mm), 1)
    assert abs(NEX * a.h_mm - a.Lx_mm) < 1e-9, "Lx not divisible by h"
    assert abs(NEY * a.h_mm - a.Ly_mm) < 1e-9, "Ly not divisible by h"

    mesh = build(NEX, NEY, NEZ, a.Lx_mm, a.Ly_mm, a.Lz_mm, a.seed_amp, a.seed_width_mm)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    meshio.write(a.out, mesh, file_format="abaqus")
    print(
        f"Wrote {a.out}\n"
        f"  HEX8 grid: {NEX} x {NEY} x {NEZ} = {NEX * NEY * NEZ:,} elements, "
        f"{mesh.points.shape[0]:,} nodes\n"
        f"  bounds (mm): x=[0, {a.Lx_mm}], y=[{-a.Ly_mm / 2}, {a.Ly_mm / 2}], z=[0, {a.Lz_mm}]\n"
        f"  seed: width x (1 - {a.seed_amp} exp(-((x - {a.Lx_mm / 2}) / {a.seed_width_mm})^2))\n"
        f"  point sets: {sorted(mesh.point_sets)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
