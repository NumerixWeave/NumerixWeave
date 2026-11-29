#!/usr/bin/env python
"""Quarter-ring HEX8 mesh of the Zhang et al. (2023) expanding SS304L shell (demo fem/26).

Geometry (Zhang 2023 sec. 4.1, Fig. 3, after Lovinger et al. 2011): inner radius 1.75 mm,
outer radius 2.5 mm (0.75 mm wall). The quarter 0 <= theta <= 90 deg is meshed, as the paper's
~20 M-element 3-D count implies (a full ring at h = 5 um and 1 mm height is ~80 M); the two
cut planes carry symmetry rollers. ``--nz 1`` with ``--height`` = one element gives the 2-D
plane-strain slab (u_z = 0 on both faces); ``--height 1e-3`` the paper's 3-D shell.

Node sets (SI metres):

    inner   r = R_i   (boundary pressure p(t), Fig. 8)
    outer   r = R_o   (free surface; velocity probes)
    sym_x   x = 0     (theta = 90 deg plane, u_x = 0)
    sym_y   y = 0     (theta = 0 plane, u_y = 0)
    z_min, z_max      (u_z = 0: plane strain / the paper's fixed end faces)

Elements are ordered (radial i, circumferential j, axial k) with positive Jacobians; the single
cell set "0" maps to material region 0.

Examples
--------
    # 2-D plane strain at the paper's h = 5 um (150 x 786 x 1 = 117,900 HEX8)
    uv run python gen_mesh.py --h 5e-6 --nz 1 --out meshes/shell_2d_h5um.inp

    # coarse 2-D smoke mesh (h = 25 um)
    uv run python gen_mesh.py --h 25e-6 --nz 1 --out meshes/shell_2d_h25um.inp

    # 3-D shell, 1 mm high (paper: h = 5 um everywhere -> ~23.6 M HEX8; see README for the
    # resolutions that fit one GPU)
    uv run python gen_mesh.py --h 10e-6 --height 1e-3 --out meshes/shell_3d_h10um.inp
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

R_INNER = 1.75e-3
R_OUTER = 2.5e-3


def ring_counts(h: float, nz: int | None, height: float | None) -> tuple[int, int, int, float]:
    """``(n_r, n_theta, n_z, height)`` for a target edge ``h`` (outer arc <= h).

    ``height`` defaults to one element (``h``) when ``nz == 1`` (2-D slab).
    """
    n_r = max(1, round((R_OUTER - R_INNER) / h))
    n_t = max(1, math.ceil(0.5 * math.pi * R_OUTER / h))
    if height is None:
        height = h * (nz or 1)
    if nz is None:
        nz = max(1, round(height / h))
    return n_r, n_t, nz, height


def build(n_r: int, n_t: int, n_z: int, height: float):
    """Structured quarter-ring HEX8 ``meshio.Mesh`` with the node sets above."""
    import meshio

    r = np.linspace(R_INNER, R_OUTER, n_r + 1)
    th = np.linspace(0.0, 0.5 * math.pi, n_t + 1)
    z = np.linspace(0.0, height, n_z + 1)
    nr1, nt1 = n_r + 1, n_t + 1

    kk, jj, ii = np.meshgrid(np.arange(n_z + 1), np.arange(nt1), np.arange(nr1), indexing="ij")
    points = np.stack(
        [
            (r[ii] * np.cos(th[jj])).ravel(),
            (r[ii] * np.sin(th[jj])).ravel(),
            z[kk].ravel(),
        ],
        axis=1,
    )
    # Exact zeros on the cut planes (cos(pi/2) is 6e-17), so the symmetry sets are clean.
    points[(jj == n_t).ravel(), 0] = 0.0
    points[(jj == 0).ravel(), 1] = 0.0

    def nid(i, j, k):
        return i + nr1 * (j + nt1 * k)

    k, j, i = np.meshgrid(np.arange(n_z), np.arange(n_t), np.arange(n_r), indexing="ij")
    i, j, k = i.ravel(), j.ravel(), k.ravel()
    # radial x circumferential x axial is right-handed: bottom face (z = k) counter-clockwise.
    cells = np.stack(
        [
            nid(i, j, k),
            nid(i + 1, j, k),
            nid(i + 1, j + 1, k),
            nid(i, j + 1, k),
            nid(i, j, k + 1),
            nid(i + 1, j, k + 1),
            nid(i + 1, j + 1, k + 1),
            nid(i, j + 1, k + 1),
        ],
        axis=1,
    ).astype(np.int64)

    In, Jn, Kn = ii.ravel(), jj.ravel(), kk.ravel()
    point_sets = {
        "inner": np.flatnonzero(In == 0),
        "outer": np.flatnonzero(In == n_r),
        "sym_y": np.flatnonzero(Jn == 0),
        "sym_x": np.flatnonzero(Jn == n_t),
        "z_min": np.flatnonzero(Kn == 0),
        "z_max": np.flatnonzero(Kn == n_z),
    }
    return meshio.Mesh(
        points=points,
        cells=[("hexahedron", cells)],
        point_sets={k_: v.astype(np.int64) for k_, v in point_sets.items()},
        cell_sets={"0": [np.arange(cells.shape[0], dtype=np.int64)]},
    )


def write(path: Path, h: float, nz: int | None = 1, height: float | None = None) -> str:
    """Build and write the mesh; return a one-line summary."""
    import meshio

    n_r, n_t, n_z, height = ring_counts(h, nz, height)
    mesh = build(n_r, n_t, n_z, height)
    path.parent.mkdir(parents=True, exist_ok=True)
    meshio.write(str(path), mesh, file_format="abaqus")
    n_el = n_r * n_t * n_z
    return (
        f"{path.name}: {n_r} x {n_t} x {n_z} = {n_el:,} HEX8, "
        f"{(n_r + 1) * (n_t + 1) * (n_z + 1):,} nodes, h_r = {(R_OUTER - R_INNER) / n_r * 1e6:.2f} um, "
        f"outer arc {0.5 * math.pi * R_OUTER / n_t * 1e6:.2f} um, height {height * 1e3:g} mm"
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--h", type=float, default=5e-6, help="target edge [m] (default 5 um)")
    p.add_argument("--nz", type=int, default=None, help="axial elements (1 = 2-D slab)")
    p.add_argument("--height", type=float, default=None, help="axial height [m]")
    p.add_argument("--out", type=Path, required=True, help="output .inp path")
    a = p.parse_args()
    nz = a.nz if (a.nz is not None or a.height is not None) else 1
    print(write(a.out, a.h, nz, a.height))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
