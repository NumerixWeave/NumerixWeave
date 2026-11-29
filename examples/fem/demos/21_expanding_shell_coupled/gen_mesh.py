#!/usr/bin/env python
"""Structured HEX8 plate-impact mesh generator (Demo 21 — SS304L coupled spall+ASB).

Builds a uniform HEX8 box ``[0,Lx] x [0,Ly] x [0,Lz]`` (SI metres) with six
node sets the demo config consumes:

    impact_face  -> z = 0    (V/2 velocity-pulse loading)
    free_face    -> z = Lz   (traction-free spall / reflection face)
    x_min, x_max -> x faces  } lateral roller / symmetry BCs:
    y_min, y_max -> y faces  } u_x=0 on x faces, u_y=0 on y faces => uniaxial
                               strain (the central plate-impact stress state in
                               a genuine 3D mesh).

and an integer ``"0"`` cell set. Written as Abaqus ``.inp`` via meshio (a tifem
core dependency), so the config can load it with ``element_type: hex8`` and
``scale_factor: 1.0`` (coordinates are already in metres).

This generator is structurally identical to the one in
``examples/fem/demos/20_spall_plate_impact_explicit/reproduction/gen_mesh.py``
(demo 20 OFHC Cu spall reproduction). The physics is different: SS304L
coupled spall+ASB (Zhang et al. 2023), so b = 10 µm, requiring h_z < 5 µm for
a physically resolved run. The coarse CI mesh (nz = 4, h_z ≈ 2.5 mm) is
used by the regression test and is qualitative only.

--------------------------------------------------------------------------
Node ordering and HEX8 connectivity
--------------------------------------------------------------------------
    nid(i, j, k) = i + nx*(j + ny*k)            # nx = ncx+1, ny = ncy+1
    hex = [n0, n1, n2, n3,  n4, n5, n6, n7]     # bottom CCW, then top CCW

--------------------------------------------------------------------------
Mesh-resolution notes (SS304L, Zhang 2023)
--------------------------------------------------------------------------
Both spall (b_t = 10 µm) and ASB (b_s = 10 µm) length scales are identical,
so the same mesh controls both. Physical resolution requires h_z < b/2 = 5 µm.

Examples
--------
    # Fine-mesh reproduction: 5 mm specimen, h_z = 2.5 um, 2x2 cross-section
    uv run python gen_mesh.py --lz 5e-3 --hz 2.5e-6 --out meshes/ss304l_fine_hz2p5um.inp

    # Mesh-convergence sweeps (h = 5, 2.5, 1 um)
    uv run python gen_mesh.py --lz 5e-3 --hz 5e-6   --out meshes/ss304l_hz5um.inp
    uv run python gen_mesh.py --lz 5e-3 --hz 1e-6   --out meshes/ss304l_hz1um.inp

    # Coarse CI mesh (h_z = lz/nz, qualitative smoke only)
    uv run python gen_mesh.py --nz 4 --ncx 2 --ncy 2 --out meshes/ss304l_ci_coarse.inp
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

try:
    import meshio
except ImportError as exc:  # pragma: no cover - meshio is a tifem core dep
    raise SystemExit(
        "meshio is required (it is a tifem core dependency). "
        "Run from the workspace venv: `uv run python gen_mesh.py ...`"
    ) from exc


def build(lx: float, ly: float, lz: float, ncx: int, ncy: int, ncz: int) -> meshio.Mesh:
    """Return a structured HEX8 ``meshio.Mesh`` (SI metres) with face node sets."""
    nx, ny, nz = ncx + 1, ncy + 1, ncz + 1
    xs = np.linspace(0.0, lx, nx)
    ys = np.linspace(0.0, ly, ny)
    zs = np.linspace(0.0, lz, nz)

    # Lexicographic node ordering: nid(i, j, k) = i + nx*(j + ny*k).
    points = np.empty((nx * ny * nz, 3), dtype=np.float64)
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                points[i + nx * (j + ny * k)] = (xs[i], ys[j], zs[k])

    def nid(i: int, j: int, k: int) -> int:
        return i + nx * (j + ny * k)

    cells = np.empty((ncx * ncy * ncz, 8), dtype=np.int64)
    e = 0
    for k in range(ncz):
        for j in range(ncy):
            for i in range(ncx):
                cells[e] = (
                    nid(i, j, k),
                    nid(i + 1, j, k),
                    nid(i + 1, j + 1, k),
                    nid(i, j + 1, k),
                    nid(i, j, k + 1),
                    nid(i + 1, j, k + 1),
                    nid(i + 1, j + 1, k + 1),
                    nid(i, j + 1, k + 1),
                )
                e += 1

    eps = 1.0e-9 * max(lx, ly, lz)
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    point_sets = {
        # impact-axis faces (z) — loading + free-surface spall/reflection
        "impact_face": np.where(z < eps)[0].astype(np.int64),
        "free_face": np.where(z > lz - eps)[0].astype(np.int64),
        # lateral faces — roller / symmetry BCs for uniaxial strain (3D plate)
        "x_min": np.where(x < eps)[0].astype(np.int64),
        "x_max": np.where(x > lx - eps)[0].astype(np.int64),
        "y_min": np.where(y < eps)[0].astype(np.int64),
        "y_max": np.where(y > ly - eps)[0].astype(np.int64),
    }

    return meshio.Mesh(
        points=points,
        cells=[("hexahedron", cells)],
        point_sets=point_sets,
        # Integer-parseable cell-set name maps to material region id 0
        # (config `materials: - id: 0, regions: [0]`).
        cell_sets={"0": [np.arange(cells.shape[0], dtype=np.int64)]},
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--lx", type=float, default=1.0e-4, help="cross-section x [m] (default 100 um)")
    p.add_argument("--ly", type=float, default=1.0e-4, help="cross-section y [m] (default 100 um)")
    p.add_argument("--lz", type=float, default=5.0e-3, help="impact-axis length [m] (default 5 mm)")
    p.add_argument("--ncx", type=int, default=2, help="cross-section elements in x (default 2)")
    p.add_argument("--ncy", type=int, default=2, help="cross-section elements in y (default 2)")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--hz", type=float, default=None, help="z element edge [m]; nz = round(lz/hz)")
    g.add_argument("--nz", type=int, default=None, help="z element count (overrides --hz)")
    p.add_argument("--out", type=Path, required=True, help="output .inp path")
    a = p.parse_args()

    if a.nz is not None:
        ncz = a.nz
    elif a.hz is not None:
        ncz = max(1, round(a.lz / a.hz))
    else:
        ncz = 2000  # default: h_z = 2.5 um over a 5 mm bar

    mesh = build(a.lx, a.ly, a.lz, a.ncx, a.ncy, ncz)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    meshio.write(str(a.out), mesh, file_format="abaqus")

    n_el = a.ncx * a.ncy * ncz
    n_nd = (a.ncx + 1) * (a.ncy + 1) * (ncz + 1)
    print(
        f"wrote {a.out}\n"
        f"  domain   : {a.lx * 1e3:g} x {a.ly * 1e3:g} x {a.lz * 1e3:g} mm\n"
        f"  elements : {a.ncx} x {a.ncy} x {ncz} = {n_el:,} HEX8\n"
        f"  nodes    : {n_nd:,}\n"
        f"  h_z      : {a.lz / ncz * 1e6:.3f} um   "
        f"(SS304L 2023: b=10 um => need h_z < b/2 = 5 um)\n"
        f"  sets     : impact_face (z=0), free_face (z={a.lz * 1e3:g} mm), "
        f"x_min/x_max/y_min/y_max (lateral confinement)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
