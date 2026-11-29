#!/usr/bin/env python
"""Structured HEX8 plate-impact mesh generator (Demo 20 fine-mesh reproduction).

Builds a uniform HEX8 box ``[0,Lx] x [0,Ly] x [0,Lz]`` (SI metres) with six
node sets the demo config consumes:

    impact_face  -> z = 0    (V/2 velocity-pulse loading)
    free_face    -> z = Lz   (traction-free spall face)
    x_min, x_max -> x faces  } lateral roller / symmetry BCs:
    y_min, y_max -> y faces  } u_x=0 on x faces, u_y=0 on y faces => uniaxial
                               strain (the central plate-impact stress state in
                               a genuine 3D mesh).

and an integer ``"0"`` cell set. Written as Abaqus ``.inp`` via meshio (a tifem
core dependency), so the config can load it with ``element_type: hex8`` and
``scale_factor: 1.0`` (coordinates are already in metres).

Node ordering and HEX8 connectivity match the loader contract exactly
(see ``apps/tifem/tests/regression/test_demo20_spall_explicit.py::
TinyHex8PlateMesh``):

    nid(i, j, k) = i + nx*(j + ny*k)            # nx = ncx+1, ny = ncy+1
    hex = [n0, n1, n2, n3,  n4, n5, n6, n7]     # bottom CCW, then top CCW

--------------------------------------------------------------------------
1-D plate-impact convention
--------------------------------------------------------------------------
Spall is a 1-D phenomenon: the spall plane is normal to the impact axis (z),
and the phase-field transition has width ~b ALONG z. So you only need to
resolve z (``h_z < b/2``); the cross-section (x, y) carries the uniaxial
stress and needs very few elements. Keep ``--ncx/--ncy`` small (1-2) and a
small cross-section ``--lx/--ly`` so element counts stay tractable while you
refine ``--hz`` for the mesh-convergence study (Zhang 2021 Fig. 4-5).

Zhang 2021 uses b = 8.2 um, so the impact axis needs h_z < b/2 = 4.1 um.

Examples
--------
    # A3 specimen (0.82 mm), h_z = 2 um, 2x2 cross-section of 100 um
    uv run python gen_mesh.py --lz 0.82e-3 --hz 2e-6 --out meshes/ofhc_A3_hz2um.inp

    # mesh-convergence sweep for A3 (Fig. 4-5)
    uv run python gen_mesh.py --lz 0.82e-3 --hz 4e-6 --out meshes/ofhc_A3_hz4um.inp
    uv run python gen_mesh.py --lz 0.82e-3 --hz 1e-6 --out meshes/ofhc_A3_hz1um.inp

    # other experiments (Table I): set --lz to the specimen thickness
    uv run python gen_mesh.py --lz 6.10e-3 --hz 2e-6 --out meshes/ofhc_B7_hz2um.inp

    # explicit element counts instead of --hz
    uv run python gen_mesh.py --nz 410 --ncx 2 --ncy 2 --out meshes/plate.inp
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
        # impact-axis faces (z) — loading + spall surfaces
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
        # (config `materials: - id: 0, regions: [0]`); a non-integer name
        # only triggers a fallback-to-index-0 warning in the loader.
        cell_sets={"0": [np.arange(cells.shape[0], dtype=np.int64)]},
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--lx", type=float, default=1.0e-4, help="cross-section x [m] (default 100 um)")
    p.add_argument("--ly", type=float, default=1.0e-4, help="cross-section y [m] (default 100 um)")
    p.add_argument(
        "--lz", type=float, default=1.0e-2, help="impact-axis length [m] (default 10 mm)"
    )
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
        ncz = 2000  # default: h_z = 5 um over a 10 mm bar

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
        f"  h_z      : {a.lz / ncz * 1e6:.3f} um   (Zhang 2021: b=8.2 um => need h_z < b/2 = 4.1 um)\n"
        f"  sets     : impact_face (z=0), free_face (z={a.lz * 1e3:g} mm), "
        f"x_min/x_max/y_min/y_max (lateral confinement)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
