#!/usr/bin/env python
"""Structured HEX8 cube for demos 15 and 18 (two ring cracks under shear + tension).

Writes a uniform ``N x N x N`` HEX8 cube ``[0, 25]^3`` mm (the configs scale it to
metres with ``scale_factor: 1e-3``) as an Abaqus ``.inp`` with the node sets the
configs use:

    sym_z / bottom -> z = 0    (clamped face)
    top            -> z = 25   (u_z tension + u_x shear ramps)
    sym_x, sym_y   -> x = 0, y = 0 (not used by the demos; kept for variants)

and the cell set ``"0"`` (every element in material region 0).

Keep ``N`` even: the ring planes x = 12.5 mm and y = 12.5 mm are then node planes,
so the nodal samples of the ring seed do not depend on a half-cell offset.

The shipped ``meshes/cube_n32.inp`` is ``--n 32`` (h = 0.78 mm, ell/h = 1.28 with
ell = 1 mm). ``refined_config.yaml`` reads ``meshes/cube_n64.inp``, which is not
committed (~37 MB): ``run.py`` builds it on first use, or build it with

    uv run python gen_mesh.py --n 64 --out meshes/cube_n64.inp
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

EDGE_MM = 25.0


def build_arrays(n: int, edge: float = EDGE_MM):
    """Return ``(points, cells, point_sets)`` for an ``n x n x n`` HEX8 cube of side ``edge``."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    m = n + 1
    c = np.linspace(0.0, edge, m)
    # nid(i, j, k) = i + m*(j + m*k)
    kk, jj, ii = np.meshgrid(np.arange(m), np.arange(m), np.arange(m), indexing="ij")
    points = np.stack([c[ii.ravel()], c[jj.ravel()], c[kk.ravel()]], axis=1)

    ke, je, ie = np.meshgrid(np.arange(n), np.arange(n), np.arange(n), indexing="ij")
    ie, je, ke = ie.ravel(), je.ravel(), ke.ravel()

    def nid(i, j, k):
        return i + m * (j + m * k)

    cells = np.stack(
        [
            nid(ie, je, ke),
            nid(ie + 1, je, ke),
            nid(ie + 1, je + 1, ke),
            nid(ie, je + 1, ke),
            nid(ie, je, ke + 1),
            nid(ie + 1, je, ke + 1),
            nid(ie + 1, je + 1, ke + 1),
            nid(ie, je + 1, ke + 1),
        ],
        axis=1,
    ).astype(np.int64)

    eps = 1.0e-9 * edge
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    bottom = np.where(z < eps)[0].astype(np.int64)
    point_sets = {
        "sym_z": bottom,
        "bottom": bottom,
        "top": np.where(z > edge - eps)[0].astype(np.int64),
        "sym_x": np.where(x < eps)[0].astype(np.int64),
        "sym_y": np.where(y < eps)[0].astype(np.int64),
    }
    return points, cells, point_sets


def build(n: int, edge: float = EDGE_MM):
    """Return the cube as a ``meshio.Mesh``."""
    import meshio

    points, cells, point_sets = build_arrays(n, edge)
    return meshio.Mesh(
        points=points,
        cells=[("hexahedron", cells)],
        point_sets=point_sets,
        cell_sets={"0": [np.arange(cells.shape[0], dtype=np.int64)]},
    )


def main_build(n: int, out: Path) -> Path:
    """Write the ``n x n x n`` cube to ``out`` (parents created) and return ``out``."""
    import meshio

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meshio.write(str(out), build(n), file_format="abaqus")
    print(f"wrote {out}: {n}^3 = {n**3:,} HEX8, {(n + 1) ** 3:,} nodes, h = {EDGE_MM / n:.4g} mm")
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--n", type=int, default=32, help="elements per edge (keep it even)")
    p.add_argument("--out", type=Path, required=True, help="output .inp path")
    a = p.parse_args()
    main_build(a.n, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
