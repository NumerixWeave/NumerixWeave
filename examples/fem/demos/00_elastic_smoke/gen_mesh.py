#!/usr/bin/env python
"""Structured HEX8 cube generator for the ``00_elastic_smoke`` refinement sweep.

Builds a uniform HEX8 cube ``[0,L]^3`` (SI metres after the demo's
``scale_factor``) at an arbitrary ``N x N x N`` resolution, with the four node
sets the ``00_elastic_smoke`` config consumes for a clean uniaxial-stretch BC
state that removes ALL rigid-body modes:

    bottom -> z = 0   (u_z = 0 restraint; load face is ``top``)
    top    -> z = L   (prescribed u_z ramp -> uniaxial stretch)
    sym_x  -> x = 0   (u_x = 0)  } in-plane symmetry: pins the two in-plane
    sym_y  -> y = 0   (u_y = 0)  } translations + the z-axis rotation so the
                                   unconstrained global tangent has NO residual
                                   rigid-body null space.

and an integer ``"0"`` cell set mapping every element to material region 0
(config ``materials: - id: 0, regions: [0]``).

Why the in-plane symmetry pins matter (P5-1 / R7)
-------------------------------------------------
The shipped ``00_elastic_smoke`` demo pins only ``u_z`` on ``bottom``/``top``;
the in-plane translations + the z-rotation stay free, so the *unconstrained*
tangent keeps rigid-body nulls.  The hp_multigrid dense coarsest solve must be
non-singular.  Adding ``sym_x``/``sym_y`` (``u_x``/``u_y`` = 0 on the x=0 / y=0
faces) removes those nulls outright — a textbook quarter-symmetry uniaxial
tension model — so the AMG coarsest factor is well-posed and CG never has to
rely on null-space avoidance.  This is the structured-sweep companion to the
single shipped ``block.inp``.

This generator mirrors the structure of
``examples/fem/demos/21_expanding_shell_coupled/gen_mesh.py`` (and demo 20):
a lexicographic node grid + the standard HEX8 connectivity stencil, written as
an Abaqus ``.inp`` via meshio (a tifem core dependency) so the demo config can
load it with ``element_type: hex8``.

The P5-1 regression test imports :func:`build` directly to construct the
refined blocks in memory (no on-disk meshio round-trip needed in the worktree).

--------------------------------------------------------------------------
Node ordering and HEX8 connectivity
--------------------------------------------------------------------------
    nid(i, j, k) = i + nx*(j + ny*k)            # nx = ny = nz = N + 1
    hex = [n0, n1, n2, n3,  n4, n5, n6, n7]     # bottom CCW, then top CCW

Examples
--------
    # 4x4x4 block (default), 25 mm cube edge (matches the demo block.inp)
    uv run python gen_mesh.py --n 4 --out meshes/block_n4.inp

    # 8x8x8 block (8x the elements / ~6x the DOF of n=4)
    uv run python gen_mesh.py --n 8 --out meshes/block_n8.inp
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

# Default cube edge length in the SAME units as the shipped block.inp (mm; the
# demo's scale_factor=1e-3 converts to metres). Keeps the refined sweep
# physically identical to the shipped demo, only finer.
DEFAULT_EDGE = 25.0


def build_arrays(
    n: int, edge: float = DEFAULT_EDGE
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Return ``(points, cells, point_sets)`` for an ``n x n x n`` HEX8 cube.

    ``points`` is ``(nnodes, 3)`` float64 in cube units (edge length ``edge``);
    ``cells`` is ``(n**3, 8)`` int64 HEX8 connectivity; ``point_sets`` carries
    the ``bottom``/``top``/``sym_x``/``sym_y`` node-index arrays.

    This is the meshio-free core so the P5-1 test can build a mesh object
    without importing meshio (kept available but not required in the worktree).
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    nx = ny = nz = n + 1
    coords = np.linspace(0.0, edge, n + 1)

    # Lexicographic node ordering: nid(i, j, k) = i + nx*(j + ny*k).
    points = np.empty((nx * ny * nz, 3), dtype=np.float64)
    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                points[i + nx * (j + ny * k)] = (coords[i], coords[j], coords[k])

    def nid(i: int, j: int, k: int) -> int:
        return i + nx * (j + ny * k)

    cells = np.empty((n * n * n, 8), dtype=np.int64)
    e = 0
    for k in range(n):
        for j in range(n):
            for i in range(n):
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

    eps = 1.0e-9 * edge
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    point_sets = {
        "bottom": np.where(z < eps)[0].astype(np.int64),
        "top": np.where(z > edge - eps)[0].astype(np.int64),
        "sym_x": np.where(x < eps)[0].astype(np.int64),
        "sym_y": np.where(y < eps)[0].astype(np.int64),
    }
    return points, cells, point_sets


def build(n: int, edge: float = DEFAULT_EDGE):
    """Return a structured HEX8 ``meshio.Mesh`` for an ``n x n x n`` cube."""
    import meshio

    points, cells, point_sets = build_arrays(n, edge)
    return meshio.Mesh(
        points=points,
        cells=[("hexahedron", cells)],
        point_sets={k: v.astype(np.int64) for k, v in point_sets.items()},
        # Integer-parseable cell-set name maps to material region id 0
        # (config ``materials: - id: 0, regions: [0]``).
        cell_sets={"0": [np.arange(cells.shape[0], dtype=np.int64)]},
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--n", type=int, default=4, help="elements per edge (N x N x N)")
    p.add_argument(
        "--edge",
        type=float,
        default=DEFAULT_EDGE,
        help=f"cube edge length in mm (default {DEFAULT_EDGE:g}; scale_factor=1e-3)",
    )
    p.add_argument("--out", type=Path, required=True, help="output .inp path")
    a = p.parse_args()

    mesh = build(a.n, a.edge)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    import meshio

    meshio.write(str(a.out), mesh, file_format="abaqus")

    n_el = a.n**3
    n_nd = (a.n + 1) ** 3
    print(
        f"wrote {a.out}\n"
        f"  domain   : {a.edge:g} x {a.edge:g} x {a.edge:g} mm cube\n"
        f"  elements : {a.n} x {a.n} x {a.n} = {n_el:,} HEX8\n"
        f"  nodes    : {n_nd:,}   (DOF = {3 * n_nd:,})\n"
        f"  sets     : bottom (z=0), top (z={a.edge:g} mm), "
        f"sym_x (x=0), sym_y (y=0)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
