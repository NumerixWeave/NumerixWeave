#!/usr/bin/env python
"""Flyer + target HEX8 column for the plate-impact spall verification (demo fem/25).

A 1 x 1 x (n_f + n_t) column of cubes of edge ``h`` along z (SI metres): the flyer occupies
``-t_f <= z <= 0`` and the target ``0 <= z <= L``; the two share the nodes of the impact plane
(a tied interface). Lateral rollers on the four side faces make the column the uniaxial-strain
centre of a wide plate.

Node sets:

    flyer        nodes with z < 0 (initial velocity V)
    interface    z = 0 (initial velocity V/2, the symmetric-impact particle velocity)
    target       nodes with z > 0 (at rest)
    free_face    z = L (free-surface velocity probe)
    flyer_back   z = -t_f
    x_min, x_max, y_min, y_max   lateral rollers

Examples
--------
    # Zhang 2021b experiment A3 (flyer 0.42 mm, target 0.82 mm) at h = 2 um (b/h = 4.1)
    uv run python gen_mesh.py --h 2e-6 --out meshes/a3_h2um.inp
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

T_FLYER = 0.42e-3  # Zhang 2021b Table I, experiment A3
L_TARGET = 0.82e-3


def build(h: float, t_flyer: float = T_FLYER, l_target: float = L_TARGET):
    """``meshio.Mesh`` of the column; ``t_flyer`` and ``l_target`` are rounded to whole cells."""
    import meshio

    n_f = max(1, round(t_flyer / h))
    n_t = max(1, round(l_target / h))
    zs = h * np.arange(-n_f, n_t + 1, dtype=np.float64)
    xy = np.array([[0.0, 0.0], [h, 0.0], [h, h], [0.0, h]])
    points = np.array([[x, y, z] for z in zs for x, y in xy])
    cells = np.array(
        [
            [4 * k + c for c in range(4)] + [4 * (k + 1) + c for c in range(4)]
            for k in range(len(zs) - 1)
        ],
        dtype=np.int64,
    )
    x, y, z = points.T
    eps = 1e-9 * h
    point_sets = {
        "flyer": np.flatnonzero(z < -eps),
        "interface": np.flatnonzero(np.abs(z) <= eps),
        "target": np.flatnonzero(z > eps),
        "free_face": np.flatnonzero(z > zs[-1] - eps),
        "flyer_back": np.flatnonzero(z < zs[0] + eps),
        "x_min": np.flatnonzero(x < eps),
        "x_max": np.flatnonzero(x > h - eps),
        "y_min": np.flatnonzero(y < eps),
        "y_max": np.flatnonzero(y > h - eps),
    }
    return meshio.Mesh(
        points=points,
        cells=[("hexahedron", cells)],
        point_sets={k: v.astype(np.int64) for k, v in point_sets.items()},
        cell_sets={"0": [np.arange(cells.shape[0], dtype=np.int64)]},
    )


def write(path: Path, h: float, t_flyer: float = T_FLYER, l_target: float = L_TARGET) -> str:
    """Build and write the mesh; return a one-line summary."""
    import meshio

    mesh = build(h, t_flyer, l_target)
    path.parent.mkdir(parents=True, exist_ok=True)
    meshio.write(str(path), mesh, file_format="abaqus")
    n_f, n_t = max(1, round(t_flyer / h)), max(1, round(l_target / h))
    return (
        f"{path.name}: flyer {n_f} + target {n_t} = {n_f + n_t} HEX8 (h = {h * 1e6:g} um), "
        f"{4 * (n_f + n_t + 1)} nodes"
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--h", type=float, default=2e-6, help="cube edge [m] (default 2 um)")
    p.add_argument("--t-flyer", type=float, default=T_FLYER, help="flyer thickness [m]")
    p.add_argument("--l-target", type=float, default=L_TARGET, help="target thickness [m]")
    p.add_argument("--out", type=Path, required=True, help="output .inp path")
    a = p.parse_args()
    print(write(a.out, a.h, a.t_flyer, a.l_target))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
