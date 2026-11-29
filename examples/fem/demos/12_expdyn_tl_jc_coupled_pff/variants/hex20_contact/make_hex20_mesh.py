#!/usr/bin/env python
"""Promote the demo-12 HEX8 impact bar to a HEX20 (C3D20) mesh.

Every hexahedron gets its 12 mid-edge nodes (shared between neighbours, straight edges),
in the tifem / VTK hexahedron20 order: corners 0-7, then edges (0-1,1-2,2-3,3-0),
(4-5,5-6,6-7,7-4), (0-4,1-5,2-6,3-7). The element set ``0`` and the node sets
``impact_face`` / ``free_face`` carry over; a mid-edge node joins a node set when both
its corners are in it (an edge between two face nodes lies in the face).

Usage:  python make_hex20_mesh.py [out.inp]   (default: meshes/impact_bar_hex20.inp here)
"""

import sys
from pathlib import Path

import meshio
import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parent.parent / "meshes" / "impact_bar.inp"
_EDGES = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)


def promote(mesh: meshio.Mesh) -> meshio.Mesh:
    hexa = next(c.data for c in mesh.cells if c.type == "hexahedron")
    n0 = mesh.points.shape[0]
    mid: dict[tuple[int, int], int] = {}
    pts = [mesh.points]
    conn = np.zeros((hexa.shape[0], 20), dtype=np.int64)
    conn[:, :8] = hexa
    for e, row in enumerate(hexa):
        for k, (a, b) in enumerate(_EDGES):
            key = (min(row[a], row[b]), max(row[a], row[b]))
            if key not in mid:
                mid[key] = n0 + len(mid)
                pts.append(0.5 * (mesh.points[key[0]] + mesh.points[key[1]])[None])
            conn[e, 8 + k] = mid[key]
    point_sets = {}
    for name, ids in mesh.point_sets.items():
        inset = np.zeros(n0 + len(mid), dtype=bool)
        inset[ids] = True
        extra = [i for (a, b), i in mid.items() if inset[a] and inset[b]]
        point_sets[name] = np.sort(np.concatenate([np.asarray(ids), extra])).astype(np.int64)
    return meshio.Mesh(
        np.vstack(pts),
        [("hexahedron20", conn)],
        point_sets=point_sets,
        cell_sets={"0": [np.arange(hexa.shape[0], dtype=np.int64)]},
    )


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "meshes" / "impact_bar_hex20.inp"
    out.parent.mkdir(parents=True, exist_ok=True)
    m = promote(meshio.read(SRC))
    meshio.write(str(out), m, file_format="abaqus")
    print(f"{out}: {m.points.shape[0]} nodes, {m.cells[0].data.shape[0]} hexahedron20")


if __name__ == "__main__":
    main()
