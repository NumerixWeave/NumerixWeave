#!/usr/bin/env python3
"""
Quadratic (TET10 / HEX20) Taylor-tube meshes for demo 19.

Companion to ``make_tube_meshes.py`` (linear HEX8). These curved-geometry
quadratic meshes carry true mid-side nodes on the cylinder, so they serve as
controls for checking whether the PF-CZM spall behaviour depends on element
order or element type.

With the operator fix in place (the K2_a positive-definiteness clamp in
``FE_integrators/_pf_base.py:PF_K``) the runnable demo uses the linear HEX8
tubes; these quadratic generators are kept so the element-order/type study
is reproducible.

Geometry mirrors make_tube_meshes.py: OD 6 mm, L 8 mm, impact axis z,
impact face z=0, free face z=L; bore (=> wall) varies by case. Abaqus
``.inp`` with cell_set '0' + point_sets impact_face / free_face. The loader
normalizes meshio 'tetra10' -> 'tetrahedron10' (Mesh_base._canonical_cell_type).

Run:  uv run python make_quad_tube_meshes.py                 # tet10 + hex20, all bores @ 100 um
      uv run python make_quad_tube_meshes.py tet10           # just tet10, all bores
      uv run python make_quad_tube_meshes.py hex20 25 0.30   # one type, one bore, edge size mm
"""

from __future__ import annotations

import sys
from pathlib import Path

import gmsh
import meshio
import numpy as np

OD, L = 6.0, 8.0
R_OUT = OD / 2.0
BORES = {25: 2.5, 30: 3.0, 42: 4.2}  # tag -> bore diameter (mm)
H_TARGET = 0.10  # element edge length (mm)


def _msh_to_inp(msh_path: str, inp_path: Path, want: str) -> None:
    """Read gmsh .msh, keep the quadratic volume block, write Abaqus .inp."""
    m = meshio.read(msh_path)
    vol = [(c.type, c.data) for c in m.cells if c.type == want]
    if not vol:
        raise SystemExit(f"no {want} cells in {msh_path}: {[c.type for c in m.cells]}")
    ctype, conn = vol[0]
    z = m.points[:, 2]
    eps = 1e-6 * L
    point_sets = {
        "impact_face": np.where(np.abs(z) < eps)[0].astype(np.int32),
        "free_face": np.where(np.abs(z - L) < eps)[0].astype(np.int32),
    }
    cell_sets = {"0": [np.arange(conn.shape[0], dtype=np.int32)]}
    inp_path.parent.mkdir(parents=True, exist_ok=True)
    meshio.write(
        str(inp_path),
        meshio.Mesh(
            points=m.points, cells=[(ctype, conn)], cell_sets=cell_sets, point_sets=point_sets
        ),
        file_format="abaqus",
    )
    print(
        f"  {ctype}: {conn.shape[0]:,} cells, {m.points.shape[0]:,} nodes  "
        f"impact={len(point_sets['impact_face'])} free={len(point_sets['free_face'])} "
        f"-> {inp_path.name}"
    )


def build_tet10(bore_tag: int, h: float, out_dir: Path) -> None:
    r_in = BORES[bore_tag] / 2.0
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add(f"tube_tet_{bore_tag}")
    occ = gmsh.model.occ
    occ.cut(
        [(3, occ.addCylinder(0, 0, 0, 0, 0, L, R_OUT))],
        [(3, occ.addCylinder(0, 0, 0, 0, 0, L, r_in))],
    )
    occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMin", h)
    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.option.setNumber("Mesh.RecombineAll", 0)
    gmsh.option.setNumber("Mesh.Algorithm", 5)  # 2D Delaunay
    gmsh.option.setNumber("Mesh.Algorithm3D", 1)  # 3D Delaunay
    gmsh.model.mesh.generate(3)
    gmsh.model.mesh.setOrder(2)
    tmp = f"/tmp/_tet10_bore{bore_tag}.msh"
    gmsh.write(tmp)
    gmsh.finalize()
    _msh_to_inp(tmp, out_dir / f"taylor_tube_bore{bore_tag}_tet10.inp", "tetra10")


def build_hex20(bore_tag: int, h: float, out_dir: Path) -> None:
    r_in = BORES[bore_tag] / 2.0
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add(f"tube_hex_{bore_tag}")
    occ = gmsh.model.occ
    ann, _ = occ.cut(
        [(2, occ.addDisk(0, 0, 0, R_OUT, R_OUT))], [(2, occ.addDisk(0, 0, 0, r_in, r_in))]
    )
    occ.synchronize()
    surf = ann[0][1]
    gmsh.option.setNumber("Mesh.MeshSizeMin", h)
    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    gmsh.option.setNumber("Mesh.RecombineAll", 1)
    gmsh.option.setNumber("Mesh.Algorithm", 8)  # frontal-delaunay for quads
    gmsh.model.mesh.generate(2)
    nz = max(1, round(L / h))
    occ.extrude([(2, surf)], 0, 0, L, numElements=[nz], recombine=True)
    occ.synchronize()
    gmsh.model.mesh.generate(3)
    gmsh.model.mesh.setOrder(2)
    tmp = f"/tmp/_hex20_bore{bore_tag}.msh"
    gmsh.write(tmp)
    gmsh.finalize()
    _msh_to_inp(tmp, out_dir / f"taylor_tube_bore{bore_tag}_hex20.inp", "hexahedron20")


_BUILDERS = {"tet10": build_tet10, "hex20": build_hex20}


def main():
    out_dir = Path(__file__).parent / "meshes"
    args = sys.argv[1:]
    types = [a for a in args if a in _BUILDERS] or list(_BUILDERS)
    nums = [a for a in args if a not in _BUILDERS]
    if len(nums) >= 2:  # <type> <bore_tag> <h>
        tag, h = int(nums[0]), float(nums[1])
        for t in types:
            _BUILDERS[t](tag, h, out_dir)
        return
    tags = [int(a) for a in nums] or list(BORES)
    print(f"Building {'/'.join(types)} tube meshes at H={H_TARGET * 1e3:.0f} um -> {out_dir}/")
    for t in types:
        for tag in tags:
            _BUILDERS[t](tag, H_TARGET, out_dir)
    print("done.")


if __name__ == "__main__":
    main()
