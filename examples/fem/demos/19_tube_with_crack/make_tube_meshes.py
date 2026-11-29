#!/usr/bin/env python3
"""
Hex8 mesh generator for the Taylor-tube spall demo suite (demo 19).

ONE mesh per wall thickness (bore); the defect orientation / location is a
CONFIG property (``physics.damage.initial_damage`` penny patterns), never a
mesh property — so every sub-study-A case shares the bore-2.5 mesh and the
sub-study-B / baseline cases pick the bore-3.0 / bore-4.2 mesh.  This mirrors
the demo-17 schema the ``sim_taylor*.yaml`` configs were written against.

Geometry (mm; the tifem loader rescales by ``mesh.scale_factor`` = 1e-3):
    OD = 6 mm (R_out = 3.0), L = 8 mm, impact axis = z.
    impact face at z = 0, free face at z = L.
    bore varies by case -> wall thickness varies.

Topology: a clean structured *polar* hex grid over the annulus.  Because the
cylinder is hollow there is no centre singularity, so every cell is a
well-shaped hexahedron (radial x circumferential x axial), no O-grid needed.

Resolution: uniform target element size H_TARGET (default 100 um), so the
phase-field length (seed ell0 ~ 50 um, PF b = 500 um) is resolved by a handful
of elements through the spall slab.

Emitted, for each bore, an Abaqus ``.inp`` the loader consumes directly:
    * cells: hexahedron, written as C3D8
    * cell_set  "0"           -> material region 0 (all elements)
    * point_set "impact_face" -> nodes on z = 0   (Dirichlet cosine-ramp)
    * point_set "free_face"   -> nodes on z = L   (free surface, for probing)

Node ordering follows the VTK/meshio "hexahedron" convention with a
right-handed (r_hat, theta_hat, z_hat) local frame, giving positive volumes.

Run:  uv run python make_tube_meshes.py            # all three bores
      uv run python make_tube_meshes.py 25         # just bore 2.5 mm
"""

from __future__ import annotations

import sys
from pathlib import Path

import meshio
import numpy as np

# ---------------------------------------------------------------------------
# Fixed geometry (mm) and target resolution
# ---------------------------------------------------------------------------
OD = 6.0  # outer diameter, fixed across all cases
R_OUT = OD / 2.0  # 3.0 mm
L = 8.0  # axial length, fixed
H_TARGET = 0.100  # target element edge length (mm) -> 100 um uniform

# bore tag (== int(round(bore_mm * 10))) -> bore diameter (mm)
BORES = {
    25: 2.5,  # moderate wall (sub-study A + baseline)
    30: 3.0,  # thin wall, crossover (sub-study B1 + baseline)
    42: 4.2,  # thin wall, radial-dominant (sub-study B2 + baseline)
}


def build_tube(bore_mm: float, h: float = H_TARGET):
    """Return (points, hex_conn) for a structured polar hex tube in mm.

    points : (Nnode, 3) float64, columns (x, y, z), z = impact axis.
    hex_conn : (Nelem, 8) int32, VTK hexahedron node order.
    """
    r_in = bore_mm / 2.0
    wall = R_OUT - r_in
    r_mid = 0.5 * (R_OUT + r_in)

    # cell counts (>= 1), sized from the target edge length
    n_r = max(1, round(wall / h))  # radial cells
    n_t = max(8, round(2.0 * np.pi * r_mid / h))  # circumferential cells
    n_z = max(1, round(L / h))  # axial cells

    # node-layer counts: radial & axial are open (n+1 layers); theta wraps
    nr1, nz1 = n_r + 1, n_z + 1

    r = np.linspace(r_in, R_OUT, nr1)  # nr1 radial stations
    theta = np.linspace(0.0, 2.0 * np.pi, n_t, endpoint=False)  # n_t angles (wrap)
    z = np.linspace(0.0, L, nz1)  # nz1 axial stations

    # node id: (ir, it, iz) -> flat.  Strides chosen so theta is the wrap axis.
    def nid(ir, it, iz):
        return (ir * n_t + (it % n_t)) * nz1 + iz

    # node coordinates
    pts = np.empty((nr1 * n_t * nz1, 3), dtype=np.float64)
    for ir in range(nr1):
        for it in range(n_t):
            x = r[ir] * np.cos(theta[it])
            y = r[ir] * np.sin(theta[it])
            base = (ir * n_t + it) * nz1
            pts[base : base + nz1, 0] = x
            pts[base : base + nz1, 1] = y
            pts[base : base + nz1, 2] = z

    # hex connectivity — right-handed (r_hat, theta_hat, z_hat) frame.
    # bottom face = z-station iz (nodes 0..3 ccw), top face = iz+1 (4..7).
    conn = np.empty((n_r * n_t * n_z, 8), dtype=np.int32)
    e = 0
    for ir in range(n_r):
        for it in range(n_t):
            it1 = (it + 1) % n_t
            for iz in range(n_z):
                conn[e] = (
                    nid(ir, it, iz),
                    nid(ir + 1, it, iz),
                    nid(ir + 1, it1, iz),
                    nid(ir, it1, iz),
                    nid(ir, it, iz + 1),
                    nid(ir + 1, it, iz + 1),
                    nid(ir + 1, it1, iz + 1),
                    nid(ir, it1, iz + 1),
                )
                e += 1

    return pts, conn, (n_r, n_t, n_z)


def write_inp(bore_tag: int, out_dir: Path) -> Path:
    bore_mm = BORES[bore_tag]
    pts, conn, (n_r, n_t, n_z) = build_tube(bore_mm)

    # cell_set "0" = whole body -> material region 0
    cell_sets = {"0": [np.arange(conn.shape[0], dtype=np.int32)]}

    # point_sets on the two end caps (z = 0 and z = L), by coordinate
    z = pts[:, 2]
    eps = 1e-6 * L
    impact_face = np.where(np.abs(z - 0.0) < eps)[0].astype(np.int32)
    free_face = np.where(np.abs(z - L) < eps)[0].astype(np.int32)
    point_sets = {"impact_face": impact_face, "free_face": free_face}

    mesh = meshio.Mesh(
        points=pts,
        cells=[("hexahedron", conn)],
        cell_sets=cell_sets,
        point_sets=point_sets,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"taylor_tube_bore{bore_tag}.inp"
    meshio.write(str(path), mesh, file_format="abaqus")

    # sanity: positive hex volumes (scaled-frame-independent sign check)
    vmin = _min_hex_volume(pts, conn)
    wall = R_OUT - bore_mm / 2.0
    print(
        f"  bore{bore_tag}: bore={bore_mm:.1f} mm  wall={wall:.2f} mm  "
        f"cells={conn.shape[0]:,} (r{n_r} x t{n_t} x z{n_z})  "
        f"nodes={pts.shape[0]:,}  min|J|vol={vmin:.3e} mm^3  -> {path.name}"
    )
    if vmin <= 0:
        raise SystemExit(f"FATAL: non-positive hex volume in bore{bore_tag} mesh")
    return path


def _min_hex_volume(pts: np.ndarray, conn: np.ndarray) -> float:
    """Minimum signed volume over all hexes.

    6-tet decomposition sharing the 0-6 space diagonal of a VTK hexahedron;
    each tet's signed volume is det([b-a, c-a, d-a]) / 6.  The sum is exact
    for a convex hex and positive iff the element is right-handed (verified
    against a unit VTK cube -> +1).
    """
    p = pts[conn]  # (Ne, 8, 3)
    tets = [
        (0, 1, 2, 6),
        (0, 2, 3, 6),
        (0, 3, 7, 6),
        (0, 7, 4, 6),
        (0, 4, 5, 6),
        (0, 5, 1, 6),
    ]
    vol = np.zeros(conn.shape[0])
    for a, b, c, d in tets:
        ba = p[:, b] - p[:, a]
        ca = p[:, c] - p[:, a]
        da = p[:, d] - p[:, a]
        vol += np.einsum("ij,ij->i", ba, np.cross(ca, da)) / 6.0
    return float(vol.min())


def main():
    out_dir = Path(__file__).parent / "meshes"
    tags = [int(a) for a in sys.argv[1:]] or list(BORES)
    print(f"Building hex8 tube meshes at H={H_TARGET * 1e3:.0f} um -> {out_dir}/")
    for tag in tags:
        if tag not in BORES:
            raise SystemExit(f"unknown bore tag {tag}; choose from {list(BORES)}")
        write_inp(tag, out_dir)
    print("done.")


if __name__ == "__main__":
    main()
