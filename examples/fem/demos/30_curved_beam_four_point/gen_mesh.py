#!/usr/bin/env python
"""Curved laminate (elbow) with cohesive ply interfaces for 4-point bending (demo fem/30).

A unidirectional laminate bent through 90 degrees with two straight legs, in the style of
the ASTM D6415 specimen. Frame (SI metres): the bend centre is the origin, the plane
``x = 0`` is the symmetry plane, the apex points along ``+z`` and the legs run down to
either side; ``y`` is the width direction with mid-width at ``y = 0``. A point of the bend
at radius ``r`` and polar angle ``psi`` (from ``+z`` towards ``+x``) is
``(r sin psi, y, r cos psi)``; the bend covers ``-45 deg <= psi <= 45 deg``. The fibres run
along the length: along the hoop direction in the bend and along each leg.

The HEX8 mesh is structured: ``i`` along the length (left leg, bend, right leg), ``j``
across the width, ``k`` through the thickness from the inner (concave) face outwards. It is
split along ply interfaces with ``tiprpo.pre.mesh``: every interface face becomes one
zero-thickness cohesive element (face sets ``COH`` / ``COH_top``), over the whole length.
Faces of the pre-crack are written to ``COH_PRE`` / ``COH_PRE_top`` and start fully failed
in tifem (``mesh.precrack_block``).

Volume sets (material regions), each with one fibre direction: ``1`` the left leg, ``2`` the
right leg, ``3 .. 18`` the sixteen angular sectors of the bend from left to right. The fibre
direction of a region is ``(cos a, 0, -sin a)`` with ``a = region_angle(region)``, the
rotation of the material frame about ``+y``; the config's orientation palette must hold the
same angles (``run.py`` checks it).

Node sets:

    outer_left, outer_right   outer (convex) face of each leg: loading roller candidates
    inner_left, inner_right   inner (concave) face of each leg: support roller candidates
    sym_plane                 all nodes with x = 0, both sides of every interface (u_x = 0)
    mid_line                  the nodes with x = 0 and y = 0 (u_y = 0)
    open_plus, open_minus     outer-side and inner-side nodes of all interface faces in the
                              bend; the mean z displacement of open_plus minus that of
                              open_minus is the mean opening of the ply interfaces over the
                              bend, projected on z (the control measure of
                              ``--control interface_mean``)
    apex_outer, apex_inner    outer-face and inner-face nodes at x = 0; the mean z
                              displacement of apex_outer minus that of apex_inner is the
                              thickness change at the apex (the control measure of
                              ``--control point``)

Besides the ``.inp`` file a ``.meta.npz`` file with the same stem holds the arrays the
post-processing reads (points, cells, cell indices, node sets and the geometry).

Examples
--------
    uv run python gen_mesh.py --out meshes/elbow_intact.inp
    uv run python gen_mesh.py --precrack 16.875 --support-subdivisions 4 \
        --config config_precrack.yaml --out meshes/elbow_precrack_s4.inp
    uv run python gen_mesh.py --refine 2 --out meshes/elbow_fine.inp
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

R_INNER = 6.4e-3  # inner radius of the bend [m]
THICKNESS = 4.0e-3  # laminate thickness [m]
WIDTH = 8.0e-3  # specimen width [m]
LEG_LENGTH = 44.0e-3  # length of each straight leg from the end of the bend [m]
HALF_ANGLE = 0.25 * np.pi  # half the angle of the bend [rad]
N_PLY = 8
N_SECTOR = 16  # angular sectors of the bend, one fibre direction each; even
N_LEG = 44  # elements along each leg at refine = 1
N_WIDTH = 2  # elements across the width; even, so that y = 0 is a node station

BLOCK = "COH"
PRECRACK_BLOCK = "COH_PRE"
LEFT_LEG, RIGHT_LEG, FIRST_SECTOR = 1, 2, 3  # region ids
PRECRACK_INTERFACE = 3  # the interface nearest the radial-stress peak (r = 7.9 mm)
# Raised whenever the node sets or the layout of the files change; run.py rebuilds a
# default mesh whose .meta.npz carries another number.
MESH_VERSION = 3


def region_angle(region: int) -> float:
    """Rotation angle about ``+y`` [rad] of the material frame of a region."""
    if region == LEFT_LEG:
        return -HALF_ANGLE
    if region == RIGHT_LEG:
        return HALF_ANGLE
    sector = region - FIRST_SECTOR
    if not 0 <= sector < N_SECTOR:
        raise ValueError(f"unknown region {region}")
    return (2 * sector + 1 - N_SECTOR) * HALF_ANGLE / N_SECTOR


REGION_IDS = tuple(range(LEFT_LEG, FIRST_SECTOR + N_SECTOR))


def interface_radius(interface: int) -> float:
    """Radius [m] of ply interface ``k`` in the bend (between ply ``k - 1`` and ply ``k``)."""
    return R_INNER + interface * THICKNESS / N_PLY


def hex8_grid(nx: int, ny: int, nz: int):
    """HEX8 connectivity of an ``nx * ny * nz`` grid. Returns ``(cells, ijk)``.

    Node ``(i, j, k)`` has the id ``i + (nx + 1) * (j + (ny + 1) * k)``; ``ijk`` holds the
    grid indices of each cell.
    """
    i, j, k = (a.reshape(-1) for a in np.meshgrid(*map(np.arange, (nx, ny, nz)), indexing="ij"))
    dx, dy, dz = 1, nx + 1, (nx + 1) * (ny + 1)
    n0 = i + dy * j + dz * k
    cells = np.stack(
        [
            n0,
            n0 + dx,
            n0 + dx + dy,
            n0 + dy,
            n0 + dz,
            n0 + dz + dx,
            n0 + dz + dx + dy,
            n0 + dz + dy,
        ],
        axis=1,
    ).astype(np.int64)
    return cells, np.stack([i, j, k], axis=1).astype(np.int64)


def deck_tracks(raw: dict) -> dict:
    """Keep the 2 mm design stroke on shortened paths so continuations share a mesh."""
    return roller_tracks(
        raw["contact"]["rollers"], max(0.4, raw["solver"]["arc_length"]["lam_max"])
    )


def roller_tracks(rollers: list[dict] | None = None, lam_max: float = 0.4) -> dict:
    """Envelope of relative roller travel projected onto the straight legs [m].

    The contact radius is normal to the leg and drops out of the projection.
    Allow half a base cell for seating and round out to whole base cells.
    Deformation can move contact farther, so check the active nodes after solving.
    """
    if rollers is None:
        import yaml

        raw = yaml.safe_load(Path(__file__).with_name("config.yaml").read_text())
        rollers = raw["contact"]["rollers"]
    positions = {"load": [], "support": []}
    for side in (-1, 1):
        tangent = np.array([side * np.cos(HALF_ANGLE), 0, -np.sin(HALF_ANGLE)])
        pair = [r for r in rollers if side * r["center"][0] > 0]
        load = next(r for r in pair if r.get("travel") is not None)
        support = next(r for r in pair if r.get("travel") is None)
        stroke = lam_max * (tangent @ load["travel"])
        for kind, roller, delta in (("load", load, stroke), ("support", support, -stroke)):
            start = tangent @ roller["center"]
            positions[kind].extend([start, start + delta])
    pitch = LEG_LENGTH / N_LEG
    tracks = {}
    for name, stations in positions.items():
        lo = np.floor(min(stations) / pitch - 0.5)
        hi = np.ceil(max(stations) / pitch + 0.5)
        if hi <= 0 or lo >= N_LEG:
            raise ValueError(f"{name} track misses the leg")
        tracks[name] = np.clip([lo, hi], 0, N_LEG) * pitch
    return tracks


def leg_stations(
    refine: int, support_subdivisions: int, load_subdivisions: int, *, tracks=None
) -> np.ndarray:
    """Retain the original nodes and split each cell at the finer requested pitch."""
    n = N_LEG * refine
    if tracks is None:
        tracks = roller_tracks()
    mid = (np.arange(n) + 0.5) * (LEG_LENGTH / n)
    factors = np.ones(n, dtype=int)
    for name, factor in (("load", load_subdivisions), ("support", support_subdivisions)):
        if factor < 1 or int(factor) != factor:
            raise ValueError("roller subdivisions must be positive integers")
        lo, hi = tracks[name]
        inside = (mid > lo) & (mid < hi)
        factors[inside] = np.maximum(factors[inside], int(factor))
    pieces = [i + np.arange(k) / k for i, k in enumerate(factors)]
    return np.concatenate([*pieces, [n]]) * (LEG_LENGTH / n)


def build(
    refine: int = 1,
    interfaces: tuple[int, ...] | None = None,
    precrack_half_angle: float | None = None,
    precrack_interface: int = PRECRACK_INTERFACE,
    *,
    support_subdivisions: int = 1,
    load_subdivisions: int = 1,
    tracks: dict | None = None,
) -> dict:
    """Split elbow laminate and its node sets.

    Args:
        refine: whole factor on the element counts along the length and through the
            thickness (1: one element per ply, 16 along the bend, 44 along each leg).
        interfaces: ply interfaces that get cohesive elements; ``k`` lies between ply
            ``k - 1`` and ply ``k``. Default: all seven.
        precrack_half_angle: [rad]; the faces of ``precrack_interface`` in the bend whose
            centroid lies within this polar angle of the apex start fully failed.
        precrack_interface: the interface that carries the pre-crack.
        support_subdivisions: split elements on the projected support track.
        load_subdivisions: split elements on the projected loading track.
        tracks: bounds from roller_tracks, in metres from the bend.

    Returns a dict with the ``CohesiveInsertion`` (``insertion``), per cell the ply
    (``ply``), the region id (``region``) and the grid indices (``ijk``), the node sets
    (``sets``) and the geometry (``geometry``).
    """
    from tiprpo.pre.mesh import insert_cohesive_interface, point_set_box

    if refine < 1 or int(refine) != refine:
        raise ValueError(f"refine must be a whole number >= 1; got {refine}")
    refine = int(refine)
    interfaces = tuple(range(1, N_PLY)) if interfaces is None else tuple(sorted(set(interfaces)))
    if not interfaces or interfaces[0] < 1 or interfaces[-1] > N_PLY - 1:
        raise ValueError(f"interfaces must lie in 1..{N_PLY - 1}; got {list(interfaces)}")

    if tracks is None:
        tracks = roller_tracks()
    distances = leg_stations(refine, support_subdivisions, load_subdivisions, tracks=tracks)
    n_leg, n_arc, n_r = len(distances) - 1, N_SECTOR * refine, N_PLY * refine
    nx = 2 * n_leg + n_arc
    station = np.arange(nx + 1)
    # Polar angle of each length station (constant along a leg) and its distance along
    # the leg from the end of the bend (zero in the bend).
    psi = np.clip(
        (station - n_leg) * (2.0 * HALF_ANGLE / n_arc) - HALF_ANGLE, -HALF_ANGLE, HALF_ANGLE
    )
    leg_step = LEG_LENGTH / (N_LEG * refine)
    along = distances[np.maximum(np.maximum(n_leg - station, station - n_leg - n_arc), 0)]
    side = np.sign(station - 0.5 * nx)
    radius = R_INNER + (THICKNESS / n_r) * np.arange(n_r + 1)
    ys = np.linspace(-0.5 * WIDTH, 0.5 * WIDTH, N_WIDTH + 1)

    x = radius[None, :] * np.sin(psi)[:, None] + (side * along * np.cos(HALF_ANGLE))[:, None]
    z = radius[None, :] * np.cos(psi)[:, None] - (along * np.sin(HALF_ANGLE))[:, None]
    # The apex station lies exactly on the symmetry plane.
    x[nx // 2, :] = 0.0
    grid = np.empty((nx + 1, N_WIDTH + 1, n_r + 1, 3))
    grid[..., 0] = x[:, None, :]
    grid[..., 1] = ys[None, :, None]
    grid[..., 2] = z[:, None, :]
    points = grid.transpose(2, 1, 0, 3).reshape(-1, 3)

    cells, ijk = hex8_grid(nx, N_WIDTH, n_r)
    ply = ijk[:, 2] // refine
    column = ijk[:, 0]
    sector = (column - n_leg) // refine
    region = np.where(
        column < n_leg,
        LEFT_LEG,
        np.where(column >= n_leg + n_arc, RIGHT_LEG, FIRST_SECTOR + sector),
    ).astype(np.int64)

    ply_thickness = THICKNESS / N_PLY
    cracked = None
    if precrack_half_angle is not None:
        if precrack_interface not in interfaces:
            raise ValueError(f"the pre-crack interface {precrack_interface} is not in {interfaces}")
        if not 0.0 < precrack_half_angle <= HALF_ANGLE:
            raise ValueError("the pre-crack half angle must lie in (0, 45 deg]")
        r_crack = interface_radius(precrack_interface)

        def cracked(centroids: np.ndarray) -> np.ndarray:
            r_face = np.hypot(centroids[:, 0], centroids[:, 2])
            psi_face = np.arctan2(centroids[:, 0], centroids[:, 2])
            on_interface = np.abs(r_face - r_crack) < 0.25 * ply_thickness
            return on_interface & (np.abs(psi_face) < precrack_half_angle)

    ins = insert_cohesive_interface(points, cells, ply, list(interfaces), precrack=cracked)
    if precrack_half_angle is not None and not ins.precrack.any():
        raise ValueError("no interface face lies inside the pre-crack")

    def nodes(i: np.ndarray, k: int) -> np.ndarray:
        """Ids of the nodes at the length stations ``i`` and thickness station ``k``, all ``j``."""
        ii, jj = np.meshgrid(np.atleast_1d(i), np.arange(N_WIDTH + 1), indexing="ij")
        return np.sort((ii + (nx + 1) * (jj + (N_WIDTH + 1) * k)).reshape(-1)).astype(np.int64)

    left, right = np.arange(0, n_leg + 1), np.arange(n_leg + n_arc, nx + 1)
    tol = 1e-6 * leg_step
    big = np.inf
    p = ins.points
    # Interface faces of the bend, pre-cracked ones included: a leg face has its centroid
    # at a polar angle beyond the end of the bend.
    face_centre = p[ins.bottom_faces].mean(axis=1)
    in_bend = np.abs(np.arctan2(face_centre[:, 0], face_centre[:, 2])) < HALF_ANGLE
    # The outer and inner faces lie on no interface, so their node ids are those of the
    # grid; the sets on the symmetry plane must hold both sides of every interface and
    # are selected by position.
    sets = {
        # Outer side minus inner side along z is positive for an interface that opens
        # anywhere in the bend (the ply normal is within 45 degrees of z there). The sets
        # cover the whole bend and every interface, so the measure grows wherever a
        # delamination starts or runs; the elastic strain of the plies is not in it.
        "open_plus": np.unique(ins.top_faces[in_bend]),
        "open_minus": np.unique(ins.bottom_faces[in_bend]),
        "outer_left": nodes(left, n_r),
        "outer_right": nodes(right, n_r),
        "inner_left": nodes(left, 0),
        "inner_right": nodes(right, 0),
        "sym_plane": point_set_box(p, [-tol, -big, -big], [tol, big, big]),
        "mid_line": point_set_box(p, [-tol, -tol, -big], [tol, tol, big]),
        "apex_outer": nodes(nx // 2, n_r),
        "apex_inner": nodes(nx // 2, 0),
    }
    for name, ids in sets.items():
        if ids.size == 0:
            raise ValueError(f"node set {name!r} is empty")
    geometry = {
        "r_inner_m": R_INNER,
        "thickness_m": THICKNESS,
        "width_m": WIDTH,
        "leg_length_m": LEG_LENGTH,
        "half_angle_rad": HALF_ANGLE,
        "n_ply": N_PLY,
        "radial_element_m": THICKNESS / n_r,
        "arc_element_rad": 2.0 * HALF_ANGLE / n_arc,
        "leg_element_m": leg_step,
        "support_track_m": tracks["support"],
        "load_track_m": tracks["load"],
        "support_element_m": leg_step / support_subdivisions,
        "load_element_m": leg_step / load_subdivisions,
        "interfaces": np.asarray(interfaces, dtype=np.int64),
        "interface_radius_m": np.asarray([interface_radius(k) for k in interfaces]),
        "region_ids": np.asarray(REGION_IDS, dtype=np.int64),
        "region_angle_rad": np.asarray([region_angle(r) for r in REGION_IDS]),
        "mesh_version": MESH_VERSION,
    }
    return {
        "insertion": ins,
        "ply": ply,
        "region": region,
        "ijk": ijk,
        "sets": sets,
        "geometry": geometry,
    }


def write(
    path: Path,
    refine: int = 1,
    interfaces: tuple[int, ...] | None = None,
    precrack_half_angle: float | None = None,
    precrack_interface: int = PRECRACK_INTERFACE,
    *,
    support_subdivisions: int = 1,
    load_subdivisions: int = 1,
    tracks: dict | None = None,
) -> str:
    """Build the mesh, write ``path`` and its ``.meta.npz``; return a one-line summary."""
    from tiprpo.pre.mesh import write_cohesive_mesh

    path = Path(path)
    model = build(
        refine,
        interfaces,
        precrack_half_angle,
        precrack_interface,
        support_subdivisions=support_subdivisions,
        load_subdivisions=load_subdivisions,
        tracks=tracks,
    )
    ins = model["insertion"]
    write_cohesive_mesh(
        path,
        ins,
        block=BLOCK,
        precrack_block=PRECRACK_BLOCK,
        point_sets=model["sets"],
        cell_regions=model["region"],
    )
    np.savez(
        path.with_suffix(".meta.npz"),
        points=ins.points,
        cells=ins.cells,
        ply=model["ply"],
        region=model["region"],
        ijk=model["ijk"],
        **{f"set_{name}": ids for name, ids in model["sets"].items()},
        **model["geometry"],
    )
    return (
        f"{path.name}: {ins.cells.shape[0]} HEX8, {ins.points.shape[0]} nodes, "
        f"{int((~ins.precrack).sum())} intact and {int(ins.precrack.sum())} pre-cracked "
        f"cohesive faces (refine {refine})"
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--refine", type=int, default=1, help="whole factor on the element counts")
    p.add_argument(
        "--support-subdivisions",
        type=int,
        default=1,
        help="extra division factor along the support tracks",
    )
    p.add_argument(
        "--load-subdivisions",
        type=int,
        default=1,
        help="extra division factor along the loading tracks",
    )
    p.add_argument(
        "--precrack",
        type=float,
        default=None,
        metavar="HALF_ANGLE_DEG",
        help="half angle [deg] about the apex of the faces that start fully failed",
    )
    p.add_argument(
        "--precrack-interface",
        type=int,
        default=PRECRACK_INTERFACE,
        help="ply interface (1..7 from the inner face) that carries the pre-crack",
    )
    p.add_argument(
        "--config", type=Path, help="derive roller tracks from this deck and its lam_max"
    )
    p.add_argument("--out", type=Path, required=True, help="output .inp path")
    a = p.parse_args()
    tracks = None
    if a.config:
        import yaml

        raw = yaml.safe_load(a.config.read_text())
        tracks = deck_tracks(raw)
    half_angle = None if a.precrack is None else float(np.deg2rad(a.precrack))
    print(
        write(
            a.out,
            a.refine,
            None,
            half_angle,
            a.precrack_interface,
            support_subdivisions=a.support_subdivisions,
            load_subdivisions=a.load_subdivisions,
            tracks=tracks,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
