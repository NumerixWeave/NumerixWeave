#!/usr/bin/env python
"""Short-beam laminate with a cohesive midplane for 3-point bending (demo fem/29).

A flat unidirectional laminate in ASTM D2344 proportions: thickness ``h``, span ``4 h``,
length ``6 h``, width ``2 h``. Frame (SI metres): ``x`` along the span with midspan at
``x = 0``, ``y`` across the width with mid-width at ``y = 0``, ``z`` through the thickness
with the midplane at ``z = 0``. The fibres run along ``x``.

The HEX8 block is split along ply interfaces with ``tiprpo.pre.mesh``: every node on a
chosen interface gets a coincident copy, and each interface face becomes one zero-thickness
cohesive element (face sets ``COH`` / ``COH_top``). Faces inside the pre-crack range are
written to ``COH_PRE`` / ``COH_PRE_top`` and start fully failed in tifem
(``mesh.precrack_block``). Each ply is one volume set, named by its ply number from 0.

Node sets:

    top_face, bottom_face   z = +h/2 and z = -h/2 (roller candidates)
    pin_lower, pin_upper    midspan node line on the lower and on the upper side of the
                            midplane interface (u_x = 0 on both)
    mid_width               all nodes with y = 0 (u_y = 0)
    slip_plus, slip_minus   all midplane interface nodes except the midspan lines, split by
                            side so that the mean of slip_plus minus the mean of slip_minus
                            along x is the mean slip of the two halves over the whole
                            midplane (the control measure of ``--control interface_mean``)
    end_slip_plus,          midplane interface nodes at the two beam ends, split the same
    end_slip_minus          way: the mean slip at the beam ends (the control measure of
                            ``--control point``)
    midplane_supports       midplane nodes above the two supports (deflection reference)

Besides the ``.inp`` file a ``.meta.npz`` file with the same stem holds the arrays the
post-processing reads (points, cells, node sets and the geometry).

Examples
--------
    uv run python gen_mesh.py --out meshes/short_beam_intact.inp
    uv run python gen_mesh.py --precrack -12e-3 -4e-3 --out meshes/short_beam_precrack.inp
    uv run python gen_mesh.py --interfaces all --out meshes/short_beam_all_plies.inp
    uv run python gen_mesh.py --he 0.25e-3 --out meshes/short_beam_fine.inp
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

THICKNESS = 4.0e-3  # h [m]
SPAN = 4.0 * THICKNESS  # distance between the support axes [m]
LENGTH = 6.0 * THICKNESS  # specimen length [m]
WIDTH = 2.0 * THICKNESS  # b [m]
N_PLY = 8
ELEMENT_SIZE = 0.5e-3  # element edge along x and z [m]
N_WIDTH = 2  # elements across the width; even, so that y = 0 is a node station

BLOCK = "COH"
PRECRACK_BLOCK = "COH_PRE"
# Raised whenever the node sets or the layout of the files change; run.py rebuilds a
# default mesh whose .meta.npz carries another number.
MESH_VERSION = 3


def _whole(value: float, step: float, what: str) -> int:
    """``value / step`` as an integer; raises when it is not one."""
    n = round(value / step)
    if n < 1 or abs(n * step - value) > 1e-9 * value:
        raise ValueError(f"{what} = {value:g} m is not a whole number of elements of {step:g} m")
    return n


def structured_hex8(xs: np.ndarray, ys: np.ndarray, zs: np.ndarray):
    """HEX8 tensor grid. Returns ``(points, cells, k_of_cell)``.

    Node ``(i, j, k)`` has the id ``i + nx1 * (j + ny1 * k)``; ``k_of_cell`` is the layer
    index along ``z`` of each cell.
    """
    nx, ny, nz = xs.size - 1, ys.size - 1, zs.size - 1
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1)
    points = grid.transpose(2, 1, 0, 3).reshape(-1, 3)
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
    return points, cells, k


def build(
    he: float = ELEMENT_SIZE,
    interfaces: tuple[int, ...] | None = None,
    precrack: tuple[float, float] | None = None,
) -> dict:
    """Split laminate and its node sets.

    Args:
        he: element edge along ``x`` and ``z`` [m]. It must divide the ply thickness, half
            the span and half the length.
        interfaces: ply interfaces that get cohesive elements; ``k`` lies between ply
            ``k - 1`` and ply ``k``. Default: the midplane only. The midplane must be in
            the list, because the pin lines and the control sets sit on it.
        precrack: ``(x0, x1)`` [m]; the midplane faces whose centroid lies in
            ``x0 < x < x1`` start fully failed.

    Returns a dict with the ``CohesiveInsertion`` (``insertion``), the ply of each cell
    (``ply``), the node sets (``sets``) and the geometry (``geometry``).
    """
    from tiprpo.pre.mesh import insert_cohesive_interface, point_set_box

    ply_thickness = THICKNESS / N_PLY
    per_ply = _whole(ply_thickness, he, "ply thickness")
    nx_half = _whole(0.5 * LENGTH, he, "half length")
    _whole(0.5 * SPAN, he, "half span")
    midplane = N_PLY // 2
    interfaces = (midplane,) if interfaces is None else tuple(sorted(set(interfaces)))
    if midplane not in interfaces:
        raise ValueError(f"interfaces must contain the midplane interface {midplane}")
    if interfaces[0] < 1 or interfaces[-1] > N_PLY - 1:
        raise ValueError(f"interfaces must lie in 1..{N_PLY - 1}; got {list(interfaces)}")

    xs = he * np.arange(-nx_half, nx_half + 1, dtype=np.float64)
    ys = np.linspace(-0.5 * WIDTH, 0.5 * WIDTH, N_WIDTH + 1)
    zs = he * np.arange(-(N_PLY * per_ply) // 2, (N_PLY * per_ply) // 2 + 1, dtype=np.float64)
    points, cells, k_of_cell = structured_hex8(xs, ys, zs)
    ply = (k_of_cell // per_ply).astype(np.int64)

    cracked = None
    if precrack is not None:
        x0, x1 = (float(v) for v in precrack)
        if not x0 < x1:
            raise ValueError(f"precrack needs x0 < x1; got {precrack}")

        def cracked(centroids: np.ndarray) -> np.ndarray:
            on_midplane = np.abs(centroids[:, 2]) < 0.25 * ply_thickness
            return on_midplane & (centroids[:, 0] > x0) & (centroids[:, 0] < x1)

    ins = insert_cohesive_interface(points, cells, ply, list(interfaces), precrack=cracked)
    if precrack is not None and not ins.precrack.any():
        raise ValueError(f"no midplane face lies in the pre-crack range {precrack}")

    p = ins.points
    tol = 1e-6 * he
    big = np.inf
    on_mid = ins.interface_of_face == midplane
    lower = np.unique(ins.bottom_faces[on_mid])
    upper = np.unique(ins.top_faces[on_mid])

    def station(side: np.ndarray, x: float) -> np.ndarray:
        """Nodes of one interface side at the span position ``x``."""
        return np.intersect1d(side, point_set_box(p, [x - tol, -big, -big], [x + tol, big, big]))

    def half(side: np.ndarray, sign: float) -> np.ndarray:
        """Nodes of one interface side with ``sign * x > 0`` (the midspan line left out)."""
        if sign > 0:
            return np.intersect1d(side, point_set_box(p, [tol, -big, -big], [big, big, big]))
        return np.intersect1d(side, point_set_box(p, [-big, -big, -big], [-tol, big, big]))

    half_h, half_len, half_span = 0.5 * THICKNESS, 0.5 * LENGTH, 0.5 * SPAN
    sets = {
        "top_face": point_set_box(p, [-big, -big, half_h - tol], [big, big, half_h + tol]),
        "bottom_face": point_set_box(p, [-big, -big, -half_h - tol], [big, big, -half_h + tol]),
        "mid_width": point_set_box(p, [-big, -tol, -big], [big, tol, big]),
        "pin_lower": station(lower, 0.0),
        "pin_upper": station(upper, 0.0),
        # Upper minus lower slip for x > 0, lower minus upper for x < 0: under a descending
        # nose the two contributions have the same sign, whichever side slips. The sets
        # cover the whole midplane: the slip at the beam ends alone stays zero until a
        # delamination has run all the way out, so it cannot steer the path before that.
        "slip_plus": np.concatenate([half(upper, +1.0), half(lower, -1.0)]),
        "slip_minus": np.concatenate([half(lower, +1.0), half(upper, -1.0)]),
        # The same sign convention at the beam ends only. The end slip stays near zero
        # until a delamination has run out to an end, so this measure steers the path only
        # after that.
        "end_slip_plus": np.concatenate([station(upper, half_len), station(lower, -half_len)]),
        "end_slip_minus": np.concatenate([station(lower, half_len), station(upper, -half_len)]),
        "midplane_supports": np.concatenate(
            [station(side, x) for side in (lower, upper) for x in (-half_span, half_span)]
        ),
    }
    for name, nodes in sets.items():
        if nodes.size == 0:
            raise ValueError(f"node set {name!r} is empty")
    geometry = {
        "thickness_m": THICKNESS,
        "span_m": SPAN,
        "length_m": LENGTH,
        "width_m": WIDTH,
        "element_size_m": he,
        "n_ply": N_PLY,
        "midplane_interface": midplane,
        "mesh_version": MESH_VERSION,
    }
    return {"insertion": ins, "ply": ply, "sets": sets, "geometry": geometry}


def write(
    path: Path,
    he: float = ELEMENT_SIZE,
    interfaces: tuple[int, ...] | None = None,
    precrack: tuple[float, float] | None = None,
) -> str:
    """Build the mesh, write ``path`` and its ``.meta.npz``; return a one-line summary."""
    from tiprpo.pre.mesh import write_cohesive_mesh

    path = Path(path)
    model = build(he, interfaces, precrack)
    ins = model["insertion"]
    write_cohesive_mesh(
        path,
        ins,
        block=BLOCK,
        precrack_block=PRECRACK_BLOCK,
        point_sets=model["sets"],
        cell_regions=model["ply"],
    )
    np.savez(
        path.with_suffix(".meta.npz"),
        points=ins.points,
        cells=ins.cells,
        ply=model["ply"],
        **{f"set_{name}": nodes for name, nodes in model["sets"].items()},
        **model["geometry"],
    )
    return (
        f"{path.name}: {ins.cells.shape[0]} HEX8, {ins.points.shape[0]} nodes, "
        f"{int((~ins.precrack).sum())} intact and {int(ins.precrack.sum())} pre-cracked "
        f"cohesive faces (element size {he * 1e3:g} mm)"
    )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--he", type=float, default=ELEMENT_SIZE, help="element edge along x, z [m]")
    p.add_argument(
        "--interfaces",
        choices=("mid", "all"),
        default="mid",
        help="cohesive elements at the midplane only, or at every ply interface",
    )
    p.add_argument(
        "--precrack",
        type=float,
        nargs=2,
        metavar=("X0", "X1"),
        default=None,
        help="span range [m] of the midplane faces that start fully failed",
    )
    p.add_argument("--out", type=Path, required=True, help="output .inp path")
    a = p.parse_args()
    interfaces = tuple(range(1, N_PLY)) if a.interfaces == "all" else None
    precrack = None if a.precrack is None else (a.precrack[0], a.precrack[1])
    print(write(a.out, a.he, interfaces, precrack))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
