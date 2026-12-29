"""Zero-thickness cohesive interfaces between cell layers of a HEX8 mesh.

:func:`insert_cohesive_interface` takes a conforming HEX8 mesh and a layer label per
cell (for example a ply id) and splits the mesh along the faces between layers:

- Interface ``k`` is the set of faces shared by one cell with ``layer < k`` and one
  with ``layer >= k``.
- Every node on interface ``k`` gets a coincident copy; cells with ``layer >= k``
  use the copy. A node on several interfaces is copied once per interface, so a
  cell sees the copy number "how many of the node's interfaces lie at or below my
  layer". Nodes on the outer boundary are split as well.
- Each interface face becomes one cohesive element: ``bottom_faces[f]`` are the
  nodes of the lower cell, ``top_faces[f][j]`` the coincident node of the upper
  cell. The four nodes run counter-clockwise seen from the upper side, so the
  bilinear face normal ``g1 x g2`` (``g1 = dx/dxi``, ``g2 = dx/deta``) points from
  the lower cell into the upper one. The order is fixed from the two cell
  centroids, so it does not depend on the local numbering of either cell.
- Cells keep their count, row order and volumes; the points of the input mesh are
  kept and the copies are appended after them.

A pre-crack is a set of interface faces whose cohesive elements start fully
failed; the nodes stay split like everywhere else on the interface.
:func:`write_cohesive_mesh` writes the result as an Abaqus ``.inp`` file that
tifem reads with ``mesh.cohesive_block`` (and ``mesh.precrack_block``).
:func:`point_set_box` selects node ids in a box, for naming load and control sets.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

__all__ = [
    "CohesiveInsertion",
    "insert_cohesive_interface",
    "point_set_box",
    "write_cohesive_mesh",
]

# Local corner indices of the six HEX8 faces (standard HEX8 numbering). Only the set of
# nodes and their cyclic order matter here; the orientation is fixed afterwards.
_HEX8_FACES = np.array(
    [
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (1, 2, 6, 5),
        (3, 7, 6, 2),
        (0, 4, 7, 3),
    ],
    dtype=np.int64,
)


@dataclass(frozen=True)
class CohesiveInsertion:
    """A HEX8 mesh split along cell layers, with the cohesive faces between them."""

    points: np.ndarray  # (N + n_dup, 3); copies appended, coincident with their originals
    cells: np.ndarray  # (M, 8) HEX8 connectivity, upper-side cells use the copies
    bottom_faces: np.ndarray  # (F, 4) lower-side nodes of each interface face
    top_faces: np.ndarray  # (F, 4) the coincident upper-side nodes, same column order
    interface_of_face: np.ndarray  # (F,) the interface ``k`` of each face
    precrack: np.ndarray  # (F,) bool, faces that start fully failed
    twins: np.ndarray  # (n_dup, 2) [original, copy]


def _face_normals(p: np.ndarray) -> np.ndarray:
    """``g1 x g2`` of the bilinear quad at its centre, up to a positive factor; p is (F, 4, 3)."""
    g1 = -p[:, 0] + p[:, 1] + p[:, 2] - p[:, 3]
    g2 = -p[:, 0] - p[:, 1] + p[:, 2] + p[:, 3]
    return np.cross(g1, g2)


def _local_positions(cell_rows: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """Column of each ``nodes[f, j]`` within ``cell_rows[f]``; both index the original mesh."""
    match = cell_rows[:, None, :] == nodes[:, :, None]  # (F, 4, 8)
    return match.argmax(axis=2)


def insert_cohesive_interface(
    points: np.ndarray,
    cells: np.ndarray,
    layer_of_cell: np.ndarray,
    interfaces: Sequence[int],
    *,
    precrack: Callable[[np.ndarray], np.ndarray] | None = None,
) -> CohesiveInsertion:
    """Split a HEX8 mesh along the faces between cell layers; see the module docstring.

    ``interfaces`` lists the splits: ``k`` separates layers ``< k`` from layers ``>= k``.
    ``precrack`` maps the face centroids ``(F, 3)`` to a boolean ``(F,)`` that marks the
    pre-cracked faces. A face whose two cells are more than one interface apart (a
    layer that ends between them) is a single cohesive face, labelled with the lowest
    interface it crosses. Faces are ordered by interface.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points must be (N, 3); got shape {pts.shape}")
    con = np.asarray(cells)
    if con.ndim != 2 or con.shape[1] != 8:
        raise ValueError(f"cells must be (M, 8) HEX8 connectivity; got shape {con.shape}")
    if not np.issubdtype(con.dtype, np.integer):
        raise ValueError("cells must hold integer node ids")
    con = con.astype(np.int64)
    n_nodes, n_cells = pts.shape[0], con.shape[0]
    if n_cells == 0:
        raise ValueError("cells is empty")
    if con.min() < 0 or con.max() >= n_nodes:
        raise ValueError("cells reference node ids outside points")

    layer = np.asarray(layer_of_cell)
    if layer.shape != (n_cells,):
        raise ValueError(f"layer_of_cell must be ({n_cells},); got shape {layer.shape}")
    if not np.issubdtype(layer.dtype, np.integer) and not np.all(np.equal(np.mod(layer, 1), 0)):
        raise ValueError("layer_of_cell must hold integer layer labels")
    layer = layer.astype(np.int64)

    ks_raw = np.asarray(list(interfaces)).reshape(-1)
    if ks_raw.size == 0:
        raise ValueError("interfaces is empty")
    if not np.issubdtype(ks_raw.dtype, np.integer) or np.issubdtype(ks_raw.dtype, np.bool_):
        raise ValueError(f"interfaces must be integers; got {ks_raw.tolist()}")
    ks_in = ks_raw.astype(np.int64)
    ks = np.unique(ks_in)
    if ks.size != ks_in.size:
        raise ValueError(f"interfaces has repeated entries: {list(ks_in)}")
    n_k = ks.size

    # Pair the faces of all cells by their node sets.
    slot_nodes = con[:, _HEX8_FACES].reshape(-1, 4)  # (6M, 4), slot = 6 * cell + local face
    keys = np.sort(slot_nodes, axis=1)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.reshape(-1)
    if counts.max() > 2:
        raise ValueError("the mesh is not conforming: a face is shared by more than two cells")
    order = np.argsort(inverse, kind="stable")
    starts = np.cumsum(counts) - counts
    shared = np.flatnonzero(counts == 2)
    slot_a = order[starts[shared]]
    slot_b = order[starts[shared] + 1]
    cell_a, cell_b = slot_a // 6, slot_b // 6

    lower = np.where(layer[cell_a] <= layer[cell_b], cell_a, cell_b)
    upper = np.where(layer[cell_a] <= layer[cell_b], cell_b, cell_a)
    lower_slot = np.where(lower == cell_a, slot_a, slot_b)
    # Interfaces crossed by each shared face: ks[first:last] lie in (layer_lo, layer_hi].
    first = np.searchsorted(ks, layer[lower], side="right")
    last = np.searchsorted(ks, layer[upper], side="right")
    is_iface = first < last
    # Every requested interface must be crossed by at least one face.
    crossed = np.zeros(n_k, dtype=bool)
    for i in range(n_k):
        crossed[i] = np.any((first <= i) & (i < last))
    if not np.all(crossed):
        raise ValueError(
            f"no face separates the layers at interfaces {ks[~crossed].tolist()}; "
            "check layer_of_cell and interfaces"
        )
    lower, upper, lower_slot = lower[is_iface], upper[is_iface], lower_slot[is_iface]
    first, last = first[is_iface], last[is_iface]

    # Which interfaces each original node lies on.
    face_nodes = slot_nodes[lower_slot]  # (F, 4) original ids, lower cell's cyclic order
    on_iface = np.zeros((n_nodes, n_k), dtype=bool)
    for i in range(n_k):
        sel = (first <= i) & (i < last)
        on_iface[face_nodes[sel].ravel(), i] = True

    # Copy number of every (cell, corner): interfaces of the node at or below the cell's layer.
    at_or_below = ks[None, :] <= layer[:, None]  # (M, K)
    copy_no = (on_iface[con] & at_or_below[:, None, :]).sum(axis=2)  # (M, 8)
    split = copy_no > 0
    # Only copies some cell uses are created, so no node is left without a cell.
    copy_key = con[split] * (n_k + 1) + copy_no[split]
    used_keys, copy_index = np.unique(copy_key, return_inverse=True)
    n_dup = used_keys.size
    twins = np.stack([used_keys // (n_k + 1), n_nodes + np.arange(n_dup, dtype=np.int64)], axis=1)
    new_cells = con.copy()
    new_cells[split] = n_nodes + copy_index.reshape(-1)
    new_points = np.concatenate([pts, pts[twins[:, 0]]], axis=0)

    # Orient each face so that g1 x g2 points from the lower to the upper cell centroid.
    centroids = pts[con].mean(axis=1)
    normal = _face_normals(pts[face_nodes])
    towards = centroids[upper] - centroids[lower]
    proj = np.einsum("fi,fi->f", normal, towards)
    scale = np.linalg.norm(normal, axis=1) * np.linalg.norm(towards, axis=1)
    if np.any(~np.isfinite(proj)) or np.any(np.abs(proj) <= 1e-12 * scale):
        raise ValueError(
            "an interface face is degenerate or lies along the line between its two cell "
            "centroids; its orientation cannot be decided"
        )
    flip = proj < 0.0
    face_nodes[flip] = face_nodes[flip][:, [0, 3, 2, 1]]

    rows = np.arange(face_nodes.shape[0])[:, None]
    bottom = new_cells[lower][rows, _local_positions(con[lower], face_nodes)]
    top = new_cells[upper][rows, _local_positions(con[upper], face_nodes)]
    iface = ks[first]

    by_iface = np.argsort(iface, kind="stable")
    bottom, top, iface = bottom[by_iface], top[by_iface], iface[by_iface]

    if precrack is None:
        cracked = np.zeros(bottom.shape[0], dtype=bool)
    else:
        cracked = np.asarray(precrack(new_points[bottom].mean(axis=1)))
        if cracked.shape != (bottom.shape[0],):
            raise ValueError(
                f"precrack must return shape ({bottom.shape[0]},); got {cracked.shape}"
            )
        if cracked.dtype != np.bool_:
            raise ValueError(f"precrack must return a boolean array; got dtype {cracked.dtype}")

    return CohesiveInsertion(
        points=new_points,
        cells=new_cells,
        bottom_faces=bottom,
        top_faces=top,
        interface_of_face=iface,
        precrack=cracked,
        twins=twins,
    )


def write_cohesive_mesh(
    path: str | Path,
    insertion: CohesiveInsertion,
    *,
    block: str = "COH",
    precrack_block: str = "COH_PRE",
    cell_data: Mapping[str, np.ndarray] | None = None,
    point_sets: Mapping[str, np.ndarray] | None = None,
    cell_regions: np.ndarray | None = None,
) -> None:
    """Write the split mesh with meshio; use an ``.inp`` path (Abaqus) for tifem.

    The file holds the HEX8 cells, one quad block and the quad face sets ``<block>``
    (bottom faces) and ``<block>_top`` (paired top faces) for the intact faces, plus
    ``<precrack_block>`` and ``<precrack_block>_top`` when there is a pre-crack. When
    every face is pre-cracked only the last two are written. tifem reads them as
    ``mesh.surfaces`` and pairs the rows of each bottom set with its top set. Each set
    is one contiguous run of quads in the file, so the pairing does not depend on how a
    reader orders set members. Set names must be non-empty and distinct ignoring case,
    because Abaqus set names are case-insensitive.

    The HEX8 cells always carry volume cell sets, which tifem turns into material
    regions: one set ``"0"`` over all cells by default, or, with ``cell_regions`` (one
    non-negative integer per cell, for example the ply id), one set ``str(id)`` per
    distinct id.

    ``point_sets`` (unique integer node ids into ``insertion.points``) are written as
    node sets, together with ``<block>_bot_nodes`` and ``<block>_top_nodes``: the
    lower-side and upper-side nodes of every interface face, pre-cracked ones included.

    ``cell_data`` (one row per HEX8 cell) is attached to the HEX8 block, with zero rows
    for the quads. Abaqus files do not carry cell data; it is kept only by formats that
    do (for example ``.vtu``), and a warning is issued when it would be dropped.
    """
    try:
        import meshio
    except ImportError as exc:  # pragma: no cover
        raise ImportError("write_cohesive_mesh needs meshio (the tiprpo 'mesh' extra).") from exc

    ins = insertion
    n_points, n_cells = ins.points.shape[0], ins.cells.shape[0]
    cracked = np.asarray(ins.precrack, dtype=bool)
    intact = ~cracked
    n_intact, n_cracked = int(intact.sum()), int(cracked.sum())
    if not block or not precrack_block:
        raise ValueError("block and precrack_block must be non-empty names")
    face_names = [block, f"{block}_top", precrack_block, f"{precrack_block}_top"]

    # Volume cell sets on the HEX8 block, named by plain integers.
    if cell_regions is None:
        region_sets = {"0": np.arange(n_cells, dtype=np.int64)}
    else:
        regions = np.asarray(cell_regions)
        if regions.shape != (n_cells,):
            raise ValueError(f"cell_regions must be ({n_cells},); got shape {regions.shape}")
        if not np.issubdtype(regions.dtype, np.integer) or np.issubdtype(regions.dtype, np.bool_):
            raise ValueError(f"cell_regions must hold integers; got dtype {regions.dtype}")
        if regions.min() < 0:
            raise ValueError("cell_regions must be non-negative")
        region_sets = {
            str(int(rid)): np.flatnonzero(regions == rid).astype(np.int64)
            for rid in np.unique(regions)
        }

    # Abaqus set names are case-insensitive, and tifem finds "<block>_top" ignoring case.
    folded = [name.casefold() for name in [*face_names, *region_sets]]
    if len(set(folded)) != len(folded):
        raise ValueError(
            f"cell set names collide (ignoring case): faces {face_names}, "
            f"regions {sorted(region_sets)}"
        )

    groups = []
    if n_intact:
        groups += [
            (block, ins.bottom_faces[intact]),
            (f"{block}_top", ins.top_faces[intact]),
        ]
    if n_cracked:
        groups += [
            (precrack_block, ins.bottom_faces[cracked]),
            (f"{precrack_block}_top", ins.top_faces[cracked]),
        ]
    empty = np.zeros(0, dtype=np.int64)
    cell_sets: dict[str, list[np.ndarray]] = {
        name: [ids, empty] for name, ids in region_sets.items()
    }
    offset = 0
    for name, faces in groups:
        cell_sets[name] = [empty, np.arange(offset, offset + faces.shape[0], dtype=np.int64)]
        offset += faces.shape[0]
    quads = np.concatenate([faces for _, faces in groups], axis=0).astype(np.int64)

    generated = {
        f"{block}_bot_nodes": np.unique(ins.bottom_faces).astype(np.int64),
        f"{block}_top_nodes": np.unique(ins.top_faces).astype(np.int64),
    }
    generated_folded = {name.casefold() for name in generated}
    sets: dict[str, np.ndarray] = {}
    seen: set[str] = set()
    for name, ids in (point_sets or {}).items():
        if not name:
            raise ValueError("point set names must be non-empty")
        if name.casefold() in generated_folded:
            raise ValueError(f"point set {name!r} is generated; choose another name")
        if name.casefold() in seen:
            raise ValueError(f"point set {name!r} repeats another name (ignoring case)")
        seen.add(name.casefold())
        ids = np.asarray(ids).reshape(-1)
        if ids.size and (
            not np.issubdtype(ids.dtype, np.integer) or np.issubdtype(ids.dtype, np.bool_)
        ):
            raise ValueError(f"point set {name!r} must hold integer node ids; got {ids.dtype}")
        ids = ids.astype(np.int64)
        if ids.size and (ids.min() < 0 or ids.max() >= n_points):
            raise ValueError(f"point set {name!r} has node ids outside the mesh")
        if np.unique(ids).size != ids.size:
            raise ValueError(f"point set {name!r} has repeated node ids")
        sets[name] = ids
    sets.update(generated)

    out = Path(path)
    data: dict[str, list[np.ndarray]] = {}
    for name, values in (cell_data or {}).items():
        values = np.asarray(values)
        if values.shape[:1] != (n_cells,):
            raise ValueError(f"cell_data {name!r} must have {n_cells} rows; got {values.shape}")
        data[name] = [values, np.zeros((quads.shape[0], *values.shape[1:]), dtype=values.dtype)]
    is_abaqus = out.suffix.lower() == ".inp"
    if data and is_abaqus:
        warnings.warn(
            "Abaqus .inp files do not carry cell data; cell_data is not written",
            stacklevel=2,
        )

    mesh = meshio.Mesh(
        points=ins.points,
        cells=[("hexahedron", ins.cells.astype(np.int64)), ("quad", quads)],
        point_sets=sets,
        cell_sets=cell_sets,
        cell_data=data or None,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    meshio.write(str(out), mesh, file_format="abaqus" if is_abaqus else None)


def point_set_box(points: np.ndarray, lo, hi) -> np.ndarray:
    """Sorted ids of the points inside the axis-aligned box ``lo <= x <= hi`` (bounds included).

    Use ``-np.inf`` / ``np.inf`` for an open side, and pad the box slightly to catch
    nodes that lie on its faces up to round-off. Copies made by the interface insertion
    coincide with their originals, so both are selected; intersect with the
    ``<block>_bot_nodes`` or ``<block>_top_nodes`` ids to keep one side.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points must be (N, 3); got shape {pts.shape}")
    lo_a = np.asarray(lo, dtype=np.float64).reshape(-1)
    hi_a = np.asarray(hi, dtype=np.float64).reshape(-1)
    if lo_a.shape != (3,) or hi_a.shape != (3,):
        raise ValueError("lo and hi must each have three entries")
    if np.any(np.isnan(lo_a)) or np.any(np.isnan(hi_a)):
        raise ValueError(f"box bounds contain NaN: lo {lo_a.tolist()}, hi {hi_a.tolist()}")
    if np.any(lo_a > hi_a):
        raise ValueError(f"empty box: lo {lo_a.tolist()} exceeds hi {hi_a.tolist()}")
    inside = np.all((pts >= lo_a) & (pts <= hi_a), axis=1)
    return np.flatnonzero(inside).astype(np.int64)
