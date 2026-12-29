"""A rank's local mesh, built from the global mesh arrays in piece order.

Local node row ``i`` is global node ``node_ids[i]`` (ascending) and local element row ``j``
is global element ``element_ids[j]`` (global order), the order of the rank's
:class:`tidist.partition.NodePartition`. Node and element sets are mapped to local rows and
keep the order they are listed in. A set named by a nodal load (``traction`` or
``body_force``, applied once per listed node) keeps only the nodes this rank owns, so each
nodal load is applied once over all ranks. Every other set keeps all of its local nodes:
essential conditions are replicated on every incident piece. A face on a cut looks like a
boundary face to the piece's own connectivity, so a piece carries the faces of its elements
that are exterior in the global mesh (``exterior_faces``), and face loads such as pressure
take their faces from :func:`surface_faces`; each exterior face is on exactly one rank, the
one holding its element.

The flow of a distributed run:

1. rank 0 reads :class:`GlobalMesh`, decomposes it (:mod:`tifem.parallel.decomposition`) and
   writes each rank's :class:`LocalMesh` (:func:`write_local_meshes`);
   :func:`scatter_local_meshes` does this collectively and returns each rank its own piece;
2. each rank runs with :func:`local_config`, the configuration with its own conditions and
   output directory, and ``MeshFactory`` builds the mesh from the piece's arrays
   (:meth:`LocalMesh.to_meshio`) by the steps it takes after reading a file;
3. the manager calls :func:`mesh_order_problem` to check that the built mesh has the piece's
   node and element order.

Coordinates stay in the units of the mesh file; ``mesh.scale_factor`` is applied when the
mesh is built, exactly as for the global file.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from tidist.partition import NodePartition
from tifem.Mesh.partition import (
    CELL_TYPES,
    FACE_TYPES,
    HEX8_NODES,
    check_mesh,
    element_faces,
    exterior_faces,
    face_corners,
    inverted_elements,
)
from tifem.parallel.decomposition import Decomposition

NODAL_LOAD_TYPES = ("traction", "body_force")
"""Load types applied once per listed node: their sets keep only owned nodes on a piece."""

PIECE_FILE = "piece.npz"


def rank_directory(root: Path | str, rank: int) -> Path:
    """``root / "rank<k>"``, with ``k`` zero-padded to four digits, the directory of one rank."""
    return Path(root) / f"rank{int(rank):04d}"


@dataclass(frozen=True, eq=False)
class GlobalMesh:
    """The arrays of a single-block mesh file (HEX8, HEX20, TET4, TET10 or 6-node wedges), in
    file order and file units.

    ``element_sets`` maps a region ID (the integer ``tifem.Mesh.Mesh_base`` resolves a cell
    set name to) to its element rows; ``point_sets`` maps a node set name to its node rows.
    ``region_names`` maps a region ID to the name of its cell set, and ``empty_regions`` the
    number of a numbered cell set without cells to its name.
    ``dropped_surfaces`` names face sets the file carries; local meshes do not carry them.
    """

    points: np.ndarray
    connectivity: np.ndarray
    element_sets: dict[int, np.ndarray] = field(default_factory=dict)
    point_sets: dict[str, np.ndarray] = field(default_factory=dict)
    dropped_surfaces: tuple[str, ...] = ()
    region_names: dict[int, str] = field(default_factory=dict)
    empty_regions: dict[int, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        points, connectivity = check_mesh(self.points, self.connectivity)
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "connectivity", connectivity)

    @classmethod
    def read(cls, path: Path | str) -> GlobalMesh:
        """Read a mesh file (``read_mesh_file``), resolving cell sets to region IDs as tifem does.

        Raises:
            ValueError: the file has no volume block of one of these element families, or a
                second volume block.
        """
        from tifem.Mesh.Mesh_base import (
            GMSH_BOUNDARY_TAGS,
            _canonical_cell_type,
            _resolve_region_id,
            empty_regions,
            table_cell_sets,
        )
        from tifem.Mesh.mesh_files import read_mesh_file

        mesh = read_mesh_file(path)
        mesh.cell_sets.pop(GMSH_BOUNDARY_TAGS, None)
        volume = [c for c in mesh.cells if c.dim == 3]
        if len(volume) != 1 or _canonical_cell_type(volume[0].type) not in CELL_TYPES.values():
            kinds = [c.type for c in volume]
            raise ValueError(
                f"{path}: a decomposed run needs exactly one volume block of "
                f"{', '.join(CELL_TYPES.values())} cells, got {kinds}"
            )
        block = volume[0].type
        # Wedges run as table elements only, whose regions the reader names in its own way.
        named = table_cell_sets(mesh, path) if block == "wedge" else mesh.cell_sets_dict
        element_sets: dict[int, np.ndarray] = {}
        region_names: dict[int, str] = {}
        surfaces = []
        fallback = 0
        for name, by_type in named.items():
            rows = by_type.get(block)
            if rows is None or len(rows) == 0:
                if any(len(v) for v in by_type.values()):
                    surfaces.append(name)
                continue
            region = _resolve_region_id(name, fallback)
            fallback += 1
            if region in element_sets:
                raise ValueError(f"{path}: two cell sets map to region ID {region}")
            element_sets[region] = np.asarray(rows, dtype=np.int64)
            region_names[region] = name
        # Kept as empty sets, so that every rank knows the region is no wrong name.
        empty = empty_regions(named, region_names)
        element_sets.update((region, np.empty(0, dtype=np.int64)) for region in empty)
        point_sets = {
            name: np.asarray(rows, dtype=np.int64) for name, rows in (mesh.point_sets or {}).items()
        }
        return cls(
            points=np.asarray(mesh.points, dtype=np.float64),
            connectivity=np.asarray(volume[0].data, dtype=np.int64),
            element_sets=element_sets,
            point_sets=point_sets,
            dropped_surfaces=tuple(sorted(surfaces)),
            region_names=region_names,
            empty_regions=empty,
        )


@dataclass(frozen=True, eq=False)
class LocalMesh:
    """One rank's mesh arrays in piece order, with its exchange rows.

    ``node_owners`` holds the owning rank of each local node; ``owned_rows_by_peer`` and
    ``ghost_rows_by_owner`` are keyed by rank. ``exterior_faces`` lists ``(local element row,
    face)`` for every face of the piece's elements on the boundary of the global mesh, face
    ``f`` being entry ``f`` of :func:`tifem.Mesh.partition.element_faces`. Node sets the piece
    does not touch are empty arrays.
    """

    rank: int
    size: int
    points: np.ndarray
    connectivity: np.ndarray
    node_ids: np.ndarray
    element_ids: np.ndarray
    node_owners: np.ndarray
    owned_rows_by_peer: dict[int, np.ndarray]
    ghost_rows_by_owner: dict[int, np.ndarray]
    element_sets: dict[int, np.ndarray] = field(default_factory=dict)
    point_sets: dict[str, np.ndarray] = field(default_factory=dict)
    exterior_faces: np.ndarray = field(default_factory=lambda: np.empty((0, 2), np.int64))

    @property
    def piece(self) -> NodePartition:
        """The rank's node partition, rebuilt and validated from the stored arrays."""
        return NodePartition(
            label=self.rank,
            node_ids=self.node_ids,
            node_owners=self.node_owners,
            owned_rows_by_peer=self.owned_rows_by_peer,
            ghost_rows_by_owner=self.ghost_rows_by_owner,
            element_ids=self.element_ids,
            connectivity=self.connectivity,
        )

    @property
    def owned_mask(self) -> np.ndarray:
        """Boolean mask of the local nodes this rank owns."""
        return self.node_owners == self.rank

    def save(self, path: Path | str) -> Path:
        """Write the arrays to an uncompressed ``.npz`` (no pickled objects), atomically."""
        arrays: dict[str, np.ndarray] = {
            "rank": np.int64(self.rank),
            "size": np.int64(self.size),
            "points": self.points,
            "connectivity": self.connectivity,
            "node_ids": self.node_ids,
            "element_ids": self.element_ids,
            "node_owners": self.node_owners,
            "exterior_faces": self.exterior_faces,
        }
        for peer, rows in self.owned_rows_by_peer.items():
            arrays[f"owned_rows/{peer}"] = rows
        for owner, rows in self.ghost_rows_by_owner.items():
            arrays[f"ghost_rows/{owner}"] = rows
        for region, rows in self.element_sets.items():
            arrays[f"element_set/{region}"] = rows
        names = sorted(self.point_sets)
        for index, name in enumerate(names):
            arrays[f"point_set/{index}"] = self.point_sets[name]
        arrays["point_set_names"] = np.array(names, dtype=np.str_)
        path = Path(path)
        atomic_write(path, lambda stream: np.savez(stream, **arrays))
        return path

    @classmethod
    def load(cls, path: Path | str) -> LocalMesh:
        """Read a file written by :meth:`save`."""
        with np.load(Path(path), allow_pickle=False) as data:
            keyed: dict[str, dict[Any, np.ndarray]] = {
                "owned_rows": {},
                "ghost_rows": {},
                "element_set": {},
                "point_set": {},
            }
            for key in data.files:
                group, _, name = key.partition("/")
                if group in keyed and name:
                    keyed[group][int(name)] = data[key]
            names = [str(n) for n in data["point_set_names"]]
            return cls(
                rank=int(data["rank"]),
                size=int(data["size"]),
                points=data["points"],
                connectivity=data["connectivity"],
                node_ids=data["node_ids"],
                element_ids=data["element_ids"],
                node_owners=data["node_owners"],
                owned_rows_by_peer=dict(sorted(keyed["owned_rows"].items())),
                ghost_rows_by_owner=dict(sorted(keyed["ghost_rows"].items())),
                element_sets=dict(sorted(keyed["element_set"].items())),
                point_sets={name: keyed["point_set"][i] for i, name in enumerate(names)},
                exterior_faces=data["exterior_faces"],
            )

    def to_meshio(self) -> Any:
        """The piece as a ``meshio.Mesh``, what a mesh file of it would be read as.

        Nodes, elements and the nodes of each element are in the piece's order, and each set
        keeps its order and repeats. An element set is named by its region ID. Empty sets are
        left out (see :func:`local_config`), and the piece has no face sets.
        """
        import meshio

        from tifem.Mesh.Mesh_base import _MESHIO_CELL_TYPE_ALIASES

        cell = CELL_TYPES[self.connectivity.shape[1]]
        meshio_names = {tifem: name for name, tifem in _MESHIO_CELL_TYPE_ALIASES.items()}
        return meshio.Mesh(
            self.points,
            [(meshio_names.get(cell, cell), self.connectivity)],
            point_sets={name: rows for name, rows in self.point_sets.items() if len(rows)},
            cell_sets={
                str(region): [rows] for region, rows in self.element_sets.items() if len(rows)
            },
        )


def atomic_write(path: Path, write: Callable[[Any], Any]) -> Path:
    """Write ``path`` through ``write(stream)`` into a temporary, then rename it into place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    try:
        with open(partial, "wb") as stream:
            write(stream)
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)
    return path


def _local_rows(global_ids: np.ndarray, sorted_ids: np.ndarray) -> np.ndarray:
    """Local rows of the members of ``global_ids`` present in ``sorted_ids``, in listed order."""
    global_ids = np.asarray(global_ids, dtype=np.int64)
    if len(sorted_ids) == 0 or len(global_ids) == 0:
        return np.empty(0, dtype=np.int64)
    rows = np.searchsorted(sorted_ids, global_ids)
    rows = np.minimum(rows, len(sorted_ids) - 1)
    return rows[sorted_ids[rows] == global_ids]


def build_local_mesh(
    mesh: GlobalMesh,
    piece: NodePartition,
    *,
    size: int,
    owned_only_sets: Iterable[str],
    exterior: np.ndarray | None = None,
) -> LocalMesh:
    """Build rank ``piece.label``'s mesh from the global arrays in piece order.

    ``owned_only_sets`` names the node sets that keep only owned nodes: pass the sets of the
    nodal loads, :func:`nodal_load_regions` of the config, or a node on a cut receives its
    load once per incident rank. Node sets the piece does not touch are kept as empty arrays.
    ``exterior`` is :func:`tifem.Mesh.partition.exterior_faces` of the global mesh, computed
    here when not given.

    Raises:
        ValueError: the piece was not built from elements, does not list them in ascending
            global ID (as ``from_element_labels`` does), or its connectivity does not match
            the global connectivity in piece order.
    """
    if piece.element_ids is None or piece.connectivity is None:
        raise ValueError("the piece carries no elements; build it with from_element_labels")
    element_ids = np.asarray(piece.element_ids, dtype=np.int64)
    node_ids = piece.node_ids
    connectivity = np.asarray(piece.connectivity, dtype=np.int64)
    if not np.array_equal(node_ids[connectivity], mesh.connectivity[element_ids]):
        raise ValueError(f"piece {piece.label} does not match the global connectivity")
    if np.any(np.diff(element_ids) <= 0):
        raise ValueError(f"piece {piece.label} must list its elements in ascending global ID")
    owned = piece.owned_mask
    owned_only = set(owned_only_sets)
    element_sets = {
        int(region): _local_rows(rows, element_ids) for region, rows in mesh.element_sets.items()
    }
    point_sets = {}
    for name, rows in mesh.point_sets.items():
        local = _local_rows(rows, node_ids)
        if name in owned_only:
            local = local[owned[local]]
        point_sets[name] = local
    if exterior is None:
        exterior = exterior_faces(mesh.connectivity)
    local_rows, slots = np.nonzero(exterior[element_ids])
    return LocalMesh(
        rank=piece.label,
        size=int(size),
        points=mesh.points[node_ids],
        connectivity=connectivity,
        node_ids=node_ids,
        element_ids=element_ids,
        node_owners=piece.node_owners,
        owned_rows_by_peer=dict(piece.owned_rows_by_peer),
        ghost_rows_by_owner=dict(piece.ghost_rows_by_owner),
        element_sets=element_sets,
        point_sets=point_sets,
        exterior_faces=np.column_stack((local_rows, slots)).astype(np.int64),
    )


def surface_faces(local: LocalMesh, node_rows: np.ndarray) -> dict[str, np.ndarray]:
    """Outward-ordered exterior faces of ``local`` whose nodes all lie in ``node_rows``.

    The piece form of ``tifem.bc_loads.pressure.hex8_boundary_faces``, for every element
    family: only faces exterior in the global mesh are candidates, so a face on a cut never
    carries a load, and each exterior face is found on exactly one rank. A quadratic face
    needs its mid-side nodes in the set too. Faces come in element order and then face order,
    as in the serial search. HEX8 faces are checked against the element centroid in the same
    way. The faces of the other families are turned round where the element is inverted
    (:func:`tifem.Mesh.partition.inverted_elements`): the corners of a curved quadratic face
    can lie on the other side of the mean of the nodes. An array is empty (not an error) when
    the piece has no such face; whether the run has any is a collective question for the caller.

    Returns:
        ``{face type: (Nf, n) int32 local node rows}`` for each face type of the element
        family (:data:`tifem.Mesh.partition.FACE_TYPES`), corners first, then the mid-side
        nodes as in :func:`tifem.Mesh.partition.element_faces`.
    """
    in_set = np.zeros(len(local.points), dtype=bool)
    in_set[np.asarray(node_rows, dtype=np.int64)] = True
    table = element_faces(local.connectivity.shape[1])
    found = {}
    for width in sorted({len(face) for face in table}):
        nodes = np.array([face if len(face) == width else (0,) * width for face in table])
        of_type = np.array([len(face) == width for face in table])
        elements, slots = local.exterior_faces[of_type[local.exterior_faces[:, 1]]].T
        faces = local.connectivity[elements[:, None], nodes[slots]]
        keep = in_set[faces].all(axis=1)
        faces, elements = faces[keep], elements[keep]
        rows = local.connectivity[elements]
        if rows.shape[1] == HEX8_NODES:
            p = local.points[faces]
            area = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
            outward = p.mean(axis=1) - local.points[rows].mean(axis=1)
            flip = np.einsum("ij,ij->i", area, outward) < 0.0
        else:
            flip = inverted_elements(local.points, rows)
        faces[flip] = faces[flip][:, _turned_round(width)]
        found[FACE_TYPES[width]] = faces.astype(np.int32)
    return found


def _turned_round(width: int) -> list[int]:
    """The order that lists a face of ``width`` nodes the other way round: the corners
    backwards, each mid-side node still between the corners it lies between."""
    corners = face_corners(width)
    order = list(range(corners))[::-1]
    if width > corners:
        order += [*range(width - 2, corners - 1, -1), width - 1]
    return order


def nodal_load_regions(config: Any) -> frozenset[str]:
    """Node sets named by the nodal loads (``traction``, ``body_force``) of ``config``."""
    loads = getattr(getattr(config, "boundary_conditions", None), "loads", ()) or ()
    return frozenset(load.region for load in loads if load.type in NODAL_LOAD_TYPES)


def write_local_meshes(
    directory: Path | str,
    mesh: GlobalMesh,
    decomposition: Decomposition,
    *,
    owned_only_sets: Iterable[str],
) -> list[Path]:
    """Write every rank's :class:`LocalMesh` to ``rank<k>/piece.npz`` under ``directory`` (rank 0).

    ``owned_only_sets`` as for :func:`build_local_mesh`. Returns the files in rank order.
    """
    owned_only = tuple(owned_only_sets)
    exterior = exterior_faces(mesh.connectivity)
    paths = []
    for rank, piece in sorted(decomposition.pieces.items()):
        local = build_local_mesh(
            mesh, piece, size=decomposition.size, owned_only_sets=owned_only, exterior=exterior
        )
        paths.append(local.save(rank_directory(directory, rank) / PIECE_FILE))
    return paths


def _agree(ctx: Any, error: str | None) -> None:
    """One allgather of each rank's error; every rank raises the lowest failing rank's message."""
    errors = ctx.transport.allgather_object(error)
    for rank, message in enumerate(errors):
        if message is not None:
            raise RuntimeError(f"rank {rank}: {message}")


def scatter_local_meshes(
    ctx: Any,
    directory: Path | str,
    build: Callable[[], tuple[GlobalMesh, Decomposition]],
    *,
    owned_only_sets: Iterable[str],
) -> LocalMesh:
    """Collectively give every rank its local mesh, through files under ``directory``.

    Rank 0 calls ``build()`` (read the global mesh and decompose it) and writes every rank's
    piece; then every rank reads its own. The global mesh exists on rank 0 only. Each of the
    two stages ends with one allgather, so a failure on any rank raises the same
    ``RuntimeError`` on every rank instead of leaving peers waiting. ``directory`` must be
    visible to every rank (one node, or a shared file system).
    """
    error = None
    if ctx.rank == 0:
        try:
            mesh, decomposition = build()
            if decomposition.size != ctx.size:
                raise ValueError(
                    f"the decomposition has {decomposition.size} pieces for {ctx.size} ranks"
                )
            write_local_meshes(directory, mesh, decomposition, owned_only_sets=owned_only_sets)
        except Exception as exc:  # reported to every rank by _agree
            error = f"{type(exc).__name__}: {exc}"
    _agree(ctx, error)
    local: Any = None
    try:
        local = LocalMesh.load(rank_directory(directory, ctx.rank) / PIECE_FILE)
        if local.rank != ctx.rank or local.size != ctx.size:
            raise ValueError(f"piece file holds rank {local.rank} of {local.size}")
        error = None
    except Exception as exc:  # reported to every rank by _agree
        error = f"{type(exc).__name__}: {exc}"
    _agree(ctx, error)
    return local


def _region_present(region: str, local: LocalMesh) -> bool:
    from tifem.Sim_managers.config.load_regions import WHOLE_BODY_REGIONS

    if region in WHOLE_BODY_REGIONS:
        return True
    rows = local.point_sets.get(region)
    return rows is None or len(rows) > 0


def _element_region_present(region: int, local: LocalMesh) -> bool:
    rows = local.element_sets.get(int(region))
    return rows is None or len(rows) > 0


def local_config(config: Any, local: LocalMesh, *, output_directory: Path | str) -> Any:
    """``config`` for one rank: its output directory and its own conditions.

    A deep copy with ``output.directory`` replaced; ``mesh.file`` still names the global
    mesh, which the ranks do not read. Dirichlet conditions, loads and initial velocities on
    a node set that is empty on this rank are dropped (on a piece that does not touch the set
    they act on nothing; a load builder refuses an empty set). Orientation assignments lose
    the region IDs whose element set is empty on this rank, and an assignment left without
    regions is dropped: the piece's mesh leaves out empty sets, so the orientation resolver
    would take such a region for a typo. A node set or region the global mesh does not have
    is left in place, so the run still reports it as missing.

    ``debug.step_diagnostics_csv`` and ``debug.solver_iteration_csv`` keep their file names
    but move into ``output_directory``, so that every rank writes its own rows to its own
    file.
    """
    cfg = config.model_copy(deep=True)
    cfg.output.directory = Path(output_directory)
    bc = cfg.boundary_conditions
    bc.dirichlet = [d for d in bc.dirichlet if _region_present(d.region, local)]
    bc.loads = [load for load in bc.loads if _region_present(load.region, local)]
    bc.initial_velocity = [v for v in bc.initial_velocity if _region_present(v.region, local)]
    for material in cfg.materials:
        orientation = getattr(material, "orientation", None)
        if orientation is None:
            continue
        kept = []
        for assignment in orientation.assignments:
            regions = [r for r in assignment.regions if _element_region_present(r, local)]
            if regions:
                assignment.regions = regions
                kept.append(assignment)
        orientation.assignments = kept
    debug = getattr(cfg, "debug", None)
    for name in ("step_diagnostics_csv", "solver_iteration_csv"):
        csv_path = getattr(debug, name, None)
        if csv_path is not None and Path(csv_path).name:
            setattr(debug, name, Path(output_directory) / Path(csv_path).name)
    return cfg


def mesh_order_problem(mesh: Any, local: LocalMesh, *, scale_factor: float | None) -> str | None:
    """Why a loaded mesh does not have ``local``'s node and element order, or ``None``.

    ``mesh`` is a ``tifem.Mesh.Mesh_base.MeshClass_base`` (or anything with
    ``get_connectivity_per_type()`` and ``XYZnp``); ``scale_factor`` is ``mesh.scale_factor``
    of the config it was read with. The comparison is exact: the same element type block,
    the same connectivity rows (in the table's node order when the mesh was built for a table
    element with a cell of its own) and the same coordinates to the bit. The result is a
    local fact; the caller agrees on it collectively.
    """
    blocks = mesh.get_connectivity_per_type()
    if len(blocks) != 1:
        return f"rank {local.rank}: the mesh has {len(blocks)} element blocks, expected one"
    connectivity = np.asarray(next(iter(blocks.values())))
    expected, table = local.connectivity, getattr(mesh, "_table", None)
    if table is not None:
        from tifem.Mesh.table_cells import to_table_order

        expected = to_table_order(expected, table)
    if not np.array_equal(connectivity, expected):
        return f"rank {local.rank}: the mesh connectivity differs from its piece"
    points = local.points * scale_factor if scale_factor else local.points
    xyz = np.asarray(mesh.XYZnp)
    if xyz.shape != points.shape or not np.array_equal(xyz, points):
        return f"rank {local.rank}: the mesh coordinates differ from its piece"
    return None


__all__ = [
    "NODAL_LOAD_TYPES",
    "PIECE_FILE",
    "GlobalMesh",
    "LocalMesh",
    "build_local_mesh",
    "local_config",
    "mesh_order_problem",
    "nodal_load_regions",
    "rank_directory",
    "scatter_local_meshes",
    "surface_faces",
    "write_local_meshes",
]
