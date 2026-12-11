"""A rank's local HEX8 mesh, built from the global mesh arrays in piece order.

Local node row ``i`` is global node ``node_ids[i]`` (ascending) and local element row ``j``
is global element ``element_ids[j]`` (global order), the order of the rank's
:class:`tidist.partition.NodePartition`. Node and element sets are mapped to local rows and
keep the order they are listed in. A set named by a nodal load (``traction`` or
``body_force``, applied once per listed node) keeps only the nodes this rank owns, so each
nodal load is applied once over all ranks. Every other set keeps all of its local nodes:
essential conditions are replicated on every incident piece. A face on a cut looks like a
boundary face to the piece's own connectivity, so the piece carries the faces of its elements
that are exterior in the global mesh (``exterior_faces``), and face loads such as pressure
take their faces from :func:`pressure_faces`; each exterior face is on exactly one rank, the
one holding its element.

The flow of a distributed run:

1. rank 0 reads :class:`GlobalMesh`, decomposes it (:func:`tifem.parallel.decomposition.
   centroid_slab`) and writes each rank's :class:`LocalMesh` (:func:`write_local_meshes`);
   :func:`scatter_local_meshes` does this collectively and returns each rank its own piece;
2. each rank writes its mesh file (:meth:`LocalMesh.write_abaqus`) and runs with
   :func:`local_config`, the configuration pointed at that file and its own output directory;
3. after the mesh is loaded, the manager calls :func:`mesh_order_problem` to check that the
   loaded mesh has the piece's node and element order.

Coordinates stay in the units of the mesh file; ``mesh.scale_factor`` is applied when the
local file is read, exactly as for the global file, and the file keeps every float64 bit
(``%.17g``).
"""

from __future__ import annotations

import io
import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from tidist.partition import NodePartition
from tifem.Mesh.partition import check_hex8_mesh, hex8_exterior_faces, hex8_face_table
from tifem.parallel.decomposition import CentroidSlab

NODAL_LOAD_TYPES = ("traction", "body_force")
"""Load types applied once per listed node: their sets keep only owned nodes on a piece."""

PIECE_FILE = "piece.npz"
MESH_FILE = "mesh.inp"


def rank_directory(root: Path | str, rank: int) -> Path:
    """``root / "rank<k>"``, with ``k`` zero-padded to four digits, the directory of one rank."""
    return Path(root) / f"rank{int(rank):04d}"


@dataclass(frozen=True, eq=False)
class GlobalMesh:
    """The arrays of a single-block HEX8 mesh file, in file order and file units.

    ``element_sets`` maps a region ID (the integer ``tifem.Mesh.Mesh_base`` resolves a cell
    set name to) to its element rows; ``point_sets`` maps a node set name to its node rows.
    ``dropped_surfaces`` names face sets the file carries; local meshes do not carry them.
    """

    points: np.ndarray
    connectivity: np.ndarray
    element_sets: dict[int, np.ndarray] = field(default_factory=dict)
    point_sets: dict[str, np.ndarray] = field(default_factory=dict)
    dropped_surfaces: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        points, connectivity = check_hex8_mesh(self.points, self.connectivity)
        object.__setattr__(self, "points", points)
        object.__setattr__(self, "connectivity", connectivity)

    @classmethod
    def read(cls, path: Path | str) -> GlobalMesh:
        """Read a mesh file with meshio, resolving cell sets to region IDs as tifem does.

        Raises:
            ValueError: the file has no ``hexahedron`` block, or a second volume block.
        """
        import meshio

        from tifem.Mesh.Mesh_base import _canonical_cell_type, _resolve_region_id

        mesh = meshio.read(str(path))
        volume = [c for c in mesh.cells if c.dim == 3]
        if len(volume) != 1 or _canonical_cell_type(volume[0].type) != "hexahedron":
            kinds = [c.type for c in volume]
            raise ValueError(
                f"{path}: centroid_slab needs exactly one hexahedron block, got {kinds}"
            )
        block = volume[0].type
        element_sets: dict[int, np.ndarray] = {}
        surfaces = []
        fallback = 0
        for name, by_type in mesh.cell_sets_dict.items():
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
        point_sets = {
            name: np.asarray(rows, dtype=np.int64) for name, rows in (mesh.point_sets or {}).items()
        }
        return cls(
            points=np.asarray(mesh.points, dtype=np.float64),
            connectivity=np.asarray(volume[0].data, dtype=np.int64),
            element_sets=element_sets,
            point_sets=point_sets,
            dropped_surfaces=tuple(sorted(surfaces)),
        )


@dataclass(frozen=True, eq=False)
class LocalMesh:
    """One rank's mesh arrays in piece order, with its exchange rows.

    ``node_owners`` holds the owning rank of each local node; ``owned_rows_by_peer`` and
    ``ghost_rows_by_owner`` are keyed by rank (labels equal ranks under centroid_slab).
    ``exterior_faces`` lists ``(local element row, face)`` for every face of the piece's
    elements on the boundary of the global mesh, face ``f`` being row ``f`` of
    :func:`tifem.Mesh.partition.hex8_face_table`. Node sets the piece does not touch are
    empty arrays.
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

    def write_abaqus(self, path: Path | str) -> Path:
        """Write the local mesh as an Abaqus ``.inp`` file that ``MeshFactory`` reads.

        Nodes and elements are numbered from 1 in local order; each element set is written
        as ``*ELSET, ELSET=<region ID>`` and each non-empty node set under its own name.
        Empty sets are not written (see :func:`local_config`).
        """
        buffer = io.StringIO()
        buffer.write("*NODE\n")
        ids = np.arange(1, len(self.points) + 1)
        np.savetxt(
            buffer,
            np.column_stack((ids, self.points)),
            fmt=["%d", "%.17g", "%.17g", "%.17g"],
            delimiter=", ",
        )
        buffer.write("*ELEMENT, TYPE=C3D8\n")
        np.savetxt(
            buffer,
            np.column_stack((np.arange(1, len(self.connectivity) + 1), self.connectivity + 1)),
            fmt="%d",
            delimiter=", ",
        )
        for region, rows in self.element_sets.items():
            if len(rows):
                _write_set(buffer, f"*ELSET, ELSET={region}", rows + 1)
        for name, rows in self.point_sets.items():
            if len(rows):
                _write_set(buffer, f"*NSET, NSET={name}", rows + 1)
        path = Path(path)
        text = buffer.getvalue()
        atomic_write(path, lambda stream: stream.write(text.encode()))
        return path


def _write_set(buffer: io.StringIO, header: str, ids: np.ndarray) -> None:
    buffer.write(header + "\n")
    ids = np.asarray(ids, dtype=np.int64)
    for start in range(0, len(ids), 16):
        buffer.write(", ".join(str(i) for i in ids[start : start + 16]) + "\n")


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
    ``exterior`` is :func:`tifem.Mesh.partition.hex8_exterior_faces` of the global mesh,
    computed here when not given.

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
        exterior = hex8_exterior_faces(mesh.connectivity)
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


def pressure_faces(local: LocalMesh, node_rows: np.ndarray) -> np.ndarray:
    """Outward-ordered exterior quads of ``local`` whose four nodes all lie in ``node_rows``.

    The piece form of ``tifem.bc_loads.pressure.hex8_boundary_faces``: only faces exterior in
    the global mesh are candidates, so a face on a cut never carries pressure, and each
    exterior face is found on exactly one rank. Faces come in element order and then face
    order, as in the serial search; the orientation is checked against the element centroid
    in the same way. An empty array (not an error) when the piece has no such face; whether
    the run has any is a collective question for the caller.

    Returns:
        ``(Nf, 4)`` int32 local node rows.
    """
    in_set = np.zeros(len(local.points), dtype=bool)
    in_set[np.asarray(node_rows, dtype=np.int64)] = True
    elements, slots = local.exterior_faces[:, 0], local.exterior_faces[:, 1]
    faces = local.connectivity[elements[:, None], hex8_face_table()[slots]]
    keep = in_set[faces].all(axis=1)
    faces, elements = faces[keep], elements[keep]
    p = local.points[faces]
    area = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    outward = p.mean(axis=1) - local.points[local.connectivity[elements]].mean(axis=1)
    flip = np.einsum("ij,ij->i", area, outward) < 0.0
    faces[flip] = faces[flip][:, ::-1]
    return faces.astype(np.int32)


def nodal_load_regions(config: Any) -> frozenset[str]:
    """Node sets named by the nodal loads (``traction``, ``body_force``) of ``config``."""
    loads = getattr(getattr(config, "boundary_conditions", None), "loads", ()) or ()
    return frozenset(load.region for load in loads if load.type in NODAL_LOAD_TYPES)


def write_local_meshes(
    directory: Path | str,
    mesh: GlobalMesh,
    decomposition: CentroidSlab,
    *,
    owned_only_sets: Iterable[str],
) -> list[Path]:
    """Write every rank's :class:`LocalMesh` to ``rank<k>/piece.npz`` under ``directory`` (rank 0).

    ``owned_only_sets`` as for :func:`build_local_mesh`. Returns the files in rank order.
    """
    owned_only = tuple(owned_only_sets)
    exterior = hex8_exterior_faces(mesh.connectivity)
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
    build: Callable[[], tuple[GlobalMesh, CentroidSlab]],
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


def local_config(
    config: Any, local: LocalMesh, *, mesh_file: Path | str, output_directory: Path | str
) -> Any:
    """``config`` for one rank: its mesh file, its output directory, its own conditions.

    A deep copy with ``mesh.file`` and ``output.directory`` replaced. Dirichlet conditions,
    loads and initial velocities on a node set that is empty on this rank are dropped (on a
    piece that does not touch the set they act on nothing; a load builder refuses an empty
    set). A set the global mesh does not have is left in place, so the run still reports it
    as missing.
    """
    cfg = config.model_copy(deep=True)
    cfg.mesh.file = Path(mesh_file)
    cfg.output.directory = Path(output_directory)
    bc = cfg.boundary_conditions
    bc.dirichlet = [d for d in bc.dirichlet if _region_present(d.region, local)]
    bc.loads = [load for load in bc.loads if _region_present(load.region, local)]
    bc.initial_velocity = [v for v in bc.initial_velocity if _region_present(v.region, local)]
    return cfg


def mesh_order_problem(mesh: Any, local: LocalMesh, *, scale_factor: float | None) -> str | None:
    """Why a loaded mesh does not have ``local``'s node and element order, or ``None``.

    ``mesh`` is a ``tifem.Mesh.Mesh_base.MeshClass_base`` (or anything with
    ``get_connectivity_per_type()`` and ``XYZnp``); ``scale_factor`` is ``mesh.scale_factor``
    of the config it was read with. The comparison is exact: the same element type block,
    the same connectivity rows and the same coordinates to the bit. The result is a local
    fact; the caller agrees on it collectively.
    """
    blocks = mesh.get_connectivity_per_type()
    if len(blocks) != 1:
        return f"rank {local.rank}: the mesh has {len(blocks)} element blocks, expected one"
    connectivity = np.asarray(next(iter(blocks.values())))
    if connectivity.shape != local.connectivity.shape or not np.array_equal(
        connectivity, local.connectivity
    ):
        return f"rank {local.rank}: the mesh connectivity differs from its piece"
    points = local.points * scale_factor if scale_factor else local.points
    xyz = np.asarray(mesh.XYZnp)
    if xyz.shape != points.shape or not np.array_equal(xyz, points):
        return f"rank {local.rank}: the mesh coordinates differ from its piece"
    return None


__all__ = [
    "MESH_FILE",
    "NODAL_LOAD_TYPES",
    "PIECE_FILE",
    "GlobalMesh",
    "LocalMesh",
    "build_local_mesh",
    "local_config",
    "mesh_order_problem",
    "nodal_load_regions",
    "pressure_faces",
    "rank_directory",
    "scatter_local_meshes",
    "write_local_meshes",
]
