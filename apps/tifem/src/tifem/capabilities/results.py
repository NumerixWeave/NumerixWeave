"""Summarize the results that one TiFEM run wrote: displacements, averages and extremes.

The reader takes the run folder as the runner leaves it: ``config.yaml``, the output directory
that it names, and ``diagnostics/run_status.json``. It reads both output formats: ``vtu``, whose
raw files hold the mesh, and ``npz``, which holds the fields alone.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from nw_capabilities.contracts import Diagnostic, ResourceFact, ResourceTable, Severity
from nw_capabilities.input_files import included_files
from nw_capabilities.run_summaries import (
    MAX_STEPS,
    ResultsError,
    RunSummary,
    note,
    number,
    numbers,
    reading,
    spread,
    table,
)
from nw_capabilities.strict_yaml import load_yaml

#: Written by the runner beside the results: whether the run ended, and its unconverged steps.
STATUS_FILE = Path("diagnostics/run_status.json")
#: The order in which TiFEM writes a symmetric tensor.
_COMPONENTS = ("xx", "yy", "zz", "xy", "xz", "yz")
#: Six tetrahedra that fill a hexahedron, by its corner numbers.
_TETRAHEDRA = ((0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6))
_TETRAHEDRON_CODES = (10, 24)
_HEXAHEDRON_CODES = (12, 25)
_WEDGE_CODE = 13
_LOCATIONS = ("node", "element", "point")
#: A mesh with more element sets than this, such as a polycrystal, gets no table of them.
MAX_ELEMENT_SETS = 64
_Reader = Callable[[str], "np.ndarray | None"]


@dataclass(frozen=True)
class Snapshot:
    """The fields written at one step. ``read`` returns ``None`` for a field that is absent.
    ``locations`` gives ``node``, ``element`` or ``point`` for the fields whose record in the
    raw output says where they live."""

    step: int
    time: float
    fields: tuple[str, ...]
    read: _Reader
    locations: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Mesh:
    """The undeformed mesh of the raw output. ``shares[e][q]`` is the share of point ``q`` in
    the volume of element ``e`` and ``places[e][q]`` its position, both known where the output
    records the element's point rule (table elements); ``None`` for the built-in elements."""

    points: np.ndarray
    volumes: np.ndarray
    centres: np.ndarray
    shares: np.ndarray | None = None
    places: np.ndarray | None = None


def _reader(folder: Path, meta: dict[str, Any]) -> _Reader:
    def read(name: str) -> np.ndarray | None:
        if name not in meta:
            return None
        shape = tuple(int(size) for size in meta[name]["shape"])
        kind = np.dtype(meta[name]["dtype"])
        file = folder / f"{name}.bin"
        if not file.resolve().is_relative_to(folder.resolve()):
            raise ResultsError("a result file of this run lies outside its folder")
        with reading(file):
            return np.memmap(file, dtype=kind, mode="r", shape=shape)

    return read


def _array_reader(folder: Path) -> _Reader:
    def read(name: str) -> np.ndarray | None:
        file = folder / f"{name}.npy"
        with reading(file):
            return np.load(file, mmap_mode="r", allow_pickle=False) if file.is_file() else None

    return read


def _snapshots(output: Path) -> list[Snapshot]:
    found: dict[int, Snapshot] = {}
    for file in output.glob("step_*/meta.json"):
        meta = json.loads(file.read_text("utf-8"))
        fields = meta["fields"]
        step = int(meta["step"])
        locations = {
            name: str(record["location"])
            for name, record in fields.items()
            if isinstance(record, dict) and record.get("location") in _LOCATIONS
        }
        found[step] = Snapshot(
            step,
            float(meta.get("time", step)),
            tuple(fields),
            _reader(file.parent, fields),
            locations,
        )
    for file in output.glob("step_*/metadata.npz"):
        with np.load(file, allow_pickle=False) as meta:
            step, time = int(meta["step"]), float(meta["time"])
        names = tuple(sorted(item.stem for item in file.parent.glob("*.npy")))
        found.setdefault(step, Snapshot(step, time, names, _array_reader(file.parent)))
    return [found[step] for step in sorted(found)]


def _volumes(corners: np.ndarray) -> np.ndarray:
    a, b, c, d = (corners[:, index] for index in range(4))
    return np.abs(np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a)) / 6.0


def _wedge_volumes(corners: np.ndarray) -> np.ndarray:
    """Volumes of 6-node wedges, ``corners [e][6][3]``: one triangle, then the other with its
    corners in the same order.

    With the shape functions ``L_i (1 -+ zeta) / 2`` (area coordinates ``L`` of the triangle)
    ``det J`` is linear in ``(xi, eta)`` at a fixed ``zeta`` and quadratic in ``zeta``, so the
    three points ``(1/6, 1/6)``, ``(2/3, 1/6)``, ``(1/6, 2/3)`` of weight 1/6 times two Gauss
    points in ``zeta`` integrate it exactly, also for warped quadrilateral faces. Its sign
    tells which way round the triangles run, which writers and VTK versions disagree on;
    the volume is its size.
    """
    x = np.asarray(corners, dtype=np.float64)
    gauss = 1.0 / np.sqrt(3.0)
    total = np.zeros(len(x))
    for xi, eta in ((1 / 6, 1 / 6), (2 / 3, 1 / 6), (1 / 6, 2 / 3)):
        area = np.array([1.0 - xi - eta, xi, eta])
        d_area = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
        for zeta in (-gauss, gauss):
            low, high = (1.0 - zeta) / 2.0, (1.0 + zeta) / 2.0
            dN = np.zeros((6, 3))
            dN[:3, :2], dN[3:, :2] = d_area * low, d_area * high
            dN[:3, 2], dN[3:, 2] = -area / 2.0, area / 2.0
            total += np.linalg.det(np.einsum("eai,ak->eik", x, dN)) / 6.0
    return np.abs(total)


def _rule_volumes(
    corners: np.ndarray, quadrature: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(volumes [e], shares [e][q], places [e][q][3])`` of elements whose point rule the raw
    output records (``quadrature``: weights, ``N`` and ``dN`` for the nodes in the order of the
    connectivity): ``w_q |det J_eq|`` summed and as shares, and ``N_q x``. ``|det J|`` does
    not depend on which way round the nodes are numbered."""
    weights = np.asarray(quadrature["weights"], dtype=np.float64)
    N = np.asarray(quadrature["N"], dtype=np.float64)
    dN = np.asarray(quadrature["dN"], dtype=np.float64)
    parts = weights * np.abs(np.linalg.det(np.einsum("eai,qak->eqik", corners, dN)))
    volumes = parts.sum(axis=1)
    if not np.all(volumes > 0.0):
        raise ValueError("an element of the raw output has no volume")
    return volumes, parts / volumes[:, None], np.einsum("qa,eai->eqi", N, corners)


def _mesh(output: Path) -> Mesh | None:
    """The undeformed mesh of the raw output, with the volume of every element."""
    manifest_file = output / "manifest.json"
    if not manifest_file.is_file():
        return None
    manifest = json.loads(manifest_file.read_text("utf-8"))
    if not manifest.get("mesh_written"):
        return None
    points = np.fromfile(output / "X0.bin", dtype=np.float32).reshape(manifest["Np"], -1)
    count = manifest["Ne"]
    connectivity = np.fromfile(output / "conn.bin", dtype=np.int32).reshape(count, -1)
    codes = np.fromfile(output / "types.bin", dtype=np.uint8)
    if len(codes) != count:
        raise ValueError(f"types.bin has {len(codes)} entries for {count} elements")
    volumes, centres = np.zeros(count), np.zeros((count, 3))
    points = points.astype(np.float64)
    if points.shape[1] != 3:
        return None
    unknown = sorted(set(codes.tolist()) - {*_TETRAHEDRON_CODES, *_HEXAHEDRON_CODES, _WEDGE_CODE})
    if unknown:
        raise ValueError(
            f"types.bin holds VTK cell types {unknown}, whose volume is not known here"
        )
    flat = np.isin(codes, _TETRAHEDRON_CODES)
    for chosen, corners, parts in (
        (flat, 4, ((0, 1, 2, 3),)),
        (np.isin(codes, _HEXAHEDRON_CODES), 8, _TETRAHEDRA),
    ):
        if chosen.any():
            places = points[connectivity[chosen][:, :corners]]
            volumes[chosen] = sum(_volumes(places[:, part]) for part in parts)
            centres[chosen] = places.mean(axis=1)
    wedges = codes == _WEDGE_CODE
    if wedges.any():
        places = points[connectivity[wedges][:, :6]]
        volumes[wedges] = _wedge_volumes(places)
        centres[wedges] = places.mean(axis=1)
    quadrature = manifest.get("quadrature")
    if quadrature is None:
        return Mesh(points, volumes, centres)
    # a table element: its own rule gives the volumes and the weight of every point
    rule_volumes, shares, rule_places = _rule_volumes(points[connectivity], quadrature)
    return Mesh(points, rule_volumes, centres, shares, rule_places)


def _by_element(
    field: np.ndarray, elements: int, width: int, shares: np.ndarray | None = None
) -> np.ndarray | None:
    """The mean over the points of every element, or ``None`` for a field of the nodes.

    With ``shares`` (the element's rule is known) each point counts with its share of the
    volume; otherwise every point of an element counts the same, as for the built-in
    elements."""
    if field.ndim < 1 or field.shape[0] != elements or field.shape[-1] != width:
        return None
    values = np.asarray(field, dtype=np.float64).reshape(elements, -1, width)
    if shares is not None and shares.shape == values.shape[:2]:
        return np.einsum("eq,eqk->ek", shares, values)
    return values.mean(axis=1)


def _average(field: np.ndarray | None, mesh: Mesh | None) -> np.ndarray | None:
    if field is None or field.ndim < 2 or field.shape[-1] != 6:
        return None
    values = _by_element(field, field.shape[0], 6, None if mesh is None else mesh.shares)
    if values is None:
        return None
    weights = None if mesh is None else mesh.volumes
    if weights is None or len(weights) != len(values):
        return values.mean(axis=0)
    return weights @ values / weights.sum()


def von_mises(stress: np.ndarray) -> np.ndarray:
    """The von Mises stress of tensors written as xx, yy, zz, xy, xz, yz."""
    xx, yy, zz, xy, xz, yz = np.moveaxis(np.asarray(stress, dtype=np.float64), -1, 0)
    normal = 0.5 * ((xx - yy) ** 2 + (yy - zz) ** 2 + (zz - xx) ** 2)
    return np.sqrt(normal + 3.0 * (xy**2 + xz**2 + yz**2))


def _place(point: np.ndarray) -> str:
    return "(" + ", ".join(f"{value:.6g}" for value in point) + ")"


def _displacement_table(used: list[Snapshot], mesh: Mesh | None) -> ResourceTable | None:
    rows = []
    for item in used:
        field = item.read("displacement")
        if field is None or field.ndim != 2 or field.shape[1] != 3:
            continue
        values = np.asarray(field, dtype=np.float64)
        size = np.linalg.norm(values, axis=1)
        if not np.isfinite(size).all():
            rows.append((item.step, item.time, *[None] * 7, ""))
            continue
        node = int(size.argmax())
        where = _place(mesh.points[node]) if mesh is not None else f"node {node}"
        shown = numbers([*values.min(axis=0), *values.max(axis=0), size[node]])
        rows.append((item.step, item.time, *shown, where))
    if not rows:
        return None
    labels = [f"{side} u{axis}" for side in ("lowest", "highest") for axis in "xyz"]
    return table(
        "Displacement at every step",
        ("step", "time", *labels, "largest size", "where"),
        rows,
    )


def _average_table(used: list[Snapshot], mesh: Mesh | None) -> ResourceTable | None:
    weights = None if mesh is None else mesh.volumes
    averages = [
        (item, {name: _average(item.read(name), mesh) for name in ("strain", "stress")})
        for item in used
    ]
    # A field is written at every step or at none.
    present = [name for name in ("strain", "stress") if averages[-1][1][name] is not None]
    if not present:
        return None
    rows = []
    for item, values in averages:
        parts = [values[name] for name in present]
        if all(part is not None for part in parts):
            rows.append((item.step, item.time, *(x for part in parts for x in numbers(part))))
    title = (
        "Volume averages at every step"
        if weights is not None
        else "Averages over the elements at every step (not weighted by volume)"
    )
    labels = [f"{name} {part}" for name in present for part in _COMPONENTS]
    return table(title, ("step", "time", *labels), rows)


def _guessed_location(field: np.ndarray, mesh: Mesh | None) -> str | None:
    """Where a field without a record lives, from its rows, the nodes first, as the summary
    read every field before the record existed; None without a mesh."""
    if mesh is None:
        return None
    if len(field) == len(mesh.points):
        return "node"
    return "element" if len(field) == len(mesh.centres) else None


def _is_scalar(field: np.ndarray, location: str | None) -> bool:
    """Whether ``field``, recorded at ``location``, holds one number per node, element or
    point; without a record, whether it has one column per row that is no vector or tensor."""
    if location == "point":
        return field.ndim == 2 or (field.ndim == 3 and field.shape[2] == 1)
    if location in ("node", "element"):
        return field.ndim == 1 or (field.ndim == 2 and field.shape[1] == 1)
    return field.ndim == 1 or (field.ndim == 2 and field.shape[1] not in (2, 3, 6))


def _where(values: np.ndarray, location: str | None, mesh: Mesh | None) -> str:
    """The place of the highest value of ``values`` (rows of nodes, elements or points)."""
    per_entry = values.reshape(len(values), -1)
    at = int(per_entry.max(axis=1).argmax())
    if mesh is None or location is None:
        return f"entry {at}"
    if location == "node" and len(values) == len(mesh.points):
        return f"node at {_place(mesh.points[at])}"
    if location in ("element", "point") and len(values) == len(mesh.centres):
        if location == "element" or per_entry.shape[1] == 1:
            return f"element at {_place(mesh.centres[at])}"
        point = int(per_entry[at].argmax())
        if mesh.places is not None and mesh.places.shape[1] == per_entry.shape[1]:
            return f"point {point} of an element, at {_place(mesh.places[at, point])}"
        return f"point {point} of the element at {_place(mesh.centres[at])}"
    return f"entry {at}"


def _extremes(last: Snapshot, mesh: Mesh | None) -> list[tuple[Any, ...]]:
    """The range of every scalar field and of the von Mises stress, with the highest place:
    a node, an element, or an integration point by its number in the element and its
    position where the element's point rule is known."""

    def row(name: str, values: np.ndarray, location: str | None) -> tuple[Any, ...]:
        values = np.asarray(values, dtype=np.float64)
        if not np.isfinite(values).all():
            return (name, None, None, "")
        top = float(values.max())
        return (name, number(values.min(), abs(top)), number(top), _where(values, location, mesh))

    rows = []
    for name in last.fields:
        field = last.read(name)
        if field is None or field.size == 0 or field.dtype.kind not in "fiub":
            continue
        recorded = last.locations.get(name)
        location = recorded or _guessed_location(field, mesh)
        if name == "stress" and field.shape[-1] == 6:
            rows.append(row("von Mises stress", von_mises(field), location))
        elif _is_scalar(field, recorded):
            rows.append(row(name, field, location))
    return rows


def _sets_of_the_conditions(config: dict[str, Any]) -> Iterator[str]:
    conditions = config.get("boundary_conditions") or {}
    for name in ("dirichlet", "loads"):
        for item in conditions.get(name) or ():
            yield str(item.get("region"))


def _named_mesh(run_folder: Path, config: dict[str, Any]) -> Path:
    return (run_folder / str((config.get("mesh") or {}).get("file", ""))).resolve()


def _is_usable(mesh: Path, folders: tuple[Path, ...]) -> bool:
    """Whether a mesh and every file that it includes stand in ``folders``."""

    def inside(file: Path) -> bool:
        place = file.resolve()
        return any(place.is_relative_to(folder) for folder in folders)

    try:
        return inside(mesh) and all(inside(file) for _, file in included_files(mesh, inside))
    except OSError:  # a file that cannot be read
        return False


def _mesh_file(file: Path) -> Any:
    """The mesh that the run read, or ``None`` when it has changed its place since."""
    if not file.is_file():
        return None
    from tifem.Mesh.mesh_files import read_mesh_file

    try:
        return read_mesh_file(file)
    except Exception:  # the readers of the formats raise many kinds of errors
        return None


def _node_set_rows(config: dict[str, Any], last: Snapshot, source: Any) -> list[tuple[Any, ...]]:
    """How far the node sets of the boundary conditions have moved on average."""
    field = last.read("displacement")
    if field is None or source is None or len(source.points) != len(field):
        return []
    rows = []
    for name in dict.fromkeys(_sets_of_the_conditions(config)):
        nodes = np.asarray(source.point_sets.get(name, ()), dtype=np.int64)
        if len(nodes) and nodes.max() < len(field):
            moved = np.asarray(field[nodes], dtype=np.float64).mean(axis=0)
            rows.append((name, len(nodes), *numbers(moved)))
    return rows


def _element_set_table(last: Snapshot, mesh: Mesh | None, source: Any) -> ResourceTable | None:
    """Volume averages in every element set, for a mesh with one type of volume element."""
    if mesh is None or source is None:
        return None
    volume_types = {block.type for block in source.cells if block.dim == 3}
    if len(volume_types) != 1:
        return None
    (kind,) = volume_types
    present = {}
    for name in ("strain", "stress"):
        field = last.read(name)
        values = None if field is None else _by_element(field, len(mesh.volumes), 6, mesh.shares)
        if values is not None:
            present[name] = values
    count = sum(len(block.data) for block in source.cells if block.type == kind)
    if not present or count != len(mesh.volumes):
        return None
    rows = []
    for name, members in source.cell_sets_dict.items():
        # Meshio lists the entities around a Gmsh volume as a set. They are no element numbers.
        if name == "gmsh:bounding_entities":
            continue
        inside = np.asarray(members.get(kind, ()), dtype=np.int64)
        weights = mesh.volumes[inside]
        if weights.sum() > 0:
            shares = weights / weights.sum()
            averages = [x for values in present.values() for x in numbers(shares @ values[inside])]
            rows.append((str(name), len(inside), *averages))
    if not 2 <= len(rows) <= MAX_ELEMENT_SETS:
        return None
    labels = [f"{name} {part}" for name in present for part in _COMPONENTS]
    title = f"Volume averages in every element set at step {last.step}"
    return table(title, ("element set", "elements", *labels), rows)


def _status(run_folder: Path) -> dict[str, Any] | None:
    try:
        status = json.loads((run_folder / STATUS_FILE).read_text("utf-8"))
    except (OSError, ValueError):
        return None
    return status if isinstance(status, dict) else None


def _notes(
    status: dict[str, Any] | None, used: int, written: int, finite: bool
) -> list[Diagnostic]:
    notes = []
    if status is None or not status.get("completed"):
        text = "The run did not finish, or is still going. These are the steps written so far."
        notes.append(note("tifem", "unfinished", Severity.WARNING, text))
    failed = [str(step) for step in (status or {}).get("unconverged_steps", ())]
    if failed:
        more = "" if len(failed) <= 20 else f" and {len(failed) - 20} more"
        text = (
            f"The solver did not converge at step {', '.join(failed[:20])}{more}. The run went "
            "on from there, so later steps are doubtful as well."
        )
        notes.append(note("tifem", "not_converged", Severity.WARNING, text))
    if not finite:
        text = "The results hold NaN or infinite values. The solve failed, whatever else is shown."
        notes.append(note("tifem", "not_finite", Severity.WARNING, text))
    if used < written:
        text = f"{used} of {written} written steps were read, evenly spread."
        notes.append(note("tifem", "steps_skipped", Severity.INFO, text))
    return notes


def summarize_run(
    run_folder: Path, *, mesh_root: Path | None = None, usable: tuple[Path, ...] = ()
) -> RunSummary:
    """Read the results below ``run_folder``. Raises :class:`ResultsError` when there are none.

    The mesh that the case names is read as well, and only below ``mesh_root`` when that is
    given; a note says so when it is left out. With ``usable``, the allowed folders of a
    service, the mesh and every file that it includes must stand in these folders instead.
    """
    config_file = run_folder / "config.yaml"
    if not config_file.is_file():
        raise ResultsError("the folder has no config.yaml, so it is not a run folder")
    config = load_yaml(config_file.read_text(encoding="utf-8"))
    output = (run_folder / str((config.get("output") or {}).get("directory", "results"))).resolve()
    if not output.is_relative_to(run_folder.resolve()):
        raise ResultsError("the output directory of this run lies outside its folder")
    snapshots = _snapshots(output)
    if not snapshots:
        if any(output.glob("rank*/manifest.json")):
            raise ResultsError(
                "the run was split over several processes and wrote its fields per process. "
                "This summary reads one process only; tifem-to-vtu reads each of them"
            )
        raise ResultsError("the run has written no output step")
    status = _status(run_folder)
    used = spread(snapshots, MAX_STEPS)
    with reading(output / "manifest.json"):  # the mesh files have the sizes that it states
        mesh = _mesh(output)
    last = used[-1]
    extremes = _extremes(last, mesh)
    named = _named_mesh(run_folder, config)
    if usable:
        within_reach = _is_usable(named, usable)
    else:
        within_reach = mesh_root is None or named.is_relative_to(mesh_root.resolve())
    source = _mesh_file(named) if within_reach else None
    sets = _node_set_rows(config, last, source)
    tables = [
        _displacement_table(used, mesh),
        _average_table(used, mesh),
        _element_set_table(last, mesh, source),
    ]
    if sets:
        tables.append(
            table(
                f"Average displacement of the node sets at step {last.step}",
                ("node set", "nodes", "ux", "uy", "uz"),
                sets,
            )
        )
    if extremes:
        tables.append(
            table(
                f"Lowest and highest value at step {last.step}",
                ("field", "lowest", "highest", "highest at"),
                extremes,
            )
        )
    shown = tuple(item for item in tables if item is not None)
    # Every cell that has no value is empty text, so ``None`` stands for a number that is none.
    finite = not any(cell is None for item in shown for row in item.rows for cell in row)
    completed = bool(status and status.get("completed"))
    converged = completed and not (status or {}).get("unconverged_steps")
    notes = _notes(status, len(used), len(snapshots), finite)
    if not within_reach:
        place = (
            f"The mesh {named}, or a file that it includes, lies outside the allowed folders"
            if usable
            else f"The mesh {named} lies outside {mesh_root}, where this summary may read"
        )
        text = f"{place}, so it has no averages of node sets or element sets."
        notes.append(note("tifem", "mesh_not_read", Severity.INFO, text))
    facts = [
        ResourceFact(label="Case", value=str(config.get("name", ""))),
        ResourceFact(label="Steps written", value=len(snapshots)),
        ResourceFact(label="Last time", value=last.time),
        ResourceFact(label="Finished", value=completed),
        ResourceFact(label="Converged", value=converged),
        ResourceFact(
            label="Units", value="those of the case, after the mesh scale factor; none are written"
        ),
    ]
    if mesh is not None:
        facts[1:1] = [
            ResourceFact(label="Nodes", value=len(mesh.points)),
            ResourceFact(label="Elements", value=len(mesh.volumes)),
            ResourceFact(label="Volume", value=number(mesh.volumes.sum())),
        ]
    return RunSummary(
        facts=tuple(facts),
        tables=shown,
        diagnostics=tuple(notes),
        output={
            "steps": [item.step for item in used],
            "finished": completed,
            "converged": converged,
        },
    )


__all__ = ["STATUS_FILE", "ResultsError", "RunSummary", "summarize_run", "von_mises"]
