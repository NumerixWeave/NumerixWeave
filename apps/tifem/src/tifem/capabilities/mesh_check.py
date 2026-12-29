"""Whether a case and its mesh fit together, and its output fields exist, before a run starts.

The run resolves boundary regions, material regions and the element type against the mesh after
it has loaded everything. This module asks the same functions beforehand, so that a misspelled
node set is a finding of the check and not the end of a run.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nw_capabilities.contracts import Diagnostic, DiagnosticSource, Severity
from nw_capabilities.input_files import included_files

if TYPE_CHECKING:
    from tifem.Sim_managers.config.schema import SimConfig

#: Reading a larger mesh takes too long for a check; the run still tests it.
MAX_CHECKED_BYTES = 200_000_000
#: The share of run preparation that the mesh may take. Many clients wait for 30 s only, so a
#: slow mesh is left to the run before they give up.
MAX_CHECK_SECONDS = 25.0
_SHOWN_NAMES = 30
#: The reading that ran out of time last.
_unfinished: threading.Thread | None = None


def _finding(
    code: str, message: str, pointer: str, severity: Severity = Severity.ERROR
) -> Diagnostic:
    return Diagnostic(
        code=f"tifem.mesh.{code}",
        severity=severity,
        message=message,
        source=DiagnosticSource.PROVIDER,
        pointer=pointer,
    )


def _named_regions(config: SimConfig) -> Iterator[tuple[str, str]]:
    """Every node set that the case names, with its field."""
    conditions = config.boundary_conditions
    for name in ("initial_velocity", "dirichlet", "loads"):
        for index, item in enumerate(getattr(conditions, name, None) or ()):
            yield f"/boundary_conditions/{name}/{index}/region", item.region
    contact = getattr(config, "contact", None)
    for index, roller in enumerate(getattr(contact, "rollers", None) or ()):
        yield f"/contact/rollers/{index}/region", roller.region


def _names(values: Any) -> str:
    names = [str(value) for value in sorted(values)]
    more = f" and {len(names) - _SHOWN_NAMES} more" if len(names) > _SHOWN_NAMES else ""
    return (", ".join(names[:_SHOWN_NAMES]) + more) if names else "none"


def _face_pressure_regions(config: SimConfig, mesh: Any) -> set[str]:
    """The pressure regions that are face sets of a table element mesh (the wedge's)."""
    from tifem.Sim_managers.factories.bc_factory import face_set, table_face_mesh

    if not table_face_mesh(mesh):
        return set()
    return {
        load.region
        for load in config.boundary_conditions.loads or ()
        if load.type == "pressure" and face_set(mesh, load.region) is not None
    }


def _region_findings(config: SimConfig, mesh: Any) -> Iterator[Diagnostic]:
    from tifem.Sim_managers.config.load_regions import WHOLE_BODY_REGIONS

    face_sets = _face_pressure_regions(config, mesh)
    # Only a pressure may name a face set; every other entry needs a node set of that name.
    pressures = {
        f"/boundary_conditions/loads/{index}/region"
        for index, load in enumerate(config.boundary_conditions.loads or ())
        if load.type == "pressure"
    }
    for pointer, region in _named_regions(config):
        if region in WHOLE_BODY_REGIONS:
            continue
        nodes = mesh.get_nodes_by_region(region)
        if nodes is None and region in face_sets and pointer in pressures:
            continue  # a pressure on a face set, checked by _pressure_findings
        if nodes is None:
            yield _finding(
                "region_unknown",
                f"The mesh has no node set {region!r}. It has: {_names(mesh.get_region_names())}.",
                pointer,
            )
        elif len(nodes) == 0:
            yield _finding(
                "region_empty",
                f"The node set {region!r} has no nodes, so this entry does nothing.",
                pointer,
                Severity.WARNING,
            )


def _load_findings(config: SimConfig, mesh: Any) -> Iterator[Diagnostic]:
    """The total of every load that is a force on each node, whatever its name suggests."""
    for index, load in enumerate(config.boundary_conditions.loads or ()):
        nodes = mesh.get_nodes_by_region(load.region)
        if load.type not in ("traction", "body_force") or nodes is None or not len(nodes):
            continue
        vector = load.value if isinstance(load.value, list) else [load.value]
        each = ", ".join(f"{value:.6g}" for value in vector)
        total = ", ".join(f"{value * len(nodes):.6g}" for value in vector)
        yield _finding(
            "force_per_node",
            f"This {load.type} is a force on every node of {load.region!r}, not a stress: "
            f"{len(nodes)} nodes with ({each}) make ({total}) in total. For a stress, divide the "
            "force on the face by the number of nodes.",
            f"/boundary_conditions/loads/{index}/value",
            Severity.WARNING,
        )


def _pressure_findings(config: SimConfig, mesh: Any) -> Iterator[Diagnostic]:
    """The faces of every pressure on a table element mesh, found as the run finds them: a
    face of no element or of two, and a node set whose faces are ambiguous, are findings."""
    from tifem.Sim_managers.factories.bc_factory import table_face_mesh, table_pressure_faces

    if not table_face_mesh(mesh):
        return
    for index, load in enumerate(config.boundary_conditions.loads or ()):
        if load.type != "pressure":
            continue
        nodes = mesh.get_nodes_by_region(load.region)
        if nodes is None and load.region not in _face_pressure_regions(config, mesh):
            continue  # reported as an unknown region
        if nodes is not None and len(nodes) == 0:
            continue  # reported as an empty region
        try:
            table_pressure_faces(load, mesh)
        except ValueError as exception:
            yield _finding(
                "pressure_faces", str(exception), f"/boundary_conditions/loads/{index}/region"
            )


def _support_findings(config: SimConfig) -> Iterator[Diagnostic]:
    """Directions in which nothing holds a quasi-static model."""
    mechanics = config.physics.mechanics
    contact = getattr(config, "contact", None)
    if (
        mechanics is None
        or not mechanics.enabled
        or mechanics.analysis_type != "quasi_static"
        or getattr(contact, "rollers", None)
    ):
        return
    held: set[str] = set()
    for item in config.boundary_conditions.dirichlet:
        if item.field in ("displacement", "velocity"):
            held.update(item.components or "xyz")
    free = [axis for axis in "xyz" if axis not in held]
    if free:
        yield _finding(
            "not_held",
            f"No boundary condition holds the model along {' or '.join(free)}. It can move there "
            "as a whole, and the solver may fail or leave an arbitrary shift.",
            "/boundary_conditions/dirichlet",
            Severity.WARNING,
        )


def _element_findings(config: SimConfig, mesh: Any) -> Iterator[Diagnostic]:
    from tifem.Sim_managers.factories.element_factory import MESH_ELEMENT_TYPES

    asked = config.mesh.element_type
    # the wedge has no built-in element, so the factory's names do not hold it
    names = {**MESH_ELEMENT_TYPES, "wedge": "wedge6"}
    held = {names.get(name, name) for name in mesh.el_type_names}
    if asked != "mesh" and held != {asked}:
        yield _finding(
            "element_type",
            f"The case names {asked} elements and the mesh has {_names(held)}.",
            "/mesh/element_type",
        )


def _material_findings(config: SimConfig, mesh: Any) -> Iterator[Diagnostic]:
    from tifem.Sim_managers.allocation.mat_phys_id_builder import (
        ConfigError,
        UnknownRegionError,
        build,
    )

    held = {
        region for name in mesh.el_type_names for region in mesh.El_dict[name].get("cell_sets", {})
    }
    try:
        build(config, mesh)
    except UnknownRegionError as exception:
        yield _finding("material_regions", str(exception), "/materials")
    except ConfigError as exception:
        yield _finding(
            "material_regions",
            f"{exception} The element sets of the mesh have the numbers: {_names(held)}.",
            "/materials",
        )


def output_findings(config: SimConfig) -> list[Diagnostic]:
    """A warning for every requested field that no analysis writes."""
    from tifem.Sim_managers.strategies._output_fields import KNOWN_OUTPUT_FIELDS

    if any(getattr(material, "Law", None) is not None for material in config.materials):
        return []  # a law names its own state
    return [
        _finding(
            "output_field_unknown",
            f"TiFEM has no output field {name!r}; it would be left out. The names are: "
            f"{', '.join(sorted(KNOWN_OUTPUT_FIELDS))}.",
            f"/output/fields/{index}",
            Severity.WARNING,
        )
        for index, name in enumerate(config.output.fields)
        if name not in KNOWN_OUTPUT_FIELDS
    ]


def _not_checked(reason: str) -> list[Diagnostic]:
    message = f"{reason}, so its regions were not compared with the case. The run does that."
    return [_finding("not_checked", message, "/mesh/file", Severity.WARNING)]


def _too_large(file: Path) -> bool:
    """Whether the mesh with the files that it includes is above the limit."""
    size = file.stat().st_size
    if size <= MAX_CHECKED_BYTES:
        size += sum(item.stat().st_size for _, item in included_files(file) if item.is_file())
    return size > MAX_CHECKED_BYTES


def mesh_findings(config: SimConfig) -> list[Diagnostic]:
    """What does not fit. ``config.mesh.file`` must be an absolute path to an existing file.

    A mesh that is too large, or takes too long to read, is reported as not checked and never
    as wrong. A reader cannot be interrupted, so it ends in its own time, and until then no
    second mesh is read beside it.
    """
    global _unfinished
    if _too_large(Path(config.mesh.file)):
        return _not_checked(f"The mesh is larger than {MAX_CHECKED_BYTES // 1_000_000} MB")
    if _unfinished is not None and _unfinished.is_alive():
        return _not_checked("Another mesh is still being read")
    found: list[list[Diagnostic]] = []
    reader = threading.Thread(target=lambda: found.append(_compared(config)), daemon=True)
    reader.start()
    reader.join(MAX_CHECK_SECONDS)
    if not found:
        _unfinished = reader
        return _not_checked(f"The mesh takes longer than {MAX_CHECK_SECONDS:g} s to read")
    return found[0]


def _compared(config: SimConfig) -> list[Diagnostic]:
    """Read the mesh and compare the case with it."""
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory

    logger = logging.getLogger("tifem")
    level = logger.level
    logger.setLevel(logging.ERROR)
    try:
        mesh = MeshFactory.create(config)
        return [
            *_element_findings(config, mesh),
            *_region_findings(config, mesh),
            *_material_findings(config, mesh),
            *_load_findings(config, mesh),
            *_pressure_findings(config, mesh),
            *_support_findings(config),
        ]
    # A reader fails in many ways, and each one ends the run.
    except (Exception, SystemExit) as exception:
        reason = " ".join(str(exception).split())[:300] or type(exception).__name__
        return [_finding("unusable", f"The mesh cannot be used: {reason}", "/mesh/file")]
    finally:
        logger.setLevel(level)


__all__ = ["MAX_CHECKED_BYTES", "MAX_CHECK_SECONDS", "mesh_findings", "output_findings"]
