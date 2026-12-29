"""Project authoritative TiFEM mesh facts into provider-neutral resources."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from nw_capabilities.contracts import (
    Catalog,
    CatalogEntry,
    Diagnostic,
    DiagnosticSource,
    ResourceColumn,
    ResourceFact,
    ResourceHandle,
    ResourceInspection,
    ResourceKind,
    ResourceReference,
    ResourceTable,
    Severity,
)
from tifem.capabilities.support.mesh import MeshFacts

_CATALOG_PAGE_SIZE_HINT = 100
_TABLE_PREVIEW_ROWS = 100


class ResourceContainmentError(ValueError):
    """An authored resource path resolves outside the provider-owned root."""


@dataclass(frozen=True)
class MeshProjection:
    """Generic mesh inspection plus the resource-scoped catalogs it references."""

    inspection: ResourceInspection
    catalogs: tuple[Catalog, ...]


def contained_resource_path(authored: str, *, repository_root: str | Path) -> Path:
    """Resolve one authored path while containing symlinks and traversal."""
    root = Path(repository_root).expanduser().resolve(strict=False)
    if not authored or "\x00" in authored:
        raise ResourceContainmentError("resource path is empty or contains a NUL byte")
    path = Path(authored)
    if path.parts and path.parts[0].startswith("~"):
        raise ResourceContainmentError("unexpanded home-directory aliases are not permitted")
    resolved = (
        path.resolve(strict=False) if path.is_absolute() else (root / path).resolve(strict=False)
    )
    if not resolved.is_relative_to(root):
        raise ResourceContainmentError("resource path resolves outside the provider root")
    return resolved


def mesh_resource_id(path: str | Path, *, repository_root: str | Path) -> str:
    """Return an opaque id derived from a root-relative identity, never an absolute path."""
    root = Path(repository_root).expanduser().resolve(strict=False)
    resolved = Path(path).expanduser().resolve(strict=False)
    if not resolved.is_relative_to(root):
        raise ResourceContainmentError("resource path resolves outside the provider root")
    identity = resolved.relative_to(root).as_posix().encode("utf-8")
    return f"tifem-mesh-{hashlib.sha256(identity).hexdigest()[:24]}"


def _revision(resource_id: str, values: list[str | int]) -> str:
    encoded = json.dumps(
        {"resource_id": resource_id, "values": values},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def _catalog(
    *,
    resource_id: str,
    kind: str,
    title: str,
    values: list[str | int],
) -> Catalog:
    catalog_scope = hashlib.sha256(resource_id.encode("utf-8")).hexdigest()[:16]
    entries = tuple(CatalogEntry(value=value, label=str(value)) for value in values)
    return Catalog(
        id=f"tifem.mesh.{catalog_scope}.{kind}",
        title=title,
        description=f"Choices discovered from mesh resource {resource_id}.",
        revision=_revision(resource_id, values),
        entries=entries,
        resource_id=resource_id,
        searchable=True,
        total_entries=len(entries),
        page_size_hint=_CATALOG_PAGE_SIZE_HINT,
    )


def _media_type(path: Path) -> str:
    return {
        ".inp": "application/vnd.abaqus",
        ".msh": "application/vnd.gmsh",
        ".vtu": "model/vnd.vtu",
    }.get(path.suffix.lower(), "application/octet-stream")


def _size_facts(facts: MeshFacts) -> tuple[ResourceFact, ...]:
    if facts.bounds is None:
        return ()
    low, high = facts.bounds
    return (
        ResourceFact(label="Nodes", value=facts.nodes),
        *(
            ResourceFact(label=f"Extent in {axis}", value=f"{start:.6g} to {end:.6g}")
            for axis, start, end in zip("xyz", low, high, strict=True)
        ),
    )


def _node_set_table(facts: MeshFacts, names: list[str]) -> ResourceTable:
    """Every set with its size and place, so that a reader can tell which face it is."""
    known = {item.name: item for item in facts.node_set_facts}
    rows = []
    for name in names[:_TABLE_PREVIEW_ROWS]:
        item = known.get(name)
        ranges = ("",) * 3
        if item is not None and item.bounds is not None:
            ranges = tuple(
                f"{low:.6g}" if low == high else f"{low:.6g} to {high:.6g}"
                for low, high in zip(*item.bounds, strict=True)
            )
        rows.append((name, item.nodes if item is not None else 0, *ranges))
    return ResourceTable(
        title="Node sets",
        columns=(
            ResourceColumn(key="name", label="Node set"),
            ResourceColumn(key="nodes", label="Nodes"),
            *(ResourceColumn(key=axis, label=axis) for axis in "xyz"),
        ),
        rows=tuple(rows),
        total_rows=len(names),
        truncated=len(names) > _TABLE_PREVIEW_ROWS,
    )


def project_mesh_facts(facts: MeshFacts, *, resource_id: str) -> MeshProjection:
    """Map existing :class:`MeshFacts` without duplicating mesh interpretation."""
    volume_tags = sorted(set(facts.volume_tags))
    node_sets = sorted(set(facts.node_sets))
    catalogs = (
        _catalog(
            resource_id=resource_id,
            kind="node_sets",
            title="Mesh node sets",
            values=node_sets,
        ),
        _catalog(
            resource_id=resource_id,
            kind="volume_tags",
            title="Mesh volume tags",
            values=volume_tags,
        ),
    )
    resource = ResourceHandle(
        handle=f"resource:{resource_id}",
        kind=ResourceKind.MESH,
        label=facts.path.name,
        media_type=_media_type(facts.path),
    )
    diagnostics = tuple(
        Diagnostic(
            code="tifem.mesh.warning",
            severity=Severity.WARNING,
            message=warning,
            source=DiagnosticSource.PROVIDER,
            details={
                "provenance": "tifem.capabilities.support.mesh.probe",
                "resource_id": resource_id,
                "warning_index": index,
            },
        )
        for index, warning in enumerate(facts.warnings)
    )
    references = tuple(
        ResourceReference(
            title=catalog.title,
            handle=ResourceHandle(
                handle=f"catalog:{catalog.id}",
                kind="catalog",
                label=catalog.title,
                media_type="application/json",
            ),
            note=f"Revision {catalog.revision}",
        )
        for catalog in catalogs
    )
    inspection = ResourceInspection(
        resource=resource,
        facts=(
            ResourceFact(label="Element type", value=facts.element_type),
            *(
                ResourceFact(label=f"Elements, {name}", value=count)
                for name, count in sorted(facts.elements.items())
            ),
            *_size_facts(facts),
            ResourceFact(label="Volume tag count", value=len(volume_tags)),
            ResourceFact(label="Node set count", value=len(node_sets)),
        ),
        tables=(
            ResourceTable(
                title="Volume tags",
                columns=(ResourceColumn(key="value", label="Volume tag"),),
                rows=tuple((value,) for value in volume_tags[:_TABLE_PREVIEW_ROWS]),
                total_rows=len(volume_tags),
                truncated=len(volume_tags) > _TABLE_PREVIEW_ROWS,
            ),
            _node_set_table(facts, node_sets),
        ),
        references=references,
        diagnostics=diagnostics,
    )
    return MeshProjection(inspection=inspection, catalogs=catalogs)


__all__ = [
    "MeshProjection",
    "ResourceContainmentError",
    "contained_resource_path",
    "mesh_resource_id",
    "project_mesh_facts",
]
