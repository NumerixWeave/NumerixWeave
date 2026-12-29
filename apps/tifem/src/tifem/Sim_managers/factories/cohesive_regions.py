"""Resolve ``mesh.cohesive_regions`` into per-element law parameters and start damage.

The regions of one cohesive interface select rows of the ``CohesiveInterface`` element and
give each selected row either other law parameters (``scale`` / ``law``) or a start damage
(``initial_damage``). This module turns them into the two things the element consumes: an
``(n_elements, len(law.POINT_PARAMS))`` parameter table for ``law.update_at`` and a list of
``(rows, damage)`` seeds for ``CohesiveInterface.seed_damage``, the call that also seeds
``mesh.precrack_block``. The law itself stays in ticonstit; nothing here evaluates it.

Membership rules:

- ``element_set``: a face set of the mesh (``mesh.surfaces``); a row is in it when its lower
  or its upper face, as a set of nodes, is a face of the set.
- ``node_set``: a node set of the mesh (``mesh.point_sets``); a row is in it when every node
  of its lower face, or every node of its upper face, is in the set.
- ``box`` / ``sphere``: a row is in it when its centroid, the mean of the reference
  coordinates of all its nodes, is inside or on the boundary.

Overlaps: two regions that set parameters may not share a row, nor may two that set a start
damage, so no order rule is needed; a parameter region and a damage region set different
things and may overlap. A damage region may not select pre-cracked rows (they start failed).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

PARAMETER_EFFECTS = ("scale", "law")


@dataclass
class ResolvedRegions:
    """What the cohesive element needs from the regions of its interface.

    ``point_params`` is None when no region sets parameters; the element then runs with the
    law's own parameters, as without regions. ``damage_seeds`` holds ``(rows, damage)`` pairs.
    ``rows_by_region`` maps each region name to its selected rows (for logs and tests);
    ``param_rows_by_region`` does the same for the regions that set parameters only, so a
    check on the parameter table can name the region of an offending row.
    """

    point_params: np.ndarray | None
    damage_seeds: list[tuple[np.ndarray, float]] = field(default_factory=list)
    rows_by_region: dict[str, np.ndarray] = field(default_factory=dict)
    param_rows_by_region: dict[str, np.ndarray] = field(default_factory=dict)


def _label(index: int, region: Any, key: str | None = None) -> str:
    base = f"mesh.cohesive_regions[{index}] ({region.name!r})"
    return f"{base}.{key}" if key else base


def element_centroids(connectivity: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """Reference centroid of each row: the mean of all its (lower and upper) nodes."""
    return np.asarray(coords, dtype=np.float64)[np.asarray(connectivity)].mean(axis=1)


def select_rows(
    index: int,
    region: Any,
    *,
    connectivity: np.ndarray,
    coords: np.ndarray,
    surfaces: dict[str, np.ndarray],
    point_sets: dict[str, np.ndarray],
    mixed_surfaces: dict[str, dict[str, np.ndarray]] | None = None,
) -> np.ndarray:
    """Sorted row indices of the interface element that ``region`` selects.

    Raises ``ValueError`` naming the region and the selector key for a set the mesh does not
    have, for a face set of more than one face type (``mixed_surfaces``, which ``surfaces``
    does not hold) and for an empty selection.
    """
    connectivity = np.asarray(connectivity, dtype=np.int64)
    nface = connectivity.shape[1] // 2
    lower, upper = connectivity[:, :nface], connectivity[:, nface:]
    key = region.selector
    if key == "element_set":
        name = region.element_set
        mixed = {str(k).casefold(): k for k in (mixed_surfaces or {})}
        if str(name).casefold() in mixed:
            found = mixed[str(name).casefold()]
            counts = ", ".join(
                f"{len(faces)} {et}" for et, faces in sorted(mixed_surfaces[found].items())
            )
            raise ValueError(
                f"{_label(index, region, key)}: the face set {found!r} of the mesh holds faces "
                f"of more than one type ({counts}); an interface region takes faces of one type"
            )
        faces = _lookup(surfaces, name, index, region, key, kind="face set")
        faces = np.asarray(faces, dtype=np.int64)
        wanted = {tuple(row) for row in np.sort(faces, axis=1)}
        lower_keys = [tuple(row) for row in np.sort(lower, axis=1)]
        upper_keys = [tuple(row) for row in np.sort(upper, axis=1)]
        mask = np.array(
            [lo in wanted or up in wanted for lo, up in zip(lower_keys, upper_keys, strict=True)],
            dtype=bool,
        )
    elif key == "node_set":
        nodes = _lookup(point_sets, region.node_set, index, region, key, kind="node set")
        inside = np.zeros(int(max(connectivity.max(), np.max(nodes, initial=0))) + 1, dtype=bool)
        inside[np.asarray(nodes, dtype=np.int64)] = True
        mask = inside[lower].all(axis=1) | inside[upper].all(axis=1)
    else:
        centroids = element_centroids(connectivity, coords)
        if key == "box":
            low = np.asarray(region.box.min, dtype=np.float64)
            high = np.asarray(region.box.max, dtype=np.float64)
            mask = ((centroids >= low) & (centroids <= high)).all(axis=1)
        else:
            centre = np.asarray(region.sphere.center, dtype=np.float64)
            distance = np.linalg.norm(centroids - centre, axis=1)
            mask = distance <= float(region.sphere.radius)
    rows = np.flatnonzero(mask)
    if rows.size == 0:
        raise ValueError(
            f"{_label(index, region, key)} selects no element of the cohesive interface "
            f"({connectivity.shape[0]} elements); an empty region is an error. "
            + (
                "Box and sphere test the element centroid in reference coordinates (mesh "
                "units after mesh.scale_factor)."
                if key in ("box", "sphere")
                else f"Check that the set lies on the interface faces of the {key}."
            )
        )
    return rows


def _lookup(table, name, index, region, key, *, kind):
    table = table or {}
    if name in table:
        return table[name]
    folded = {str(k).casefold(): k for k in table}
    if str(name).casefold() in folded:
        return table[folded[str(name).casefold()]]
    raise ValueError(
        f"{_label(index, region, key)}: the mesh has no {kind} {name!r} "
        f"(it has {sorted(map(str, table))!r})."
    )


def region_point_params(index: int, region: Any, law: Any) -> np.ndarray:
    """The point vector (``law.POINT_PARAMS`` order) a parameter region gives its rows."""
    base = law.host_params
    if region.effect == "scale":
        factors = region.scale.factors()
        changes = {name: base[name] * f for name, f in factors.items()}
        key = "scale"
    else:
        card = region.law
        key = "law"
        if card.law != law.law_kind:
            raise ValueError(
                f"{_label(index, region, 'law.law')}={card.law!r}: the interface law is "
                f"{law.law_kind!r}; a replacement card keeps the law family."
            )
        if float(card.eta_visc) != base["eta_visc"]:
            raise ValueError(
                f"{_label(index, region, 'law.eta_visc')}={card.eta_visc!r}: the interface law "
                f"has eta_visc={base['eta_visc']!r}; a replacement card keeps the viscosity."
            )
        changes = {name: float(getattr(card, name)) for name in law.POINT_PARAMS}
    try:
        return law.point_params(**changes)
    except ValueError as error:
        raise ValueError(f"{_label(index, region, key)}: {error}") from error


def resolve_regions(
    regions: list[Any] | None,
    *,
    law: Any,
    connectivity: np.ndarray,
    coords: np.ndarray,
    surfaces: dict[str, np.ndarray],
    point_sets: dict[str, np.ndarray],
    precracked_rows: np.ndarray,
    mixed_surfaces: dict[str, dict[str, np.ndarray]] | None = None,
) -> ResolvedRegions:
    """Selections, overlap checks, the parameter table and the damage seeds of ``regions``."""
    if not regions:
        return ResolvedRegions(point_params=None)
    connectivity = np.asarray(connectivity, dtype=np.int64)
    n_elem = connectivity.shape[0]
    precracked = np.zeros(n_elem, dtype=bool)
    precracked[np.asarray(precracked_rows, dtype=np.int64)] = True

    rows_by_region: dict[str, np.ndarray] = {}
    param_rows: dict[str, np.ndarray] = {}
    owner_params = np.full(n_elem, -1, dtype=np.int64)
    owner_damage = np.full(n_elem, -1, dtype=np.int64)
    table = None
    seeds: list[tuple[np.ndarray, float]] = []
    for index, region in enumerate(regions):
        rows = select_rows(
            index,
            region,
            connectivity=connectivity,
            coords=coords,
            surfaces=surfaces,
            point_sets=point_sets,
            mixed_surfaces=mixed_surfaces,
        )
        rows_by_region[region.name] = rows
        if region.effect in PARAMETER_EFFECTS:
            owner = owner_params
            what = "set law parameters"
        else:
            owner = owner_damage
            what = "set a start damage"
            hit = rows[precracked[rows]]
            if hit.size:
                raise ValueError(
                    f"{_label(index, region, 'initial_damage')}: {hit.size} selected element(s) "
                    "belong to mesh.precrack_block and start failed already; select intact "
                    "faces only."
                )
        clash = rows[owner[rows] >= 0]
        if clash.size:
            other = regions[int(owner[clash[0]])]
            raise ValueError(
                f"{_label(index, region)} and {_label(int(owner[clash[0]]), other)} both "
                f"{what} and share {clash.size} element(s); regions of one kind may not "
                "overlap. Split them, or make one a scale of the other's values."
            )
        owner[rows] = index
        if region.effect in PARAMETER_EFFECTS:
            if table is None:
                table = np.tile(law.point_params(), (n_elem, 1))
            table[rows] = region_point_params(index, region, law)
            param_rows[region.name] = rows
        else:
            seeds.append((rows, float(region.initial_damage)))
        logger.info(
            "Cohesive region %r (%s by %s): %d of %d interface elements.",
            region.name,
            region.effect,
            region.selector,
            rows.size,
            n_elem,
        )
    return ResolvedRegions(
        point_params=table,
        damage_seeds=seeds,
        rows_by_region=rows_by_region,
        param_rows_by_region=param_rows,
    )
