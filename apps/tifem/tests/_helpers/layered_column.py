"""1 x 1 x n HEX8 or HEX20 columns whose element layers belong to named material owners.

``write_column`` writes the Abaqus mesh: one unit element per entry of ``owners``, an element
set per owner and node sets ``z0`` .. ``zn`` on the layer planes. A HEX20 column also has the
sets ``zh0`` .. ``zh{n-1}`` of the midside nodes at height ``k + 0.5``. ``column_levels``
lists every node set with its height. ``column_manager`` wraps the mesh in a manager whose
cards, analysis, constraints and solver the caller chooses.
"""

from __future__ import annotations

import itertools
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml

from _helpers.tiny_hex8_mesh import hex8_box
from tifem.Sim_managers.unified_manager import UnifiedSimManager

# Reference coordinates of the HEX20 nodes in Abaqus C3D20 order: corners of the bottom and
# top face, midsides of the bottom and top face, then the vertical midsides.
_HEX20_REF = np.array(
    [
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
        [0, -1, -1], [1, 0, -1], [0, 1, -1], [-1, 0, -1],
        [0, -1, 1], [1, 0, 1], [0, 1, 1], [-1, 0, 1],
        [-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0],
    ],
    dtype=np.int64,
)  # fmt: skip


def column_levels(owners: tuple[int, ...], element: str = "hex8") -> list[tuple[str, float]]:
    """Node set name and height of every node plane of the column, bottom to top."""
    layers = len(owners)
    levels = [(f"z{level}", float(level)) for level in range(layers + 1)]
    if element == "hex20":
        levels += [(f"zh{level}", level + 0.5) for level in range(layers)]
    return sorted(levels, key=lambda item: item[1])


def _hex20_column(layers: int) -> tuple[np.ndarray, np.ndarray]:
    """Node coordinates and 0-based connectivity of the unit-section HEX20 column."""
    grid: dict[tuple[int, int, int], int] = {}
    xyz = []
    for k, j, i in itertools.product(range(2 * layers + 1), range(3), range(3)):
        if sum(v % 2 for v in (i, j, k)) > 1:
            continue
        grid[(i, j, k)] = len(xyz)
        xyz.append([i / 2, j / 2, k / 2])
    conn = [
        [grid[tuple(np.array([0, 0, 2 * layer]) + (ref + 1))] for ref in _HEX20_REF]
        for layer in range(layers)
    ]
    return np.array(xyz, dtype=np.float64), np.array(conn, dtype=np.int64)


def write_column(directory: Path, owners: tuple[int, ...], element: str = "hex8") -> Path:
    """Write the column mesh and return its path."""
    directory.mkdir(parents=True, exist_ok=True)
    layers = len(owners)
    if element == "hex20":
        xyz, conn = _hex20_column(layers)
        lines = ["*NODE"]
        lines.extend(f"{node}, {x}, {y}, {z}" for node, (x, y, z) in enumerate(xyz, 1))
        lines.append("*ELEMENT, TYPE=C3D20")
        for eid, nodes in enumerate(conn, 1):
            ids = [str(eid), *map(str, nodes + 1)]
            lines.extend((", ".join(ids[:11]) + ",", ", ".join(ids[11:])))
        for owner in dict.fromkeys(owners):
            members = (str(e) for e, actual in enumerate(owners, 1) if actual == owner)
            lines.extend((f"*ELSET, ELSET={owner}", ", ".join(members)))
        for name, height in column_levels(owners, element):
            ids = np.flatnonzero(xyz[:, 2] == height) + 1
            lines.extend((f"*NSET, NSET={name}", ", ".join(map(str, ids))))
        path = directory / "column.inp"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path
    mesh = hex8_box((1, 1, layers), (1.0, 1.0, float(layers)), {})
    lines = ["*NODE"]
    lines.extend(f"{node}, {x}, {y}, {z}" for node, (x, y, z) in enumerate(mesh.XYZnp, 1))
    lines.append("*ELEMENT, TYPE=C3D8")
    for eid, nodes in enumerate(mesh.get_connectivity_per_type()[0], 1):
        lines.append(", ".join(map(str, (eid, *(nodes + 1)))))
    for owner in dict.fromkeys(owners):
        members = (str(e) for e, actual in enumerate(owners, 1) if actual == owner)
        lines.extend((f"*ELSET, ELSET={owner}", ", ".join(members)))
    for level in range(layers + 1):
        ids = np.flatnonzero(mesh.XYZnp[:, 2] == level) + 1
        lines.extend((f"*NSET, NSET=z{level}", ", ".join(map(str, ids))))
    path = directory / "column.inp"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def column_manager(
    directory: Path,
    cards: dict[int, dict],
    owners: tuple[int, ...],
    *,
    analysis: str,
    formulation: str,
    dirichlet: list[dict],
    time: dict,
    mechanical: dict | None = None,
    mechanics: dict | None = None,
    allocation: str = "global",
    restart: dict | None = None,
    thermal: dict | None = None,
    solver: dict | None = None,
    permute: bool = False,
    damage: dict | None = None,
    loads: list[dict] | None = None,
    output_fields: tuple[str, ...] = (),
    element: str = "hex8",
    allow_experimental: bool = False,
    coupling_mode: str | None = None,
    scale: float | None = None,
) -> UnifiedSimManager:
    """Build the manager of a column whose owner ``k`` runs ``cards[k]``.

    Cards are listed in the order of ``cards``; their ``id`` and ``regions`` are the owner.
    ``thermal`` is the ``physics.thermal`` block and ``solver`` adds solver blocks (``thermal``,
    ``damage``) next to ``time`` and ``mechanical``.
    ``permute`` turns on the domain permutation and its Morton sort.
    ``damage`` is the ``physics.damage`` block, ``loads`` the boundary loads and
    ``output_fields`` the written fields. ``element`` is ``hex8`` (2x2x2 points) or ``hex20``
    (2x2x2 points for the stress, 27 for the mass). ``coupling_mode`` is
    ``physics.coupling_mode`` and ``scale`` is ``mesh.scale_factor``.
    """
    path = write_column(directory, owners, element)
    central = {"type": "explicit_central_diff"} if analysis == "explicit_dynamic" else {}
    raw = {
        "name": "layered_column",
        "mesh": {
            "file": str(path),
            "element_type": element,
            **({"integration": "full"} if element == "hex8" else {}),
            **({"scale_factor": scale} if scale is not None else {}),
        },
        "physics": {
            "mechanics": {
                "analysis_type": analysis,
                "formulation": formulation,
                **(mechanics or {}),
            },
            **({"damage": damage} if damage is not None else {}),
        },
        "materials": [
            {**deepcopy(card), "id": owner, "regions": [owner]} for owner, card in cards.items()
        ],
        "boundary_conditions": {"dirichlet": dirichlet, "loads": loads or []},
        "solver": {"time": time, "mechanical": {**central, **(mechanical or {})}, **(solver or {})},
        "optimization": {
            "field_allocation": allocation,
            "enable_permutation": permute,
            **({"enable_morton_sort": True} if permute else {}),
        },
        "output": {
            "directory": str(directory / "out"),
            "format": "npz",
            "fields": list(output_fields),
        },
    }
    if allow_experimental:
        raw["allow_experimental"] = True
    if restart is not None:
        raw["restart"] = restart
    if thermal is not None:
        raw["physics"]["thermal"] = thermal
    if coupling_mode is not None:
        raw["physics"]["coupling_mode"] = coupling_mode
    config_path = directory / "column.yaml"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return UnifiedSimManager(config_path=config_path)
