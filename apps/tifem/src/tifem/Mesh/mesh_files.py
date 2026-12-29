"""Mesh files read by suffix: :func:`read_mesh_file`. Nothing here imports Taichi."""

from __future__ import annotations

import re
from pathlib import Path

# Set names that carry a region number, besides a plain integer.
_REGION_NAMES = [
    re.compile(r"^gmsh:physical:(\d+)$", re.IGNORECASE),
    re.compile(r"^region[_\s](\d+)", re.IGNORECASE),
    re.compile(r"^physical[_\s](\d+)", re.IGNORECASE),
    re.compile(r"^(?:surface|volume)[_\s](\d+)", re.IGNORECASE),
]


def region_number(set_name: str) -> int | None:
    """The region number a cell-set name carries, or None.

    A plain integer (as Python's ``int`` reads it), ``gmsh:physical:<N>``, ``region_<N>``,
    ``Physical_<N>``, ``Surface_<N>[_*]`` or ``Volume_<N>[_*]``.
    """
    try:
        return int(set_name)
    except ValueError:
        pass
    for pattern in _REGION_NAMES:
        found = pattern.match(set_name)
        if found:
            return int(found.group(1))
    return None


def read_mesh_file(path):
    """Read the mesh file ``path`` as a ``meshio.Mesh``.

    Abaqus ``.inp`` files are read by :func:`tifem.Mesh.abaqus.read_abaqus`, which refuses by
    file and line what it cannot read; meshio 5.3 drops members of sets and elements without
    an error on some valid ``.inp`` files. Every other format is read by meshio.
    """
    if Path(path).suffix.lower() == ".inp":
        from tifem.Mesh.abaqus import read_abaqus

        return read_abaqus(path)
    import meshio

    return meshio.read(str(path))
