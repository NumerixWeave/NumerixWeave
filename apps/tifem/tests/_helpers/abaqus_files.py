"""Comparison of two meshes read from an Abaqus file, for the tests of ``tifem.Mesh.abaqus``."""

from __future__ import annotations

import numpy as np


def mesh_differences(read, expected) -> list[str]:
    """What differs between two ``meshio.Mesh``: points, cell blocks and their order, cell set
    names, their order and members per block, node set names, their order and members.
    Empty when they agree.

    meshio's reader gives a set defined before the last ``*ELEMENT`` keyword no entry for the
    blocks after it; a block without an entry counts as a block without members.
    """
    found = []
    if read.points.shape != expected.points.shape or not np.array_equal(
        read.points, expected.points
    ):
        found.append(f"points {read.points.shape} != {expected.points.shape}")
    types = [c.type for c in read.cells], [c.type for c in expected.cells]
    if types[0] != types[1]:
        found.append(f"cell blocks {types[0]} != {types[1]}")
    for k, (a, b) in enumerate(zip(read.cells, expected.cells, strict=False)):
        if a.data.shape != b.data.shape or not np.array_equal(a.data, b.data):
            found.append(f"cells of block {k} ({a.type})")
    if list(read.cell_sets) != list(expected.cell_sets):
        found.append(f"cell set names {list(read.cell_sets)} != {list(expected.cell_sets)}")
    for name in read.cell_sets.keys() & expected.cell_sets.keys():
        a, b = (_padded(s[name], len(read.cells)) for s in (read.cell_sets, expected.cell_sets))
        if len(a) != len(b) or any(not np.array_equal(x, y) for x, y in zip(a, b, strict=True)):
            found.append(f"cell set {name!r}")
    if list(read.point_sets) != list(expected.point_sets):
        found.append(f"node set names {list(read.point_sets)} != {list(expected.point_sets)}")
    for name in read.point_sets.keys() & expected.point_sets.keys():
        if not np.array_equal(np.asarray(read.point_sets[name]), expected.point_sets[name]):
            found.append(f"node set {name!r}")
    return found


def _padded(members, blocks):
    members = [np.asarray(m) for m in members]
    return members + [np.zeros(0, dtype=np.int64)] * (blocks - len(members))
