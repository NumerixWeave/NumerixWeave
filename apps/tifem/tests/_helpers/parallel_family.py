"""Small meshes of every element family for the centroid-slab tests.

The cells are those of ``parallel_explicit.mesh``: two bricks of unequal width cut at
``x = 1`` (two ranks), or three bricks meeting along the edge ``x = 0.5, y = 1`` (three ranks,
the edge nodes held by all three). Each brick is one HEX8 or HEX20 element, or six TET4 or
TET10 elements of its Kuhn subdivision (every tetrahedron of a brick shares its main
diagonal, so neighbouring bricks meet on matching triangles). Shared nodes, mid-side nodes on
the cut included, are found by coordinate, so every node is listed once.
"""

from __future__ import annotations

import itertools

import numpy as np

FAMILIES = ("hex8", "hex20", "tet4", "tet10")
CELL_TYPES = {"hex8": "hexahedron", "hex20": "hexahedron20", "tet4": "tetra", "tet10": "tetra10"}

_CORNERS = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))
_HEX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7),
)  # fmt: skip
_TET_EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))


def bricks(size: int):
    """``(xs, ys, cells)``: grid lines and the ``(i, j)`` cell of each brick (one layer in z)."""
    if size == 2:
        return (0.0, 1.0, 3.0), (0.0, 1.0), ((0, 0), (1, 0))
    if size == 3:
        return (0.0, 0.5, 3.0), (0.0, 1.0, 2.0), ((0, 0), (1, 0), (0, 1))
    raise ValueError(f"no family mesh for {size} ranks")


def family_mesh(family: str, size: int):
    """``(points, connectivity, loaded)`` of ``family`` cut for ``size`` ranks.

    ``loaded`` is the node at ``(xs[1], 1, 0)``: on the cut for two ranks, on the edge every
    rank holds for three.
    """
    xs, ys, cells = bricks(size)
    zs = (0.0, 1.0)
    index: dict[tuple[float, float, float], int] = {}
    points: list[tuple[float, float, float]] = []

    def node(xyz) -> int:
        key = tuple(float(v) for v in xyz)
        if key not in index:
            index[key] = len(points)
            points.append(key)
        return index[key]

    def midpoint(a, b):
        return tuple((np.asarray(a) + np.asarray(b)) / 2.0)

    rows = []
    for i, j in cells:
        corner = [np.array((xs[i + a], ys[j + b], zs[c])) for a, b, c in _CORNERS]
        if family in ("hex8", "hex20"):
            row = [node(p) for p in corner]
            if family == "hex20":
                row += [node(midpoint(corner[a], corner[b])) for a, b in _HEX_EDGES]
            rows.append(row)
            continue
        for order in itertools.permutations(range(3)):
            step = np.zeros(3, dtype=int)
            path = [tuple(step)]
            for axis in order:
                step[axis] = 1
                path.append(tuple(step))
            tet = [corner[_CORNERS.index(p)] for p in path]
            if np.linalg.det(np.array([tet[1] - tet[0], tet[2] - tet[0], tet[3] - tet[0]])) < 0:
                tet[1], tet[2] = tet[2], tet[1]
            row = [node(p) for p in tet]
            if family == "tet10":
                row += [node(midpoint(tet[a], tet[b])) for a, b in _TET_EDGES]
            rows.append(row)
    loaded = index[(xs[1], 1.0, 0.0)]
    return np.array(points), np.array(rows, dtype=np.int64), loaded


LARGE = "large"
"""The size of the distorted three-rank mesh of :func:`distorted_mesh`."""
LARGE_STEPS = 14
LARGE_VISCOSITY = 1.0e-6
"""Damage viscosity of the large spall deck: small enough that the damage reaction limit
splits a sweep on HEX8 and TET10."""


def distorted_mesh(family: str):
    """``(points, connectivity, loaded, held)``: the three-brick L of ``bricks(3)``, each
    brick split in z into two layers of unequal height, then distorted.

    Corners are mapped by ``x' = x (1 + 0.4 y)`` (the brick at ``y > 1`` lies further along
    x, so the bricks fall into three slabs) and by a split height of 0.45 on the first
    column rising to 0.85 at ``x = 3`` (the last slab's upper elements are the thinnest of
    the mesh). Mid-side nodes are the midpoints of their mapped corners, so every edge stays
    straight. The common edge ``x = 0.5, y = 1`` is held by all three slabs; ``loaded`` is
    the mid-side node of its lower segment on the quadratic families and its middle corner on
    the linear ones. ``held`` lists the nodes at ``x = 0``.
    """
    xs, ys, cells = bricks(3)
    levels = (0.0, 1.0, 2.0)
    index: dict[tuple[float, float, float], int] = {}
    ends: list[tuple[int, int] | None] = []
    keys: list[tuple[float, float, float]] = []

    def node(key, between=None) -> int:
        key = tuple(float(v) for v in key)
        if key not in index:
            index[key] = len(keys)
            keys.append(key)
            ends.append(between)
        return index[key]

    def mid(a: int, b: int) -> int:
        return node((np.asarray(keys[a]) + np.asarray(keys[b])) / 2.0, (a, b))

    rows = []
    for i, j in cells:
        for k in range(2):
            corner = [node((xs[i + a], ys[j + b], levels[k + c])) for a, b, c in _CORNERS]
            if family in ("hex8", "hex20"):
                row = list(corner)
                if family == "hex20":
                    row += [mid(corner[a], corner[b]) for a, b in _HEX_EDGES]
                rows.append(row)
                continue
            for order in itertools.permutations(range(3)):
                step = np.zeros(3, dtype=int)
                path = [tuple(step)]
                for axis in order:
                    step[axis] = 1
                    path.append(tuple(step))
                tet = [corner[_CORNERS.index(p)] for p in path]
                rows.append(tet)

    def mapped(key):
        x, y, level = key
        split = 0.45 + 0.4 * max(x - 0.5, 0.0) / 2.5
        z = level * split if level <= 1.0 else split + (level - 1.0) * (1.0 - split)
        return (x * (1.0 + 0.4 * y), y, z)

    points = np.zeros((len(keys), 3))
    for n, key in enumerate(keys):
        if ends[n] is None:
            points[n] = mapped(key)
    for n, pair in enumerate(ends):
        if pair is not None:
            points[n] = (points[pair[0]] + points[pair[1]]) / 2.0
    if family in ("tet4", "tet10"):
        oriented = []
        for tet in rows:
            p = points[tet]
            if np.linalg.det(np.array([p[1] - p[0], p[2] - p[0], p[3] - p[0]])) < 0:
                tet[1], tet[2] = tet[2], tet[1]
            if family == "tet10":
                tet = tet + [mid(tet[a], tet[b]) for a, b in _TET_EDGES]
            oriented.append(tet)
        rows = oriented
        grown = np.zeros((len(keys), 3))
        grown[: len(points)] = points
        for n, pair in enumerate(ends):
            if pair is not None and n >= len(points):
                grown[n] = (grown[pair[0]] + grown[pair[1]]) / 2.0
        points = grown
    if family in ("hex20", "tet10"):
        loaded = index[(0.5, 1.0, 0.5)]
    else:
        loaded = index[(0.5, 1.0, 1.0)]
    held = np.array([n for n, key in enumerate(keys) if key[0] == 0.0], dtype=np.int64)
    return points, np.array(rows, dtype=np.int64), loaded, held


def shortest_edge(points, connectivity, family: str):
    """The shortest corner-to-corner edge of each element."""
    corners = connectivity[:, : 8 if family in ("hex8", "hex20") else 4]
    edges = _HEX_EDGES if family in ("hex8", "hex20") else _TET_EDGES
    return np.min(
        [np.linalg.norm(points[corners[:, a]] - points[corners[:, b]], axis=1) for a, b in edges],
        axis=0,
    )


def write_mesh(
    path, family: str, points, connectivity, loaded: int, held=None, owners=None, **node_sets
) -> None:
    """Write the mesh as an Abaqus file with node sets ``held`` (``x = 0``), ``loaded`` and
    ``node_sets``.

    Every element is in element set ``0``, or element ``e`` in set ``owners[e]``.
    """
    import meshio

    if held is None:
        held = np.flatnonzero(points[:, 0] == 0.0)
    owners = np.zeros(len(connectivity), dtype=np.int64) if owners is None else np.asarray(owners)
    mesh = meshio.Mesh(
        points,
        [(CELL_TYPES[family], connectivity)],
        cell_sets={str(i): [np.flatnonzero(owners == i)] for i in np.unique(owners)},
        point_sets={"held": held, "loaded": np.array([loaded], dtype=np.int64), **node_sets},
    )
    meshio.write(str(path), mesh, file_format="abaqus")


def family_config(
    directory,
    family: str,
    size: int,
    damage: bool,
    distributed: bool,
    decomposition: str = "centroid_slab",
):
    """The cut-test deck of ``parallel_explicit.config`` on the ``family`` mesh: ``held``
    (``x = 0``) fixed, a body force on the ``loaded`` node, written to ``directory``."""
    from _helpers.parallel_explicit import LOAD, config, mesh
    from tifem.Sim_managers.config.schema import SimConfig

    held = None
    if size == LARGE:
        points, conn, loaded, held = distorted_mesh(family)
    else:
        points, conn, loaded = family_mesh(family, size)
    path = directory / f"{family}.inp"
    if not distributed:
        write_mesh(path, family, points, conn, loaded, held)
    raw = config(directory, *mesh(2), damage, True).model_dump(mode="json", exclude_unset=True)
    raw["mesh"].update(file=str(path), element_type=family)
    raw["boundary_conditions"] = {
        "dirichlet": [
            {"field": "displacement", "region": "held", "components": ["x", "y", "z"], "value": 0.0}
        ],
        "loads": [{"type": "body_force", "region": "loaded", "value": LOAD.tolist()}],
    }
    if size == LARGE:
        # Automatic dt from the CFL limit (and the damage reaction limit), refreshed on the
        # deformed mesh after ten steps.
        raw["solver"]["time"] = {"total": 1.0, "dt": "auto", "cfl_factor": 0.8}
        raw["solver"]["time"]["n_steps"] = LARGE_STEPS
        if damage:
            # A slow viscous regularisation makes the damage reaction limit split the sweep.
            raw["physics"]["damage"]["pf_viscosity"] = LARGE_VISCOSITY
    raw["output"]["directory"] = str(directory / ("out" if distributed else "serial"))
    if distributed:
        raw["parallel"]["decomposition"] = decomposition
    else:
        raw.pop("parallel")
        raw["allow_experimental"] = False
    return SimConfig(**raw), loaded


def family_program(ctx, directory, family, size, damage, broken=False, decomposition=None):
    """Run the family deck serially (one rank) or distributed and return its history.

    ``broken`` sums the shared rows into their owners without publishing the sums, so the
    ghosts keep their partial values: a run that must miss the serial one by far. A
    ``decomposition`` is used on any number of ranks, one included; without one a single rank
    runs the serial route and several ranks run centroid slabs.
    """
    from unittest.mock import patch

    from _helpers.parallel_explicit import _initial_displacement
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    distributed = ctx.size > 1 or decomposition is not None
    cfg, loaded = family_config(
        directory, family, size, damage, distributed, decomposition or "centroid_slab"
    )
    manager = UnifiedSimManager(config=cfg, context=ctx if distributed else None)
    strategy = manager.strategy
    sim = manager.components.fe_operators["mechanical"].sim
    points = manager.parallel_run.local.points if distributed else sim.position.to_numpy()
    u = _initial_displacement(points)
    sim.Displacement.from_numpy(u)
    sim.Displacement0.from_numpy(u)
    if damage:
        velocity = np.zeros_like(u)
        velocity[:, 0] = 10.0 * sim.position.to_numpy()[:, 0]
        sim.Velocity.from_numpy(velocity)
        sim.Velocity0.from_numpy(velocity)
    if broken:
        run = manager.parallel_run

        def expect(storage):
            run.pending = run.field(storage).prepare_assembly(publish=False)

        def assemble(storage):
            field = run.field(storage)
            pending = run.pending
            if pending is None or pending.field is not field:
                pending = field.prepare_assembly(publish=False)
            run.pending = None
            field.assemble(publish=False, pending=pending)

        run.expect_assembly = expect
        run.assemble = assemble
    history = {}
    sweeps = []
    if damage:
        count_sweeps = strategy._damage_substeps

        def counted(field_tag):
            sweeps.append(count_sweeps(field_tag))
            return sweeps[-1]

        strategy._damage_substeps = counted
    advance = strategy._advance_execution_step
    names = ["Force", "Displacement", "Acceleration", "Velocity", "Stress", "Strain"]
    if damage:
        names.append("Phi")

    def observe(step):
        result = advance(step)
        history[f"{step + 1}/dt"] = np.array([result.dt])
        for name in names:
            history[f"{step + 1}/{name}"] = getattr(sim, name).to_numpy()
        return result

    with patch.object(strategy, "_advance_execution_step", side_effect=observe):
        manager.run()
    history["control/sweeps"] = np.array(sweeps, dtype=np.int64)
    controls = (strategy._dt_base, strategy._dt_floor, strategy._cfl_h0, strategy._step_count)
    if not distributed:
        return history, controls, loaded
    run = manager.parallel_run
    return (
        run.local.node_ids,
        run.local.element_ids,
        history,
        run.max_ghost_ulp,
        controls,
    )
