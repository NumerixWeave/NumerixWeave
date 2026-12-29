"""A sheared block of every element family, its pieces as mesh files, and loads on its pieces.

:func:`block_mesh` maps the unit cube by one matrix, so each side of the block is a flat
parallelogram whose area and centre are known in closed form (:func:`side_area`,
:func:`side_centre`), whatever the elements are. :func:`load_program` runs under
``tidist.testing.run_ranks``, which needs it importable by name.
"""

import itertools
from pathlib import Path
from types import SimpleNamespace

import numpy as np

BLOCK_FAMILIES = ("hex8", "hex20", "tet4", "tet10", "wedge6")
CELLS = (5, 2, 2)
SHAPE = np.array([[2.0, 0.3, 0.1], [0.2, 1.4, -0.2], [0.1, 0.25, 1.1]])
"""Column ``k`` is the edge of the block along direction ``k`` of the cube."""
ORIGIN = np.array([0.1, -0.7, 0.3])
PRESSURE = 3.0
LOAD = np.array([2.0, -3.0, 5.0])
SIDES = {"side": 0, "top": 2}
"""The loaded sides: node set name and the cube direction whose far side it is."""

_ABAQUS_TYPES = {8: "C3D8", 20: "C3D20", 4: "C3D4", 10: "C3D10", 6: "C3D6"}


def _elements(family, brick):
    """The corner rows of the elements of ``family`` in one brick (VTK corner order)."""
    from _helpers.parallel_family import _CORNERS

    if family in ("hex8", "hex20"):
        return [list(brick)]
    if family == "wedge6":
        return [[brick[a] for a in row] for row in ((0, 1, 2, 4, 5, 6), (0, 2, 3, 4, 6, 7))]
    rows = []
    for order in itertools.permutations(range(3)):
        step = [0, 0, 0]
        path = [tuple(step)]
        for axis in order:
            step[axis] = 1
            path.append(tuple(step))
        if np.linalg.det(np.array(path[1:], dtype=float)) < 0:
            path[1], path[2] = path[2], path[1]
        rows.append([brick[_CORNERS.index(p)] for p in path])
    return rows


def block_mesh(family, cells=CELLS):
    """The block of ``cells`` bricks cut into ``family`` elements, as a ``GlobalMesh``.

    Node sets: ``side`` and ``top`` (:data:`SIDES`), ``loaded`` (the top in descending order)
    and ``all``. Element set 0 is the lower half along the first direction, 1 the rest.
    """
    from _helpers.parallel_family import _HEX_EDGES, _TET_EDGES
    from _helpers.parallel_programs import box_mesh
    from tifem.parallel.local_mesh import GlobalMesh

    grid, bricks = box_mesh(*cells)
    grid = [tuple(p) for p in grid]
    rows = [row for brick in bricks.tolist() for row in _elements(family, brick)]
    edges = {"hex20": _HEX_EDGES, "tet10": _TET_EDGES}.get(family, ())
    middle = {}
    for row in rows:
        corners = list(row)
        for a, b in edges:
            key = tuple(sorted((corners[a], corners[b])))
            if key not in middle:
                middle[key] = len(grid)
                grid.append(tuple((np.array(grid[key[0]]) + np.array(grid[key[1]])) / 2.0))
            row.append(middle[key])
    grid, conn = np.array(grid), np.array(rows, dtype=np.int64)
    first = grid[conn].mean(axis=1)[:, 0]
    top = np.flatnonzero(grid[:, 2] == cells[2])
    return GlobalMesh(
        points=(grid / cells) @ SHAPE.T + ORIGIN,
        connectivity=conn,
        element_sets={
            0: np.flatnonzero(first < cells[0] / 2),
            1: np.flatnonzero(first >= cells[0] / 2),
        },
        point_sets={
            "side": np.flatnonzero(grid[:, 0] == cells[0]),
            "top": top,
            "loaded": top[::-1].copy(),
            "all": np.arange(len(grid)),
        },
    )


def side_area(direction):
    """The outward area vector of the far side of the block along ``direction``."""
    return np.cross(SHAPE[:, (direction + 1) % 3], SHAPE[:, (direction + 2) % 3])


def side_centre(direction):
    """The centre of that side."""
    cube = np.full(3, 0.5)
    cube[direction] = 1.0
    return SHAPE @ cube + ORIGIN


def decompose(mesh, size, decomposition):
    """``mesh`` cut into ``size`` pieces by the named decomposition."""
    from tifem.parallel.decomposition import centroid_slab, recursive_bisection

    cut = {"centroid_slab": centroid_slab, "recursive_bisection": recursive_bisection}
    return cut[decomposition](
        mesh.points, mesh.connectivity, size, nodes_per_element=mesh.connectivity.shape[1]
    )


def write_piece(path, local):
    """Write a piece as an Abaqus file: 17-digit coordinates, quoted set names, every set as
    listed (``UNSORTED``), empty sets left out. Reading it gives the mesh to compare with."""
    lines = ["*NODE"]
    lines += [f"{i}, {x!r}, {y!r}, {z!r}" for i, (x, y, z) in enumerate(local.points.tolist(), 1)]
    lines.append(f"*ELEMENT, TYPE={_ABAQUS_TYPES[local.connectivity.shape[1]]}")
    for e, row in enumerate(local.connectivity.tolist(), 1):
        lines.append(", ".join(str(v) for v in (e, *(node + 1 for node in row))))
    for keyword, sets in (("ELSET", local.element_sets), ("NSET", local.point_sets)):
        for name, rows in sets.items():
            if len(rows):
                lines.append(f'*{keyword}, {keyword}="{name}", UNSORTED')
                lines += [str(row + 1) for row in rows.tolist()]
    Path(path).write_text("\n".join(lines) + "\n")
    return Path(path)


def assert_same_mesh(built, read):
    """Two ``MeshClass_base`` objects hold the same arrays, to the bit and in the same order."""
    assert built.el_type_names == read.el_type_names
    assert (built.NELM, built.Nnodes) == (read.NELM, read.Nnodes)
    for name in read.el_type_names:
        one, two = dict(built.El_dict[name]), dict(read.El_dict[name])
        assert one["connectivity"].dtype == two["connectivity"].dtype
        np.testing.assert_array_equal(one.pop("connectivity"), two.pop("connectivity"))
        _assert_same_sets(one.pop("cell_sets"), two.pop("cell_sets"))
        assert one == two
    np.testing.assert_array_equal(built.get_etype_id_array(), read.get_etype_id_array())
    np.testing.assert_array_equal(built.XYZnp, read.XYZnp)
    _assert_same_sets(built.point_sets, read.point_sets)
    assert built.surfaces == read.surfaces == {}
    assert built.mixed_surfaces == read.mixed_surfaces == {}


def _assert_same_sets(one, two):
    assert list(one) == list(two)
    for name, rows in two.items():
        assert one[name].dtype == rows.dtype, name
        np.testing.assert_array_equal(one[name], rows, err_msg=str(name))


def face_shares(points, faces):
    """``int N_a n dA`` of each node ``a`` of faces of one type, ``(faces, nodes, 3)``."""
    from tifem.Ref_elements.face_elements import FaceQuad4, FaceQuad8, FaceTri3, FaceTri6

    element = {3: FaceTri3, 4: FaceQuad4, 6: FaceTri6, 8: FaceQuad8}[faces.shape[1]]()
    x = points[faces]
    shares = np.zeros_like(x)
    for (xi, eta), weight in zip(element.GP_coords, element.GP_weights, strict=True):
        tangents = np.einsum("fac,ak->fkc", x, element.get_dN(xi, eta))
        normal = np.cross(tangents[:, 0], tangents[:, 1])
        shares += weight * element.ShapeFunction(xi, eta)[None, :, None] * normal[:, None, :]
    return shares


def pressure_load(points, faces, *, kernels):
    """The nodal forces of :data:`PRESSURE` on ``faces`` (``{type: rows}``).

    With ``kernels`` the load class of the solver that takes these face types integrates them
    (``PressureLoad`` for quadrilaterals alone, else ``TableFacePressureLoad``), otherwise the
    NumPy face elements: no load of the solver takes quadratic faces.
    """
    out = np.zeros_like(points)
    if not any(len(rows) for rows in faces.values()):
        return out
    if not kernels:
        for rows in faces.values():
            np.add.at(out, rows, -PRESSURE * face_shares(points, rows))
        return out
    import taichi as ti

    from tifem.bc_loads.face_pressure import TableFacePressureLoad
    from tifem.bc_loads.pressure import PressureLoad

    position, displacement, force = (ti.Vector.field(3, ti.f64, len(points)) for _ in range(3))
    position.from_numpy(points)
    if list(faces) == ["quad4"]:
        load = PressureLoad(faces["quad4"], lambda t: PRESSURE)
    else:
        load = TableFacePressureLoad(faces, lambda t: PRESSURE)
    load.assemble_fext(SimpleNamespace(position=position, Displacement=displacement), force)
    return force.to_numpy()


def serial_faces(family, mesh, region):
    """The faces the serial route finds for a pressure on ``region`` (HEX8 and wedges only)."""
    from tifem.bc_loads.face_pressure import node_set_faces
    from tifem.bc_loads.pressure import hex8_boundary_faces
    from tifem.Mesh.partition import FACE_TYPES, element_faces

    rows = mesh.point_sets[region]
    if family == "hex8":
        return {"quad4": hex8_boundary_faces(mesh.connectivity, mesh.points, rows)}
    table = SimpleNamespace(
        name="wedge6", faces=[(FACE_TYPES[len(face)], face) for face in element_faces(6)]
    )
    found = node_set_faces(mesh.connectivity, table, mesh.points, rows, where=region)
    return {kind: nodes for kind, (nodes, _) in found.items()}


def load_program(ctx, directory, family, decomposition):
    """Pressure on both :data:`SIDES` and :data:`LOAD` on every ``loaded`` node, assembled on
    this rank's piece, summed into the owners and published to the ghosts.

    On one rank ``serial`` holds the faces and forces of the serial face search, where the
    solver has one.
    """
    from tifem.parallel.local_mesh import scatter_local_meshes, surface_faces

    def build():
        mesh = block_mesh(family)
        return mesh, decompose(mesh, ctx.size, decomposition)

    local = scatter_local_meshes(ctx, Path(directory), build, owned_only_sets=("loaded",))
    schedule = ctx.schedules.nodes(local.piece, components=(3,))
    kernels = family in ("hex8", "tet4", "wedge6")

    def publish(values):
        schedule.reduce_to_owners(values)
        schedule.refresh_ghosts(values)
        return values

    faces, forces = {}, {}
    for region in SIDES:
        found = surface_faces(local, local.point_sets[region])
        forces[region] = publish(pressure_load(local.points, found, kernels=kernels))
        faces[region] = {kind: local.node_ids[rows] for kind, rows in found.items()}
    nodal = np.zeros_like(local.points)
    np.add.at(nodal, local.point_sets["loaded"], LOAD)
    serial = {}
    if ctx.size == 1 and family in ("hex8", "wedge6"):
        mesh = block_mesh(family)
        for region in SIDES:
            found = serial_faces(family, mesh, region)
            serial[region] = found, pressure_load(mesh.points, found, kernels=True)
    return {
        "node_ids": local.node_ids,
        "owned": local.owned_mask,
        "faces": faces,
        "forces": forces,
        "nodal": publish(nodal),
        "serial": serial,
    }
