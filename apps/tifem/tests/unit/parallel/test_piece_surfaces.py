"""Faces of the pieces of every element family, and the load vectors summed over the ranks.

The mesh is a sheared block (``_helpers.parallel_pieces``), so the area and the centre of a
loaded side are known in closed form. A pressure must give the resultant ``-p A`` and the
moment ``c x (-p A)`` whatever the elements and the pieces are, and the nodal forces of one
rank. On one rank HEX8 must give the bits of the serial face search and load.
"""

from __future__ import annotations

from functools import cache

import numpy as np
import pytest
import taichi as ti
from _helpers.parallel_family import _CORNERS, _HEX_EDGES, _TET_EDGES
from _helpers.parallel_pieces import (
    BLOCK_FAMILIES,
    LOAD,
    PRESSURE,
    SHAPE,
    SIDES,
    block_mesh,
    decompose,
    face_shares,
    load_program,
    side_area,
    side_centre,
)

from tidist.testing import run_ranks
from tifem.Mesh.partition import element_faces, exterior_faces, face_corners
from tifem.parallel.local_mesh import GlobalMesh, build_local_mesh, surface_faces

RTOL = 1e-10


def _whole(mesh):
    cut = decompose(mesh, 1, "recursive_bisection")
    return build_local_mesh(mesh, cut.pieces[0], size=1, owned_only_sets=())


def _assert_midpoints(points, faces):
    corners = face_corners(faces.shape[1])
    for i in range(faces.shape[1] - corners):
        ends = points[faces[:, [i, (i + 1) % corners]]].mean(axis=1)
        np.testing.assert_allclose(points[faces[:, corners + i]], ends, rtol=0, atol=1e-14)


@pytest.mark.parametrize("family", BLOCK_FAMILIES)
def test_the_faces_of_each_element_close_it_and_point_outwards(family):
    mesh = block_mesh(family)
    area = np.zeros((len(mesh.connectivity), 3))
    volume = np.zeros(len(mesh.connectivity))
    for face in element_faces(mesh.connectivity.shape[1]):
        faces = mesh.connectivity[:, face]
        _assert_midpoints(mesh.points, faces)
        shares = face_shares(mesh.points, faces)
        area += shares.sum(axis=1)
        volume += np.einsum("fac,fac->f", mesh.points[faces], shares) / 3.0
    np.testing.assert_allclose(area, 0.0, atol=1e-13)
    assert volume.min() > 0.0
    np.testing.assert_allclose(volume.sum(), np.linalg.det(SHAPE), rtol=RTOL)


@pytest.mark.parametrize("family", BLOCK_FAMILIES)
def test_faces_of_inverted_elements_are_turned_outwards(family):
    mesh = block_mesh(family)
    mirrored = GlobalMesh(points=mesh.points * [-1.0, 1.0, 1.0], connectivity=mesh.connectivity)
    local = _whole(mirrored)
    volume = 0.0
    for faces in surface_faces(local, np.arange(len(local.points))).values():
        _assert_midpoints(local.points, faces)
        shares = face_shares(local.points, faces)
        volume += np.einsum("fac,fac->", local.points[faces], shares) / 3.0
    np.testing.assert_allclose(volume, np.linalg.det(SHAPE), rtol=RTOL)


@pytest.mark.parametrize("mirrored", [False, True])
@pytest.mark.parametrize("family", ["hex20", "tet10"])
def test_faces_of_a_curved_quadratic_element_point_outwards(family, mirrored):
    # (r, s, t + 10 r^2) has determinant 1 everywhere, but lifts the corners of the bottom face
    # above the mean of the element's nodes.
    if family == "hex20":
        corners, edges = 2.0 * np.array(_CORNERS) - 1.0, _HEX_EDGES
    else:
        corners, edges = np.vstack((np.zeros(3), np.eye(3))), _TET_EDGES
    points = np.vstack((corners, corners[np.array(edges)].mean(axis=1)))
    points[:, 2] += 10.0 * points[:, 0] ** 2
    if mirrored:
        points[:, 1] *= -1.0
    table = np.array(element_faces(len(points)))
    bottom = table[(points[table, 2] - 10.0 * points[table, 0] ** 2 == corners[0, 2]).all(axis=1)]
    assert points[bottom[0, : face_corners(table.shape[1])], 2].mean() > points[:, 2].mean()

    mesh = GlobalMesh(points=points, connectivity=np.arange(len(points))[None])
    (faces,) = surface_faces(_whole(mesh), np.arange(len(points))).values()
    np.testing.assert_array_equal(np.sort(faces, axis=1), np.sort(table, axis=1))
    expected = face_shares(points, table).sum(axis=1) * (-1.0 if mirrored else 1.0)
    np.testing.assert_allclose(face_shares(points, faces).sum(axis=1), expected, atol=1e-12)


@pytest.mark.parametrize("decomposition", ["centroid_slab", "recursive_bisection"])
@pytest.mark.parametrize("family", BLOCK_FAMILIES)
def test_the_faces_of_the_pieces_are_the_exterior_faces_each_once(family, decomposition):
    mesh = block_mesh(family)
    expected = {
        kind: sorted(map(tuple, faces.tolist()))
        for kind, faces in surface_faces(_whole(mesh), mesh.point_sets["all"]).items()
    }
    assert sum(map(len, expected.values())) == np.count_nonzero(exterior_faces(mesh.connectivity))
    found = {kind: [] for kind in expected}
    for piece in decompose(mesh, 3, decomposition).pieces.values():
        local = build_local_mesh(mesh, piece, size=3, owned_only_sets=())
        for kind, faces in surface_faces(local, local.point_sets["all"]).items():
            found[kind] += map(tuple, local.node_ids[faces].tolist())
    assert {kind: sorted(rows) for kind, rows in found.items()} == expected


def test_a_quadratic_face_needs_its_mid_side_nodes_in_the_set():
    mesh = block_mesh("hex20")
    local = _whole(mesh)
    top = mesh.point_sets["top"]
    assert len(surface_faces(local, top)["quad8"]) == 10
    corners = np.intersect1d(top, mesh.connectivity[:, :8])
    assert len(surface_faces(local, corners)["quad8"]) == 0


def _loads(directory, family, size, decomposition):
    results = run_ranks(
        size,
        load_program,
        str(directory),
        family,
        decomposition,
        ti_init_kwargs={"default_fp": ti.f64},
        timeout=300,
    )
    nodes = len(block_mesh(family).points)
    vectors = {}
    for name in (*SIDES, "nodal"):
        parts = [r["nodal"] if name == "nodal" else r["forces"][name] for r in results]
        whole = np.full((nodes, 3), np.nan)
        for r, part in zip(results, parts, strict=True):
            whole[r["node_ids"][r["owned"]]] = part[r["owned"]]
        for r, part in zip(results, parts, strict=True):
            np.testing.assert_array_equal(part, whole[r["node_ids"]])
        vectors[name] = whole
    return results, vectors


@pytest.fixture(scope="module")
def one_rank(tmp_path_factory):
    return cache(lambda family: _loads(tmp_path_factory.mktemp(family), family, 1, "centroid_slab"))


@pytest.mark.parametrize("family", BLOCK_FAMILIES)
def test_loads_of_one_rank_match_the_closed_form_and_the_serial_route(one_rank, family):
    (result,), vectors = one_rank(family)
    points = block_mesh(family).points
    for region, direction in SIDES.items():
        force = -PRESSURE * side_area(direction)
        vector = vectors[region]
        np.testing.assert_allclose(vector.sum(axis=0), force, rtol=RTOL, atol=1e-12)
        np.testing.assert_allclose(
            np.cross(points, vector).sum(axis=0),
            np.cross(side_centre(direction), force),
            rtol=RTOL,
            atol=1e-12,
        )
    assert sorted(result["serial"]) == (sorted(SIDES) if family in ("hex8", "wedge6") else [])
    for region, (faces, serial) in result["serial"].items():
        found = {kind: rows for kind, rows in result["faces"][region].items() if len(rows)}
        assert found.keys() == faces.keys()
        if family == "hex8":
            np.testing.assert_array_equal(found["quad4"], faces["quad4"])
            np.testing.assert_array_equal(vectors[region], serial)
            continue
        # The serial search lists the faces of a wedge mesh by face slot, a piece by element.
        for kind, rows in faces.items():
            assert sorted(map(tuple, found[kind].tolist())) == sorted(map(tuple, rows.tolist()))
        np.testing.assert_allclose(vectors[region], serial, rtol=RTOL, atol=1e-12)


@pytest.mark.parametrize(
    ("size", "decomposition"),
    [(2, "recursive_bisection"), (3, "recursive_bisection"), (3, "centroid_slab")],
)
@pytest.mark.parametrize("family", BLOCK_FAMILIES)
def test_loads_summed_over_the_ranks_are_those_of_one_rank(
    tmp_path, one_rank, family, size, decomposition
):
    _, expected = one_rank(family)
    results, vectors = _loads(tmp_path, family, size, decomposition)
    for region in SIDES:
        np.testing.assert_allclose(vectors[region], expected[region], rtol=RTOL, atol=1e-12)
    # Each listed node is loaded once, by its owner.
    nodal = np.zeros_like(vectors["nodal"])
    nodal[block_mesh(family).point_sets["loaded"]] = LOAD
    np.testing.assert_array_equal(vectors["nodal"], nodal)
    # The far side along the first direction lies on the last rank, so a rank without a face
    # takes part in the sum as well.
    assert not any(len(rows) for rows in results[0]["faces"]["side"].values())
    assert any(len(rows) for rows in results[-1]["faces"]["side"].values())
