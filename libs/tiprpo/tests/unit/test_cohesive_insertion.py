"""Cohesive interface insertion: splitting, face pairing and orientation, pre-crack, file round trip."""

from __future__ import annotations

import numpy as np
import pytest

from tiprpo.pre.mesh import (
    CohesiveInsertion,
    insert_cohesive_interface,
    point_set_box,
    voxel_hex8_mesh,
    write_cohesive_mesh,
)

# HEX8 faces by local corner (standard numbering); used only to collect node sets.
_FACES = np.array(
    [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (3, 7, 6, 2), (0, 4, 7, 3)]
)
# Natural coordinates of the HEX8 corners.
_XI = np.array(
    [
        (-1, -1, -1),
        (1, -1, -1),
        (1, 1, -1),
        (-1, 1, -1),
        (-1, -1, 1),
        (1, -1, 1),
        (1, 1, 1),
        (-1, 1, 1),
    ],
    dtype=np.float64,
)


def _layered(labels_xyz):
    """HEX8 mesh of unit cubes whose layer is the label of each cell."""
    mesh = voxel_hex8_mesh(np.asarray(labels_xyz), 1.0)
    return mesh.points, mesh.cells, mesh.mat_id.astype(np.int64)


def _block():
    """2 x 2 x 4 cells, one layer per cell row in z (layers 0..3)."""
    labels = np.broadcast_to(np.arange(4), (2, 2, 4))
    return _layered(labels)


def _volumes(points, cells):
    """Cell volumes by 2 x 2 x 2 Gauss quadrature (absolute Jacobian)."""
    X = points[cells]
    vol = np.zeros(cells.shape[0])
    for gp in _XI / np.sqrt(3.0):
        t = 1.0 + _XI * gp
        dN = np.empty((8, 3))
        for d in range(3):
            a, b = (e for e in range(3) if e != d)
            dN[:, d] = _XI[:, d] * t[:, a] * t[:, b] / 8.0
        J = np.einsum("ad,nai->nid", dN, X)
        vol += np.abs(np.linalg.det(J))
    return vol


def _quad_normal(p):
    """g1 x g2 of a bilinear quad at its centre (FaceQuad4 node order), up to a factor."""
    g1 = -p[0] + p[1] + p[2] - p[3]
    g2 = -p[0] - p[1] + p[2] + p[3]
    return np.cross(g1, g2)


def _face_keys(cells):
    keys = np.sort(cells[:, _FACES].reshape(-1, 4), axis=1)
    uniq, counts = np.unique(keys, axis=0, return_counts=True)
    return uniq, counts


def _owner(cells, nodes):
    """The single cell that holds all of ``nodes``."""
    owners = [c for c, row in enumerate(cells.tolist()) if set(nodes.tolist()) <= set(row)]
    assert len(owners) == 1, (nodes, owners)
    return owners[0]


def _check(points, cells, layer, ins: CohesiveInsertion):
    """Invariants every insertion must satisfy."""
    n, m, f = points.shape[0], cells.shape[0], ins.bottom_faces.shape[0]
    n_dup = ins.twins.shape[0]

    # Copies are appended after the original points and coincide with them.
    assert ins.points.shape == (n + n_dup, 3)
    np.testing.assert_array_equal(ins.points[:n], points)
    np.testing.assert_array_equal(ins.twins[:, 1], n + np.arange(n_dup))
    np.testing.assert_array_equal(ins.points[ins.twins[:, 1]], points[ins.twins[:, 0]])
    original_of = np.arange(n + n_dup)
    original_of[ins.twins[:, 1]] = ins.twins[:, 0]

    # Same cells, same row order, same volumes; every corner maps back to its original.
    assert ins.cells.shape == (m, 8)
    np.testing.assert_array_equal(original_of[ins.cells], cells)
    np.testing.assert_allclose(_volumes(ins.points, ins.cells), _volumes(points, cells), rtol=1e-14)
    # No node is left without a cell.
    np.testing.assert_array_equal(np.unique(ins.cells), np.arange(n + n_dup))

    assert ins.top_faces.shape == ins.bottom_faces.shape == (f, 4)
    assert ins.interface_of_face.shape == ins.precrack.shape == (f,)
    assert ins.precrack.dtype == bool
    for b, t, k in zip(ins.bottom_faces, ins.top_faces, ins.interface_of_face):
        # top[j] is the coincident twin of bottom[j].
        assert not set(b.tolist()) & set(t.tolist())
        np.testing.assert_array_equal(original_of[b], original_of[t])
        np.testing.assert_array_equal(ins.points[b], ins.points[t])
        lo, up = _owner(ins.cells, b), _owner(ins.cells, t)
        assert layer[lo] < k <= layer[up]
        towards = ins.points[ins.cells[up]].mean(axis=0) - ins.points[ins.cells[lo]].mean(axis=0)
        assert _quad_normal(ins.points[b]) @ towards > 0.0
        assert _quad_normal(ins.points[t]) @ towards > 0.0

    # Outer surface unchanged: the new free faces are the old ones plus both sides of each
    # interface face; interior faces off the interfaces stay shared.
    old_keys, old_counts = _face_keys(cells)
    new_keys, new_counts = _face_keys(ins.cells)
    iface_keys = {tuple(sorted(r)) for r in ins.bottom_faces.tolist()}
    iface_keys |= {tuple(sorted(r)) for r in ins.top_faces.tolist()}
    new_free = {tuple(r) for r in new_keys[new_counts == 1].tolist()}
    assert iface_keys <= new_free
    outer = {tuple(sorted(original_of[list(r)].tolist())) for r in new_free - iface_keys}
    assert outer == {tuple(r) for r in old_keys[old_counts == 1].tolist()}
    assert len(new_free) == int(np.sum(old_counts == 1)) + 2 * f
    assert int(np.sum(new_counts == 2)) == int(np.sum(old_counts == 2)) - f


def test_one_interface_in_the_block():
    points, cells, layer = _block()
    ins = insert_cohesive_interface(points, cells, layer, [2])
    _check(points, cells, layer, ins)
    assert ins.bottom_faces.shape == (4, 4)
    np.testing.assert_array_equal(ins.interface_of_face, [2, 2, 2, 2])
    assert not ins.precrack.any()
    # All nine nodes of the plane z = 2 are copied once, the eight boundary ones included.
    plane = np.flatnonzero(points[:, 2] == 2.0)
    np.testing.assert_array_equal(ins.twins[:, 0], plane)
    # Cells below keep the originals, cells above use the copies.
    on_plane = np.isin(cells, plane)
    assert np.all(ins.cells[(layer < 2)[:, None] & on_plane] < points.shape[0])
    assert np.all(ins.cells[(layer >= 2)[:, None] & on_plane] >= points.shape[0])
    # The face normal of the flat block is +z.
    for b in ins.bottom_faces:
        nrm = _quad_normal(ins.points[b])
        np.testing.assert_allclose(nrm / np.linalg.norm(nrm), [0.0, 0.0, 1.0], atol=1e-14)


def test_three_interfaces_and_single_cell_layers():
    points, cells, layer = _block()
    ins = insert_cohesive_interface(points, cells, layer, [3, 1, 2])
    _check(points, cells, layer, ins)
    assert ins.twins.shape == (27, 2)
    # Faces are grouped by interface.
    np.testing.assert_array_equal(ins.interface_of_face, np.repeat([1, 2, 3], 4))
    n = points.shape[0]
    # Layers 1 and 2 are one cell thick: their cells use the copies of the plane below
    # and the originals of the plane above, which are the lower side of the next interface.
    for k in (2, 3):
        assert np.all(ins.bottom_faces[ins.interface_of_face == k] < n)
    for k in (1, 2, 3):
        assert np.all(ins.top_faces[ins.interface_of_face == k] >= n)


def _rotation():
    q, r = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def _elbow(points):
    """Bend the block: x runs along a 60-degree arc, z (the layer stack) is the radius."""
    theta = points[:, 0] / 2.0 * (np.pi / 3.0)
    r = 5.0 + 0.5 * points[:, 2]
    return np.stack([r * np.sin(theta), points[:, 1], r * np.cos(theta)], axis=1)


@pytest.mark.parametrize(
    "transform",
    [
        pytest.param(lambda p: p @ _rotation().T, id="rotated"),
        pytest.param(lambda p: p * np.array([-1.0, 1.0, 1.0]), id="mirrored"),
        pytest.param(_elbow, id="elbow"),
    ],
)
def test_face_orientation_follows_the_cell_centroids(transform):
    points, cells, layer = _block()
    points = transform(points)
    ins = insert_cohesive_interface(points, cells, layer, [1, 2, 3])
    _check(points, cells, layer, ins)
    assert ins.bottom_faces.shape[0] == 12


def test_node_on_two_interfaces_gets_one_copy_per_interface():
    # Column x = 0 holds layers 0, 1, 2; column x = 1 holds 0, 0, 1. The interfaces step
    # down, so the nodes at x = 1, z = 2 lie on interface 1 and on interface 2, and the
    # single cell of layer 2 sits above both.
    labels = np.zeros((2, 1, 3), dtype=int)
    labels[0, 0] = [0, 1, 2]
    labels[1, 0] = [0, 0, 1]
    points, cells, layer = _layered(labels)
    ins = insert_cohesive_interface(points, cells, layer, [1, 2])
    _check(points, cells, layer, ins)
    np.testing.assert_array_equal(np.bincount(ins.interface_of_face), [0, 3, 2])

    corner = np.flatnonzero((points[:, 0] == 1.0) & (points[:, 2] == 2.0))
    assert corner.size == 2
    for node in corner:
        assert np.count_nonzero(ins.twins[:, 0] == node) == 2
        # Four cells meet there: layer 0 keeps the original, the two layer-1 cells share
        # the first copy, the layer-2 cell has the second.
        ids_by_layer = {}
        for c in np.flatnonzero(np.any(cells == node, axis=1)):
            ids_by_layer.setdefault(int(layer[c]), set()).add(
                int(ins.cells[c][cells[c] == node][0])
            )
        assert sorted(ids_by_layer) == [0, 1, 2]
        assert all(len(v) == 1 for v in ids_by_layer.values())
        assert len(set().union(*ids_by_layer.values())) == 3


def test_face_between_non_adjacent_layers_is_one_face_without_unused_copies():
    # In column x = 1 layer 1 is missing, so a layer-0 cell touches a layer-2 cell.
    labels = np.zeros((2, 1, 3), dtype=int)
    labels[0, 0] = [0, 1, 2]
    labels[1, 0] = [0, 2, 2]
    points, cells, layer = _layered(labels)
    ins = insert_cohesive_interface(points, cells, layer, [1, 2])
    _check(points, cells, layer, ins)

    n = points.shape[0]
    corners = ins.points[ins.bottom_faces]  # (F, 4, 3)
    jump = np.all(corners[:, :, 2] == 1.0, axis=1) & np.all(corners[:, :, 0] >= 1.0, axis=1)
    assert np.count_nonzero(jump) == 1
    assert ins.interface_of_face[jump][0] == 1
    # The far nodes of that face touch only layers 0 and 2: one copy, not two.
    far = np.flatnonzero((points[:, 0] == 2.0) & (points[:, 2] == 1.0))
    for node in far:
        assert np.count_nonzero(ins.twins[:, 0] == node) == 1
    assert ins.points.shape[0] == n + ins.twins.shape[0]


def test_precrack_callable_marks_faces_by_centroid():
    points, cells, layer = _block()
    seen = {}

    def left_half(centroids):
        seen["shape"] = centroids.shape
        return centroids[:, 0] < 1.0

    ins = insert_cohesive_interface(points, cells, layer, [2], precrack=left_half)
    _check(points, cells, layer, ins)
    assert seen["shape"] == (4, 3)
    assert np.count_nonzero(ins.precrack) == 2
    centroids = ins.points[ins.bottom_faces].mean(axis=1)
    np.testing.assert_array_equal(ins.precrack, centroids[:, 0] < 1.0)

    with pytest.raises(ValueError, match="precrack must return"):
        insert_cohesive_interface(points, cells, layer, [2], precrack=lambda c: np.ones(3, bool))
    # A non-boolean answer (here the x coordinates) is refused, not cast.
    with pytest.raises(ValueError, match="boolean"):
        insert_cohesive_interface(points, cells, layer, [2], precrack=lambda c: c[:, 0])
    with pytest.raises(ValueError, match="boolean"):
        insert_cohesive_interface(
            points, cells, layer, [2], precrack=lambda c: (c[:, 0] < 1.0).astype(int)
        )


def test_input_errors():
    points, cells, layer = _block()
    with pytest.raises(ValueError, match="no face separates"):
        insert_cohesive_interface(points, cells, layer, [10])
    # One unmatched interface among valid ones is reported by value.
    with pytest.raises(ValueError, match=r"no face separates the layers at interfaces \[99\]"):
        insert_cohesive_interface(points, cells, layer, [2, 99])
    with pytest.raises(ValueError, match="integers"):
        insert_cohesive_interface(points, cells, layer, [1.5])
    with pytest.raises(ValueError, match="integers"):
        insert_cohesive_interface(points, cells, layer, [2.0])
    with pytest.raises(ValueError, match="repeated"):
        insert_cohesive_interface(points, cells, layer, [2, 2])
    with pytest.raises(ValueError, match="layer_of_cell"):
        insert_cohesive_interface(points, cells, layer[:-1], [2])
    with pytest.raises(ValueError, match=r"\(M, 8\)"):
        insert_cohesive_interface(points, cells[:, :4], layer, [2])


def test_point_set_box():
    points, cells, layer = _block()
    top = point_set_box(points, (-np.inf, -np.inf, 4.0 - 1e-9), (np.inf, np.inf, np.inf))
    np.testing.assert_array_equal(top, np.flatnonzero(points[:, 2] == 4.0))
    corner = point_set_box(points, (-0.1, -0.1, -0.1), (0.1, 0.1, 0.1))
    np.testing.assert_array_equal(corner, [0])
    # Bounds are inclusive.
    edge = point_set_box(points, (0.0, 0.0, 0.0), (2.0, 0.0, 0.0))
    np.testing.assert_array_equal(edge, [0, 1, 2])
    assert point_set_box(points, (5.0, 5.0, 5.0), (6.0, 6.0, 6.0)).size == 0
    with pytest.raises(ValueError, match="empty box"):
        point_set_box(points, (1.0, 0.0, 0.0), (0.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="NaN"):
        point_set_box(points, (np.nan, 0.0, 0.0), (1.0, 1.0, 1.0))
    with pytest.raises(ValueError, match="NaN"):
        point_set_box(points, (0.0, 0.0, 0.0), (1.0, np.nan, 1.0))

    # After insertion a box catches both copies of a split node.
    ins = insert_cohesive_interface(points, cells, layer, [2])
    plane = point_set_box(ins.points, (-1.0, -1.0, 1.9), (3.0, 3.0, 2.1))
    assert plane.size == 18
    lower_side = np.intersect1d(plane, np.unique(ins.bottom_faces))
    np.testing.assert_array_equal(lower_side, ins.twins[:, 0])


@pytest.mark.parametrize("with_precrack", [True, False])
def test_abaqus_round_trip_keeps_face_and_point_sets(tmp_path, with_precrack):
    meshio = pytest.importorskip("meshio")
    points, cells, layer = _block()
    precrack = (lambda c: c[:, 0] < 1.0) if with_precrack else None
    ins = insert_cohesive_interface(points, cells, layer, [1, 3], precrack=precrack)
    nose = point_set_box(ins.points, (0.9, -0.1, 3.9), (1.1, 2.1, 4.1))
    support = point_set_box(ins.points, (-0.1, -0.1, -0.1), (0.1, 2.1, 0.1))
    path = tmp_path / "out" / "coh.inp"
    write_cohesive_mesh(path, ins, point_sets={"nose": nose, "support": support})

    back = meshio.read(path)
    np.testing.assert_allclose(back.points, ins.points, rtol=1e-15, atol=0.0)
    np.testing.assert_array_equal(back.cells_dict["hexahedron"], ins.cells)

    quads = back.cells_dict["quad"]
    sets = back.cell_sets_dict
    # One volume set "0" over every HEX8 cell, which tifem turns into region 0.
    np.testing.assert_array_equal(np.sort(sets["0"]["hexahedron"]), np.arange(cells.shape[0]))
    assert len(sets["0"].get("quad", [])) == 0
    intact, cracked = ~ins.precrack, ins.precrack
    expected = {"COH": ins.bottom_faces[intact], "COH_top": ins.top_faces[intact]}
    if with_precrack:
        expected["COH_PRE"] = ins.bottom_faces[cracked]
        expected["COH_PRE_top"] = ins.top_faces[cracked]
    else:
        assert "COH_PRE" not in sets and "COH_PRE_top" not in sets
    for name, faces in expected.items():
        assert len(sets[name].get("hexahedron", [])) == 0, name
        # Row order matters: bottom row i pairs with top row i.
        np.testing.assert_array_equal(quads[sets[name]["quad"]], faces)
    # The pairing tifem builds from the two sets is bottom columns then top columns.
    paired = np.concatenate([quads[sets["COH"]["quad"]], quads[sets["COH_top"]["quad"]]], axis=1)
    np.testing.assert_array_equal(back.points[paired[:, :4]], back.points[paired[:, 4:]])

    np.testing.assert_array_equal(np.sort(back.point_sets["nose"]), nose)
    np.testing.assert_array_equal(np.sort(back.point_sets["support"]), support)
    np.testing.assert_array_equal(
        np.sort(back.point_sets["COH_bot_nodes"]), np.unique(ins.bottom_faces)
    )
    np.testing.assert_array_equal(
        np.sort(back.point_sets["COH_top_nodes"]), np.unique(ins.top_faces)
    )


def test_cell_regions_become_integer_volume_sets(tmp_path):
    meshio = pytest.importorskip("meshio")
    points, cells, layer = _block()
    ins = insert_cohesive_interface(points, cells, layer, [2])
    # An upper-case suffix still writes Abaqus.
    path = tmp_path / "plies.INP"
    write_cohesive_mesh(path, ins, cell_regions=layer)
    back = meshio.read(path, file_format="abaqus")
    sets = back.cell_sets_dict
    assert "0" in sets
    for rid in range(4):
        got = np.sort(sets[str(rid)]["hexahedron"])
        np.testing.assert_array_equal(got, np.flatnonzero(layer == rid))
        assert len(sets[str(rid)].get("quad", [])) == 0
    np.testing.assert_array_equal(back.cells_dict["quad"][sets["COH"]["quad"]], ins.bottom_faces)


def test_a_fully_pre_cracked_interface_writes_only_the_pre_crack_sets(tmp_path):
    meshio = pytest.importorskip("meshio")
    points, cells, layer = _block()
    ins = insert_cohesive_interface(
        points, cells, layer, [2], precrack=lambda c: np.ones(c.shape[0], bool)
    )
    write_cohesive_mesh(tmp_path / "pre.inp", ins)
    back = meshio.read(tmp_path / "pre.inp")
    sets = back.cell_sets_dict
    assert "COH" not in sets and "COH_top" not in sets
    quads = back.cells_dict["quad"]
    np.testing.assert_array_equal(quads[sets["COH_PRE"]["quad"]], ins.bottom_faces)
    np.testing.assert_array_equal(quads[sets["COH_PRE_top"]["quad"]], ins.top_faces)
    np.testing.assert_array_equal(np.sort(sets["0"]["hexahedron"]), np.arange(cells.shape[0]))
    np.testing.assert_array_equal(
        np.sort(back.point_sets["COH_bot_nodes"]), np.unique(ins.bottom_faces)
    )


def test_writer_rejects_bad_requests_and_warns_on_dropped_cell_data(tmp_path):
    pytest.importorskip("meshio")
    points, cells, layer = _block()
    ins = insert_cohesive_interface(points, cells, layer, [2])
    with pytest.warns(UserWarning, match="cell data"):
        write_cohesive_mesh(tmp_path / "a.inp", ins, cell_data={"ply_id": layer})
    with pytest.raises(ValueError, match="rows"):
        write_cohesive_mesh(tmp_path / "b.inp", ins, cell_data={"ply_id": layer[:-1]})
    with pytest.raises(ValueError, match="outside"):
        write_cohesive_mesh(tmp_path / "d.inp", ins, point_sets={"x": [ins.points.shape[0]]})


@pytest.mark.parametrize(
    ("block", "precrack_block", "match"),
    [
        ("", "COH_PRE", "non-empty"),
        ("COH", "", "non-empty"),
        ("COH", "coh", "collide"),
        ("COH", "COH_TOP", "collide"),
        ("coh_top", "COH", "collide"),
    ],
)
def test_writer_rejects_colliding_or_empty_face_set_names(tmp_path, block, precrack_block, match):
    pytest.importorskip("meshio")
    points, cells, layer = _block()
    ins = insert_cohesive_interface(points, cells, layer, [2])
    with pytest.raises(ValueError, match=match):
        write_cohesive_mesh(tmp_path / "x.inp", ins, block=block, precrack_block=precrack_block)


def test_writer_rejects_bad_regions_and_point_sets(tmp_path):
    pytest.importorskip("meshio")
    points, cells, layer = _block()
    ins = insert_cohesive_interface(points, cells, layer, [2])
    out = tmp_path / "x.inp"

    # Region names collide with face set names.
    with pytest.raises(ValueError, match="collide"):
        write_cohesive_mesh(out, ins, block="1", precrack_block="P", cell_regions=layer)
    with pytest.raises(ValueError, match="collide"):
        write_cohesive_mesh(out, ins, block="0", precrack_block="P")
    with pytest.raises(ValueError, match="non-negative"):
        write_cohesive_mesh(out, ins, cell_regions=layer - 1)
    with pytest.raises(ValueError, match="integers"):
        write_cohesive_mesh(out, ins, cell_regions=layer.astype(float))
    with pytest.raises(ValueError, match="cell_regions must be"):
        write_cohesive_mesh(out, ins, cell_regions=layer[:-1])

    # Point sets: generated names (any case), repeats, empty names, ids.
    with pytest.raises(ValueError, match="generated"):
        write_cohesive_mesh(out, ins, point_sets={"COH_bot_nodes": [0]})
    with pytest.raises(ValueError, match="generated"):
        write_cohesive_mesh(out, ins, point_sets={"coh_TOP_nodes": [0]})
    with pytest.raises(ValueError, match="repeats another name"):
        write_cohesive_mesh(out, ins, point_sets={"nose": [0], "NOSE": [1]})
    with pytest.raises(ValueError, match="non-empty"):
        write_cohesive_mesh(out, ins, point_sets={"": [0]})
    with pytest.raises(ValueError, match="integer node ids"):
        write_cohesive_mesh(out, ins, point_sets={"x": [0.0, 1.0]})
    with pytest.raises(ValueError, match="repeated node ids"):
        write_cohesive_mesh(out, ins, point_sets={"x": [0, 1, 0]})


def test_curated_exports_resolve_to_the_module_objects():
    import tiprpo.pre as pre
    from tiprpo.pre.mesh import cohesive_insertion as mod

    for name in ("CohesiveInsertion", "insert_cohesive_interface", "point_set_box"):
        assert name in pre.__all__
        assert getattr(pre, name) is getattr(mod, name)
    assert "write_cohesive_mesh" in pre.__all__
    assert pre.write_cohesive_mesh is mod.write_cohesive_mesh
