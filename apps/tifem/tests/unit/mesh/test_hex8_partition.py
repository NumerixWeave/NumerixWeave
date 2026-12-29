"""``tifem.Mesh.partition``: HEX8 checks over ``NodePartition`` and the global exterior faces."""

from __future__ import annotations

import numpy as np
import pytest
from _helpers.parallel_programs import box_mesh

from tidist.partition import NodePartition
from tifem.Mesh.partition import exterior_faces, partition_hex8_mesh


def test_pieces_are_the_tidist_pieces_of_the_same_labels():
    points, conn = box_mesh(3, 2, 1)
    labels = np.array([17, 3, 17, 3, 3, 17])
    pieces = partition_hex8_mesh(points, conn, labels)
    reference = NodePartition.from_element_labels(conn, labels, num_nodes=len(points))
    assert list(pieces) == [3, 17]
    for label, piece in pieces.items():
        expected = reference[label]
        assert np.array_equal(piece.node_ids, expected.node_ids)
        assert np.array_equal(piece.element_ids, expected.element_ids)
        assert np.array_equal(piece.node_owners, expected.node_owners)
    # Label 3 owns every node it touches, despite the order of the labels.
    assert np.all(pieces[3].owned_mask)


@pytest.mark.parametrize(
    ("points", "conn", "labels", "match"),
    [
        (np.zeros((8, 2)), np.arange(8)[None], [0], "points"),
        (np.zeros((8, 3)), np.arange(4)[None], [0], "eight integer node IDs"),
        (np.zeros((8, 3)), np.zeros((0, 8), int), [], "eight integer node IDs"),
        (np.zeros((8, 3)), np.arange(8.0)[None], [0], "eight integer node IDs"),
        (np.zeros((7, 3)), np.arange(8)[None], [0], "out-of-range"),
        (np.zeros((8, 3)), np.arange(8)[None], [-1], "nonnegative integer"),
        (np.zeros((8, 3)), np.arange(8)[None], [0, 1], "nonnegative integer"),
        (np.zeros((8, 3)), np.arange(8)[None], [0.0], "nonnegative integer"),
    ],
)
def test_invalid_meshes_and_labels_are_refused(points, conn, labels, match):
    with pytest.raises(ValueError, match=match):
        partition_hex8_mesh(points, conn, np.asarray(labels))


def test_exterior_faces_are_the_boundary_of_the_global_mesh():
    from tifem.bc_loads.pressure import hex8_region_faces

    points, conn = box_mesh(3, 2, 2)
    exterior = exterior_faces(conn)
    # 2 * (3*2 + 3*2 + 2*2) boundary quads of a 3 x 2 x 2 block.
    assert exterior.sum() == 2 * (6 + 6 + 4)
    _, owners, boundary = hex8_region_faces(conn, len(points), np.arange(len(points)))
    assert np.array_equal(exterior.reshape(-1), boundary)
    assert np.array_equal(owners, np.repeat(np.arange(len(conn)), 6))


def test_exterior_faces_are_numbered_by_the_pressure_loads_face_table():
    from tifem.bc_loads.pressure import HEX8_FACES
    from tifem.Mesh.partition import element_faces, hex8_face_table

    assert hex8_face_table() is HEX8_FACES
    assert np.array_equal(element_faces(8), HEX8_FACES)
    assert not HEX8_FACES.flags.writeable
