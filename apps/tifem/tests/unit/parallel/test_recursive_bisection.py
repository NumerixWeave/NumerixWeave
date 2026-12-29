"""Recursive coordinate bisection: equal counts, compact pieces, determinism and ownership."""

from __future__ import annotations

import numpy as np
import pytest
from _helpers.parallel_pieces import BLOCK_FAMILIES, block_mesh, decompose
from _helpers.parallel_programs import box_mesh

from tifem.parallel.decomposition import (
    centroid_slab,
    centroid_slab_labels,
    element_centroids,
    recursive_bisection,
    recursive_bisection_labels,
)


def _shared_nodes(decomposition, nodes):
    held = np.zeros(nodes, dtype=int)
    for piece in decomposition.pieces.values():
        held[piece.node_ids] += 1
    return np.count_nonzero(held > 1)


@pytest.mark.parametrize("size", [1, 2, 3, 5, 7, 8])
def test_every_rank_has_the_count_it_has_with_slabs(size):
    points, conn = box_mesh(3, 4, 5)
    labels = recursive_bisection_labels(points, conn, size)
    slabs, _ = centroid_slab_labels(points, conn, size)
    assert np.bincount(labels).tolist() == np.bincount(slabs).tolist()


def test_a_square_plate_is_cut_into_its_quarters():
    points, conn = box_mesh(4, 4, 1)
    x, y, _ = element_centroids(points, conn).T
    labels = recursive_bisection_labels(points, conn, 4)
    # Equal extents take the first axis: x is cut first, then y in each half.
    assert np.array_equal(labels, 2 * (x > 2.0) + (y > 2.0))


def test_an_odd_rank_count_gives_the_lower_half_the_extra_rank():
    points, conn = box_mesh(7, 1, 1)
    assert recursive_bisection_labels(points, conn, 3).tolist() == [0, 0, 0, 1, 1, 2, 2]


def test_eight_pieces_of_a_cube_share_fewer_nodes_than_eight_slabs():
    points, conn = box_mesh(8, 8, 8)
    # Slabs share seven planes of 9 x 9 nodes, the octants the nodes of three mid-planes.
    assert _shared_nodes(centroid_slab(points, conn, 8), len(points)) == 7 * 81
    assert _shared_nodes(recursive_bisection(points, conn, 8), len(points)) == 9**3 - 8**3


@pytest.mark.parametrize("size", [2, 3, 5])
def test_the_pieces_do_not_depend_on_element_order(size):
    points, conn = box_mesh(5, 3, 2)
    labels = recursive_bisection_labels(points, conn, size)
    perm = np.random.default_rng(3).permutation(len(conn))
    assert np.array_equal(recursive_bisection_labels(points, conn[perm], size), labels[perm])
    assert np.array_equal(recursive_bisection_labels(points, conn, size), labels)


@pytest.mark.parametrize("family", BLOCK_FAMILIES)
@pytest.mark.parametrize("size", [1, 2, 3, 7])
def test_pieces_own_every_element_once_and_every_node_once(family, size):
    mesh = block_mesh(family)
    cut = decompose(mesh, size, "recursive_bisection")
    assert cut.size == size and cut.axis is None
    elements = np.concatenate([p.element_ids for p in cut.pieces.values()])
    assert np.array_equal(np.sort(elements), np.arange(len(mesh.connectivity)))
    owners = np.full(len(mesh.points), -1)
    lowest = np.full(len(mesh.points), size)
    np.minimum.at(lowest, mesh.connectivity, cut.labels[:, None])
    for rank, piece in cut.pieces.items():
        assert np.array_equal(
            piece.node_ids[piece.connectivity], mesh.connectivity[piece.element_ids]
        )
        assert np.array_equal(piece.node_owners, lowest[piece.node_ids])
        owned = piece.node_ids[piece.owned_mask]
        assert np.all(owners[owned] == -1)
        owners[owned] = rank
    assert np.all(owners >= 0)


def test_invalid_inputs_are_refused():
    points, conn = box_mesh(2, 1, 1)
    with pytest.raises(ValueError, match="some ranks would hold none"):
        recursive_bisection(points, conn, 3)
    with pytest.raises(ValueError, match="positive integer"):
        recursive_bisection(points, conn, 0)
    with pytest.raises(ValueError, match="ten integer node IDs"):
        recursive_bisection(points, conn, 1, nodes_per_element=10)
