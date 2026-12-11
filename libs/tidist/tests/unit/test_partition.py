"""Slab arithmetic and node-piece construction of ``tidist.partition``."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from tidist.partition import LOWER, UPPER, NodePartition, SlabPartition, rank_of_labels

# --- SlabPartition -------------------------------------------------------------------------


@pytest.mark.parametrize(("extent", "size"), [(10, 3), (7, 4), (9, 9), (100, 7), (5, 1)])
def test_slab_owned_ranges_tile_the_axis_with_larger_slabs_first(extent, size):
    slab = SlabPartition((extent, 4), size)
    ranges = [slab.owned_range(r) for r in range(size)]
    assert ranges[0][0] == 0
    assert ranges[-1][1] == extent
    for (_, stop), (start, _) in itertools.pairwise(ranges):
        assert stop == start
    base, extra = divmod(extent, size)
    for r, (start, stop) in enumerate(ranges):
        assert start == r * base + min(r, extra)
        assert stop - start == base + (r < extra)
        for plane in range(start, stop):
            assert slab.owner(plane) == r


def test_slab_uneven_extent_gives_the_remainder_to_the_first_ranks():
    slab = SlabPartition((10, 3, 2), 3, halo=1)
    assert [slab.owned_range(r) for r in range(3)] == [(0, 4), (4, 7), (7, 10)]
    assert [slab.owned_extent(r) for r in range(3)] == [4, 3, 3]


@pytest.mark.parametrize(("extent", "size", "halo"), [(10, 3, 1), (10, 3, 3), (8, 4, 2), (5, 1, 0)])
def test_slab_storage_length_is_uniform_and_padded(extent, size, halo):
    slab = SlabPartition((6, extent), size, axis=1, halo=halo)
    assert slab.storage_extent == math.ceil(extent / size) + 2 * halo
    assert slab.storage_shape == (6, slab.storage_extent)
    for r in range(size):
        _, upper_recv = slab.halo_ranges(r, UPPER)
        assert upper_recv[1] <= slab.storage_extent


def test_slab_single_rank_periodic_wraps_locally():
    slab = SlabPartition((5,), 1, periodic=True)
    assert slab.neighbors(0) == (0, 0)
    assert slab.owned_range(0) == (0, 5)
    assert slab.storage_extent == 7


def test_slab_single_rank_non_periodic_has_no_neighbours():
    slab = SlabPartition((5,), 1)
    assert slab.neighbors(0) == (None, None)


def test_slab_two_ranks_periodic_have_the_same_peer_on_both_sides():
    slab = SlabPartition((8, 3), 2, periodic=True)
    assert slab.neighbors(0) == (1, 1)
    assert slab.neighbors(1) == (0, 0)
    assert slab.neighbor(0, LOWER) == slab.neighbor(0, UPPER) == 1


def test_slab_three_ranks_interior_and_edges():
    periodic = SlabPartition((9,), 3, periodic=True)
    assert periodic.neighbors(1) == (0, 2)
    assert periodic.neighbors(0) == (2, 1)
    assert periodic.neighbors(2) == (1, 0)
    walled = SlabPartition((9,), 3)
    assert walled.neighbors(1) == (0, 2)
    assert walled.neighbors(0) == (None, 1)
    assert walled.neighbors(2) == (1, None)


def test_slab_halo_ranges_place_owned_planes_between_ghosts():
    slab = SlabPartition((10,), 3, halo=2, periodic=True)
    # Rank 1 owns 3 planes stored at [2, 5); storage length is 4 + 4 = 8.
    assert slab.halo_ranges(1, LOWER) == ((2, 4), (0, 2))
    assert slab.halo_ranges(1, UPPER) == ((3, 5), (5, 7))
    # A send on one side lands in the matching ghost region of the neighbour on that side.
    for r in range(3):
        for side in (LOWER, UPPER):
            peer = slab.neighbor(r, side)
            send, _ = slab.halo_ranges(r, side)
            _, recv = slab.halo_ranges(peer, -side)
            assert send[1] - send[0] == recv[1] - recv[0] == slab.halo


@pytest.mark.parametrize(("shape", "size"), [((3, 4), 4), ((0, 4), 1), ((5,), 6)])
def test_slab_rejects_empty_partitions(shape, size):
    with pytest.raises(ValueError):
        SlabPartition(shape, size)


@pytest.mark.parametrize(
    "kwargs",
    [{"size": 0}, {"size": 2, "halo": -1}, {"size": 3, "halo": 4}, {"size": 2, "axis": 2}],
)
def test_slab_rejects_bad_parameters(kwargs):
    with pytest.raises(ValueError):
        SlabPartition((10, 4), **kwargs)


def test_slab_negative_axis_counts_from_the_end():
    slab = SlabPartition((4, 9), 3, axis=-1)
    assert slab.axis == 1
    assert slab.extent == 9


def test_slab_rejects_out_of_range_rank_and_side():
    slab = SlabPartition((6,), 2)
    with pytest.raises(ValueError):
        slab.owned_range(2)
    with pytest.raises(ValueError):
        slab.halo_ranges(0, 0)
    with pytest.raises(ValueError):
        slab.owner(6)


# --- NodePartition -------------------------------------------------------------------------


def _two_hex_connectivity():
    # Two HEX8 elements sharing the face of nodes 4..7.
    return np.array([[0, 4, 5, 1, 3, 7, 6, 2], [4, 8, 9, 5, 7, 11, 10, 6]])


def _three_triangle_fan():
    # Three triangles around centre node 0; node 0 is shared by all three pieces.
    return np.array([[0, 1, 2], [0, 2, 3], [0, 3, 1]]), np.array([5, 2, 9])


def _assert_exchange_consistent(pieces):
    for sharer in pieces.values():
        for owner_label, ghost_rows in sharer.ghost_rows_by_owner.items():
            owner = pieces[owner_label]
            owned_rows = owner.owned_rows_by_peer[sharer.label]
            sent = owner.node_ids[owned_rows]
            received = sharer.node_ids[ghost_rows]
            np.testing.assert_array_equal(sent, received)
            assert np.all(np.diff(sent) > 0), "rows must follow ascending global ID"
            assert np.all(owner.node_owners[owned_rows] == owner.label)
            assert np.all(sharer.node_owners[ghost_rows] == owner.label)
    for piece in pieces.values():
        assert set(piece.owned_rows_by_peer) == {
            label for label, other in pieces.items() if piece.label in other.ghost_rows_by_owner
        }


def test_node_partition_two_hex8_lowest_label_owns_the_shared_face():
    pieces = NodePartition.from_element_labels(_two_hex_connectivity(), [17, 3])
    assert list(pieces) == [3, 17]
    high, low = pieces[17], pieces[3]
    np.testing.assert_array_equal(high.element_ids, [0])
    np.testing.assert_array_equal(low.element_ids, [1])
    np.testing.assert_array_equal(high.node_ids, np.arange(8))
    np.testing.assert_array_equal(low.node_ids, np.arange(4, 12))
    assert low.owned_mask.all()
    np.testing.assert_array_equal(np.flatnonzero(~high.owned_mask), [4, 5, 6, 7])
    np.testing.assert_array_equal(high.ghost_rows_by_owner[3], [4, 5, 6, 7])
    np.testing.assert_array_equal(low.owned_rows_by_peer[17], [0, 1, 2, 3])
    assert high.owned_rows_by_peer == {}
    assert low.ghost_rows_by_owner == {}
    np.testing.assert_array_equal(high.node_ids[high.connectivity], _two_hex_connectivity()[:1])
    np.testing.assert_array_equal(low.node_ids[low.connectivity], _two_hex_connectivity()[1:])
    _assert_exchange_consistent(pieces)


def test_node_partition_two_hex8_higher_rank_owns_the_shared_face():
    # Rank 0 holds label 17 and rank 1 holds label 3, so rank 1 owns the face.
    pieces = NodePartition.from_element_labels(_two_hex_connectivity(), [17, 3])
    ranks = rank_of_labels([17, 3])
    owned0, ghosts0 = pieces[17].rows_by_rank(ranks)
    owned1, ghosts1 = pieces[3].rows_by_rank(ranks)
    assert owned0 == {}
    np.testing.assert_array_equal(ghosts0[1], [4, 5, 6, 7])
    np.testing.assert_array_equal(owned1[0], [0, 1, 2, 3])
    assert ghosts1 == {}


def test_node_partition_node_shared_by_three_pieces():
    conn, labels = _three_triangle_fan()
    pieces = NodePartition.from_element_labels(conn, labels)
    assert list(pieces) == [2, 5, 9]
    owners = {
        int(node): int(owner)
        for piece in pieces.values()
        for node, owner in zip(piece.node_ids, piece.node_owners)
    }
    assert owners == {0: 2, 1: 5, 2: 2, 3: 2}
    assert pieces[2].owned_mask.all()
    assert set(pieces[2].owned_rows_by_peer) == {5, 9}
    np.testing.assert_array_equal(pieces[2].node_ids[pieces[2].owned_rows_by_peer[5]], [0, 2])
    np.testing.assert_array_equal(pieces[2].node_ids[pieces[2].owned_rows_by_peer[9]], [0, 3])
    np.testing.assert_array_equal(pieces[5].node_ids[pieces[5].owned_rows_by_peer[9]], [1])
    assert set(pieces[9].ghost_rows_by_owner) == {2, 5}
    assert pieces[9].peers == (2, 5)
    _assert_exchange_consistent(pieces)


def test_node_partition_rows_follow_global_id_with_scrambled_connectivity():
    # Two strips of quads whose connectivity lists node IDs out of order.
    rng = np.random.default_rng(7)
    nx, ny = 6, 3
    node = np.arange((nx + 1) * (ny + 1)).reshape(nx + 1, ny + 1)
    perm = rng.permutation(node.size)
    conn = np.array(
        [
            perm[[node[i, j], node[i + 1, j], node[i + 1, j + 1], node[i, j + 1]]]
            for i in range(nx)
            for j in range(ny)
        ]
    )
    labels = np.array([[4, 1, 8][min(i // 2, 2)] for i in range(nx) for _ in range(ny)])
    pieces = NodePartition.from_element_labels(conn, labels, num_nodes=node.size)
    for piece in pieces.values():
        assert np.all(np.diff(piece.node_ids) > 0)
        for rows in (*piece.owned_rows_by_peer.values(), *piece.ghost_rows_by_owner.values()):
            assert np.all(np.diff(rows) > 0)
    _assert_exchange_consistent(pieces)


def test_node_partition_labels_permuted_against_rank_order():
    conn, labels = _three_triangle_fan()
    pieces = NodePartition.from_element_labels(conn, labels)
    ranks = rank_of_labels([9, 5, 2])  # rank 0 holds the highest label
    assert ranks == {9: 0, 5: 1, 2: 2}
    owned, ghosts = pieces[2].rows_by_rank(ranks)
    assert list(owned) == [0, 1]
    np.testing.assert_array_equal(owned[0], pieces[2].owned_rows_by_peer[9])
    np.testing.assert_array_equal(owned[1], pieces[2].owned_rows_by_peer[5])
    assert ghosts == {}
    owned, ghosts = pieces[9].rows_by_rank(ranks)
    assert owned == {}
    assert list(ghosts) == [1, 2]
    np.testing.assert_array_equal(ghosts[2], pieces[9].ghost_rows_by_owner[2])


def test_rank_of_labels_rejects_repeated_labels():
    with pytest.raises(ValueError, match="distinct"):
        rank_of_labels([3, 17, 3])


def test_rows_by_rank_rejects_a_peer_without_a_rank():
    pieces = NodePartition.from_element_labels(*_three_triangle_fan())
    with pytest.raises(ValueError, match="no rank"):
        pieces[9].rows_by_rank({9: 0, 2: 1})


@pytest.mark.parametrize(
    ("conn", "labels", "kwargs"),
    [
        (np.zeros((0, 8), dtype=int), [], {}),
        (np.array([[0, 1, 2]]), [0, 1], {}),
        (np.array([[0, -1, 2]]), [0], {}),
        (np.array([[0, 1, 2]]), [-1], {}),
        (np.array([[0.0, 1.0, 2.0]]), [0], {}),
        (np.array([[0, 1, 5]]), [0], {"num_nodes": 5}),
    ],
)
def test_from_element_labels_rejects_bad_input(conn, labels, kwargs):
    with pytest.raises(ValueError):
        NodePartition.from_element_labels(conn, np.asarray(labels, dtype=int), **kwargs)


def test_node_partition_constructor_rejects_inconsistent_rows():
    with pytest.raises(ValueError, match="strictly increasing"):
        NodePartition(0, np.array([2, 1]), np.array([0, 0]))
    with pytest.raises(ValueError, match="ghost list"):
        NodePartition(0, np.array([1, 2]), np.array([0, 1]))
    with pytest.raises(ValueError, match="does not own"):
        NodePartition(0, np.array([1, 2]), np.array([0, 1]), {3: np.array([1])}, {1: np.array([1])})
    with pytest.raises(ValueError, match="strictly increasing"):
        NodePartition(0, np.array([1, 2, 3]), np.array([1, 1, 0]), {}, {1: np.array([1, 0])})
