"""Centroid-slab decomposition: equal counts, slab order, determinism and unique ownership."""

from __future__ import annotations

import numpy as np
import pytest
from _helpers.parallel_programs import box_mesh

from tifem.parallel.decomposition import (
    centroid_slab,
    centroid_slab_labels,
    check_unique_element_ownership,
    element_centroids,
    resolve_axis,
)


@pytest.mark.parametrize(("size", "counts"), [(1, [60]), (3, [20] * 3), (7, [9] * 4 + [8] * 3)])
def test_groups_have_equal_counts_with_the_remainder_first(size, counts):
    points, conn = box_mesh(3, 4, 5)
    labels, _ = centroid_slab_labels(points, conn, size)
    assert np.bincount(labels, minlength=size).tolist() == counts


def test_groups_are_slabs_along_the_axis():
    points, conn = box_mesh(4, 3, 7, spacing=(1.0, 1.0, 0.3))
    labels, axis = centroid_slab_labels(points, conn, 4, "x")
    assert axis == 0
    centroid = element_centroids(points, conn)[:, axis]
    for rank in range(3):
        assert centroid[labels == rank].max() <= centroid[labels == rank + 1].min()


def test_auto_takes_the_longest_extent_and_names_are_honoured():
    points, _ = box_mesh(2, 5, 3, spacing=(1.0, 1.0, 1.0))
    assert resolve_axis(points, "auto") == 1
    cube, _ = box_mesh(2, 2, 2)
    assert resolve_axis(cube, "auto") == 0  # equal extents: the first
    assert [resolve_axis(points, a) for a in ("x", "y", "z")] == [0, 1, 2]
    with pytest.raises(ValueError, match="axis"):
        resolve_axis(points, "w")


def test_the_cut_does_not_depend_on_element_order():
    points, conn = box_mesh(5, 3, 2)
    labels, _ = centroid_slab_labels(points, conn, 4)
    rng = np.random.default_rng(3)
    perm = rng.permutation(len(conn))
    shuffled, _ = centroid_slab_labels(points, conn[perm], 4)
    # Element perm[i] of the original mesh is row i of the shuffled one. Ties along x are broken
    # by y and z, so only elements with the same centroid could swap, and there are none.
    assert np.array_equal(shuffled, labels[perm])
    again, _ = centroid_slab_labels(points, conn, 4)
    assert np.array_equal(again, labels)


def test_pieces_own_every_element_once_and_every_node_once():
    points, conn = box_mesh(6, 2, 3)
    slab = centroid_slab(points, conn, 3)
    assert slab.size == 3 and slab.axis == 0
    elements = np.concatenate([p.element_ids for p in slab.pieces.values()])
    assert np.array_equal(np.sort(elements), np.arange(len(conn)))
    owners = np.full(len(points), -1)
    for rank, piece in slab.pieces.items():
        assert np.array_equal(piece.node_ids[piece.connectivity], conn[piece.element_ids])
        owned = piece.node_ids[piece.owned_mask]
        assert np.all(owners[owned] == -1)
        owners[owned] = rank
        # A node on a cut belongs to the lower rank.
        assert np.all(piece.node_owners <= rank)
    assert np.all(owners >= 0)


def test_unique_ownership_check_reports_a_repeated_element():
    points, conn = box_mesh(2, 1, 1)
    slab = centroid_slab(points, conn, 2)
    check_unique_element_ownership(slab.pieces, 2)
    with pytest.raises(ValueError, match="1 element\\(s\\) in more than one piece, 1 in none"):
        check_unique_element_ownership({0: slab.pieces[0], 1: slab.pieces[0]}, 2)


def test_invalid_inputs_are_refused():
    points, conn = box_mesh(2, 1, 1)
    with pytest.raises(ValueError, match="some ranks would hold none"):
        centroid_slab(points, conn, 3)
    with pytest.raises(ValueError, match="eight integer node IDs"):
        centroid_slab(points, conn[:, :4], 1)
    with pytest.raises(ValueError, match="out-of-range"):
        centroid_slab(points[:4], conn, 1)
    with pytest.raises(ValueError, match="positive integer"):
        centroid_slab(points, conn, 0)
