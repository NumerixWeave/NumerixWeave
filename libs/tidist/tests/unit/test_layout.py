"""Field layouts of ``tidist.layout``: owned boxes and rows, ghost and padding extents, global
IDs, ownership masks and the index limits checked before anything is allocated."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from tidist.layout import (
    INT32_MAX,
    INT64_MAX,
    LayoutLimitError,
    NodeLayout,
    SlabLayout,
    plan_signature,
)
from tidist.partition import NodePartition, SlabPartition
from tidist.schedule import plan_nodes, plan_slab


def _slab_cases():
    """Every small uneven slab cut: extents 1..9, every rank count, every admissible halo."""
    for extent in range(1, 10):
        for size in range(1, extent + 1):
            for halo in range(0, min(2, extent // size) + 1):
                for periodic in (False, True):
                    yield extent, size, halo, periodic


def _reference_global_ids(partition, rank, trailing):
    """Global flat index of every storage point of ``rank``, by brute force; -1 where none.

    Written from the slab rule alone (owned planes ``[start, stop)`` stored after ``halo``
    ghost planes, padding last), without the layout's stride arithmetic.
    """
    axis = partition.axis
    start, stop = partition.owned_range(rank)
    n, h, extent = stop - start, partition.halo, partition.extent
    shape = (*partition.storage_shape, *trailing)
    global_shape = (*partition.shape, *trailing)
    ids = np.full(shape, -1, dtype=np.int64)
    for index in itertools.product(*(range(s) for s in shape)):
        s = index[axis]
        if s >= n + 2 * h:
            continue  # padding
        g = s - h + start
        if partition.periodic:
            g %= extent
        elif not 0 <= g < extent:
            continue  # a ghost plane beyond a domain edge
        point = list(index)
        point[axis] = g
        ids[index] = np.ravel_multi_index(tuple(point), global_shape)
    return ids.reshape(-1)


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize(("extent", "size", "halo", "periodic"), list(_slab_cases()))
def test_slab_layouts_of_every_uneven_cut_tile_the_grid_once(extent, size, halo, periodic, axis):
    shape = (extent, 2) if axis == 0 else (2, extent)
    partition = SlabPartition(shape, size, axis=axis, halo=halo, periodic=periodic)
    trailing = (3,) if extent % 2 else ()
    owned_ids = []
    for rank in range(size):
        layout = partition.layout(
            "point", (), np.float64, topology=None, rank=rank, trailing=trailing
        )
        assert isinstance(layout, SlabLayout)
        assert layout.axis == axis
        start, stop = partition.owned_range(rank)
        n = stop - start
        assert layout.owned_range == (start, stop)
        assert layout.owned_storage == (halo, halo + n)
        assert layout.ghost_extents == (halo, halo)
        assert layout.padding == partition.storage_extent - n - 2 * halo
        assert layout.field_shape == (*partition.storage_shape, *trailing)
        assert layout.global_shape == (*shape, *trailing)
        assert layout.owned_mask.tolist() == [
            halo <= s < halo + n for s in range(len(layout.owned_mask))
        ]
        everything = np.arange(math.prod(layout.field_shape), dtype=np.int64)
        got = layout.global_ids(everything)
        assert got.dtype == np.int64
        reference = _reference_global_ids(partition, rank, trailing)
        assert got.tolist() == reference.tolist()
        # Owned points from the reference: storage index along the cut axis in [h, h + n).
        along = np.indices(layout.field_shape)[axis].reshape(-1)
        owned = np.flatnonzero((along >= halo) & (along < halo + n))
        assert sorted(layout.owned_points().tolist()) == owned.tolist()
        owned_ids.append(reference[owned])
    combined = np.sort(np.concatenate(owned_ids))
    assert combined.tolist() == list(range(extent * 2 * math.prod(trailing)))


def test_a_negative_cut_axis_is_the_last_grid_axis_not_a_trailing_one():
    partition = SlabPartition((3, 7), 2, axis=-1, halo=1)
    layout = partition.layout("point", (), np.float64, rank=1, trailing=(2,))
    assert layout.axis == 1 and layout.field_shape == (3, partition.storage_extent, 2)
    reference = _reference_global_ids(partition, 1, (2,))
    assert layout.global_ids(np.arange(layout.num_points)).tolist() == reference.tolist()


def test_slab_global_ids_are_computed_only_for_the_requested_points():
    partition = SlabPartition((10, 4), 3, halo=1, periodic=True)
    layout = partition.layout("point", (3,), np.float64, topology=None, rank=2)
    # Rank 2 owns planes 7..9; storage plane 0 is the lower ghost (global plane 6), storage
    # plane 4 the upper ghost, which wraps to global plane 0.
    rows = np.array([0 * 4 + 1, 4 * 4 + 3, 1 * 4 + 0])
    assert layout.global_ids(rows).tolist() == [6 * 4 + 1, 0 * 4 + 3, 7 * 4 + 0]
    with pytest.raises(ValueError):
        layout.global_ids(np.array([layout.num_points]))


def test_slab_topology_overrides_the_partition_periodicity_per_field():
    partition = SlabPartition((6,), 2, halo=1, periodic=False)
    bounded = partition.layout("point", (), np.float64, topology=None, rank=0)
    periodic = partition.layout("point", (), np.float64, topology="periodic", rank=0)
    assert bounded.topology == "bounded" and periodic.topology == "periodic"
    assert bounded.global_ids(np.array([0])).tolist() == [-1]
    assert periodic.global_ids(np.array([0])).tolist() == [5]
    assert bounded.key != periodic.key
    again = SlabPartition((6,), 2, halo=1, periodic=True).layout(
        "point", (), np.float64, topology="bounded", rank=0
    )
    assert again.global_ids(np.array([0])).tolist() == [-1]


def test_slab_layout_keys_pool_by_layout_but_not_by_rank():
    partition = SlabPartition((9, 4), 3, halo=1)
    keys = {
        rank: partition.layout("point", (3,), np.float64, topology=None, rank=rank).key
        for rank in range(3)
    }
    assert len(set(keys.values())) == 1
    variants = [
        partition.layout("point", (3,), np.float32, topology=None, rank=0),
        partition.layout("point", (3, 3), np.float64, topology=None, rank=0),
        partition.layout("point", (3,), np.float64, topology=None, rank=0, trailing=(2,)),
        partition.layout("point", (3,), np.float64, topology="periodic", rank=0),
    ]
    assert len({v.key for v in variants} | {keys[0]}) == 5


def test_global_ids_above_the_int32_range_stay_exact_in_int64():
    partition = SlabPartition((4, 2**30), 4, halo=0)
    layout = partition.layout("point", (), np.float64, topology=None, rank=3)
    last = layout.global_ids(np.array([2**30 - 1]))
    assert last.tolist() == [4 * 2**30 - 1]


# --- node layouts ------------------------------------------------------------------------------

#   6 --- 7 --- 8        e2 label 5   e3 label 2
#   |  e2 |  e3 |        e0 label 7   e1 label 2
#   3 --- 4 --- 5        Node 4 is touched by all three labels and owned by label 2 only.
#   |  e0 |  e1 |
#   0 --- 1 --- 2
QUADS = np.array([[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]])
QUAD_LABELS = np.array([7, 2, 5, 2])


def test_node_layouts_with_noncontiguous_labels_give_each_node_one_owner():
    pieces = NodePartition.from_element_labels(QUADS, QUAD_LABELS)
    assert sorted(pieces) == [2, 5, 7]
    owned_ids, holders = [], {}
    for label, piece in pieces.items():
        layout = piece.layout("node", (3,), np.float64, topology=None)
        assert isinstance(layout, NodeLayout)
        assert layout.label == label
        assert layout.field_shape == (piece.num_nodes,)
        assert layout.owned_mask.tolist() == (piece.node_owners == label).tolist()
        assert layout.owned_rows.tolist() == np.flatnonzero(piece.node_owners == label).tolist()
        assert sorted([*layout.owned_rows, *layout.ghost_rows]) == list(range(piece.num_nodes))
        gids = layout.global_ids(np.arange(piece.num_nodes))
        assert gids.dtype == np.int64 and gids.tolist() == piece.node_ids.tolist()
        owned_ids.extend(layout.global_ids(layout.owned_rows).tolist())
        for gid in gids.tolist():
            holders.setdefault(gid, []).append(label)
    assert sorted(owned_ids) == list(range(9))  # every node exactly once
    assert sorted(holders[4]) == [2, 5, 7]  # the three-way shared node
    owners_of_4 = []
    for label, piece in pieces.items():
        layout = piece.layout("node", (), np.float64, topology=None)
        if 4 in layout.global_ids(layout.owned_rows).tolist():
            owners_of_4.append(label)
    assert owners_of_4 == [2]


def test_node_layout_staging_counts_every_peer_message_per_direction():
    pieces = NodePartition.from_element_labels(QUADS, QUAD_LABELS)
    layout = pieces[2].layout("node", (3, 3), np.float64, topology=None)
    sent = sum(len(rows) for rows in pieces[2].owned_rows_by_peer.values()) * 9
    received = sum(len(rows) for rows in pieces[2].ghost_rows_by_owner.values()) * 9
    staging = layout.staging_elements()
    assert staging == {
        ("refresh", "send"): sent,
        ("refresh", "receive"): received,
        ("assemble", "send"): received,
        ("assemble", "receive"): sent,
    }
    peers = len(pieces[2].owned_rows_by_peer) + len(pieces[2].ghost_rows_by_owner)
    with_words = layout.staging_elements(check=True)
    assert sum(with_words.values()) - sum(staging.values()) == 2 * peers


def test_node_layout_global_ids_refuse_rows_outside_the_piece():
    piece = NodePartition.from_element_labels(QUADS, QUAD_LABELS)[5]
    layout = piece.layout("node", (), np.int32, topology=None)
    with pytest.raises(ValueError):
        layout.global_ids(np.array([piece.num_nodes]))
    with pytest.raises(ValueError):
        layout.global_ids(np.array([-1]))


# --- limits ------------------------------------------------------------------------------------


def _limit(error: pytest.ExceptionInfo) -> str:
    return error.value.limit


def test_padded_stencil_volume_is_refused_one_point_past_int32():
    SlabPartition((1, INT32_MAX), 1, halo=0).layout("point", (), np.float32, topology=None, rank=0)
    with pytest.raises(LayoutLimitError) as error:
        SlabPartition((1, INT32_MAX + 1), 1, halo=0).layout(
            "point", (), np.float32, topology=None, rank=0
        )
    assert _limit(error) == "storage_points"


def test_padding_and_halo_count_towards_the_stencil_volume():
    # Five planes over two ranks: rank 1 owns two, stores two halo planes and one padding
    # plane, so its storage is 5 planes. With 4 planes it would fit at the larger width.
    width = INT32_MAX // 5
    fits = SlabPartition((5, width), 2, halo=1).layout("point", (), np.float32, rank=1)
    assert fits.padding == 1 and fits.num_points == 5 * width <= INT32_MAX
    assert 4 * (width + 1) <= INT32_MAX < 5 * (width + 1)
    with pytest.raises(LayoutLimitError) as error:
        SlabPartition((5, width + 1), 2, halo=1).layout("point", (), np.float32, rank=1)
    assert _limit(error) == "storage_points"


@pytest.mark.parametrize(
    ("components", "points"), [((2,), INT32_MAX // 2), ((3, 3), INT32_MAX // 9)]
)
def test_component_products_are_refused_one_element_past_int32(components, points):
    width = math.prod(components)
    SlabPartition((1, points), 1, halo=0).layout(
        "point", components, np.float32, topology=None, rank=0
    )
    with pytest.raises(LayoutLimitError) as error:
        SlabPartition((1, points + 1), 1, halo=0).layout(
            "point", components, np.float32, topology=None, rank=0
        )
    assert _limit(error) == "flat_elements"
    assert (points + 1) * width > INT32_MAX >= points * width


def test_trailing_axes_count_towards_the_storage_volume_and_the_flat_index():
    partition = SlabPartition((1, 2**15), 1, halo=0)
    partition.layout("point", (), np.float64, topology=None, rank=0, trailing=(2**16 - 1,))
    with pytest.raises(LayoutLimitError) as error:
        partition.layout("point", (), np.float64, topology=None, rank=0, trailing=(2**16,))
    assert _limit(error) == "storage_points"
    with pytest.raises(LayoutLimitError) as error:
        partition.layout("point", (2,), np.float64, rank=0, trailing=(2**15,))
    assert _limit(error) == "flat_elements"


def _star() -> dict:
    """Node 0 alone in three one-node elements: owned by label 0, ghosted by labels 1 and 2."""
    return NodePartition.from_element_labels(np.zeros((3, 1), dtype=np.int64), np.array([0, 1, 2]))


def test_per_direction_staging_is_refused_one_element_past_int32():
    pieces = _star()
    # The owner sends its one row to each of two peers: 2 * width elements in one direction,
    # while its field holds width elements.
    width = INT32_MAX // 2
    layout = pieces[0].layout("node", (width,), np.float32, topology=None)
    assert layout.staging_elements()[("refresh", "send")] == 2 * width
    with pytest.raises(LayoutLimitError) as error:
        pieces[0].layout("node", (width + 1,), np.float32, topology=None)
    assert _limit(error) == "staging"
    # A ghost piece receives one row: within range at the same width.
    pieces[1].layout("node", (width + 1,), np.float32, topology=None)
    with pytest.raises(LayoutLimitError) as error:
        layout.check_limits(check=True)  # the sequence words push it past
    assert _limit(error) == "staging"


def test_node_flat_index_counts_rows_times_components():
    (piece,) = NodePartition.from_element_labels(np.array([[0, 1]]), np.array([4])).values()
    piece.layout("node", (INT32_MAX // 2,), np.float32, topology=None)
    with pytest.raises(LayoutLimitError) as error:
        piece.layout("node", (INT32_MAX // 2 + 1,), np.float32, topology=None)
    assert _limit(error) == "flat_elements"


# --- refusals ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kwargs", "error"),
    [
        ({"entity": "node"}, ValueError),
        ({"components": (0,)}, ValueError),
        ({"components": (2, 2, 2)}, ValueError),
        ({"dtype": np.complex128}, ValueError),
        ({"topology": "twisted"}, ValueError),
        ({"trailing": (0,)}, ValueError),
        ({"rank": 3}, ValueError),
    ],
)
def test_slab_layout_refusals(kwargs, error):
    args = {"entity": "point", "components": (), "dtype": np.float64, "topology": None, "rank": 0}
    args.update(kwargs)
    partition = SlabPartition((6, 2), 3, halo=1)
    with pytest.raises(error):
        partition.layout(args.pop("entity"), args.pop("components"), args.pop("dtype"), **args)


@pytest.mark.parametrize(
    ("entity", "topology"), [("point", None), ("node", "periodic"), ("element", None)]
)
def test_node_layout_refusals(entity, topology):
    piece = NodePartition.from_element_labels(QUADS, QUAD_LABELS)[2]
    with pytest.raises(ValueError):
        piece.layout(entity, (), np.float64, topology=topology)


def test_a_ghost_piece_receive_is_refused_one_element_past_int32():
    ghost = _star()[1]  # one row, received from the owner
    layout = ghost.layout("node", (INT32_MAX,), np.float32)
    assert layout.staging_elements()[("refresh", "receive")] == INT32_MAX
    with pytest.raises(LayoutLimitError) as error:
        layout.check_limits(check=True)
    assert _limit(error) == "staging"


class _HugePiece:
    """A stand-in piece with 2**31 rows, to reach the local-row limit without allocating."""

    def __init__(self):
        self.label = 0
        self.num_nodes = INT32_MAX + 1
        self.owned_rows_by_peer = {}
        self.ghost_rows_by_owner = {}


def test_local_rows_are_refused_one_row_past_int32():
    with pytest.raises(LayoutLimitError) as error:
        NodeLayout(
            entity="node", components=(), dtype=np.float32, topology="mesh", piece=_HugePiece()
        )
    assert _limit(error) == "local_rows"


def test_global_ids_are_refused_past_int64():
    # One plane per rank keeps every rank's storage at one point while the global grid of
    # 2**62 planes times 3 components passes the int64 range; 2**61 planes times 3 fits.
    def layout(extent):
        partition = SlabPartition((extent, 1), extent, halo=0)
        return SlabLayout(
            entity="point",
            components=(3,),
            dtype=np.float64,
            topology="bounded",
            partition=partition,
            rank=extent - 1,
        )

    assert layout(2**61).global_ids(np.array([0])).tolist() == [2**61 - 1]
    assert 3 * 2**62 > INT64_MAX >= 3 * 2**61
    with pytest.raises(LayoutLimitError) as error:
        layout(2**62)
    assert _limit(error) == "global_ids"


def test_unsigned_node_ids_that_would_wrap_are_refused():
    ids = np.array([1, 2**63 + 5], dtype=np.uint64)
    with pytest.raises(ValueError, match="int64"):
        NodePartition(label=0, node_ids=ids, node_owners=np.zeros(2, dtype=np.int64))
    conn = np.array([[0, 2**63]], dtype=np.uint64)
    with pytest.raises(ValueError, match="int64"):
        NodePartition.from_element_labels(conn, np.array([0]))


def test_a_stencil_map_is_refused_one_entry_past_int32():
    layout = SlabPartition((1, INT32_MAX // 7), 1, halo=0).layout("point", (), np.float32, rank=0)
    layout.check_stencil_map(7)
    with pytest.raises(LayoutLimitError) as error:
        layout.check_stencil_map(8)
    assert _limit(error) == "stencil_map"
    with pytest.raises(ValueError):
        layout.check_stencil_map(0)


@pytest.mark.parametrize("bad", [True, 1.0, -1])
def test_a_rank_must_be_a_plain_non_negative_int(bad):
    with pytest.raises(ValueError):
        SlabPartition((6, 2), 3, halo=1).layout("point", (), np.float64, rank=bad)


@pytest.mark.parametrize("bad", [True, 2.0])
def test_trailing_extents_must_be_plain_ints(bad):
    with pytest.raises(ValueError):
        SlabPartition((6, 2), 3, halo=1).layout("point", (), np.float64, rank=0, trailing=(bad,))


# --- keys and signatures -----------------------------------------------------------------------


def test_a_rebuilt_piece_keeps_its_key_and_a_different_piece_does_not():
    first = NodePartition.from_element_labels(QUADS, QUAD_LABELS)
    again = NodePartition.from_element_labels(QUADS, QUAD_LABELS)
    for label in first:
        a = first[label].layout("node", (3,), np.float64)
        b = again[label].layout("node", (3,), np.float64)
        assert first[label] is not again[label] and a.key == b.key
    keys = {first[label].layout("node", (3,), np.float64).key for label in first}
    assert len(keys) == 3
    other = NodePartition.from_element_labels(QUADS, np.array([7, 2, 5, 5]))
    assert (
        other[5].layout("node", (3,), np.float64).key
        != first[5].layout("node", (3,), np.float64).key
    )


@pytest.mark.parametrize("check", [False, True])
def test_node_transfer_signatures_match_the_plans_the_layouts_make(check):
    pieces = NodePartition.from_element_labels(QUADS, QUAD_LABELS)
    rank_of = {7: 0, 2: 1, 5: 2}
    for label, piece in pieces.items():
        layout = piece.layout("node", (3,), np.float64)
        plan = plan_nodes(piece, rank_of[label], 3, 4, rank_of, components=(3,), check=check)
        assert layout.transfer_signature(check=check, rank_of_label=rank_of) == plan_signature(plan)
    with pytest.raises(ValueError, match="label-to-rank"):
        pieces[7].layout("node", (3,), np.float64).transfer_signature()


def _digest_of(values):
    import hashlib

    data = np.ascontiguousarray(values, dtype="<i8").tobytes()
    return hashlib.blake2b(data, digest_size=12).hexdigest()


@pytest.mark.parametrize("check", [False, True])
def test_slab_transfer_signature_is_the_hand_written_message_map(check):
    # Shape (7, 3) cut along axis 0 into 3 ranks, halo 1, periodic: rank 1 owns planes
    # [3, 5) and stores [ghost, 3, 4, ghost] plus one padding plane, since rank 0 owns three.
    # It sends plane 3 to rank 0 from its lower side (channel 0) and plane 4 to rank 2 from
    # its upper side (channel 1); its lower ghost (plane 2) arrives from rank 0 on channel 1,
    # its upper ghost (plane 5) from rank 2 on channel 0.
    partition = SlabPartition((7, 3), 3, halo=1, periodic=True)
    layout = partition.layout("point", (2,), np.float32, rank=1)
    assert partition.owned_range(1) == (3, 5)
    width = 3 * 2  # one plane: three points of two components
    expected = {
        "kind": "planes",
        "dtype": np.dtype(np.float32).str,
        "components": (2,),
        "field_shape": (5, 3),
        "axis": 0,
        "check": check,
        "extra": 1 if check else 0,
        "passes": {
            "refresh": (
                sorted([(0, 0, 1, width, _digest_of([3])), (2, 1, 1, width, _digest_of([4]))]),
                sorted([(0, 1, 1, width, _digest_of([2])), (2, 0, 1, width, _digest_of([5]))]),
            )
        },
    }
    assert layout.transfer_signature(check=check) == expected
    plan = plan_slab(partition, 1, 9, components=(2,), dtype=np.float32, check=check)
    assert plan_signature(plan) == expected
    bounded = SlabPartition((7, 3), 3, halo=1).layout("point", (2,), np.float32, rank=0)
    periodic = partition.layout("point", (2,), np.float32, rank=0)
    assert bounded.transfer_signature() != periodic.transfer_signature()


def _two_node_piece(node_ids, owned_rows_by_peer):
    return NodePartition(
        label=0,
        node_ids=np.asarray(node_ids),
        node_owners=np.zeros(len(node_ids), dtype=np.int64),
        owned_rows_by_peer={p: np.asarray(r) for p, r in owned_rows_by_peer.items()},
    )


def test_a_node_signature_tells_the_rows_a_node_is_sent_from():
    # Both pieces send node 10 to peer 1, from row 0 in the first and from row 1 in the
    # second: a schedule of the first would send the second piece's node 5.
    first = _two_node_piece([10, 20], {1: [0]}).layout("node", (), np.float64)
    second = _two_node_piece([5, 10], {1: [1]}).layout("node", (), np.float64)
    rank_of = {0: 0, 1: 1}
    plan = plan_nodes(first.piece, 0, 2, 0, rank_of)
    assert first.transfer_signature(rank_of_label=rank_of) == plan_signature(plan)
    assert second.transfer_signature(rank_of_label=rank_of) != plan_signature(plan)


def test_a_node_signature_tells_which_peer_gets_which_node():
    first = _two_node_piece([10, 20], {1: [0], 2: [1]}).layout("node", (), np.float64)
    swapped = _two_node_piece([10, 20], {1: [1], 2: [0]}).layout("node", (), np.float64)
    rank_of = {0: 0, 1: 1, 2: 2}
    plan = plan_nodes(first.piece, 0, 3, 0, rank_of)
    assert swapped.transfer_signature(rank_of_label=rank_of) != plan_signature(plan)
    # The same piece with its peers on other ranks is another schedule as well.
    moved = {0: 0, 1: 2, 2: 1}
    assert first.transfer_signature(rank_of_label=moved) != plan_signature(plan)


def test_structure_keys_are_length_prefixed():
    # Without length prefixes, an empty piece with empty row lists for peers 1000 and 2000
    # hashed the same bytes as a one-node piece whose ID and owner spell those list headers.
    a_bytes, b_bytes = b"o1000:0;", b"o2000:0;"
    label = int(np.frombuffer(b_bytes, dtype="<i8")[0])
    empty = NodePartition(
        label=label,
        node_ids=np.empty(0, np.int64),
        node_owners=np.empty(0, np.int64),
        owned_rows_by_peer={1000: np.empty(0, np.int64), 2000: np.empty(0, np.int64)},
    )
    one = NodePartition(
        label=label,
        node_ids=np.frombuffer(a_bytes, dtype="<i8").copy(),
        node_owners=np.array([label]),
    )
    assert empty.layout("node", (), np.float64).key != one.layout("node", (), np.float64).key


def test_a_structure_key_follows_changes_to_the_piece_arrays():
    piece = _two_node_piece([10, 20], {1: [0]})
    layout = piece.layout("node", (), np.float64)
    before = layout.key
    piece.node_ids[1] = 30
    assert layout.key != before


def test_a_plan_keeps_its_rows_when_the_piece_changes_in_place():
    # The plan was made with node 10 sent from row 0. Changing the same piece in place to
    # nodes [5, 10] with the shared row at 1 must not make the plan look like the new
    # piece's: its staging maps still send row 0, now node 5.
    piece = _two_node_piece([10, 20], {1: [0]})
    rank_of = {0: 0, 1: 1}
    plan = plan_nodes(piece, 0, 2, 0, rank_of)
    layout = piece.layout("node", (), np.float64)
    assert layout.transfer_signature(rank_of_label=rank_of) == plan_signature(plan)
    piece.node_ids[:] = [5, 10]
    piece.owned_rows_by_peer[1][0] = 1
    assert layout.transfer_signature(rank_of_label=rank_of) != plan_signature(plan)
    assert plan.passes["refresh"].sends[0].rows.tolist() == [0]
    assert not plan.passes["refresh"].sends[0].rows.flags.writeable
