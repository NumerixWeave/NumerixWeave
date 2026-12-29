"""Box layouts and redistribution plans of all ranks, computed in one process.

No transport and no Taichi field: the plans are host data. What the exchange does with them is
tested on loopback ranks in ``integration/schedule/test_redistribution_ranks.py``.
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import numpy as np
import pytest

import tidist
from tidist.layout import INT32_MAX, LayoutLimitError
from tidist.redistribution import (
    BoxLayout,
    RedistributionError,
    plan_redistribution,
    split_extent,
)
from tidist.requirements import context_capabilities
from tidist.transport import segment_messages

GRIDS = [
    ((7, 5, 4), 2),  # uneven on both cut axes
    ((7, 5, 4), 3),
    ((3, 4, 2), 3),  # one x plane per rank
    ((3, 5, 4), 5),  # ranks without x planes
    ((5, 3, 4), 4),  # a rank without y planes
    ((6, 4, 3), 1),
]


def _transpose(grid, size):
    return (
        BoxLayout.slabs(grid, size, axis=0),
        BoxLayout.slabs(grid, size, axis=1, order=(1, 2, 0)),
    )


def _plans(source, target, **kwargs):
    return [plan_redistribution(source, target, r, **kwargs) for r in range(source.size)]


def test_split_extent_gives_the_first_ranks_the_extra_planes_and_the_last_nothing():
    assert split_extent(7, 3) == ((0, 3), (3, 5), (5, 7))
    assert split_extent(2, 4) == ((0, 1), (1, 2), (2, 2), (2, 2))


@pytest.mark.parametrize(("grid", "size"), GRIDS)
def test_layout_shapes_and_owners_follow_the_boxes(grid, size):
    _, target = _transpose(grid, size)
    for rank in range(size):
        begin, end = split_extent(grid[1], size)[rank]
        assert target.extents(rank) == (grid[0], end - begin, grid[2])
        assert target.storage_shape(rank) == (end - begin, grid[2], grid[0])
    for index in np.ndindex(*grid):
        begin, end = target.boxes[target.owner(index)][1]
        assert begin <= index[1] < end
    with pytest.raises(ValueError, match="outside the grid"):
        target.owner(grid)


@pytest.mark.parametrize(
    ("boxes", "order", "message"),
    [
        ((((0, 3), (0, 2)), ((2, 4), (0, 2))), (0, 1), "overlap"),
        ((((0, 1), (0, 2)), ((2, 4), (0, 2))), (0, 1), "cover 6 of 8"),
        ((((0, 2), (0, 2)), ((2, 5), (0, 2))), (0, 1), "not inside"),
        ((((0, 2), (0, 2)), ((2, 4), (0, 2))), (0, 0), "permutation"),
        ((((0, 2),), ((2, 4),)), (0, 1), "axes"),
    ],
)
def test_layouts_that_do_not_tile_the_grid_are_refused(boxes, order, message):
    with pytest.raises(ValueError, match=message):
        BoxLayout((4, 2), boxes, order)


@pytest.mark.parametrize(("grid", "size"), GRIDS)
def test_every_point_arrives_once_and_both_ends_name_the_same_boxes(grid, size):
    source, target = _transpose(grid, size)
    plans = _plans(source, target)
    for direction, held in (("forward", target), ("inverse", source)):
        for plan in plans:
            count = np.zeros(grid, dtype=int)
            blocks = plan.recvs(direction)
            assert [b.peer for b in blocks] == sorted({b.peer for b in blocks} - {plan.rank})
            for b in blocks:
                mine = [s for s in plans[b.peer].sends(direction) if s.peer == plan.rank]
                assert [(s.begin, s.end, s.points) for s in mine] == [(b.begin, b.end, b.points)]
            for b in (*blocks, *([plan.self_block] if plan.self_block else [])):
                count[tuple(slice(p, q) for p, q in zip(b.begin, b.end, strict=True))] += 1
            want = np.zeros(grid, dtype=int)
            want[tuple(slice(p, q) for p, q in held.boxes[plan.rank])] = 1
            assert np.array_equal(count, want)
            # Nobody sends to a rank that expects nothing from it.
            peers = {b.peer for b in blocks}
            senders = {
                p.rank for p in plans if any(s.peer == plan.rank for s in p.sends(direction))
            }
            assert senders == peers


@pytest.mark.parametrize("check", [False, True])
def test_segments_follow_each_other_without_a_gap_and_fit_the_staging(check):
    for plan in _plans(*_transpose((7, 5, 4), 3), lead=3, trail=2, check=check):
        for blocks in (plan.forward_sends, plan.forward_recvs):
            for leads in (1, 3):
                position = 0
                for block, (peer, offset, count) in zip(
                    blocks, plan.segments(blocks, leads), strict=True
                ):
                    assert (peer, offset) == (block.peer, position)
                    assert count == leads * 2 * block.points + int(check)
                    position += count
                assert position <= plan.staging_elements


def test_the_key_is_the_same_on_every_rank_and_names_every_global_input():
    # The block lists differ between the ranks, so a key made from them would refuse every
    # build on several ranks.
    grid, size = (7, 5, 4), 3
    source, target = _transpose(grid, size)
    base = {
        "lead": 3,
        "trail": 2,
        "dtype": np.float64,
        "check": False,
        "max_staging_elements": 10_000,
        "max_message_bytes": 4096,
    }
    plans = _plans(source, target, **base)
    assert len({p.forward_sends for p in plans}) == size
    assert len({p.key() for p in plans}) == 1
    keys = {plans[0].key()}
    changed = [
        {"lead": 2},
        {"trail": 1},
        {"dtype": np.float32},
        {"check": True},
        {"max_staging_elements": 9_999},
        {"max_message_bytes": 4088},
    ]
    keys |= {plan_redistribution(source, target, 0, **{**base, **c}).key() for c in changed}
    other_order = BoxLayout.slabs(grid, size, axis=1, order=(1, 0, 2))
    other_boxes = BoxLayout(grid, (target.boxes[1], target.boxes[0], target.boxes[2]), (1, 2, 0))
    keys |= {plan_redistribution(source, t, 0, **base).key() for t in (other_order, other_boxes)}
    keys.add(plan_redistribution(target, source, 0, **base).key())
    assert len(keys) == 1 + len(changed) + 3


def test_large_grids_are_counted_exactly_and_split_into_equal_rounds():
    source, target = _transpose((4096, 4096, 2049), 4)
    # Each rank keeps a quarter of its 1024 x 4096 x 2049 points.
    remote = 1024 * 3072 * 2049
    with pytest.raises(LayoutLimitError, match="staging") as caught:
        plan_redistribution(source, target, 0, lead=3, trail=2)
    assert caught.value.value == 2 * remote > INT32_MAX
    source, target = _transpose((2048, 2048, 1025), 8)
    remote = 256 * 1792 * 1025
    plans = _plans(source, target, lead=9, trail=2)
    assert {p.lead_per_round for p in plans} == {INT32_MAX // (2 * remote)} == {2}
    assert plans[0].rounds(9) == ((0, 2), (2, 4), (4, 6), (6, 8), (8, 9))
    assert {p.staging_elements for p in plans} == {4 * remote}


def test_rounds_follow_the_most_loaded_rank_on_uneven_slabs():
    # Rank 2 exchanges the fewest points; from its own count alone it would move more channels
    # per round than rank 1 and post another number of messages.
    source, target = _transpose((7, 5, 4), 3)
    plans = _plans(source, target, lead=3, max_staging_elements=100)
    loads = [
        max(sum(b.points for b in blocks) for blocks in (p.forward_sends, p.forward_recvs))
        for p in plans
    ]
    assert 100 // max(loads) < 100 // min(loads)
    assert {p.lead_per_round for p in plans} == {100 // max(loads)}


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"lead": 0}, ValueError),
        ({"lead": 1.5}, TypeError),
        ({"dtype": np.complex128}, ValueError),
        ({"max_staging_elements": INT32_MAX + 1}, ValueError),
        ({"max_message_bytes": 1 << 31}, ValueError),
        ({"max_message_bytes": 4}, ValueError),
        ({"max_staging_elements": 3}, LayoutLimitError),
    ],
)
def test_plans_outside_the_limits_are_refused(change, error):
    with pytest.raises(error):
        plan_redistribution(*_transpose((7, 5, 4), 2), 0, **change)


def test_plans_between_different_grids_are_refused():
    source, _ = _transpose((7, 5, 4), 2)
    for other in (_transpose((7, 5, 3), 2)[1], _transpose((7, 5, 4), 3)[1]):
        with pytest.raises(ValueError, match=r"grids|ranks"):
            plan_redistribution(source, other, 0)


class _Counted:
    """A buffer that only knows its length, so that 5 GiB need no memory."""

    def __init__(self, begin, end):
        self.begin, self.end = begin, end

    def numel(self):
        return self.end - self.begin

    def __getitem__(self, index):
        begin, end, _ = index.indices(self.numel())
        return _Counted(self.begin + begin, self.begin + end)


def test_segments_are_cut_into_bounded_messages_in_ascending_offset():
    gib = 1 << 27  # float64 elements
    buffer = _Counted(0, 5 * gib + 10)
    messages = segment_messages(
        buffer,
        [(1, 0, 5 * gib + 3), (2, 5 * gib + 3, 0), (3, 5 * gib + 3, 7)],
        tag=9,
        itemsize=8,
        max_message_bytes=1 << 30,
    )
    assert [m.peer for m in messages] == [1] * 6 + [3]
    assert {m.tag for m in messages} == {9}
    edges = [(m.buffer.begin, m.buffer.end) for m in messages]
    assert edges[:6] == [(k * gib, min((k + 1) * gib, 5 * gib + 3)) for k in range(6)]
    assert edges[6] == (5 * gib + 3, 5 * gib + 10)
    assert all(a[1] == b[0] for a, b in itertools.pairwise(edges))
    with pytest.raises(ValueError, match="leaves the buffer"):
        segment_messages(buffer, [(1, 0, 6 * gib)], tag=0, itemsize=8, max_message_bytes=8)


def test_one_rank_only_permutes_and_holds_no_buffers():
    grid = (4, 3, 5)
    source, target = _transpose(grid, 1)
    ctx = tidist.serial_context()
    built = ctx.schedules.redistribution(source, target, lead=2, trail=2, label="t")
    full = np.arange(2 * 4 * 3 * 5 * 2, dtype=np.float64).reshape(2, *grid, 2)
    a, b = full.copy(), np.full((2, 3, 5, 4, 2), -1.0)
    bound = built.bind(a, b)
    bound.forward(1)
    assert np.array_equal(b[0], full[0].transpose(1, 2, 0, 3))
    assert (b[1] == -1).all()
    a[:] = 0
    bound.forward()  # zeros
    b[:] = full.transpose(0, 2, 3, 1, 4)
    bound.inverse()
    assert np.array_equal(a, full)
    assert built.staging() == (None, None)
    assert built.staging_bytes() == 0
    assert ctx.schedules.records()[0]["kind"] == "redistribution"
    assert bound.counters()["messages_sent"] == 0
    with pytest.raises(ValueError, match="lead must be"):  # one rank: raised, not aborted
        bound.forward(3)
    built.close()
    with pytest.raises(RedistributionError, match="closed"):
        bound.forward()


def test_storage_that_does_not_fit_is_refused_at_binding():
    source, target = _transpose((4, 3, 5), 1)
    built = tidist.serial_context().schedules.redistribution(source, target)
    a, b = np.zeros((1, 4, 3, 5, 1)), np.zeros((1, 3, 5, 4, 1))
    shared = np.zeros(60)
    for left, right, message in (
        (a, np.zeros((1, 4, 3, 5, 1)), "shape"),
        (a, b.astype(np.float32), "float64 array"),
        (a, np.asfortranarray(np.ones((1, 3, 5, 4, 1))), "C-contiguous"),
        (a, None, "None"),
        (a, [1.0], "NumPy array or a scalar Taichi field"),
        (shared.reshape(1, 4, 3, 5, 1), shared.reshape(1, 3, 5, 4, 1), "share memory"),
    ):
        with pytest.raises(RedistributionError, match=message):
            built.bind(left, right)


def test_a_transport_outside_the_list_is_refused_by_name():
    transport = tidist.serial_context().transport
    transport.name = lambda: "carrier_pigeon"
    factory = tidist.schedule.ScheduleFactory(transport)
    with pytest.raises(RedistributionError, match="'carrier_pigeon' does not carry"):
        factory.redistribution(*_transpose((4, 3, 5), 1))
    assert "redistribution" not in context_capabilities(SimpleNamespace(transport=transport))
    assert "redistribution" in context_capabilities(tidist.serial_context())
