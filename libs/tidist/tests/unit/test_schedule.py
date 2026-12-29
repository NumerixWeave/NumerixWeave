"""Schedule planning and its one-time collective validation, in one process.

Every rank's plan is built here side by side and checked with ``check_descriptors``, the pure
function each rank runs on the gathered descriptions. The one-rank tests run real schedules on
the serial transport through the host-array path, which needs no Taichi.
"""

from __future__ import annotations

import numpy as np
import pytest

import tidist
from tidist.partition import NodePartition, SlabPartition, rank_of_labels
from tidist.schedule import (
    ASSEMBLE,
    REFRESH,
    ScheduleError,
    ScheduleFactory,
    check_descriptors,
    plan_nodes,
    plan_rows,
    plan_slab,
)
from tidist.transport import PHASE_ASSEMBLE, PHASE_REFRESH, SerialTransport, message_tag, split_tag

QUADS = np.array([[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]])
QUAD_LABELS = np.array([7, 2, 5, 2])
RANK_LABELS = [7, 2, 5]


def quad_plans(**kwargs):
    pieces = NodePartition.from_element_labels(QUADS, QUAD_LABELS)
    ranks = rank_of_labels(RANK_LABELS)
    return [
        plan_nodes(pieces[label], rank, 3, 4, ranks, **kwargs)
        for rank, label in enumerate(RANK_LABELS)
    ]


def descriptors(plans):
    return [p.descriptor() for p in plans]


# --- node plans ---------------------------------------------------------------------------------


def test_node_plans_of_every_rank_match_up():
    plans = quad_plans(components=(3,))
    check_descriptors(descriptors(plans))
    rank1 = plans[1]
    assert rank1.peers == (0, 2)
    refresh, assemble = rank1.passes[REFRESH], rank1.passes[ASSEMBLE]
    assert (refresh.op, refresh.phase, assemble.op, assemble.phase) == (
        "overwrite",
        PHASE_REFRESH,
        "add",
        PHASE_ASSEMBLE,
    )
    # Rank 1 owns node 4, shared with ranks 0 and 2: it sends it to both and receives from both.
    node_ids = NodePartition.from_element_labels(QUADS, QUAD_LABELS)[2].node_ids
    sent = {t.peer: node_ids[t.rows].tolist() for t in refresh.sends}
    assert sent == {0: [1, 4], 2: [4, 7]}
    assert [t.peer for t in assemble.recvs] == [0, 2]
    assert all(t.elements == 3 * t.count for t in refresh.sends)
    assert {split_tag(t.tag) for t in refresh.sends} == {(4, 0, PHASE_REFRESH)}
    assert {split_tag(t.tag) for t in assemble.sends} == set()  # rank 1 ghosts nothing


def test_node_plan_rejects_a_label_held_by_another_rank():
    pieces = NodePartition.from_element_labels(QUADS, QUAD_LABELS)
    with pytest.raises(ValueError, match="held by rank"):
        plan_nodes(pieces[7], 1, 3, 0, rank_of_labels(RANK_LABELS))


# --- row plans ----------------------------------------------------------------------------------


def two_rank_rows(**kwargs):
    rank0 = plan_rows(0, 2, 1, 5, {1: [4, 0]}, {1: [2]}, global_ids=[10, 11, 20, 13, 14], **kwargs)
    rank1 = plan_rows(1, 2, 1, 3, {0: [1]}, {0: [2, 0]}, global_ids=[10, 20, 14], **kwargs)
    return rank0, rank1


def test_row_plans_keep_the_given_wire_order():
    rank0, rank1 = two_rank_rows()
    check_descriptors(descriptors([rank0, rank1]))
    assert rank0.passes[REFRESH].sends[0].rows.tolist() == [4, 0]
    assert rank1.passes[REFRESH].recvs[0].rows.tolist() == [2, 0]


def test_a_count_mismatch_is_reported_on_both_sides():
    rank0, _ = two_rank_rows()
    rank1 = plan_rows(1, 2, 1, 3, {0: [1]}, {0: [2]}, global_ids=[10, 20, 14])
    with pytest.raises(ScheduleError, match=r"sends 2 rows .* expects 1"):
        check_descriptors(descriptors([rank0, rank1]))


def test_a_different_global_id_order_is_caught_by_the_hash():
    rank0, _ = two_rank_rows()
    rank1 = plan_rows(1, 2, 1, 3, {0: [1]}, {0: [0, 2]}, global_ids=[10, 20, 14])
    with pytest.raises(ScheduleError, match="global IDs or their order differ"):
        check_descriptors(descriptors([rank0, rank1]))


@pytest.mark.parametrize(
    ("key", "value"),
    [("dtype", np.float32), ("components", (2,)), ("check", True)],
)
def test_ranks_must_agree_on_schedule_wide_properties(key, value):
    rank0, _ = two_rank_rows()
    _, rank1 = two_rank_rows(**{key: value})
    with pytest.raises(ScheduleError, match="disagree on the schedule's"):
        check_descriptors(descriptors([rank0, rank1]))


def test_slab_ranks_must_agree_on_the_storage_shape_and_the_axis():
    # Transposed transverse extents carry the same row size; only the shape tells them apart.
    rank0 = plan_slab(SlabPartition((4, 2, 3), 2, halo=1), 0, 0)
    rank1 = plan_slab(SlabPartition((4, 3, 2), 2, halo=1), 1, 0)
    assert rank0.row_size == rank1.row_size
    with pytest.raises(ScheduleError, match="disagree on the schedule's field_shape"):
        check_descriptors(descriptors([rank0, rank1]))
    # Same storage shape and row size, different cut axis.
    rank0 = plan_slab(SlabPartition((4, 4), 2, axis=0, halo=1), 0, 0)
    rank1 = plan_slab(SlabPartition((4, 4), 2, axis=1, halo=1), 1, 0)
    assert rank0.field_shape == rank1.field_shape
    with pytest.raises(ScheduleError, match="disagree on the schedule's axis"):
        check_descriptors(descriptors([rank0, rank1]))


def test_row_ranks_may_hold_different_row_counts():
    rank0, rank1 = two_rank_rows()
    assert rank0.field_shape != rank1.field_shape
    check_descriptors(descriptors([rank0, rank1]))


def test_a_send_nobody_receives_is_reported():
    rank0, _ = two_rank_rows()
    rank1 = plan_rows(1, 2, 1, 3, {}, {0: [2, 0]}, global_ids=[10, 20, 14])
    with pytest.raises(ScheduleError, match="received but never sent"):
        check_descriptors(descriptors([rank0, rank1]))


def test_schedule_ids_must_agree():
    rank0, _ = two_rank_rows()
    rank1 = plan_rows(1, 2, 2, 3, {0: [1]}, {0: [2, 0]}, global_ids=[10, 20, 14])
    with pytest.raises(ScheduleError, match="schedule_id"):
        check_descriptors(descriptors([rank0, rank1]))


def test_a_planning_failure_on_one_rank_fails_every_rank():
    rank0, _ = two_rank_rows()
    failed = {"error": "rows out of range", "rank": 1, "size": 2}
    with pytest.raises(ScheduleError, match="rank 1: rows out of range"):
        check_descriptors([rank0.descriptor(), failed])


@pytest.mark.parametrize(
    ("owned", "ghosts", "match"),
    [
        ({1: [5]}, {}, "outside"),
        ({1: [1, 1]}, {}, "repeat"),
        ({0: [1]}, {}, "another rank"),
        ({}, {1: [0], 2: [0]}, "listed twice"),
        ({1: [0]}, {2: [0]}, "both as owned"),
    ],
)
def test_row_plan_refuses_bad_rows(owned, ghosts, match):
    with pytest.raises(ValueError, match=match):
        plan_rows(0, 3, 0, 5, owned, ghosts)


def test_row_plan_refuses_buffers_beyond_int32():
    with pytest.raises(ValueError, match="int32"):
        plan_rows(0, 2, 0, 1 << 19, {1: np.arange(1 << 19)}, {}, components=(64, 64))


@pytest.mark.parametrize(("dtype", "components"), [(np.int8, ()), (np.float64, (2, 2, 2))])
def test_row_plan_refuses_unsupported_layouts(dtype, components):
    with pytest.raises(ValueError):
        plan_rows(0, 1, 0, 3, {}, {}, dtype=dtype, components=components)


# --- slab plans ---------------------------------------------------------------------------------


def slab_plans(shape, size, halo, periodic, **kwargs):
    part = SlabPartition(shape, size, halo=halo, periodic=periodic)
    plans = [plan_slab(part, r, 0, **kwargs) for r in range(size)]
    check_descriptors(descriptors(plans))
    return part, plans


def test_two_rank_periodic_slab_tells_its_faces_apart_by_channel():
    part, plans = slab_plans((7, 3), 2, 2, True)
    sends = plans[0].passes[REFRESH].sends
    recvs = plans[0].passes[REFRESH].recvs
    assert [(t.peer, t.channel, t.planes) for t in sends] == [(1, 0, (2, 4)), (1, 1, (4, 6))]
    # Lower ghosts come from the peer's upper face (channel 1), upper ghosts from its lower face.
    assert [(t.peer, t.channel, t.planes) for t in recvs] == [(1, 0, (6, 8)), (1, 1, (0, 2))]
    assert len({t.tag for t in sends}) == 2
    assert all(t.elements == 2 * 3 for t in (*sends, *recvs))
    assert plans[0].field_shape == part.storage_shape


def test_single_rank_periodic_slab_sends_to_itself():
    _, (plan,) = slab_plans((5, 2), 1, 1, True)
    refresh = plan.passes[REFRESH]
    assert {t.peer for t in (*refresh.sends, *refresh.recvs)} == {0}
    assert sorted(t.tag for t in refresh.sends) == sorted(t.tag for t in refresh.recvs)


def test_non_periodic_slab_edges_have_no_messages_on_the_outer_side():
    _, plans = slab_plans((9, 2), 3, 1, False)
    assert [p.peers for p in plans] == [(1,), (0, 2), (1,)]
    assert [len(p.passes[REFRESH].sends) for p in plans] == [1, 2, 1]


def test_slab_without_halo_has_no_messages():
    _, plans = slab_plans((6, 2), 2, 0, True)
    assert all(p.peers == () for p in plans)


def test_slab_schedules_have_only_the_refresh_pass():
    _, (plan,) = slab_plans((5, 2), 1, 1, True)
    assert tuple(plan.passes) == (REFRESH,)
    assert plan.passes[REFRESH].sends[0].tag == message_tag(0, 0, PHASE_REFRESH)


# --- schedules on the serial transport ------------------------------------------------------------


class CountingTransport(SerialTransport):
    def __init__(self):
        super().__init__()
        self.gathers = 0
        self.posts = 0

    def allgather_object(self, obj, timeout=None):
        self.gathers += 1
        return super().allgather_object(obj, timeout)

    def post(self, sends, recvs):
        self.posts += 1
        return super().post(sends, recvs)


def test_validation_runs_once_at_build_and_never_per_exchange():
    transport = CountingTransport()
    factory = ScheduleFactory(transport)
    part = SlabPartition((5, 3), 1, halo=2, periodic=True)
    sched = factory.slab(part, check=True)
    assert transport.gathers == 1
    values = np.full(part.storage_shape, np.nan)
    values[2:7] = np.arange(5.0)[:, None] * 10 + np.arange(3)
    for _ in range(4):
        sched.refresh_ghosts(values)
    assert transport.gathers == 1
    assert transport.posts == 4
    assert sched.sequence == 4
    # Local wrap: lower ghosts hold global planes 3, 4; upper ghosts hold planes 0, 1.
    assert values[:, 0].tolist() == [30, 40, 0, 10, 20, 30, 40, 0, 10]


def test_factory_numbers_schedules_in_program_order():
    factory = ScheduleFactory(SerialTransport())
    part = SlabPartition((4,), 1, halo=1, periodic=True)
    ids = [factory.slab(part).schedule_id for _ in range(3)]
    ids.append(factory.rows(3, {}, {}).schedule_id)
    assert ids == [0, 1, 2, 3]
    assert factory.built == 4


def test_factory_reports_a_planning_error_as_a_schedule_error():
    factory = ScheduleFactory(SerialTransport())
    with pytest.raises(ScheduleError, match="could not be built on 1 rank"):
        factory.rows(3, {}, {}, dtype=np.int8)


def test_factory_reports_any_planning_exception_as_a_schedule_error():
    factory = ScheduleFactory(SerialTransport())
    with pytest.raises(ScheduleError, match="TypeError") as info:
        factory.rows(3, {}, {}, components=None)
    assert isinstance(info.value.__cause__, TypeError)


class _InterruptingRows(dict):
    def items(self):
        raise KeyboardInterrupt


def test_factory_lets_keyboard_interrupt_through():
    factory = ScheduleFactory(SerialTransport())
    with pytest.raises(KeyboardInterrupt):
        factory.rows(3, _InterruptingRows(), {})


def test_host_exchange_checks_the_array_and_the_pass():
    factory = ScheduleFactory(SerialTransport())
    sched = factory.rows(3, {}, {}, components=(2,))
    sched.refresh_ghosts(np.zeros((3, 2)))
    sched.reduce_to_owners(np.zeros((3, 2)))
    with pytest.raises(ScheduleError, match="takes a writeable float64 array of shape"):
        sched.refresh_ghosts(np.zeros(3))
    with pytest.raises(ScheduleError):
        sched.refresh_ghosts(np.zeros((3, 2), dtype=np.float32))
    slab = factory.slab(SlabPartition((4,), 1, halo=1, periodic=True))
    with pytest.raises(ValueError, match="no pass 'assemble'"):
        slab.reduce_to_owners(np.zeros(slab.plan.field_shape))
    with pytest.raises(ScheduleError, match="no exchange in flight"):
        slab.finish()


def test_staging_buffers_are_allocated_once_with_room_for_the_sequence_word():
    factory = ScheduleFactory(SerialTransport())
    part = SlabPartition((5, 3), 1, halo=2, periodic=True)
    plain = factory.slab(part)
    checked = factory.slab(part, check=True)
    assert [a.size for a in plain.staging()] == [12, 12]  # two faces of 2 planes x 3 points
    assert [a.size for a in checked.staging()] == [14, 14]
    send, recv = checked.staging()
    checked.refresh_ghosts(np.zeros(part.storage_shape))
    assert checked.staging()[0] is send and checked.staging()[1] is recv


def test_contexts_carry_a_schedule_factory():
    ctx = tidist.serial_context()
    try:
        assert isinstance(ctx.schedules, ScheduleFactory)
    finally:
        ctx.close()
