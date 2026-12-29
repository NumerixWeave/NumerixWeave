"""Distributed fields on loopback ranks: slab refresh with trailing phase axes and every
component shape, halo poisoning, untouched padding, split refresh with its send snapshot,
three-way reverse sums with and without publication, the host path, schedule pooling,
per-field counters on shared schedules and overlapping early sends.

The reverse sums are compared with the serial rank-order sum bit for bit, so those runs use
``fast_math=False`` (see ``tidist.pack.add_rows_csr``).
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers import tidist_field_programs as prog
from _helpers.tidist_schedule_programs import contribution

from tidist.testing import run_ranks

RUN = {"timeout": 180}
EXACT = {**RUN, "ti_init_kwargs": {"fast_math": False}}
TRIALS = 3
WIDTH = {str(c): int(np.prod(c)) for c in prog.COMPONENTS}


@pytest.mark.parametrize(
    ("ranks", "shape", "axis", "halo", "periodic", "trailing"),
    [
        (3, (10, 3), 0, 1, False, (2,)),  # uneven slabs 4/3/3, one phase axis
        (3, (11, 2), 0, 2, True, ()),  # halo 2 across a periodic seam
        (2, (7, 2), 0, 1, True, (3,)),  # the same peer on both sides
        (1, (5, 2), 0, 1, True, ()),  # local wrap
        (3, (2, 10), 1, 1, False, ()),  # cut along the second axis
    ],
)
@pytest.mark.parametrize("check", [False, True])
def test_slab_refresh_snapshot_poisoning_and_padding(
    ranks, shape, axis, halo, periodic, trailing, check
):
    results = run_ranks(
        ranks, prog.slab_refresh, shape, axis, halo, periodic, check, trailing, **RUN
    )
    _all_checks_pass(results)


@pytest.mark.parametrize("dtype", ["f4", "i4", "i8"])
def test_slab_refresh_and_poisoning_of_f32_and_integer_fields(dtype):
    results = run_ranks(3, prog.slab_refresh, (8, 3), 0, 1, True, True, (), dtype, **RUN)
    _all_checks_pass(results)


def _all_checks_pass(results):
    for rank, result in enumerate(results):
        assert result.pop("schedules") == len(prog.COMPONENTS)  # one per component shape
        for components, checks in result.items():
            failed = [name for name, ok in checks.items() if not ok]
            assert not failed, (rank, components, failed)


def _serial_sums(ncomp, trial):
    """Owner sums from the hand-written ownership: the owner's partial, then every sharer's,
    in ascending rank order."""
    sums = {}
    for gid, ranks in prog.QUAD_HOLDERS.items():
        owner = prog.QUAD_OWNER[gid]
        values = []
        for c in range(ncomp):
            total = contribution(gid, owner, c, trial)
            for r in sorted(r for r in ranks if r != owner):
                total = total + contribution(gid, r, c, trial)
            values.append(total)
        sums[gid] = (owner, sorted(ranks), values)
    return sums


def _pass_bytes(rank, ncomp, check, itemsize=8):
    """Bytes ``rank`` sends and receives in one refresh and one assembly of the quad mesh,
    from the hand-written ownership: (refresh sent, refresh received)."""
    sent = received = 0
    to_peers, from_owners = set(), set()
    for gid, holders in prog.QUAD_HOLDERS.items():
        owner = prog.QUAD_OWNER[gid]
        if owner == rank:
            peers = [r for r in holders if r != rank]
            sent += len(peers) * ncomp
            to_peers.update(peers)
        elif rank in holders:
            received += ncomp
            from_owners.add(owner)
    if check:
        sent += len(to_peers)
        received += len(from_owners)
    return sent * itemsize, received * itemsize


@pytest.fixture(scope="module")
def node_results():
    return run_ranks(3, prog.node_assembly, TRIALS, **EXACT)


@pytest.mark.parametrize("shape", prog.COMPONENTS, ids=str)
def test_three_way_reverse_sum_and_publication_match_the_serial_sum(node_results, shape):
    components = str(shape)
    ncomp = int(np.prod(shape))
    for trial in range(TRIALS):
        sums = _serial_sums(ncomp, trial)
        assert sums[4][1] == [0, 1, 2]  # node 4 is held by all three ranks
        for rank, result in enumerate(node_results):
            record = result["layouts"][components]
            assert record["refresh"][trial]
            assembled = np.frombuffer(record["assembled"][trial]).reshape(-1, ncomp)
            published = np.frombuffer(record["published"][trial]).reshape(-1, ncomp)
            host = np.frombuffer(record["host"][trial]).reshape(-1, ncomp)
            assert published.tobytes() == host.tobytes()  # field and host paths, bitwise
            for row, gid in enumerate(result["node_ids"]):
                owner, _, total = sums[gid]
                assert published[row].tolist() == total, (rank, gid, trial)
                if owner == rank:
                    assert assembled[row].tolist() == total
                else:  # unpublished: the ghost keeps its own (now stale) partial
                    mine = [contribution(gid, rank, c, trial) for c in range(ncomp)]
                    assert assembled[row].tolist() == mine


def test_misused_assemblies_are_refused(node_results):
    for shape in prog.COMPONENTS:
        for result in node_results:
            checks = result["layouts"][str(shape)]["checks"]
            for name, outcomes in checks.items():
                assert outcomes and all(outcomes), (name, checks)


def test_assembly_counters_count_each_pass_and_its_exact_bytes(node_results):
    for rank, result in enumerate(node_results):
        for components, record in result["layouts"].items():
            counters = record["counters"]
            assert counters["calls"] == {
                "refresh": TRIALS,
                "begin_refresh": 0,
                "assemble": 2 * TRIALS + 1,
                "publish": 2 * TRIALS,  # field publication and host publication
                "refresh_host": 0,
                "assemble_host": TRIALS,
            }
            ncomp = WIDTH[components]
            ref_sent, ref_received = _pass_bytes(rank, ncomp, check=True)
            # The assembly pass is the refresh pass reversed.
            refreshes, assemblies = 3 * TRIALS, 3 * TRIALS + 1
            assert counters["bytes_sent"] == refreshes * ref_sent + assemblies * ref_received
            assert counters["bytes_received"] == refreshes * ref_received + assemblies * ref_sent


def test_pooling_counters_and_overlapping_early_sends():
    results = run_ranks(3, prog.pool_and_counters, **RUN)
    for rank, result in enumerate(results):
        failed = [name for name, ok in result["checks"].items() if not ok]
        assert not failed, (rank, failed)
        sent, received = _pass_bytes(rank, 3, check=False)
        assert sent + received > 0  # every piece shares nodes with another
        # a: two refreshes; b: one refresh, on the same schedule.
        assert (result["a"]["bytes_sent"], result["a"]["bytes_received"]) == (
            2 * sent,
            2 * received,
        )
        assert (result["b"]["bytes_sent"], result["b"]["bytes_received"]) == (sent, received)


def test_bindings_that_cannot_work_are_refused():
    (out,) = run_ranks(1, prog.refusals, **RUN)
    assert out == {
        "slab_depth_past_halo": "ValueError",
        "slab_depth_below_halo": "ValueError",
        "slab_assembly": "ValueError",
        "node_depth_two": "ValueError",
        "storage_mismatch": "ScheduleError",
        "negative_depth": "ValueError",
        "not_a_pool": "TypeError",
        "nothing_built_by_refusals": True,
        "no_exchange_no_schedule": True,
        "refresh_without_reads": "ScheduleError",
        "slab_assemble_call": "ScheduleError",
        "storage_none_refresh": "ScheduleError",
        "storage_none_host": True,
        "bad_host_array": "ScheduleError",
        "borrowed_schedule": True,
        "borrowed_check_mismatch": "ScheduleError",
    }


@pytest.mark.parametrize(
    ("case", "ranks"),
    [
        ("topology", 2),
        ("axis", 2),
        ("halo", 2),
        ("piece", 3),
        ("rank", 2),
        ("rows", 2),  # the same node sent from another local row
        ("peers", 3),  # the same nodes sent to swapped peers
        ("moved", 2),  # the pieces swapped ranks since the schedule was built
    ],
)
def test_a_schedule_of_another_layout_is_refused_on_every_rank(case, ranks):
    results = run_ranks(ranks, prog.borrowed_mismatch, case, **RUN)
    assert all(r is not None for r in results), results
    assert len(set(results)) == 1, results  # the same error on every rank


DISAGREEMENTS = {
    "borrowed_and_pooled": "different binding modes",
    "different_slots": "different pooled schedules",
    "check_modes": "different check modes",
    "status_on_some_ranks": "different statuses",
    "unreadable_layout": "failed on rank 2: AttributeError",
    "storage_not_a_field": "failed on rank 2",
    "footprint_operations": "ghost depth and assembly",
    "storage_for_the_replay": "a status-backed assembling field needs it",
    "duplicate_name": "already bound to this pool",
}


def test_binding_is_decided_collectively():
    results = run_ranks(3, prog.collective_bind, **RUN)
    refused = {r["refused"] for r in results}
    assert len(refused) == 1 and "rank 1" in next(iter(refused)), results
    for result in results:
        assert result["built_after_refusal"] == 0
        assert result["built_total"] == 2  # the partial pool hit built a new schedule on all
        assert not result["y_reused_x"] and result["z_reused_y"]
        assert result["y_refresh"]
        # A cold pooled binding: its own gather and the build's validation gather; a
        # binding that finds its schedule on every rank: one gather.
        assert (result["cold_gathers"], result["warm_gathers"]) == (2, 1), result
        assert result["built_by_disagreements"] == 0
    # Rank 1 owns every node it holds; the others start with sentinels on their ghosts.
    assert [r["ghosts_were_stale"] for r in results] == [True, False, True]
    for case, phrase in DISAGREEMENTS.items():
        messages = {r["disagreements"][case] for r in results}
        assert len(messages) == 1, (case, messages)
        (message,) = messages
        assert message is not None and phrase in message, (case, message)


def test_rebind_picks_up_a_replaced_schedule_method_and_a_borrowed_schedule_keeps_its_status():
    for result in run_ranks(3, prog.rebind_and_status, **RUN):
        assert result == {
            "status_kept": True,
            "before_rebind": 0,
            "after_rebind": 1,
            "promised_on_borrowed": True,
            "cleared": True,
        }


def test_repeated_calls_run_no_validation_lookup_or_construction():
    for result in run_ranks(3, prog.hot_path, 3, **RUN):
        assert result["forbidden"] == [], result["forbidden"]
        first, *rest = result["rounds"]
        assert first and all(r == first for r in rest), result["rounds"]
        # Every post hands the transport the field's own in-flight record, the same
        # objects in every round.
        flights = result["flights"]
        assert len(flights[0]) == result["posts"] and all(f == flights[0] for f in flights)
        # tidist constructs nothing per call; the loopback transport still builds, per post,
        # its exchange handle and posted record, a checked copy of every message, and one
        # queue item per message to another rank.
        expected = {
            "PendingExchange": result["posts"],
            "_Posted": result["posts"],
            "Message": result["messages"],
        }
        if result["remote_sends"]:
            expected["_Send"] = result["remote_sends"]
        for constructed in result["constructed"]:
            assert constructed == expected, (constructed, expected)
        assert result["promise_cleared"]


def test_each_preparation_is_entered_once_and_published_values_are_not_partials():
    for rank, checks in enumerate(run_ranks(3, prog.entry_rules, **RUN)):
        failed = [name for name, ok in checks.items() if not ok]
        assert not failed, (rank, failed)
