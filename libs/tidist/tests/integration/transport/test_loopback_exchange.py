"""Loopback transport between spawned ranks: typed buffers, tags, ordering, ring, zero-length
messages, large messages, mismatches, timeouts and collectives."""

from __future__ import annotations

import numpy as np
import pytest
from _helpers import tidist_rank_programs as prog

from tidist.testing import run_ranks

RUN = {"init_taichi": False, "timeout": 60}


@pytest.mark.parametrize("n", [2, 3])
def test_typed_buffers_reach_every_peer_with_their_own_tag(n):
    results = run_ranks(n, prog.typed_pair_exchange, 17, **RUN)
    assert [r["ok"] for r in results] == [True] * n
    assert {r["transport"] for r in results} == {"loopback"}


def test_same_tag_messages_match_in_post_order_even_when_waited_out_of_order():
    rank0, rank1 = run_ranks(2, prog.same_tag_order, 3, **RUN)
    assert rank0 == [[1.0, 11.0, 21.0], [1.0, 101.0, 201.0]]
    assert rank1 == [[0.0, 10.0, 20.0], [0.0, 100.0, 200.0]]


def test_four_rank_ring_reuses_its_buffers_over_many_trials():
    assert run_ranks(4, prog.ring, 33, 20, **RUN) == [True] * 4


def test_two_rank_periodic_faces_are_told_apart_by_channel():
    rank0, rank1 = run_ranks(2, prog.periodic_two_faces, **RUN)
    assert rank0 == [[1.0, 1.0, 2.0], [1.0, -1.0, -2.0, -3.0]]
    assert rank1 == [[0.0, 1.0, 2.0], [0.0, -1.0, -2.0, -3.0]]


def test_zero_length_and_self_messages():
    assert run_ranks(3, prog.zero_length_and_self, **RUN) == [True] * 3


def test_large_messages_in_both_directions_do_not_deadlock():
    # 2**20 float64 = 8 MiB each way, far above an OS pipe buffer.
    assert run_ranks(2, prog.large_both_ways, 1 << 20, **RUN) == [True, True]


def test_a_receive_that_does_not_match_the_send_raises_on_the_receiver():
    _, error = run_ranks(2, prog.mismatched_receive, **RUN)
    assert "sent 4 x float64" in error and "holds 5 x float64" in error


def test_a_wait_with_no_sender_times_out():
    results = run_ranks(2, prog.wait_times_out, 0.3, **RUN)
    for name, elapsed in results:
        assert name == "TransportTimeout"
        assert 0.25 <= elapsed < 10.0


def test_collectives_are_identical_on_every_rank_and_ordered_by_rank():
    results = run_ranks(3, prog.collectives, **RUN)
    expected_objects = [{"rank": r, "msg": "x" * r} for r in range(3)]
    for result in results:
        assert result["objects"] == expected_objects
        assert result["flags"] == [[1], [2], [4]]
        assert result["exchanged"]
    # Bitwise-identical rows, hence a bitwise-identical rank-order fold on every rank.
    assert len({r["rows"] for r in results}) == 1
    assert len({r["fold"] for r in results}) == 1
    rows = np.frombuffer(results[0]["rows"], dtype=np.float64).reshape(3, 3)
    assert rows[:, 2].tolist() == [3.0, 3.0, 3.0]


def test_allgather_of_mismatched_arrays_raises_on_every_rank():
    for error in run_ranks(2, prog.mismatched_allgather, **RUN):
        assert "different arrays" in error
