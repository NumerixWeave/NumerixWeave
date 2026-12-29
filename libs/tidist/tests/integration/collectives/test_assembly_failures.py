"""Failures around a promised field assembly on three loopback ranks.

Before the promise and between the promise and the exchange, every rank must raise the same
failure at the step boundary, and the promised assembly is entered exactly once per rank
(the failing rank replays it so its peers can finish). Inside the exchange (in the reverse
sum's wait, or in the publication's), and on an interrupt that leaves the peers in a gather,
the failing rank ends the job, its peers fail promptly when they see the connection close,
and nobody waits out the transport timeout or is stopped by the harness. The same holds for
a rank that cannot finish a binding its peers completed.
"""

from __future__ import annotations

import pytest
from _helpers import tidist_failure_programs as prog

from tidist.testing import RankFailure, RankTimeout, run_ranks

RUN = {"timeout": 180, "transport_timeout": 120}


@pytest.mark.parametrize(
    ("where", "entries"),
    [
        # The failing step's assembly was never promised: one entry per completed step.
        ("before_registration", prog.FAILING_STEP),
        # Promised: every rank enters it once, the failing rank through the replay.
        ("after_registration", prog.FAILING_STEP + 1),
        # Two ranks fail after the promise: each replays once.
        ("two_after_registration", prog.FAILING_STEP + 1),
        # The ranks disagree on what they promise: nobody enters the exchange.
        ("promise_mismatch", prog.FAILING_STEP),
    ],
)
def test_failure_outside_the_exchange_is_reported_on_every_rank(where, entries, tmp_path):
    results = run_ranks(3, prog.assembly_failure, where, str(tmp_path), **RUN)
    messages = {r["message"] for r in results}
    assert len(messages) == 1, results
    (message,) = messages
    if where == "promise_mismatch":
        assert message.startswith("ranks promised different exchanges"), message
    elif where == "two_after_registration":
        assert message == ("rank 1: failure after the promise (also failed: rank 2)"), message
    else:
        assert message.startswith(f"rank {prog.FAILING_RANK}: failure "), message
    for rank, result in enumerate(results):
        assert result["step"] == prog.FAILING_STEP, (rank, result)
        assert result["entries"] == entries, (rank, result)
        assert result["completed"] == entries, (rank, result)
        assert not result["promised"], (rank, result)
        assert (tmp_path / f"rank{rank}-step0").exists()


def _assert_aborted_promptly(failure, tmp_path, done_marker, stopped_marker):
    assert not isinstance(failure, RankTimeout), str(failure)
    assert "timed out" not in str(failure)
    for rank in range(3):
        assert (tmp_path / f"rank{rank}-{done_marker}").exists(), rank
        assert not (tmp_path / f"rank{rank}-{stopped_marker}").exists(), rank
    failing = prog.FAILING_RANK
    assert "before reporting a result" in failure.tracebacks.get(failing, ""), str(failure)
    assert failure.exitcodes[failing] == 1, str(failure)
    for rank in set(range(3)) - {failing}:
        assert rank not in failure.stacks, f"rank {rank} hung and was stopped: {failure}"
        text = failure.tracebacks.get(rank, "")
        assert "before reporting a result" in text or "closed its connection" in text, str(failure)


@pytest.mark.parametrize(
    ("where", "wait"),
    [
        ("inside_reverse_sum", "1"),
        ("inside_publication", "2"),
        ("interrupt_before_registration", None),
    ],
)
def test_failure_inside_an_exchange_or_a_gather_aborts_the_job(where, wait, tmp_path):
    with pytest.raises(RankFailure) as caught:
        run_ranks(3, prog.assembly_failure, where, str(tmp_path), **RUN)
    # Step 0 completed everywhere; step 1 nowhere.
    _assert_aborted_promptly(caught.value, tmp_path, "step0", "step1")
    injected = tmp_path / f"rank{prog.FAILING_RANK}-injected"
    if wait is None:
        assert not injected.exists()
    else:
        assert injected.read_text() == wait


def test_a_rank_without_room_for_its_staging_buffers_fails_every_rank(tmp_path):
    with pytest.raises(RankFailure) as caught:
        run_ranks(3, prog.bind_failure, "staging", str(tmp_path), **RUN)
    failure, failing = caught.value, prog.FAILING_RANK
    message = (
        f"ScheduleError: schedule could not be built on 1 rank(s): rank {failing}: MemoryError"
    )
    assert sorted(failure.tracebacks) == [0, 1, 2], str(failure)
    for rank, text in failure.tracebacks.items():
        assert message in text, str(failure)
        assert not (tmp_path / f"rank{rank}-bound").exists()


def test_a_rank_that_cannot_finish_its_binding_aborts_the_job(tmp_path):
    where = "finish"
    with pytest.raises(RankFailure) as caught:
        run_ranks(3, prog.bind_failure, where, str(tmp_path), **RUN)
    failure = caught.value
    failing = prog.FAILING_RANK
    assert (tmp_path / f"rank{failing}-injected").read_text() == where
    assert not (tmp_path / f"rank{failing}-bound").exists()
    assert not isinstance(failure, RankTimeout), str(failure)
    # The failing rank left through the transport's abort, which exits without reporting:
    # a MemoryError propagated the ordinary way would have been reported with its text.
    text = failure.tracebacks.get(failing, "")
    assert failure.exitcodes[failing] == 1, str(failure)
    assert "before reporting a result" in text and "MemoryError" not in text, str(failure)
    # The peer that ghosts a node of the failing rank cannot complete its refresh; it fails
    # promptly when the connection closes, without being stopped by the harness.
    peer = prog.RECEIVES_FROM_FAILING
    assert (tmp_path / f"rank{peer}-bound").exists()
    assert not (tmp_path / f"rank{peer}-refreshed").exists()
    assert peer in failure.tracebacks and peer not in failure.stacks, str(failure)


@pytest.mark.parametrize("operation", ["refresh", "assemble"])
def test_a_host_array_refused_on_one_rank_fails_every_rank_at_the_status_check(operation):
    results = run_ranks(3, prog.host_array_on_one_rank, True, operation, **RUN)
    assert len(set(results)) == 1, results
    assert results[0].startswith(f"StepFailure: rank {prog.FAILING_RANK}: "), results[0]
    assert "writeable" in results[0]


@pytest.mark.parametrize("operation", ["refresh", "assemble"])
def test_an_unchecked_host_array_on_one_rank_strands_its_peers(operation):
    # The hazard check_host exists for: the failing rank refuses its array and leaves, its
    # peers wait in the exchange until the transport gives up (bounded here).
    with pytest.raises(RankFailure) as caught:
        run_ranks(
            3, prog.host_array_on_one_rank, False, operation, timeout=120, transport_timeout=15
        )
    failure = caught.value
    # The refusing rank returned normally; a peer that waited on it failed.
    assert prog.FAILING_RANK not in failure.tracebacks, str(failure)
    assert failure.tracebacks, str(failure)
