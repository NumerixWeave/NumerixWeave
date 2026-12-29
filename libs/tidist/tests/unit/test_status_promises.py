"""The promised-exchange rule of ``StepStatus`` in one process: a promise is made at a
collective check on which the ranks agree, entering the exchange clears it, a local failure
between the two replays the promised exchange exactly once before the common failure, a check
is refused while a promise is open, and a failure inside an entered exchange ends the job."""

from __future__ import annotations

import io

import pytest
from _helpers.tidist_collective_programs import Aborted, FakeWorld

from tidist.status import PROMISE_KEY_BYTES, StatusLayout, StepStatus, abort_entered_exchange
from tidist.transport import SerialTransport

KEY = bytes(range(PROMISE_KEY_BYTES))
OTHER_KEY = bytes(reversed(range(PROMISE_KEY_BYTES)))


class Step(RuntimeError):
    """The common failure type of these tests."""


def _status(transport):
    return StepStatus(transport, failures={"failure": Step}, promises=True)


def _record(*, key=b"", fail=None):
    """Another rank's encoded record: promising ``key`` (empty: a plain check), or failed."""
    other = _status(SerialTransport())
    if fail is not None:
        other.fail(fail)
    other._promise_key = key
    return other.encode()


def _world(*gathers):
    """Rank 1 of three; each gather is (rank 0's record, rank 2's record)."""
    return FakeWorld(1, [[a, None, b] for a, b in gathers])


def _promise_round():
    return (_record(key=KEY), _record(key=KEY))


def _plain_round():
    return (_record(), _record())


class Exchange:
    """A stand-in for a promised exchange; counts how often it ran."""

    def __init__(self, error=None):
        self.runs = 0
        self.error = error

    def __call__(self):
        self.runs += 1
        if self.error is not None:
            raise self.error


class Release:
    def __init__(self):
        self.calls = 0

    def __call__(self):
        self.calls += 1


def test_the_record_carries_a_promise_flag_and_key_only_when_asked():
    plain = StatusLayout.build({"failure": Step}).record_dtype()
    keyed = StatusLayout.build({"failure": Step}, promises=True).record_dtype()
    assert "promise" not in plain.names and "promised" not in plain.names
    assert keyed.itemsize == plain.itemsize + 1 + PROMISE_KEY_BYTES
    with pytest.raises(ValueError, match="promises=True"):
        StepStatus(SerialTransport(), failures={"failure": Step}).promise(
            object(), Exchange(), key=KEY
        )


@pytest.mark.parametrize(
    ("key", "why"),
    [
        (b"short", "has 16 bytes, got 5"),
        (bytes(PROMISE_KEY_BYTES), "all zero"),
        ("x" * PROMISE_KEY_BYTES, "must be bytes"),
        ("released", "could not be read"),
    ],
)
def test_a_bad_key_is_a_common_failure_not_a_local_raise(key, why):
    if key == "released":
        key = memoryview(bytes(range(1, PROMISE_KEY_BYTES + 1)))
        key.release()
    # The peers promise a good key; this rank's bad key travels as a failure, so every rank
    # leaves the gather with the same error and nothing is promised.
    world = _world(_promise_round())
    status = _status(world)
    with pytest.raises(Step, match=f"rank 1: .*{why}") as info:
        status.promise(object(), Exchange(), key=key)
    assert world.gathers == 1 and info.value.failing_ranks == (1,)
    assert status.promised is None and not status.failed


def test_a_promise_is_made_at_a_collective_check():
    world = _world(_promise_round())
    status = _status(world)
    record = object()
    status.promise(record, Exchange(), key=KEY)
    assert world.gathers == 1
    assert status.promised is record


def test_ranks_promising_different_exchanges_all_fail_and_nothing_is_promised():
    world = _world((_record(key=KEY), _record(key=OTHER_KEY)))
    status = _status(world)
    exchange = Exchange()
    with pytest.raises(Step, match="ranks promised different exchanges") as info:
        status.promise(object(), exchange, key=KEY)
    assert info.value.failing_ranks == (2,)
    assert status.promised is None and exchange.runs == 0


def test_a_rank_in_a_plain_check_disagrees_with_a_promise():
    world = _world((_record(), _record(key=KEY)))
    with pytest.raises(Step, match="rank 0: nothing"):
        _status(world).promise(object(), Exchange(), key=KEY)


def test_a_peer_failure_before_the_promise_is_reported_and_nothing_is_promised():
    world = _world((_record(fail="scatter failed"), _record(key=KEY)))
    status = _status(world)
    exchange = Exchange()
    with pytest.raises(Step, match=r"^rank 0: scatter failed$"):
        status.promise(object(), exchange, key=KEY)
    assert status.promised is None and exchange.runs == 0


def test_one_promise_at_a_time_and_entry_clears_it():
    world = _world(_promise_round())
    status = _status(world)
    first, second = object(), object()
    status.promise(first, Exchange(), key=KEY)
    with pytest.raises(RuntimeError, match="already promised"):
        status.promise(second, Exchange(), key=KEY)
    assert world.gathers == 1  # the refusal is local
    with pytest.raises(RuntimeError, match="not the promised exchange"):
        status.enter(second)
    status.enter(first)
    assert status.promised is None
    with pytest.raises(RuntimeError, match="not the promised exchange"):
        status.enter(first)  # one entry per promise


def test_a_check_is_refused_while_a_promise_is_open():
    world = _world(_promise_round())
    status = _status(world)
    record = object()
    status.promise(record, Exchange(), key=KEY)
    with pytest.raises(RuntimeError, match="is promised"):
        status.check()
    assert world.gathers == 1
    status.enter(record)


def test_a_failure_after_the_promise_replays_it_once_then_fails_on_every_rank():
    world = _world(_promise_round(), _plain_round())
    status = _status(world)
    exchange = Exchange()
    cause = ValueError("local scatter failed")
    with (
        pytest.raises(Step, match=r"^rank 1: local scatter failed$") as info,
        status.boundary(),
    ):
        status.promise(object(), exchange, key=KEY)
        raise cause
    assert exchange.runs == 1
    assert info.value.failing_ranks == (1,) and info.value.__cause__ is cause
    assert status.promised is None and not status.failed


def test_a_failure_before_the_promise_only_meets_the_peers_at_the_check():
    world = _world(_plain_round())
    status = _status(world)
    with pytest.raises(Step, match="before the promise"), status.boundary():
        raise ValueError("before the promise")
    assert world.gathers == 1


def test_a_common_failure_passes_through_the_boundary_unchanged():
    world = _world((_record(fail="peer failed"), _record(key=KEY)))
    status = _status(world)
    exchange = Exchange()
    with pytest.raises(Step, match=r"^rank 0: peer failed$"), status.boundary():
        status.promise(object(), exchange, key=KEY)
    assert world.gathers == 1 and exchange.runs == 0


def test_a_promise_never_entered_is_replayed_and_reported():
    world = _world(_promise_round(), _plain_round())
    status = _status(world)
    exchange = Exchange()
    with pytest.raises(Step, match="never entered"), status.boundary():
        status.promise(object(), exchange, key=KEY)
    assert exchange.runs == 1


def test_an_entered_promise_leaves_the_boundary_clean():
    world = _world(_promise_round())
    status = _status(world)
    record, exchange = object(), Exchange()
    with status.boundary():
        status.promise(record, exchange, key=KEY)
        status.enter(record)
    assert exchange.runs == 0 and world.gathers == 1


def test_an_interrupt_before_the_promise_aborts_the_job():
    # The peers may already be inside the promise's gather, which this rank never reaches.
    world = _world()
    status = _status(world)
    with pytest.raises(Aborted), status.boundary():
        raise SystemExit(3)
    assert world.aborted_with == 1 and world.gathers == 0


def test_an_interrupt_with_an_open_promise_aborts_the_job():
    world = _world(_promise_round())
    status = _status(world)
    with pytest.raises(Aborted), status.boundary():
        status.promise(object(), Exchange(), key=KEY, release=Release())
        raise KeyboardInterrupt
    assert world.aborted_with == 1


def test_an_interrupt_on_one_rank_drops_the_promise_and_the_record():
    status = _status(SerialTransport())
    release, exchange = Release(), Exchange()
    with pytest.raises(KeyboardInterrupt), status.boundary():
        status.promise(object(), exchange, key=KEY, release=release)
        status.fail("recorded before the interrupt")
        raise KeyboardInterrupt
    assert status.promised is None and not status.failed
    assert release.calls == 1 and exchange.runs == 0
    status.check()  # nothing stale is reported


def test_a_failing_replay_on_one_rank_leaves_the_status_clean():
    status = _status(SerialTransport())
    exchange = Exchange(error=RuntimeError("the replayed exchange failed"))
    with pytest.raises(RuntimeError, match="replayed exchange failed"), status.boundary():
        status.promise(object(), exchange, key=KEY)
        raise ValueError("local failure")
    assert exchange.runs == 1
    assert status.promised is None and not status.failed
    status.check()


def test_a_failure_inside_an_entered_exchange_aborts_the_job():
    world = FakeWorld(1, [[0, 0, 0]])
    stream = io.StringIO()
    with pytest.raises(Aborted):
        try:
            raise RuntimeError("unpack failed after the first add")
        except RuntimeError:
            abort_entered_exchange(world, "force assembly", stream=stream)
    assert world.aborted_with == 1
    text = stream.getvalue()
    assert "rank 1 of 3 failed inside the force assembly exchange" in text
    assert "unpack failed after the first add" in text


def test_on_one_rank_an_exchange_failure_is_raised_not_aborted():
    with pytest.raises(RuntimeError, match="local"):
        try:
            raise RuntimeError("local")
        except RuntimeError:
            abort_entered_exchange(SerialTransport(), "refresh")
