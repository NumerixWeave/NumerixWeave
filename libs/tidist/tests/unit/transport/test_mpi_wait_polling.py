"""How the MPI host transport polls a pending wait, on a simulated clock and without mpi4py."""

from __future__ import annotations

import types

import pytest

from tidist.transport import host
from tidist.transport.base import TransportTimeout

TEST_COST_S = 2.0e-6


class SimulatedWait:
    """A clock that a completion test advances by ``TEST_COST_S`` and a sleep by its length.

    The requests complete ``done_at`` seconds after the wait began. ``sleeps`` holds
    ``(time already waited, length)`` of every sleep.
    """

    START = 1000.0

    def __init__(self, done_at: float) -> None:
        self.now = self.START
        self.done_at = done_at
        self.sleeps: list[tuple[float, float]] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append((self.now - self.START, seconds))
        self.now += seconds

    def testall(self, requests: list[object]) -> bool:
        self.now += TEST_COST_S
        return self.now - self.START >= self.done_at

    def run(self, monkeypatch: pytest.MonkeyPatch, timeout: float = 600.0) -> float:
        """Poll until the requests complete; return the time the wait took."""
        monkeypatch.setattr(
            host, "time", types.SimpleNamespace(monotonic=self.monotonic, sleep=self.sleep)
        )
        transport = object.__new__(host.MpiTransport)
        transport._rank = 3
        transport._MPI = types.SimpleNamespace(Request=types.SimpleNamespace(Testall=self.testall))
        transport._poll([object()], self.START + timeout, "exchange")
        return self.now - self.START


def test_a_short_wait_does_not_sleep(monkeypatch) -> None:
    wait = SimulatedWait(done_at=0.9e-4)
    assert wait.run(monkeypatch) <= 0.9e-4 + 2 * TEST_COST_S
    assert wait.sleeps == []


@pytest.mark.parametrize("done_at", [1.5e-4, 1.0e-3, 1.23e-2, 0.07])
def test_a_late_rank_costs_at_most_a_tenth_of_the_wait(monkeypatch, done_at) -> None:
    wait = SimulatedWait(done_at)
    assert wait.run(monkeypatch) - done_at <= 0.1 * done_at + 2 * TEST_COST_S
    assert wait.sleeps
    for waited, seconds in wait.sleeps:
        assert waited >= 1.0e-4
        assert 0.0 < seconds <= 0.1 * waited * (1.0 + 1.0e-9)


def test_a_long_wait_sleeps_ten_milliseconds_at_a_time(monkeypatch) -> None:
    wait = SimulatedWait(done_at=5.0)
    assert wait.run(monkeypatch) - 5.0 <= 1.0e-2 + 2 * TEST_COST_S
    assert max(seconds for _, seconds in wait.sleeps) == 1.0e-2
    # It polls about 100 times a second once the longest sleep is reached.
    assert sum(waited >= 1.0 for waited, _ in wait.sleeps) <= 401


def test_a_wait_past_its_deadline_raises(monkeypatch) -> None:
    wait = SimulatedWait(done_at=10.0)
    with pytest.raises(TransportTimeout, match="rank 3: timed out on exchange"):
        wait.run(monkeypatch, timeout=0.5)
    assert 0.5 <= wait.now - wait.START <= 0.5 + 1.0e-2 + 2 * TEST_COST_S
