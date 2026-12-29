"""``run_ranks``: results in rank order, the per-rank context and Taichi setup, and failure
propagation (raise, crash, timeout) with every rank's traceback or stack."""

from __future__ import annotations

import time

import pytest
from _helpers import tidist_rank_programs as prog

from tidist.testing import RankFailure, RankTimeout, run_ranks


def test_results_come_back_in_rank_order():
    results = run_ranks(3, prog.identity, {"k": 1}, init_taichi=False)
    assert results == [(r, 3, r, "loopback", {"k": 1}) for r in range(3)]


def test_one_rank_run():
    assert run_ranks(1, prog.identity, None, init_taichi=False) == [(0, 1, 0, "loopback", None)]


def test_each_rank_initialises_taichi_on_one_cpu_thread(monkeypatch):
    import taichi as ti

    # run_ranks asks for ti.init(arch=ti.cpu), but Taichi lets TI_ARCH override the arch
    # argument; a suite run with TI_ARCH=cuda would put the ranks on the GPU. The spawned
    # ranks inherit this environment, so without TI_ARCH they get the documented CPU init.
    monkeypatch.delenv("TI_ARCH", raising=False)
    results = run_ranks(2, prog.taichi_rank, ti_init_kwargs={"default_fp": ti.f64})
    for rank, result in enumerate(results):
        assert (
            result["arch"].endswith("x64") or "cpu" in result["arch"] or "arm64" in result["arch"]
        )
        assert result["threads"] == 1
        assert result["same_context"]
        assert result["env"] == (str(rank), "2", str(rank))
        assert result["total"] == [10.0, 12.0, 14.0, 16.0]


def test_a_rank_that_raises_fails_the_run_with_every_rank_reported():
    start = time.monotonic()
    with pytest.raises(RankFailure) as info:
        run_ranks(3, prog.raise_on, 1, init_taichi=False, timeout=60)
    assert time.monotonic() - start < 30
    failure = info.value
    assert "deliberate failure on rank 1" in failure.tracebacks[1]
    assert "first report came from rank 1" in str(failure)
    # Rank 2 waits on rank 1 in the second exchange. It is reported too: it sees the pipe
    # close and raises, or it is stopped and its stack dumped. (Rank 0 receives from rank 2
    # and may finish normally.)
    assert 2 in failure.tracebacks or 2 in failure.stacks
    assert not isinstance(failure, RankTimeout)


def test_a_rank_that_exits_without_reporting_fails_the_run():
    with pytest.raises(RankFailure) as info:
        run_ranks(2, prog.hard_exit_on, 0, init_taichi=False, timeout=60)
    assert "exited with code 3" in info.value.tracebacks[0]
    assert info.value.exitcodes[0] == 3


def test_a_run_past_its_timeout_is_stopped_with_stacks():
    start = time.monotonic()
    with pytest.raises(RankTimeout) as info:
        run_ranks(2, prog.sleep_on, 0, 60.0, init_taichi=False, timeout=1.5)
    assert time.monotonic() - start < 20
    stacks = info.value.stacks
    assert set(stacks) == {0, 1}
    assert "sleep_on" in stacks[0]
    assert "barrier" in stacks[1]


@pytest.mark.parametrize("n", [0, -1, 1.5])
def test_invalid_rank_counts_are_rejected(n):
    with pytest.raises(ValueError):
        run_ranks(n, prog.identity, None)
