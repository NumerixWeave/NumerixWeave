"""Reductions and step status on loopback ranks: bitwise-identical results, the same
exception on every rank, and the abort backstop of an uncaught exception."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest
from _helpers import tidist_collective_programs as prog

from tidist.reductions import fold_rank_order
from tidist.testing import RankFailure, RankTimeout, run_ranks


def test_reductions_are_bitwise_identical_on_every_rank():
    results = run_ranks(3, prog.reductions, init_taichi=False, timeout=60)
    assert all(result == results[0] for result in results)
    got = results[0]
    assert got["world"] == 3
    expected_sum = fold_rank_order(np.array(prog.SUM_VALUES), "sum")
    assert got["sum"] == expected_sum.tobytes()
    # The values make the order visible: a rank folding from its own row would disagree.
    rotated = fold_rank_order(np.roll(np.array(prog.SUM_VALUES), -1, axis=0), "sum")
    assert rotated.tobytes() != expected_sum.tobytes()
    assert got["min"] == prog.as_bytes([0.0]) and got["max"] == prog.as_bytes([-0.0])
    assert got["or"] == 0b10101
    assert got["empty"] == ()
    for key in ("nan_sum", "nan_min", "nan_max"):
        first, second = np.frombuffer(got[key])
        assert math.isnan(first) and not math.isnan(second)


def test_reduce_lanes_on_taichi_fields():
    results = run_ranks(3, prog.lanes, timeout=90)
    lanes = [np.frombuffer(result["f"]) for result in results]
    expected = fold_rank_order(np.array(prog.SUM_VALUES), "sum")
    for rank, values in enumerate(lanes):
        assert values[:2].tobytes() == expected.tobytes()
        assert values[2] == 0.0 + 1.0 + 2.0
        assert values[3] == 100.0 + rank  # beyond `lanes`: untouched
    assert [result["g"] for result in results] == [[7, 24, -1]] * 3


def test_step_status_raises_the_same_exception_on_every_rank():
    results = run_ranks(3, prog.step_status, init_taichi=False, timeout=60)
    first = {"dt": 0.5 / 3, "k2": 2.0, "work": (0.1 + 0.2) + 0.3}
    for result in results:
        assert result["first"] == first
        assert result["raised"] == (
            "FloatingPointError",
            "rank 1: non-finite value in field 'phi' (also failed: rank 2)",
            (1, 2),
            False,
        )
        assert result["after"] == {"dt": math.inf, "k2": -math.inf, "work": 0.0}


def test_one_rank_run_is_the_identity():
    (result,) = run_ranks(1, prog.step_status, init_taichi=False, timeout=60)
    assert result["first"] == {"dt": 0.5, "k2": 0.0, "work": 0.1}
    assert result["raised"] is None  # rank 0 never fails in this program
    assert result["after"]["dt"] == math.inf


def test_uncaught_exception_outside_a_boundary_aborts_without_hanging(tmp_path):
    start = time.monotonic()
    with pytest.raises(RankFailure) as info:
        # A transport timeout above the run timeout: only the abort can end this in time.
        run_ranks(
            3,
            prog.abort_outside_boundary,
            1,
            str(tmp_path),
            init_taichi=False,
            timeout=60,
            transport_timeout=300,
        )
    assert time.monotonic() - start < 30
    failure = info.value
    assert not isinstance(failure, RankTimeout)
    # Rank 1 left through transport.abort, not by reporting to the harness.
    assert failure.exitcodes[1] == 1
    assert "exited with code 1 before reporting" in failure.tracebacks[1]
    log = (tmp_path / "rank1.log").read_text()
    assert "uncaught exception on rank 1 of 3; aborting the job" in log
    assert "RuntimeError: deliberate failure outside a status boundary" in log
