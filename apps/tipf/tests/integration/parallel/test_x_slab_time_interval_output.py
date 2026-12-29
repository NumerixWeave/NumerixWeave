"""``output.mode: time_interval`` on an x-slab run: every rank takes the same dump decisions.

The decision ``|t/interval - round(t/interval)| < 1e-9`` with ``t = (step + 1)·dt`` is taken
on each rank alone, and a dump is collective, so the ranks must hold the same ``dt`` bit for
bit. They do by construction: the manager sets every rank's ``dt`` to the global minimum
before the first step. Rank 1 starts one ulp above the others here; after the agreement every
rank steps with the same ``dt`` and takes the serial run's decisions, for an interval of two
steps and for one that gives no dump at all. Without the agreement the ranks step with
different ``dt``, the precondition the collective dump relies on.
"""

from __future__ import annotations

import pytest
from tipf_output_schedule_programs import STEPS, rank_time_interval
from tipf_slab_programs import ti_init_kwargs

from tidist.testing import run_ranks


def _run(tmp_path, intervals: float, agree: bool = True):
    return run_ranks(
        3, rank_time_interval, str(tmp_path), intervals, agree, ti_init_kwargs=ti_init_kwargs("f64")
    )


@pytest.mark.parametrize(
    ("intervals", "dumped"), [(2.0, [1, 3]), (10.3, [])], ids=["every_two_steps", "none"]
)
def test_dump_decisions_agree_across_ranks_and_with_serial(tmp_path, intervals, dumped) -> None:
    results = _run(tmp_path, intervals)
    # Rank 1 computed a dt one ulp above the others; the agreement took the minimum.
    local = [r["local_dt"] for r in results]
    assert local[1] != local[0] and local[2] == local[0]
    assert {r["dt"] for r in results} == {local[0]}
    decisions = [r["decisions"] for r in results]
    assert all(d == decisions[0] for d in decisions)
    assert decisions[0] == results[0]["serial"]
    assert len(decisions[0]) == STEPS
    assert [step for step, _, dump in decisions[0] if dump] == dumped
    assert results[0]["manifest_steps"] == dumped


def test_without_the_agreement_the_ranks_step_with_different_dt(tmp_path) -> None:
    results = _run(tmp_path, 2.0, agree=False)
    assert results[1]["dt"] != results[0]["dt"] == results[2]["dt"]
    times = [[t for _, t, _ in r["decisions"]] for r in results]
    assert times[1] != times[0]
