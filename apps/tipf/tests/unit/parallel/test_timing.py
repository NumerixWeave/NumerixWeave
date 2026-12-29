"""The opt-in timers of :mod:`tipf.parallel.timing`.

Off unless ``NW_TIPF_TIMING`` is set: the factories return ``None`` and nothing synchronises
the device. On, each timed region is bracketed by two device syncs, phases accumulate seconds
and call counts, the step timer keeps per-step seconds and linear iterations, and the timed
reduction provider forwards every call and still satisfies tisolvers' protocol.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tipf.parallel import timing
from tisolvers.utils.collective import SERIAL_REDUCTIONS, ReductionProvider


@pytest.mark.parametrize(
    ("value", "enabled"), [("1", True), ("on", True), ("0", False), ("", False)]
)
def test_timing_is_enabled_only_by_the_variable(value: str, enabled: bool) -> None:
    assert timing.timing_enabled({timing.TIMING_ENV: value}) is enabled
    assert timing.timing_enabled({}) is False


def test_factories_return_none_when_timing_is_off(monkeypatch) -> None:
    monkeypatch.delenv(timing.TIMING_ENV, raising=False)
    assert timing.new_phase_timer() is None
    assert timing.new_step_timer() is None
    monkeypatch.setenv(timing.TIMING_ENV, "1")
    assert isinstance(timing.new_phase_timer(), timing.PhaseTimer)
    assert isinstance(timing.new_step_timer(), timing.StepTimer)


def test_phase_timer_syncs_around_each_region_and_accumulates() -> None:
    syncs: list[int] = []
    timer = timing.PhaseTimer(sync=lambda: syncs.append(1))
    for _ in range(3):
        timer.end("refresh", timer.begin())
    timer.end("post", timer.begin(), count=0)
    assert len(syncs) == 8
    assert timer.count("refresh") == 3 and timer.count("post") == 0
    assert timer.seconds("refresh") >= 0.0
    assert set(timer.as_dict()) == {"post", "refresh"}
    timer.reset()
    assert timer.as_dict() == {}


def test_step_timer_records_seconds_and_linear_iterations() -> None:
    timer = timing.StepTimer(sync=lambda: None)
    for index, iters in enumerate((7, 5, 6)):
        result = timer.time_step(lambda i, n=iters: SimpleNamespace(step=i, linear_iters=n), index)
        assert result.step == index
    summary = timer.summary()
    assert summary["count"] == 3 and len(summary["seconds"]) == 3
    assert summary["linear_iters"] == [7, 5, 6] and summary["linear_iters_total"] == 18
    assert summary["steady_mean_seconds"] is not None

    explicit = timing.StepTimer(sync=lambda: None)
    explicit.time_step(lambda i: SimpleNamespace(linear_iters=None), 0)
    assert explicit.summary()["linear_iters"] is None
    assert explicit.summary()["steady_mean_seconds"] is None


def test_timed_reductions_forward_count_and_keep_the_protocol() -> None:
    timer = timing.PhaseTimer(sync=lambda: pytest.fail("reductions must not sync the device"))
    timed = timing.TimedReductions(SERIAL_REDUCTIONS, timer)
    assert isinstance(timed, ReductionProvider)
    assert timed.world_size() == 1
    assert timed.sum_floats((1.5, 2.0)) == (1.5, 2.0)
    assert timed.max_floats((3.0,)) == (3.0,)
    assert timed.min_floats((4.0,)) == (4.0,)
    assert timed.or_bits(5) == 5
    assert timer.count("reductions") == 4
    assert timed.reduces_on_device() is False


def test_a_reduction_on_the_device_is_timed_between_two_syncs() -> None:
    calls: list[object] = []
    provider = SimpleNamespace(
        reduces_on_device=lambda: True,
        reduce_lanes=lambda *args: calls.append(args),
        reduce_scalars=lambda *args: calls.append(args),
        sum_floats=lambda values: values,
    )
    timer = timing.PhaseTimer(sync=lambda: calls.append("sync"))
    timed = timing.TimedReductions(provider, timer)
    assert timed.reduces_on_device() is True
    timed.reduce_scalars(("a", "b"), "sum")
    timed.reduce_lanes("lanes", 3, "max")
    assert calls == ["sync", (("a", "b"), "sum"), "sync", "sync", ("lanes", 3, "max"), "sync"]
    calls.clear()
    assert timed.sum_floats((1.0,)) == (1.0,)
    assert calls == [] and timer.count("reductions") == 3
