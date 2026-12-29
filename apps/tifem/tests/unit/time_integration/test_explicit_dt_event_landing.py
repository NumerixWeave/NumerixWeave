"""Explicit dt near events: a remainder below 1e-9 of the step is absorbed, events are hit exactly.

``ExplicitDynamicStrategy._resolve_explicit_dt`` clips dt to the next ramp start, ramp end or
end time. A step that would stop short of one by less than ``_EVENT_ABSORB_RTOL`` of itself
takes the remainder (no sliver step afterwards), never growing past ``(1 + 1e-9)`` of the CFL
dt, and a step that ends on an event lands on it exactly in floating point. The GTN strategy
takes its dt from the same rule.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tifem.Sim_managers.strategies.explicit_dynamic import (
    _EVENT_ABSORB_RTOL,
    ExplicitDynamicStrategy,
)
from tifem.Sim_managers.strategies.explicit_dynamic_gtn import ExplicitDynamicGTNStrategy


def _ramp(t_start: float, t_end: float) -> SimpleNamespace:
    return SimpleNamespace(
        field="velocity",
        value=SimpleNamespace(type="ramp", t_start=t_start, t_end=t_end),
    )


def _strategy(
    dt_cfl: float,
    total: float,
    ramps: tuple[tuple[float, float], ...] = (),
    cls: type = ExplicitDynamicStrategy,
):
    """A strategy built without ``initialize``: CFL dt ``dt_cfl``, no deformed-mesh rescale."""
    strategy = cls.__new__(cls)
    strategy._config = SimpleNamespace(
        solver=SimpleNamespace(time=SimpleNamespace(total=total)),
        boundary_conditions=SimpleNamespace(dirichlet=[_ramp(a, b) for a, b in ramps]),
    )
    strategy._dt_base = dt_cfl
    strategy._cfl_h0 = None
    strategy._time = 0.0
    strategy._step_count = 0
    strategy._dt = 0.0
    strategy._sim = None
    strategy._mech_op = None
    return strategy


def _advance(strategy) -> tuple[float, float]:
    """One step of the explicit time march: ``(dt, end time)``, as ``_step`` takes them."""
    strategy.dt = strategy._resolve_explicit_dt(strategy._time)
    strategy._time = strategy._step_end_time()
    return strategy._dt, strategy._time


def _march(strategy, total: float, t0: float = 0.0, stop: float | None = None):
    """Steps and end times from ``t0`` until ``stop`` (default ``total``), as the run loop does."""
    strategy._time = t0
    stop = total if stop is None else stop
    steps, times = [], []
    while strategy._time < stop:
        dt, t = _advance(strategy)
        steps.append(dt)
        times.append(t)
    return steps, times


def test_remainder_below_threshold_is_absorbed_into_the_step():
    dt = 1.0e-6
    total = 1.0 + 0.5e-9 * dt
    strategy = _strategy(dt, total)
    strategy._time = 1.0 - dt
    step, t = _advance(strategy)
    assert t == total
    assert dt < step <= dt * (1.0 + _EVENT_ABSORB_RTOL)


def test_remainder_above_threshold_is_its_own_step():
    dt = 1.0e-6
    total = 1.0 + 2.0e-9 * dt
    strategy = _strategy(dt, total)
    strategy._time = 1.0 - dt
    step, t = _advance(strategy)
    assert step == dt
    assert t == 1.0 - dt + dt
    assert t < total


def test_step_to_a_ramp_end_lands_on_it_exactly():
    # No float dt gives 7.64e-7 + dt == 3.32e-6; the step's end time is the event itself.
    t0, t_end = 7.64e-7, 3.32e-6
    assert t0 + (t_end - t0) != t_end
    strategy = _strategy(1.0e-5, 1.0e-5, ramps=((-1.0e-5, t_end),))
    strategy._time = t0
    step, t = _advance(strategy)
    assert step == t_end - t0
    assert t == t_end


def test_end_time_ignores_a_landing_resolved_for_another_step():
    strategy = _strategy(1.0e-5, 1.0e-5, ramps=((-1.0e-5, 3.32e-6),))
    strategy._resolve_explicit_dt(7.64e-7)
    strategy._time, strategy._dt = 1.0e-6, 2.0e-7
    assert strategy._step_end_time() == 1.0e-6 + 2.0e-7


def test_ramp_start_and_end_time_are_landed_on_exactly():
    t_start, t_end, total = 0.7 + 0.2, 1.3, 2.1
    strategy = _strategy(0.7, total, ramps=((t_start, t_end),))
    steps, times = _march(strategy, total)
    assert all(0.0 < s <= 0.7 * (1.0 + _EVENT_ABSORB_RTOL) for s in steps)
    assert t_start in times
    assert t_end in times
    assert times[-1] == total


@pytest.mark.parametrize("n_steps", [3, 7, 86, 1000])
def test_uniform_steps_never_leave_a_sliver_at_the_end(n_steps):
    # total / dt_cfl is n_steps up to rounding: the accumulated sum reaches total within a few
    # ulps, which used to leave one extra 1e-20-scale step.
    total = 2.0e-7
    dt = total / n_steps
    strategy = _strategy(dt, total)
    steps, times = _march(strategy, total)
    assert times[-1] == total
    assert len(steps) == n_steps
    assert max(steps) <= dt * (1.0 + _EVENT_ABSORB_RTOL)
    assert min(steps) > 0.5 * dt


def test_ramp_window_thirds_land_on_the_ramp_end_without_a_sliver():
    t_start, t_end = 1.0e-6, 1.0e-6 + 1.1e-7
    strategy = _strategy(1.0e-6, 3.0e-6, ramps=((t_start, t_end),))
    steps, times = _march(strategy, 3.0e-6, t0=t_start, stop=t_end)
    assert times[-1] == t_end
    assert len(steps) == 3


@pytest.mark.parametrize("frac", [0.0, 0.3e-9, 0.99e-9, 1.01e-9, 1.0e-6, 0.5])
def test_step_never_exceeds_the_cfl_dt_beyond_the_absorb_tolerance(frac):
    dt = 3.0e-9
    total = 10.0 * dt + frac * dt
    strategy = _strategy(dt, total)
    steps, times = _march(strategy, total)
    assert max(steps) <= dt * (1.0 + _EVENT_ABSORB_RTOL)
    assert times[-1] == total
    assert len(steps) == (10 if frac < _EVENT_ABSORB_RTOL else 11)


def _gtn_strategy(dt_cfl: float, total: float, ramps=()):
    strategy = _strategy(dt_cfl, total, ramps, cls=ExplicitDynamicGTNStrategy)
    calls: list[str] = []
    for name in (
        "_update_bcs",
        "_apply_predictor_velocity_bcs",
        "_update_displacement",
        "_apply_displacement_bcs",
        "_check_element_failure",
        "_assemble_internal_forces",
        "_update_acceleration_velocity",
        "_apply_velocity_bcs",
        "_swap_state",
    ):
        setattr(strategy, name, lambda *args, _n=name: calls.append(_n))
    sim_dt: list[float] = []
    strategy._sim = SimpleNamespace(dt=None)
    strategy._update_stress = lambda: sim_dt.append(strategy._sim.dt)
    return strategy, sim_dt


def _run(strategy, total: float) -> list:
    results = []
    while strategy._time < total:
        strategy._step_count += 1
        result = strategy._step()
        strategy._time = result.time
        results.append(result)
    return results


def test_gtn_strategy_lands_exactly_on_the_end_time():
    # Demo 04's window: a CFL dt of 2.35e-9 s used to run 86 full steps past 2e-7 s.
    total, dt = 2.0e-7, 2.35e-9
    strategy, sim_dt = _gtn_strategy(dt, total)
    results = _run(strategy, total)
    assert results[-1].time == total
    assert len(results) == 86
    assert results[-1].dt == pytest.approx(total - 85 * dt, rel=1e-6)
    # The stress update sees each step's own dt.
    assert sim_dt == [r.dt for r in results]


def test_gtn_strategy_lands_exactly_on_a_ramp_end():
    total, dt = 1.0e-6, 1.0e-7
    t_start, t_end = 2.5e-7, 2.5e-7 + 4.0e-8
    strategy, _ = _gtn_strategy(dt, total, ramps=((t_start, t_end),))
    times = [r.time for r in _run(strategy, total)]
    assert t_start in times
    assert t_end in times
    assert times[-1] == total
    steps = [b - a for a, b in zip([0.0, *times], times)]
    assert max(steps) <= dt * (1.0 + _EVENT_ABSORB_RTOL)
