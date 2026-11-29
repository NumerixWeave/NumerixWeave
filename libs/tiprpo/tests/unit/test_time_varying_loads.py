"""``evaluate_time_varying``: the shared load-value contract checked against closed forms."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tiprpo.pre.loading import TIME_VARYING_KINDS, evaluate_time_varying


@pytest.mark.parametrize("t", [-1.0, 0.5, 1.0, 1.25, 2.0, 3.0])
def test_ramp_is_linear_inside_and_held_outside(t: float) -> None:
    want = float(np.interp(t, [1.0, 2.0], [0.5, 2.5]))
    got = evaluate_time_varying("ramp", t, start=0.5, end=2.5, t_start=1.0, t_end=2.0)
    assert got == pytest.approx(want, abs=1e-15)


def test_zero_length_ramp_is_a_step_at_its_start() -> None:
    kw = {"start": 1.0, "end": 3.0, "t_start": 2.0, "t_end": 2.0}
    assert evaluate_time_varying("ramp", 1.999, **kw) == 1.0
    assert evaluate_time_varying("ramp", 2.0, **kw) == 3.0


@pytest.mark.parametrize("t", [0.0, 0.3, 1.0, 1.7, 2.0, 5.0])
def test_cosine_ramp_eases_between_the_end_points(t: float) -> None:
    s = min(max(t / 2.0, 0.0), 1.0)
    want = 1.0 + 2.0 * 0.5 * (1.0 - math.cos(math.pi * s))
    got = evaluate_time_varying("cosine_ramp", t, start=1.0, end=3.0, t_start=0.0, t_end=2.0)
    assert got == pytest.approx(want, abs=1e-15)


@pytest.mark.parametrize("t", [0.0, 0.1, 0.25, 0.6, 1.0])
def test_cyclic_is_a_sine_and_ignores_start(t: float) -> None:
    got = evaluate_time_varying("cyclic", t, frequency=2.0, amplitude=0.3, start=9.0)
    assert got == pytest.approx(0.3 * math.sin(4.0 * math.pi * t), abs=1e-15)


def test_tabular_interpolates_and_holds_its_ends() -> None:
    table = [[0.0, 0.0], [1.0, 2.0], [3.0, -2.0]]
    for t in (-1.0, 0.5, 1.0, 2.0, 2.5, 9.0):
        want = float(np.interp(t, [0.0, 1.0, 3.0], [0.0, 2.0, -2.0]))
        assert evaluate_time_varying("tabular", t, table=table) == pytest.approx(want, abs=1e-15)
    assert evaluate_time_varying("tabular", 1.0, table=[]) == 0.0


def test_unknown_kind_is_refused() -> None:
    assert set(TIME_VARYING_KINDS) == {"ramp", "cosine_ramp", "cyclic", "tabular"}
    with pytest.raises(ValueError, match="unknown time-varying load type"):
        evaluate_time_varying("sawtooth", 0.0)
