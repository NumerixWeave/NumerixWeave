"""The slab halo exchange of named fields, bound as tidist distributed fields.

Three ranks own 3, 3 and 2 planes of an 8-plane grid, so the last rank has a padding plane.
Every storage plane of every rank is checked against slices of the global array: owned
planes keep their values, a ghost plane holds the plane it mirrors (wrapped when periodic),
the ghost beyond a bounded domain edge and the padding keep the sentinel, or NaN in check
mode. A split refresh delivers the owned values as they were when it was posted. The bound
fields move the same values and bytes, and build the same schedules (one per field,
labelled by name), as schedules built directly with ``ctx.schedules.slab``.
"""

from __future__ import annotations

import numpy as np
import pytest
from tipf_halo_field_programs import (
    SENTINEL,
    SHIFT,
    rank_bad_depths,
    rank_halo_fields,
    rank_repeated_start,
)

from tidist.testing import run_ranks

SHAPE = (8, 5)
RANKS = 3
RTOL = 1.0e-10


def _global_arrays() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    scalar = rng.uniform(0.5, 1.5, size=SHAPE)
    vector = rng.uniform(0.5, 1.5, size=(*SHAPE, 3, 2))
    return scalar, vector


def _expected(result: dict, values: np.ndarray, periodic: bool, check: bool, shift: float):
    """The storage a correct refresh leaves on one rank (NumPy oracle)."""
    start, stop = result["owned"]
    lo, hi = result["storage_owned"]
    n = SHAPE[0]
    fill = np.nan if check else SENTINEL
    out = np.full(result["a" if values.ndim == 2 else "b"].shape, fill)
    out[lo:hi] = values[start:stop] + shift
    for plane, source in ((lo - 1, start - 1), (hi, stop)):
        if 0 <= source < n:
            out[plane] = values[source]
        elif periodic:
            out[plane] = values[source % n]
    return out


def _violation(actual: np.ndarray, expected: np.ndarray) -> float:
    """max |d - s| / (rtol·max|s|); NaN must match NaN, anything else counts as infinite."""
    nan_a, nan_e = np.isnan(actual), np.isnan(expected)
    if np.any(nan_a != nan_e):
        return np.inf
    keep = ~nan_e
    scale = RTOL * max(np.max(np.abs(expected[keep])), 1.0)
    return float(np.max(np.abs(actual[keep] - expected[keep])) / scale)


def _run(periodic: bool, bound: bool, check: bool, bind_periodic=None):
    scalar, vector = _global_arrays()
    results = run_ranks(
        RANKS,
        rank_halo_fields,
        SHAPE,
        periodic,
        scalar,
        vector,
        bound,
        check,
        bind_periodic,
        ti_init_kwargs=_ti_f64(),
    )
    return scalar, vector, results


def _ti_f64() -> dict:
    import taichi as ti

    return {"default_fp": ti.f64}


@pytest.mark.parametrize("check", [False, True], ids=["plain", "check"])
@pytest.mark.parametrize("periodic", [False, True], ids=["bounded", "periodic"])
def test_bound_fields_refresh_every_plane_like_the_global_array(periodic, check) -> None:
    scalar, vector, results = _run(periodic, True, check)
    for result in results:
        assert _violation(result["a"], _expected(result, scalar, periodic, check, 0.0)) == 0.0
        # The split refresh sent the owned values as they were when it was posted.
        assert _violation(result["b"], _expected(result, vector, periodic, check, SHIFT)) == 0.0
        assert result["in_flight"] == ("b",)
        assert result["refreshes"] == 2
        calls = {name: c["calls"] for name, c in result["counters"].items()}
        assert calls["a"]["refresh"] == 1 and calls["a"]["begin_refresh"] == 0
        assert calls["b"]["refresh"] == 0 and calls["b"]["begin_refresh"] == 1
        if not check:
            for name in ("a", "b"):
                assert result["counters"][name]["bytes_sent"] == result["bytes"][name]["sent"]
                assert (
                    result["counters"][name]["bytes_received"] == result["bytes"][name]["received"]
                )


@pytest.mark.parametrize("periodic", [False, True], ids=["bounded", "periodic"])
def test_bound_fields_move_what_directly_built_schedules_move(periodic) -> None:
    _, _, bound = _run(periodic, True, False)
    _, _, direct = _run(periodic, False, False)
    for mine, theirs in zip(bound, direct, strict=True):
        assert np.array_equal(mine["a"], theirs["a"])
        assert np.array_equal(mine["b"], theirs["b"])
        assert mine["bytes"] == theirs["bytes"]
        assert mine["refreshes"] == theirs["refreshes"]
        assert mine["records"] == theirs["records"]
        assert [r["label"] for r in mine["records"]] == ["a", "b"]


def test_a_wrong_topology_fails_the_oracle_by_far() -> None:
    # Bound as bounded on a periodic grid: the wrapped ghost planes are never written.
    scalar, _, results = _run(True, True, False, bind_periodic=False)
    worst = 0.0
    for result in results:
        expected = _expected(result, scalar, True, False, 0.0)
        actual = result["a"]
        scale = RTOL * np.max(np.abs(expected))
        worst = max(worst, float(np.max(np.abs(actual - expected)) / scale))
    assert worst >= 1.0e3


@pytest.mark.parametrize(
    "depth", [0, False, True, 1.0, -1], ids=["0", "False", "True", "1.0", "-1"]
)
def test_a_depth_that_is_not_an_int_of_at_least_one_is_refused_before_binding(depth) -> None:
    results = run_ranks(2, rank_bad_depths, {"a": depth}, ti_init_kwargs=_ti_f64())
    for result in results:
        assert result["error"]["type"] == "ValueError", result
        assert "depths must be ints >= 1" in result["error"]["message"]
        assert result["schedules"] == 0


def test_a_valid_depth_binds_one_schedule() -> None:
    results = run_ranks(2, rank_bad_depths, {"a": 1}, ti_init_kwargs=_ti_f64())
    assert all(r["error"] is None and r["schedules"] == 1 for r in results)


def test_a_repeated_start_is_refused_before_it_poisons() -> None:
    results = run_ranks(2, rank_repeated_start, ti_init_kwargs=_ti_f64())
    for result in results:
        assert result["error"]["type"] == "ScheduleError", result
        assert result["poisons"] == (1, 1)
        # The first exchange completed: the periodic ghosts hold the owners' ones, not NaN.
        assert result["ghosts"] == [1.0, 1.0]
        assert result["in_flight"] == ()
