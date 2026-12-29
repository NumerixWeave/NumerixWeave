"""Entry checks of the slab IMEX integrator and its step.

Unlike the serial integrator, the slab step refuses a NaN ``dt`` at entry, on every rank
alike, before any exchange; zero and negative ``dt`` are refused too, and the state is
untouched. The constructor refuses a negative or NaN ``stiff_coeff``, an unknown solver and an
FGMRES basis beyond the index range before it allocates a field or builds a schedule. Its timings stay readable when the
operator's exchange was replaced by one that keeps no timer.
"""

from __future__ import annotations

import functools
import math

import numpy as np
import pytest
from tipf_imex_slab_programs import rank_imex_steps
from tipf_imex_validation_programs import (
    rank_bad_slab_arguments,
    rank_timings_with_replaced_exchange,
)
from tipf_slab_programs import ti_init_kwargs

from tidist.testing import run_ranks

SHAPE = (7, 5)
FACES = {
    "x_min": ("neumann", None),
    "x_max": ("neumann", None),
    "y_min": ("periodic", None),
    "y_max": ("periodic", None),
}


@pytest.mark.parametrize("dt", [math.nan, 0.0, -0.25], ids=["nan", "zero", "negative"])
def test_slab_step_refuses_a_dt_that_is_not_positive(dt: float) -> None:
    phi = np.random.default_rng(3).uniform(0.0, 1.0, size=SHAPE)
    per_rank = run_ranks(
        2,
        functools.partial(rank_imex_steps, serial=False),
        SHAPE,
        FACES,
        phi,
        None,
        [dt],
        0.5,
        ti_init_kwargs=ti_init_kwargs("f64"),
    )
    for result in per_rank:
        assert result["error"]["type"] == "ValueError"
        assert "requires dt > 0" in result["error"]["message"]
        assert result["steps"] == []
        assert result["exchanges"] == 0
    stacked = np.concatenate([r["state_after_error"] for r in per_rank], axis=0)
    np.testing.assert_array_equal(stacked, phi)


@pytest.mark.parametrize(
    ("arguments", "needle"),
    [
        ({"stiff_coeff": -1.0}, "stiff_coeff must be >= 0"),
        ({"stiff_coeff": math.nan}, "stiff_coeff must be >= 0"),
        ({"solver": "cg"}, "solver must be one of"),
        # 21 vectors of the 4 x 5 owned layout hold 420 entries.
        ({"solver": "fgmres", "basis_limit": 419}, "a Krylov basis of 21 vectors"),
    ],
    ids=["negative_coeff", "nan_coeff", "unknown_solver", "fgmres_basis"],
)
def test_bad_arguments_fail_before_any_allocation_or_schedule(arguments, needle) -> None:
    per_rank = run_ranks(
        2, rank_bad_slab_arguments, arguments, ti_init_kwargs=ti_init_kwargs("f64")
    )
    for result in per_rank:
        assert result["error"]["type"] == "ValueError", result
        assert needle in result["error"]["message"]
        assert result["allocations"] == 0
        assert result["schedules"] == 0


@pytest.mark.parametrize(
    "arguments", [{}, {"solver": "fgmres", "basis_limit": 420}], ids=["minres", "fgmres"]
)
def test_valid_arguments_allocate_and_build_the_operand_schedule(arguments) -> None:
    # The counters of the test above do see an integrator's allocations and its schedule, and
    # a basis that just fits is taken.
    per_rank = run_ranks(
        2, rank_bad_slab_arguments, arguments, ti_init_kwargs=ti_init_kwargs("f64")
    )
    for result in per_rank:
        assert result["error"] is None
        assert result["allocations"] > 0
        assert result["schedules"] == 1


def test_timings_with_an_exchange_replaced_by_one_without_a_timer() -> None:
    per_rank = run_ranks(
        2, rank_timings_with_replaced_exchange, ti_init_kwargs=ti_init_kwargs("f64")
    )
    for result in per_rank:
        assert result["exchange"] == {}
        # Every application went through the replacement.
        assert result["refreshes"] == result["applications"] > 0
