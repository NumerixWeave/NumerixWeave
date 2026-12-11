"""The x-slab comparison detects halo faults by a wide margin.

A tolerance gate is only as good as its oracle: on a field that is uniform across the cut,
a missing diagonal stencil link or an out-of-date ghost plane changes nothing. These tests
inject each fault into the distributed run and require the comparison against the serial
run to fail by at least 1e3 times the f64 tolerance, while the fault-free run passes. In
check mode a skipped exchange leaves NaN in the ghost planes, and every rank must raise the
same ``FloatingPointError`` at the end of that step.
"""

from __future__ import annotations

import numpy as np
import pytest
from tipf_slab_programs import (
    rank_dropped_diagonals,
    rank_skipped_exchange,
    rank_stale_halo,
    tolerance,
    violation,
)

from tidist.testing import run_ranks

MARGIN = 1.0e3
RTOL = tolerance(np.float64)


def _ti_f64() -> dict:
    import taichi as ti

    return {"default_fp": ti.f64}


def _concat(results, key):
    return np.concatenate([r[key] for r in results], axis=0)


@pytest.mark.parametrize("name", ["2d_periodic_f64", "3d_dirichlet_x_f64"])
def test_missing_cross_cut_diagonals_fail_the_comparison(name: str, tmp_path) -> None:
    results = run_ranks(3, rank_dropped_diagonals, name, str(tmp_path), ti_init_kwargs=_ti_f64())
    serial = results[0]["serial"]
    assert violation(_concat(results, "true"), serial, RTOL) <= 1.0
    assert violation(_concat(results, "faulty"), serial, RTOL) >= MARGIN
    # On the bare front (uniform across the cut) the same fault is invisible: this is why the
    # comparisons perturb the state first.
    assert violation(_concat(results, "bare_faulty"), results[0]["serial_bare"], RTOL) <= 1.0


@pytest.mark.parametrize("name", ["2d_periodic_f64", "3d_dirichlet_x_f64"])
def test_stale_halo_fails_the_comparison(name: str, tmp_path) -> None:
    results = run_ranks(2, rank_stale_halo, name, str(tmp_path), ti_init_kwargs=_ti_f64())
    serial = results[0]["serial"]
    stale = np.concatenate([r["slab"]["steps"] for r in results], axis=0)
    assert violation(stale, serial["steps"], RTOL) >= MARGIN
    # The first step still used a fresh halo.
    first = np.concatenate([r["slab"]["one_step"] for r in results], axis=0)
    assert violation(first, serial["one_step"], RTOL) <= 1.0


def test_skipped_exchange_raises_the_same_error_on_every_rank(tmp_path) -> None:
    results = run_ranks(
        3, rank_skipped_exchange, "2d_periodic_f64", str(tmp_path), ti_init_kwargs=_ti_f64()
    )
    assert {r["type"] for r in results} == {"FloatingPointError"}
    assert len({r["message"] for r in results}) == 1
    assert "non-finite" in results[0]["message"]
    # Step 0 used a real exchange; the first skipped one is caught at the end of step 1.
    assert {r["steps_done"] for r in results} == {1}
