"""One KKS ``implicit_fd`` step on x-slabs: the frozen gate at a cut, and a failure on one rank.

The activity gate reads ``phis`` at neighbours, and a missing exchange before it raises nothing:
the gate of the cells next to the cut just stays closed. The gate a step freezes is therefore
compared with the serial one, and the same comparison with the exchange left out must fail at the
cut.
"""

from __future__ import annotations

import numpy as np
import pytest
from tipf_kks_implicit_programs import (
    QUANTITIES,
    rank_kks_gate_at_the_cut,
    rank_kks_implicit_failure,
    rank_kks_subcycle_retry,
)
from tipf_kks_slab_programs import violation
from tipf_slab_programs import ti_init_kwargs

from tidist.testing import run_ranks

UPDATES = ["explicit", "subcycled", "linearly_implicit"]
#: The solve's tolerance, as in the comparison of whole runs.
RTOL = 1.0e-6


def _gate(skip_refresh: bool, tmp_path) -> tuple[np.ndarray, np.ndarray, int]:
    results = run_ranks(
        2,
        rank_kks_gate_at_the_cut,
        str(tmp_path),
        skip_refresh,
        ti_init_kwargs=ti_init_kwargs("f64"),
        timeout=600,
    )
    assert {r["skipped"] for r in results} == {int(skip_refresh)}
    cut = results[0]["cut"]
    assert len(results[0]["gate"]) == cut
    serial = results[0]["serial"]
    # The last plane below the cut is pure solid; only its neighbour across the cut opens it.
    assert np.all(serial[cut - 1] > 0) and np.all(serial[cut - 2] == 0)
    return np.concatenate([r["gate"] for r in results], axis=0), serial, cut


def test_the_frozen_gate_equals_the_serial_one(tmp_path) -> None:
    gate, serial, _ = _gate(False, tmp_path)
    np.testing.assert_array_equal(gate, serial)


def test_a_gate_frozen_without_the_refresh_is_wrong_at_the_cut(tmp_path) -> None:
    gate, serial, cut = _gate(True, tmp_path)
    assert np.all(gate[cut - 1] == 0)
    np.testing.assert_array_equal(np.delete(gate, cut - 1, 0), np.delete(serial, cut - 1, 0))


@pytest.mark.parametrize("ranks", [2, pytest.param(3, marks=pytest.mark.slow)])
@pytest.mark.parametrize("update", UPDATES)
@pytest.mark.parametrize(
    ("fault", "error", "text"),
    [
        ("nonfinite_rate", "RuntimeError", "did not converge"),
        ("c_range", "FloatingPointError", "ImplicitFDStrategy step 0: c outside [0, 1]"),
        ("unequal_dt_c", "CollectiveFailure", "dt_c"),
    ],
)
def test_a_failure_on_one_rank_raises_on_every_rank(
    fault, error, text, update, ranks, tmp_path
) -> None:
    results = _fail(ranks, fault, update, tmp_path)
    assert results[0]["type"] == error, results[0]
    assert text in results[0]["message"]
    if fault == "unequal_dt_c":
        assert results[0]["refreshes"] == 0
    if fault != "c_range":
        assert all(r["unchanged"] for r in results)


def test_a_dt_above_the_explicit_limit_is_refused_before_any_exchange(tmp_path) -> None:
    results = _fail(2, "large_dt", "explicit", tmp_path)
    assert results[0]["type"] == "ValueError"
    assert "dt must be <= dt_c" in results[0]["message"]
    assert results[0]["refreshes"] == 0 and all(r["unchanged"] for r in results)


@pytest.mark.parametrize("fault", ["nonfinite_c_rate", "cg_maxiter"])
def test_a_failed_concentration_solve_raises_on_every_rank(fault, tmp_path) -> None:
    results = _fail(2, fault, "linearly_implicit", tmp_path)
    assert results[0]["type"] == "RuntimeError", results[0]
    assert "the CG solve did not converge" in results[0]["message"]
    assert all(r["c_unchanged"] for r in results)


def _retry(ranks: int, max_substeps: int, tmp_path) -> tuple[list[dict], dict, list[dict]]:
    results = run_ranks(
        ranks,
        rank_kks_subcycle_retry,
        str(tmp_path),
        max_substeps,
        ti_init_kwargs=ti_init_kwargs("f64"),
        timeout=900,
    )
    runs, serial = [r["slab"] for r in results], results[0]["serial"]
    assert serial["planned"] == 10
    for key in ("type", "message", "calls", "n_sub", "retries", "partition_nonconverged"):
        assert len({r[key] for r in runs}) == 1, (key, [r[key] for r in runs])
    for key in ("type", "message", "calls", "n_sub", "retries"):
        assert runs[0][key] == serial[key], key
    assert all(r["dt_restored"] for r in [*runs, serial])
    return runs, serial, results


@pytest.mark.parametrize("ranks", [2, pytest.param(3, marks=pytest.mark.slow)])
def test_a_bad_concentration_on_one_rank_repeats_the_subcycle_on_every_rank(
    ranks, tmp_path
) -> None:
    runs, serial, results = _retry(ranks, 1024, tmp_path)
    assert (serial["type"], serial["n_sub"], serial["retries"]) == (None, 20, 1)
    for quantity in QUANTITIES:
        if quantity != "phis_rates":  # the solve's error over dt
            dist = np.concatenate([r["state"][quantity] for r in runs], axis=0)
            assert violation(dist, serial["state"][quantity], RTOL) <= 1.0, quantity
    # Every run equals the one that starts with the refined count, first coefficients included.
    pairs = [(r["slab"], r["slab_clean"]) for r in results]
    for retried, clean in [*pairs, (serial, results[0]["serial_clean"])]:
        assert (clean["type"], clean["n_sub"], clean["retries"]) == (None, 20, 0)
        planned, used = retried["planned"], retried["coefficients"]
        assert np.any(used[planned - 1] != used[0]), "the projection changed no phase"
        for index, expected in enumerate(clean["coefficients"]):
            np.testing.assert_array_equal(used[planned + index], expected, err_msg=str(index))
        for quantity in QUANTITIES:
            np.testing.assert_array_equal(
                retried["state"][quantity], clean["state"][quantity], err_msg=quantity
            )


def test_an_exhausted_subcycle_raises_on_every_rank(tmp_path) -> None:
    runs, _, _ = _retry(2, 10, tmp_path)
    assert runs[0]["type"] == "RuntimeError"
    assert "n_sub=10" in runs[0]["message"] and "max_substeps=10" in runs[0]["message"]
    # Rolled back: c is the step-start concentration.
    assert all(r["c_unchanged"] for r in runs)


def _fail(ranks: int, fault: str, update: str, tmp_path) -> list[dict]:
    results = run_ranks(
        ranks,
        rank_kks_implicit_failure,
        fault,
        update,
        str(tmp_path),
        ti_init_kwargs=ti_init_kwargs("f64"),
        timeout=600,
    )
    for key in ("type", "message", "refreshes"):
        assert len({r[key] for r in results}) == 1, (key, results)
    # No exchange is left in flight for the next step to trip over.
    assert {r["in_flight"] for r in results} == {()}
    return results
