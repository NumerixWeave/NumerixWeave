"""A backward-Euler step that fails on x-slabs raises the same error on every rank.

Each fault is injected into one step. Every rank must raise the same exception with the same
text, after the same number of residual evaluations and exchanges, and ``phis`` must hold the
step-start state. A decision taken from one rank's values would show as a differing message or
count, or as ranks waiting for each other until the harness stops them.
"""

from __future__ import annotations

import pytest
from tipf_implicit_slab_programs import rank_build_failure, rank_step_failure
from tipf_slab_programs import ti_init_kwargs

from tidist.testing import run_ranks

RANKS = [2, pytest.param(3, marks=pytest.mark.slow)]


def _fail(ranks: int, fault: str, krylov: str, tmp_path) -> list[dict]:
    results = run_ranks(
        ranks,
        rank_step_failure,
        fault,
        krylov,
        str(tmp_path),
        ti_init_kwargs=ti_init_kwargs("f64"),
        timeout=300,
    )
    for key in ("type", "message", "evaluations", "refreshes", "status"):
        assert len({r[key] for r in results}) == 1, (key, results)
    assert all(r["unchanged"] for r in results)
    return results


@pytest.mark.parametrize("krylov", ["gmres", "fgmres"])
def test_check_mode_reports_a_perturbed_evaluation_without_a_refresh(krylov, tmp_path) -> None:
    results = _fail(2, "skipped_refresh", krylov, tmp_path)
    assert results[0]["type"] in ("RuntimeError", "FloatingPointError"), results[0]
    assert all(r["skipped"] > 0 for r in results)


@pytest.mark.parametrize("ranks", RANKS)
@pytest.mark.parametrize(
    ("fault", "status"),
    [("max_iters", "max_iters"), ("line_search", "failed"), ("nonfinite_rate", "failed")],
)
def test_a_failed_newton_solve_raises_on_every_rank(ranks, fault, status, tmp_path) -> None:
    results = _fail(ranks, fault, "gmres", tmp_path)
    assert results[0]["type"] == "RuntimeError"
    assert "did not converge" in results[0]["message"]
    assert results[0]["status"] == status


def test_a_failed_fgmres_newton_solve_raises_on_every_rank(tmp_path) -> None:
    results = _fail(2, "nonfinite_rate", "fgmres", tmp_path)
    assert results[0]["type"] == "RuntimeError", results[0]
    assert "did not converge" in results[0]["message"]
    assert results[0]["status"] == "failed"


@pytest.mark.parametrize(
    ("fault", "error", "text"),
    [("unequal_dt", "CollectiveFailure", "dt"), ("zero_dt", "ValueError", "model.dt > 0")],
)
def test_a_bad_dt_is_refused_before_any_exchange(fault, error, text, tmp_path) -> None:
    results = _fail(2, fault, "gmres", tmp_path)
    assert results[0]["type"] == error
    assert text in results[0]["message"]
    assert results[0]["evaluations"] == results[0]["refreshes"] == 0


@pytest.mark.parametrize("where", ["strategy", "lift"])
def test_an_allocation_failure_on_one_rank_raises_on_every_rank(where, tmp_path) -> None:
    results = run_ranks(
        2, rank_build_failure, where, str(tmp_path), ti_init_kwargs=ti_init_kwargs("f64")
    )
    assert {r["type"] for r in results} == {"RuntimeError"}
    assert len({r["message"] for r in results}) == 1
    assert results[0]["message"].startswith("rank 1: ")
    assert "injected allocation failure" in results[0]["message"]
    assert [r["cause"] for r in results] == [None, "MemoryError"]
