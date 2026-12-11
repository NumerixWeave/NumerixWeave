"""Opt-in timers (``NW_TIPF_TIMING``) of x-slab runs on loopback ranks, and their absence.

With the variable set, the rank record of an explicit run carries one timed step per step
and one halo refresh of ``phis`` per step; an ``imex_fd`` run reports the operator's
``applications`` counter with one timed matvec and one operand exchange per application,
the MINRES iterations the steps reported, and the timed reductions. Without it the record
has no ``timings`` and the manager reports none. Runs under the test harness are not started
through ``python -m tipf.parallel``, so their ``device`` is ``null``.
"""

from __future__ import annotations

import pytest
from tipf_slab_programs import ti_init_kwargs
from tipf_timing_programs import rank_explicit_timed, rank_imex_timed

from tidist.testing import run_ranks
from tipf.parallel.timing import TIMING_ENV

STEPS = 3


def test_explicit_run_records_step_and_exchange_timings(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv(TIMING_ENV, "1")
    results = run_ranks(
        2,
        rank_explicit_timed,
        "3d_dirichlet_x_f64",
        str(tmp_path),
        STEPS,
        ti_init_kwargs=ti_init_kwargs("f64"),
    )
    for result in results:
        record = result["record"]
        assert record["device"] is None
        timings = record["timings"]
        assert timings == result["timings"]
        steps = timings["steps"]
        assert steps["count"] == STEPS and len(steps["seconds"]) == STEPS
        assert steps["linear_iters"] is None
        # Binary explicit refreshes phis once per step, blocking; the setup fill is excluded.
        assert timings["exchange"]["refresh"]["count"] == STEPS
        assert timings["exchange"]["refresh"]["seconds"] > 0.0
        assert timings["first_step"]["exchange"]["refresh"]["count"] == 1
        assert "imex" not in timings


def test_imex_run_records_applications_matvec_exchange_and_reductions(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setenv(TIMING_ENV, "1")
    results = run_ranks(
        2,
        rank_imex_timed,
        "imex_3d_neumann_f64",
        str(tmp_path),
        STEPS,
        ti_init_kwargs=ti_init_kwargs("f64"),
    )
    for result in results:
        timings = result["record"]["timings"]
        imex = timings["imex"]
        steps = timings["steps"]
        assert steps["count"] == STEPS
        assert imex["solves"] == STEPS
        assert imex["iterations"] == steps["linear_iters_total"] > 0
        # One stencil pass and one operand exchange per operator application.
        assert imex["applications"] > imex["iterations"]
        assert imex["matvec"]["count"] == imex["applications"]
        assert imex["exchange"]["refresh"]["count"] == imex["applications"]
        # MINRES reduces at least twice per iteration on two ranks.
        assert imex["reductions"]["count"] >= 2 * imex["iterations"]
        assert imex["solve"]["seconds"] >= imex["matvec"]["seconds"]
        first = timings["first_step"]["imex"]
        assert first["solves"] == 1 and 0 < first["applications"] < imex["applications"]
        assert "exchange" not in timings  # imex_fd builds no model-field exchange
    assert len({r["timings"]["imex"]["applications"] for r in results}) == 1


@pytest.mark.parametrize("program", [rank_explicit_timed, rank_imex_timed])
def test_no_timings_without_the_variable(program, monkeypatch, tmp_path) -> None:
    monkeypatch.delenv(TIMING_ENV, raising=False)
    name = "3d_dirichlet_x_f64" if program is rank_explicit_timed else "imex_3d_neumann_f64"
    results = run_ranks(
        2, program, name, str(tmp_path), STEPS, ti_init_kwargs=ti_init_kwargs("f64")
    )
    for result in results:
        assert "timings" not in result["record"]
        assert result["record"]["device"] is None
        assert result["timings"] is None


def test_serial_run_reports_step_timings_only(monkeypatch, tmp_path) -> None:
    from tipf_slab_programs import scenario_config

    from tipf.Sim_managers.config.schema import SimConfig
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    raw = scenario_config("3d_dirichlet_x_f64", tmp_path, decomposition="none", n_steps=STEPS)
    monkeypatch.setenv(TIMING_ENV, "1")
    manager = UnifiedSimManager(SimConfig.model_validate(raw))
    manager.run()
    timings = manager.timings()
    assert set(timings) == {"steps", "first_step"} and timings["steps"]["count"] == STEPS
    assert timings["first_step"] == {}
    monkeypatch.delenv(TIMING_ENV)
    manager.run()
    assert manager.timings() is None
