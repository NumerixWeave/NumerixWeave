"""The failure message of a path step names the acceptance guard that refused its last attempt."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from tifem.Sim_managers.strategies._path_following import _guard_hint

_CFG = SimpleNamespace(max_step_growth=100.0, max_measure_reversal=20.0, max_residual_growth=None)


@pytest.mark.parametrize(
    ("record", "key", "value"),
    [
        (
            {"failure": "ds_below_min", "last_failure": "rejected:step_growth"},
            "max_step_growth",
            "100.0",
        ),
        (
            {
                "failure": "step_rejected:measure_reversal",
                "last_failure": "rejected:measure_reversal",
            },
            "max_measure_reversal",
            "20.0",
        ),
        (
            {"failure": "corrector_failed:residual_growth", "last_failure": "residual_growth"},
            "max_residual_growth",
            "None",
        ),
    ],
)
def test_a_guard_refusal_names_the_guard_and_its_key(record, key, value):
    hint = _guard_hint(record, _CFG)
    guard = key.removeprefix("max_")
    assert f"acceptance guard {guard} refused it" in hint
    assert f"solver.arc_length.{key} = {value}" in hint


@pytest.mark.parametrize(
    "record",
    [
        {"failure": "ds_below_min", "last_failure": "max_corrector_iters"},
        {"failure": "corrector_failed:inner_solve_failed", "last_failure": "inner_solve_failed"},
        {"failure": "step_rejected:a node reached a roller axis", "last_failure": None},
        {"failure": "ds_below_min"},
    ],
)
def test_other_failures_get_no_guard_hint(record):
    assert _guard_hint(record, _CFG) == ""


@pytest.mark.parametrize(
    ("name", "words"),
    [("lambda_not_positive", "load factor"), ("actuator_load_not_positive", "a driven roller")],
)
def test_an_admissibility_refusal_is_named(name, words):
    hint = _guard_hint({"failure": "ds_below_min", "last_failure": f"rejected:{name}"}, _CFG)
    assert "Refused by the dissipation control's admissibility" in hint
    assert words in hint


def test_an_energy_step_that_failed_before_the_indirect_retry_is_named():
    record = {
        "failure": "ds_below_min",
        "last_failure": "max_corrector_iters",
        "energy_failure": "ds_below_min",
        "energy_last_failure": "rejected:actuator_load_not_positive",
    }
    hint = _guard_hint(record, _CFG)
    assert "energy-controlled attempt failed first" in hint
    assert "a driven roller" in hint and "lifted off" in hint
    assert hint.endswith("the indirect control then failed from the same base")


def test_a_line_search_that_ran_out_names_the_selector():
    cfg = SimpleNamespace(**vars(_CFG), line_search="armijo")
    record = {"failure": "ds_below_min", "last_failure": "line_search_failed"}
    hint = _guard_hint(record, cfg)
    assert "solver.arc_length.line_search = 'armijo'" in hint
    assert "not a descent direction" in hint
