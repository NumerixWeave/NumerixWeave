"""Staggered fracture on x slabs with FISTA with its three step rules and PDAS-CG, against the serial run."""

from __future__ import annotations

import pytest
from tifft_bounded_damage_checks import (
    RANKS,
    check_the_damage_does_not_heal,
    check_the_reported_residuals,
    check_the_serial_run,
    run_cases,
)

DIMS = {
    "fista-analytic": (7, 5, 4),
    "fista-power": (8, 5, 4),
    "fista-diagonal": (7, 5, 4),
    "pdas-cg": (7, 5, 4),
}


@pytest.fixture(scope="module")
def runs(kernels, tmp_path_factory):
    return run_cases(kernels, tmp_path_factory.mktemp("bounded"), DIMS)


@pytest.mark.parametrize("ranks", RANKS)
@pytest.mark.parametrize("case", DIMS)
def test_the_ranks_reproduce_the_serial_fracture(runs, case, ranks):
    check_the_serial_run(runs, case, ranks)


@pytest.mark.parametrize("ranks", RANKS)
@pytest.mark.parametrize("case", DIMS)
def test_the_damage_does_not_heal(runs, case, ranks):
    check_the_damage_does_not_heal(runs, case, ranks)


def test_the_serial_operator_confirms_the_reported_damage_residuals(kernels, runs):
    check_the_reported_residuals(kernels, runs)
