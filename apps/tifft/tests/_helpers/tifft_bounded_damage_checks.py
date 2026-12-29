"""Comparisons of whole x-slab runs with bounded phase solvers against the serial run.

The serial run takes the full complex transform and reductions over one process, so it shares
neither with the ranks. The planes along the cut differ and the slabs are uneven. Each launch takes
all its decks in one go.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pytest
import tifft_bounded_damage_programs as prog
from tifft_bounded_damage_programs import CASES
from tifft_restart_programs import launch

RANKS = (1, 2, 3)
FIELDS = ("strain", "stress", "damage")
FIELD_TOLERANCE = 1e-8
"""Of the largest value of a field. The ranks take the passes of the serial run, so the two differ by
round-off and by how the linear and the phase solves, which stop at 1e-10, end their iterations. This
is not the accuracy of the solution: the stagger itself stops at a residual of 1e-8 or more."""
OTHER_ITERATIONS = {"lbfgs-b": 2}  # iterations, which count as rebuilds too
"""How many leading numbers of a pass may differ from the serial run. L-BFGS chains its curvature pairs
and line searches, so round-off alone moves the end of a solve of fifty iterations by a few."""
CERTIFICATE_TOLERANCE = 1e-11
"""Two operators at one state: round-off in a residual of order one residual scale, summed over the
three transforms of the gradient."""


class Runs(NamedTuple):
    folder: Path
    dims: dict[str, tuple[int, int, int]]
    serial: dict[str, list[dict[str, Any]]]
    slabs: dict[int, dict[str, tuple]]
    """The steps of every rank, by the number of ranks and the case."""


def _decks(folder, name, dims, *, ranks):
    return [
        prog.deck(folder, f"{name}_{case}", grid, CASES[case], ranks=ranks)
        for case, grid in dims.items()
    ]


def run_cases(kernels, folder, dims) -> Runs:
    """Run the cases of ``dims`` serially and on one, two and three ranks."""
    [histories] = launch(kernels, 1, prog.run, *_decks(folder, "serial", dims, ranks=False))
    serial = dict(zip(dims, histories, strict=True))
    slabs = {}
    for ranks in RANKS:
        decks = _decks(folder, f"slabs{ranks}", dims, ranks=True)
        launched = launch(kernels, ranks, prog.run, *decks)
        slabs[ranks] = dict(zip(dims, zip(*launched, strict=True), strict=True))
    return Runs(folder, dims, serial, slabs)


def _joined(by_rank, step, name):
    return np.concatenate([history[step][name] for history in by_rank])


def _close(got, want, tolerance=FIELD_TOLERANCE):
    assert np.isfinite(got).all()
    assert np.abs(got - want).max() <= tolerance * np.abs(want).max()


def check_the_serial_run(runs, case, ranks):
    """The ranks take the passes of the serial run to its fields, energies and residuals."""
    by_rank, serial = runs.slabs[ranks][case], runs.serial[case]
    first = by_rank[0]
    assert len(first) == len(serial) == 3
    for k, want in enumerate(serial):
        for name in FIELDS:
            _close(_joined(by_rank, k, name), want[name])
        for history in by_rank:
            # The ranks decide on these alone, so they must not differ in one bit.
            for key in ("phase", "residual", "certificate", "energies", "passes"):
                assert history[k][key] == first[k][key], key
            for got, average in zip(history[k]["average"], want["average"], strict=True):
                _close(got, average)
        assert first[k]["phase"]["stagger_converged"]
        # One entry per pass: the iterations, rebuilds, solves and searches of its phase solve.
        got, expected = first[k]["passes"], want["passes"]
        assert len(got) == len(expected) == want["phase"]["stagger_iterations"]
        skipped = OTHER_ITERATIONS.get(case, 0)
        for ours, theirs in zip(got, expected, strict=True):
            assert ours[skipped:-1] == theirs[skipped:-1]
            assert abs(ours[0] - theirs[0]) <= (0.2 * theirs[0] + 1 if skipped else 0)
        # The energies are first order in the drive, so they agree like the fields.
        assert len(first[k]["energies"]) == len(want["energies"])
        np.testing.assert_allclose(first[k]["energies"], want["energies"], rtol=FIELD_TOLERANCE)
        assert first[k]["certificate"]["ndof"] == want["certificate"]["ndof"]
    assert max(len(step["passes"]) for step in serial) > 10
    if case in ("fista-analytic", "hybrid", "lbfgs-b"):
        assert serial[1]["energies"]


def check_the_damage_does_not_heal(runs, case, ranks):
    slabs = runs.slabs
    damage = [_joined(slabs[ranks][case], k, "damage") for k in range(3)]
    assert damage[1].max() > 0.05
    for before, after in itertools.pairwise(damage):
        assert (after >= before - 1e-14).all()
    # The last step takes most of the volume strain back.
    assert damage[2].sum() > 0.99 * damage[1].sum()
    if case == "fista-power" and ranks > 1:  # its last slab has no phase-field voxel
        assert slabs[ranks][case][-1][1]["damage"].max() == 0.0


def check_the_reported_residuals(kernels, runs):
    """The serial operator finds them at the state of the ranks, with the bound from the step before."""
    slabs, dims = runs.slabs, runs.dims
    checked = []
    for case, raw in zip(dims, _decks(runs.folder, "check", dims, ranks=False), strict=True):
        states = []
        for ranks in RANKS:
            damage = [_joined(slabs[ranks][case], k, "damage") for k in range(3)]
            strain = [_joined(slabs[ranks][case], k, "strain") for k in range(3)]
            states += zip(strain, damage, [0.0 * damage[0], *damage[:2]], strict=True)
        checked.append((raw, states))
    [found] = launch(kernels, 1, prog.serial_certificates, *checked)
    for case, residuals in zip(dims, found, strict=True):
        reported = [slabs[r][case][0][k]["certificate"] for r in RANKS for k in range(3)]
        for own, ours in zip(residuals, reported, strict=True):
            assert own["residual_scale"] == pytest.approx(ours["residual_scale"], rel=1e-14)
            for name in ("kkt_over_a0", "kkt_rms_over_a0"):
                assert own[name] == pytest.approx(ours[name], abs=CERTIFICATE_TOLERANCE)
            tolerance = CASES[case].get("stagger", {}).get("kkt_tol")
            assert tolerance is None or own["kkt_over_a0"] < tolerance + CERTIFICATE_TOLERANCE
