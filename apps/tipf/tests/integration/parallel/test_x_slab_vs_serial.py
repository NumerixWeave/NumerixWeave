"""x-slab binary Allen-Cahn against the serial run, over R = 1, 2, 3 loopback ranks.

Each rank runs the x_slab manager; rank 0 also runs the serial manager in the same process.
The owned blocks, concatenated along x in rank order, must match the serial fields within
the acceptance tolerance (rtol 1e-10 for f64, 1e-5 for f32, atol = rtol * max|serial|) at
every stage: the initial front, the perturbed state, the first rate and energy evaluation,
one step and several steps. The largest absolute difference per quantity is reported in the
assertion message. Scenarios cover 2-D and 3-D, f32 and f64, periodic and mixed
Dirichlet/Neumann faces, uneven slabs, an interior rank and width-one slabs; half of them
run in check mode (NaN-poisoned ghost planes, sequence words, a non-finite scan per step).
"""

from __future__ import annotations

import numpy as np
import pytest
from tipf_slab_programs import (
    SCENARIOS,
    STEPS,
    precision_of,
    rank_compare,
    run_ranks_by_precision,
    ti_init_kwargs,
    tolerance,
    violation,
)

from tidist.testing import run_ranks

QUANTITIES = ("ic", "perturbed", "phis_rates", "energy_density", "one_step", "steps")


@pytest.mark.parametrize("ranks", [1, 2, 3])
def test_x_slab_matches_serial_at_every_stage(ranks: int, tmp_path) -> None:
    names = list(SCENARIOS)
    results = run_ranks_by_precision(
        ranks, rank_compare, names, str(tmp_path), precision=precision_of, timeout=600
    )
    failures, report = [], []
    for name in names:
        serial = results[0]["serial"][name]
        starts = [r["start"][name] for r in results]
        assert starts == sorted(starts) and starts[0] == 0, starts
        for r in results:
            # One refresh of phis before every rate evaluation, plus the setup fill.
            assert r["exchanges"][name] == STEPS + 1
        for quantity in QUANTITIES:
            dist = np.concatenate([r["slab"][name][quantity] for r in results], axis=0)
            ref = serial[quantity]
            assert dist.dtype == ref.dtype, (name, quantity)
            rtol = tolerance(ref.dtype)
            ratio = violation(dist, ref, rtol)
            diff = float(np.max(np.abs(dist.astype(np.float64) - ref.astype(np.float64))))
            report.append(f"{name}/{quantity}: max|d-s|={diff:.3e}")
            if not ratio <= 1.0:
                failures.append(f"{name}/{quantity}: {ratio:.3e} x tolerance (max|d-s| {diff:.3e})")
    assert not failures, "\n".join(failures + report)
    print(f"\nR={ranks}: " + "; ".join(report))


def test_perturbation_changes_the_state_measurably(tmp_path) -> None:
    """The oracle state evolves by far more than the tolerance over the compared steps."""
    results = run_ranks(
        1,
        rank_compare,
        ["2d_periodic_f64", "3d_dirichlet_x_f64"],
        str(tmp_path),
        ti_init_kwargs=ti_init_kwargs("f64"),
    )
    for name in ("2d_periodic_f64", "3d_dirichlet_x_f64"):
        serial = results[0]["serial"][name]
        change = np.max(np.abs(serial["steps"] - serial["perturbed"]))
        assert change > 1.0e-3, (name, change)
