"""x-slab isotropic KKS against the serial run, over R = 2 and 3 loopback ranks.

Each rank runs the x_slab manager; rank 0 also runs the serial manager in the same process.
After one step and after several, the owned blocks of every stage's output, concatenated
along x in rank order, must match the serial fields within the acceptance tolerance (rtol
1e-10 for f64, 1e-5 for f32, atol = rtol * max|serial|): ``D_phi_i`` and ``c_i`` (stage 1),
the antitrapping current, ``M_field``, the rates and the energy density (stage 2), ``phis``
(stage 3), ``c`` (stage 4) and ``T``. The ghost planes of the three c-topology intermediates
must hold the serial values of the neighbour's planes at their pre-advance epoch. The
largest absolute difference per quantity, and the largest on the planes next to a cut, are
reported.

Scenarios: shrunk demos 01a (CASE_2) and 02a (CASE_5) with antitrapping, a 3-D z-dependent
state, a square whose edges lie on the R = 3 cuts, different phis and c face policies
(periodic phis and Neumann c along x), and an f32 3-D run with a Dirichlet c reservoir.
Half of them run in check mode, where every ghost plane is NaN before its exchange and the
ghost planes of fields never read at a neighbour (T, c, M_field, the rates, the energy
density) stay NaN throughout.
"""

from __future__ import annotations

import numpy as np
import pytest
from tipf_kks_slab_programs import (
    INTERMEDIATES,
    QUANTITIES,
    SCENARIOS,
    STEPS,
    precision_of,
    rank_compare,
    seam_planes,
    tolerance,
    violation,
)
from tipf_slab_programs import run_ranks_by_precision, ti_init_kwargs

from tidist.testing import run_ranks


@pytest.mark.parametrize("ranks", [2, 3])
def test_kks_x_slab_matches_serial_after_every_stage(ranks: int, tmp_path) -> None:
    names = list(SCENARIOS)
    results = run_ranks_by_precision(
        ranks, rank_compare, names, str(tmp_path), precision=precision_of, timeout=900
    )
    failures, report = [], []
    for name in names:
        serial = results[0]["serial"][name]
        starts = [r["start"][name] for r in results]
        assert starts == sorted(starts) and starts[0] == 0, starts
        n = SCENARIOS[name][0][0]
        seam = seam_planes(starts, n)
        for r in results:
            # The setup fill of the four exchanged fields, then four completions per step.
            assert r["exchanges"][name] == 4 + 4 * STEPS
        for key in ("one_step", "steps"):
            for quantity in QUANTITIES:
                dist = np.concatenate([r["slab"][name][key][quantity] for r in results], axis=0)
                ref = serial[key][quantity]
                assert dist.dtype == ref.dtype, (name, quantity)
                rtol = tolerance(ref.dtype)
                ratio = violation(dist, ref, rtol)
                diff = np.abs(dist.astype(np.float64) - ref.astype(np.float64))
                report.append(
                    f"{name}/{key}/{quantity}: max|d-s|={diff.max():.3e} "
                    f"(seam {diff[seam].max():.3e})"
                )
                if not ratio <= 1.0:
                    failures.append(f"{name}/{key}/{quantity}: {ratio:.3e} x tolerance")
        # Received ghost planes: the neighbour's stage-1/stage-2 values, never a later epoch.
        for r in results:
            for quantity in INTERMEDIATES:
                for plane, values in r["slab"][name]["ghosts"][quantity].items():
                    ref = serial["one_step"][quantity][plane]
                    if not violation(values, ref, tolerance(ref.dtype)) <= 1.0:
                        failures.append(f"{name}: rank {r['rank']} ghost {quantity}[{plane}]")
    assert not failures, "\n".join(failures + report)
    print(f"\nR={ranks}: " + "; ".join(report))


def test_kks_oracle_state_evolves_measurably(tmp_path) -> None:
    """Over the compared steps the state moves by far more than the tolerance."""
    names = ["01a_case2_2d", "cut_interface_2d"]
    results = run_ranks(1, rank_compare, names, str(tmp_path), ti_init_kwargs=ti_init_kwargs("f64"))
    for name in names:
        serial = results[0]["serial"][name]
        for quantity in ("phis", "c", "c_i", "antitrapping_current"):
            change = np.max(np.abs(serial["steps"][quantity] - serial["one_step"][quantity]))
            assert change > 1.0e-3 * np.max(np.abs(serial["steps"][quantity])), (name, quantity)
        assert np.max(np.abs(serial["one_step"]["antitrapping_current"])) > 0.1
