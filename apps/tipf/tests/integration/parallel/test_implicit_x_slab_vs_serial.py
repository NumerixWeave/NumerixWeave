"""x-slab binary Allen-Cahn ``implicit_fd`` against the serial run, through the manager.

Every scenario starts from a perturbed front that crosses the slab cuts and takes five
backward-Euler steps with ``dt`` at the model's limit and a Newton tolerance near round-off:

- on R = 1, 2 and 3 ranks the owned ``phis`` stacked along x equal the serial ones to the
  tolerance of the Newton solve at every step, all ranks report the same solve, and the
  Newton count stays within one of the serial one and the Krylov count within two per
  Newton iteration;
- on one rank ``phis`` and every count equal the serial ones bit for bit. The serial solver
  then reduces over a one-rank space, because a plain serial GMRES may solve its small
  system on the device, with other rounding;
- the plain serial strategy agrees with the slab run to the same tolerance.

The R = 3 case carries the ``slow`` marker.
"""

from __future__ import annotations

import numpy as np
import pytest
from tipf_implicit_slab_programs import (
    IMPLICIT_SCENARIOS,
    IMPLICIT_STEPS,
    rank_implicit_compare,
)
from tipf_slab_programs import ti_init_kwargs, violation

from tidist.testing import run_ranks

CASES = [(name, "gmres") for name in IMPLICIT_SCENARIOS] + [
    ("implicit_2d_dirichlet_x", "fgmres"),
    ("implicit_2d_width1", "fgmres"),
    ("implicit_3d_mixed", "fgmres"),
]
#: ``||F|| <= 1e-11`` per step on a well-conditioned Jacobian, over five steps.
RTOL = 1.0e-9


@pytest.mark.parametrize("ranks", [1, 2, pytest.param(3, marks=pytest.mark.slow)])
def test_x_slab_implicit_matches_serial(ranks: int, tmp_path, request) -> None:
    if ranks == 1:
        request.getfixturevalue("bit_identity_env")
    results = run_ranks(
        ranks,
        rank_implicit_compare,
        CASES,
        str(tmp_path),
        ti_init_kwargs=ti_init_kwargs("f64"),
        timeout=900,
    )
    failures, report = [], []
    for name, krylov in CASES:
        key = f"{krylov}/{name}"
        serial = results[0]["serial"][key]
        assert len({r["exchanges"][key] for r in results}) == 1, key
        change = 0.0
        for k in range(IMPLICIT_STEPS):
            dist = np.concatenate([r["slab"][key]["phis"][k] for r in results], axis=0)
            ref = serial["phis"][k]
            solves = {r["slab"][key]["solve"][k] for r in results}
            assert len(solves) == 1, (key, k, solves)
            (status, newton, krylov_iters) = solves.pop()
            ref_status, ref_newton, ref_krylov = serial["solve"][k]
            report.append(
                f"{key}[{k}]: max|d-s|={np.abs(dist - ref).max():.2e}, "
                f"Newton {newton}/{ref_newton}, Krylov {krylov_iters}/{ref_krylov}"
            )
            assert status == ref_status == "converged"
            if ranks == 1:
                same = np.array_equal(dist, ref) and serial["solve"][k] == (
                    status,
                    newton,
                    krylov_iters,
                )
                if not same:
                    failures.append(f"not bitwise equal: {report[-1]}")
            elif (
                violation(dist, ref, RTOL) > 1.0
                or abs(newton - ref_newton) > 1
                or abs(krylov_iters - ref_krylov) > 2 * max(newton, ref_newton)
            ):
                failures.append(report[-1])
            change = max(change, float(np.abs(ref - serial["start"]).max()))
        assert change > 1.0e-2, key  # the steps move the state by far more than RTOL
    assert results[0]["plain"]
    for key, plain in results[0]["plain"].items():
        for k in range(IMPLICIT_STEPS):
            dist = np.concatenate([r["slab"][key]["phis"][k] for r in results], axis=0)
            assert violation(dist, plain["phis"][k], RTOL) <= 1.0, (key, k)
    assert not failures, "\n".join(failures)
    print(f"\nR={ranks}: " + "; ".join(report))
