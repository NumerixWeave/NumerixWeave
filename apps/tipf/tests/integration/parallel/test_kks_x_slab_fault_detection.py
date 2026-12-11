"""The KKS x-slab comparison detects exchange faults, and failures are coherent across ranks.

Sensitivity: a stale stage-1 intermediate (``D_phi_i`` and ``c_i`` exchanged only in the
first step) and a missing antitrapping-current exchange (sent only in the first step) must
make the comparison against the serial run fail by at least 1e3 times the f64 tolerance,
while the first step, which still exchanged everything, passes.

Coherence: a non-finite value injected on one rank, and a time step above the explicit
concentration limit set on one rank, must raise the same error with the same message on
every rank at the end of that step, through the one collective status of the step.
"""

from __future__ import annotations

import numpy as np
import pytest
from tipf_kks_slab_programs import rank_failure, rank_faulty_exchange, tolerance, violation

from tidist.testing import run_ranks

MARGIN = 1.0e3
RTOL = tolerance(np.float64)
NAME = "01a_case2_2d"


def _ti_f64() -> dict:
    import taichi as ti

    return {"default_fp": ti.f64}


@pytest.mark.parametrize(
    "skipped",
    [("D_phi_i", "c_i"), ("antitrapping_current",)],
    ids=["stale_stage1_intermediates", "missing_antitrapping_exchange"],
)
def test_stale_or_missing_intermediate_fails_the_comparison(skipped, tmp_path) -> None:
    results = run_ranks(
        3, rank_faulty_exchange, NAME, str(tmp_path), skipped, ti_init_kwargs=_ti_f64()
    )
    serial = results[0]["serial"]

    def gathered(key: str) -> np.ndarray:
        return np.concatenate([r["slab"][key]["c"] for r in results], axis=0)

    assert violation(gathered("one_step"), serial["one_step"]["c"], RTOL) <= 1.0
    ratio = violation(gathered("steps"), serial["steps"]["c"], RTOL)
    assert ratio >= MARGIN, ratio


@pytest.mark.parametrize(
    ("fault", "error", "needle"),
    [
        ("nonfinite", "FloatingPointError", "non-finite c after"),
        ("dt", "ValueError", "dt must be <= dt_c"),
    ],
)
def test_one_rank_failure_raises_the_same_error_on_every_rank(
    fault: str, error: str, needle: str, tmp_path
) -> None:
    results = run_ranks(3, rank_failure, NAME, str(tmp_path), fault, ti_init_kwargs=_ti_f64())
    tracebacks = "\n".join(f"rank {r}:\n{x['traceback']}" for r, x in enumerate(results))
    assert {r["type"] for r in results} == {error}, tracebacks
    assert len({r["message"] for r in results}) == 1
    assert needle in results[0]["message"]
    # Step 0 ran clean; the fault entered before step 1 and was raised at its boundary.
    assert {r["steps_done"] for r in results} == {1}
    if fault == "nonfinite":
        # The NaN c fails the partition Newton of its cell (one unconverged call, counted
        # over all ranks) and stays in c; every rank names it.
        assert "step 1" in results[0]["message"]
        assert "unconverged calls so far: 1)" in results[0]["message"]
