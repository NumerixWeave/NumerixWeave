"""``implicit_fd`` with one residual evaluation per Jacobian product, binary and KKS.

The reference evaluates ``F(x)`` again in every product and restores the model's step-start
state after every evaluation. Every field a step leaves and every Newton and Krylov count
must be equal bit for bit, serially and on one and two loopback ranks, with one evaluation
less per product and the same number of evaluations on every rank.
"""

from __future__ import annotations

import numpy as np
import pytest
from tipf_implicit_base_residual_programs import (
    SERIAL_CASES,
    SLAB_CASES,
    rank_against_reevaluated_base,
)
from tipf_slab_programs import ti_init_kwargs

from tidist.testing import run_ranks


@pytest.mark.parametrize("ranks", [1, 2])
def test_equal_steps_with_one_evaluation_less_per_product(ranks: int, tmp_path) -> None:
    results = run_ranks(
        ranks,
        rank_against_reevaluated_base,
        str(tmp_path),
        ti_init_kwargs=ti_init_kwargs("f64"),
        timeout=900,
    )
    assert len(results[0]) == len(SLAB_CASES) + len(SERIAL_CASES)
    for result in results:
        for key, (library, reference) in result.items():
            assert library["solve"] == reference["solve"], key
            for step, (state, expected) in enumerate(
                zip(library["states"], reference["states"], strict=True)
            ):
                for name in expected:
                    np.testing.assert_array_equal(
                        state[name], expected[name], err_msg=f"{key}[{step}]/{name}"
                    )
            assert reference["products"] > 0, key
            assert library["evaluations"] == reference["evaluations"] - reference["products"], key
    for model, krylov in SLAB_CASES:
        key = f"x_slab/{model}/{krylov}"
        assert len({r[key][0]["evaluations"] for r in results}) == 1, key
