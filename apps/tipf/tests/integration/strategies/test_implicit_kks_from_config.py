"""Serial KKS ``implicit_fd`` runs built from a config converge at every step.

These are the configurations the x-slab tests compare with, so a step that does not converge
here says something about the serial scheme and nothing about the decomposition. Only options a
config can set are used: the finite-difference step keeps its default.
"""

from __future__ import annotations

import numpy as np
import pytest
from tipf_kks_implicit_programs import (
    KKS_IMPLICIT_CLOSED,
    KKS_IMPLICIT_SCENARIOS,
    build,
    trajectory,
)


@pytest.mark.parametrize("update", ["explicit", "subcycled", "linearly_implicit"])
@pytest.mark.parametrize("name", list(KKS_IMPLICIT_SCENARIOS))
def test_every_step_converges(name: str, update: str, tmp_path, taichi_initialized) -> None:
    run = trajectory(build(name, tmp_path, update=update))
    assert [s["status"] for s in run["solve"]] == ["converged"] * len(run["solve"]), run["solve"]
    ratio = run["dt"] / run["dt_c"]
    if update == "explicit":
        assert ratio <= 1.0
        assert all(s["c_substeps"] is None for s in run["solve"])
    else:
        assert ratio > 9.0
        if update == "subcycled":
            assert all(s["c_substeps"] == 10 for s in run["solve"])
        else:
            assert all(s["c_linear_iters"] > 1 for s in run["solve"])
    final = run["states"][-1]
    assert final["c"].min() > 0.0 and final["c"].max() < 1.0
    assert np.abs(final["phis"] - run["start"]["phis"]).max() > 1.0e-5
    inventory = [d["inventory"][0] for d in run["diagnostics"]]
    if name in KKS_IMPLICIT_CLOSED:
        assert max(abs(v - inventory[0]) for v in inventory) <= 1.0e-11 * inventory[0]
    assert max(d["simplex_error"] for d in run["diagnostics"][1:]) <= 1.0e-12
