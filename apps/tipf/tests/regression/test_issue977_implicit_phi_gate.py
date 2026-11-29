"""Issue #977 item 6: the outer phi Newton of ``implicit_fd`` stalled for KKS above ``r = dt/dt_c ~ 4``.

Cause: the activity gate of ``compute_phi_rate`` re-evaluated on every Newton trial opens in
every exactly-pure bulk cell under any perturbation (the obstacle derivative at a pure phase
is ``-Omega``), so the residual jumps by ``dt*M*Omega/(N*eps)`` and the FD Jacobian action
is wrong by O(1/eps); once such cells exist every step fails at Newton iteration 1. A second,
rarer stall: the pair prefactor ``sqrt(phi_a phi_b)`` has an unbounded derivative where a
phase vanishes, so ``1 - dt*d(rate)/d(phi)`` crosses zero inside a large step.

Fix under test: the gate frozen at step start and the prefactor read from ``phi^n``
(``ImplicitFDStrategy`` defaults). Reference counts from the investigation probes (c
sub-cycled, 60 steps): legacy 12/60 at r = 20 and 24/60 at r = 10; frozen gate 59/60 and
58/60; frozen gate + lagged prefactor 60/60 and 60/60.

The concentration is sub-cycled through ``concentration_update="subcycled"`` (the model is
built with its ``dt`` clamps off, as the manager does for that option), so the runs step
above ``dt_c`` through the public strategy path.
"""

from __future__ import annotations

import numpy as np
import pytest
from kks_fixture import build_kks, kks_dict

from tipf.Sim_managers.strategies import ImplicitFDStrategy


def _run(tmp_path, *, r: float, n_steps: int, name: str, update: str = "subcycled", **flags):
    model = build_kks(kks_dict(newton_tol=1.0e-10), tmp_path / name, clamp_dt=())
    dt = r * model.dt_c
    model.dt[None] = dt
    strategy = ImplicitFDStrategy(
        model,
        newton_max_iter=40,
        krylov="gmres",
        newton_tol=1.0e-6,
        finite_diff_epsilon=1.0e-6,
        raise_on_nonconvergence=False,
        concentration_update=update,
        **flags,
    )
    mass0 = float(model.c.to_numpy().sum())
    statuses = []
    for i in range(n_steps):
        result = strategy.step(i)
        if update == "subcycled":
            assert result.c_substeps == round(r), result
        else:
            assert result.c_linear_converged is True, result
        statuses.append(strategy.last_result["status"])
        for field in (model.phis, model.c, model.c_i, model.antitrapping_current):
            assert np.isfinite(field.to_numpy()).all(), f"{name}: non-finite state at step {i}"
    mass_drift = abs(float(model.c.to_numpy().sum()) - mass0) / abs(mass0)
    return statuses, mass_drift


@pytest.mark.parametrize("update", ["subcycled", "linearly_implicit"])
@pytest.mark.parametrize("r,n_steps", [(20.0, 30), (10.0, 40)])
def test_frozen_gate_and_lagged_prefactor_converge_every_step(
    tmp_path, skip_if_no_taichi, r, n_steps, update
):
    statuses, mass_drift = _run(
        tmp_path, r=r, n_steps=n_steps, name=f"fix{r:g}{update}", update=update
    )
    assert statuses.count("converged") == n_steps, statuses
    assert mass_drift <= 1.0e-12, mass_drift


def test_legacy_residual_stalls_once_pure_bulk_cells_exist(tmp_path, skip_if_no_taichi):
    """Control: the live gate fails from the first step with closed-gate cells on; with the
    concentration still evolving a later step may converge again, so the count is the claim."""
    statuses, _ = _run(
        tmp_path,
        r=20.0,
        n_steps=30,
        name="legacy",
        frozen_gate=False,
        lagged_prefactor=False,
    )
    first_fail = statuses.index("failed") if "failed" in statuses else None
    assert first_fail is not None and first_fail < 20, statuses
    # Probe reference: 12/60 (legacy) vs 60/60 (fix) at r = 20; here 30 steps.
    assert statuses.count("converged") < 20, statuses
