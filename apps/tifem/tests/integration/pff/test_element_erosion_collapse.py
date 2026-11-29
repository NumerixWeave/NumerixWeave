"""``damage.erosion.min_cfl_ratio``: a live element whose CFL length collapses is deleted.

The explicit dt follows the smallest current ``V / A_max``; an element squeezed flat at a finite
speed drives it to zero before the time reaches the collapse (fem/12 hex20_contact: a fully sheared HEX20
on the wall, det F ~ 1, so neither phi_threshold nor min_jacobian saw it). On a 1 x 1 x 7 column
whose halves close on the undamaged centre element, a ratio just below 1 deletes that element on
the first step (reason 4, ``n_collapsed``), under both modes; its mass leaves the nodes and the
energy ledger still closes. Without the ratio nothing erodes.
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers.erosion_bar import H, bar_manager, run_steps, set_velocity

_NZ = 7
_E = 3  # centre element
_ERO = {"enabled": True, "field": "spall", "phi_threshold": 0.99, "log_interval": 10}


def _closing_column(tmp_path, erosion: dict):
    _mgr, strategy, sim = bar_manager("standard", _NZ, tmp_path, erosion)
    X = np.asarray(sim.position.to_numpy(), dtype=np.float64)
    v = np.zeros_like(X)
    v[:, 2] = -20.0 * np.sign(X[:, 2] - 0.5 * _NZ * H)
    set_velocity(strategy, sim, v, erosion=True)
    return strategy, sim


@pytest.mark.parametrize("mode", ["delete", "compression_only"])
def test_collapsing_element_is_deleted_and_the_ledger_closes(mode, tmp_path):
    erosion = {**_ERO, "mode": mode, "min_cfl_ratio": 0.999}
    strategy, _sim = _closing_column(tmp_path, erosion)
    driver = strategy._erosion
    mass0 = driver.m_kin.copy()
    run_steps(strategy, 0, 1)
    integ = strategy._mech_op.integrator
    state = integ.erosion_state()
    assert np.flatnonzero(state).tolist() == [_E]
    assert state[_E] == (2 if mode == "compression_only" else 1)  # deleted under either mode
    assert integ.erosion_new_reasons()[_E] == 4
    assert driver.events[-1]["n_collapsed"] == 1
    np.testing.assert_allclose(driver.m_kin.sum(), mass0.sum() - 7850.0 * H**3, rtol=1e-10)
    run_steps(strategy, 1, 20)
    e = driver.energies()
    assert abs(e["balance"]) < 1e-10 * driver.KE0, e
    assert e["E_kin_eroded"] > 0.0


def test_without_the_ratio_the_compressed_element_stays(tmp_path):
    strategy, _sim = _closing_column(tmp_path, {**_ERO, "mode": "delete"})
    run_steps(strategy, 0, 1)
    assert not np.any(strategy._mech_op.integrator.erosion_state())
