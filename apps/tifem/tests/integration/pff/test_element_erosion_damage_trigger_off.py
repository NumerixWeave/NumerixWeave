"""``damage.erosion.phi_threshold: null``: no element is eroded for its damage.

On the 1 x 1 x 7 column whose halves close on the centre element, an element whose nodes carry
phi = 1 (d = 1 at every Gauss point) stays in the mesh, the phase-field operators and the force
when the damage trigger is off; the run matches the one without erosion. The collapse trigger
still deletes the closing centre element with its mass and a closed energy ledger. The same
setup with the default threshold erodes the damaged element too.
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers.erosion_bar import H, bar_manager, damage_element_nodes, run_steps, set_velocity

_NZ = 7
_CENTRE = 3
_END = 0
_FIELDS = (
    "Displacement",
    "Velocity",
    "Acceleration",
    "Force",
    "Stress",
    "Phi",
    "Phi_shear",
    "Mass",
)


def _closing_column(tmp_path, erosion, damaged):
    _mgr, strategy, sim = bar_manager("standard", _NZ, tmp_path, erosion)
    damage_element_nodes(sim, damaged)
    X = np.asarray(sim.position.to_numpy(), dtype=np.float64)
    v = np.zeros_like(X)
    v[:, 2] = -20.0 * np.sign(X[:, 2] - 0.5 * _NZ * H)
    set_velocity(strategy, sim, v, erosion=erosion is not None)
    return strategy, sim


def test_fully_damaged_element_stays_and_matches_the_run_without_erosion(tmp_path):
    # The damaged element is the compressed centre one, so it carries force; at a ratio of 0.1
    # it does not collapse within the window.
    states = {}
    for key, erosion in (
        ("off", None),
        ("on", {"enabled": True, "phi_threshold": None, "min_cfl_ratio": 0.1}),
    ):
        strategy, sim = _closing_column(tmp_path / key, erosion, [_CENTRE])
        run_steps(strategy, 0, 20)
        states[key] = {n: getattr(sim, n).to_numpy() for n in _FIELDS}
        if erosion is not None:
            assert not np.any(strategy._mech_op.integrator.erosion_state())
            assert strategy._erosion.events == []
    # The centre element's nodes stay fully damaged and its force is not zero.
    conn = np.asarray(sim.ICON.to_numpy(), dtype=np.int64)
    assert np.all(states["on"]["Phi"][conn[_CENTRE]] == 1.0)
    assert np.abs(states["on"]["Stress"][_CENTRE]).max() > 0.0
    for name, ref in states["off"].items():
        np.testing.assert_array_equal(states["on"][name], ref, err_msg=name)


@pytest.mark.parametrize(
    ("phi_threshold", "expected"),
    [(None, {_CENTRE: 4}), (0.99, {_END: 1, _CENTRE: 4})],
)
def test_collapse_trigger_alone_deletes_only_the_collapsed_element(
    phi_threshold, expected, tmp_path
):
    erosion = {
        "enabled": True,
        "field": "spall",
        "phi_threshold": phi_threshold,
        "min_cfl_ratio": 0.999,
        "log_interval": 10,
    }
    strategy, _sim = _closing_column(tmp_path, erosion, [_END])
    driver = strategy._erosion
    mass0 = driver.m_kin.copy()
    run_steps(strategy, 0, 1)
    integ = strategy._mech_op.integrator
    state = integ.erosion_state()
    reasons = integ.erosion_new_reasons()
    assert np.flatnonzero(state).tolist() == sorted(expected)
    assert {int(e): int(reasons[e]) for e in np.flatnonzero(state)} == expected
    assert driver.events[-1]["n_collapsed"] == 1
    removed = 7850.0 * H**3 * len(expected)
    np.testing.assert_allclose(driver.m_kin.sum(), mass0.sum() - removed, rtol=1e-10)
    run_steps(strategy, 1, 20)
    e = driver.energies()
    assert abs(e["balance"]) < 1e-10 * driver.KE0, e
    assert e["E_kin_eroded"] > 0.0
