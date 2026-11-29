"""``damage.erosion.mode: compression_only``: an eroded element keeps its mass and carries only
its compressive pressure.

* Cube: one element, latched at phi = 1, under an affine stretch ``F = diag(l1, l2, l3)``. In
  compression the internal force is the pressure resultant ``-p(J) cof F . A`` of the bulk law
  (``p = -K ln J``) and ``Stress = -p I``; in tension it is zero. Every volumetric mode.
* Column: a 1 x 1 x 7 HEX8 column whose centre element is eroded while its halves close on it
  (they stop and rebound) or open from it (they fly apart with no force across it); deletion
  lets them pass through. Mass is kept, nothing is frozen, and the ledger
  ``KE + E_kin_eroded + W_F - W_R - C = KE_0`` closes to round-off with the eroded element's
  compressive work in ``E_int_eroded``. HEX20 runs the closing case for the ledger only: its four
  mid-height mid-edge nodes belong to the eroded element alone, so in this unconfined column
  the pressure-only element squeezes out sideways (an isochoric mode it does not resist).
* Guard: below ``delete_jacobian`` the element is deleted; its mass leaves, the kinetic energy
  is booked and the ledger still closes. (The stability half of the guard, ``h / (c dt) < 1``,
  is exercised by fem/12, where it is what keeps the run finite.)
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers.erosion_bar import (
    E_YOUNG,
    MODES,
    NU,
    H,
    bar_manager,
    damage_element_nodes,
    run_steps,
    set_velocity,
)

_K = E_YOUNG / (3.0 * (1.0 - 2.0 * NU))
_CO = {"enabled": True, "field": "spall", "phi_threshold": 0.99, "log_interval": 10}


def _erosion(mode: str = "compression_only", **kw) -> dict:
    return {**_CO, "mode": mode, **kw}


# ---------------------------------------------------------------------------
# One element under an affine stretch
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", MODES)
def test_pressure_only_element_resists_compression_not_tension(mode, tmp_path):
    _mgr, strategy, sim = bar_manager(mode, 1, tmp_path, _erosion())
    integ = strategy._mech_op.integrator
    strategy._sim.dt = strategy.dt  # the step writes it; Calc_Inner_Force is called directly
    damage_element_nodes(sim, [0])
    assert integ.erosion_check() == 1
    assert integ.erosion_state().tolist() == [1]
    X = np.asarray(sim.position.to_numpy(), dtype=np.float64)
    top = np.isclose(X[:, 2], H)
    for stretch in ((0.99, 0.995, 0.97), (1.01, 1.0, 1.02), (0.98, 1.0, 1.03)):
        lam = np.array(stretch)
        J = float(np.prod(lam))
        u = X * (lam - 1.0)
        sim.Displacement.from_numpy(u)
        sim.Displacement0.from_numpy(u)
        sim.Force.fill(0.0)
        integ.Calc_Inner_Force()
        f = np.asarray(sim.Force.to_numpy(), dtype=np.float64)
        p = max(-_K * np.log(J), 0.0)
        # Top-face resultant of the internal force: -p cof(F)_zz H^2 = -p l1 l2 H^2.
        np.testing.assert_allclose(
            f[top, 2].sum(), -p * lam[0] * lam[1] * H * H, rtol=1e-10, atol=1e-12
        )
        np.testing.assert_allclose(f.sum(axis=0), 0.0, atol=1e-9 * (p * H * H + 1.0))
        stress = sim.Stress.to_numpy()[0]
        np.testing.assert_allclose(stress[:, :3], -p, rtol=1e-10, atol=1e-6)
        np.testing.assert_array_equal(stress[:, 3:], 0.0)
        if J >= 1.0:
            assert np.all(f == 0.0)
    if mode == "hourglass":
        integ.erosion_zero_state()
        assert np.all(integ._hg_g.to_numpy() == 0.0)  # no hourglass state, no hourglass force


# ---------------------------------------------------------------------------
# Column closing on / opening from an eroded centre element
# ---------------------------------------------------------------------------
_NZ = 7
_E = 3  # centre element


def _column(mode: str, tmp_path, erosion: dict, closing: bool):
    _mgr, strategy, sim = bar_manager(mode, _NZ, tmp_path, erosion)
    X = np.asarray(sim.position.to_numpy(), dtype=np.float64)
    zc = 0.5 * _NZ * H
    v = np.zeros_like(X)
    v[:, 2] = (-20.0 if closing else 20.0) * np.sign(X[:, 2] - zc)
    damage_element_nodes(sim, [_E])
    set_velocity(strategy, sim, v, erosion=True)
    return strategy, sim, X, zc


def _height(sim, X) -> float:
    """Current axial extent of the centre element [m]."""
    z = X[:, 2] + sim.Displacement.to_numpy()[:, 2]
    nodes = np.asarray(sim.ICON.to_numpy())[_E]
    return float(z[nodes].max() - z[nodes].min())


def _assert_ledger_closes(driver) -> dict:
    e = driver.energies()
    ke0 = driver.KE0
    assert abs(e["W_R"]) < 1e-10 * ke0
    assert abs(e["W_loads"]) < 1e-6 * ke0
    assert abs(e["balance"]) < 1e-10 * ke0, e
    assert max(abs(r["balance_rel"]) for r in driver.rows) < 1e-10
    return e


@pytest.mark.parametrize("mode", ["standard", "fbar", "hourglass"])
def test_closing_halves_stop_on_the_eroded_element_and_rebound(mode, tmp_path):
    strategy, sim, X, zc = _column(mode, tmp_path, _erosion(), closing=True)
    driver = strategy._erosion
    mass0 = driver.m_kin.copy()
    upper = X[:, 2] > zc + H
    h_min = np.inf
    peak_p = 0.0
    for k in range(0, 120, 4):
        run_steps(strategy, k, 4)
        h_min = min(h_min, _height(sim, X))
        peak_p = max(peak_p, -float(sim.Stress.to_numpy()[_E][:, 0].min()))
    integ = strategy._mech_op.integrator
    assert integ.erosion_state()[_E] == 1 and np.count_nonzero(integ.erosion_state()) == 1
    # Halves stopped (the gap closed by < 2 %) and rebound; the element carried pressure only.
    assert h_min > 0.98 * H
    assert sim.Velocity.to_numpy()[upper, 2].mean() > 10.0
    assert peak_p > 5.0e7
    # Mass kept, nothing frozen or pinned; the element's compressive work was booked.
    np.testing.assert_array_equal(driver.m_kin, mass0)
    assert not np.any(driver.orphans) and strategy._frozen_dofs is None
    e = _assert_ledger_closes(driver)
    assert e["E_kin_eroded"] == 0.0
    assert e["E_int_eroded"] == pytest.approx(integ.erosion_element_work()[_E], rel=1e-12)
    # Opened again by the rebound: no tension, so no stress.
    assert _height(sim, X) > H
    assert np.all(sim.Stress.to_numpy()[_E] == 0.0)


def test_opening_halves_fly_apart_with_no_force_across_the_eroded_element(tmp_path):
    strategy, sim, X, _zc = _column("standard", tmp_path, _erosion(), closing=False)
    driver = strategy._erosion
    run_steps(strategy, 0, 2)
    integ = strategy._mech_op.integrator
    w_after = integ.erosion_element_work()[_E]
    run_steps(strategy, 2, 60)
    # The element only opened: zero force from the step after its latch, constant work.
    assert integ.erosion_element_work()[_E] == w_after
    assert np.all(sim.Stress.to_numpy()[_E] == 0.0)
    assert _height(sim, X) > 1.1 * H
    _assert_ledger_closes(driver)


def test_deleted_element_lets_the_halves_pass_through(tmp_path):
    """The contrast: under ``delete`` the same closing column interpenetrates."""
    strategy, sim, X, _zc = _column("standard", tmp_path, _erosion("delete"), closing=True)
    run_steps(strategy, 0, 120)
    assert _height(sim, X) < 0.8 * H
    _assert_ledger_closes(strategy._erosion)


def test_hex20_closing_column_ledger_closes(tmp_path):
    strategy, sim, _X, _zc = _column("hex20", tmp_path, _erosion(), closing=True)
    driver = strategy._erosion
    mass0 = driver.m_kin.copy()
    run_steps(strategy, 0, 60)
    assert strategy._mech_op.integrator.erosion_state()[_E] == 1
    np.testing.assert_array_equal(driver.m_kin, mass0)
    for name in ("Displacement", "Velocity", "Stress"):
        assert np.all(np.isfinite(getattr(sim, name).to_numpy())), name
    _assert_ledger_closes(driver)


# ---------------------------------------------------------------------------
# Inversion guard
# ---------------------------------------------------------------------------
def test_inversion_guard_deletes_and_the_ledger_books_it(tmp_path):
    erosion = _erosion(delete_jacobian=0.995)
    strategy, sim, X, _zc = _column("standard", tmp_path, erosion, closing=True)
    driver = strategy._erosion
    mass0 = driver.m_kin.copy()
    run_steps(strategy, 0, 120)
    integ = strategy._mech_op.integrator
    assert integ.erosion_state()[_E] == 2
    assert [ev["n_inverted"] for ev in driver.events][-1] == 1
    # Deleted: its mass left its nodes (all shared with live elements, so none frozen) and the
    # halves pass through it.
    np.testing.assert_allclose(driver.m_kin.sum(), mass0.sum() - 7850.0 * H**3, rtol=1e-10)
    assert not np.any(driver.orphans)
    assert _height(sim, X) < 0.9 * H
    assert np.all(sim.Stress.to_numpy()[_E] == 0.0)
    e = _assert_ledger_closes(driver)
    assert e["E_kin_eroded"] > 0.0
    assert strategy._get_output_fields()["eroded"][_E] == 2  # the latch is written
    strategy.finalize()
    log = np.genfromtxt(tmp_path / "out" / "erosion_log.csv", delimiter=",", names=True)
    assert log["n_deleted"][-1] == 1 and log["n_eroded"][-1] == 1


@pytest.mark.parametrize("mode", ["standard", "hourglass"])
def test_stability_guard_deletes_a_flattened_pressure_only_element(mode, tmp_path):
    """Isochoric flattening: kept while its bulk wave needs more than a step to cross it."""
    _mgr, strategy, sim = bar_manager(mode, 1, tmp_path, _erosion())
    integ = strategy._mech_op.integrator
    strategy._sim.dt = strategy.dt
    damage_element_nodes(sim, [0])
    assert integ.erosion_check() == 1
    X = np.asarray(sim.position.to_numpy(), dtype=np.float64)
    # dt = cfl h0 / c_p with cfl 0.5; the bulk wave c_b = c_p / 1.27 crosses the thickness
    # t h0 in t h0 / c_b, i.e. 2.5 t steps: t = 0.83 keeps it, t = 0.25 does not.
    for t, state in ((0.83, 1), (0.25, 2)):
        lam = np.array([t**-0.5, t**-0.5, t])
        u = X * (lam - 1.0)
        sim.Displacement.from_numpy(u)
        integ.erosion_check()
        assert integ.erosion_state().tolist() == [state], t
    assert integ.erosion_new_reasons().tolist() == [3]
