"""Thermal eigenstrain under compact plastic storage: state rows are not element ids.

With ``optimization.field_allocation: compact`` and permutation on, a three-element bar owned
``(7, 101, 7)`` stores its Gauss-point plastic state (``PEEQ``, ``El_Temp``, ``El_Temp0``, ...)
in rows ``[0, 2, 1]``, while the eigenstrain start temperature ``EigTemp0`` stays in global
storage indexed by element. Compact storage is admitted only for quasi-static or implicit
mechanics without the thermal PDE, on PowerLaw cards sharing their isotropic moduli, with
cut-back on (``field_allocator.resolve_manager_allocation_mode``), so the eigenstrain here is
the adiabatic drive, which reads ``El_Temp0`` through the compact row.

- Flowing cards with different hardening, heating and expansion: the compact run equals the
  global-storage run (rtol 1e-10) and the owners' committed temperatures differ, so reading a
  state row as an element id would hand one card's temperature to the other card's element.
- Elastic regime, initial temperature away from each card's stress-free temperature, clamped:
  ``sigma = -3 K alpha_c (T_init - T_sf,c)`` per owner, on both layouts.
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers import eigenstrain_adiabatic as ea
from _helpers import eigenstrain_block as eb

from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

RTOL = 1e-10
OWNERS = (7, 101, 7)
SWAP = {7: 101, 101: 7}
STATE = ("Stress", "Strain", "PEEQ", "El_Temp0", "EigTemp0")
T_INIT = ea.T_INIT
#: Per-card plastic and thermal data; both cards share E = 200 GPa, nu = 0.3.
CARDS = {
    7: {"sigma0": 3.0e8, "alpha": 1.2e-5, "t_sf": 280.0, "cp": 4.6, "chi": 0.9},
    101: {"sigma0": 4.5e8, "alpha": 2.3e-5, "t_sf": 320.0, "cp": 3.0, "chi": 0.6},
}


def _card(mid, c, *, sigma0=None):
    plastic = {
        "sigma0": c["sigma0"] if sigma0 is None else sigma0,
        "eps0": 1.0e-3,
        "n": 0.3,
        "edot0": 1.0,
        "m": 0.02,
        "k": 1.0,
        "T_ref": 293.0,
        "T_melt": 1793.0,
    }
    card = eb.card(mid, kind="PowerLawModel", plastic=plastic, alpha=c["alpha"], t_sf=c["t_sf"])
    card["Thermal"].update(specific_heat=c["cp"], QT_factor=c["chi"])
    return card


def _layout(raw, mode):
    raw["solver"]["time"]["cutback"] = {"enabled": True}
    raw["optimization"] = {
        "field_allocation": mode,
        "enable_permutation": True,
        "enable_morton_sort": False,
    }
    return raw


def _run(raw, mode):
    mgr = eb.run(_layout(raw, mode))
    assert isinstance(mgr.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    assert mgr.fields.metadata.mode == mode
    if mode == "compact":
        view = mgr.fields.gp_view("El_Temp0")
        np.testing.assert_array_equal(view.original_to_storage.to_numpy(), [0, 2, 1])
        assert mgr.fields.gp_view("EigTemp0") is None  # global storage, element-indexed
    return {name: mgr.fields.to_original_numpy(name) for name in STATE}


def _compare_layouts(compact, plain):
    for name, value in plain.items():
        scale = max(1.0, float(np.abs(value).max()))
        np.testing.assert_allclose(compact[name], value, rtol=RTOL, atol=RTOL * scale, err_msg=name)


def test_flowing_adiabatic_drive_matches_global_storage(tmp_path):
    cards = [_card(mid, c) for mid, c in CARDS.items()]
    states = {
        mode: _run(ea.raw(tmp_path / mode, cards, OWNERS), mode) for mode in ("global", "compact")
    }
    _compare_layouts(states["compact"], states["global"])
    plain = states["global"]
    assert plain["PEEQ"].min() > 1e-3  # every element flowed and heated
    # The owners' committed temperatures differ by far more than the comparison tolerance, and
    # the start temperature of the last expansion is above the initial temperature.
    t7, t101 = plain["El_Temp0"][0], plain["El_Temp0"][1]
    assert np.abs(t7 - t101).min() > 1.0
    np.testing.assert_allclose(plain["El_Temp0"][0], plain["El_Temp0"][2], rtol=1e-13)
    assert plain["EigTemp0"].min() > T_INIT + 1.0
    assert np.all(plain["EigTemp0"] < plain["El_Temp0"])  # one-step lag


def _pressure(c):
    bulk = eb.BULK
    p = -3.0 * bulk * c["alpha"] * (T_INIT - c["t_sf"])
    return np.array([p, p, p, 0.0, 0.0, 0.0])


def test_initial_eigenstrain_closed_form_under_compact_storage(tmp_path):
    cards = [_card(mid, c, sigma0=5.0e10 * (1 + (mid == 101))) for mid, c in CARDS.items()]
    states = {}
    for mode in ("global", "compact"):
        mesh = eb.write_bar(tmp_path / mode / "bar.inp", OWNERS)
        raw = eb.bar_config(mesh, tmp_path / mode / "out", cards, eb.dirichlet("clamped", 3))
        raw["physics"]["thermal"] = {"enabled": False, "initial_temperature": T_INIT}
        raw["solver"].pop("thermal")
        raw["solver"].pop("damage")
        states[mode] = _run(raw, mode)
    _compare_layouts(states["compact"], states["global"])
    for state in states.values():
        assert np.all(state["PEEQ"] == 0.0)
        np.testing.assert_allclose(state["EigTemp0"], T_INIT, rtol=1e-14)
        for e, owner in enumerate(OWNERS):
            expected = _pressure(CARDS[owner])
            stress = state["Stress"][e]
            scale = np.abs(expected).max()
            np.testing.assert_allclose(
                stress, np.broadcast_to(expected, stress.shape), rtol=RTOL, atol=RTOL * scale
            )
            assert not np.allclose(stress[0], _pressure(CARDS[SWAP[owner]]), rtol=1e-6)
