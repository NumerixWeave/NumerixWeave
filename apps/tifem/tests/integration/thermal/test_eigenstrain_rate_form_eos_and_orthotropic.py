"""Rate-form eigenstrain: EOS cards and small-strain orthotropic expansion beyond the single route.

Clamped HEX8 bars (``F = I``, every node fixed), thermal PDE on, temperature prescribed on every
node or uniform from the initial temperature, elastic regime (yield stresses far above the
thermal stresses). Closed forms per owner card:

- EOS cards (Johnson-Cook with a Gruneisen block): the pressure comes from the elastic bulk
  modulus on these routes, so ``sigma = -3 K alpha (T - T_sf)``. Under implicit dynamics the
  mechanics of step ``n`` sees ``T(t_{n-1})``; on the grouped route each owner reads its own
  card (distinct moduli, coefficients and stress-free temperatures, owner-swap check).
- Small-strain orthotropic expansion along Euler-rotated card frames: ``sigma = -C : (R
  diag(alpha_i) R^T (T - T_sf))``, on the grouped route (two cards with distinct coefficients
  and orientations) and under implicit dynamics; the unrotated reference is checked to differ.
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers import eigenstrain_block as eb

from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

RTOL = 1e-10
OWNERS = (7, 101, 7)
SWAP = {7: 101, 101: 7}
JOHNSON_COOK = {
    "A": 5.0e10,
    "B": 2.75e8,
    "n": 0.36,
    "C": 0.022,
    "m": 1.0,
    "edot0": 1.0,
    "T_ref": 293.0,
    "T_melt": 1793.0,
}
GRUNEISEN = {"eos_type": "Gruneisen", "rho0": eb.RHO, "C0": 4570.0, "S1": 1.49, "gamma0": 1.93}
ELASTIC_POWER_LAW = {
    "sigma0": 5.0e10,
    "eps0": 1.0e-3,
    "n": 0.3,
    "edot0": 1.0,
    "m": 0.02,
    "k": 1.0,
    "T_ref": 293.0,
    "T_melt": 1793.0,
}
# Implicit dynamics: T 300 -> 450 K over three 1 s steps; the last mechanics sees T(t_2).
RAMP, STEPS = (300.0, 450.0), 3
T_SEEN = RAMP[0] + (RAMP[1] - RAMP[0]) * (STEPS - 1) / STEPS
# Grouped, quasi-static: uniform initial temperature, one step.
T_INIT = 400.0
CARDS = {
    7: {"young": 2.0e11, "nu": 0.30, "alpha": 1.2e-5, "t_sf": 280.0},
    101: {"young": 7.0e10, "nu": 0.33, "alpha": 2.3e-5, "t_sf": 350.0},
}


def _eos_card(mid=0, c=CARDS[7]):
    card = eb.card(
        mid,
        kind="JohnsonCook",
        plastic=dict(JOHNSON_COOK),
        eos=dict(GRUNEISEN),
        alpha=c["alpha"],
        t_sf=c["t_sf"],
        young=c["young"],
        nu=c["nu"],
    )
    card["Thermal"]["QT_factor"] = 0.0
    return card


def _pressure(c, T):
    bulk = c["young"] / (3.0 * (1.0 - 2.0 * c["nu"]))
    p = -3.0 * bulk * c["alpha"] * (T - c["t_sf"])
    return np.array([p, p, p, 0.0, 0.0, 0.0])


def _check(got, expected):
    expected = np.broadcast_to(np.asarray(expected, dtype=float), got.shape)
    scale = np.abs(expected).max()
    assert scale > 1e6
    np.testing.assert_allclose(got, expected, rtol=RTOL, atol=RTOL * scale)


def _dynamic_raw(tmp_path, cards, owners=(0, 0)):
    mesh = eb.write_bar(tmp_path / "bar.inp", owners)
    return eb.bar_config(
        mesh,
        tmp_path / "out",
        cards,
        eb.dirichlet("clamped", len(owners)),
        t0=RAMP[0],
        analysis="implicit_dynamic",
        steps=STEPS,
        temperature_ramp=RAMP,
    )


def _grouped_raw(tmp_path, cards):
    mesh = eb.write_bar(tmp_path / "bar.inp", OWNERS)
    return eb.bar_config(
        mesh, tmp_path / "out", cards, eb.dirichlet("clamped", len(OWNERS)), t0=T_INIT
    )


def _check_owners(stress, expected_of):
    for e, owner in enumerate(OWNERS):
        _check(stress[e], expected_of(owner))
        other = expected_of(SWAP[owner])
        assert not np.allclose(stress[e], np.broadcast_to(other, stress[e].shape), rtol=1e-6)


def test_eos_card_under_implicit_dynamics(tmp_path):
    mgr = eb.run(_dynamic_raw(tmp_path, [_eos_card()]))
    assert mgr.components.fe_operators["mechanical"].integrator._eig_on
    _check(mgr.fields.to_original_numpy("Stress"), _pressure(CARDS[7], T_SEEN))
    np.testing.assert_allclose(mgr.fields.to_original_numpy("EigTemp0"), T_SEEN, rtol=1e-14)
    assert np.all(mgr.fields.to_original_numpy("PEEQ") == 0.0)


def test_grouped_eos_cards_read_each_owner(tmp_path):
    mgr = eb.run(_grouped_raw(tmp_path, [_eos_card(mid, c) for mid, c in CARDS.items()]))
    assert isinstance(mgr.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    _check_owners(mgr.fields.to_original_numpy("Stress"), lambda o: _pressure(CARDS[o], T_INIT))
    assert np.all(mgr.fields.to_original_numpy("PEEQ") == 0.0)


ORTHO = {
    7: {
        "alphas": (1.0e-5, 2.5e-5, -4.0e-6),
        "euler": (0.37, -1.1, 2.3),
        "t_sf": 280.0,
        "young": 2.0e11,
        "nu": 0.30,
    },
    101: {
        "alphas": (2.0e-5, 0.5e-5, 1.5e-5),
        "euler": (-0.8, 0.45, 1.2),
        "t_sf": 350.0,
        "young": 7.0e10,
        "nu": 0.33,
    },
}


def _ortho_card(mid, c):
    card = eb.card(
        mid,
        kind="PowerLawModel",
        plastic=dict(ELASTIC_POWER_LAW),
        principal=c["alphas"],
        t_sf=c["t_sf"],
        young=c["young"],
        nu=c["nu"],
        orientation={
            "palette": [
                {"input_form": "euler_xyz", "ax": 0.0, "ay": 0.0, "az": 0.0},
                dict(zip(("ax", "ay", "az"), c["euler"], strict=True), input_form="euler_xyz"),
            ],
            "assignments": [{"orient_id": 1, "regions": [mid]}],
        },
    )
    card["Thermal"]["QT_factor"] = 0.0
    return card


def _ortho_stress(c, T, euler=None):
    from ticonstit.orientation import R_from_euler_xyz

    R = R_from_euler_xyz(*(c["euler"] if euler is None else euler))
    eps_star = R @ np.diag(np.asarray(c["alphas"]) * (T - c["t_sf"])) @ R.T
    return -eb.isotropic_c6(c["young"], c["nu"]) @ eb.voigt(eps_star)


def test_small_strain_orthotropic_under_implicit_dynamics(tmp_path):
    c = ORTHO[7]
    mgr = eb.run(_dynamic_raw(tmp_path, [_ortho_card(0, c)]))
    integ = mgr.components.fe_operators["mechanical"].integrator
    assert integ._eig_on and integ._eig_oriented
    ref = _ortho_stress(c, T_SEEN)
    _check(mgr.fields.to_original_numpy("Stress"), ref)
    assert (
        np.abs(ref - _ortho_stress(c, T_SEEN, euler=(0.0, 0.0, 0.0))).max()
        > 0.1 * np.abs(ref).max()
    )


def test_grouped_small_strain_orthotropic_reads_each_owner(tmp_path):
    mgr = eb.run(_grouped_raw(tmp_path, [_ortho_card(mid, c) for mid, c in ORTHO.items()]))
    assert isinstance(mgr.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    _check_owners(mgr.fields.to_original_numpy("Stress"), lambda o: _ortho_stress(ORTHO[o], T_INIT))
    for owner, c in ORTHO.items():
        ref = _ortho_stress(c, T_INIT)
        assert (
            np.abs(ref - _ortho_stress(c, T_INIT, euler=(0.0, 0.0, 0.0))).max()
            > 0.1 * np.abs(ref).max()
        ), owner
