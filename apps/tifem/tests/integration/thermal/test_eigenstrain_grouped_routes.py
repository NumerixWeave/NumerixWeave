"""Thermal eigenstrain on the per-material grouped routes: each group reads its own card.

A clamped three-element bar owned ``(7, 101, 7)`` by two cards with distinct moduli, expansion
coefficients and (on the total-strain elastic route) stress-free temperatures. Every element
must carry its owner's analytic stress; the same check with the two cards exchanged must fail,
so the test cannot pass with the cards swapped or one card bound everywhere.

- constant elastic, small strain: ``sigma = -3 K_c alpha_c (T0 - T_sf,c) I``;
- constant elastic, Total Lagrangian (SVK): the law's Cauchy stress at
  ``F_mech = exp(-alpha_c (T0 - T_sf,c)) I``;
- rate-form plastic (elastic regime), temperature ramp ``300 -> 400 K`` prescribed on every node,
  both cards stress-free at the initial 300 K: ``sigma = -3 K_c alpha_c dT I``.
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers import eigenstrain_block as eb

from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

OWNERS = (7, 101, 7)
T0 = 420.0
CARDS = {
    7: {"young": 2.0e11, "nu": 0.30, "alpha": 1.2e-5, "t_sf": 300.0},
    101: {"young": 7.0e10, "nu": 0.33, "alpha": 2.3e-5, "t_sf": 350.0},
}
RTOL = 1e-10


def _bulk(c):
    return c["young"] / (3.0 * (1.0 - 2.0 * c["nu"]))


def _small_strain_p(c, t0=T0):
    return -3.0 * _bulk(c) * c["alpha"] * (t0 - c["t_sf"])


def _svk_p(c, t0=T0):
    lam = c["young"] * c["nu"] / ((1 + c["nu"]) * (1 - 2 * c["nu"]))
    mu = c["young"] / (2 * (1 + c["nu"]))
    g = np.exp(-c["alpha"] * (t0 - c["t_sf"]))
    s_m = (3 * lam + 2 * mu) * 0.5 * (g * g - 1.0)
    return g * g * s_m / g**3


def _expected(pressure_of, cards):
    rows = []
    for owner in OWNERS:
        p = pressure_of(cards[owner])
        rows.append([p, p, p, 0.0, 0.0, 0.0])
    return np.array(rows)


def _check_owners(stress, pressure_of):
    """Each element at its owner's value, and not at the value with the cards exchanged."""
    expected = _expected(pressure_of, CARDS)
    swapped = _expected(pressure_of, {7: CARDS[101], 101: CARDS[7]})
    scale = np.abs(expected).max()
    for gp in range(stress.shape[1]):
        np.testing.assert_allclose(stress[:, gp, :], expected, rtol=RTOL, atol=RTOL * scale)
        assert not np.allclose(stress[:, gp, :], swapped, rtol=1e-6, atol=1e-6 * scale)


def _elastic_cards():
    return [
        eb.card(mid, alpha=c["alpha"], t_sf=c["t_sf"], young=c["young"], nu=c["nu"])
        for mid, c in CARDS.items()
    ]


@pytest.mark.parametrize(
    ("formulation", "pressure_of"),
    [("small_strain", _small_strain_p), ("total_lagrangian", _svk_p)],
    ids=["small_strain", "total_lagrangian"],
)
def test_grouped_constant_elastic_reads_each_owner(tmp_path, formulation, pressure_of):
    mesh = eb.write_bar(tmp_path / "bar.inp", OWNERS)
    raw = eb.bar_config(
        mesh,
        tmp_path / "out",
        _elastic_cards(),
        eb.dirichlet("clamped", 3),
        t0=T0,
        formulation=formulation,
    )
    mgr = eb.run(raw)
    op = mgr.components.fe_operators["mechanical"]
    assert isinstance(op, GroupedMechanicalOperator)
    assert len(op.group_operators) == 2
    _check_owners(mgr.fields.to_original_numpy("Stress"), pressure_of)


T_START, T_END = 300.0, 400.0


def _rate_form_raw(tmp_path):
    """Clamped two-card rate-form bar, both cards stress-free at the initial temperature."""
    t_start, t_end = T_START, T_END
    plastic = {
        "sigma0": 5.0e10,
        "eps0": 1.0e-3,
        "n": 0.3,
        "edot0": 1.0,
        "m": 0.02,
        "k": 1.0,
        "T_ref": 293.0,
        "T_melt": 1793.0,
    }
    cards = []
    for mid, c in CARDS.items():
        card = eb.card(
            mid,
            kind="PowerLawModel",
            plastic=dict(plastic),
            alpha=c["alpha"],
            t_sf=t_start,
            young=c["young"],
            nu=c["nu"],
        )
        card["Thermal"]["QT_factor"] = 0.0
        cards.append(card)
    mesh = eb.write_bar(tmp_path / "bar.inp", OWNERS)
    return eb.bar_config(
        mesh,
        tmp_path / "out",
        cards,
        eb.dirichlet("clamped", 3),
        t0=t_start,
        steps=2,
        temperature_ramp=(t_start, t_end),
    )


def test_grouped_rate_form_reads_each_owner(tmp_path):
    mgr = eb.run(_rate_form_raw(tmp_path))
    op = mgr.components.fe_operators["mechanical"]
    assert isinstance(op, GroupedMechanicalOperator)

    def pressure(c):
        return -3.0 * _bulk(c) * c["alpha"] * (T_END - T_START)

    _check_owners(mgr.fields.to_original_numpy("Stress"), pressure)


def test_grouped_rate_form_with_different_initial_temperatures_is_refused(tmp_path):
    """Each card stress-free at its own initial temperature, but the nodal start is blended.

    The component factory refuses per-card initial temperatures on this route before the
    operator factory's own eigenstrain check is reached; either refusal is accepted.
    """
    raw = _rate_form_raw(tmp_path)
    second = raw["materials"][1]["Thermal"]
    second["initial_temperature"] = second["stress_free_temperature"] = 320.0
    with pytest.raises(
        (NotImplementedError, RuntimeError),
        match=r"per-card initial temperatures|Thermal\.initial_temperature requires",
    ):
        eb.build(raw)


# Stateless Total Lagrangian groups: each owner's Cauchy stress at F_mech = F*^-1 (clamped).
_VOIGT = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
_C_BASE = 1e10 * np.array(
    [
        [20.0, 4.0, 3.0, 0.0, 0.0, 0.0],
        [4.0, 15.0, 3.5, 0.0, 0.0, 0.0],
        [3.0, 3.5, 12.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 5.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 4.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 6.0],
    ]
)
ORIENTED = {
    7: {
        "C": _C_BASE,
        "euler": (0.37, -1.1, 2.3),
        "alphas": (1.0e-5, 2.5e-5, -4.0e-6),
        "t_sf": 300.0,
    },
    101: {
        "C": 0.55 * _C_BASE[[2, 0, 1, 5, 3, 4]][:, [2, 0, 1, 5, 3, 4]],
        "euler": (-0.8, 0.45, 1.2),
        "alphas": (2.0e-5, 0.5e-5, 1.5e-5),
        "t_sf": 350.0,
    },
}
HYPER = {
    7: {"model": "neo_hookean", "mu": 7.7e10, "bulk": 1.67e11, "alpha": 1.2e-5, "t_sf": 300.0},
    101: {
        "model": "stvenant_kirchhoff",
        "mu": 2.6e10,
        "bulk": 7.0e10,
        "alpha": 2.3e-5,
        "t_sf": 350.0,
    },
}


def _rotation(euler):
    from ticonstit.orientation import R_from_euler_xyz

    return R_from_euler_xyz(*euler)


def _c4(C, R):
    pairs = {tuple(sorted(pair)): k for k, pair in enumerate(_VOIGT)}
    index = np.array([[pairs[tuple(sorted((i, j)))] for j in range(3)] for i in range(3)])
    local = C[index[:, :, None, None], index[None, None, :, :]]
    return np.einsum("ia,jb,kc,ld,abcd->ijkl", R, R, R, R, local)


def _oriented_cauchy(c):
    """Anisotropic SVK in the card frame, rotated orthotropic expansion, clamped at T0."""
    R = _rotation(c["euler"])
    F_star = R @ np.diag(np.exp(np.asarray(c["alphas"]) * (T0 - c["t_sf"]))) @ R.T
    F_m = np.linalg.inv(F_star)
    S_m = np.einsum("ijkl,kl->ij", _c4(c["C"], R), 0.5 * (F_m.T @ F_m - np.eye(3)))
    return eb.voigt(F_m @ S_m @ F_m.T / np.linalg.det(F_m))


def _hyper_cauchy(c):
    """Neo-Hookean or SVK at F_mech = exp(-alpha (T0 - T_sf)) I (isochoric parts vanish)."""
    g = np.exp(-c["alpha"] * (T0 - c["t_sf"]))
    if c["model"] == "neo_hookean":
        p = c["bulk"] * (g**3 - 1.0)
    else:
        p = 3.0 * c["bulk"] * 0.5 * (g * g - 1.0) / g
    return np.array([p, p, p, 0.0, 0.0, 0.0])


def _check_owner_values(stress, values):
    """Each element at its owner's Voigt stress, and not at the stress of the other owner."""
    expected = np.array([values[o] for o in OWNERS])
    other = {7: values[101], 101: values[7]}
    swapped = np.array([other[o] for o in OWNERS])
    scale = np.abs(expected).max()
    assert scale > 1e7
    for gp in range(stress.shape[1]):
        np.testing.assert_allclose(stress[:, gp, :], expected, rtol=RTOL, atol=RTOL * scale)
        assert not np.allclose(stress[:, gp, :], swapped, rtol=1e-6, atol=1e-6 * scale)


def _stateless_raw(tmp_path, cards):
    mesh = eb.write_bar(tmp_path / "bar.inp", OWNERS)
    return eb.bar_config(
        mesh,
        tmp_path / "out",
        cards,
        eb.dirichlet("clamped", 3),
        t0=T0,
        formulation="total_lagrangian",
    )


def test_grouped_oriented_elastic_reads_each_owner(tmp_path):
    cards = []
    for mid, c in ORIENTED.items():
        card = eb.card(mid, principal=c["alphas"], t_sf=c["t_sf"])
        card["Elastic"] = {"model": "anisotropic", "C_voigt": c["C"].tolist(), "rho": eb.RHO}
        card["orientation"] = {
            "palette": [
                {"input_form": "euler_xyz", "ax": 0.0, "ay": 0.0, "az": 0.0},
                dict(zip(("ax", "ay", "az"), c["euler"]), input_form="euler_xyz"),
            ],
            "assignments": [{"orient_id": 1, "regions": [mid]}],
        }
        cards.append(card)
    mgr = eb.run(_stateless_raw(tmp_path, cards))
    op = mgr.components.fe_operators["mechanical"]
    assert isinstance(op, GroupedMechanicalOperator)
    assert len(op.group_operators) == 2
    values = {mid: _oriented_cauchy(c) for mid, c in ORIENTED.items()}
    _check_owner_values(mgr.fields.to_original_numpy("Stress"), values)


def test_grouped_stateless_hyperelastic_reads_each_owner(tmp_path):
    cards = []
    for mid, c in HYPER.items():
        card = eb.card(mid, alpha=c["alpha"], t_sf=c["t_sf"])
        card.pop("Elastic")
        card["type"] = "HyperElastic"
        card["Physical"] = {"rho": eb.RHO}
        bulk_key = "kappa" if c["model"] == "neo_hookean" else "K"
        card["HyperElastic"] = {"model": c["model"], "mu": c["mu"], bulk_key: c["bulk"]}
        cards.append(card)
    mgr = eb.run(_stateless_raw(tmp_path, cards))
    op = mgr.components.fe_operators["mechanical"]
    assert isinstance(op, GroupedMechanicalOperator)
    assert len(op.group_operators) == 2
    values = {mid: _hyper_cauchy(c) for mid, c in HYPER.items()}
    _check_owner_values(mgr.fields.to_original_numpy("Stress"), values)
