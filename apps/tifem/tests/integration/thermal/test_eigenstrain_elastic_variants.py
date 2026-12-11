"""Thermal eigenstrain on further elastic variants: the per-point stiffness field on small strain,
implicit dynamics, and a temperature that evolves by conduction inside the quasi-static stagger.

- ``Elastic.model: field`` (small strain, one card): free expansion has zero stress and total
  strain ``theta``; the fully clamped bar ``sigma = -C (theta, theta, theta, 0, 0, 0)`` with the
  card's ``C_voigt``.
- ``analysis_type: implicit_dynamic`` on the elastic routes (single small strain, single SVK and
  the grouped constant-elastic small-strain route): the transient coupling solves the mechanics
  once per step, before the thermal step, and prescribed temperatures reach ``Sim.Temperature``
  only in the thermal step. The mechanics of step ``n`` therefore sees the temperature at the end
  of step ``n - 1``. Under a prescribed ramp on every node of a fully clamped bar (no motion) the
  stress after the last step ``N`` is the closed form at ``T(t_{N-1})``, not at ``T(t_N)``.
- Conduction: a fully clamped small-strain bar with the temperature prescribed on one end face
  and an insulated remainder, one backward-Euler step long enough for heat to spread. With every
  node clamped the stress is pointwise, ``sigma = -3 K alpha (T_gp - T_sf) I``; the reference
  interpolates the converged nodal temperature trilinearly to the Gauss points, so it tests the
  temperature the mechanics saw at stagger convergence against the final field.
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers import eigenstrain_block as eb

from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

ALPHA, T_SF = 1.2e-5, 300.0
RTOL = 1e-10
C_FIELD = 1e9 * np.array(
    [
        [200.0, 40.0, 35.0, 4.0, 0.0, 0.0],
        [40.0, 180.0, 38.0, 0.0, 0.0, 0.0],
        [35.0, 38.0, 160.0, 0.0, 0.0, 0.0],
        [4.0, 0.0, 0.0, 60.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 55.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 50.0],
    ]
)


def _assert_stress(stress, ref):
    ref = np.asarray(ref, dtype=float)
    scale = np.abs(ref).max()
    assert scale > 1e7
    np.testing.assert_allclose(
        stress, np.broadcast_to(ref, stress.shape), rtol=RTOL, atol=RTOL * scale
    )


@pytest.mark.parametrize("case", ["free", "clamped"])
def test_stiffness_field_small_strain(tmp_path, case):
    t0 = 420.0
    theta = ALPHA * (t0 - T_SF)
    card = eb.card(0, alpha=ALPHA, t_sf=T_SF)
    card["Elastic"] = {"model": "field", "C_voigt": C_FIELD.tolist(), "rho": eb.RHO}
    mesh = eb.write_bar(tmp_path / "bar.inp", (0, 0))
    raw = eb.bar_config(mesh, tmp_path / "out", [card], eb.dirichlet(case, 2), t0=t0)
    mgr = eb.run(raw)
    assert mgr.components.fe_operators["mechanical"].integrator._eig_on
    stress, strain = (mgr.fields.to_original_numpy(n) for n in ("Stress", "Strain"))
    if case == "free":
        np.testing.assert_allclose(stress, 0.0, atol=RTOL * eb.E_PA * theta)
        np.testing.assert_allclose(
            strain,
            np.broadcast_to([theta] * 3 + [0.0] * 3, strain.shape),
            rtol=RTOL,
            atol=RTOL * theta,
        )
    else:
        _assert_stress(stress, -C_FIELD @ np.array([theta] * 3 + [0.0] * 3))


# Implicit dynamics: ramp T 300 -> 450 K over three 1 s steps, prescribed on every node.
RAMP = (300.0, 450.0)
STEPS = 3
T_SEEN = RAMP[0] + (RAMP[1] - RAMP[0]) * (STEPS - 1) / STEPS  # T(t_{N-1}) = 400 K


def _dynamic_raw(tmp_path, cards, owners, formulation):
    mesh = eb.write_bar(tmp_path / "bar.inp", owners)
    return eb.bar_config(
        mesh,
        tmp_path / "out",
        cards,
        eb.dirichlet("clamped", len(owners)),
        t0=RAMP[0],
        formulation=formulation,
        analysis="implicit_dynamic",
        steps=STEPS,
        temperature_ramp=RAMP,
    )


def _svk_p(young, nu, theta):
    lam = young * nu / ((1 + nu) * (1 - 2 * nu))
    mu = young / (2 * (1 + nu))
    g = np.exp(-theta)
    return (3 * lam + 2 * mu) * 0.5 * (g * g - 1.0) / g


@pytest.mark.parametrize("formulation", ["small_strain", "total_lagrangian"])
def test_implicit_dynamic_sees_the_previous_step_temperature(tmp_path, formulation):
    t_sf = 280.0
    raw = _dynamic_raw(tmp_path, [eb.card(0, alpha=ALPHA, t_sf=t_sf)], (0, 0), formulation)
    mgr = eb.run(raw)
    np.testing.assert_allclose(eb.mech_sim(mgr).Temperature.to_numpy(), RAMP[1], rtol=1e-12)
    theta = ALPHA * (T_SEEN - t_sf)
    if formulation == "small_strain":
        p = -3.0 * eb.BULK * theta
    else:
        p = _svk_p(eb.E_PA, eb.NU, theta)
    _assert_stress(mgr.fields.to_original_numpy("Stress"), [p, p, p, 0.0, 0.0, 0.0])


def test_grouped_constant_elastic_implicit_dynamic_lag(tmp_path):
    owners = (7, 101, 7)
    params = {
        7: {"young": 2.0e11, "nu": 0.30, "alpha": 1.2e-5, "t_sf": 280.0},
        101: {"young": 7.0e10, "nu": 0.33, "alpha": 2.3e-5, "t_sf": 350.0},
    }
    cards = [
        eb.card(mid, alpha=c["alpha"], t_sf=c["t_sf"], young=c["young"], nu=c["nu"])
        for mid, c in params.items()
    ]
    mgr = eb.run(_dynamic_raw(tmp_path, cards, owners, "small_strain"))
    assert isinstance(mgr.components.fe_operators["mechanical"], GroupedMechanicalOperator)

    def p(c):
        bulk = c["young"] / (3.0 * (1.0 - 2.0 * c["nu"]))
        return -3.0 * bulk * c["alpha"] * (T_SEEN - c["t_sf"])

    expected = np.array([[p(params[o])] * 3 + [0.0] * 3 for o in owners])
    swapped = np.array([[p(params[{7: 101, 101: 7}[o]])] * 3 + [0.0] * 3 for o in owners])
    stress = mgr.fields.to_original_numpy("Stress")
    scale = np.abs(expected).max()
    for gp in range(stress.shape[1]):
        np.testing.assert_allclose(stress[:, gp, :], expected, rtol=RTOL, atol=RTOL * scale)
        assert not np.allclose(stress[:, gp, :], swapped, rtol=1e-6, atol=1e-6 * scale)


def test_conduction_in_the_quasi_static_stagger(tmp_path):
    t0, t_hot, nx = 300.0, 500.0, 4
    mesh = eb.write_bar(tmp_path / "bar.inp", (0,) * nx)
    raw = eb.bar_config(
        mesh, tmp_path / "out", [eb.card(0, alpha=ALPHA, t_sf=T_SF)], eb.dirichlet("clamped", nx)
    )
    raw["physics"]["thermal"]["initial_temperature"] = t0
    raw["boundary_conditions"]["dirichlet"].append(
        {"field": "temperature", "region": "x0", "value": t_hot}
    )
    # One long step: the diffusion length sqrt(k t / rho c) is about 1 m on this 4 m bar.
    raw["solver"]["time"] = {"total": 8.0e4, "dt": 8.0e4}
    mgr = eb.run(raw)
    T = mgr.fields.to_original_numpy("Temperature")
    # Nodes and elements in the order write_bar emits them (mesh order).
    xyz = np.array([(i, j, k) for i in range(nx + 1) for j in range(2) for k in range(2)], float)
    node = {tuple(p): n for n, p in enumerate(xyz.astype(int).tolist())}
    corners = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    # The field is not uniform: conduction moved heat part of the way along the bar.
    assert T.max() - T.min() > 50.0 and np.sort(T)[len(T) // 2] - t0 > 1.0

    a = 1.0 / np.sqrt(3.0)
    stress = mgr.fields.to_original_numpy("Stress")
    for e in range(nx):
        nodes = np.array([node[(e + ci, cj, ck)] for ci, cj, ck in corners])
        x = xyz[nodes]
        lo, hi = x.min(axis=0), x.max(axis=0)
        centre, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        ref = []
        for sx in (-a, a):
            for sy in (-a, a):
                for sz in (-a, a):
                    nat = np.array([sx, sy, sz])
                    corner = np.sign((x - centre) / half)
                    weights = np.prod(1.0 + corner * nat, axis=1) / 8.0
                    ref.append(-3.0 * eb.BULK * ALPHA * (weights @ T[nodes] - T_SF))
        ref = np.sort(ref)
        assert np.ptp(ref) > 1e5  # the Gauss points of an element see different temperatures
        got = np.sort(stress[e, :, 0])
        np.testing.assert_allclose(got, ref, rtol=RTOL, atol=RTOL * np.abs(ref).max())
        for k in (1, 2):
            np.testing.assert_allclose(
                np.sort(stress[e, :, k]), ref, rtol=RTOL, atol=RTOL * np.abs(ref).max()
            )
        np.testing.assert_allclose(stress[e, :, 3:], 0.0, atol=RTOL * np.abs(ref).max())
    # Every node is clamped, so the total strain is exactly zero.
    np.testing.assert_allclose(mgr.fields.to_original_numpy("Strain"), 0.0, atol=1e-14)
