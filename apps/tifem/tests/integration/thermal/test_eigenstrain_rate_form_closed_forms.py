"""Closed-form stresses and the tangent of thermal eigenstrain on the rate-form plastic integrator.

Small strain and corotational TL, cards with a yield stress far above the thermal stress, so the
return map stays elastic. Unless a test says otherwise the temperature is prescribed on every node
and ramps ``300 -> 400 K`` over two steps; the card is stress-free at 300 K, the initial
temperature. The return map receives ``D - alpha (T - T_c) I / dt`` with ``T_c`` the committed
per-point start temperature ``EigTemp0``, so after the ramp the clamped bar has
``sigma = -3 K alpha dT I`` and the uniaxially clamped bar ``sigma_xx = -E alpha dT``.

- Rotated orthotropic expansion on small strain (fixed material frame) against
  ``-C : (R diag(alpha_i dT) R^T)``: single card under the ramp, single card under implicit
  dynamics (the mechanics of step ``n`` sees ``T(t_{n-1})``) and a two-card grouped bar (distinct
  coefficients, orientations, moduli and stress-free temperatures, owner-swap check) at a uniform
  initial temperature. The unrotated reference is checked to differ. The corotational route's
  orthotropic expansion is covered in ``test_eigenstrain_corotational_orthotropic.py``.
- A Johnson-Cook card with an equation of state takes the full eigenstrain: this route does not
  evaluate the EOS (its volumetric response is the elastic bulk modulus), so it runs bit for bit
  like the same card without the EOS block, on both formulations.
- The tangent is checked against a central difference of the force with the eigenstrain
  increment active.

Free expansion, initial temperatures away from the stress-free one, implicit dynamics of
isotropic cards, restarts, cut-backs and grouped isotropic and EOS owners are covered in
``test_eigenstrain_rate_form_start_temperature.py``.
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers import eigenstrain_block as eb
from _helpers.eigenstrain_rate_form import (
    POWER_LAW,
    T_END,
    T_START,
    THETA,
    check,
    rate_form_config,
)

from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

RTOL = 1e-10


def _check_relative(got, expected):
    """``got`` against ``expected`` to ``RTOL`` of the largest expected component."""
    expected = np.broadcast_to(np.asarray(expected, dtype=float), got.shape)
    scale = np.abs(expected).max()
    assert scale > 1e6
    np.testing.assert_allclose(got, expected, rtol=RTOL, atol=RTOL * scale)


@pytest.mark.parametrize("formulation", ["small_strain", "total_lagrangian"])
@pytest.mark.parametrize("case", ["clamped", "uniaxial"])
def test_rate_form_thermal_eigenstrain(tmp_path, case, formulation):
    mgr = eb.run(rate_form_config(tmp_path, case, formulation))
    np.testing.assert_allclose(mgr.fields.to_original_numpy("T_GP"), T_END, rtol=1e-12)
    stress = mgr.fields.to_original_numpy("Stress")
    if case == "clamped":
        p = -3.0 * eb.BULK * THETA
        check(stress, [p, p, p, 0.0, 0.0, 0.0])
    else:
        check(stress, [-eb.E_PA * THETA, 0.0, 0.0, 0.0, 0.0, 0.0])
    assert np.all(mgr.fields.to_original_numpy("PEEQ") == 0.0)


def test_rate_form_rotated_orthotropic_small_strain(tmp_path):
    from ticonstit.orientation import R_from_euler_xyz

    alphas = (1.0e-5, 2.5e-5, -4.0e-6)
    euler = (0.37, -1.1, 2.3)
    mgr = eb.run(
        rate_form_config(
            tmp_path,
            "clamped",
            "small_strain",
            principal=alphas,
            orientation=eb.rotated_orientation(*euler),
        )
    )
    R = R_from_euler_xyz(*euler)
    eps_star = R @ np.diag(np.asarray(alphas) * (T_END - T_START)) @ R.T
    ref = -eb.isotropic_c6() @ eb.voigt(eps_star)
    check(mgr.fields.to_original_numpy("Stress"), ref)


# Orthotropic cards beyond the single quasi-static route: implicit dynamics (T 300 -> 450 K over
# three 1 s steps, the last mechanics sees T(t_2)) and a grouped bar at a uniform 400 K.
RAMP, STEPS = (300.0, 450.0), 3
T_SEEN = RAMP[0] + (RAMP[1] - RAMP[0]) * (STEPS - 1) / STEPS
T_INIT = 400.0
OWNERS = (7, 101, 7)
SWAP = {7: 101, 101: 7}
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
        plastic=dict(POWER_LAW),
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
    mesh = eb.write_bar(tmp_path / "bar.inp", (0, 0))
    raw = eb.bar_config(
        mesh,
        tmp_path / "out",
        [_ortho_card(0, c)],
        eb.dirichlet("clamped", 2),
        t0=RAMP[0],
        analysis="implicit_dynamic",
        steps=STEPS,
        temperature_ramp=RAMP,
    )
    mgr = eb.run(raw)
    integ = mgr.components.fe_operators["mechanical"].integrator
    assert integ._eig_on and integ._eig_oriented
    ref = _ortho_stress(c, T_SEEN)
    _check_relative(mgr.fields.to_original_numpy("Stress"), ref)
    assert (
        np.abs(ref - _ortho_stress(c, T_SEEN, euler=(0.0, 0.0, 0.0))).max()
        > 0.1 * np.abs(ref).max()
    )


def test_grouped_small_strain_orthotropic_reads_each_owner(tmp_path):
    mesh = eb.write_bar(tmp_path / "bar.inp", OWNERS)
    raw = eb.bar_config(
        mesh,
        tmp_path / "out",
        [_ortho_card(mid, c) for mid, c in ORTHO.items()],
        eb.dirichlet("clamped", len(OWNERS)),
        t0=T_INIT,
    )
    mgr = eb.run(raw)
    assert isinstance(mgr.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    stress = mgr.fields.to_original_numpy("Stress")
    for e, owner in enumerate(OWNERS):
        _check_relative(stress[e], _ortho_stress(ORTHO[owner], T_INIT))
        other = _ortho_stress(ORTHO[SWAP[owner]], T_INIT)
        assert not np.allclose(stress[e], np.broadcast_to(other, stress[e].shape), rtol=1e-6)
    for owner, c in ORTHO.items():
        ref = _ortho_stress(c, T_INIT)
        assert (
            np.abs(ref - _ortho_stress(c, T_INIT, euler=(0.0, 0.0, 0.0))).max()
            > 0.1 * np.abs(ref).max()
        ), owner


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


@pytest.mark.parametrize("formulation", ["small_strain", "total_lagrangian"])
def test_eos_card_takes_the_full_eigenstrain(tmp_path, formulation):
    """A Johnson-Cook card with a Gruneisen block runs like the same card without the block.

    The rate-form route never evaluates the EOS (its volumetric response is the elastic bulk
    modulus), so the card takes the total eigenstrain. The return map and tangent it calls do
    not read the EOS, so the stresses of the clamped bar agree bit for bit with the EOS-free
    card, and both equal the closed form. The route does not read the EOS under any boundary
    condition, so one clamped bar per formulation shows it.
    """
    stresses = {}
    for label, eos in (("eos", GRUNEISEN), ("plain", None)):
        raw = rate_form_config(tmp_path / label, "clamped", formulation)
        raw["materials"][0].update(type="JohnsonCook", Plastic=dict(JOHNSON_COOK))
        if eos is not None:
            raw["materials"][0]["EOS"] = dict(eos)
        mgr = eb.run(raw)
        assert mgr.components.fe_operators["mechanical"].integrator._eig_on
        assert np.all(mgr.fields.to_original_numpy("PEEQ") == 0.0)
        stresses[label] = mgr.fields.to_original_numpy("Stress")
    np.testing.assert_array_equal(stresses["eos"], stresses["plain"])
    p = -3.0 * eb.BULK * THETA
    check(stresses["eos"], [p, p, p, 0.0, 0.0, 0.0])


@pytest.mark.parametrize("formulation", ["small_strain", "total_lagrangian"])
def test_tangent_matches_finite_difference_of_the_force(tmp_path, formulation):
    """Assembled tangent against a central difference of the force, eigenstrain increment active.

    Elastic regime (the yield stress is far above the stress here) at a random displacement
    increment and random start / end temperatures. On small strain the tangent is the exact
    derivative of the force (rtol 1e-6). The corotational TL tangent is not, with or without an
    eigenstrain (relative mismatch 4.9e-5 at this state, from the approximated rotation
    terms), so there the check is that the eigenstrain increment leaves that mismatch unchanged.
    """
    import taichi as ti

    raw = rate_form_config(tmp_path, "free", formulation)
    mgr = eb.build(raw)
    op = mgr.components.fe_operators["mechanical"]
    integ, sim = op.integrator, op.sim
    assert integ._eig_on
    sim.dt = 1.0
    n = sim.Displacement.shape[0]
    rng = np.random.default_rng(5)
    u0 = rng.normal(scale=2e-4, size=(n, 3))
    v = rng.normal(size=(n, 3))
    t_end = rng.uniform(300.0, 400.0, size=n)
    # Committed per-point start temperatures, independent of the nodal field.
    sim.EigTemp0.from_numpy(rng.uniform(300.0, 400.0, size=sim.EigTemp0.shape))

    def force(u):
        sim.Displacement.from_numpy(u)
        sim.Force.fill(0.0)
        integ.Calc_Inner_Force()
        return sim.Force.to_numpy()

    def mismatch():
        h = 1e-8
        fd = (force(u0 + h * v) - force(u0 - h * v)) / (2 * h)
        force(u0)
        integ.Calc_Element_Stiffness()
        x = ti.Vector.field(3, ti.f64, shape=n)
        y = ti.Vector.field(3, ti.f64, shape=n)
        x.from_numpy(v)
        integ.Mat_Vec_Ku(x, y)
        return np.abs(y.to_numpy() - fd).max() / np.abs(fd).max()

    sim.Temperature.from_numpy(t_end)
    with_eig = mismatch()
    eig_force = force(u0)
    # Zero increment: commit the temperature the residual just used, so the eigenstrain drops out.
    sim.EigTemp0.copy_from(sim.EigTemp)
    without_eig = mismatch()
    # The eigenstrain increment changes the force at this state (otherwise nothing is tested).
    assert np.abs(force(u0) - eig_force).max() > 1e-3 * np.abs(eig_force).max()
    assert np.all(mgr.fields.to_original_numpy("PEEQ") == 0.0)
    if formulation == "small_strain":
        assert with_eig < 1e-6
    else:
        assert with_eig < 1e-3
        assert with_eig <= 1.01 * without_eig + 1e-9
