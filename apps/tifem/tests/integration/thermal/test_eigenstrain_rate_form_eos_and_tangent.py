"""EOS card and assembled tangent on the rate-form plastic integrator.

A Johnson-Cook card with an equation of state takes the full eigenstrain: this route does not
evaluate the EOS (its volumetric response is the elastic bulk modulus), so it runs bit for bit
like the same card without the EOS block. The tangent is checked against a central difference
of the force with the eigenstrain increment active. Initial temperatures away from the
stress-free one, implicit dynamics, restarts and cut-backs are covered in
``test_eigenstrain_rate_form_start_temperature.py``; the closed-form stresses of the power-law
card are in ``test_eigenstrain_rate_form_closed_forms.py``.
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers import eigenstrain_block as eb
from _helpers.eigenstrain_rate_form import THETA, check, rate_form_config

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")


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


@pytest.mark.parametrize(
    ("case", "formulation"),
    [
        ("free", "small_strain"),
        ("clamped", "small_strain"),
        ("uniaxial", "small_strain"),
        ("clamped", "total_lagrangian"),
    ],
)
def test_eos_card_takes_the_full_eigenstrain(tmp_path, case, formulation):
    """A Johnson-Cook card with a Gruneisen block runs like the same card without the block.

    The rate-form route never evaluates the EOS (its volumetric response is the elastic bulk
    modulus), so the card takes the total eigenstrain. The return map and tangent it calls do
    not read the EOS, so the stresses agree bit for bit with the EOS-free card, and both equal
    the closed forms.
    """
    stresses = {}
    for label, eos in (("eos", GRUNEISEN), ("plain", None)):
        raw = rate_form_config(tmp_path / label, case, formulation)
        raw["materials"][0].update(type="JohnsonCook", Plastic=dict(JOHNSON_COOK))
        if eos is not None:
            raw["materials"][0]["EOS"] = dict(eos)
        mgr = eb.run(raw)
        assert mgr.components.fe_operators["mechanical"].integrator._eig_on
        assert np.all(mgr.fields.to_original_numpy("PEEQ") == 0.0)
        stresses[label] = mgr.fields.to_original_numpy("Stress")
    np.testing.assert_array_equal(stresses["eos"], stresses["plain"])
    if case == "free":
        check(stresses["eos"], 0.0)
    elif case == "clamped":
        p = -3.0 * eb.BULK * THETA
        check(stresses["eos"], [p, p, p, 0.0, 0.0, 0.0])
    else:
        check(stresses["eos"], [-eb.E_PA * THETA, 0.0, 0.0, 0.0, 0.0, 0.0])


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
