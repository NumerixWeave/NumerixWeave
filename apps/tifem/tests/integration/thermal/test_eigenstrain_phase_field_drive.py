"""Thermal eigenstrain on the degraded-elastic phase-field route: the history drive is mechanical.

Staggered quasi-static thermo-mechanics on HEX8 bars (f64, CPU) with ``physics.mechanics.
eigenstrains: [thermal]``, steel-like cards (``K = E / (3 (1 - 2 nu))``, ``mu = E / (2 (1 + nu))``)
and the spall or ASB history route. The drives the PF kernels read are

* spall, small strain: ``K/2 <tr(eps - eps*)>+^2``;
* spall, Total Lagrangian: ``K/2 <ln J - tr eps*>+^2``. With ``F* = exp(eps*)`` (ticonstit)
  ``ln det F* = tr eps*`` exactly, so this is the logarithmic volume change of ``F F*^-1``;
* ASB: ``s:s / (4 mu)`` of the effective stress, ``mu dev(eps - eps*):dev(eps - eps*)`` here.

``eps* = alpha (T - T_sf)`` (isotropic) or ``diag(alpha_i) (T - T_sf)`` (principal triple).

Free body (symmetry planes only): the thermal strain is compatible, the converged state is
stress-free and the history must stay zero at every accepted step. The cases are a body cooled
from, and a body started below, its stress-free temperature: there the unsolved state is
tensile, so a drive read before the mechanical solve would show. (A heated body, or one started
above, is compressive before the solve and cannot show that failure.) The history is the
running maximum over accepted steps, so its final value bounds every step. The bound is the
drive of a residual mechanical strain of ``1e-9 alpha |dT|`` (a few orders above the solver
tolerances, nine below the thermal strain): ``H <= K/2 (3e-9 alpha dT)^2``, about ``1e-12``
J/m^3. Before the history was evaluated from the solved state and committed per accepted step,
a cooled free body kept ``K/2 (3 alpha dT)^2 = 1.08e6`` J/m^3.

Clamped body (every node fixed, ``eps = 0``, ``F = I``): ``eps_mech = -eps*``. Cooling by
``dT < 0`` gives the tensile drive ``K/2 (3 alpha dT)^2`` on both formulations. Heating gives a
compressive volume change and no spall drive; ``test_eigenstrain_phase_field_stress.py`` asserts
a zero history and phase field on every heated bar it runs, clamped ones included, on both
formulations. With a principal triple the volumetric part is ``K/2 <-(sum alpha_i) dT>+^2`` and
the ASB drive ``mu |dev(diag(alpha_i)) dT|^2``, checked against NumPy.

Conduction: one end held cold, the temperature diffuses along an otherwise insulated free bar
over several steps. The history must equal the running maximum, over accepted steps, of the
drive recomputed in NumPy from the converged total strain and the Gauss-point temperature.
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers import eigenstrain_block as eb

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

ALPHA = 1.2e-5
T_SF = 300.0
MU = eb.E_PA / (2.0 * (1.0 + eb.NU))
PF_PARAMS = {
    "Gc": 2.7e3,
    "ell": 0.5,
    "a1": 1.0,
    "a2": 0.0,
    "kappa": 1.0e-8,
    "xi": 0.0,
    "m": 2.0,
    "eta_d": 0.0,
}


def _damage(pf_type: str) -> dict:
    return {
        "enabled": True,
        "model": "phase_field",
        "coupling": "staggered",
        "pf_type": pf_type,
        "solver_approach": "history",
        "pf_viscosity": 0.0,
    }


def _run(tmp_path, bcs, *, pf_type="spall", formulation="small_strain", principal=None, **kw):
    nx = kw.pop("nx", 2)
    mesh = eb.write_bar(tmp_path / "bar.inp", (0,) * nx)
    # This degradation is concave at zero damage: with a drive above about Gc / (2 ell) the phase
    # equation has no stable solution and its CG solve fails. The drive does not depend on Gc.
    pf = {"pf_type": pf_type, "params": {**PF_PARAMS, "Gc": 1.0e9}}
    raw = eb.bar_config(
        mesh,
        tmp_path / "out",
        [eb.card(0, alpha=ALPHA, t_sf=T_SF, principal=principal, pf=pf)],
        bcs,
        formulation=formulation,
        damage=_damage(pf_type),
        **kw,
    )
    return eb.run(raw)


def _history(mgr) -> np.ndarray:
    sim = eb.mech_sim(mgr)
    history = sim.History.to_numpy()
    # The accepted step committed the history.
    np.testing.assert_array_equal(sim.History0.to_numpy(), history)
    return history


#: (temperature at t = 0, temperature ramp over the run or None): cooled, and started below the
#: stress-free temperature (held there).
FREE_CASES = {
    "cooled": (T_SF, (T_SF, T_SF - 100.0)),
    "start_below": (T_SF - 100.0, None),
}


@pytest.mark.parametrize("formulation", ["small_strain", "total_lagrangian"])
@pytest.mark.parametrize("case", sorted(FREE_CASES))
def test_free_body_keeps_zero_spall_history(tmp_path, formulation, case):
    t0, ramp = FREE_CASES[case]
    mgr = _run(
        tmp_path,
        eb.dirichlet("free", 2),
        formulation=formulation,
        t0=t0,
        temperature_ramp=ramp,
        steps=2,
    )
    bound = 0.5 * eb.BULK * (3.0e-9 * ALPHA * 100.0) ** 2
    history = _history(mgr)
    assert np.all(history >= 0.0)
    assert history.max() <= bound, (history.max(), bound)


def test_free_body_keeps_zero_asb_history_with_principal_expansion(tmp_path):
    principal = (1.0e-5, 2.0e-5, 3.0e-5)
    mgr = _run(
        tmp_path,
        eb.dirichlet("free", 2),
        pf_type="asb",
        principal=principal,
        t0=T_SF,
        temperature_ramp=(T_SF, T_SF - 100.0),
        steps=2,
    )
    bound = MU * (1.0e-9 * max(principal) * 100.0) ** 2
    history = _history(mgr)
    assert history.max() <= bound, (history.max(), bound)


@pytest.mark.parametrize("formulation", ["small_strain", "total_lagrangian"])
def test_clamped_cooled_body_takes_the_analytic_spall_drive(tmp_path, formulation):
    d_t = -100.0
    mgr = _run(
        tmp_path,
        eb.dirichlet("clamped", 2),
        formulation=formulation,
        t0=T_SF,
        temperature_ramp=(T_SF, T_SF + d_t),
    )
    expected = 0.5 * eb.BULK * (3.0 * ALPHA * d_t) ** 2
    assert expected == pytest.approx(1.08e6, rel=1e-3)
    np.testing.assert_allclose(_history(mgr), expected, rtol=1.0e-10, atol=0.0)


def _principal_reference(principal, d_t):
    """NumPy drives of a clamped body with ``eps* = diag(alpha_i) dT``: ``(spall, asb)``."""
    eps_mech = -np.diag(principal) * d_t
    tr = np.trace(eps_mech)
    dev = eps_mech - tr / 3.0 * np.eye(3)
    sigma = eb.sym(eb.isotropic_c6() @ eb.voigt(eps_mech))
    s = sigma - np.trace(sigma) / 3.0 * np.eye(3)
    asb = float(np.sum(s * s) / (4.0 * MU))
    assert asb == pytest.approx(MU * float(np.sum(dev * dev)), rel=1e-12)
    spall = 0.5 * eb.BULK * max(tr, 0.0) ** 2
    return spall, asb


@pytest.mark.parametrize("pf_type", ["asb", "spall"])
def test_clamped_principal_expansion_matches_numpy(tmp_path, pf_type):
    principal = (1.0e-5, 2.0e-5, 3.0e-5)
    d_t = -100.0
    mgr = _run(
        tmp_path,
        eb.dirichlet("clamped", 2),
        pf_type=pf_type,
        principal=principal,
        t0=T_SF,
        temperature_ramp=(T_SF, T_SF + d_t),
    )
    spall, asb = _principal_reference(principal, d_t)
    expected = asb if pf_type == "asb" else spall
    assert expected > 0.0
    np.testing.assert_allclose(_history(mgr), expected, rtol=1.0e-10, atol=0.0)


def test_conduction_history_is_the_running_max_of_the_converged_drive(tmp_path):
    nx = 4
    steps = 3
    mesh = eb.write_bar(tmp_path / "bar.inp", (0,) * nx)
    # A toughness high enough that damage stays negligible: the stagger then converges in a few
    # passes (the drive does not depend on Gc), instead of slowly contracting under softening.
    pf = {"pf_type": "spall", "params": {**PF_PARAMS, "Gc": 1.0e9}}
    bcs = [
        *eb.dirichlet("free", nx),
        {"field": "temperature", "region": "x0", "value": T_SF - 100.0},
    ]
    raw = eb.bar_config(
        mesh,
        tmp_path / "out",
        [eb.card(0, alpha=ALPHA, t_sf=T_SF, pf=pf)],
        bcs,
        t0=T_SF,
        damage=_damage("spall"),
        steps=steps,
    )
    # Steps of 1e5 s: the diffusion length sqrt(k t / (rho c_p)) of each step is about 1 m.
    raw["solver"]["time"] = {"total": steps * 1.0e5, "dt": 1.0e5}
    # The stagger stops once the relative L2 change of the nodal temperature between passes is
    # below solver.thermal.stagger_tol; the linear thermal solve runs to rtol.
    raw["solver"]["thermal"]["rtol"] = 1.0e-10
    raw["solver"]["thermal"]["stagger_tol"] = 1.0e-12
    mgr = eb.build(raw)
    strategy = mgr.strategy
    strategy.initialize()
    sim = strategy._sim
    thermal = mgr.components.fe_operators["thermal"].integrator

    running = np.zeros(sim.History.shape)
    previous_mean = T_SF
    for step in range(steps):
        strategy._step_count = step + 1
        result = strategy._step()
        assert result.converged
        strategy._time = result.time

        thermal.interpolate_T_to_GP()
        t_gp = sim.T_GP.to_numpy()
        strain = sim.Strain.to_numpy()
        tr = strain[..., 0] + strain[..., 1] + strain[..., 2] - 3.0 * ALPHA * (t_gp - T_SF)
        drive = 0.5 * eb.BULK * np.maximum(tr, 0.0) ** 2
        running = np.maximum(running, drive)
        history = sim.History.to_numpy()
        np.testing.assert_allclose(history, running, rtol=1.0e-8, atol=1.0e-12 * running.max())
        np.testing.assert_array_equal(sim.History0.to_numpy(), history)

        mean = float(sim.Temperature.to_numpy().mean())
        assert mean < previous_mean  # the cold end keeps cooling the bar
        previous_mean = mean
    assert running.max() > 1.0e3  # the cold end pulls on the warm bar: a real tensile drive


def test_implicit_dynamic_degraded_elastic_route_is_refused(tmp_path):
    mesh = eb.write_bar(tmp_path / "bar.inp", (0, 0))
    raw = eb.bar_config(
        mesh,
        tmp_path / "out",
        [eb.card(0, alpha=ALPHA, t_sf=T_SF, pf={"pf_type": "spall", "params": dict(PF_PARAMS)})],
        eb.dirichlet("free", 2),
        t0=T_SF,
        analysis="implicit_dynamic",
        damage=_damage("spall"),
    )
    raw["solver"]["damage"] = {"max_stagger": 20, "stagger_tol": 1e-12}
    with pytest.raises(
        (NotImplementedError, RuntimeError, ValueError), match="degraded-elastic phase-field"
    ):
        eb.build(raw)
