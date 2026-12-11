"""Thermal eigenstrain on the degraded-elastic phase-field route: the stress, not only the drive.

Staggered quasi-static thermo-mechanics on HEX8 bars (f64, CPU), spall history route, heated
bars only: every case below keeps a compressive mechanical volume change, so the spall drive is
zero, the phase field stays exactly zero and ``Sim.Stress`` is the undegraded stress of the
mechanical strain. The references are closed forms or NumPy, written from the definitions
(``eps* = Q diag(alpha_i) Q^T dT``, ``F* = exp(eps*)``, SVK ``S_mech = C : E(F F*^-1)``):

- small strain, axially clamped and laterally free (the lateral displacements are solved):
  ``sigma_xx = -E alpha dT``, lateral strain ``(1 + nu) alpha dT``;
- Total Lagrangian (SVK), axially clamped and laterally free: ``F = diag(1, l, l)``, the
  lateral stretch from ``S_mech,yy = 0`` and the Cauchy stress of the law at ``F_mech``;
- orthotropic expansion along an Euler-rotated card frame, clamped, small strain and SVK: the
  stress has shear components that only the rotated frame produces, and the unrotated
  reference is checked to differ.

The cold-curve spall drive (``eos_energy: cold``) with an eigenstrain cannot be configured: an
EOS block requires a Plastic block, and a plastic card with a phase field selects the plastic
phase-field route, which refuses eigenstrains. The last two tests pin both refusals.
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers import eigenstrain_block as eb

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

ALPHA = 1.2e-5
T_SF, T_HOT = 300.0, 450.0
THETA = ALPHA * (T_HOT - T_SF)
RTOL = 1e-10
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
DAMAGE = {
    "enabled": True,
    "model": "phase_field",
    "coupling": "staggered",
    "pf_type": "spall",
    "solver_approach": "history",
    "pf_viscosity": 0.0,
}
# Positive coefficients: heating compresses every principal direction, so no spall drive.
ALPHAS = (1.0e-5, 2.5e-5, 4.0e-6)
EULER = (0.37, -1.1, 2.3)


def _lame(young=eb.E_PA, nu=eb.NU):
    return young * nu / ((1 + nu) * (1 - 2 * nu)), young / (2 * (1 + nu))


def _run(tmp_path, case, formulation, **card_kw):
    mesh = eb.write_bar(tmp_path / "bar.inp", (0, 0))
    pf = {"pf_type": "spall", "params": dict(PF_PARAMS)}
    raw = eb.bar_config(
        mesh,
        tmp_path / "out",
        [eb.card(0, alpha=ALPHA, t_sf=T_SF, pf=pf, **card_kw)],
        eb.dirichlet(case, 2),
        t0=T_SF,
        temperature_ramp=(T_SF, T_HOT),
        formulation=formulation,
        damage=dict(DAMAGE),
        steps=2,
    )
    mgr = eb.run(raw)
    integ = mgr.components.fe_operators["mechanical"].integrator
    assert type(integ).__name__ == "MechanicalPFIntegrator" and integ._eig_on
    sim = eb.mech_sim(mgr)
    # The heated body never gets a tensile drive: no damage, undegraded stress.
    np.testing.assert_array_equal(sim.History.to_numpy(), 0.0)
    np.testing.assert_array_equal(sim.Phi.to_numpy(), 0.0)
    np.testing.assert_allclose(sim.Temperature.to_numpy(), T_HOT, rtol=1e-13)
    return mgr


def _check(got, expected):
    expected = np.broadcast_to(np.asarray(expected, dtype=float), got.shape)
    scale = np.abs(expected).max()
    assert scale > 1e7
    np.testing.assert_allclose(got, expected, rtol=RTOL, atol=RTOL * scale)


def test_small_strain_laterally_free_bar(tmp_path):
    mgr = _run(tmp_path, "uniaxial", "small_strain")
    _check(mgr.fields.to_original_numpy("Stress"), [-eb.E_PA * THETA, 0, 0, 0, 0, 0])
    strain = mgr.fields.to_original_numpy("Strain")
    lateral = (1.0 + eb.NU) * THETA
    np.testing.assert_allclose(strain[..., 0], 0.0, atol=RTOL * THETA)
    np.testing.assert_allclose(strain[..., 1:3], lateral, rtol=RTOL)
    np.testing.assert_allclose(strain[..., 3:], 0.0, atol=RTOL * THETA)


def _svk_uniaxial_reference():
    """``F = diag(1, l, l)``, ``F* = e^theta I``: Cauchy stress and Green-Lagrange strain."""
    lam, mu = _lame()
    e_xx = 0.5 * (np.exp(-2.0 * THETA) - 1.0)  # mechanical Green-Lagrange, axial
    e_yy = -lam * e_xx / (2.0 * (lam + mu))  # from S_mech,yy = S_mech,zz = 0
    stretch = np.exp(THETA) * np.sqrt(1.0 + 2.0 * e_yy)
    F_m = np.diag([np.exp(-THETA), stretch * np.exp(-THETA), stretch * np.exp(-THETA)])
    E_m = np.diag([e_xx, e_yy, e_yy])
    S_m = lam * np.trace(E_m) * np.eye(3) + 2.0 * mu * E_m
    np.testing.assert_allclose(S_m[1, 1], 0.0, atol=1e-6)
    cauchy = F_m @ S_m @ F_m.T / np.linalg.det(F_m)
    green = 0.5 * (np.diag([1.0, stretch, stretch]) ** 2 - np.eye(3))
    return eb.voigt(cauchy), eb.voigt(green)


def test_total_lagrangian_laterally_free_bar(tmp_path):
    mgr = _run(tmp_path, "uniaxial", "total_lagrangian")
    stress_ref, green_ref = _svk_uniaxial_reference()
    _check(mgr.fields.to_original_numpy("Stress"), stress_ref)
    strain = mgr.fields.to_original_numpy("Strain")
    np.testing.assert_allclose(
        strain, np.broadcast_to(green_ref, strain.shape), rtol=1e-9, atol=1e-12
    )
    # The free lateral stretch is not the small-strain one (the nonlinear kinematics matter).
    assert abs(green_ref[1] - (1.0 + eb.NU) * THETA) > 1e-4 * THETA


def _rotated_reference(formulation, euler=EULER):
    from ticonstit.orientation import R_from_euler_xyz

    R = R_from_euler_xyz(*euler)
    dT = T_HOT - T_SF
    C = eb.isotropic_c6()
    if formulation == "small_strain":
        return -C @ eb.voigt(R @ np.diag(np.asarray(ALPHAS) * dT) @ R.T)
    F_star = R @ np.diag(np.exp(np.asarray(ALPHAS) * dT)) @ R.T
    G = np.linalg.inv(F_star)
    E_m = 0.5 * (G.T @ G - np.eye(3))  # F = I, so F_mech = F*^-1
    S_m = eb.sym(C @ eb.voigt(E_m))
    S = np.linalg.det(F_star) * G @ S_m @ G.T  # pulled back; F = I, so Cauchy = S
    return eb.voigt(S)


@pytest.mark.parametrize("formulation", ["small_strain", "total_lagrangian"])
def test_clamped_rotated_orthotropic_stress(tmp_path, formulation):
    mgr = _run(
        tmp_path,
        "clamped",
        formulation,
        principal=ALPHAS,
        orientation=eb.rotated_orientation(*EULER),
    )
    ref = _rotated_reference(formulation)
    _check(mgr.fields.to_original_numpy("Stress"), ref)
    # The rotated frame matters: shear stress, and a different result in the unrotated frame.
    assert np.abs(ref[3:]).max() > 0.1 * np.abs(ref).max()
    unrotated = _rotated_reference(formulation, euler=(0.0, 0.0, 0.0))
    assert np.abs(ref - unrotated).max() > 0.1 * np.abs(ref).max()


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


def _cold_drive_raw(tmp_path, *, plastic):
    mesh = eb.write_bar(tmp_path / "bar.inp", (0, 0))
    pf = {"pf_type": "spall", "params": {**PF_PARAMS, "drive": {"eos_energy": "cold"}}}
    card = eb.card(0, alpha=ALPHA, t_sf=T_SF, pf=pf, eos=dict(GRUNEISEN))
    if plastic:
        card.update(type="JohnsonCook", Plastic=dict(JOHNSON_COOK))
    return eb.bar_config(
        mesh, tmp_path / "out", [card], eb.dirichlet("clamped", 2), t0=T_SF, damage=dict(DAMAGE)
    )


def test_cold_eos_drive_with_eigenstrain_is_refused_on_the_plastic_phase_field_route(tmp_path):
    with pytest.raises(
        (NotImplementedError, RuntimeError), match=r"not wired for the 'disp_pf' mechanical route"
    ):
        eb.build(_cold_drive_raw(tmp_path, plastic=True))


def test_eos_card_cannot_reach_the_degraded_elastic_phase_field_route(tmp_path):
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="EOS requires a Plastic model"):
        eb.build(_cold_drive_raw(tmp_path, plastic=False))
