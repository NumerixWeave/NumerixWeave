"""Corotational TL rate form with orthotropic expansion: convergence under exact rotating motions.

The route hands its return map the midpoint rate ``D_mid`` unrotated, next to the carried stress
rotated to the midpoint, and forms the eigenstrain increment in the midpoint material frame
``R_half Q_n`` (``Q_n = EigRot0``, advanced as ``R_half R_half Q_n``; see
``docs/apps/tifem/workflows/thermal-expansion.md``). Two exact motions over a fixed load path
(total rotation ``1.2`` rad about a skew axis, ``400`` K of heating, card frame Euler-rotated),
refined from 4 to 8 to 16 steps:

- true free thermal expansion under a rigid rotation,
  ``F(t) = R(t) Q0 exp(diag(alpha_i) (T(t) - T_sf)) Q0^T``: the exact stress is zero;
- the shape held while it rotates, ``F(t) = R(t)``: the exact stress is the clamped stress
  carried with the body, ``R(t) [-C : (Q0 diag(alpha_i dT) Q0^T)] R(t)^T``.

Both converge at second order in the step. At every refinement the FE stress and the carried
material rotation ``EigRot0`` are first checked against an independent NumPy implementation of
the documented update (rtol 1e-10 and atol 1e-12), then the error against the exact stress must
quarter per halving of the step. Quasi-static stagger,
temperature prescribed on every node, elastic regime of a power-law card.
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers import eigenstrain_block as eb

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

RTOL = 1e-10
ALPHAS = (1.0e-5, 2.5e-5, -4.0e-6)
EULER = (0.37, -1.1, 2.3)
T0, HEATING, TOTAL_ROTATION = 300.0, 400.0, 1.2
AXIS = np.array([0.2, 1.0, -0.4]) / np.linalg.norm([0.2, 1.0, -0.4])
SCALE = eb.E_PA * max(abs(a) for a in ALPHAS) * HEATING
REFINEMENTS = (4, 8, 16)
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


def _skew(a):
    return np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])


def _cayley(X):
    return np.linalg.solve(np.eye(3) - 0.5 * X, np.eye(3) + 0.5 * X)


def _rotation(angle):
    K = _skew(AXIS)
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * K @ K


def _orientation():
    from ticonstit.orientation import R_from_euler_xyz

    return R_from_euler_xyz(*EULER)


def _hooke(eps):
    lam = eb.E_PA * eb.NU / ((1 + eb.NU) * (1 - 2 * eb.NU))
    mu = eb.E_PA / (2 * (1 + eb.NU))
    return lam * np.trace(eps) * np.eye(3) + 2.0 * mu * eps


def _documented_update(Fs, temps, Q0):
    """Hughes-Winget, midpoint rate unrotated, eigenstrain increment in ``R_half Q_n`` (dt = 1).

    Returns the Cauchy stress and the carried material rotation at the end of the path.
    """
    sigma, Q, t_c = np.zeros((3, 3)), np.array(Q0, dtype=float), T0
    for k, T in enumerate(temps):
        F0, F1 = Fs[k], Fs[k + 1]
        L = (F1 - F0) @ np.linalg.inv(0.5 * (F0 + F1))
        D, W = 0.5 * (L + L.T), 0.5 * (L - L.T)
        R_half = _cayley(0.5 * W)
        Q_law = R_half @ Q
        d_eig = Q_law @ np.diag(np.asarray(ALPHAS) * (T - t_c)) @ Q_law.T
        sigma_mid = R_half @ sigma @ R_half.T + _hooke(D - d_eig)
        sigma = R_half @ sigma_mid @ R_half.T
        Q = R_half @ R_half @ Q
        t_c = T
    return sigma, Q


def _motion(case, n_steps, Q0):
    """Step-end deformation gradients and the exact Cauchy stress at the end of the path."""
    fractions = np.linspace(0.0, 1.0, n_steps + 1)
    if case == "free":
        Fs = [
            _rotation(TOTAL_ROTATION * s)
            @ Q0
            @ np.diag(np.exp(np.asarray(ALPHAS) * HEATING * s))
            @ Q0.T
            for s in fractions
        ]
        return Fs, np.zeros((3, 3))
    Fs = [_rotation(TOTAL_ROTATION * s) for s in fractions]
    R = _rotation(TOTAL_ROTATION)
    clamped = -_hooke(Q0 @ np.diag(np.asarray(ALPHAS) * HEATING) @ Q0.T)
    return Fs, R @ clamped @ R.T


def _run(tmp_path, Fs, n_steps):
    mesh = eb.write_bar(tmp_path / "bar.inp", (0,), node_sets=True)
    card = eb.card(
        0,
        kind="PowerLawModel",
        plastic=dict(ELASTIC_POWER_LAW),
        principal=ALPHAS,
        t_sf=T0,
        orientation=eb.rotated_orientation(*EULER),
    )
    card["Thermal"]["QT_factor"] = 0.0
    raw = eb.bar_config(
        mesh,
        tmp_path / "out",
        [card],
        eb.motion_dirichlet(1, range(n_steps + 1), Fs),
        t0=T0,
        formulation="total_lagrangian",
        steps=n_steps,
        temperature_ramp=(T0, T0 + HEATING),
    )
    fields = eb.run(raw).fields
    return fields.to_original_numpy("Stress"), fields.to_original_numpy("EigRot0")


@pytest.mark.parametrize(("case", "order"), [("free", 2), ("held", 2)])
def test_spurious_stress_converges_at_the_documented_order(tmp_path, case, order):
    Q0 = _orientation()
    errors = []
    for n_steps in REFINEMENTS:
        Fs, exact = _motion(case, n_steps, Q0)
        # Quasi-static stagger: the converged pass sees the step-end temperature.
        temps = [T0 + HEATING * (k + 1) / n_steps for k in range(n_steps)]
        sigma, Q_ref = _documented_update(Fs, temps, Q0)
        documented = eb.voigt(sigma)
        stress, Q = _run(tmp_path / str(n_steps), Fs, n_steps)
        np.testing.assert_allclose(
            stress, np.broadcast_to(documented, stress.shape), rtol=RTOL, atol=RTOL * SCALE
        )
        np.testing.assert_allclose(Q, np.broadcast_to(Q_ref, Q.shape), rtol=0, atol=1e-12)
        if case == "held":
            # The held shape carries a large stress, not a vanishing one.
            assert np.abs(documented).max() > 0.3 * SCALE
        errors.append(float(np.abs(stress - eb.voigt(exact)).max()))
    errors = np.array(errors)
    # The coarsest error is a visible fraction of the thermal stress scale, so the ratios are
    # not round-off; each halving of the step divides it by 2**order (within 20 %).
    assert errors[0] > 1e-3 * SCALE
    ratios = errors[:-1] / errors[1:]
    np.testing.assert_allclose(ratios, 2.0**order, rtol=0.2)
