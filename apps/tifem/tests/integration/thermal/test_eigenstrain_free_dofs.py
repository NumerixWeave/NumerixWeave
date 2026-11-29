"""Thermal eigenstrain with free degrees of freedom: the global solve and its tangent take part.

The other corotational orthotropic checks prescribe every node. Here the lateral displacements
are unknowns while the bar is held axially, so the Newton solve of the eigenstrain-corrected
residual has to find them. HEX8 bar (f64, CPU), elastic regime of a power-law card (yield stress
far above the thermal stress), temperature prescribed on every node.

Orthotropic expansion on the corotational TL rate form, quasi-static stagger, card frame rotated
about the bar axis. Both end faces hold ``u_x = 0``; one node pins ``u_y, u_z`` and a second one
``u_z`` (rigid motions only), so the lateral stretches and the transverse shear are free. The exact
solution is homogeneous with ``F = [[1, 0, 0], [0, b, c], [0, 0, f]]`` and a uniaxial Cauchy stress
``sigma_xx = -E alpha_1 dT``; the reference solves ``sigma_yy = sigma_zz = sigma_yz = 0`` for
``(b, c, f)`` step by step with an independent NumPy Hughes-Winget update: the midpoint rate enters
the law unrotated, the eigenstrain increment is formed in the midpoint material frame
``R_half Q_n``, and the material frame is carried as ``Q_{n+1} = R_half R_half Q_n``. ``c != 0``
makes the body rotate, so a frame held at the element orientation gives a measurably different
lateral deformation (checked); the strain and ``EigRot0`` are the frame-sensitive assertions.
The spin is about the bar axis and the stress stays uniaxial along it, so rotating the rate
and the eigenstrain frame together by one more ``R_half`` gives the same solution: this case
does not tell the midpoint pair from that one (``test_eigenstrain_corotational_convergence.py``
and ``test_eigenstrain_corotational_orthotropic.py`` do).

Rate form under implicit dynamics (average acceleration), small strain and corotational TL, with
an initial eigenstrain: ``T0 = 300 K`` against a stress-free ``280 K``, so the body starts at rest
with the eigenstress ``-3 K alpha (T0 - T_sf)`` at ``t = 0`` and the start acceleration
``a_0 = M^-1 (f_ext - f_int(u_0))`` carries it. The bar is held axially (symmetry planes and
``u_x = 0`` on the far end) and laterally free, or clamped everywhere. Uniform stress on unit HEX8
cells with the lumped mass ``rho / 8`` per element node keeps the free response homogeneous,
``u_y = e_y y``, ``u_z = e_z z``, and every lateral face node obeys
``e_y'' = -(2 / rho) P_yy`` (``P_yy = sigma_yy`` on small strain, ``lambda_z sigma_yy`` on TL), so
the reference integrates that two-DOF system with the same Newmark rule, the same lagged
temperature (step ``n + 1`` sees ``T(t_n)``) and the same rate-form stress update. It is exact for
the discrete scheme. The response is an undamped vibration, so the time history is compared, not a
static value. With ``dt = 1 s`` the vibration is not resolved (``omega dt ~ 1e4``) and ``a_0`` is
about ``3e4 m/s^2``, so the Newmark predictor lies kilometres from the solution: Newton has to start
from the last accepted displacement there. A second run resolves the vibration (``omega dt = 0.5``).
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers import eigenstrain_block as eb

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

RTOL = 1e-10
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


def _plastic_card(**kw):
    card = eb.card(0, kind="PowerLawModel", plastic=dict(ELASTIC_POWER_LAW), **kw)
    card["Thermal"]["QT_factor"] = 0.0
    return card


# Corotational orthotropic, quasi-static stagger: T 300 -> 400 K over four steps.
ALPHAS = (1.0e-5, 2.5e-5, -4.0e-6)
PHI = 0.6  # card frame rotation about the bar axis [rad]
T0, T_END, N = 300.0, 400.0, 4
TEMPS = [T0 + (T_END - T0) * (k + 1) / N for k in range(N)]


def _skew(a):
    return np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])


def _cayley(X):
    return np.linalg.solve(np.eye(3) - 0.5 * X, np.eye(3) + 0.5 * X)


def _hooke(eps, young=eb.E_PA, nu=eb.NU):
    lam = young * nu / ((1 + nu) * (1 - 2 * nu))
    mu = young / (2 * (1 + nu))
    return lam * np.trace(eps) * np.eye(3) + 2.0 * mu * eps


def _x_rotation(phi):
    c, s = np.cos(phi), np.sin(phi)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _hw_step(sigma, Q, Q0, F0, F1, T, t_c, frame):
    """One Hughes-Winget step (dt = 1) on the homogeneous motion ``F0 -> F1``.

    ``frame="law"`` forms the eigenstrain increment in the midpoint material frame
    ``R_half Q_n``; ``frame="fixed"`` keeps it at the element orientation ``Q0``.
    """
    L = (F1 - F0) @ np.linalg.inv(0.5 * (F0 + F1))
    D, W = 0.5 * (L + L.T), 0.5 * (L - L.T)
    R_half = _cayley(0.5 * W)
    Q_law = R_half @ Q if frame == "law" else Q0
    d_eig = Q_law @ np.diag(np.asarray(ALPHAS) * (T - t_c)) @ Q_law.T
    sigma_mid = R_half @ sigma @ R_half.T + _hooke(D - d_eig)
    return R_half @ sigma_mid @ R_half.T, R_half @ R_half @ Q


def _deformation(z):
    b, c, f = z
    return np.array([[1.0, 0.0, 0.0], [0.0, b, c], [0.0, 0.0, f]])


def _orthotropic_reference(phi, frame="law"):
    """Step-by-step homogeneous equilibrium ``sigma_yy = sigma_zz = sigma_yz = 0``.

    Newton on ``(b, c, f)`` with a central-difference Jacobian; the stress is affine in the
    lateral increments to first order, so a few iterations reach round-off.
    """
    Q0 = _x_rotation(phi)
    sigma, Q, F, t_c = np.zeros((3, 3)), Q0.copy(), np.eye(3), T0
    z = np.array([1.0, 0.0, 1.0])
    for T in TEMPS:

        def residual(zz, sigma=sigma, Q=Q, F=F, T=T, t_c=t_c):
            s, _ = _hw_step(sigma, Q, Q0, F, _deformation(zz), T, t_c, frame)
            return np.array([s[1, 1], s[2, 2], s[1, 2]])

        for _ in range(30):
            r = residual(z)
            J = np.empty((3, 3))
            for j in range(3):
                h = np.zeros(3)
                h[j] = 1.0e-7
                J[:, j] = (residual(z + h) - residual(z - h)) / 2.0e-7
            dz = np.linalg.solve(J, -r)
            z = z + dz
            if np.abs(dz).max() < 1.0e-15:
                break
        F_new = _deformation(z)
        sigma, Q = _hw_step(sigma, Q, Q0, F, F_new, T, t_c, frame)
        # Round-off floor: about 1e-16 of the stiffness times the lateral stretch.
        assert np.abs([sigma[1, 1], sigma[2, 2], sigma[1, 2]]).max() < 1e-3
        F, t_c = F_new, T
    green = 0.5 * (F.T @ F - np.eye(3))
    return eb.voigt(sigma), eb.voigt(green), Q


def _orthotropic_bcs(nx):
    """``u_x = 0`` on both end faces; node 0 pins ``u_y, u_z``, node 2 (0, 1, 0) pins ``u_z``."""
    return [
        {"field": "displacement", "region": "x0", "components": ["x"], "value": 0.0},
        {"field": "displacement", "region": "x1", "components": ["x"], "value": 0.0},
        {"field": "displacement", "region": "n0", "components": ["y", "z"], "value": 0.0},
        {"field": "displacement", "region": "n2", "components": ["z"], "value": 0.0},
    ]


def test_corotational_orthotropic_with_free_lateral_dofs(tmp_path):
    nx = 2
    mesh = eb.write_bar(tmp_path / "bar.inp", (0,) * nx, node_sets=True)
    card = _plastic_card(principal=ALPHAS, t_sf=T0, orientation=eb.rotated_orientation(PHI, 0, 0))
    raw = eb.bar_config(
        mesh,
        tmp_path / "out",
        [card],
        _orthotropic_bcs(nx),
        t0=T0,
        formulation="total_lagrangian",
        steps=N,
        temperature_ramp=(T0, T_END),
    )
    mgr = eb.run(raw)
    stress_ref, green_ref, Q_ref = _orthotropic_reference(PHI)
    scale = np.abs(stress_ref).max()
    assert scale > 1e7
    stress = mgr.fields.to_original_numpy("Stress")
    np.testing.assert_allclose(
        stress, np.broadcast_to(stress_ref, stress.shape), rtol=RTOL, atol=RTOL * scale
    )
    strain = mgr.fields.to_original_numpy("Strain")
    np.testing.assert_allclose(
        strain, np.broadcast_to(green_ref, strain.shape), rtol=1e-9, atol=1e-9 * green_ref.max()
    )
    eig_rot = mgr.fields.to_original_numpy("EigRot0")
    np.testing.assert_allclose(eig_rot, np.broadcast_to(Q_ref, eig_rot.shape), rtol=0.0, atol=1e-12)
    # The transverse shear is free and nonzero, so the body rotates and the frame matters.
    assert abs(green_ref[5]) > 1e-4
    # The stress stays uniaxial (sigma_xx = -E alpha_1 dT whatever the frame); the frame shows in
    # the free lateral deformation, about 1e-3 of it here, far above the strain tolerance.
    _s, fixed, _q = _orthotropic_reference(PHI, frame="fixed")
    assert np.abs(green_ref - fixed).max() > 1e3 * 1e-9 * np.abs(green_ref).max()
    np.testing.assert_allclose(stress_ref[0], -eb.E_PA * ALPHAS[0] * (T_END - T0), rtol=1e-12)
    _s, unrotated, _q = _orthotropic_reference(0.0)
    assert np.abs(green_ref - unrotated).max() > 1e-4


# Implicit dynamics with an initial eigenstrain: T 300 -> 450 K, stress-free at 280 K.
T_SF_DYN, T_START, T_STOP = 280.0, 300.0, 450.0
ALPHA = 1.2e-5
LAME = eb.E_PA * eb.NU / ((1 + eb.NU) * (1 - 2 * eb.NU))
SHEAR = eb.E_PA / (2 * (1 + eb.NU))
BETA = 0.25


def _dynamic_reference(formulation, dt, steps, rho=eb.RHO):
    """Lateral strains and Cauchy stresses after each step of the homogeneous two-DOF system.

    ``e = (e_y, e_z)`` with ``u = e * X`` on the lateral axes; ``theta_{n+1} = alpha (T(t_n) -
    T_sf)`` (start ``alpha (T0 - T_sf)``). The rate form adds ``C (d - d theta I)`` to the stress,
    ``d = e_{n+1} - e_n`` on small strain and ``2 (l_{n+1} - l_n) / (l_{n+1} + l_n)``
    (``l = 1 + e``) on the corotational route; the axial stretch stays 1.
    """
    t_end = dt * steps
    C = eb.isotropic_c6()[:3, :3]

    def temperature(t):
        return T_START + (T_STOP - T_START) * t / t_end

    def stress_after(sig, e_old, e_new, d_theta):
        if formulation == "small_strain":
            d = np.array([0.0, *(e_new - e_old)])
        else:
            l0, l1 = 1.0 + e_old, 1.0 + e_new
            d = np.array([0.0, *(2.0 * (l1 - l0) / (l1 + l0))])
        return sig + C @ (d - d_theta)

    def accel(sig, e):
        lat = sig[1:]
        if formulation == "total_lagrangian":
            lat = lat * (1.0 + e[::-1])
        return -(2.0 / rho) * lat

    theta_c = 0.0  # EigTemp0 starts at the stress-free temperature
    sig = np.zeros(3)
    e = np.zeros(2)
    v = np.zeros(2)
    theta = ALPHA * (temperature(0.0) - T_SF_DYN)
    a = accel(stress_after(sig, e, e, theta - theta_c), e)
    history = []
    for n in range(steps):
        theta = ALPHA * (temperature(n * dt) - T_SF_DYN)
        e_pred = e + dt * v + (0.5 - BETA) * dt * dt * a

        def residual(z, sig=sig, e=e, e_pred=e_pred, d_theta=theta - theta_c):
            return (z - e_pred) / (BETA * dt * dt) - accel(stress_after(sig, e, z, d_theta), z)

        z = e.copy()
        for _ in range(50):
            r = residual(z)
            J = np.empty((2, 2))
            h = 1.0e-9
            for j in range(2):
                dz = np.zeros(2)
                dz[j] = h
                J[:, j] = (residual(z + dz) - residual(z - dz)) / (2.0 * h)
            step = np.linalg.solve(J, -r)
            z = z + step
            if np.abs(step).max() <= 1.0e-17:
                break
        a_new = (z - e_pred) / (BETA * dt * dt)
        v = v + 0.5 * dt * (a + a_new)
        sig = stress_after(sig, e, z, theta - theta_c)
        e, a, theta_c = z, a_new, theta
        history.append((e.copy(), sig.copy()))
    return history


def _record_steps(monkeypatch):
    """Record ``(Displacement, Stress)`` after every converged mechanical step, keyed by time."""
    from tifem.Sim_managers.strategies.sub_solvers.mechanical import MechanicalSubSolver

    record = {}
    original = MechanicalSubSolver.step

    def step(self, t, dt):
        result = original(self, t, dt)
        if result.converged:
            sim = self._sim
            record[round(t / dt) if dt > 0 else t] = (
                sim.Displacement.to_numpy().copy(),
                sim.Stress.to_numpy().copy(),
                sim.position.to_numpy().copy(),
            )
        return result

    monkeypatch.setattr(MechanicalSubSolver, "step", step)
    return record


def _dynamic_bar(tmp_path, formulation, case, dt, steps, card=None):
    mesh = eb.write_bar(tmp_path / "bar.inp", (0, 0))
    card = _plastic_card(t_sf=T_SF_DYN) if card is None else card
    raw = eb.bar_config(
        mesh,
        tmp_path / "out",
        [card],
        eb.dirichlet(case, 2, end=0.0),
        t0=T_START,
        formulation=formulation,
        analysis="implicit_dynamic",
        steps=steps,
        temperature_ramp=(T_START, T_STOP),
    )
    raw["solver"]["time"].update(total=dt * steps, dt=dt)
    ramp = raw["boundary_conditions"]["dirichlet"][-1]["value"]
    ramp["t_end"] = dt * steps
    return raw


@pytest.mark.parametrize(
    ("formulation", "dt", "steps"),
    [("small_strain", 1.0, 3), ("total_lagrangian", 1.0, 3), ("small_strain", 5.0e-5, 6)],
    ids=["small_strain-unresolved", "total_lagrangian-unresolved", "small_strain-resolved"],
)
def test_implicit_dynamic_initial_eigenstrain_laterally_free(
    tmp_path, monkeypatch, formulation, dt, steps
):
    record = _record_steps(monkeypatch)
    raw = _dynamic_bar(tmp_path, formulation, "pulled", dt, steps)
    eb.run(raw)
    reference = _dynamic_reference(formulation, dt, steps)
    assert sorted(record) == list(range(1, steps + 1))
    e_scale = max(np.abs(e).max() for e, _ in reference)
    s_scale = max(np.abs(s).max() for _, s in reference)
    for n, (e_ref, s_ref) in enumerate(reference, start=1):
        u, stress, X = record[n]
        expected_u = np.zeros_like(u)
        expected_u[:, 1:] = X[:, 1:] * e_ref
        np.testing.assert_allclose(u, expected_u, rtol=0.0, atol=RTOL * e_scale, err_msg=f"{n}")
        expected = np.array([*s_ref, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(
            stress,
            np.broadcast_to(expected, stress.shape),
            rtol=0.0,
            atol=RTOL * s_scale,
            err_msg=f"step {n}",
        )
    # An undamped vibration, not a quasi-static response: the static lateral strain of the
    # last temperature seen is missed by far more than the tolerance.
    theta = ALPHA * (T_START + (T_STOP - T_START) * (steps - 1) / steps - T_SF_DYN)
    static = 3.0 * eb.BULK * theta / (2.0 * (LAME + SHEAR))
    assert np.abs(reference[-1][0] - static).max() > 1e-3 * abs(static)


@pytest.mark.parametrize("formulation", ["small_strain", "total_lagrangian"])
def test_implicit_dynamic_initial_eigenstrain_clamped(tmp_path, monkeypatch, formulation):
    """No free DOF: each step carries the eigenstress of the temperature it sees."""
    steps = 3
    record = _record_steps(monkeypatch)
    eb.run(_dynamic_bar(tmp_path, formulation, "clamped", 1.0, steps))
    assert sorted(record) == list(range(1, steps + 1))
    for n in range(1, steps + 1):
        u, stress, _X = record[n]
        assert not np.any(u)
        theta = ALPHA * (T_START + (T_STOP - T_START) * (n - 1) / steps - T_SF_DYN)
        expected = np.array([-3.0 * eb.BULK * theta] * 3 + [0.0] * 3)
        scale = 3.0 * eb.BULK * ALPHA * (T_STOP - T_SF_DYN)
        np.testing.assert_allclose(
            stress, np.broadcast_to(expected, stress.shape), rtol=0.0, atol=RTOL * scale
        )


def test_implicit_dynamic_initial_eigenstrain_elastic_route_light_body(tmp_path, monkeypatch):
    """Elastic total form (linear residual), ``rho = 1e-3``: ``a_0 = 2.4e11 m/s^2``.

    The Newmark predictor then sits ``dt^2 a_0 / 4 = 6e10 m`` from a solution of ``6.2e-4 m``.
    One linear step from there met the relative tolerance with the displacement quantised at
    the float spacing of ``6e10`` (``7.6e-6 m``), about 4 % off; Newton now starts from the last
    accepted displacement and lands on the discrete solution.
    """
    rho, steps = 1.0e-3, 3
    card = eb.card(0, t_sf=T_SF_DYN)
    card["Elastic"]["rho"] = rho
    record = _record_steps(monkeypatch)
    eb.run(_dynamic_bar(tmp_path, "small_strain", "pulled", 1.0, steps, card=card))
    reference = _dynamic_reference("small_strain", 1.0, steps, rho=rho)
    assert sorted(record) == list(range(1, steps + 1))
    e_scale = max(np.abs(e).max() for e, _ in reference)
    for n, (e_ref, _s_ref) in enumerate(reference, start=1):
        u, _stress, X = record[n]
        expected_u = np.zeros_like(u)
        expected_u[:, 1:] = X[:, 1:] * e_ref
        np.testing.assert_allclose(u, expected_u, rtol=0.0, atol=RTOL * e_scale, err_msg=f"{n}")
