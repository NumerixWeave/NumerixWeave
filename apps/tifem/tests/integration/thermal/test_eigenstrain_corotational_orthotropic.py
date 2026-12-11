"""Orthotropic thermal expansion on the corotational (Hughes-Winget) TL rate-form route.

The route carries a per-Gauss-point material rotation ``Q_n`` (``EigRot0``) like the stress,
``Q_{n+1} = R_half R_half Q_n`` from the element orientation, and expresses the eigenstrain
increment in the frame of the rate its return map receives, the midpoint rate ``D_mid``:
``R_half Q_n``. The reference is an independent NumPy implementation of that update on
the homogeneous motion each test prescribes on every node (isotropic Hooke law, elastic
regime), so the stress and ``Q_n`` are checked step by step against the derived frames:

- free expansion with a superposed finite rigid rotation (spin ``Omega`` per step, stretch
  increments along the midpoint material axes): the eigenstrain cancels ``D dt`` exactly, so
  the stress stays zero to round-off scaled by the modulus while ``Q_n`` rotates; the same
  motion with the frame held at the element orientation would leave a large stress;
- a body whose shape is held while it rotates rigidly (``D = 0``) on a two-card grouped bar
  (distinct coefficients, orientations and moduli, with an owner-swap check). The single-card
  held motion is the 4-step run of ``test_eigenstrain_corotational_convergence.py``, which
  checks its stress and ``EigRot0`` against the same update; the restart and cut-back tests
  below run it too;
- no rotation: the clamped closed form ``-C : (R diag(alpha_i dT) R^T)`` of the small-strain
  route;
- a mid-run restart (``EigRot0`` restored bit for bit) and a forced failed step rolled back and
  retried with a cut dt.

The tangent omits the displacement derivative of ``R_half`` in the rotated increment, as it
omits it for the rotated stress carry; the finite-difference mismatch is measured with and
without the orthotropic increment.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from _helpers import eigenstrain_block as eb

from tifem.Sim_managers.factories.operator_factory import GroupedMechanicalOperator

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

RTOL = 1e-10
ALPHAS = (1.0e-5, 2.5e-5, -4.0e-6)
EULER = (0.37, -1.1, 2.3)
T0, DT_STEP, N = 300.0, 100.0, 4
BETA = 0.3  # rigid rotation per step [rad]
AXIS = np.array([0.2, 1.0, -0.4]) / np.linalg.norm([0.2, 1.0, -0.4])
SCALE = eb.E_PA * max(abs(a) for a in ALPHAS) * DT_STEP * N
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


def _euler(euler):
    from ticonstit.orientation import R_from_euler_xyz

    return R_from_euler_xyz(*euler)


def _hooke(eps, young=eb.E_PA, nu=eb.NU):
    lam = young * nu / ((1 + nu) * (1 - 2 * nu))
    mu = young / (2 * (1 + nu))
    return lam * np.trace(eps) * np.eye(3) + 2.0 * mu * eps


def _reference(Fs, dts, temps, Q0, *, alphas=ALPHAS, t_sf=T0, young=eb.E_PA, nu=eb.NU, frame="law"):
    """Hughes-Winget rate form on a homogeneous motion, step by step.

    ``Fs`` the deformation gradients at the step ends (``Fs[0] = I``), ``temps[k]`` the
    temperature the mechanics of step ``k`` sees. ``frame="fixed"`` keeps the eigenstrain at
    the orientation ``Q0`` (the counterfactual without a carried rotation).
    """
    sigma = np.zeros((3, 3))
    Q = np.array(Q0, dtype=float)
    t_c = t_sf
    for k, dt in enumerate(dts):
        F0, F1 = Fs[k], Fs[k + 1]
        L = (F1 - F0) / dt @ np.linalg.inv(0.5 * (F0 + F1))
        D, W = 0.5 * (L + L.T), 0.5 * (L - L.T)
        R_half = _cayley(0.5 * W * dt)
        Q_law = R_half @ Q if frame == "law" else np.asarray(Q0)
        d_eig = Q_law @ np.diag(np.asarray(alphas) * (temps[k] - t_c)) @ Q_law.T
        sigma_mid = R_half @ sigma @ R_half.T + _hooke(D * dt - d_eig, young, nu)
        sigma = R_half @ sigma_mid @ R_half.T
        Q = R_half @ R_half @ Q
        t_c = temps[k]
    return eb.voigt(sigma), Q


def _card(mid=0, *, alphas=ALPHAS, euler=EULER, young=eb.E_PA, nu=eb.NU):
    card = eb.card(
        mid,
        kind="PowerLawModel",
        plastic=dict(ELASTIC_POWER_LAW),
        principal=alphas,
        t_sf=T0,
        young=young,
        nu=nu,
    )
    card["Thermal"]["QT_factor"] = 0.0
    card["orientation"] = {
        "palette": [
            {"input_form": "euler_xyz", "ax": 0.0, "ay": 0.0, "az": 0.0},
            dict(zip(("ax", "ay", "az"), euler, strict=True), input_form="euler_xyz"),
        ],
        "assignments": [{"orient_id": 1, "regions": [mid]}],
    }
    return card


def _free_rotating_motion(Q0, n_steps=N, beta=BETA, dT=DT_STEP, alphas=ALPHAS):
    """Rigid spin ``Omega`` plus stretch increments along the midpoint material axes.

    ``F_{n+1} = cayley(S_n + Omega) F_n`` gives ``L dt = S_n + Omega`` on the midpoint
    configuration exactly; ``S_n = (R_half Q_n) diag(alpha dT) (R_half Q_n)^T`` is the free
    thermal stretch rate there, so the rate the law receives equals the eigenstrain increment.
    """
    omega = 2.0 * np.tan(0.5 * beta) * _skew(AXIS)
    R_half = _cayley(0.5 * omega)
    Fs, Q = [np.eye(3)], np.array(Q0, dtype=float)
    for _ in range(n_steps):
        Q_mid = R_half @ Q
        S = Q_mid @ np.diag(np.asarray(alphas) * dT) @ Q_mid.T
        Fs.append(_cayley(S + omega) @ Fs[-1])
        Q = R_half @ R_half @ Q
    return Fs


def _raw(tmp_path, cards, owners, Fs, *, analysis="quasi_static", steps=N):
    nx = len(owners)
    mesh = eb.write_bar(tmp_path / "bar.inp", owners, node_sets=True)
    raw = eb.bar_config(
        mesh,
        tmp_path / "out",
        cards,
        eb.motion_dirichlet(nx, range(steps + 1), Fs),
        t0=T0,
        formulation="total_lagrangian",
        analysis=analysis,
        steps=steps,
        temperature_ramp=(T0, T0 + DT_STEP * steps),
    )
    return raw


def _assert_stress(got, ref, scale=SCALE):
    np.testing.assert_allclose(got, np.broadcast_to(ref, got.shape), rtol=RTOL, atol=RTOL * scale)


def test_free_expansion_under_rigid_rotation_stays_stress_free(tmp_path):
    Q0 = _euler(EULER)
    Fs = _free_rotating_motion(Q0)
    mgr = eb.run(_raw(tmp_path, [_card()], (0,), Fs))
    temps = [T0 + DT_STEP * (k + 1) for k in range(N)]  # quasi-static: the step-end temperature
    ref, Q_ref = _reference(Fs, [1.0] * N, temps, Q0)
    np.testing.assert_allclose(ref, 0.0, atol=1e-12 * SCALE)
    stress = mgr.fields.to_original_numpy("Stress")
    np.testing.assert_allclose(stress, 0.0, atol=1e-9 * SCALE)
    # The carried material rotation followed the spin (away from the orientation).
    Q = mgr.fields.to_original_numpy("EigRot0")
    np.testing.assert_allclose(Q, np.broadcast_to(Q_ref, Q.shape), rtol=0, atol=1e-12)
    assert np.abs(Q_ref - Q0).max() > 0.5
    # The strain is the Green-Lagrange strain of the prescribed rotated stretch.
    FN = Fs[-1]
    green = eb.voigt(0.5 * (FN.T @ FN - np.eye(3)))
    strain = mgr.fields.to_original_numpy("Strain")
    np.testing.assert_allclose(strain, np.broadcast_to(green, strain.shape), rtol=1e-9, atol=1e-13)
    # Holding the eigenstrain at the orientation instead would leave a large stress.
    fixed, _ = _reference(Fs, [1.0] * N, temps, Q0, frame="fixed")
    assert np.abs(fixed).max() > 1e-2 * SCALE


def _rigid_motion(n_steps=N, beta=BETA):
    return [_rotation(beta * k) for k in range(n_steps + 1)]


GROUPED = {
    7: {"alphas": ALPHAS, "euler": EULER, "young": 2.0e11, "nu": 0.30},
    101: {
        "alphas": (2.0e-5, 0.5e-5, 1.5e-5),
        "euler": (-0.8, 0.45, 1.2),
        "young": 7.0e10,
        "nu": 0.33,
    },
}
OWNERS = (7, 101, 7)


def test_grouped_rigid_rotation_reads_each_owner(tmp_path):
    cards = [_card(mid, **c) for mid, c in GROUPED.items()]
    Fs = _rigid_motion()
    mgr = eb.run(_raw(tmp_path, cards, OWNERS, Fs))
    assert isinstance(mgr.components.fe_operators["mechanical"], GroupedMechanicalOperator)
    temps = [T0 + DT_STEP * (k + 1) for k in range(N)]

    def owner_ref(c):
        return _reference(
            Fs,
            [1.0] * N,
            temps,
            _euler(c["euler"]),
            alphas=c["alphas"],
            young=c["young"],
            nu=c["nu"],
        )

    refs = {mid: owner_ref(c) for mid, c in GROUPED.items()}
    stress = mgr.fields.to_original_numpy("Stress")
    Q = mgr.fields.to_original_numpy("EigRot0")
    swap = {7: 101, 101: 7}
    for e, owner in enumerate(OWNERS):
        ref, Q_ref = refs[owner]
        _assert_stress(stress[e], ref)
        np.testing.assert_allclose(Q[e], np.broadcast_to(Q_ref, Q[e].shape), rtol=0, atol=1e-12)
        other = refs[swap[owner]][0]
        assert not np.allclose(
            stress[e], np.broadcast_to(other, stress[e].shape), rtol=1e-6, atol=1e-6 * SCALE
        )


def test_no_rotation_equals_the_small_strain_closed_form(tmp_path):
    """Zero spin on the prescribed-motion bar of the other tests: ``F = I`` at every step.

    Every node is held, so the body is clamped; ``R_half = I`` exactly, ``EigRot0`` stays at the
    orientation and the stress is the small-strain closed form ``-C : (R diag(alpha_i dT) R^T)``.
    """
    Q0 = _euler(EULER)
    Fs = _rigid_motion(beta=0.0)
    mgr = eb.run(_raw(tmp_path, [_card()], (0,), Fs))
    eps_star = Q0 @ np.diag(np.asarray(ALPHAS) * N * DT_STEP) @ Q0.T
    closed = -eb.isotropic_c6() @ eb.voigt(eps_star)
    temps = [T0 + DT_STEP * (k + 1) for k in range(N)]
    ref, Q_ref = _reference(Fs, [1.0] * N, temps, Q0)
    np.testing.assert_allclose(ref, closed, rtol=1e-12, atol=1e-12 * SCALE)
    np.testing.assert_allclose(Q_ref, Q0, rtol=0, atol=1e-14)
    _assert_stress(mgr.fields.to_original_numpy("Stress"), closed)
    Q = mgr.fields.to_original_numpy("EigRot0")
    np.testing.assert_allclose(Q, np.broadcast_to(Q0, Q.shape), rtol=0, atol=1e-14)


def test_restart_restores_the_material_rotation(tmp_path):
    Q0 = _euler(EULER)
    Fs = _rigid_motion()
    directory = tmp_path / "ckpt"
    full = _raw(tmp_path / "full", [_card()], (0,), Fs)
    full["restart"] = {"checkpoint_frequency": 2, "checkpoint_directory": str(directory)}
    full_mgr = eb.run(full)
    reference = {n: full_mgr.fields.to_original_numpy(n) for n in ("Stress", "EigRot0")}
    with np.load(directory / "step_00000002" / "fields.npz") as data:
        saved = data["EigRot0"].copy()
    # The run loop counts steps from 0: checkpoint 2 holds the state after three steps.
    _, Q2 = _reference(Fs[:4], [1.0] * 3, [T0 + DT_STEP * (k + 1) for k in range(3)], Q0)
    np.testing.assert_allclose(saved, np.broadcast_to(Q2, saved.shape), rtol=0, atol=1e-12)

    resumed = _raw(tmp_path / "resumed", [_card()], (0,), Fs)
    resumed["restart"] = {"restart_from": str(directory), "restart_step": 2}
    mgr = eb.build(resumed)
    mgr.strategy.initialize()
    assert mgr.strategy._checkpoint_load()[0] == 2
    np.testing.assert_array_equal(eb.mech_sim(mgr).EigRot0.to_numpy(), saved)

    resumed_run = eb.run(resumed)
    for name in ("Stress", "EigRot0"):
        np.testing.assert_allclose(
            resumed_run.fields.to_original_numpy(name),
            reference[name],
            rtol=RTOL,
            atol=RTOL * (SCALE if name == "Stress" else 1.0),
        )


def test_failed_step_rollback_restores_the_material_rotation(tmp_path, monkeypatch):
    """Implicit dynamics, step 3 forced to fail after its solve ran, retried as two half steps.

    The mechanics of each (sub)step sees the temperature at its start; the prescribed motion is
    linear in time between the table points, so the half step lands on ``(F_2 + F_3) / 2``.
    """
    from tifem.Sim_managers.strategies.sub_solvers.mechanical import MechanicalSubSolver

    Q0 = _euler(EULER)
    Fs = _rigid_motion()
    mgr = eb.build(_raw(tmp_path, [_card()], (0,), Fs, analysis="implicit_dynamic"))
    strategy = mgr.strategy
    calls = []
    real_step = MechanicalSubSolver.step

    def step(self, t, dt):
        index = strategy._step_count
        first = not any(c == index for c, _ in calls)
        calls.append((index, dt))
        result = real_step(self, t, dt)
        return dataclasses.replace(result, converged=False) if index == 3 and first else result

    monkeypatch.setattr(MechanicalSubSolver, "step", step)
    try:
        mgr.run()
    finally:
        monkeypatch.undo()
    assert [dt for s, dt in calls if s == 3] == pytest.approx([1.0, 0.5, 0.5])
    times = [0.0, 1.0, 2.0, 2.5, 3.0, 4.0]
    grid = [Fs[0], Fs[1], Fs[2], 0.5 * (Fs[2] + Fs[3]), Fs[3], Fs[4]]
    temps = [T0 + DT_STEP * t for t in times[:-1]]  # the start of each (sub)step
    ref, Q_ref = _reference(grid, np.diff(times), temps, Q0)
    _assert_stress(mgr.fields.to_original_numpy("Stress"), ref)
    Q = mgr.fields.to_original_numpy("EigRot0")
    np.testing.assert_allclose(Q, np.broadcast_to(Q_ref, Q.shape), rtol=0, atol=1e-12)


def test_tangent_mismatch_with_and_without_the_orthotropic_increment(tmp_path):
    """Central difference of the force against the assembled tangent, under a finite spin.

    The route's tangent is not the exact derivative of its force (the rotated stress carry and
    rate omit the derivative of ``R_half``); the orthotropic increment omits it too. Measured:
    the mismatch with the increment active, with it removed (committed temperature equal to the
    current one) and with an isotropic card at the same state.
    """
    import taichi as ti

    results = {}
    for label, alphas in (("orthotropic", ALPHAS), ("isotropic", (1.2e-5,) * 3)):
        mesh = eb.write_bar(tmp_path / label / "bar.inp", (0, 0))
        card = _card(alphas=alphas)
        if label == "isotropic":
            card["Thermal"].pop("thermal_expansion_principal")
            card["Thermal"]["thermal_expansion"] = alphas[0]
        raw = eb.bar_config(
            mesh,
            tmp_path / label / "out",
            [card],
            eb.dirichlet("free", 2),
            t0=T0,
            formulation="total_lagrangian",
        )
        mgr = eb.build(raw)
        op = mgr.components.fe_operators["mechanical"]
        integ, sim = op.integrator, op.sim
        assert integ._eig_on and integ._eig_rotating is (label == "orthotropic")
        sim.dt = 1.0
        n = sim.Displacement.shape[0]
        rng = np.random.default_rng(11)
        X = eb.bar_nodes(2)
        # A finite spin increment (0.2 rad) plus a small random deformation.
        u0 = X @ (_rotation(0.2) - np.eye(3)).T + rng.normal(scale=2e-4, size=(n, 3))
        v = rng.normal(size=(n, 3))
        sim.Temperature.from_numpy(rng.uniform(380.0, 420.0, size=n))
        sim.EigTemp0.fill(T0)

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

        with_inc = mismatch()
        f_inc = force(u0)
        sim.EigTemp0.copy_from(sim.EigTemp)  # zero increment
        without_inc = mismatch()
        assert np.abs(force(u0) - f_inc).max() > 1e-3 * np.abs(f_inc).max()
        results[label] = (with_inc, without_inc)
    print(f"tangent FD mismatch (with increment, without): {results}")
    ortho_with, ortho_without = results["orthotropic"]
    iso_with, iso_without = results["isotropic"]
    # Under this spin the route's own omission (the R_half derivative of the stress carry)
    # dominates: 4.4e-3 relative with or without an eigenstrain. Omitting the R_half
    # derivative of the orthotropic increment adds 6.4e-5 to it; the frame-free isotropic
    # increment adds 1.9e-6.
    assert ortho_without < 1e-2
    assert abs(ortho_with - ortho_without) < 1e-4
    assert abs(iso_with - iso_without) < abs(ortho_with - ortho_without)
