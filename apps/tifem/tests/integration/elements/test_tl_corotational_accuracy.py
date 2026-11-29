"""Order of accuracy of the corotational (Hughes-Winget) TL rate-form stress update.

One HEX8 whose nodes all follow a homogeneous motion ``u = (F(t) - I) X``; the plastic
integrator's TL residual pass (``Calc_Inner_Force``) is driven step by step with the archived
state committed after each step, so every Gauss point sees the same kinematics as a material
point. The references are independent of the route's algebra:

- simple shear, ``F = I + gamma t e1 x e2``, elastic range: the exact Jaumann hypoelastic
  solution ``sigma_12 = G sin(gamma)``, ``sigma_11 = -sigma_22 = G (1 - cos(gamma))``;
- simultaneous rotation and stretch, ``F = R(theta t) exp(diag(a, -a/2, -a/2) t)``: the rate on
  the rotating frame is constant and coaxial, so the hypoelastic stress is ``R C : ln U R^T``;
- the same path past yield (J2 with hardening, rate-insensitive): second-order
  self-convergence of the stress.

Each case runs at three step counts and asserts an observed order of at least 1.8 and the error
level. A route that rotates the midpoint rate by ``R_half`` once more is first order on all
three paths. A last test compares the assembled tangent with a central difference of the
element force under a rotating, stretching increment.
"""

from __future__ import annotations

import numpy as np
import pytest
from _helpers import eigenstrain_block as eb

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

G = eb.E_PA / (2.0 * (1.0 + eb.NU))
STEPS = (20, 40, 80)
MIN_ORDER = 1.8
T_INIT = 300.0
# Flow stress far above any stress reached: the card stays in the elastic range.
ELASTIC_CARD = {
    "sigma0": 1.0e15,
    "eps0": 1.0e-3,
    "n": 0.3,
    "edot0": 1.0,
    "m": 0.0,
    "k": 0.0,
    "T_ref": 293.0,
    "T_melt": 1793.0,
}
PLASTIC_CARD = {**ELASTIC_CARD, "sigma0": 4.0e8, "eps0": 2.0e-3, "n": 0.2}
THETA, STRETCH = 1.0, 0.2  # rotation [rad] and log strain along e1 over the path
AXIS = np.array([0.3, -0.5, 1.0]) / np.linalg.norm([0.3, -0.5, 1.0])


def _rotation(angle, axis=AXIS):
    K = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * K @ K


def _log_strain(a):
    return np.diag([a, -0.5 * a, -0.5 * a])


def _simple_shear(t, gamma=1.0):
    F = np.eye(3)
    F[0, 1] = gamma * t
    return F


def _rotating_stretch(t, theta=THETA, a=STRETCH):
    return _rotation(theta * t) @ np.diag(np.exp(np.diag(_log_strain(a)) * t))


def _hooke(eps):
    lam = eb.E_PA * eb.NU / ((1 + eb.NU) * (1 - 2 * eb.NU))
    return lam * np.trace(eps) * np.eye(3) + 2.0 * G * eps


def _build(tmp_path, plastic):
    card = eb.card(0, kind="PowerLawModel", plastic=dict(plastic), t_sf=None)
    card["Thermal"]["QT_factor"] = 0.0
    raw = eb.bar_config(
        eb.write_bar(tmp_path / "hex.inp", (0,)),
        tmp_path / "out",
        [card],
        eb.dirichlet("clamped", 1),
        eigenstrains=(),
        t0=T_INIT,
        formulation="total_lagrangian",
    )
    mgr = eb.build(raw)
    op = mgr.components.fe_operators["mechanical"]
    return op.integrator, op.sim


_ARCHIVE = (("Stress0", "Stress"), ("PEEQ0", "PEEQ"), ("EPrate0", "EPrate"))


def _drive(integ, sim, motion, n_steps, total=1.0):
    """Integrate ``motion(t)`` over ``[0, total]`` in ``n_steps`` steps; return the GP stresses."""
    X = eb.bar_nodes(1)
    dt = total / n_steps
    for archive, live in _ARCHIVE:
        getattr(sim, archive).fill(0.0)
        getattr(sim, live).fill(0.0)
    sim.El_Temp0.fill(T_INIT)
    sim.El_Temp.fill(T_INIT)
    sim.dt = dt
    u_prev = np.zeros_like(X)
    for k in range(n_steps):
        u_next = X @ (motion((k + 1) * dt) - np.eye(3)).T
        sim.Displacement0.from_numpy(u_prev)
        sim.Displacement.from_numpy(u_next)
        sim.Force.fill(0.0)
        integ.Calc_Inner_Force()
        for archive, live in (*_ARCHIVE, ("El_Temp0", "El_Temp")):
            getattr(sim, archive).copy_from(getattr(sim, live))
        u_prev = u_next
    stress = sim.Stress.to_numpy()[0]
    # Homogeneous motion: every Gauss point carries the same state.
    np.testing.assert_allclose(
        stress, np.broadcast_to(stress[0], stress.shape), rtol=0, atol=1e-9 * np.abs(stress).max()
    )
    return eb.sym(stress[0]), float(sim.PEEQ.to_numpy()[0].max())


def _orders(errors):
    return [float(np.log2(errors[i] / errors[i + 1])) for i in range(len(errors) - 1)]


def test_simple_shear_converges_at_second_order_to_jaumann(tmp_path):
    integ, sim = _build(tmp_path, ELASTIC_CARD)
    gamma = 1.0
    exact = np.zeros((3, 3))
    exact[0, 1] = exact[1, 0] = G * np.sin(gamma)
    exact[0, 0], exact[1, 1] = G * (1.0 - np.cos(gamma)), -G * (1.0 - np.cos(gamma))
    errors = []
    for n in STEPS:
        sigma, peeq = _drive(integ, sim, _simple_shear, n)
        assert peeq == 0.0
        errors.append(np.linalg.norm(sigma - exact) / G)
    orders = _orders(errors)
    print(f"simple shear: errors {errors}, orders {orders}")
    assert min(orders) >= MIN_ORDER
    # Material-point Hughes-Winget with the midpoint rate: 8.9e-6 at 80 steps.
    assert errors[-1] < 1.5e-5


def test_rotating_stretch_converges_at_second_order_to_the_closed_form(tmp_path):
    integ, sim = _build(tmp_path, ELASTIC_CARD)
    R = _rotation(THETA)
    exact = R @ _hooke(_log_strain(STRETCH)) @ R.T
    errors = []
    for n in STEPS:
        sigma, peeq = _drive(integ, sim, _rotating_stretch, n)
        assert peeq == 0.0
        errors.append(np.linalg.norm(sigma - exact) / np.linalg.norm(exact))
    orders = _orders(errors)
    print(f"rotating stretch: errors {errors}, orders {orders}")
    assert min(orders) >= MIN_ORDER
    # Measured 4.1e-5 at 80 steps.
    assert errors[-1] < 6.0e-5


def test_plastic_rotating_stretch_self_converges_at_second_order(tmp_path):
    """J2 past yield on the rotating stretch: ``|sigma_N - sigma_2N|`` falls by four per halving."""
    integ, sim = _build(tmp_path, PLASTIC_CARD)
    a = 0.05
    runs = []
    for n in (10, 20, 40, 80):
        sigma, peeq = _drive(integ, sim, lambda t: _rotating_stretch(t, a=a), n)
        runs.append(sigma)
    assert peeq > 0.5 * a  # well past yield
    scale = np.linalg.norm(runs[-1])
    differences = [np.linalg.norm(runs[i] - runs[i + 1]) / scale for i in range(len(runs) - 1)]
    orders = _orders(differences)
    print(f"plastic rotating stretch: peeq {peeq}, differences {differences}, orders {orders}")
    assert min(orders) >= MIN_ORDER
    # Measured 1.1e-3 between 40 and 80 steps.
    assert differences[-1] < 1.5e-3


def test_tangent_mismatch_under_a_rotating_stretch_increment(tmp_path):
    """Assembled tangent against a central difference of the element force.

    The route's tangent omits the displacement derivative of ``R_half``, so it is not the exact
    derivative of its force under a finite spin. Measured (relative, max norm) on a 0.1 rad spin
    plus a 1 % stretch from a stressed state: 3.9e-3 with the midpoint rate passed unrotated,
    4.5e-2 when the rate was rotated by ``R_half`` once more.
    """
    import taichi as ti

    integ, sim = _build(tmp_path, ELASTIC_CARD)
    X = eb.bar_nodes(1)
    rng = np.random.default_rng(7)
    F0 = _rotation(0.3) @ np.diag([1.02, 0.99, 1.0])
    F1 = _rotation(0.1, np.array([0.2, 1.0, -0.4]) / np.linalg.norm([0.2, 1.0, -0.4])) @ (
        np.diag([1.01, 0.995, 1.003]) @ F0
    )
    sigma0 = _hooke(
        np.diag([1e-3, -5e-4, 2e-4]) + 1e-4 * np.array([[0, 3, 0], [3, 0, 1], [0, 1, 0]])
    )
    sim.dt = 1.0
    sim.Displacement0.from_numpy(X @ (F0 - np.eye(3)).T)
    sim.Stress0.from_numpy(np.broadcast_to(eb.voigt(sigma0), (*sim.Stress0.shape, 6)).copy())
    sim.PEEQ0.fill(0.0)
    sim.El_Temp0.fill(T_INIT)
    u1 = X @ (F1 - np.eye(3)).T
    v = rng.normal(size=u1.shape)
    n = u1.shape[0]

    def force(u):
        sim.Displacement.from_numpy(u)
        sim.Force.fill(0.0)
        integ.Calc_Inner_Force()
        return sim.Force.to_numpy()

    h = 1e-7
    fd = (force(u1 + h * v) - force(u1 - h * v)) / (2 * h)
    force(u1)
    integ.Calc_Element_Stiffness()
    x = ti.Vector.field(3, ti.f64, shape=n)
    y = ti.Vector.field(3, ti.f64, shape=n)
    x.from_numpy(v)
    integ.Mat_Vec_Ku(x, y)
    mismatch = np.abs(y.to_numpy() - fd).max() / np.abs(fd).max()
    print(f"tangent FD mismatch under a rotating stretch increment: {mismatch:.3e}")
    assert mismatch < 1e-2
