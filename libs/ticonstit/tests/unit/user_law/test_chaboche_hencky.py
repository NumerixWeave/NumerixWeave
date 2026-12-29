"""Chaboche on the large-strain Hencky route: material point against independent references.

The reference in ``_helpers/hencky_chaboche_reference.py`` is a numpy code written apart
from the production route (scipy polar decomposition, eigh logarithm and exponential, a
full-system backward-Euler return map). Continuum values are checked under step
refinement. The runtime has Taichi's CFG optimizer off, as on the Hencky route of tifem.
"""

import dataclasses
import math

import numpy as np
import pytest
import taichi as ti
from _helpers import chaboche_reference as cref
from _helpers import hencky_chaboche_reference as ref
from _helpers.taichi_runtime import init_cpu_f64_cfg_off
from _helpers.user_radius import KneeRadius, RadiusSpec

from ticonstit import _nw_engine
from ticonstit.registry import get_law
from ticonstit.user_law import (
    CHABOCHE_CAPABILITIES,
    STATUS_CONVERGED,
    STATUS_DOMAIN_ERROR,
    STATUS_NONFINITE,
    Capabilities,
    UserLawError,
)
from ticonstit.user_law import driver as driver_module
from ticonstit.user_law.driver import (
    HenckyPoints,
    MaterialPointFailure,
    run_deformation_path,
    run_mixed_deformation_path,
    run_strain_path,
    run_uniaxial_stress_hencky,
)
from ticonstit.user_law.hencky import HENCKY, HenckyJ2Kinematic, require_hencky
from ticonstit.user_law.packages import residual_capabilities

CARD = cref.REFERENCE_CARD
PRAGER = cref.Card(200.0e9, 0.3, 200.0e6, 0.0, 0.0, (2.0e9,), (0.0,))
MPA = 1.0e6
I3 = np.eye(3)


@pytest.fixture(scope="module", autouse=True)
def cfg_off_runtime():
    init_cpu_f64_cfg_off()
    yield
    ti.reset()


def resolve(card=CARD):
    return get_law("Chaboche").resolve(*card.as_card())


def simple_shear(gamma, n):
    F = np.tile(I3, (n, 1, 1))
    F[:, 0, 1] = gamma * np.arange(1, n + 1) / n
    return F


def preload_path(n=20):
    """Tension with shear and some volume change, plastic, then a small elastic unload."""
    F_end = np.array([[1.06, 0.04, 0.0], [0.01, 0.985, 0.02], [0.0, -0.01, 0.99]])
    t = np.arange(1, n + 1) / n
    path = I3 + t[:, None, None] * (F_end - I3)
    back = I3 + 0.97 * (F_end - I3)
    return np.concatenate([path, back[None]])


def rotate_voigt(Q, v):
    T = cref.to_tensor(v)
    return cref.to_voigt(Q @ T @ Q.T)


def assert_close_scaled(a, b, rel):
    a = np.asarray(a)
    b = np.asarray(b)
    scale = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))), 1e-300)
    np.testing.assert_allclose(a, b, rtol=0.0, atol=rel * scale)


def points_for(resolved, spec=None):
    """The driver's compiled batch for this structure, reset to the start (one kernel per
    structure for the whole module)."""
    return driver_module._hencky_points(resolved, spec)


def preloaded_points(resolved=None):
    points = points_for(resolved or resolve())
    for F in preload_path():
        assert points.step(F).accepted
    return points


# Rigid rotation and objectivity

ROTATIONS = [
    ((0.0, 0.0, 1.0), 90.0),
    ((1.0, 0.0, 0.0), 180.0),
    ((1.0, 1.0, 1.0), 270.0),
    ((1.0, -2.0, 0.5), 400.0),
]


@pytest.mark.parametrize("n_steps", [1, 40])
@pytest.mark.parametrize(("axis", "degrees"), ROTATIONS)
def test_rigid_rotation_after_preload_rotates_everything(axis, degrees, n_steps):
    points = preloaded_points()
    F0 = points.committed_F[0]
    b0 = points.committed_b_e[0]
    tau0 = points.committed_tau[0]
    state0 = points.committed_state[0]
    assert state0[0] > 1.0e-3  # plastic preload
    for k in range(1, n_steps + 1):
        Q_k = ref.rotation(axis, math.radians(degrees) * k / n_steps)
        result = points.step(Q_k @ F0)
        assert result.accepted
        assert result.delta_p[0] == 0.0
    Q = ref.rotation(axis, math.radians(degrees))
    rel = 1.0e-13 * n_steps + 1.0e-13
    assert_close_scaled(points.committed_b_e[0], Q @ b0 @ Q.T, rel)
    assert_close_scaled(points.committed_tau[0], Q @ tau0 @ Q.T, rel)
    state = points.committed_state[0]
    assert state[0] == state0[0]
    for i in range(2):
        X0 = state0[1 + 6 * i : 7 + 6 * i]
        assert_close_scaled(state[1 + 6 * i : 7 + 6 * i], rotate_voigt(Q, X0), rel)


def test_superposed_rotation_on_a_path_rotates_the_results():
    path = np.concatenate([preload_path(), simple_shear(0.3, 15) @ preload_path()[-1]])
    base = run_deformation_path(resolve(), path)
    axis = np.array([0.3, -1.0, 0.7])
    Qs = [ref.rotation(axis, 0.25 * (k + 1)) for k in range(len(path))]
    turned = run_deformation_path(
        resolve(), np.array([Q @ F for Q, F in zip(Qs, path, strict=True)])
    )
    np.testing.assert_allclose(turned.state[:, 0], base.state[:, 0], rtol=1e-12, atol=1e-15)
    for k, Q in enumerate(Qs, start=1):
        assert_close_scaled(turned.tau[k], Q @ base.tau[k] @ Q.T, 1e-11)
        assert_close_scaled(turned.b_e[k], Q @ base.b_e[k] @ Q.T, 1e-12)
        for i in range(2):
            X = base.state[k, 1 + 6 * i : 7 + 6 * i]
            assert_close_scaled(turned.state[k, 1 + 6 * i : 7 + 6 * i], rotate_voigt(Q, X), 1e-11)


def test_same_F_without_flow_keeps_everything_bit_for_bit():
    points = preloaded_points()
    F0 = points.committed_F[0]
    b0 = points.committed_b_e[0]
    state0 = points.committed_state[0]
    tau0 = points.committed_tau[0]
    for _ in range(200):
        assert points.step(F0).accepted
    np.testing.assert_array_equal(points.committed_b_e[0], b0)
    np.testing.assert_array_equal(points.committed_state[0], state0)
    np.testing.assert_array_equal(points.committed_tau[0], tau0)


# Simple shear


@pytest.mark.parametrize("card", [CARD, PRAGER], ids=["reference", "prager"])
def test_simple_shear_against_the_numpy_reference(card):
    F = simple_shear(5.0, 100)
    path = run_deformation_path(resolve(card), F)
    taus, bs, ps, Xs = ref.deformation_path(card, F)
    np.testing.assert_allclose(path.tau, taus, rtol=0.0, atol=1e-8 * np.max(np.abs(taus)))
    np.testing.assert_allclose(path.b_e, bs, rtol=0.0, atol=1e-10 * np.max(np.abs(bs)))
    np.testing.assert_allclose(path.state[:, 0], ps, rtol=1e-9, atol=1e-14)
    for i in range(len(card.C)):
        X = np.array([cref.to_voigt(x) for x in Xs[:, i]])
        np.testing.assert_allclose(
            path.state_var(f"X{i + 1}"), X, rtol=0.0, atol=1e-8 * np.max(np.abs(X))
        )


@pytest.mark.parametrize(
    ("card", "steps", "tau_plan", "p_plan"),
    [
        (CARD, (800, 1600, 3200, 6400), 346.31, 2.8838),
        (PRAGER, (400, 800, 1600, 3200), 2000.0, 2.8376),
    ],
    ids=["reference", "prager"],
)
def test_simple_shear_to_5_converges_first_order_to_the_plan_values(card, steps, tau_plan, p_plan):
    resolved = resolve(card)
    tau, p = [], []
    for n in steps:
        path = run_deformation_path(resolved, simple_shear(5.0, n))
        shear = path.tau[:, 0, 1]
        # No reversal of the shear stress anywhere along the path.
        assert np.all(np.diff(shear) >= -1.0e-9 * np.max(np.abs(shear)))
        tau.append(shear[-1] / MPA)
        p.append(path.state[-1, 0])
    for values in (tau, p):
        d = np.abs(np.diff(values))
        ratios = d[:-1] / d[1:]
        # First order: each halving of the step halves the change.
        assert np.all((ratios > 1.9) & (ratios < 2.4)), ratios
    # Richardson extrapolation of the two finest runs, against the plan's rounded values.
    tau_inf = 2.0 * tau[-1] - tau[-2]
    p_inf = 2.0 * p[-1] - p[-2]
    assert abs(tau_inf - tau_plan) < 0.5 * 10.0 ** (math.floor(math.log10(tau_plan)) - 4)
    assert abs(p_inf - p_plan) < 0.5e-4


# Limits


def test_small_strain_limit_difference_falls_linearly():
    """The strain amplitude ``a`` and the card are scaled together: stresses of the radius and
    the backstresses by ``k``, ``b`` and ``gamma`` by ``1/k``. The small-strain response is
    then exactly ``k`` times that of ``k = 1``, so the relative difference of the two routes
    is the geometric one alone, and falls with ``a``."""
    direction = np.array([[1.0, 0.3, 0.0], [0.3, -0.4, 0.2], [0.0, 0.2, -0.3]])
    n = 20
    errors = []
    for k in (1.0, 0.5, 0.25, 0.125):
        card = cref.Card(
            CARD.E,
            CARD.nu,
            CARD.sigma0 * k,
            CARD.Q * k,
            CARD.b / k,
            CARD.C,
            tuple(g / k for g in CARD.gamma),
        )
        a = 8.0e-3 * k
        F = np.array([I3 + a * (i / n) * direction for i in range(1, n + 1)])
        large = run_deformation_path(resolve(card), F)
        d = np.tile(cref.to_voigt(a / n * direction), (n, 1))
        small = run_strain_path(resolve(card), d)
        assert large.state[-1, 0] > 0.0
        tau = cref.to_voigt(large.tau[-1])
        errors.append(np.max(np.abs(tau - small.stress[-1])) / np.max(np.abs(small.stress[-1])))
    ratios = np.array(errors[:-1]) / np.array(errors[1:])
    assert np.all((ratios > 1.9) & (ratios < 2.1)), (errors, ratios)
    assert errors[-1] < 2.0e-3


def test_without_backstresses_equals_the_hencky_brick():
    from ticonstit.bricks.hencky_anisotropic import HenckyAssociativePlasticityBlock
    from ticonstit.criteria import J2Criterion
    from ticonstit.Stress_models import VoceHardeningModel

    card = cref.Card(200.0e9, 0.3, 200.0e6, 100.0e6, 10.0, (), ())
    path = np.concatenate([preload_path(), simple_shear(0.4, 20) @ preload_path()[-1]])
    path = np.array([ref.rotation((0.2, 1.0, -0.4), 0.05 * k) @ F for k, F in enumerate(path)])
    ours = run_deformation_path(resolve(card), path)

    hardening = VoceHardeningModel(
        {
            "sigma0": card.sigma0,
            "Q_inf": card.Q,
            "b": card.b,
            "edot0": 1.0,
            "m": 0.0,
            "alpha": 0.0,
            "T_ref": 0.0,
        }
    )
    block = HenckyAssociativePlasticityBlock(
        model_config={
            "K": card.K,
            "mu": card.G,
            "max_iter": 60,
            "rel_tol": 1e-14,
            "abs_tol": 1e-14,
        },
        criterion=J2Criterion(),
        hardening=hardening,
        context=None,
    )
    F_in = ti.Matrix.field(3, 3, ti.f64, shape=3)
    ep_in = ti.field(ti.f64, shape=())
    out = ti.field(ti.f64, shape=20)

    @ti.kernel
    def brick_step():
        for _ in range(1):
            state = block.state_type(
                F=F_in[0],
                F_t=F_in[1],
                be_t=F_in[2],
                ep_t=ep_in[None],
                dt=1.0,
                temperature=0.0,
                yield_scale=1.0,
            )
            P, be, ep, _tau, _dg, _it, converged, _plastic = (
                block.eval_pk1_stress_state_diagnostics(state, 0.0)
            )
            for i, j in ti.ndrange(3, 3):
                out[3 * i + j] = P[i, j]
                out[9 + 3 * i + j] = be[i, j]
            out[18] = ep
            out[19] = ti.cast(converged, ti.f64)

    F_t, be, ep = I3.copy(), I3.copy(), 0.0
    for k, F in enumerate(path, start=1):
        F_in[0] = F.tolist()
        F_in[1] = F_t.tolist()
        F_in[2] = be.tolist()
        ep_in[None] = ep
        brick_step()
        values = out.to_numpy()
        assert values[19] == 1.0
        P = values[:9].reshape(3, 3)
        be = values[9:18].reshape(3, 3)
        ep = values[18]
        F_t = F
        assert_close_scaled(ours.P[k], P, 1e-10)
        assert_close_scaled(ours.b_e[k], be, 1e-12)
        assert ours.state[k, 0] == pytest.approx(ep, rel=1e-10, abs=1e-15)
    assert ep > 0.01


def test_volume_symmetry_and_deviatoric_backstresses_over_many_steps():
    # Volume change, shear and rotation, back and forth.
    cycle = []
    for k in range(400):
        s = math.sin(2.0 * math.pi * k / 100.0)
        F = np.array([[1.0 + 0.04 * s, 0.3 * s, 0.0], [0.0, 1.0 - 0.01 * s, 0.0], [0.0, 0.0, 1.0]])
        cycle.append(ref.rotation((0.0, 0.3, 1.0), 0.02 * k) @ F)
    path = run_deformation_path(resolve(), np.array(cycle))
    det_F = np.linalg.det(path.F)
    np.testing.assert_allclose(np.linalg.det(path.b_e), det_F**2, rtol=1e-12)
    np.testing.assert_array_equal(path.b_e, np.swapaxes(path.b_e, 1, 2))
    assert path.state[-1, 0] > 0.05
    for name in ("X1", "X2"):
        X = path.state_var(name)
        trace = np.abs(X[:, 0] + X[:, 1] + X[:, 2])
        # Round-off of the largest backstress of the history, and no growth over the cycles.
        assert np.all(trace <= 1.0e-14 * np.max(np.abs(X)))
        assert np.max(trace[-100:]) <= 4.0 * np.max(trace[:100]) + 1.0e-15 * np.max(np.abs(X))


# Extreme stretch: accurate or refused, never wrong

STRETCHES = [1.0, 3.0, 10.0, 30.0, 60.0, 100.0, 300.0, 1.0e3, 1.0e4, 1.0e5]
Q_LEFT = ref.rotation((1.0, -2.0, 0.5), 0.7)
Q_RIGHT = ref.rotation((0.3, 1.0, 0.2), 1.1)


def test_isochoric_stretch_in_one_step_is_accurate_or_refused():
    """``F = Q diag(s, 1/s, 1) Q'`` from the start: ``ln b_tr = Q diag(2 ln s, -2 ln s, 0)
    Q^T`` exactly, so the numpy reference of the unrotated step, turned by ``Q``, is exact
    up to its return map. The eigensolvers lose the smallest eigenvalue of ``b_tr`` near
    ``s = 100``; the step is refused from there on."""
    points = points_for(resolve())
    tol = 1.0e-5 * CARD.sigma0
    outcomes = []
    for s in STRETCHES:
        D = np.diag([s, 1.0 / s, 1.0])
        _P, tau_d, b_d, p_d, _X, _dp = ref.step(CARD, D, I3, I3, 0.0, [np.zeros((3, 3))] * 2)
        for F, Q in ((D, I3), (Q_LEFT @ D @ Q_RIGHT, Q_LEFT)):
            points.reset()
            result = points.evaluate(F)
            status = result.status[0]
            outcomes.append((s, status))
            if status == STATUS_CONVERGED:
                np.testing.assert_allclose(result.tau[0], Q @ tau_d @ Q.T, rtol=0.0, atol=tol)
                np.testing.assert_allclose(result.b_e[0], Q @ b_d @ Q.T, rtol=0.0, atol=2e-8)
                # The log-volume tolerance of the trial logarithm bounds these errors.
                assert result.state[0, 0] == pytest.approx(p_d, rel=0.0, abs=1e-8)
                assert np.linalg.det(result.b_e[0]) == pytest.approx(1.0, abs=1e-8)
            else:
                assert status == STATUS_DOMAIN_ERROR
                np.testing.assert_array_equal(result.b_e[0], I3)
                np.testing.assert_array_equal(result.state[0], resolve().initial_state())
                np.testing.assert_array_equal(result.tau[0], 0.0)
    accepted = {s for s, status in outcomes if status == STATUS_CONVERGED}
    assert {1.0, 3.0, 10.0, 30.0, 60.0} <= accepted
    assert accepted.isdisjoint({1.0e3, 1.0e4, 1.0e5})


def elastic_history(F_t):
    """A committed elastic state at ``F_t`` with ``det b_e = (det F_t)^2 = 1``, deviatoric
    backstresses of about 100 MPa and ``p > 0``, inside the yield surface."""
    e = 4.0e-4 * np.array([[1.0, 0.3, 0.0], [0.3, -0.6, 0.2], [0.0, 0.2, -0.4]])
    b_e = ref.exp_sym(2.0 * e)
    tau = 2.0 * CARD.G * e
    X1 = tau + 30.0e6 * cref.dev(np.array([[0.0, 1.0, 0.0], [1.0, 0.0, -1.0], [0.0, -1.0, 1.0]]))
    X2 = 20.0e6 * cref.dev(np.diag([1.0, -1.0, 0.0]))
    state = np.concatenate([[0.05], cref.to_voigt(X1), cref.to_voigt(X2)])
    return F_t, b_e, state, tau


def test_rotation_at_extreme_stretch_is_accurate_or_refused():
    """A rigid rotation of a committed elastic state at the stretch ``Q diag(s, 1/s, 1) Q'``:
    everything turns by the rotation exactly, or the step is refused."""
    points = points_for(resolve())
    n = points.n
    Q = ref.rotation((0.2, -0.5, 1.0), 1.0)
    outcomes = []
    for s in STRETCHES:
        F_t, b_e, state, _tau = elastic_history(Q_LEFT @ np.diag([s, 1.0 / s, 1.0]) @ Q_RIGHT)
        points.set_state(np.tile(F_t, (n, 1, 1)), np.tile(b_e, (n, 1, 1)), np.tile(state, (n, 1)))
        result = points.evaluate(Q @ F_t)
        status = result.status[0]
        outcomes.append((s, status))
        if status == STATUS_CONVERGED:
            assert result.delta_p[0] == 0.0
            assert_close_scaled(result.b_e[0], Q @ b_e @ Q.T, 1e-12)
            assert result.state[0, 0] == state[0]
            for i in range(2):
                X = state[1 + 6 * i : 7 + 6 * i]
                assert_close_scaled(
                    result.state[0, 1 + 6 * i : 7 + 6 * i], rotate_voigt(Q, X), 1e-9
                )
        else:
            assert status == STATUS_DOMAIN_ERROR
            np.testing.assert_array_equal(result.b_e[0], b_e)
            np.testing.assert_array_equal(result.state[0], state)
    accepted = {s for s, status in outcomes if status == STATUS_CONVERGED}
    assert {1.0, 3.0, 10.0, 30.0, 60.0} <= accepted
    assert accepted.isdisjoint({1.0e3, 1.0e4, 1.0e5})


def test_many_small_rotations_keep_the_size_of_the_backstresses():
    """1e5 rigid rotation steps of 1e-6 rad of a committed elastic state, in one kernel, at
    the stretches 1, 10 and 50 of ``F = Q(t) Q diag(s, 1/s, 1) Q'``."""
    resolved = resolve()
    law = get_law("Chaboche").build(resolved, ti.f64)
    route = HenckyJ2Kinematic(law)
    S = law.state_size
    n_steps = 100_000
    angle = 1.0e-6
    F_in = ti.Matrix.field(3, 3, ti.f64, shape=2)
    st_in = ti.Vector.field(S, ti.f64, shape=())
    rows = ti.Vector.field(2, ti.f64, shape=())
    law_row = ti.Vector.field(law.law_row_size, ti.f64, shape=())
    b_out = ti.Matrix.field(3, 3, ti.f64, shape=())
    st_out = ti.Vector.field(S, ti.f64, shape=())
    flags = ti.field(ti.i32, shape=2)
    axis = np.array([0.3, -0.4, 1.0]) / np.linalg.norm([0.3, -0.4, 1.0])

    @ti.kernel
    def rotate_many():
        for _ in range(1):
            F0 = F_in[0]
            F_t = F0
            b = F_in[1]
            st = st_in[None]
            bad = 0
            flowed = 0
            a = ti.Vector([ti.f64(axis[0]), ti.f64(axis[1]), ti.f64(axis[2])])
            K = ti.Matrix([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]], ti.f64)
            for k in range(1, n_steps + 1):
                t = ti.f64(angle) * ti.cast(k, ti.f64)
                Q = (
                    ti.Matrix.identity(ti.f64, 3)
                    + ti.sin(t) * K
                    + (ti.f64(1.0) - ti.cos(t)) * (K @ K)
                )
                F = Q @ F0
                _P, _tau, b_new, st_new, res = route.step(
                    F, F_t, b, st, 1.0, rows[None], law_row[None]
                )
                if res.status != 0:
                    bad += 1
                if res.delta_p != 0.0:
                    flowed += 1
                F_t = F
                b = b_new
                st = st_new
            b_out[None] = b
            st_out[None] = st
            flags[0] = bad
            flags[1] = flowed

    rows[None] = list(resolved.elastic_row)
    law_row[None] = list(resolved.law_row)
    Q_end = ref.rotation(axis, angle * n_steps)
    for s in (1.0, 10.0, 50.0):
        F_t, b_e, state, _tau = elastic_history(Q_LEFT @ np.diag([s, 1.0 / s, 1.0]) @ Q_RIGHT)
        F_in[0] = F_t.tolist()
        F_in[1] = b_e.tolist()
        st_in[None] = state.tolist()
        rotate_many()
        assert flags.to_numpy().tolist() == [0, 0]
        st = st_out.to_numpy()
        assert st[0] == state[0]
        # Each step finds its rotation to about eps times the condition number s^2 of F, and
        # these errors add up over the steps. One lost step would be an error of 1e-6.
        turned = max(1.0e-8, n_steps * np.finfo(np.float64).eps * s**2)
        for i in range(2):
            X0 = cref.to_tensor(state[1 + 6 * i : 7 + 6 * i])
            X = cref.to_tensor(st[1 + 6 * i : 7 + 6 * i])
            assert abs(np.linalg.norm(X) / np.linalg.norm(X0) - 1.0) < 1.0e-9
            assert_close_scaled(X, Q_end @ X0 @ Q_end.T, turned)
        b = b_out.to_numpy()
        assert_close_scaled(b, Q_end @ b_e @ Q_end.T, turned)


# Uniaxial stress at large strain


def test_uniaxial_stress_tension_against_the_numpy_reference():
    stretches = np.linspace(1.0, 1.3, 31)[1:]
    path = run_uniaxial_stress_hencky(resolve(), stretches)
    F_ref, P_ref, p_ref = ref.uniaxial_stress(CARD, stretches)
    np.testing.assert_allclose(path.F[:, 1, 1], F_ref[:, 1, 1], rtol=1e-9)
    np.testing.assert_allclose(path.P[:, 0, 0], P_ref[:, 0, 0], rtol=0.0, atol=1e-7 * 5e8)
    np.testing.assert_allclose(path.state[:, 0], p_ref, rtol=1e-8, atol=1e-14)
    assert np.max(np.abs(path.P[:, 1:, 1:])) < 1e-6 * np.max(np.abs(path.P))
    # The Cauchy measure gives the same state here, since F is diagonal.
    cauchy = run_uniaxial_stress_hencky(resolve(), stretches, measure="cauchy")
    np.testing.assert_allclose(cauchy.F, path.F, rtol=1e-9)
    np.testing.assert_allclose(cauchy.cauchy[:, 0, 0], path.tau[:, 0, 0] / np.linalg.det(path.F))


def test_uniaxial_stress_cyclic_against_the_numpy_reference():
    stretches = np.concatenate(
        [
            np.linspace(1.0, 1.05, 11)[1:],
            np.linspace(1.05, 0.96, 19)[1:],
            np.linspace(0.96, 1.04, 17)[1:],
        ]
    )
    path = run_uniaxial_stress_hencky(resolve(), stretches)
    _F, P_ref, p_ref = ref.uniaxial_stress(CARD, stretches)
    np.testing.assert_allclose(path.P[:, 0, 0], P_ref[:, 0, 0], rtol=0.0, atol=1e-7 * 5e8)
    np.testing.assert_allclose(path.state[:, 0], p_ref, rtol=1e-8, atol=1e-14)
    assert np.min(path.P[:, 0, 0]) < -2.0e8 and np.max(path.P[:, 0, 0]) > 3.0e8


def test_mixed_path_refuses_a_symmetric_pair_with_the_cauchy_measure():
    free = np.zeros((3, 3), dtype=bool)
    free[0, 1] = free[1, 0] = True
    with pytest.raises(ValueError, match="symmetric"):
        run_mixed_deformation_path(resolve(), simple_shear(0.1, 2), free, measure="cauchy")


MPA_CARD = cref.Card(200.0e3, 0.3, 200.0, 100.0, 10.0, (60.0e3, 2.0e3), (600.0, 10.0))


@pytest.mark.parametrize("measure", ["pk1", "cauchy"])
@pytest.mark.parametrize(("card", "unit"), [(CARD, 1.0), (MPA_CARD, MPA)], ids=["Pa", "MPa"])
def test_uniaxial_stress_resolves_a_tiny_stretch(card, unit, measure):
    """Elastic uniaxial stress in logarithmic strain is linear: ``F_22 = lambda^-nu`` and
    ``tau_11 = E ln lambda``, here about 2e4 Pa, so the solve has to go down to round-off."""
    lam = 1.0000001
    path = run_uniaxial_stress_hencky(resolve(card), [lam], measure)
    np.testing.assert_allclose(path.F[1, 1, 1], lam**-card.nu, rtol=1e-14)
    np.testing.assert_allclose(path.F[1, 2, 2], lam**-card.nu, rtol=1e-14)
    tau_11 = path.tau[1, 0, 0] * unit
    assert tau_11 == pytest.approx(CARD.E * math.log(lam), rel=1e-7)
    assert path.state[1, 0] == 0.0


@pytest.mark.parametrize("top", [3.0, 10.0])
def test_uniaxial_stress_to_large_stretch_both_measures_match_the_reference(top):
    stretches = np.geomspace(1.0, top, 41)[1:]
    F_ref, P_ref, p_ref = ref.uniaxial_stress(CARD, stretches)
    for measure in ("pk1", "cauchy"):
        path = run_uniaxial_stress_hencky(resolve(), stretches, measure)
        np.testing.assert_allclose(path.F[:, 1, 1], F_ref[:, 1, 1], rtol=1e-11)
        np.testing.assert_allclose(path.F[:, 2, 2], F_ref[:, 2, 2], rtol=1e-11)
        np.testing.assert_allclose(path.P[:, 0, 0], P_ref[:, 0, 0], rtol=0.0, atol=1e-9 * 5e8)
        np.testing.assert_allclose(path.state[:, 0], p_ref, rtol=1e-10, atol=1e-14)
        # Plastic flow keeps the volume and the elastic strains are small.
        assert np.max(np.abs(np.linalg.det(path.F) - 1.0)) < 2.0e-3


@pytest.mark.parametrize("measure", ["pk1", "cauchy"])
@pytest.mark.parametrize("top", [0.1, 5.0, 10.0, 50.0])
def test_uniaxial_stress_in_one_step_finds_positive_lateral_stretches(top, measure):
    """One step from the start to the final stretch: the solve must not end in the mirror
    solution with both lateral stretches negative (a half turn about the axis)."""
    path = run_uniaxial_stress_hencky(resolve(), [top], measure)
    F = path.F[1]
    assert F[1, 1] > 0.0 and F[1, 1] == pytest.approx(F[2, 2], rel=1e-10)
    # Backward Euler with a stationary axis: the elastic strain follows from tau alone.
    tau = path.tau[1, 0, 0]
    volume = math.exp(tau * (1.0 - 2.0 * CARD.nu) / CARD.E)
    assert F[1, 1] == pytest.approx(math.sqrt(volume / top), rel=1e-10)
    assert np.max(np.abs(np.diag(path.tau[1])[1:])) < 1e-7 * abs(tau)
    p = path.state[1, 0]
    assert p == pytest.approx(abs(math.log(top) - tau / CARD.E), rel=1e-10)
    radius = CARD.sigma0 + CARD.Q * (1.0 - math.exp(-CARD.b * p))
    back = sum(C * p / (1.0 + g * p) for C, g in zip(CARD.C, CARD.gamma, strict=True))
    # Round-off enters on the scale of the elastic trial stress.
    trial = CARD.E * abs(math.log(top))
    assert abs(tau) == pytest.approx(radius + back, rel=0.0, abs=1e-10 * trial)


def test_rotated_uniaxial_stretch_is_accepted_up_to_the_documented_ratio():
    """``Q1 diag(s, s^-1/2, s^-1/2) Q2`` has two equal small principal stretches; at s = 250
    the stretch ratio is 4e3."""
    rng = np.random.default_rng(7)
    points = points_for(resolve())
    stretch = np.diag([250.0, 250.0**-0.5, 250.0**-0.5])
    for _ in range(100):
        turns = [np.linalg.qr(rng.normal(size=(3, 3)))[0] for _ in range(2 * points.n)]
        turns = [q * np.sign(np.linalg.det(q)) for q in turns]
        F = np.array([turns[2 * i] @ stretch @ turns[2 * i + 1] for i in range(points.n)])
        assert np.all(points.evaluate(F).status == STATUS_CONVERGED)


def test_uniaxial_stress_beyond_the_conditioning_limit_raises():
    """The route refuses stretch ratios beyond about 1e4 (here an axial stretch of 400 to
    700); the path stops there with the status instead of returning a wrong root."""
    with pytest.raises(MaterialPointFailure, match="domain error") as failure:
        run_uniaxial_stress_hencky(resolve(), np.geomspace(1.0, 5000.0, 31)[1:], "cauchy")
    step = int(str(failure.value).split(":")[0].split()[1])
    assert 18 <= step <= 24


# Failures


class HenckyKneeSpec(RadiusSpec):
    """A J2 law with a radius that has ``p_max``, declaring the Hencky route."""

    def resolve_params(self, params, errors):
        out = list(super().resolve_params(params, errors))
        out[2] = dataclasses.replace(out[2], kinematics=("small", HENCKY))
        return tuple(out)


def test_failures_keep_the_incoming_history_and_spare_the_other_points():
    points = preloaded_points()
    n = points.n
    F0 = points.committed_F[0]
    F_next = simple_shear(0.05, 1)[0] @ F0
    b0 = points.committed_b_e.copy()
    state0 = points.committed_state.copy()
    tau0 = points.committed_tau.copy()

    alone = points.evaluate(F_next)
    assert alone.accepted
    batch = np.tile(F_next, (n, 1, 1))
    batch[1] = np.diag([-1.0, 1.0, 1.0]) @ F_next  # det F < 0
    batch[2, 0, 1] = math.nan
    batch[3] = np.diag([1.0, 1.0, 0.0])  # det F = 0
    result = points.step(batch)
    assert not result.accepted
    expected_status = [STATUS_CONVERGED] * n
    expected_status[1:4] = [STATUS_DOMAIN_ERROR, STATUS_NONFINITE, STATUS_DOMAIN_ERROR]
    assert list(result.status) == expected_status
    for k in (1, 2, 3):
        np.testing.assert_array_equal(result.b_e[k], b0[k])
        np.testing.assert_array_equal(result.state[k], state0[k])
        np.testing.assert_array_equal(result.P[k], 0.0)
        np.testing.assert_array_equal(result.tau[k], 0.0)
        assert result.delta_p[k] == 0.0
    for name in ("P", "tau", "b_e", "state", "d_eps_p"):
        assert np.all(np.isfinite(getattr(result, name)))
    # The other points give what they give alone, and nothing was committed.
    for k in [0, *range(4, n)]:
        np.testing.assert_array_equal(result.P[k], alone.P[k])
        np.testing.assert_array_equal(result.b_e[k], alone.b_e[k])
        np.testing.assert_array_equal(result.state[k], alone.state[k])
    assert result.delta_p[0] > 0.0
    np.testing.assert_array_equal(points.committed_b_e, b0)
    np.testing.assert_array_equal(points.committed_state, state0)
    np.testing.assert_array_equal(points.committed_tau, tau0)
    np.testing.assert_array_equal(points.committed_F, np.tile(F0, (n, 1, 1)))


def test_nonfinite_history_and_a_law_failure():
    spec = HenckyKneeSpec(KneeRadius, 5, p_max=0.02)
    resolved = spec.resolve_row([200.0e6, 1.0e9, 1.0, 0.0, 0.0], C=(10.0e9,), gamma=(100.0,))
    require_hencky(resolved)
    points = points_for(resolved, spec)
    F = np.diag([1.002, 0.999, 0.999])
    assert points.step(F).accepted
    b0 = points.committed_b_e.copy()
    state0 = points.committed_state.copy()
    state_bad = state0.copy()
    state_bad[1, 2] = math.inf
    b_bad = b0.copy()
    b_bad[2, 0, 0] = math.nan
    points.set_state(points.committed_F, b_bad, state_bad)
    # Point 0 needs p beyond p_max: the radius is out of its domain. The others stay
    # elastic.
    F_far = np.tile(np.diag([1.002, 0.999, 0.999]), (points.n, 1, 1))
    F_far[0] = np.diag([1.2, 0.92, 0.92])
    result = points.step(F_far)
    expected_status = [STATUS_CONVERGED] * points.n
    expected_status[:3] = [STATUS_DOMAIN_ERROR, STATUS_NONFINITE, STATUS_NONFINITE]
    assert list(result.status) == expected_status
    np.testing.assert_array_equal(result.state[0], state0[0])
    np.testing.assert_array_equal(result.b_e[0], b0[0])
    expected = state_bad[1].copy()
    expected[2] = 0.0
    np.testing.assert_array_equal(result.state[1], expected)
    np.testing.assert_array_equal(result.b_e[2], I3)
    for name in ("P", "tau", "b_e", "state"):
        assert np.all(np.isfinite(getattr(result, name)))
    np.testing.assert_array_equal(points.committed_state, state_bad)

    # A nonfinite start gradient does not reach the packed row of the rejected trial.
    F_bad = np.array(points.committed_F)
    F_bad[0, 0, 0] = math.nan
    points.set_state(F_bad, b0, state0)
    assert points.evaluate(F).status[0] == STATUS_NONFINITE
    assert np.all(np.isfinite(points.last_trial_row()))
    assert math.isnan(points.committed_F[0, 0, 0])


def test_finite_history_comes_back_bit_for_bit_whatever_its_size():
    """Only NaN and infinity are replaced; a finite value beyond the arithmetic bound of the
    route (1e300) is a domain error and comes back as it was."""
    points = preloaded_points()
    n = points.n
    F_t = points.committed_F
    b0 = points.committed_b_e
    state = points.committed_state.copy()
    huge = [1.0e301, -1.7976931348623157e308, 5.0e-324, -0.0, math.nan, -math.inf]
    for k, value in enumerate(huge):
        state[k, 2] = value
    points.set_state(F_t, b0, state)
    F = simple_shear(0.01, 1)[0] @ F_t[0]
    result = points.evaluate(F)
    status = list(result.status)
    assert status[:2] == [STATUS_DOMAIN_ERROR] * 2
    assert status[2:4] == [STATUS_CONVERGED] * 2
    assert status[4:6] == [STATUS_NONFINITE] * 2
    for k in range(4):
        if status[k] != STATUS_CONVERGED:
            assert result.state[k].tobytes() == state[k].tobytes()
            assert result.b_e[k].tobytes() == b0[k].tobytes()
    for k in (4, 5):
        expected = state[k].copy()
        expected[2] = 0.0
        np.testing.assert_array_equal(result.state[k], expected)
    # The packed row of a failed point holds its committed F, nothing nonfinite.
    batch = np.tile(F, (n, 1, 1))
    batch[0, 1, 1] = math.nan
    points.set_state(F_t, b0, points.committed_state)
    points.evaluate(batch)
    row = points.last_trial_row()
    assert np.all(np.isfinite(row))
    np.testing.assert_array_equal(row[-9:].reshape(3, 3), F_t[0])


def test_commit_row_commits_only_a_current_converged_trial_of_the_private_batch():
    F = simple_shear(0.02, 1)[0]
    public = HenckyPoints(resolve())
    public.evaluate(F)
    with pytest.raises(ValueError, match="private"):
        public.commit_row(public.last_trial_row())

    points = points_for(resolve())
    n = points.n
    # Never evaluated: the packed buffer would commit F = 0.
    with pytest.raises(ValueError, match="no trial"):
        points.commit_row(points.last_trial_row())
    bad = np.tile(F, (n, 1, 1))
    bad[0] = np.diag([-1.0, 1.0, 1.0])
    points.evaluate(bad)
    with pytest.raises(ValueError, match="converged"):
        points.commit_row(points.last_trial_row())
    F_t, b0, st0 = points.committed_F, points.committed_b_e, points.committed_state
    changes = (
        points.reset,
        lambda: points.set_state(F_t, b0, st0),
        lambda: points.set_rows(0, resolve()),
        lambda: points.set_all_rows(resolve()),
        lambda: points.step(F),
    )
    for change in changes:
        points.evaluate(F)
        row = points.last_trial_row()
        change()
        with pytest.raises(ValueError, match="no trial"):
            points.commit_row(row)
    points.reset()
    points.evaluate(F)
    row = points.last_trial_row()
    tampered = row.copy()
    tampered[0] *= 2.0
    with pytest.raises(ValueError, match="unchanged"):
        points.commit_row(tampered)
    np.testing.assert_array_equal(points.committed_F, np.tile(I3, (n, 1, 1)))
    np.testing.assert_array_equal(points.committed_state, st0)
    # Point 0 converged: committed to every point even though another point failed (the
    # other points of the private batch are difference probes).
    probes = np.tile(F, (n, 1, 1))
    probes[3] = np.diag([1.0, 1.0, -1.0])
    points.evaluate(probes)
    result = points.commit_row(points.last_trial_row())
    np.testing.assert_array_equal(points.committed_F, np.tile(F, (n, 1, 1)))
    np.testing.assert_array_equal(points.committed_tau, np.tile(result.tau[0], (n, 1, 1)))
    with pytest.raises(ValueError, match="no trial"):
        points.commit_row(row)


def test_mixed_control_turns_a_probe_that_leaves_the_domain():
    """Uniaxial compression to just below ``p_max`` of the radius: the forward difference
    probe of the lateral stretch needs more flow than the radius allows; the turned probe
    does not."""
    spec = HenckyKneeSpec(KneeRadius, 5, p_max=0.02)
    resolved = spec.resolve_row([200.0e6, 1.0e9, 1.0, 0.0, 0.0], C=(10.0e9,), gamma=(100.0,))
    p_max = 0.02

    def run(lam):
        try:
            return run_uniaxial_stress_hencky(resolved, [lam], spec=spec)
        except MaterialPointFailure:
            return None

    lo, hi = 0.99, 0.95
    assert run(lo).state[-1, 0] < p_max and run(hi) is None
    path = None
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        path = run(mid)
        p = math.inf if path is None else path.state[-1, 0]
        if p_max - 4.0e-8 <= p <= p_max - 1.0e-8:
            break
        lo, hi = (mid, hi) if p < p_max - 4.0e-8 else (lo, mid)
    assert path is not None and p_max - 4.0e-8 <= path.state[-1, 0] <= p_max - 1.0e-8
    assert np.max(np.abs(path.P[-1, 1:, 1:])) < 1.0e-9 * np.max(np.abs(path.P[-1]))
    points = points_for(resolved, spec)
    probes = np.tile(path.F[-1], (points.n, 1, 1))
    probes[1, 1, 1] += 1.0e-7
    probes[2, 1, 1] -= 1.0e-7
    assert list(points.evaluate(probes).status[:3]) == [
        STATUS_CONVERGED,
        STATUS_DOMAIN_ERROR,
        STATUS_CONVERGED,
    ]


def test_mixed_control_refuses_a_stress_that_only_its_residual_hides():
    """``P_11 = tau_12 - 0.001 tau_11`` up to ``det F`` stays near ``0.001 G`` as ``F_11``
    goes to zero, while the residual ``F_11 P_11`` vanishes: there is no root with
    ``F_11 > 0``."""
    F = np.array([[1.0, -1.0, 0.0], [1.0, -0.001, 0.0], [0.0, 0.0, 1.0]])
    free = np.zeros((3, 3), dtype=bool)
    free[0, 0] = True
    with pytest.raises(MaterialPointFailure, match="stress solve") as failure:
        run_mixed_deformation_path(resolve(), F[None], free, measure="pk1")
    stress = float(str(failure.value).split("prescribed stress ")[1].split(")")[0])
    assert stress == pytest.approx(0.001 * CARD.G, rel=1e-2)


def test_hold_at_an_ill_conditioned_gradient_is_refused():
    """``det F = 1``, but f64 gives 16 instead of 4 for its leading minor, so the inverse
    behind ``P`` is wrong. The hold is refused like a moving step."""
    N = 2.0**28
    F = np.array([[N + 3.0, N + 1.0, 0.0], [N + 5.0, N + 3.0, 0.0], [0.0, 0.0, 0.25]])
    b_e = np.diag([1.001, 1.0 / 1.001, 1.0])
    points = points_for(resolve())
    n = points.n
    state = points.committed_state
    points.set_state(np.tile(F, (n, 1, 1)), np.tile(b_e, (n, 1, 1)), state)
    trial = np.tile(F, (n, 1, 1))
    trial[1, 0, 0] += 1.0
    result = points.step(trial)
    assert list(result.status) == [STATUS_DOMAIN_ERROR] * n
    np.testing.assert_array_equal(result.P, 0.0)
    np.testing.assert_array_equal(result.b_e, np.tile(b_e, (n, 1, 1)))
    np.testing.assert_array_equal(result.state, state)


@pytest.mark.parametrize("X_12", [60.0e9, 34.0e9], ids=["entries", "eigenvalue"])
def test_unusable_rebuilt_history_is_refused(X_12):
    """A backstress far above the moduli gives ``ln b_e`` the eigenvalues ``+-h``. At 60 GPa
    ``h = 44.6`` and the entries are near 1e19; at 34 GPa ``h = 25.1``, the entries are near
    4e10 and only the smallest eigenvalue is lost."""
    card = cref.Card(2.6e9, 0.3, 1.0e9, 0.0, 0.0, (1.0e9,), (0.0,))
    points = points_for(resolve(card))
    n = points.n
    state = np.zeros((n, 7))
    state[:, 0] = 110.0
    state[:, 4] = X_12
    eye = np.tile(I3, (n, 1, 1))
    points.set_state(eye, eye, state)
    result = points.step(I3)
    assert list(result.status) == [STATUS_DOMAIN_ERROR] * n
    np.testing.assert_array_equal(result.b_e, eye)
    np.testing.assert_array_equal(result.state, state)
    np.testing.assert_array_equal(points.committed_b_e, eye)


def test_path_failure_raises_and_names_the_status():
    F = simple_shear(0.1, 3)
    F[2] = np.diag([1.0, 1.0, -1.0])
    with pytest.raises(MaterialPointFailure, match="domain error"):
        run_deformation_path(resolve(), F)


# Kernels, capabilities, spectral paths


def test_changing_values_compiles_no_new_kernel():
    points = points_for(resolve())
    kernel = HenckyPoints._trial_kernel
    F = simple_shear(0.05, 1)[0]
    a = points.evaluate(F).P[0]
    n_compiled = len(kernel._primal.compiled_kernels)
    other = cref.Card(210.0e9, 0.29, 250.0e6, 80.0e6, 5.0, (30.0e9, 1.0e9), (300.0, 5.0))
    points.set_rows(0, resolve(other))
    b = points.evaluate(F).P[0]
    assert not np.allclose(a, b)
    assert len(kernel._primal.compiled_kernels) == n_compiled


def test_a_law_without_the_capability_is_refused():
    assert HENCKY in CHABOCHE_CAPABILITIES.kinematics
    small_only = RadiusSpec(KneeRadius, 5).resolve_row([200.0e6, 1.0e9, 1.0, 0.0, 0.0])
    with pytest.raises(UserLawError, match="hencky"):
        HenckyPoints(small_only, RadiusSpec(KneeRadius, 5))
    plain = dataclasses.replace(
        resolve(), capabilities=dataclasses.replace(CHABOCHE_CAPABILITIES, kinematics=("small",))
    )
    with pytest.raises(UserLawError, match="hencky"):
        run_deformation_path(plain, simple_shear(0.1, 1))
    with pytest.raises(UserLawError, match="small"):
        Capabilities(("hencky",), ("f64",), "consistent", "general", False)
    with pytest.raises(UserLawError, match="kinematics"):
        Capabilities(("finite",), ("f64",), "consistent", "general", False)
    local = residual_capabilities(
        {"tangent_symmetry": "general", "rate_dependent": False, "stiffer_than_elastic": False}
    )
    assert local.kinematics == ("small",)
    with pytest.raises(TypeError, match="J2KinematicLaw"):
        HenckyJ2Kinematic(object())


def test_every_law_of_a_batch_and_every_replaced_row_is_checked():
    plain = dataclasses.replace(
        resolve(), capabilities=dataclasses.replace(CHABOCHE_CAPABILITIES, kinematics=("small",))
    )
    assert plain.structure == resolve().structure
    with pytest.raises(UserLawError, match="hencky"):
        HenckyPoints([resolve(), plain])
    points = points_for(resolve())
    with pytest.raises(UserLawError, match="hencky"):
        points.set_rows(3, plain)
    with pytest.raises(UserLawError, match="hencky"):
        points.set_all_rows(plain)
    assert all(HENCKY in r.capabilities.kinematics for r in points.resolved)
    with pytest.raises(UserLawError, match="hencky"):
        HenckyJ2Kinematic(get_law("Chaboche").build(plain, ti.f64))


def test_native_and_reference_spectral_paths_agree():
    from ticonstit.utils.tensor_spectral import spectral_selected_path

    path = np.concatenate([preload_path(), simple_shear(0.5, 10) @ preload_path()[-1]])
    runs = {}
    batches = {}
    # Reference first: the batch cached for it must not serve the native path afterwards.
    for choice in ("reference", "native", "reference"):
        previous = _nw_engine.set_path_override(choice)
        try:
            if spectral_selected_path() != choice:
                pytest.skip(f"the {choice} spectral path cannot be selected here")
            fresh = HenckyPoints(resolve())
            for F in path:
                assert fresh.step(F).accepted
            cached = run_deformation_path(resolve(), path)
            batches.setdefault(choice, points_for(resolve()))
            assert points_for(resolve()) is batches[choice]
            np.testing.assert_array_equal(cached.tau[-1], fresh.committed_tau[0])
            np.testing.assert_array_equal(cached.state[-1], fresh.committed_state[0])
            runs[choice] = (cached.tau[-1], cached.b_e[-1], cached.state[-1])
        finally:
            _nw_engine.set_path_override(previous)
    assert batches["native"] is not batches["reference"]
    for a, b in zip(runs["native"], runs["reference"], strict=True):
        assert_close_scaled(a, b, 1e-12)


def test_step_terms_match_the_step():
    resolved = resolve()
    law = get_law("Chaboche").build(resolved, ti.f64)
    route = HenckyJ2Kinematic(law)
    S = law.state_size
    F_in = ti.Matrix.field(3, 3, ti.f64, shape=3)
    st_in = ti.Vector.field(S, ti.f64, shape=())
    rows = ti.Vector.field(2, ti.f64, shape=())
    law_row = ti.Vector.field(law.law_row_size, ti.f64, shape=())
    out = ti.field(ti.f64, shape=64)

    @ti.kernel
    def run():
        for _ in range(1):
            P, _tau, b, _st, res = route.step(
                F_in[0], F_in[1], F_in[2], st_in[None], 1.0, rows[None], law_row[None]
            )
            P2, _tau2, b2, _st2, res2, terms = route.step_terms(
                F_in[0], F_in[1], F_in[2], st_in[None], 1.0, rows[None], law_row[None]
            )
            for i, j in ti.ndrange(3, 3):
                out[3 * i + j] = P[i, j]
                out[9 + 3 * i + j] = P2[i, j]
                out[18 + 3 * i + j] = terms.Q[i, j]
                out[30 + 3 * i + j] = b[i, j]
                out[39 + 3 * i + j] = b2[i, j]
            out[27] = ti.cast(terms.returned.plastic, ti.f64)
            out[28] = terms.returned.x / res.delta_p
            out[29] = ti.cast(res.status + res2.status, ti.f64)

    points = preloaded_points(resolved)
    F_t = points.committed_F[0]
    Q = ref.rotation((0.0, 0.0, 1.0), 0.1)
    F_in[0] = (Q @ simple_shear(0.05, 1)[0] @ F_t).tolist()
    F_in[1] = F_t.tolist()
    F_in[2] = points.committed_b_e[0].tolist()
    st_in[None] = points.committed_state[0].tolist()
    rows[None] = list(resolved.elastic_row)
    law_row[None] = list(resolved.law_row)
    run()
    values = out.to_numpy()
    # The two entries compile to different code, so they agree to round-off.
    assert_close_scaled(values[:9], values[9:18], 1e-12)
    assert_close_scaled(values[30:39], values[39:48], 1e-14)
    Q_rel = values[18:27].reshape(3, 3)
    np.testing.assert_allclose(Q_rel @ Q_rel.T, I3, atol=1e-14)
    from scipy.linalg import polar

    F_end = np.array(F_in.to_numpy()[0])
    np.testing.assert_allclose(Q_rel, polar(F_end)[0] @ polar(F_t)[0].T, atol=1e-12)
    assert values[27] == 1.0 and values[29] == 0.0
    assert values[28] == pytest.approx(1.0, rel=1e-12)


@pytest.mark.slow
@pytest.mark.parametrize("spectral", ["native", "reference"])
def test_route_stays_f64_under_default_fp_f32(spectral):
    """The same path under ``default_fp=ti.f32`` and f64, on each spectral path: simple
    shear, then a small stretch and a hold at the same ``F`` (no flow, no change)."""
    import json
    import os
    import subprocess
    import sys

    from ticonstit.utils.tensor_spectral import spectral_selected_path

    F = np.concatenate([simple_shear(1.0, 20), np.tile(np.diag([1.01, 1.0, 1.0]), (3, 1, 1))])
    code = (
        "import json, numpy as np, taichi as ti\n"
        "ti.init(arch=ti.cpu, default_fp=ti.f32, offline_cache=False, log_level=ti.ERROR,"
        " cfg_optimization=False)\n"
        "from ticonstit import _nw_engine\n"
        "from ticonstit.registry import get_law\n"
        "from ticonstit.user_law.driver import run_deformation_path\n"
        "from ticonstit.utils.tensor_spectral import spectral_selected_path\n"
        f"_nw_engine.set_path_override({spectral!r})\n"
        f"assert spectral_selected_path() == {spectral!r}, spectral_selected_path()\n"
        f"card = {CARD.as_card()!r}\n"
        "r = get_law('Chaboche').resolve(*card)\n"
        f"F = np.array({F.tolist()!r})\n"
        "a = run_deformation_path(r, F)\n"
        "print(json.dumps([a.tau.tolist(), a.state.tolist()]))\n"
    )
    previous = _nw_engine.set_path_override(spectral)
    try:
        if spectral_selected_path() != spectral:
            pytest.skip(f"the {spectral} spectral path cannot be selected here")
        a = run_deformation_path(resolve(), F)
    finally:
        _nw_engine.set_path_override(previous)
    # The hold: no flow and the same stress, bit for bit.
    np.testing.assert_array_equal(a.state[-1], a.state[-2])
    np.testing.assert_array_equal(a.tau[-1], a.tau[-2])
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        env=dict(os.environ),
    )
    assert out.returncode == 0, out.stderr[-3000:]
    tau, state = (np.array(v) for v in json.loads(out.stdout.strip().splitlines()[-1]))
    assert_close_scaled(tau, a.tau, 1e-13)
    assert_close_scaled(state, a.state, 1e-13)
    np.testing.assert_array_equal(state[-1], state[-2])
