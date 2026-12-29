"""Chaboche material point against independent references and closed forms.

The references in ``_helpers/chaboche_reference.py`` are numpy codes written apart from
the production map: a 3x3 tensor backward Euler solved as one nonlinear system, a 3D
uniaxial-stress driver that solves its own lateral strains, and a 1D uniaxial integrator.
Continuum limits are checked with step refinement.
"""

import math
from itertools import pairwise

import numpy as np
import pytest
import taichi as ti
from _helpers import chaboche_reference as ref
from scipy.optimize import brentq

from ticonstit.registry import get_law
from ticonstit.user_law import (
    STATUS_CONVERGED,
    STATUS_DOMAIN_ERROR,
    STATUS_NONFINITE,
    STATUS_RETRY,
    UserLawError,
)
from ticonstit.user_law import driver as driver_module
from ticonstit.user_law.driver import (
    MaterialPointFailure,
    MaterialPoints,
    piecewise_linear,
    run_mixed_path,
    run_strain_path,
    run_uniaxial_stress,
    run_uniaxial_stress_controlled,
)
from ticonstit.user_law.j2_kinematic import J2KinematicLaw

CARD = ref.REFERENCE_CARD
MPA = 1.0e6


def resolve(card=CARD):
    return get_law("Chaboche").resolve(*card.as_card())


def card_with(**changes):
    values = {
        "E": CARD.E,
        "nu": CARD.nu,
        "sigma0": CARD.sigma0,
        "Q": CARD.Q,
        "b": CARD.b,
        "C": CARD.C,
        "gamma": CARD.gamma,
    }
    values.update(changes)
    return ref.Card(**values)


NONPROPORTIONAL = np.array(
    [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [4.0e-3, -1.0e-3, -1.0e-3, 0.0, 0.0, 0.0],
        [4.0e-3, -1.0e-3, -1.0e-3, 3.0e-3, 0.0, 1.0e-3],
        [-2.0e-3, 1.0e-3, 0.0, 0.0, 1.0e-3, 0.0],
    ]
)


@ti.data_oriented
class TrialProbe:
    """Calls ``correct_trial`` on one point."""

    def __init__(self, law, resolved):
        self.law = law
        self.sig = ti.Vector.field(6, ti.f64, shape=())
        self.state = ti.Vector.field(law.state_size, ti.f64, shape=())
        self.erow = ti.Vector.field(2, ti.f64, shape=())
        self.lrow = ti.Vector.field(law.law_row_size, ti.f64, shape=())
        self.out_sig = ti.Vector.field(6, ti.f64, shape=())
        self.out_state = ti.Vector.field(law.state_size, ti.f64, shape=())
        self.status = ti.field(ti.i32, shape=())
        self.dp = ti.field(ti.f64, shape=())
        self.residual = ti.field(ti.f64, shape=())
        self.iterations = ti.field(ti.i32, shape=())
        self.erow[None] = resolved.elastic_row
        self.lrow[None] = resolved.law_row

    @ti.kernel
    def _run(self):
        res, st = self.law.correct_trial(
            self.sig[None], self.state[None], ti.f64(1.0), self.erow[None], self.lrow[None]
        )
        self.out_sig[None] = res.sigma
        self.out_state[None] = st
        self.status[None] = res.status
        self.dp[None] = res.delta_p
        self.residual[None] = res.residual
        self.iterations[None] = res.iterations

    def __call__(self, sig_trial, state):
        self.sig[None] = list(map(float, sig_trial))
        self.state[None] = list(map(float, state))
        self._run()
        return (
            self.out_sig[None].to_numpy(),
            self.out_state[None].to_numpy(),
            int(self.status[None]),
            float(self.dp[None]),
        )


_PROBES: dict = {}


def _trial_probe(rows, max_iter=None):
    """A ``TrialProbe`` for the rows of ``rows``, compiled once per law structure."""
    from taichi.lang import impl

    n_back = (len(rows.law_row) - 3) // 2
    key = (n_back, max_iter)
    runtime = impl.get_runtime()
    cached = _PROBES.get(key)
    if cached is None or cached[0] is not runtime:
        law = (
            J2KinematicLaw(n_back)
            if max_iter is None
            else J2KinematicLaw(n_back, max_iter=max_iter)
        )
        cached = (runtime, TrialProbe(law, rows))
        _PROBES[key] = cached
    probe = cached[1]
    probe.erow[None] = rows.elastic_row
    probe.lrow[None] = rows.law_row
    return probe


def _first_order(errors):
    """Errors fall by about two for each halving of the step."""
    errors = np.abs(np.asarray(errors))
    ratios = errors[:-1] / errors[1:]
    return ratios


# Section 5 rows


def test_pure_shear_elastic():
    d = np.zeros((1, 6))
    d[0, 3] = 1.0e-4
    path = run_strain_path(resolve(), d)
    assert path.stress[-1, 3] / MPA == pytest.approx(15.3846153846, rel=1e-10)
    np.testing.assert_array_equal(path.stress[-1, [0, 1, 2, 4, 5]], 0.0)
    assert path.delta_p[0] == 0.0


def test_hydrostatic_step_keeps_p_and_backstresses():
    resolved = resolve()
    pre = np.diff(piecewise_linear(NONPROPORTIONAL[:3], 10), axis=0)
    unload = -0.2 * pre[-1:]  # strictly inside the surface
    hydro = np.array([[1.0e-3, 1.0e-3, 1.0e-3, 0.0, 0.0, 0.0]])
    path = run_strain_path(resolved, np.concatenate([pre, unload, hydro]))
    before, after = path.state[-2], path.state[-1]
    assert before[0] > 0.0 and np.max(np.abs(before[1:])) > 1.0e7
    np.testing.assert_array_equal(after, before)
    K = resolved.elastic_row[0]
    dsig = path.stress[-1] - path.stress[-2]
    np.testing.assert_allclose(dsig, [3.0 * K * 1.0e-3] * 3 + [0.0] * 3, rtol=1e-12, atol=1e-6)

    # From a point on the surface: the deviator does not move, so nothing flows either.
    on_surface = run_strain_path(resolved, np.concatenate([pre, hydro]))
    np.testing.assert_allclose(on_surface.state[-1], on_surface.state[-2], rtol=1e-12, atol=1e-9)
    assert on_surface.delta_p[-1] < 1.0e-14


def test_first_yield_uniaxial_stress_and_strain():
    resolved = resolve()
    # Uniaxial stress: elastic up to 200 MPa at eps = 1e-3, plastic right after.
    path = run_uniaxial_stress(resolved, [5.0e-4, 5.0e-4, 1.0e-6])
    assert path.stress[2, 0] / MPA == pytest.approx(200.0, rel=1e-10)
    assert path.delta_p[1] == 0.0 and path.delta_p[2] > 0.0
    # Uniaxial strain (lateral strains fixed): 350 MPa at eps = 1.3e-3.
    d = np.zeros((3, 6))
    d[:, 0] = [6.5e-4, 6.5e-4, 1.0e-6]
    strain = run_strain_path(resolved, d)
    assert strain.stress[2, 0] / MPA == pytest.approx(350.0, rel=1e-10)
    assert strain.delta_p[1] == 0.0 and strain.delta_p[2] > 0.0


def _monotonic_then_reverse(n_plastic):
    """Axial strain to the continuum p = 0.01 point, then unload until reverse yield."""
    s_end = ref.monotonic_stress(CARD, 0.01)
    eps_end = 0.01 + s_end / CARD.E
    inc = np.concatenate(
        [[1.0e-3 - 1.0e-9], np.full(n_plastic, (eps_end - 1.0e-3 + 1.0e-9) / n_plastic)]
    )
    # One elastic step to about -50 MPa, then fine steps through reverse yield.
    back = np.concatenate([[-(s_end + 50.0e6) / CARD.E], np.full(400, -1.0e-6)])
    return inc, back


@pytest.mark.slow
def test_monotonic_and_reverse_yield_converge_to_the_continuum():
    resolved = resolve()
    target, target_rev = 328.3009, -90.7316
    assert ref.monotonic_stress(CARD, 0.01) / MPA == pytest.approx(target, abs=5e-5)
    alpha_c = sum(
        c / g * (1 - math.exp(-g * 0.01)) for c, g in zip(CARD.C, CARD.gamma, strict=True)
    )
    assert (alpha_c - CARD.R(0.01)) / MPA == pytest.approx(target_rev, abs=5e-5)

    errs, errs_rev = [], []
    for n in (25, 50, 100, 200):
        inc, back = _monotonic_then_reverse(n)
        path = run_uniaxial_stress(resolved, np.concatenate([inc, back]))
        # Discrete agreement with the independent 1D reference, step for step.
        s1, _e1, p1, _a1 = ref.uniaxial_1d(CARD, np.concatenate([inc, back]))
        np.testing.assert_allclose(path.stress[:, 0], s1, rtol=1e-9, atol=1e-3)
        np.testing.assert_allclose(path.state[:, 0], p1, rtol=1e-9, atol=1e-15)
        k = inc.size
        errs.append(path.stress[k, 0] / MPA - target)
        # Discrete reverse yield from the state at the end of loading: sum alpha_i - R(p).
        alpha = 1.5 * (path.state_var("X1")[k, 0] + path.state_var("X2")[k, 0])
        rev_discrete = alpha - CARD.R(path.state[k, 0])
        # The unloading path yields there, to within one fine step (E * 1e-6 = 0.2 MPa).
        first = k + int(np.argmax(path.delta_p[k:] > 0.0))
        assert path.stress[first, 0] >= rev_discrete > path.stress[first, 0] - CARD.E * 1.0e-6
        assert first > k + 1
        errs_rev.append(rev_discrete / MPA - target_rev)
    print("monotonic error (MPa)", errs, "reverse yield error (MPa)", errs_rev)
    for e in (errs, errs_rev):
        ratios = _first_order(e)
        assert np.all(ratios > 1.7) and np.all(ratios < 2.3), (e, ratios)
        # Richardson extrapolation of the two finest runs.
        assert abs(2.0 * e[-1] - e[-2]) < 0.1 * abs(e[-1]), e
    assert abs(errs[-1]) < 0.05 and abs(errs_rev[-1]) < 0.05


def test_monotonic_path_matches_the_3d_reference_with_its_own_lateral_solve():
    inc = np.concatenate([[9.0e-4], np.full(15, 2.0e-4), np.full(5, -6.0e-4)])
    path = run_uniaxial_stress(resolve(), inc)
    s3, p3 = ref.uniaxial_stress_3d(CARD, inc)
    np.testing.assert_allclose(path.stress[:, 0], s3, rtol=1e-9, atol=1e-2)
    np.testing.assert_allclose(path.state[:, 0], p3, rtol=1e-10, atol=1e-15)
    np.testing.assert_allclose(path.stress[:, 1:], 0.0, atol=1e-2)


def test_backward_euler_equal_plastic_increments():
    resolved = resolve()
    probe = _trial_probe(resolved)
    G = resolved.elastic_row[1]
    C = np.array(CARD.C)
    gam = np.array(CARD.gamma)
    h, k_max = 1.0e-3, 12
    state = np.zeros(13)
    unit = np.array([1.0, -0.5, -0.5, 0.0, 0.0, 0.0])
    for k in range(1, k_max + 1):
        p_n = state[0]
        alpha_n = 1.5 * state[[1, 7]]
        a = 1.0 / (1.0 + gam * h)
        # Uniaxial trial stress that gives exactly delta_p = h.
        S = float(np.sum(a * (alpha_n + C * h)) + 3.0 * G * h + CARD.R(p_n + h))
        _sig, state, status, dp = probe(S * np.eye(1, 6, 0)[0], state)
        assert status == STATUS_CONVERGED
        assert dp == pytest.approx(h, rel=1e-11)
        expected = C / gam * (1.0 - (1.0 + gam * h) ** (-k))
        np.testing.assert_allclose(1.5 * state[[1, 7]], expected, rtol=1e-10)
        for i in range(2):
            np.testing.assert_allclose(
                state[1 + 6 * i : 7 + 6 * i], expected[i] / 1.5 * unit, rtol=1e-10, atol=1e-6
            )
    assert state[0] == pytest.approx(k_max * h, rel=1e-12)


@pytest.mark.slow
def test_stabilised_symmetric_cycle():
    resolved = resolve()
    a = 0.01
    sigma_a = (
        CARD.sigma0
        + CARD.Q
        + sum(c / g * math.tanh(g * a) for c, g in zip(CARD.C, CARD.gamma, strict=True))
    )
    eps_a = a + sigma_a / CARD.E
    cycles = 30
    errs = []
    for steps_per_cycle in (40, 80, 160):
        q = steps_per_cycle // 4
        pts = [0.0, eps_a] + [-eps_a, eps_a] * cycles
        total = np.concatenate(
            [np.linspace(pts[0], pts[1], q + 1)[1:]]
            + [np.linspace(x0, x1, 2 * q + 1)[1:] for x0, x1 in pairwise(pts[1:])]
        )
        path = run_uniaxial_stress(resolved, np.diff(np.concatenate([[0.0], total])))
        last = path.stress[-2 * steps_per_cycle :, 0]
        amp = 0.5 * (last.max() - last.min())
        errs.append(amp - sigma_a)
    print("cycle amplitude error (MPa)", np.array(errs) / MPA, "sigma_a", sigma_a / MPA)
    ratios = _first_order(errs)
    assert np.all(ratios > 1.7) and np.all(ratios < 2.3), (errs, ratios)
    assert abs(errs[-1]) / sigma_a < 5.0e-3, errs
    assert abs(2.0 * errs[-1] - errs[-2]) < 0.1 * abs(errs[-1]), errs


@pytest.mark.slow
def test_ratchetting_per_cycle():
    card = ref.Card(200.0e9, 0.3, 200.0e6, 0.0, 0.0, (10.0e9,), (100.0,))
    resolved = resolve(card)
    expected = math.log(1.5) / 100.0
    assert expected == pytest.approx(0.00405465, abs=5e-9)
    errs = []
    for m in (20, 40, 80):
        up = np.linspace(0.0, 260.0e6, m + 1)[1:]
        cycle = np.concatenate(
            [
                np.linspace(260.0e6, -220.0e6, 2 * m + 1)[1:],
                np.linspace(-220.0e6, 260.0e6, 2 * m + 1)[1:],
            ]
        )
        stress = np.concatenate([up, np.tile(cycle, 4)])
        path = run_uniaxial_stress_controlled(resolved, stress)
        _s, e1, _p, _a = ref.uniaxial_1d(
            card, np.diff(np.concatenate([[0.0], stress])), stress_control=True
        )
        np.testing.assert_allclose(path.strain[:, 0], e1, rtol=1e-8, atol=1e-13)
        peaks = path.strain[m :: 4 * m, 0]
        per_cycle = np.diff(peaks)
        assert np.ptp(per_cycle[1:]) < 1.0e-3 * expected  # stabilised
        errs.append(per_cycle[-1] - expected)
    print("ratchet per cycle error", errs, "expected", expected)
    ratios = _first_order(errs)
    assert np.all(ratios > 1.8) and np.all(ratios < 2.2), (errs, ratios)
    assert abs(errs[-1]) / expected < 0.05
    assert abs(2.0 * errs[-1] - errs[-2]) / expected < 2.0e-3, errs


def test_prager_single_step():
    card = ref.Card(200.0e9, 0.3, 200.0e6, 0.0, 0.0, (5.0e9, 20.0e9), (0.0, 0.0))
    resolved = resolve(card)
    probe = _trial_probe(resolved)
    G = resolved.elastic_row[1]
    X1 = np.array([20.0, -5.0, -15.0, 10.0, 0.0, 3.0]) * MPA
    X2 = np.array([-4.0, 8.0, -4.0, 0.0, 6.0, 0.0]) * MPA
    state = np.concatenate([[0.02], X1, X2])
    sig_tr = np.array([300.0, 50.0, -20.0, 80.0, -40.0, 25.0]) * MPA
    _sig, out, status, dp = probe(sig_tr, state)
    s_tr = sig_tr - sig_tr[:3].mean() * np.array([1, 1, 1, 0, 0, 0])
    xi = s_tr - X1 - X2
    metric = np.array([1, 1, 1, 2, 2, 2])
    q = math.sqrt(1.5 * np.sum(metric * xi * xi))
    expected = max(q - card.sigma0, 0.0) / (3.0 * G + sum(card.C))
    assert status == STATUS_CONVERGED
    assert expected > 1.0e-4
    assert dp == pytest.approx(expected, rel=1e-12)
    N = 1.5 * xi / q
    np.testing.assert_allclose(out[1:7], X1 + 2.0 / 3.0 * card.C[0] * dp * N, rtol=1e-12, atol=1e-3)
    np.testing.assert_allclose(out[7:], X2 + 2.0 / 3.0 * card.C[1] * dp * N, rtol=1e-12, atol=1e-3)


def test_zero_backstress_moduli_equal_the_voce_j2_route():
    from ticonstit.bricks.j2_small_strain import elastic_predictor, j2_newton_return
    from ticonstit.Stress_models.PlasticityModels import VoceHardeningModel

    card = card_with(C=(0.0, 0.0), gamma=(600.0, 10.0))
    resolved = resolve(card)
    d = np.diff(piecewise_linear(NONPROPORTIONAL, 10), axis=0)
    path = run_strain_path(resolved, d)

    voce = VoceHardeningModel(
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
    K, G = resolved.elastic_row
    C = np.zeros((6, 6))
    C[:3, :3] = K - 2.0 * G / 3.0
    C += np.diag([2.0 * G] * 6)
    Cf = ti.Matrix.field(6, 6, ti.f64, shape=())
    Cf[None] = C.tolist()
    sig = ti.Vector.field(6, ti.f64, shape=())
    peeq = ti.field(ti.f64, shape=())
    deps = ti.Vector.field(6, ti.f64, shape=())

    @ti.kernel
    def j2_step():
        s_tr_full, q_tr, s_tr = elastic_predictor(sig[None], Cf[None], deps[None])
        _dl, s_new, p_new, _ok = j2_newton_return(
            s_tr_full,
            q_tr,
            s_tr,
            Cf[None],
            G,
            peeq[None],
            1.0,
            0.0,
            1.0,
            voce,
            50,
            1.0e-6,
            30,
            1.0e-4,
        )
        sig[None] = s_new
        peeq[None] = p_new

    stress, ps = [np.zeros(6)], [0.0]
    for step in d:
        deps[None] = step.tolist()
        j2_step()
        stress.append(sig[None].to_numpy())
        ps.append(float(peeq[None]))
    np.testing.assert_allclose(path.stress, np.array(stress), rtol=1e-9, atol=1e-2)
    np.testing.assert_allclose(path.state[:, 0], ps, rtol=1e-9, atol=1e-15)
    np.testing.assert_array_equal(path.state[:, 1:], 0.0)


# Agreement with the 3D reference; one to four backstresses


@pytest.mark.parametrize("n_back", [1, 2, 3, 4])
def test_nonproportional_path_against_the_tensor_reference(n_back):
    C = (60.0e9, 2.0e9, 15.0e9, 0.5e9)[:n_back]
    gamma = (600.0, 10.0, 150.0, 50.0)[:n_back]  # every recovery term active
    card = card_with(C=C, gamma=gamma)
    resolved = resolve(card)
    assert resolved.state_size == (7, 13, 19, 25)[n_back - 1]
    d = np.diff(piecewise_linear(NONPROPORTIONAL, 8), axis=0)
    path = run_strain_path(resolved, d)
    s, p, X, w = ref.strain_path(card, d)
    scale = np.max(np.abs(s))
    assert np.max(np.abs(path.stress - s)) / scale < 1e-10
    np.testing.assert_allclose(path.state[:, 0], p, rtol=1e-10, atol=1e-15)
    for i in range(n_back):
        np.testing.assert_allclose(
            path.state_var(f"X{i + 1}"), X[:, i], rtol=1e-9, atol=1e-6 * scale * 1e-3
        )
    np.testing.assert_allclose(path.plastic_work, w, rtol=1e-9, atol=1e-6)
    assert np.all(path.iterations <= 12)
    assert np.all(path.residual <= 1.0e-12)


def test_plastic_work_is_signed():
    # A backstress larger than the radius: reverse flow starts at positive stress.
    card = ref.Card(200.0e9, 0.3, 200.0e6, 0.0, 0.0, (60.0e9,), (200.0,))
    inc = np.concatenate([np.full(40, 5.0e-4), np.full(30, -1.0e-4)])
    path = run_uniaxial_stress(resolve(card), inc)
    reverse = np.flatnonzero((path.delta_p > 0.0) & (np.diff(path.strain[:, 0]) < 0.0))
    assert reverse.size
    first = reverse[0]
    assert path.stress[first + 1, 0] > 0.0
    assert path.plastic_work[first] < 0.0
    _s, _p, _X, w = ref.strain_path(card, np.diff(path.strain, axis=0))
    np.testing.assert_allclose(path.plastic_work, w, rtol=1e-8, atol=1e-3)


# Batches, failures, values


def test_two_instances_with_different_values_in_one_batch():
    card_b = card_with(sigma0=150.0e6, Q=40.0e6, b=25.0, C=(20.0e9, 4.0e9), gamma=(300.0, 0.0))
    ra, rb = resolve(), resolve(card_b)
    assert ra.structure == rb.structure
    points = MaterialPoints([ra, rb])
    d = np.diff(piecewise_linear(NONPROPORTIONAL, 6), axis=0)
    out = []
    for step in d:
        res = points.step(step)
        assert res.accepted
        out.append(res.sigma)
    out = np.array(out)
    for i, card in enumerate((CARD, card_b)):
        s, _p, _X, _w = ref.strain_path(card, d)
        assert np.max(np.abs(out[:, i] - s[1:])) / np.max(np.abs(s)) < 1e-10
    assert np.max(np.abs(out[:, 0] - out[:, 1])) > 10.0 * MPA


def _preloaded_batch(n=3):
    points = MaterialPoints([resolve()] * n)
    for step in np.diff(piecewise_linear(NONPROPORTIONAL[:3], 5), axis=0):
        assert points.step(step).accepted
    return points


def test_one_failing_point_commits_nothing():
    points = _preloaded_batch()
    sig0, st0 = points.committed_stress, points.committed_state
    d = np.tile([1.0e-3, 0.0, 0.0, 0.0, 0.0, 0.0], (3, 1))
    d[1, 2] = math.nan
    res = points.step(d)
    assert not res.accepted
    assert list(res.status) == [STATUS_CONVERGED, STATUS_NONFINITE, STATUS_CONVERGED]
    assert np.all(np.isfinite(res.sigma)) and np.all(np.isfinite(res.state))
    np.testing.assert_array_equal(res.state[1], st0[1])
    np.testing.assert_array_equal(res.sigma[1], sig0[1])
    assert res.delta_p[1] == 0.0 and res.plastic_work[1] == 0.0
    np.testing.assert_array_equal(points.committed_stress, sig0)
    np.testing.assert_array_equal(points.committed_state, st0)


def test_commit_row_commits_only_a_current_converged_trial_of_the_private_batch():
    d = np.array([1.0e-3, 0.0, 0.0, 0.0, 0.0, 0.0])
    public = _preloaded_batch(3)
    public.evaluate(d)
    with pytest.raises(ValueError, match="private"):
        public.commit_row(public.last_trial_row())

    points = driver_module._path_points(resolve(), 3, None)
    sig0, st0 = points.committed_stress, points.committed_state
    # Never evaluated: the packed buffer is still zero, which reads as converged.
    with pytest.raises(ValueError, match="no trial"):
        points.commit_row(points.last_trial_row())
    bad = np.tile(d, (3, 1))
    bad[0, 2] = math.nan
    points.evaluate(bad)
    with pytest.raises(ValueError, match="converged"):
        points.commit_row(points.last_trial_row())
    changes = (
        points.reset,
        lambda: points.set_state(sig0, st0),
        lambda: points.set_rows(0, resolve()),
        lambda: points.set_all_rows(resolve()),
        lambda: points.step(d),
    )
    for change in changes:
        points.evaluate(d)
        row = points.last_trial_row()
        change()
        with pytest.raises(ValueError, match="no trial"):
            points.commit_row(row)
    points.reset()
    sig0, st0 = points.committed_stress, points.committed_state
    points.evaluate(d)
    row = points.last_trial_row()
    tampered = row.copy()
    tampered[0] *= 2.0
    with pytest.raises(ValueError, match="unchanged"):
        points.commit_row(tampered)
    np.testing.assert_array_equal(points.committed_stress, sig0)
    np.testing.assert_array_equal(points.committed_state, st0)
    result = points.commit_row(row)
    np.testing.assert_array_equal(points.committed_stress, np.tile(result.sigma[0], (3, 1)))
    with pytest.raises(ValueError, match="no trial"):
        points.commit_row(row)


def test_repeated_evaluation_and_a_rejected_step_leave_the_committed_state():
    points = _preloaded_batch(2)
    sig0, st0 = points.committed_stress, points.committed_state
    d = np.array([2.0e-3, -1.0e-3, 0.0, 5.0e-4, 0.0, 0.0])
    first = points.evaluate(d)
    second = points.evaluate(d)
    assert first.accepted and np.any(first.delta_p > 0.0)
    np.testing.assert_array_equal(first.sigma, second.sigma)
    np.testing.assert_array_equal(first.state, second.state)
    np.testing.assert_array_equal(points.committed_state, st0)
    np.testing.assert_array_equal(points.committed_stress, sig0)
    committed = points.step(d)
    np.testing.assert_array_equal(committed.state, first.state)
    np.testing.assert_array_equal(points.committed_state, first.state)


def test_domain_error_and_retry_statuses():
    resolved = resolve()
    probe = _trial_probe(resolved)
    sig_tr = np.array([400.0, 0.0, 0.0, 0.0, 0.0, 0.0]) * MPA
    state = np.zeros(13)

    probe.erow[None] = [resolved.elastic_row[0], -1.0]
    sig, out, status, dp = probe(sig_tr, state)
    assert status == STATUS_DOMAIN_ERROR
    np.testing.assert_array_equal(out, state)
    np.testing.assert_array_equal(sig, sig_tr)
    assert dp == 0.0
    probe.erow[None] = resolved.elastic_row

    state_neg = state.copy()
    state_neg[0] = -1.0e-3
    assert probe(sig_tr, state_neg)[2] == STATUS_DOMAIN_ERROR

    state_inf = state.copy()
    state_inf[3] = math.inf
    sig, out, status, _dp = probe(sig_tr, state_inf)
    assert status == STATUS_NONFINITE
    assert np.all(np.isfinite(out)) and np.all(np.isfinite(sig))


def test_driver_raises_on_failure_and_names_the_status():
    d = np.zeros((2, 6))
    d[1, 0] = math.inf
    with pytest.raises(MaterialPointFailure, match="nonfinite"):
        run_strain_path(resolve(), d)


def test_changing_values_reuses_the_kernel_in_process():
    points = MaterialPoints(resolve())
    kernel = MaterialPoints._trial_kernel
    d = np.array([3.0e-3, 0.0, 0.0, 0.0, 0.0, 0.0])
    a = points.evaluate(d).sigma[0]
    n_compiled = len(kernel._primal.compiled_kernels)
    points.set_rows(0, resolve(card_with(sigma0=250.0e6, C=(30.0e9, 1.0e9))))
    b = points.evaluate(d).sigma[0]
    assert not np.allclose(a, b)
    assert len(kernel._primal.compiled_kernels) == n_compiled


@pytest.mark.slow
def test_changing_values_adds_no_kernel_to_the_offline_cache(tmp_path):
    from _helpers.offline_cache import assert_offline_cache_hit

    def build_and_run(sigma0):
        resolved = resolve(card_with(sigma0=sigma0, C=(60.0e9, 2.0e9 + sigma0 / 1.0e3)))
        points = MaterialPoints(resolved)
        return points.step([3.0e-3, -1.0e-3, 0.0, 1.0e-3, 0.0, 0.0]).sigma

    assert_offline_cache_hit(build_and_run, 200.0e6, 260.0e6, tmp_path)


def test_f64_only():
    resolved = resolve()
    with pytest.raises(UserLawError, match="f64"):
        get_law("Chaboche").build(resolved, ti.f32)
    with pytest.raises(ValueError, match="f64"):
        J2KinematicLaw(2, ti.f32)
    with pytest.raises(ValueError, match="n_back"):
        J2KinematicLaw(5)


def test_batch_needs_one_structure():
    one = resolve(card_with(C=(1.0e9,), gamma=(10.0,)))
    with pytest.raises(UserLawError, match="one structure"):
        MaterialPoints([resolve(), one])


# Review findings: convergence, bracket, magnitudes


def _probe(card):
    resolved = resolve(card)
    return _trial_probe(resolved), resolved


def _uniaxial_state(alphas):
    """State with axial backstresses ``alphas`` (``X_xx = 2/3 alpha``) and p = 0."""
    unit = np.array([2.0 / 3.0, -1.0 / 3.0, -1.0 / 3.0, 0.0, 0.0, 0.0])
    return np.concatenate([[0.0], *[a * unit for a in alphas]])


def _check_backward_euler(card, sig_tr, state_n, sig, state, dp, rtol=1e-10):
    """The returned point satisfies the tensor backward-Euler equations (independent check)."""
    n = len(card.C)
    Xn = [ref.to_tensor(state_n[1 + 6 * i : 7 + 6 * i]) for i in range(n)]
    X = [ref.to_tensor(state[1 + 6 * i : 7 + 6 * i]) for i in range(n)]
    eta = ref.dev(ref.to_tensor(sig)) - sum(X)
    q = math.sqrt(1.5 * np.sum(eta * eta))
    scale = max(q, card.R(state_n[0]))
    assert abs(q - card.R(state_n[0] + dp)) <= rtol * scale
    for i in range(n):
        lhs = X[i] * (1.0 + card.gamma[i] * dp)
        rhs = Xn[i] + card.C[i] * dp * eta / q
        assert np.max(np.abs(lhs - rhs)) <= rtol * max(scale, np.max(np.abs(rhs)))
    sig_expected = ref.to_tensor(sig_tr) - 3.0 * card.G * dp * eta / q
    assert np.max(np.abs(ref.to_tensor(sig) - sig_expected)) <= rtol * np.max(np.abs(sig_tr))
    assert state[0] == pytest.approx(state_n[0] + dp, rel=1e-14)


def test_large_voce_modulus_converges_to_the_tolerance():
    # Q b p is tiny against Q: 1 - exp(-b p) cancels unless it is evaluated as expm1.
    card = ref.Card(208.0e9, 0.3, 200.0e6, 1.0e16, 1.0e-5, (0.0,), (0.0,))
    probe, _ = _probe(card)
    sig_tr = np.array([400.0, -200.0, -200.0, 0.0, 0.0, 0.0]) * MPA
    _sig, out, status, dp = probe(sig_tr, np.zeros(7))
    assert status == STATUS_CONVERGED
    assert float(probe.residual[None]) <= 1.0e-12
    q_tr = 600.0 * MPA

    def f(x):
        return q_tr - 3.0 * card.G * x - card.sigma0 + card.Q * math.expm1(-card.b * x)

    x_ref = brentq(f, 0.0, q_tr / (3.0 * card.G), xtol=1e-30, rtol=1e-15)
    assert dp == pytest.approx(x_ref, rel=1e-11)
    assert out[0] == pytest.approx(x_ref, rel=1e-11)


def test_intermediate_zero_direction_does_not_abandon_the_root():
    # The midpoint passes through q ~ 0 at x ~ 1e-3; the root is at 6.88735e-5.
    card = ref.Card(
        208.0e9, 0.3, 78.963940129e6, 0.0, 0.0, (631.711521032e9, 1416.360639335e9), (1000.0, 1.0e6)
    )
    probe, _ = _probe(card)
    state_n = _uniaxial_state([315.855760516e6, 1.414945694e6])
    sig_tr = np.array([157.929293790e6, 0.0, 0.0, 0.0, 0.0, 0.0])
    sig, out, status, dp = probe(sig_tr, state_n)
    assert status == STATUS_CONVERGED
    assert dp == pytest.approx(6.88735e-5, rel=1e-5)
    _check_backward_euler(card, sig_tr, state_n, sig, out, dp)


def test_oversaturated_backstress_finds_the_bracketed_root():
    # D < 0 at the first iterate; the bracket still holds the root at 0.03220466.
    probe, _ = _probe(CARD)
    X = np.array([1.0, -0.5, -0.5, 0.0, 0.0, 0.0]) * 4.0e9 * 2.0 / 3.0
    state_n = np.concatenate([[0.0], X, np.zeros(6)])
    sig, out, status, dp = probe(2.0 * X, state_n)
    assert status == STATUS_CONVERGED
    assert dp == pytest.approx(0.03220466, rel=1e-6)
    _check_backward_euler(CARD, 2.0 * X, state_n, sig, out, dp)


def test_exhausted_iterations_return_retry_and_the_old_state():
    resolved = resolve()
    probe = _trial_probe(resolved, max_iter=2)
    state_n = _uniaxial_state([80.0e6, 15.0e6])
    state_n[0] = 0.004
    sig_tr = np.array([900.0, -100.0, 50.0, 120.0, -60.0, 30.0]) * MPA
    sig, out, status, dp = probe(sig_tr, state_n)
    assert status == STATUS_RETRY
    np.testing.assert_array_equal(out, state_n)
    np.testing.assert_array_equal(sig, sig_tr)
    assert dp == 0.0
    # The same point converges with the default budget.
    full = _trial_probe(resolved)
    assert full(sig_tr, state_n)[2] == STATUS_CONVERGED


@pytest.mark.parametrize("factor", [1.0e150, 1.0e-188])
def test_extreme_magnitudes_scale_exactly(factor):
    """Scaling every stress-like quantity by a factor scales the answer; p is unchanged."""
    base = card_with(C=(60.0e9, 2.0e9), gamma=(600.0, 10.0))
    scaled = card_with(
        E=CARD.E * factor,
        sigma0=CARD.sigma0 * factor,
        Q=CARD.Q * factor,
        C=tuple(c * factor for c in base.C),
        gamma=base.gamma,
    )
    state_n = np.concatenate(
        [
            [0.003],
            np.array([40.0, -10.0, -30.0, 15.0, 0.0, 5.0]) * MPA,
            np.array([5.0, 2.0, -7.0, 0.0, 3.0, 0.0]) * MPA,
        ]
    )
    sig_tr = np.array([450.0, -150.0, -100.0, 120.0, -40.0, 60.0]) * MPA
    probe_b, _ = _probe(base)
    sig_b, out_b, status_b, dp_b = probe_b(sig_tr, state_n)
    probe_s, _ = _probe(scaled)
    state_s = state_n * factor
    state_s[0] = state_n[0]
    sig_s, out_s, status_s, dp_s = probe_s(sig_tr * factor, state_s)
    assert status_b == STATUS_CONVERGED and status_s == STATUS_CONVERGED
    assert dp_b > 0.0
    assert dp_s == pytest.approx(dp_b, rel=1e-12)
    np.testing.assert_allclose(
        sig_s / factor, sig_b, rtol=1e-12, atol=1e-12 * np.max(np.abs(sig_b))
    )
    np.testing.assert_allclose(
        out_s[1:] / factor, out_b[1:], rtol=1e-12, atol=1e-12 * np.max(np.abs(out_b[1:]))
    )
    assert float(probe_s.residual[None]) <= 1.0e-12


def test_overflowing_deviator_is_nonfinite_not_elastic():
    probe, _ = _probe(CARD)
    sig_tr = np.array([1.0e300, -1.0e300, 0.0, 0.0, 0.0, 0.0])
    sig, out, status, dp = probe(sig_tr, np.zeros(13))
    assert status == STATUS_NONFINITE
    assert np.all(np.isfinite(sig)) and np.all(np.isfinite(out))
    assert dp == 0.0


@ti.data_oriented
class ResidualProbe:
    """Evaluates the scalar residual f and slope D of the return map at given x."""

    def __init__(self, law, resolved, n_x):
        self.law = law
        self.s_tr = ti.Vector.field(6, ti.f64, shape=())
        self.state = ti.Vector.field(law.state_size, ti.f64, shape=())
        self.erow = ti.Vector.field(2, ti.f64, shape=())
        self.lrow = ti.Vector.field(law.law_row_size, ti.f64, shape=())
        self.x = ti.field(ti.f64, shape=n_x)
        self.f = ti.field(ti.f64, shape=n_x)
        self.D = ti.field(ti.f64, shape=n_x)
        self.erow[None] = resolved.elastic_row
        self.lrow[None] = resolved.law_row

    @ti.kernel
    def _run(self):
        for i in self.x:
            ev = self.law.scalar_residual(
                self.x[i], self.s_tr[None], self.state[None], self.erow[None], self.lrow[None]
            )
            self.f[i] = ev.f
            self.D[i] = ev.D

    def __call__(self, s_tr, state, xs):
        self.s_tr[None] = list(map(float, s_tr))
        self.state[None] = list(map(float, state))
        self.x.from_numpy(np.asarray(xs, dtype=np.float64))
        self._run()
        return self.f.to_numpy(), self.D.to_numpy()


def test_slope_D_is_the_derivative_of_f_on_a_nonproportional_state():
    card = card_with(C=(60.0e9, 2.0e9), gamma=(600.0, 10.0))
    resolved = resolve(card)
    law = get_law("Chaboche").build(resolved, ti.f64)
    X1 = np.array([60.0, -20.0, -40.0, 30.0, 0.0, -10.0]) * MPA
    X2 = np.array([-10.0, 25.0, -15.0, 0.0, 20.0, 5.0]) * MPA
    state = np.concatenate([[0.01], X1, X2])
    sig_tr = np.array([300.0, -50.0, 20.0, 150.0, -60.0, 90.0]) * MPA
    s_tr = sig_tr - sig_tr[:3].mean() * np.array([1, 1, 1, 0, 0, 0])
    x0, h = 2.0e-4, 1.0e-9
    xs = np.array([x0, x0 - h, x0 + h, x0 - 2 * h, x0 + 2 * h])
    probe = ResidualProbe(law, resolved, xs.size)
    f, D = probe(s_tr, state, xs)
    # Fourth-order central difference of f.
    df = (-f[4] + 8.0 * f[2] - 8.0 * f[1] + f[3]) / (12.0 * h)
    assert -df == pytest.approx(D[0], rel=1e-7)

    # The N:Y term, computed here independently, is far above the tolerance.
    metric = np.array([1, 1, 1, 2, 2, 2])
    a = 1.0 / (1.0 + np.array(card.gamma) * x0)
    xi = s_tr - a[0] * X1 - a[1] * X2
    q = math.sqrt(1.5 * np.sum(metric * xi * xi))
    N = 1.5 * xi / q
    Y = card.gamma[0] * a[0] ** 2 * X1 + card.gamma[1] * a[1] ** 2 * X2
    assert abs(np.sum(metric * N * Y)) > 1.0e-4 * D[0]


# Review findings: mixed control


def test_stress_controlled_unloading_to_zero():
    path = run_uniaxial_stress_controlled(resolve(), [50.0e6, 100.0e6, 0.0])
    assert path.stress[-1, 0] == pytest.approx(0.0, abs=1.0e-3)
    np.testing.assert_allclose(path.strain[:, 0], [0.0, 2.5e-4, 5.0e-4, 0.0], atol=1e-15)
    # Unloading after plastic flow as well.
    path = run_uniaxial_stress_controlled(resolve(), [150.0e6, 260.0e6, 100.0e6, 0.0])
    _s, e1, _p, _a = ref.uniaxial_1d(
        CARD, np.diff([0.0, 150.0e6, 260.0e6, 100.0e6, 0.0]), stress_control=True
    )
    np.testing.assert_allclose(path.strain[:, 0], e1, rtol=1e-9, atol=1e-15)
    assert path.stress[-1, 0] == pytest.approx(0.0, abs=1.0e-3)


def test_unused_targets_do_not_change_the_answer():
    d = np.array([[5.0e-3, 0.0, 0.0, 0.0, 0.0, 0.0]])
    mask = [False, True, True, True, True, True]
    targets = np.zeros((1, 6))
    plain = run_mixed_path(resolve(), d, targets, mask)
    targets[0, 0] = 1.0e19
    wild = run_mixed_path(resolve(), d, targets, mask)
    np.testing.assert_array_equal(wild.stress, plain.stress)
    np.testing.assert_array_equal(wild.strain, plain.strain)
    assert np.max(np.abs(wild.stress[-1, 1:])) < 1.0e-1


def test_convergence_is_checked_after_the_last_correction():
    d = np.array([[2.0e-3, 0.0, 0.0, 0.0, 0.0, 0.0]])
    mask = [False, True, True, True, True, True]
    path = run_mixed_path(resolve(), d, np.zeros((1, 6)), mask)
    k = int(path.solver_iterations[0])
    assert k >= 1
    again = run_mixed_path(resolve(), d, np.zeros((1, 6)), mask, max_iter=k)
    np.testing.assert_array_equal(again.stress, path.stress)
    if k > 1:
        with pytest.raises(MaterialPointFailure, match="did not converge"):
            run_mixed_path(resolve(), d, np.zeros((1, 6)), mask, max_iter=k - 1)


def test_failed_line_search_is_reported(monkeypatch):
    real = driver_module._mixed_residual
    calls = {"n": 0}

    def no_descent(points, d, free, target, dt, step, scale_floor):
        r, J, scale = real(points, d, free, target, dt, step, scale_floor)
        calls["n"] += 1
        if calls["n"] > 1:  # every trial point is worse than the start
            r = r + 1.0e9
        return r, J, scale

    monkeypatch.setattr(driver_module, "_mixed_residual", no_descent)
    with pytest.raises(MaterialPointFailure, match="line search"):
        run_uniaxial_stress(resolve(), [2.0e-3])


# default_fp = f32 runtime


def test_law_and_driver_stay_f64_under_default_fp_f32():
    import json
    import os
    import subprocess
    import sys

    d = np.diff(piecewise_linear(NONPROPORTIONAL, 4), axis=0)
    code = (
        "import json, sys, numpy as np, taichi as ti\n"
        "ti.init(arch=ti.cpu, default_fp=ti.f32, offline_cache=False, log_level=ti.ERROR)\n"
        "from ticonstit.registry import get_law\n"
        "from ticonstit.user_law.driver import run_strain_path, run_uniaxial_stress\n"
        f"card = {CARD.as_card()!r}\n"
        "r = get_law('Chaboche').resolve(*card)\n"
        f"d = np.array({d.tolist()!r})\n"
        "a = run_strain_path(r, d)\n"
        "b = run_uniaxial_stress(r, [1.0e-3, 2.0e-3, 2.0e-3])\n"
        "print(json.dumps([a.stress.tolist(), a.state.tolist(), b.stress.tolist()]))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
        env=dict(os.environ),
    )
    assert out.returncode == 0, out.stderr[-3000:]
    stress, state, uni = (np.array(v) for v in json.loads(out.stdout.strip().splitlines()[-1]))
    a = run_strain_path(resolve(), d)
    b = run_uniaxial_stress(resolve(), [1.0e-3, 2.0e-3, 2.0e-3])
    np.testing.assert_allclose(stress, a.stress, rtol=1e-13, atol=1e-6)
    np.testing.assert_allclose(state, a.state, rtol=1e-13, atol=1e-9)
    np.testing.assert_allclose(uni, b.stress, rtol=1e-12, atol=1e-3)


def test_zero_direction_at_the_first_midpoint_is_bisected_through():
    """D < 0 at x = 0 forces a midpoint step, and the trial is chosen so that the midpoint
    has no direction (q ~ 1e-16 of the scale). The single root is at x ~ 2.119e-3."""
    G = 80.0e9
    card = ref.Card(208.0e9, 0.3, 100.0e6, 0.0, 0.0, (60.0e9, 10.0e9), (1.0e5, 200.0))
    a1, a2 = 1000.0e6, -2000.0e6

    def xi(x, S):
        return S - a1 / (1.0 + card.gamma[0] * x) - a2 / (1.0 + card.gamma[1] * x)

    def mid(S):
        return 0.5 * (abs(S) + abs(a1) + abs(a2)) / (3.0 * G)

    S = brentq(lambda S: xi(mid(S), S), -2.9e9, 0.9e9, xtol=1e-7)
    assert abs(xi(mid(S), S)) < 1.0e-14 * abs(S)
    assert 3.0 * G + sum(card.C) - (card.gamma[0] * a1 + card.gamma[1] * a2) < 0.0  # D(0)
    probe, _ = _probe(card)
    state_n = _uniaxial_state([a1, a2])
    sig_tr = np.array([S, 0.0, 0.0, 0.0, 0.0, 0.0])
    sig, out, status, dp = probe(sig_tr, state_n)
    assert status == STATUS_CONVERGED
    assert dp == pytest.approx(2.11901e-3, rel=1e-4)
    _check_backward_euler(card, sig_tr, state_n, sig, out, dp)


# Edge cases: magnitudes, slopes and budgets


def test_lost_correction_returns_retry_not_a_point_off_the_surface():
    # A trial 1e15 Pa against a 300 MPa radius: f converges, but the rebuilt stress and
    # backstresses lose the correction to cancellation. 1e12 Pa still returns a point.
    probe, _ = _probe(CARD)
    for magnitude, expected in ((1.0e12, STATUS_CONVERGED), (1.0e15, STATUS_RETRY)):
        sig_tr = magnitude * np.array([1.0, -0.5, -0.5, 0.0, 0.0, 0.0])
        sig, out, status, dp = probe(sig_tr, np.zeros(13))
        assert status == expected, magnitude
        if expected == STATUS_RETRY:
            np.testing.assert_array_equal(out, np.zeros(13))
            np.testing.assert_array_equal(sig, sig_tr)
            assert dp == 0.0


def test_subnormal_direction_is_bisected_not_overflowed():
    # The midpoint regression scaled by 1e-302: q passes ~1.5e-309, where 1.5 / q overflows.
    f = 1.0e-302
    G = 80.0e9
    a1, a2 = 1000.0e6, -2000.0e6

    def xi(x, S):
        return S - a1 / (1.0 + 1.0e5 * x) - a2 / (1.0 + 200.0 * x)

    def mid(S):
        return 0.5 * (abs(S) + abs(a1) + abs(a2)) / (3.0 * G)

    S = brentq(lambda S: xi(mid(S), S), -2.9e9, 0.9e9, xtol=1e-7)
    card = ref.Card(
        208.0e9 * f, 0.3, 100.0e6 * f, 0.0, 0.0, (60.0e9 * f, 10.0e9 * f), (1.0e5, 200.0)
    )
    probe, _ = _probe(card)
    _sig, _out, status, dp = probe(
        np.array([S * f, 0.0, 0.0, 0.0, 0.0, 0.0]), _uniaxial_state([a1 * f, a2 * f])
    )
    assert status == STATUS_CONVERGED
    assert dp == pytest.approx(2.11901e-3, rel=1e-4)


def test_nonfinite_slope_falls_back_to_bisection():
    # gamma * X overflows in Y at x = 0, so D = -inf while f is finite.
    card = ref.Card(200.0e9, 0.3, 200.0e6, 0.0, 0.0, (1.0e9,), (1.0e299,))
    probe, _ = _probe(card)
    state_n = _uniaxial_state([1.0e10])
    sig_tr = np.array([1.5e10, 0.0, 0.0, 0.0, 0.0, 0.0])
    _sig, _out, status, dp = probe(sig_tr, state_n)
    assert status == STATUS_CONVERGED
    # X1 is wiped out at once, so dp solves q(s_tr) - 3 G dp = sigma0.
    assert dp == pytest.approx((1.5e10 - 200.0e6) / (3.0 * card.G), rel=1e-9)


class _Rows:
    def __init__(self, elastic_row, law_row):
        self.elastic_row = elastic_row
        self.law_row = law_row


def test_voce_slope_has_no_inf_times_zero():
    # Q * b = 1e310 overflows while exp(-b p) = 0: the slope is 0, not NaN.
    rows = _Rows((1.0e150, 1.0e150), (200.0e6, 1.0e200, 1.0e110, 0.0, 0.0))
    probe = _trial_probe(rows)
    _sig, _out, status, dp = probe(np.array([3.0e200, 0.0, 0.0, 0.0, 0.0, 0.0]), [1.0] + [0.0] * 6)
    assert status == STATUS_CONVERGED
    assert dp == pytest.approx((3.0e200 - 1.0e200) / 3.0e150, rel=1e-9)


@pytest.mark.parametrize("max_iter", [1, 2, 3])
def test_evaluations_never_exceed_max_iter(max_iter):
    # The bracket collapses at once (upper ~ 1e-320), which used to add an evaluation.
    rows = _Rows((1.0e20, 1.0e20), (1.0e-300, 0.0, 0.0, 0.0, 0.0))
    probe = _trial_probe(rows, max_iter=max_iter)
    probe(np.array([2.0e-300, 0.0, 0.0, 0.0, 0.0, 0.0]), np.zeros(7))
    assert 1 <= int(probe.iterations[None]) <= max_iter


@pytest.mark.parametrize("factor", [1.0e150, 1.0e-188])
def test_mixed_control_is_scale_invariant(factor):
    base = run_uniaxial_stress(resolve(), [5.0e-3])
    scaled_card = card_with(
        E=CARD.E * factor,
        sigma0=CARD.sigma0 * factor,
        Q=CARD.Q * factor,
        C=tuple(c * factor for c in CARD.C),
    )
    scaled = run_uniaxial_stress(resolve(scaled_card), [5.0e-3])
    np.testing.assert_allclose(scaled.stress[-1, 0] / factor, base.stress[-1, 0], rtol=1e-10)
    assert scaled.state[-1, 0] == pytest.approx(base.state[-1, 0], rel=1e-10)


def test_rejected_trial_in_the_line_search_halves_the_step(monkeypatch):
    real = driver_module._mixed_residual
    calls = {"n": 0}

    def first_trial_rejected(points, d, free, target, dt, step, scale_floor):
        calls["n"] += 1
        if calls["n"] == 2:  # the full Newton step of the first correction
            raise MaterialPointFailure("step 0: law returned status ['retry']", np.ones(6))
        return real(points, d, free, target, dt, step, scale_floor)

    monkeypatch.setattr(driver_module, "_mixed_residual", first_trial_rejected)
    path = run_uniaxial_stress(resolve(), [2.0e-3])
    monkeypatch.setattr(driver_module, "_mixed_residual", real)
    plain = run_uniaxial_stress(resolve(), [2.0e-3])
    assert calls["n"] > 2
    # Both stop within the solve tolerance, 1e-10 of the stress.
    np.testing.assert_allclose(path.stress[-1], plain.stress[-1], rtol=0, atol=1e-10 * 3.0e8)


# Built law


def test_build_returns_a_law_that_carries_its_resolved_description():
    from ticonstit.user_law import CONTRACT
    from ticonstit.user_law.device import LawInput, LawResult, UserLaw

    resolved = resolve()
    law = get_law("Chaboche").build(resolved, ti.f64)
    assert isinstance(law, UserLaw)
    assert law.contract == CONTRACT
    assert law.resolved is resolved
    assert law.wave_speed_bound == resolved.wave_speed_bound
    assert law.rho == resolved.rho
    assert (law.state_size, law.law_row_size) == (13, 7)
    # The law module re-exports the contract's structs; it defines none of its own.
    from ticonstit.user_law import j2_kinematic

    assert j2_kinematic.LawInput is LawInput and j2_kinematic.LawResult is LawResult
    with pytest.raises(AttributeError, match=r"spec\.build"):
        _ = J2KinematicLaw(2).wave_speed_bound
    with pytest.raises(ValueError, match="13 state values"):
        J2KinematicLaw(1).bind(resolved)
