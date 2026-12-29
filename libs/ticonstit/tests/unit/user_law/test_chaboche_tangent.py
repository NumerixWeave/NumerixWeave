"""Consistent tangent of the Chaboche law.

``C_alg`` from ``update_with_tangent`` is checked against fourth-order central
differences of ``update`` and against an independent 3x3-tensor code that differentiates
the full backward-Euler system by complex step (``_helpers/chaboche_tangent_reference``).
"""

from itertools import pairwise

import numpy as np
import pytest
import taichi as ti
from _helpers import chaboche_reference as ref
from _helpers import chaboche_tangent_reference as tref

from ticonstit.registry import get_law
from ticonstit.user_law import (
    STATUS_CONVERGED,
    STATUS_DOMAIN_ERROR,
    STATUS_NONFINITE,
    STATUS_RETRY,
)
from ticonstit.user_law.driver import (
    MaterialPoints,
    piecewise_linear,
    run_strain_path,
    run_uniaxial_stress,
    run_uniaxial_stress_controlled,
)
from ticonstit.user_law.j2_kinematic import J2KinematicLaw

CARD = ref.REFERENCE_CARD
M = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
_C4 = (60.0e9, 2.0e9, 15.0e9, 0.5e9)
_G4 = (600.0, 10.0, 150.0, 50.0)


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


def resolve(card=CARD):
    return get_law("Chaboche").resolve(*card.as_card())


def elastic_matrix(resolved):
    K, G = resolved.elastic_row
    C = np.zeros((6, 6))
    C[:3, :3] = K - 2.0 * G / 3.0
    C += np.diag([2.0 * G] * 6)
    return C


UNIAXIAL = np.array([2.0e-3, -1.0e-3, -1.0e-3, 0.0, 0.0, 0.0])
NONPROP_PRELOAD = np.array(
    [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [4.0e-3, -1.0e-3, -1.0e-3, 0.0, 0.0, 0.0],
        [4.0e-3, -1.0e-3, -1.0e-3, 3.0e-3, 0.0, 1.0e-3],
    ]
)
NONPROP_STEP = np.array([0.0, 5.0e-4, -5.0e-4, 1.0e-3, -5.0e-4, 5.0e-4])
_DIR = np.array([1.0, -0.5, -0.5, 0.3, 0.0, 0.0])


def _just_yield_step(resolved, excess):
    """A step from the virgin state whose trial stress exceeds sigma0 by ``excess``."""
    _K, G = resolved.elastic_row
    q_dir = np.sqrt(1.5 * _DIR @ M @ _DIR)
    return _DIR * CARD.sigma0 * (1.0 + excess) / (2.0 * G * q_dir)


def _case(name):
    """``(card, preload increments, step, h)``: the point is preloaded along a strain path,
    then ``step`` is the differentiated increment; ``h`` the difference step."""
    if name == "monotonic":
        return CARD, np.tile(UNIAXIAL / 5.0, (5, 1)), UNIAXIAL / 4.0, 1.0e-7
    if name == "reversal":
        return CARD, np.tile(UNIAXIAL / 5.0, (5, 1)), -2.0 * UNIAXIAL, 1.0e-7
    if name.startswith("nonproportional"):
        n = int(name[-1])
        card = card_with(C=_C4[:n], gamma=_G4[:n])
        return card, np.diff(piecewise_linear(NONPROP_PRELOAD, 8), axis=0), NONPROP_STEP, 1.0e-7
    if name == "prager":
        card = card_with(Q=0.0, gamma=(0.0, 0.0))
        return card, np.diff(piecewise_linear(NONPROP_PRELOAD, 8), axis=0), NONPROP_STEP, 1.0e-7
    if name == "zero_C":
        card = card_with(C=(0.0, 0.0))
        return card, np.diff(piecewise_linear(NONPROP_PRELOAD, 8), axis=0), NONPROP_STEP, 1.0e-7
    if name == "large_step":
        return (
            CARD,
            np.diff(piecewise_linear(NONPROP_PRELOAD, 8), axis=0),
            50.0 * NONPROP_STEP,
            1.0e-6,
        )
    if name == "just_yields":
        step = _just_yield_step(resolve(CARD), 1.0e-4)
        return CARD, np.zeros((0, 6)), step, 2.0e-9
    raise KeyError(name)


CASES = [
    "monotonic",
    "reversal",
    "nonproportional1",
    "nonproportional2",
    "nonproportional3",
    "nonproportional4",
    "prager",
    "zero_C",
    "large_step",
    "just_yields",
]


def _preloaded(card, preload):
    resolved = resolve(card)
    if len(preload):
        path = run_strain_path(resolved, preload)
        return resolved, path.stress[-1], path.state[-1]
    return resolved, np.zeros(6), np.array(resolved.initial_state())


_BATCHES: dict = {}


def _batch(resolved, n):
    from taichi.lang import impl

    key = (resolved.structure, n)
    runtime = impl.get_runtime()
    cached = _BATCHES.get(key)
    if cached is None or cached[0] is not runtime:
        cached = (runtime, MaterialPoints([resolved] * n))
        _BATCHES[key] = cached
    points = cached[1]
    points.set_all_rows(resolved)
    return points


def tangent_and_differences(resolved, sigma_n, state_n, step, h):
    """``C_alg`` at ``step`` and its fourth-order central difference of ``update``."""
    points = _batch(resolved, 25)
    points.set_state(np.tile(sigma_n, (25, 1)), np.tile(state_n, (25, 1)))
    batch = np.tile(step, (25, 1))
    for j in range(6):
        for s, w in enumerate((2.0, 1.0, -1.0, -2.0)):
            batch[1 + 4 * j + s, j] += w * h
    with_t = points.evaluate(batch, tangent=True)
    plain = points.evaluate(batch)
    assert with_t.accepted and plain.accepted
    sig = plain.sigma
    C_fd = np.zeros((6, 6))
    for j in range(6):
        a, b, c, d = (sig[1 + 4 * j + s] for s in range(4))
        C_fd[:, j] = (-a + 8.0 * b - 8.0 * c + d) / (12.0 * h)
    return with_t.tangent[0], C_fd, with_t, plain


def _rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


@pytest.mark.parametrize("name", CASES)
def test_tangent_matches_central_differences_and_the_tensor_reference(name):
    card, preload, step, h = _case(name)
    resolved, sigma_n, state_n = _preloaded(card, preload)
    C_alg, C_fd, with_t, _plain = tangent_and_differences(resolved, sigma_n, state_n, step, h)
    assert with_t.delta_p[0] > 0.0  # plastic: the tangent differs from C
    assert _rel(C_alg, elastic_matrix(resolved)) > 1.0e-3

    n = len(card.C)
    X_n = [ref.to_tensor(state_n[1 + 6 * i : 7 + 6 * i]) for i in range(n)]
    C_ref, dp_ref, _sig = tref.consistent_tangent(
        card, ref.to_tensor(sigma_n), ref.to_tensor(step), state_n[0], X_n
    )
    err_fd = _rel(C_alg, C_fd)
    err_ref = _rel(C_alg, C_ref)
    print(f"{name}: dp {with_t.delta_p[0]:.3e} rel err vs FD {err_fd:.2e}, vs tensor {err_ref:.2e}")
    assert dp_ref == pytest.approx(with_t.delta_p[0], rel=1e-9)
    # Measured: 1e-12 to 4e-11 against differences, 1e-16 to 6e-13 against the tensor code.
    assert err_fd < 1.0e-9
    assert err_ref < 1.0e-11


def test_a_step_closer_to_the_surface_against_the_tensor_reference():
    resolved = resolve()
    step = _just_yield_step(resolved, 1.0e-8)
    points = _batch(resolved, 1)
    points.reset()
    out = points.evaluate(step, tangent=True)
    assert out.accepted and out.delta_p[0] > 0.0
    X_n = [np.zeros((3, 3)) for _ in CARD.C]
    C_ref, _dp, _sig = tref.consistent_tangent(
        CARD, np.zeros((3, 3)), ref.to_tensor(step), 0.0, X_n
    )
    assert _rel(out.tangent[0], C_ref) < 1.0e-11


# Symmetry: the Y dx term


def _skew_ratio(C_alg):
    MC = M @ C_alg
    return float(np.max(np.abs(MC - MC.T)) / np.max(np.abs(MC)))


def test_metric_tangent_is_nonsymmetric_on_a_nonproportional_path_only():
    """Without the ``Y dx`` term ``M C_alg`` would be symmetric on every path."""
    card, preload, step, h = _case("nonproportional2")
    resolved, sigma_n, state_n = _preloaded(card, preload)
    C_alg, C_fd, _w, _p = tangent_and_differences(resolved, sigma_n, state_n, step, h)
    skew = _skew_ratio(C_alg)
    print(f"nonproportional skew(M C_alg) / |M C_alg| = {skew:.3e}, FD {_skew_ratio(C_fd):.3e}")
    assert skew > 1.0e-3  # measured 9.9e-3
    assert _skew_ratio(C_fd) == pytest.approx(skew, rel=1e-6)

    # Radial: every backstress grows along the one flow direction from the virgin state.
    direction = np.array([3.0e-4, -1.0e-4, -2.0e-4, 2.0e-4, -1.0e-4, 1.5e-4])
    resolved, sigma_n, state_n = _preloaded(card, np.tile(direction, (12, 1)))
    C_alg, _fd, with_t, _p = tangent_and_differences(resolved, sigma_n, state_n, direction, 1e-7)
    assert with_t.delta_p[0] > 0.0
    radial = _skew_ratio(C_alg)
    print(f"radial skew(M C_alg) / |M C_alg| = {radial:.3e}")
    assert radial < 1.0e-13


# Limits


def test_zero_backstress_moduli_equal_the_voce_j2_consistent_tangent():
    """With every ``C_i = 0`` the tangent is the Voce J2 one. Both are ``d sigma / d eps``
    in raw tensorial Voigt components (the brick is called with the elastic matrix in that
    convention, shear entry ``2 G``), so the conversion between them is the identity; both
    are symmetric in ``M``."""
    from ticonstit.bricks.j2_small_strain import (
        elastic_predictor,
        j2_consistent_tangent,
        j2_newton_return,
    )
    from ticonstit.Stress_models.PlasticityModels import VoceHardeningModel

    card = card_with(C=(0.0, 0.0))
    resolved = resolve(card)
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
    G = resolved.elastic_row[1]
    Cf = ti.Matrix.field(6, 6, ti.f64, shape=())
    Cf[None] = elastic_matrix(resolved).tolist()
    sig = ti.Vector.field(6, ti.f64, shape=())
    peeq = ti.field(ti.f64, shape=())
    deps = ti.Vector.field(6, ti.f64, shape=())
    cep = ti.Matrix.field(6, 6, ti.f64, shape=())

    @ti.kernel
    def j2_tangent():
        s_tr_full, q_tr, s_tr = elastic_predictor(sig[None], Cf[None], deps[None])
        dl, _s, _p, _ok = j2_newton_return(
            s_tr_full, q_tr, s_tr, Cf[None], ti.f64(G), peeq[None], ti.f64(1.0), ti.f64(0.0),
            ti.f64(1.0), voce, 50, ti.f64(1.0e-6), 30, ti.f64(1.0e-4),
        )  # fmt: skip
        cep[None] = j2_consistent_tangent(
            s_tr, q_tr, Cf[None], ti.f64(G), dl, peeq[None], ti.f64(1.0), ti.f64(0.0),
            ti.f64(1.0), voce,
        )  # fmt: skip

    d = np.diff(piecewise_linear(NONPROP_PRELOAD, 6), axis=0)
    path = run_strain_path(resolved, d)
    points = _batch(resolved, 1)
    worst = 0.0
    n_plastic = 0
    for k in range(len(d) - 1):
        points.set_state(path.stress[k + 1][None, :], path.state[k + 1][None, :])
        step = d[k + 1]
        ours = points.evaluate(step, tangent=True)
        sig[None] = path.stress[k + 1].tolist()
        peeq[None] = float(path.state[k + 1, 0])
        deps[None] = step.tolist()
        j2_tangent()
        brick = cep[None].to_numpy()  # raw tensorial -> raw tensorial: identity
        n_plastic += int(ours.delta_p[0] > 0.0)
        worst = max(worst, _rel(ours.tangent[0], brick))
        assert _skew_ratio(ours.tangent[0]) < 1.0e-13
    print(f"C_i = 0 vs j2_consistent_tangent: {n_plastic} plastic steps, worst rel {worst:.2e}")
    assert n_plastic >= 5
    assert worst < 1.0e-9


# Edge cases


def test_elastic_step_returns_C_exactly():
    resolved = resolve()
    points = _batch(resolved, 1)
    points.reset()
    out = points.evaluate([1.0e-4, -2.0e-5, 0.0, 3.0e-5, 0.0, 0.0], tangent=True)
    assert out.accepted and out.delta_p[0] == 0.0
    np.testing.assert_array_equal(out.tangent[0], elastic_matrix(resolved))


def test_point_exactly_on_the_surface_takes_the_elastic_branch():
    """A trial stress on the yield surface (within the elastic test's tolerance) is an
    elastic step: ``C_alg = C``. Loading further from there gives the plastic tangent."""
    resolved = resolve()
    points = _batch(resolved, 1)
    points.reset()
    on = _just_yield_step(resolved, 0.0)
    out = points.evaluate(on, tangent=True)
    assert out.accepted and out.delta_p[0] == 0.0
    sigma_on = out.sigma[0]
    q = np.sqrt(
        1.5
        * ref.to_voigt(ref.dev(ref.to_tensor(sigma_on)))
        @ M
        @ ref.to_voigt(ref.dev(ref.to_tensor(sigma_on)))
    )
    assert q == pytest.approx(CARD.sigma0, rel=1e-14)
    np.testing.assert_array_equal(out.tangent[0], elastic_matrix(resolved))
    # Start on the surface, then a step outward: plastic, not C.
    points.set_state(sigma_on[None, :], np.array(resolved.initial_state())[None, :])
    out = points.evaluate(1.0e-6 * _DIR, tangent=True)
    assert out.delta_p[0] > 0.0
    assert _rel(out.tangent[0], elastic_matrix(resolved)) > 1.0e-2
    # A zero step from the surface is elastic.
    out = points.evaluate(np.zeros(6), tangent=True)
    assert out.delta_p[0] == 0.0
    np.testing.assert_array_equal(out.tangent[0], elastic_matrix(resolved))


def test_failed_points_return_C_and_their_status():
    resolved = resolve()
    points = _batch(resolved, 3)
    points.reset()
    sigma = np.zeros((3, 6))
    sigma[1, 0] = np.inf
    points.set_state(sigma, np.tile(resolved.initial_state(), (3, 1)))
    rows = points.law_rows.to_numpy()
    rows[2, 0] = -1.0  # sigma0 < 0
    points.law_rows.from_numpy(rows)
    out = points.evaluate([5.0e-3, 0.0, 0.0, 0.0, 0.0, 0.0], tangent=True)
    np.testing.assert_array_equal(
        out.status, [STATUS_CONVERGED, STATUS_NONFINITE, STATUS_DOMAIN_ERROR]
    )
    assert out.delta_p[0] > 0.0
    assert np.all(np.isfinite(out.tangent)) and np.all(np.isfinite(out.sigma))
    for i in (1, 2):
        np.testing.assert_array_equal(out.tangent[i], elastic_matrix(resolved))
        assert out.delta_p[i] == 0.0
    points.set_all_rows(resolved)


def test_with_and_without_tangent_agree():
    """Same solve: status and iterations agree exactly. Stress and state agree to round-off,
    not bit for bit: with fast math the compiler contracts multiply-adds differently once
    the tangent also reads the solve's terms (measured: up to 2e-14 of the scale in ``X``,
    after cancellation in ``X_n + 2/3 C x N``)."""
    card, preload, step, _h = _case("nonproportional4")
    resolved, sigma_n, state_n = _preloaded(card, preload)
    points = _batch(resolved, 25)
    points.set_state(np.tile(sigma_n, (25, 1)), np.tile(state_n, (25, 1)))
    rng = np.random.default_rng(3)
    batch = step + rng.normal(size=(25, 6)) * 2.0e-3
    batch[0] = 0.0
    a = points.evaluate(batch, tangent=True)
    b = points.evaluate(batch)
    np.testing.assert_array_equal(a.status, b.status)
    np.testing.assert_array_equal(a.iterations, b.iterations)
    for k in range(a.state.shape[1]):
        scale = np.max(np.abs(b.state[:, k])) or 1.0
        np.testing.assert_allclose(a.state[:, k], b.state[:, k], rtol=0, atol=1e-13 * scale)
    np.testing.assert_allclose(a.sigma, b.sigma, rtol=0, atol=1e-13 * np.max(np.abs(b.sigma)))
    np.testing.assert_allclose(a.delta_p, b.delta_p, rtol=1e-13, atol=0)


@ti.data_oriented
class TermsProbe:
    """``correct_trial_terms``, ``trial_tangent`` and ``trial_derivative`` on one point."""

    def __init__(self, n_back):
        self.law = J2KinematicLaw(n_back)
        S = self.law.state_size
        self.sig = ti.Vector.field(6, ti.f64, shape=())
        self.state = ti.Vector.field(S, ti.f64, shape=())
        self.erow = ti.Vector.field(2, ti.f64, shape=())
        self.lrow = ti.Vector.field(self.law.law_row_size, ti.f64, shape=())
        self.dT = ti.Vector.field(6, ti.f64, shape=())
        self.dZ = ti.Vector.field(6, ti.f64, shape=())
        self.out_sig = ti.Vector.field(6, ti.f64, shape=())
        self.out_d = ti.Vector.field(6, ti.f64, shape=())
        self.out_A = ti.Matrix.field(6, 6, ti.f64, shape=())
        self.out_a = ti.Vector.field(4, ti.f64, shape=())
        self.out_state = ti.Vector.field(S, ti.f64, shape=())
        self.out_status = ti.field(ti.i32, shape=())
        self.out_plastic = ti.field(ti.i32, shape=())
        self.out_dp = ti.field(ti.f64, shape=())

    @ti.kernel
    def run(self):
        res, st, terms = self.law.correct_trial_terms(
            self.sig[None], self.state[None], ti.f64(1.0), self.erow[None], self.lrow[None]
        )
        self.out_sig[None] = res.sigma
        self.out_state[None] = st
        self.out_status[None] = res.status
        self.out_dp[None] = res.delta_p
        self.out_plastic[None] = terms.plastic
        self.out_A[None] = self.law.trial_tangent(terms)
        self.out_d[None] = self.law.trial_derivative(terms, self.dT[None], self.dZ[None])
        self.out_a[None] = terms.a

    @ti.kernel
    def run_with_tangent(self):
        res, st, A = self.law.correct_trial_with_tangent(
            self.sig[None], self.state[None], ti.f64(1.0), self.erow[None], self.lrow[None]
        )
        self.out_sig[None] = res.sigma
        self.out_state[None] = st
        self.out_status[None] = res.status
        self.out_dp[None] = res.delta_p
        self.out_A[None] = A

    @ti.kernel
    def run_plain(self):
        res, st = self.law.correct_trial(
            self.sig[None], self.state[None], ti.f64(1.0), self.erow[None], self.lrow[None]
        )
        self.out_sig[None] = res.sigma
        self.out_state[None] = st
        self.out_status[None] = res.status
        self.out_dp[None] = res.delta_p

    def call(self, kernel, sig, state):
        self.sig[None] = list(map(float, sig))
        self.state[None] = list(map(float, state))
        kernel()
        return (
            self.out_sig[None].to_numpy(),
            self.out_state[None].to_numpy(),
            int(self.out_status[None]),
            float(self.out_dp[None]),
        )


_TERMS_PROBES: dict = {}


def _terms_probe(n_back, elastic_row, law_row):
    from taichi.lang import impl

    runtime = impl.get_runtime()
    cached = _TERMS_PROBES.get(n_back)
    if cached is None or cached[0] is not runtime:
        cached = (runtime, TermsProbe(n_back))
        _TERMS_PROBES[n_back] = cached
    probe = cached[1]
    probe.erow[None] = list(map(float, elastic_row))
    probe.lrow[None] = list(map(float, law_row))
    probe.dT[None] = [0.0] * 6
    probe.dZ[None] = [0.0] * 6
    return probe


def test_trial_derivative_with_a_backstress_change_matches_differences():
    """The directional derivative a finite-strain route needs: a change ``dX`` of the
    incoming backstress enters as ``dZ = sum a_i dX_i``. Checked against central
    differences of ``correct_trial`` in ``X_1``; with ``dZ = 0`` it is ``A dT``."""
    card, preload, step, _h = _case("nonproportional2")
    resolved, sigma_n, state_n = _preloaded(card, preload)
    C = elastic_matrix(resolved)
    sig_tr = sigma_n + C @ step
    probe = _terms_probe(2, resolved.elastic_row, resolved.law_row)
    dX = np.array([2.0e6, -1.0e6, -1.0e6, 3.0e6, 1.0e6, -2.0e6])
    dT = np.array([1.0e6, -3.0e6, 0.5e6, 2.0e6, 0.0, 1.0e6])

    def sigma_at(t):
        st = state_n.copy()
        st[1:7] += t * dX
        probe.sig[None] = sig_tr.tolist()
        probe.state[None] = st.tolist()
        probe.run()
        return probe.out_sig[None].to_numpy()

    h = 1.0e-3
    fd = (-sigma_at(2 * h) + 8 * sigma_at(h) - 8 * sigma_at(-h) + sigma_at(-2 * h)) / (12 * h)
    probe.sig[None] = sig_tr.tolist()
    probe.state[None] = state_n.tolist()
    probe.run()
    a1 = probe.out_a[None].to_numpy()[0]
    assert 0.0 < a1 < 1.0
    probe.dT[None] = [0.0] * 6
    probe.dZ[None] = (a1 * dX).tolist()
    probe.run()
    d_X = probe.out_d[None].to_numpy()
    print(f"trial_derivative in X_1: rel err vs FD {_rel(d_X, fd):.2e}")
    assert _rel(d_X, fd) < 1.0e-8

    probe.dT[None] = dT.tolist()
    probe.dZ[None] = [0.0] * 6
    probe.run()
    A = probe.out_A[None].to_numpy()
    np.testing.assert_allclose(probe.out_d[None].to_numpy(), A @ dT, rtol=0, atol=1e-9 * 3e6)


# Newton on a stress-controlled point


def test_stress_controlled_newton_converges_quadratically():
    """All six stresses prescribed on a plastic, nonproportional step; Newton with
    ``C_alg`` as the Jacobian. The residual squares from one iteration to the next until
    round-off."""
    card, preload, _step, _h = _case("nonproportional2")
    resolved, sigma_n, state_n = _preloaded(card, preload)
    target = sigma_n + np.array([60.0e6, -20.0e6, 10.0e6, 40.0e6, -30.0e6, 25.0e6])
    points = _batch(resolved, 1)
    points.set_state(sigma_n[None, :], state_n[None, :])
    d = np.linalg.solve(elastic_matrix(resolved), target - sigma_n)
    history = []
    for _ in range(12):
        out = points.evaluate(d, tangent=True)
        assert out.accepted
        r = out.sigma[0] - target
        history.append(float(np.max(np.abs(r))))
        if history[-1] <= 1.0e-14 * np.max(np.abs(target)):
            break
        d = d - np.linalg.solve(out.tangent[0], r)
    print("stress-controlled Newton residuals (Pa):", " ".join(f"{v:.3e}" for v in history))
    scale = float(np.max(np.abs(target)))
    rel = np.array(history) / scale
    assert rel[-1] <= 1.0e-14
    assert len(history) <= 8  # measured 7 evaluations
    # Quadratic: e_{k+1} <= c e_k^2 with a modest c on every step above round-off.
    for e0, e1 in pairwise(rel):
        if e1 > 1.0e-13:
            assert e1 <= 10.0 * e0**2, history


def test_driver_uses_the_tangent_and_agrees_with_differences():
    resolved = resolve()
    stresses = [150.0e6, 260.0e6, 300.0e6, -150.0e6, 0.0]
    law = run_uniaxial_stress_controlled(resolved, stresses)
    fd = run_uniaxial_stress_controlled(resolved, stresses, jacobian="fd")
    assert law.jacobian == "law" and fd.jacobian == "fd"
    print(
        "solver iterations law", law.solver_iterations.tolist(), "fd", fd.solver_iterations.tolist()
    )
    for k, hist in enumerate(law.solver_residuals):
        print(f"step {k} residuals (Pa):", " ".join(f"{v:.2e}" for v in hist))
    np.testing.assert_allclose(law.strain, fd.strain, rtol=1e-9, atol=1e-15)
    assert np.all(law.solver_iterations <= fd.solver_iterations)
    _s, e, _p, _a = ref.uniaxial_1d(CARD, np.diff([0.0, *stresses]), stress_control=True)
    np.testing.assert_allclose(law.strain[:, 0], e, rtol=1e-9, atol=1e-15)

    strain = run_uniaxial_stress(resolved, [2.0e-3, 2.0e-3, -5.0e-3])
    strain_fd = run_uniaxial_stress(resolved, [2.0e-3, 2.0e-3, -5.0e-3], jacobian="fd")
    np.testing.assert_allclose(strain.stress, strain_fd.stress, rtol=0, atol=1e-10 * 4e8)


def test_jacobian_choice_is_checked():
    from ticonstit.user_law.driver import run_mixed_path

    with pytest.raises(ValueError, match="jacobian"):
        run_uniaxial_stress(resolve(), [1.0e-3], jacobian="exact")
    d = np.zeros((1, 6))
    path = run_mixed_path(resolve(), d, d, [False] * 6, jacobian="law")
    assert path.jacobian == "none"


# Compilation and precision


def test_changing_values_reuses_the_tangent_kernel():
    points = MaterialPoints(resolve())
    kernel = MaterialPoints._tangent_kernel
    d = np.array([3.0e-3, 0.0, 0.0, 1.0e-3, 0.0, 0.0])
    a = points.evaluate(d, tangent=True).tangent[0]
    n_compiled = len(kernel._primal.compiled_kernels)
    points.set_rows(0, resolve(card_with(sigma0=250.0e6, C=(30.0e9, 1.0e9), gamma=(0.0, 5.0))))
    b = points.evaluate(d, tangent=True).tangent[0]
    assert not np.allclose(a, b)
    assert len(kernel._primal.compiled_kernels) == n_compiled


@pytest.mark.slow
def test_changing_values_adds_no_tangent_kernel_to_the_offline_cache(tmp_path):
    from _helpers.offline_cache import assert_offline_cache_hit

    def build_and_run(sigma0):
        resolved = resolve(card_with(sigma0=sigma0, C=(60.0e9, 2.0e9 + sigma0 / 1.0e3)))
        points = MaterialPoints(resolved)
        return points.step([3.0e-3, -1.0e-3, 0.0, 1.0e-3, 0.0, 0.0], tangent=True).tangent

    assert_offline_cache_hit(build_and_run, 200.0e6, 260.0e6, tmp_path)


def test_tangent_stays_f64_under_default_fp_f32():
    import json
    import os
    import subprocess
    import sys

    card, preload, step, _h = _case("nonproportional2")
    code = (
        "import json, numpy as np, taichi as ti\n"
        "ti.init(arch=ti.cpu, default_fp=ti.f32, offline_cache=False, log_level=ti.ERROR)\n"
        "from ticonstit.registry import get_law\n"
        "from ticonstit.user_law.driver import MaterialPoints, run_strain_path\n"
        "from ticonstit.user_law.driver import run_uniaxial_stress_controlled\n"
        f"card = {card.as_card()!r}\n"
        "r = get_law('Chaboche').resolve(*card)\n"
        f"pre = run_strain_path(r, np.array({preload.tolist()!r}))\n"
        "pts = MaterialPoints(r)\n"
        "pts.set_state(pre.stress[-1:], pre.state[-1:])\n"
        f"out = pts.evaluate(np.array({step.tolist()!r}), tangent=True)\n"
        "u = run_uniaxial_stress_controlled(r, [150.0e6, 260.0e6])\n"
        "print(json.dumps([out.tangent[0].tolist(), out.sigma[0].tolist(), u.strain.tolist()]))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False,
        env=dict(os.environ),
    )  # fmt: skip
    assert out.returncode == 0, out.stderr[-3000:]
    tangent, sigma, strain = (np.array(v) for v in json.loads(out.stdout.strip().splitlines()[-1]))
    resolved, sigma_n, state_n = _preloaded(card, preload)
    points = _batch(resolved, 1)
    points.set_state(sigma_n[None, :], state_n[None, :])
    here = points.evaluate(step, tangent=True)
    np.testing.assert_allclose(tangent, here.tangent[0], rtol=0, atol=1e-13 * 3e11)
    np.testing.assert_allclose(sigma, here.sigma[0], rtol=0, atol=1e-13 * 4e8)
    u = run_uniaxial_stress_controlled(resolved, [150.0e6, 260.0e6])
    np.testing.assert_allclose(strain, u.strain, rtol=1e-12, atol=1e-18)


def _four_backstress_trial():
    card, preload, step, _h = _case("nonproportional4")
    resolved, sigma_n, state_n = _preloaded(card, preload)
    return resolved, sigma_n + elastic_matrix(resolved) @ step, state_n


def test_correct_trial_with_tangent_matches_differences_of_correct_trial():
    """``A`` from ``correct_trial_with_tangent`` against fourth-order differences of
    ``correct_trial`` in the trial stress, all six columns, four backstresses."""
    resolved, sig_tr, state_n = _four_backstress_trial()
    probe = _terms_probe(4, resolved.elastic_row, resolved.law_row)
    sig_t, st_t, status_t, dp_t = probe.call(probe.run_with_tangent, sig_tr, state_n)
    sig_p, st_p, status_p, _dp_p = probe.call(probe.run_plain, sig_tr, state_n)
    A = probe.out_A[None].to_numpy()
    assert status_t == status_p == STATUS_CONVERGED and dp_t > 0.0
    np.testing.assert_allclose(sig_t, sig_p, rtol=0, atol=1e-13 * np.max(np.abs(sig_p)))
    np.testing.assert_allclose(st_t, st_p, rtol=0, atol=1e-13 * np.max(np.abs(st_p[1:])))
    h = 1.0e4  # Pa of trial stress
    A_fd = np.zeros((6, 6))
    for j in range(6):
        e = np.zeros(6)
        e[j] = h
        vals = [probe.call(probe.run_plain, sig_tr + w * e, state_n)[0] for w in (2, 1, -1, -2)]
        A_fd[:, j] = (-vals[0] + 8 * vals[1] - 8 * vals[2] + vals[3]) / (12 * h)
    err = _rel(A, A_fd)
    print(f"correct_trial_with_tangent A vs FD: {err:.2e}")
    assert err < 1.0e-8
    assert _rel(A, np.eye(6)) > 1.0e-2


def test_combined_trial_stress_and_all_backstress_changes():
    """One direction that moves the trial stress and all four incoming backstresses at once:
    ``trial_derivative(terms, dT, sum a_i dX_i)`` against fourth-order differences of
    ``correct_trial``."""
    resolved, sig_tr, state_n = _four_backstress_trial()
    probe = _terms_probe(4, resolved.elastic_row, resolved.law_row)
    rng = np.random.default_rng(7)
    dT = rng.normal(size=6) * 1.0e6
    dX = rng.normal(size=(4, 6)) * 1.0e6
    dX[:, :3] -= dX[:, :3].mean(axis=1, keepdims=True)  # deviatoric, as the state is

    def moved(t):
        st = state_n.copy()
        for i in range(4):
            st[1 + 6 * i : 7 + 6 * i] += t * dX[i]
        return sig_tr + t * dT, st

    h = 1.0e-3
    vals = [probe.call(probe.run_plain, *moved(w * h))[0] for w in (2, 1, -1, -2)]
    fd = (-vals[0] + 8 * vals[1] - 8 * vals[2] + vals[3]) / (12 * h)
    probe.call(probe.run, sig_tr, state_n)
    a = probe.out_a[None].to_numpy()
    assert np.all((a > 0.0) & (a < 1.0))
    probe.dT[None] = dT.tolist()
    probe.dZ[None] = (a @ dX).tolist()
    probe.call(probe.run, sig_tr, state_n)
    d = probe.out_d[None].to_numpy()
    err = _rel(d, fd)
    print(f"combined dT and dX_1..4: rel err vs FD {err:.2e}")
    assert err < 1.0e-8
    # Each part alone is a real contribution.
    assert _rel(probe.out_A[None].to_numpy() @ dT, fd) > 1.0e-2


# A converged step without a derivative

_K_SING = 5000.0
_G_SING = 3072.0
_ROW_SING = (30.0, 0.0, 0.0, 3072.0, 1024.0, 9216.0, 3072.0, 21504.0, 7168.0)
_D_SING = np.array([2.0, -1.0, -1.0, 0.0, 0.0, 0.0])


def _singular_state():
    state = np.zeros(19)
    for i, c in enumerate((77.0, -103.0, 33.0)):
        state[1 + 6 * i : 7 + 6 * i] = c * _D_SING
    return state


def test_converged_step_with_zero_slope_is_retry_in_the_tangent_functions_only():
    """Incoming backstresses beyond saturation (units as given, scale-free): the first
    Newton step lands on ``x = 1/1024`` with ``f = 0`` exactly and ``D = 0`` there. The
    stress-only map accepts it; the tangent functions return retry with the safe values."""
    probe = _terms_probe(3, (_K_SING, _G_SING), _ROW_SING)
    sig_tr = 32.0 * _D_SING
    state = _singular_state()

    sig, st, status, dp = probe.call(probe.run_plain, sig_tr, state)
    assert status == STATUS_CONVERGED
    assert dp == 1.0 / 1024.0
    np.testing.assert_allclose(sig[:3], sig_tr[:3] - 2.0 * _G_SING * dp * 0.5 * _D_SING[:3])

    sig, st, status, dp = probe.call(probe.run, sig_tr, state)
    assert status == STATUS_RETRY
    assert int(probe.out_plastic[None]) == 0 and dp == 0.0
    np.testing.assert_array_equal(sig, sig_tr)
    np.testing.assert_array_equal(st, state)
    np.testing.assert_array_equal(probe.out_A[None].to_numpy(), np.eye(6))
    probe.dT[None] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    probe.dZ[None] = [1.0] * 6
    probe.call(probe.run, sig_tr, state)
    np.testing.assert_array_equal(probe.out_d[None].to_numpy(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

    sig, st, status, dp = probe.call(probe.run_with_tangent, sig_tr, state)
    assert status == STATUS_RETRY and dp == 0.0
    np.testing.assert_array_equal(sig, sig_tr)
    np.testing.assert_array_equal(st, state)
    np.testing.assert_array_equal(probe.out_A[None].to_numpy(), np.eye(6))

    # update / update_with_tangent: sigma_n on the trial, zero strain increment.
    card = ref.Card(2.0 * _G_SING * 1.3, 0.3, 30.0, 0.0, 0.0, (3072.0, 9216.0, 21504.0),
                    (1024.0, 3072.0, 7168.0))  # fmt: skip
    resolved = resolve(card)
    points = _batch(resolved, 1)
    points.elastic_rows.from_numpy(np.array([[_K_SING, _G_SING]]))
    points.set_state(sig_tr[None, :], state[None, :])
    plain = points.evaluate(np.zeros(6))
    with_t = points.evaluate(np.zeros(6), tangent=True)
    assert plain.status[0] == STATUS_CONVERGED and plain.delta_p[0] == 1.0 / 1024.0
    assert with_t.status[0] == STATUS_RETRY and with_t.delta_p[0] == 0.0
    np.testing.assert_array_equal(with_t.sigma[0], sig_tr)
    np.testing.assert_array_equal(with_t.state[0], state)
    C = np.zeros((6, 6))
    C[:3, :3] = _K_SING - 2.0 * _G_SING / 3.0
    C += np.diag([2.0 * _G_SING] * 6)
    np.testing.assert_array_equal(with_t.tangent[0], C)
    points.set_all_rows(resolved)


def test_mixed_control_commits_the_trial_it_accepted():
    """At a tight tolerance the committed stress is the accepted trial itself: its residual
    equals, bit for bit, the last residual of the solve."""
    resolved = resolve()
    targets = [150.0e6, 260.0e6, 310.0e6, -200.0e6]
    for jacobian in ("law", "fd"):
        path = run_uniaxial_stress_controlled(resolved, targets, jacobian=jacobian)
        for k, hist in enumerate(path.solver_residuals):
            committed = path.stress[k + 1].copy()
            committed[0] -= targets[k]
            assert np.max(np.abs(committed)) == hist[-1], (jacobian, k)
