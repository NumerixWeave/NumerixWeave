"""The replaceable yield radius of the J2 return map.

A hand-written Swift radius goes through the material-point driver against the numpy
tensor references; a radius with a knee breaks each run-time condition by its parameter
values; and ``Chaboche`` runs without backstresses.
"""

import numpy as np
import pytest
import taichi as ti
from _helpers import chaboche_reference as ref
from _helpers import chaboche_tangent_reference as tref
from _helpers.user_radius import (
    SWIFT,
    FallingVoce,
    JumpRadius,
    KneeRadius,
    RadiusSpec,
    SwiftCard,
    SwiftRadius,
    voce_with_replaced_radius,
)

from ticonstit.registry import get_law
from ticonstit.user_law import (
    STATUS_CONVERGED,
    STATUS_DOMAIN_ERROR,
    STATUS_NONFINITE,
)
from ticonstit.user_law.device import LawInput, LawResult
from ticonstit.user_law.driver import (
    MaterialPoints,
    piecewise_linear,
    run_mixed_path,
    run_strain_path,
    run_uniaxial_stress,
)
from ticonstit.user_law.j2_kinematic import J2KinematicLaw
from ticonstit.user_law.radius import VoceRadius

MPA = 1.0e6
_C4 = (60.0e9, 2.0e9, 15.0e9, 0.5e9)
_G4 = (600.0, 10.0, 150.0, 50.0)
PATH = np.array(
    [
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [4.0e-3, -1.0e-3, -1.0e-3, 0.0, 0.0, 0.0],
        [4.0e-3, -1.0e-3, -1.0e-3, 3.0e-3, 0.0, 1.0e-3],
        [-2.0e-3, 1.0e-3, 0.0, 0.0, 1.0e-3, 0.0],
    ]
)
STEP = np.array([0.0, 5.0e-4, -5.0e-4, 1.0e-3, -5.0e-4, 5.0e-4])
SWIFT_SPEC = RadiusSpec(SwiftRadius, 4)


def _elastic_matrix(resolved):
    K, G = resolved.elastic_row
    C = np.zeros((6, 6))
    C[:3, :3] = K - 2.0 * G / 3.0
    return C + np.diag([2.0 * G] * 6)


def _rel(a, b):
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


# Swift through the seam


def test_swift_radius_and_its_derivative():
    radius = SwiftRadius()
    p = np.concatenate([[0.0], np.geomspace(1.0e-7, 1.0, 40)])
    h = 1.0e-4 * (p + SWIFT[3])
    out = np.zeros((p.size, 2))

    @ti.kernel
    def run(x: ti.types.ndarray(dtype=ti.f64, ndim=1), o: ti.types.ndarray(dtype=ti.f64, ndim=2)):
        for i in range(x.shape[0]):
            row = ti.Vector([ti.f64(v) for v in SWIFT], dt=ti.f64)
            R, dR = radius.radius(x[i], row)
            o[i, 0] = R
            o[i, 1] = dR

    def at(x):
        run(np.ascontiguousarray(x), out)
        return out.copy()

    base = at(p)
    np.testing.assert_allclose(base[:, 0], SwiftCard().R(p), rtol=1e-13)
    fd = (-at(p + 2 * h) + 8 * at(p + h) - 8 * at(p - h) + at(p - 2 * h))[:, 0] / (12 * h)
    err = np.max(np.abs(base[:, 1] / fd - 1.0))
    print(f"Swift dR vs central differences: {err:.2e}")
    assert err < 1.0e-8


@pytest.mark.parametrize("n_back", [0, 1, 2, 4])
def test_swift_path_against_the_tensor_reference(n_back):
    C, gamma = _C4[:n_back], _G4[:n_back]
    resolved = SWIFT_SPEC.resolve_row(SWIFT, C, gamma)
    assert (resolved.state_size, len(resolved.law_row)) == (1 + 6 * n_back, 4 + 2 * n_back)
    d = np.diff(piecewise_linear(PATH, 8), axis=0)
    path = run_strain_path(resolved, d, spec=SWIFT_SPEC)
    s, p, X, w = ref.strain_path(SwiftCard(C, gamma), d)
    scale = np.max(np.abs(s))
    err = np.max(np.abs(path.stress - s)) / scale
    print(f"n_back {n_back}: stress {err:.2e}, p {np.max(np.abs(path.state[:, 0] - p)):.2e}")
    assert p[-1] > 5.0e-3
    assert err < 1e-10
    np.testing.assert_allclose(path.state[:, 0], p, rtol=1e-10, atol=1e-15)
    for i in range(n_back):
        np.testing.assert_allclose(path.state_var(f"X{i + 1}"), X[:, i], rtol=0, atol=1e-9 * scale)
    np.testing.assert_allclose(path.plastic_work, w, rtol=1e-9, atol=1e-6)


@pytest.mark.parametrize("n_back", [0, 1, 2, 4])
def test_swift_tangent_against_differences_and_the_tensor_reference(n_back):
    C, gamma = _C4[:n_back], _G4[:n_back]
    resolved = SWIFT_SPEC.resolve_row(SWIFT, C, gamma)
    pre = run_strain_path(resolved, np.diff(piecewise_linear(PATH[:3], 8), axis=0), spec=SWIFT_SPEC)
    sigma_n, state_n = pre.stress[-1], pre.state[-1]
    points = MaterialPoints([resolved] * 25, SWIFT_SPEC)
    points.set_state(np.tile(sigma_n, (25, 1)), np.tile(state_n, (25, 1)))
    h = 1.0e-7
    batch = np.tile(STEP, (25, 1))
    for j in range(6):
        for s, w in enumerate((2.0, 1.0, -1.0, -2.0)):
            batch[1 + 4 * j + s, j] += w * h
    out, plain = points.evaluate(batch, tangent=True), points.evaluate(batch)
    assert out.accepted and plain.accepted and out.delta_p[0] > 0.0
    sig = plain.sigma[1:].reshape(6, 4, 6)
    C_fd = (-sig[:, 0] + 8.0 * sig[:, 1] - 8.0 * sig[:, 2] + sig[:, 3]).T / (12.0 * h)
    X_n = [ref.to_tensor(state_n[1 + 6 * i : 7 + 6 * i]) for i in range(n_back)]
    C_ref, dp, _s = tref.consistent_tangent(
        SwiftCard(C, gamma), ref.to_tensor(sigma_n), ref.to_tensor(STEP), state_n[0], X_n
    )
    err_fd, err_ref = _rel(out.tangent[0], C_fd), _rel(out.tangent[0], C_ref)
    print(f"n_back {n_back}: tangent vs FD {err_fd:.2e}, vs tensor {err_ref:.2e}")
    assert dp == pytest.approx(out.delta_p[0], rel=1e-9)
    assert err_fd < 1.0e-9
    assert err_ref < 1.0e-11


@ti.data_oriented
class TestedVoce(VoceRadius):
    """The Voce radius under another type: the map compiles its run-time tests in."""

    __test__ = False


def test_voce_through_the_tested_route_equals_chaboche():
    card = ref.REFERENCE_CARD
    d = np.diff(piecewise_linear(PATH, 8), axis=0)
    spec = RadiusSpec(TestedVoce, 3)
    tested = run_strain_path(
        spec.resolve_row((card.sigma0, card.Q, card.b), card.C, card.gamma), d, spec=spec
    )
    shipped = run_strain_path(get_law("Chaboche").resolve(*card.as_card()), d)
    np.testing.assert_array_equal(tested.iterations, shipped.iterations)
    np.testing.assert_allclose(tested.stress, shipped.stress, rtol=0, atol=1e-13 * 4e8)
    np.testing.assert_allclose(tested.state[:, 0], shipped.state[:, 0], rtol=1e-12, atol=0)


# Conditions tested at run time

_FUNCTIONS = (
    "correct_trial",
    "correct_trial_terms",
    "correct_trial_with_tangent",
    "update",
    "update_with_tangent",
)


@ti.data_oriented
class EveryFunction:
    """Runs each function of a law on one trial stress (``update`` at zero strain), one
    kernel per function."""

    def __init__(self, law):
        self.law = law

    @ti.kernel
    def _run(
        self,
        which: ti.template(),
        sig: ti.types.vector(6, ti.f64),
        z: ti.types.ndarray(dtype=ti.f64, ndim=1),
        e: ti.types.vector(2, ti.f64),
        r: ti.types.ndarray(dtype=ti.f64, ndim=1),
        out: ti.types.ndarray(dtype=ti.f64, ndim=1),
        tangent: ti.types.ndarray(dtype=ti.f64, ndim=2),
    ):
        state = ti.Vector.zero(ti.f64, self.law.state_size)
        for k in ti.static(range(self.law.state_size)):
            state[k] = z[k]
        row = ti.Vector.zero(ti.f64, self.law.law_row_size)
        for k in ti.static(range(self.law.law_row_size)):
            row[k] = r[k]
        dt = ti.f64(1.0)
        inp = LawInput(sigma_n=sig, d_eps=ti.Vector.zero(ti.f64, 6), dt=dt)
        res = LawResult(sigma=sig, status=-1)
        st = state
        A = ti.Matrix.zero(ti.f64, 6, 6)
        if ti.static(which == 0):
            res, st = self.law.correct_trial(sig, state, dt, e, row)
        elif ti.static(which == 1):
            res, st, terms = self.law.correct_trial_terms(sig, state, dt, e, row)
            A = self.law.trial_tangent(terms)
        elif ti.static(which == 2):
            res, st, A = self.law.correct_trial_with_tangent(sig, state, dt, e, row)
        elif ti.static(which == 3):
            res, st = self.law.update(inp, state, e, row)
        else:
            res, st, A = self.law.update_with_tangent(inp, state, e, row)
        out[0] = ti.cast(res.status, ti.f64)
        out[1] = res.delta_p
        for k in ti.static(range(6)):
            out[2 + k] = res.sigma[k]
            for c in ti.static(range(6)):
                tangent[k, c] = A[k, c]
        for k in ti.static(range(self.law.state_size)):
            out[8 + k] = st[k]

    def __call__(self, sig, state, elastic_row, law_row):
        """``(out, tangents)``, one row or matrix per name in ``_FUNCTIONS``."""
        runs = [self.run(which, sig, state, elastic_row, law_row) for which in range(5)]
        return np.array([out for out, _A in runs]), np.array([A for _out, A in runs])

    def run(self, which, sig, state, elastic_row, law_row):
        out, tangent = np.zeros(8 + self.law.state_size), np.zeros((6, 6))
        self._run(
            which,
            ti.Vector(list(map(float, sig)), dt=ti.f64),
            np.asarray(state, dtype=np.float64),
            ti.Vector(list(map(float, elastic_row)), dt=ti.f64),
            np.asarray(law_row, dtype=np.float64),
            out,
            tangent,
        )
        return out, tangent


_P_MAX = 1.0e-3
_EVERY: dict = {}


def _every():
    """One compiled instance for all tests, with ``p_max``. The plastic increments of the
    cases stay below it unless a test is about the limit."""
    from taichi.lang import impl

    runtime = impl.get_runtime()
    if _EVERY.get("runtime") is not runtime:
        radius = KneeRadius()
        radius.p_max = _P_MAX
        _EVERY.update(runtime=runtime, probe=EveryFunction(J2KinematicLaw(1, radius=radius)))
    return _EVERY["probe"]


_ELASTIC = (1.6e11, 8.0e10)
# Trial of 300 MPa in tension: with R = 200 MPa + H p, delta_p = 100 MPa / (3 G + H).
_TENSION = np.array([300.0, 0.0, 0.0, 0.0, 0.0, 0.0]) * MPA
_BACK = (1.0e9, 10.0)


def _check_failed(out, tangents, sig, state, status):
    for name, row in zip(_FUNCTIONS, out, strict=True):
        assert int(row[0]) == status, (name, row[0])
        assert row[1] == 0.0, name
        np.testing.assert_array_equal(row[2:8], sig, err_msg=name)
        np.testing.assert_array_equal(row[8:], state, err_msg=name)
    C = np.zeros((6, 6))
    C[:3, :3] = _ELASTIC[0] - 2.0 * _ELASTIC[1] / 3.0
    C += np.diag([2.0 * _ELASTIC[1]] * 6)
    np.testing.assert_array_equal(tangents[1], np.eye(6))
    np.testing.assert_array_equal(tangents[2], np.eye(6))
    np.testing.assert_allclose(tangents[4], C, rtol=1e-15, atol=0)


_S0 = 200.0 * MPA
_BAD_RADII = {
    # row (s0, H, knee, f, g), status
    "falling": ((_S0, -1.0e9, 1.0, 0.0, 0.0), STATUS_DOMAIN_ERROR),
    "falling_past_the_start": ((_S0, 1.0e9, 1.0e-4, -1.0e9, 1.0), STATUS_DOMAIN_ERROR),
    "negative": ((-_S0, 1.0e9, 1.0, 0.0, 0.0), STATUS_DOMAIN_ERROR),
    "zero": ((0.0, 1.0e9, 1.0, 0.0, 0.0), STATUS_DOMAIN_ERROR),
    "overflow_at_the_start": ((_S0, 0.0, -1.0, 1.0e200, 1.0e200), STATUS_NONFINITE),
    "overflow_past_the_start": ((_S0, 1.0e9, 1.0e-4, 1.0e200, 1.0e200), STATUS_NONFINITE),
    "nan_at_the_start": ((_S0, 1.0e200, -1.0e200, 1.0e200, 1.0e200), STATUS_NONFINITE),
}


@pytest.mark.parametrize("name", _BAD_RADII)
def test_a_radius_outside_its_conditions_fails_in_every_function(name):
    row, status = _BAD_RADII[name]
    state = np.concatenate([[0.0], np.array([2.0, -1.0, -1.0, 1.0, 0.0, 0.0]) * MPA])
    out, tangents = _every()(_TENSION, state, _ELASTIC, (*row, *_BACK))
    _check_failed(out, tangents, _TENSION, state, status)


def test_the_same_radius_within_its_conditions_converges_in_every_function():
    out, _t = _every()(_TENSION, np.zeros(7), _ELASTIC, (_S0, 1.0e9, 1.0, 0.0, 0.0, 0.0, 0.0))
    np.testing.assert_array_equal(out[:, 0], STATUS_CONVERGED)
    np.testing.assert_allclose(out[:, 1], 1.0e8 / (2.4e11 + 1.0e9), rtol=1e-12)
    # A flat radius (dR = 0) is allowed.
    out, _t = _every()(_TENSION, np.zeros(7), _ELASTIC, (_S0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0))
    np.testing.assert_array_equal(out[:, 0], STATUS_CONVERGED)
    np.testing.assert_allclose(out[:, 1], 1.0e8 / 2.4e11, rtol=1e-12)


def test_an_elastic_step_tests_the_radius_at_the_incoming_p():
    state = np.zeros(7)
    state[0] = 5.0e-4
    small = 0.1 * _TENSION
    out, tangents = _every()(small, state, _ELASTIC, (_S0, -1.0e9, 1.0, 0.0, 0.0, *_BACK))
    _check_failed(out, tangents, small, state, STATUS_DOMAIN_ERROR)


# The limit p_max

_LINEAR = (_S0, 1.0e9, 1.0, 0.0, 0.0, 0.0, 0.0)
_D_LINEAR = 2.4e11 + 1.0e9  # 3 G + H


def _tension_for(dp, p_n=0.0):
    """Uniaxial trial stress whose plastic increment is ``dp`` with the linear radius."""
    return (_S0 + 1.0e9 * p_n + _D_LINEAR * dp) * np.eye(1, 6, 0)[0]


def test_steps_below_p_max_converge_although_the_bracket_reaches_beyond_it():
    every = _every()
    for p_n, dp in ((0.0, 5.0e-4), (4.0e-4, 5.9e-4), (9.9e-4, 5.0e-6)):
        sig = _tension_for(dp, p_n)
        assert sig[0] / 2.4e11 > _P_MAX - p_n  # the upper end of the bracket
        state = np.zeros(7)
        state[0] = p_n
        out, _t = every(sig, state, _ELASTIC, _LINEAR)
        np.testing.assert_array_equal(out[:, 0], STATUS_CONVERGED)
        np.testing.assert_allclose(out[:, 1], dp, rtol=1e-9)
        np.testing.assert_allclose(out[:, 8], p_n + dp, rtol=1e-11)


def test_a_step_that_ends_on_p_max_is_kept_and_the_next_one_is_refused():
    every = _every()
    for p_n in (0.0, 3.0e-4, 7.7e-4):
        state = np.zeros(7)
        state[0] = p_n
        out, _t = every(_tension_for(_P_MAX - p_n, p_n), state, _ELASTIC, _LINEAR)
        np.testing.assert_array_equal(out[:, 0], STATUS_CONVERGED)
        np.testing.assert_allclose(out[:, 8], _P_MAX, rtol=1e-9)
        assert np.all(out[:, 8] <= _P_MAX)
    state[0] = _P_MAX
    # Elastic steps go on at the limit; plastic ones do not.
    out, _t = every(0.5 * _TENSION, state, _ELASTIC, _LINEAR)
    np.testing.assert_array_equal(out[:, 0], STATUS_CONVERGED)
    out, tangents = every(_TENSION, state, _ELASTIC, _LINEAR)
    _check_failed(out, tangents, _TENSION, state, STATUS_DOMAIN_ERROR)


def test_p_beyond_p_max_is_a_domain_error():
    every = _every()
    # The root lies beyond the limit.
    sig = _tension_for(1.01 * _P_MAX)
    out, tangents = every(sig, np.zeros(7), _ELASTIC, _LINEAR)
    _check_failed(out, tangents, sig, np.zeros(7), STATUS_DOMAIN_ERROR)
    # The incoming p does, on an elastic step.
    state = np.zeros(7)
    state[0] = 1.01 * _P_MAX
    out, tangents = every(0.1 * _TENSION, state, _ELASTIC, _LINEAR)
    _check_failed(out, tangents, 0.1 * _TENSION, state, STATUS_DOMAIN_ERROR)


def test_the_bracket_is_cut_at_p_max():
    """Flat to p = 4e-4, then steep: Newton from 0 leaves the bracket, and the midpoint of
    an uncut one (0 to 2.8e-3) lies above ``p_max``, although the root does not."""
    sig = 680.0 * MPA * np.eye(1, 6, 0)[0]
    out, _t = _every()(sig, np.zeros(7), _ELASTIC, (_S0, 0.0, 4.0e-4, 1.0e12, 1.0, 0.0, 0.0))
    np.testing.assert_array_equal(out[:, 0], STATUS_CONVERGED)
    np.testing.assert_allclose(out[:, 1], 880.0 / 1.24e6, rtol=1e-9)


def test_the_radius_is_not_called_above_p_max():
    """A radius that is nonfinite right above ``p_max``. The incoming ``p`` exceeds the
    limit by one ulp, as round-off can make it, and the elastic step is still accepted."""
    state = np.zeros(7)
    state[0] = np.nextafter(_P_MAX, 1.0)
    row = (_S0, 1.0e9, _P_MAX, 1.0e200, 1.0e200, 0.0, 0.0)
    out, _t = _every()(0.1 * _TENSION, state, _ELASTIC, row)
    np.testing.assert_array_equal(out[:, 0], STATUS_CONVERGED)
    # Below the limit too, with a bracket that reaches beyond it.
    out, _t = _every()(_tension_for(5.0e-4), np.zeros(7), _ELASTIC, row)
    np.testing.assert_array_equal(out[:, 0], STATUS_CONVERGED)
    np.testing.assert_allclose(out[:, 1], 5.0e-4, rtol=1e-9)


def _evaluate_tension(spec, row, q_trial, p_n):
    """Status, stress, state and increment of points loaded to uniaxial trial stresses
    ``q_trial`` from ``p_n``, with and without the tangent."""
    q_trial = np.atleast_1d(np.asarray(q_trial, dtype=np.float64))
    points = MaterialPoints([spec.resolve_row(row, E=208.0e9)] * q_trial.size, spec)  # G = 80 GPa
    points.set_state(q_trial[:, None] * np.eye(1, 6, 0), np.full((q_trial.size, 1), p_n))
    return [points.evaluate(np.zeros(6), tangent=t) for t in (False, True)]


def test_a_downward_jump_with_positive_slopes_is_a_domain_error():
    spec = RadiusSpec(JumpRadius, 4)
    drop = 150.0 * MPA
    # Without the jump at p = 5e-4 the first three roots lie past it, the last one before.
    q = np.array([440.0, 330.0, 500.0, 300.0]) * MPA
    for out in _evaluate_tension(spec, (_S0, 1.0e9, 5.0e-4, drop), q, 0.0):
        assert out.status.tolist() == [2, 2, 2, 0]
        np.testing.assert_array_equal(out.sigma[:3, 0], q[:3])
    # The same trials without the jump.
    for out in _evaluate_tension(spec, (_S0, 1.0e9, 5.0e-4, 0.0), q, 0.0):
        assert out.accepted


@pytest.mark.parametrize("make", [FallingVoce, voce_with_replaced_radius])
def test_only_the_shipped_voce_radius_is_exempt_from_the_tests(make):
    spec = RadiusSpec(make, 3)
    for out in _evaluate_tension(spec, (_S0, 1.0e9, 1.0), 300.0 * MPA, 0.0):
        assert out.status.tolist() == [STATUS_DOMAIN_ERROR]


def test_a_steep_slope_at_large_p_converges_onto_the_yield_surface():
    """At p = 1 neighbouring values of p differ by 2e-16, which a slope of 1e14 Pa turns
    into 0.02 Pa of R, above every other tolerance of the solve."""
    spec = RadiusSpec(KneeRadius, 5)
    q = np.linspace(250.0, 900.0, 200) * MPA
    slope = 1.0e14
    for out in _evaluate_tension(spec, (_S0, 0.0, 1.0, slope, 1.0), q, 1.0):
        np.testing.assert_array_equal(out.status, STATUS_CONVERGED)
        exact = (q - _S0) / (2.4e11 + slope)
        # The stress is right to the round-off of p, not only on the surface R(p).
        sigma_q = out.sigma[:, 0] - out.sigma[:, 1]
        assert np.max(np.abs(sigma_q - (q - 2.4e11 * exact))) < 1.0e-3
        R = _S0 + slope * (out.state[:, 0] - 1.0)
        assert np.max(np.abs(sigma_q - R)) <= 1.0e-8 * _S0


def test_the_law_checks_c_and_gamma_and_the_voce_radius_its_own_row():
    for row in ((*_LINEAR[:5], -1.0, 0.0), (*_LINEAR[:5], 0.0, -1.0)):
        out, tangents = _every()(_TENSION, np.zeros(7), _ELASTIC, row)
        _check_failed(out, tangents, _TENSION, np.zeros(7), STATUS_DOMAIN_ERROR)
    resolved = get_law("Chaboche").resolve(*ref.REFERENCE_CARD.as_card())
    points = MaterialPoints([resolved] * 4)
    rows = points.law_rows.to_numpy()
    for i in range(3):
        rows[i + 1, i] = -1.0
    points.law_rows.from_numpy(rows)
    assert points.evaluate(np.zeros(6)).status.tolist() == [0, 2, 2, 2]


_SUBPROCESS = """
import json, sys
import numpy as np
import taichi as ti
ti.init(arch=ti.cpu, offline_cache=False, log_level=ti.ERROR, {options})
from _helpers.user_radius import SWIFT, KneeRadius, RadiusSpec, SwiftRadius
from ticonstit.user_law.driver import MaterialPoints, run_strain_path
knee = RadiusSpec(KneeRadius, 5)
rows = {rows!r}
points = MaterialPoints([knee.resolve_row(r, (1.0e9,), (10.0,)) for r in rows], knee)
d = np.array([2.0e-3, -1.0e-3, -1.0e-3, 0.0, 0.0, 0.0])
status = [points.evaluate(d, tangent=t).status.tolist() for t in (False, True)]
spec = RadiusSpec(SwiftRadius, 4, 0.1)
path = run_strain_path(spec.resolve_row(SWIFT, (60.0e9,), (600.0,)), np.array({d!r}), spec=spec)
print(json.dumps([status, path.stress.tolist(), path.state.tolist()]))
"""


@pytest.mark.parametrize("options", ["default_fp=ti.f64, fast_math=False", "default_fp=ti.f32"])
def test_conditions_and_results_with_other_runtime_settings(options):
    """The conditions here run without ``p_max``; the Swift path runs with one it never
    reaches, and must equal the path without a limit."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    d = np.diff(piecewise_linear(PATH, 4), axis=0)
    rows = [row for row, _status in _BAD_RADII.values()]
    env = dict(os.environ)
    tests = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join(p for p in (tests, env.get("PYTHONPATH")) if p)
    code = _SUBPROCESS.format(options=options, rows=rows, d=d.tolist())
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False, env=env
    )
    assert out.returncode == 0, out.stderr[-3000:]
    status, stress, state = json.loads(out.stdout.strip().splitlines()[-1])
    expected = [s for _row, s in _BAD_RADII.values()]
    assert status == [expected, expected]
    here = run_strain_path(SWIFT_SPEC.resolve_row(SWIFT, (60.0e9,), (600.0,)), d, spec=SWIFT_SPEC)
    np.testing.assert_allclose(stress, here.stress, rtol=0, atol=1e-12 * 4e8)
    np.testing.assert_allclose(np.array(state)[:, 0], here.state[:, 0], rtol=1e-11, atol=0)


# Construction


def test_construction_checks():
    law = J2KinematicLaw(2, radius=SwiftRadius(), n_radius=4)
    assert (law.state_size, law.law_row_size) == (13, 8)
    assert J2KinematicLaw(0).law_row_size == 3  # Voce by default
    # None stands for a missing row_ok and p_max.
    radius = SwiftRadius()
    radius.row_ok = radius.p_max = None
    probe = EveryFunction(J2KinematicLaw(0, radius=radius, n_radius=4))
    assert probe.run(0, 0.1 * _TENSION, [0.0], _ELASTIC, SWIFT)[0][0] == STATUS_CONVERGED
    with pytest.raises(ValueError, match="n_radius"):
        J2KinematicLaw(1, radius=SwiftRadius())
    with pytest.raises(ValueError, match="method radius"):
        J2KinematicLaw(1, radius=object(), n_radius=1)
    with pytest.raises(ValueError, match="n_back must be 0 to 4"):
        J2KinematicLaw(-1)
    for bad in (0.0, -1.0, float("inf"), float("nan")):
        radius = SwiftRadius()
        radius.p_max = bad
        with pytest.raises(ValueError, match="p_max"):
            J2KinematicLaw(1, radius=radius, n_radius=4)


# Chaboche without backstresses


def _plain_card():
    return ref.Card(200.0e9, 0.3, 200.0e6, 100.0e6, 10.0, (), ())


def test_chaboche_without_backstresses_against_the_references():
    card = _plain_card()
    resolved = get_law("Chaboche").resolve(*card.as_card())
    assert resolved.state_size == 1 and resolved.law_row_names == ("sigma0", "Q", "b")
    d = np.diff(piecewise_linear(PATH, 8), axis=0)
    path = run_strain_path(resolved, d)
    s, p, _X, w = ref.strain_path(card, d)
    assert np.max(np.abs(path.stress - s)) / np.max(np.abs(s)) < 1e-10
    np.testing.assert_allclose(path.state_var("p"), p, rtol=1e-10, atol=1e-15)
    np.testing.assert_allclose(path.plastic_work, w, rtol=1e-9, atol=1e-6)

    # One backstress with C = 0 is the same law.
    one = ref.Card(200.0e9, 0.3, 200.0e6, 100.0e6, 10.0, (0.0,), (0.0,))
    same = run_strain_path(get_law("Chaboche").resolve(*one.as_card()), d)
    np.testing.assert_allclose(path.stress, same.stress, rtol=0, atol=1e-13 * 4e8)


def test_chaboche_without_backstresses_tangent_batches_and_mixed_control():
    card = _plain_card()
    resolved = get_law("Chaboche").resolve(*card.as_card())
    points = MaterialPoints([resolved] * 3)
    points.set_state(np.zeros((3, 6)), np.array([[0.0], [0.01], [0.02]]))
    assert points.committed_state.shape == (3, 1)
    out = points.step(PATH[1], tangent=True)
    assert out.accepted and out.state.shape == (3, 1) and np.all(out.delta_p > 0.0)
    np.testing.assert_array_equal(points.committed_state, out.state)
    for i, p_n in enumerate((0.0, 0.01, 0.02)):
        C_ref, _dp, _s = tref.consistent_tangent(
            card, np.zeros((3, 3)), ref.to_tensor(PATH[1]), p_n, []
        )
        assert _rel(out.tangent[i], C_ref) < 1.0e-11
    points.reset()
    np.testing.assert_array_equal(points.committed_state, np.zeros((3, 1)))
    elastic = points.evaluate([1.0e-4, 0.0, 0.0, 0.0, 0.0, 0.0], tangent=True)
    np.testing.assert_array_equal(elastic.tangent[0], _elastic_matrix(resolved))

    inc = [2.0e-3, 2.0e-3, -5.0e-3]
    law = run_uniaxial_stress(resolved, inc)
    fd = run_uniaxial_stress(resolved, inc, jacobian="fd")
    s1, _e, p1, _a = ref.uniaxial_1d(card, np.array(inc))
    np.testing.assert_allclose(law.stress[:, 0], s1, rtol=1e-9, atol=1e-2)
    np.testing.assert_allclose(law.state[:, 0], p1, rtol=1e-9, atol=1e-15)
    np.testing.assert_allclose(fd.stress, law.stress, rtol=0, atol=1e-9 * 3e8)
    assert run_mixed_path(resolved, np.zeros((1, 6)), np.zeros((1, 6)), [False] * 6).state[-1] == 0
