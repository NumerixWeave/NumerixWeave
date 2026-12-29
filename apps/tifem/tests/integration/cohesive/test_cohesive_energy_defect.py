"""``CohesiveInterface.energy_defect``: the energy imbalance of a step at the interface.

Four flat quad4 faces of unit area opened in pure mode I, all in the same state. Without
viscosity the bilinear law's traction is linear in the opening on each branch and its booked
work is the envelope area. ``r`` is then the endpoint trapezoid less the exact integral of the
traction: zero on one branch, the kink's trapezoid error across onset or failure. With
viscosity, ``r`` is ``(T_0 delta_1 - T_1 delta_0) / 2 - D`` from the committed and trial states.
"""

import gc
from itertools import pairwise

import numpy as np
import pytest
import taichi as ti
from _helpers.cohesive_faces import FINAL, N_FACES, ONSET, PARAMS, _build, _target

K = PARAMS["K_n"]
SIGMA = PARAMS["sigma_n"]


@pytest.fixture(autouse=True)
def ti_scope():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    yield
    gc.collect()
    ti.reset()


def _traction(delta):
    """Monotone mode I envelope: elastic to onset, linear softening to failure, then zero."""
    if delta <= ONSET:
        return K * delta
    return max(SIGMA * (FINAL - delta) / (FINAL - ONSET), 0.0)


def _integral(a, b):
    """Exact integral of the envelope from opening ``a`` to ``b``, by its breakpoints."""
    nodes = sorted({a, b, *(x for x in (ONSET, FINAL) if a < x < b)})
    return sum(0.5 * (_traction(x) + _traction(y)) * (y - x) for x, y in pairwise(nodes))


@pytest.mark.parametrize(
    ("start", "trial"),
    [
        (0.2 * ONSET, 0.6 * ONSET),  # elastic
        (0.2 * FINAL, 0.4 * FINAL),  # softening
        (0.5 * ONSET, 0.3 * FINAL),  # across onset
        (0.5 * FINAL, 1.2 * FINAL),  # across failure
    ],
    ids=["elastic", "softening", "onset", "failure"],
)
def test_without_viscosity_the_defect_is_the_trapezoid_error_of_the_envelope(start, trial):
    coh, X, U = _build(0.0, [start] * N_FACES, [trial] * N_FACES, [_target(start)] * N_FACES)
    r, booked = coh.energy_defect(X, U, 0.0)
    t0, t1 = _traction(start), _traction(trial)
    exact = _integral(start, trial)
    trapezoid = 0.5 * (t0 + t1) * (trial - start)
    stored = 0.5 * (t1 * trial - t0 * start)
    scale = max(exact, 1e-30) * N_FACES
    assert booked == pytest.approx(N_FACES * (exact - stored), rel=1e-10, abs=1e-12 * scale)
    assert r == pytest.approx(N_FACES * (trapezoid - exact), rel=1e-9, abs=1e-12 * scale)
    if start < ONSET < trial or start < FINAL < trial:
        assert abs(r) > 1e-3 * booked  # a kink inside the step (the peak at onset: r < 0)
    # The committed history is only read.
    np.testing.assert_array_equal(coh.opening_n.to_numpy()[:, 0], start)


def test_with_viscosity_the_defect_uses_the_committed_and_trial_tractions():
    eta, dt = 1.0e-3, 2.0e-3
    start = np.array([0.2 * FINAL, 0.3 * FINAL, 0.5 * ONSET, 0.6 * FINAL])
    trial = np.array([0.4 * FINAL, 0.3 * FINAL, 0.6 * FINAL, 1.1 * FINAL])
    damage = np.array([_target(start[0]), 0.5 * _target(start[1]), 0.0, 0.8])
    coh, X, U = _build(eta, start, trial, damage)
    r, booked = coh.energy_defect(X, U, dt)
    coh._force_pass1(X, U, dt)
    d1 = coh.damage_new.to_numpy()[:, 0]
    t0 = (1.0 - damage) * K * start
    t1 = (1.0 - d1) * K * trial
    assert booked > 0.0
    assert r == pytest.approx(np.sum(0.5 * (t0 * trial - t1 * start)) - booked, rel=1e-10)
    # The step does not change the booking: the same call twice gives the same numbers.
    assert coh.energy_defect(X, U, dt) == (r, booked)


@pytest.mark.parametrize(
    ("start", "trial", "damage"),
    [
        (0.5 * FINAL, 0.2 * FINAL, _target(0.5 * FINAL)),  # unloading on the secant
        (-1.1 * ONSET, -2.3 * ONSET, 0.6),  # closed: the undamaged penalty at both ends
        (1.2 * FINAL, 0.7 * FINAL, 1.0),  # failed and open: no traction
        (1.2 * FINAL, 1.7 * FINAL, 1.0 - 2.0**-53),  # one bit before failure
    ],
    ids=["unloading", "closed", "failed", "last_bit"],
)
def test_a_step_on_one_straight_branch_has_no_defect(start, trial, damage):
    coh, X, U = _build(0.0, [start] * N_FACES, [trial] * N_FACES, [damage] * N_FACES)
    r, booked = coh.energy_defect(X, U, 0.0)
    scale = 0.5 * K * max(abs(start), abs(trial)) ** 2 * N_FACES
    assert abs(r) <= 1e-14 * scale
    assert 0.0 <= booked <= 1e-14 * scale


@pytest.mark.parametrize("closes", [True, False])
def test_the_closure_kink_of_a_damaged_point_is_measured_as_trapezoid_error(closes):
    """The traction changes at zero opening between the damaged secant and the full penalty.
    The store follows both branches exactly, so ``r`` is the trapezoid's error,
    ``d K |delta_0 delta_1| / 2`` per area, positive on closing and negative on opening,
    although nothing is dissipated."""
    opened, closed, damage = 0.02 * ONSET, -0.03 * ONSET, 0.8
    start, trial = (opened, closed) if closes else (closed, opened)
    coh, X, U = _build(0.0, [start] * N_FACES, [trial] * N_FACES, [damage] * N_FACES)
    r, booked = coh.energy_defect(X, U, 0.0)
    assert booked == 0.0
    sign = 1.0 if closes else -1.0
    assert r == pytest.approx(sign * 0.5 * damage * K * abs(start * trial) * N_FACES, rel=1e-10)


def test_a_law_without_the_incremental_dissipation_is_refused():
    start, trial = [0.2 * FINAL] * N_FACES, [0.4 * FINAL] * N_FACES
    coh, X, U = _build(0.0, start, trial, [_target(0.2 * FINAL)] * N_FACES, bk_eta=0.4)
    for _ in range(2):  # a refused call leaves nothing behind that admits the next one
        with pytest.raises(NotImplementedError, match=r"bk_eta = 0\.4"):
            coh.energy_defect(X, U, 0.0)


def test_a_region_without_the_incremental_dissipation_is_refused_like_the_card():
    """The law's own parameters are admitted; those of one region's elements are not, and the
    refusal names the region."""
    start, trial = [0.2 * FINAL] * N_FACES, [0.4 * FINAL] * N_FACES
    damage = [_target(0.2 * FINAL)] * N_FACES
    coh, X, U = _build(0.0, start, trial, damage, rows={2: 0.25, 3: 0.25})
    coh.region_param_rows = {"stiff_patch": np.array([0]), "soft_patch": np.array([2, 3])}
    with pytest.raises(NotImplementedError, match=r"soft_patch.*bk_eta = 0\.25") as info:
        coh.energy_defect(X, U, 0.0)
    assert "stiff_patch" not in str(info.value)


def test_admitted_region_parameters_leave_a_mode_i_defect_unchanged():
    """The mixity exponent does not enter pure mode I, so other admitted rows measure the same."""
    start, trial = [0.2 * FINAL] * N_FACES, [0.4 * FINAL] * N_FACES
    damage = [_target(0.2 * FINAL)] * N_FACES
    one, X, U = _build(1.0e-3, start, trial, damage)
    own, Xr, Ur = _build(1.0e-3, start, trial, damage, rows={2: 2.0, 3: 0.8})
    assert own.energy_defect(Xr, Ur, 2.0e-3) == pytest.approx(
        one.energy_defect(X, U, 2.0e-3), rel=1e-12
    )
