"""``CohesiveInterface.driven_damage``: the damage the opening change drives in a step.

Four flat quad4 faces opened in pure mode I, one point state each: a point driven along
the softening line, a lagging point held at its opening (relaxation only), a failed point
and a point whose target was already saturated at the step start. The driven increment is
``w max(h_1 - h_0, 0)`` with the leads ``h`` of the rate-independent target over the
committed damage at the trial and at the committed opening.
"""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers.cohesive_faces import FINAL, ONSET, _build, _target


@pytest.fixture(autouse=True)
def ti_scope():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    yield
    gc.collect()
    ti.reset()


def test_driven_damage_excludes_relaxation_of_lagging_and_failed_points():
    eta, dt = 1.0e-3, 1.0e-3
    w = dt / (eta + dt)
    held = 0.3 * FINAL
    start = np.array([0.2 * FINAL, held, 2.0 * FINAL, 1.5 * FINAL])
    trial = np.array([0.4 * FINAL, held, 3.0 * FINAL, 2.0 * FINAL])
    # Driven: no lag at the start. Held: lagging below its target. Failed. Saturated target.
    damage = np.array([_target(start[0]), 0.5 * _target(held), 1.0, 0.5])
    coh, X, U = _build(eta, start, trial, damage)

    driven = coh.driven_damage(X, U, dt)
    h0 = np.maximum(_target(start) - damage, 0.0)
    h1 = np.maximum(_target(trial) - damage, 0.0)
    expected = w * np.maximum(h1 - h0, 0.0)
    np.testing.assert_allclose(
        driven, np.repeat(expected[:, None], driven.shape[1], 1), rtol=1e-12, atol=1e-15
    )
    assert np.all(driven[0] > 0.01)
    np.testing.assert_array_equal(driven[1:], 0.0)

    # The damage update still advances the held and the saturated points by relaxation.
    coh._force_pass1(X, U, dt)
    increment = coh.damage_new.to_numpy() - coh.damage.to_numpy()
    assert np.all(increment[1] > 0.0) and np.all(increment[3] > 0.0)
    np.testing.assert_array_equal(increment[2], 0.0)
    np.testing.assert_allclose(increment[0], driven[0], rtol=1e-12)
    # The committed history is only read.
    np.testing.assert_array_equal(coh.damage.to_numpy()[:, 0], damage)


def test_driven_damage_without_viscosity_is_the_damage_increment():
    start = np.array([0.2 * FINAL, 0.3 * FINAL, 0.5 * ONSET, 0.5 * FINAL])
    trial = np.array([0.4 * FINAL, 0.3 * FINAL, 0.9 * ONSET, 1.2 * FINAL])
    damage = _target(start)
    coh, X, U = _build(0.0, start, trial, damage)
    driven = coh.driven_damage(X, U, 0.0)
    coh._force_pass1(X, U, 0.0)
    increment = coh.damage_new.to_numpy() - coh.damage.to_numpy()
    np.testing.assert_allclose(driven, increment, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(driven[:, 0], _target(trial) - damage, rtol=1e-12, atol=1e-15)
    assert driven[3, 0] == pytest.approx(1.0 - damage[3], rel=1e-12)
