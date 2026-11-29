"""Local error estimators of the adaptive time-step controller.

``estimate_error_richardson`` scales as dt^p for an order-p truncation error;
``estimate_error_newmark`` is ``dt * (gamma_high - gamma_low) * |a_{n+1} - a_n|``.
"""

import numpy as np
import pytest

from tifem.Time_integration.adaptive import estimate_error_newmark, estimate_error_richardson


@pytest.mark.parametrize(("order", "lo", "hi"), [(1, 1.5, 4.0), (2, 2.0, 8.0)])
def test_richardson_estimate_converges_at_the_method_order(order, lo, hi):
    """Halving dt divides the estimate by ~2^order for an O(dt^order) step error."""

    def step(t, dt):
        return np.sin(t + dt) + 0.1 * dt**order

    errors = []
    for dt in (0.1, 0.05, 0.025):
        u_full = step(0.0, dt)
        u_half = step(dt / 2, dt / 2)
        errors.append(
            estimate_error_richardson(np.array([u_full]), np.array([u_half]), order=order)
        )

    assert lo < errors[0] / errors[1] < hi
    assert lo < errors[1] / errors[2] < hi


def test_newmark_estimate_vanishes_for_constant_acceleration():
    a = np.ones(10)
    assert estimate_error_newmark(a, a, dt=0.01) == pytest.approx(0.0, abs=1e-15)


def test_newmark_estimate_scales_linearly_with_dt():
    rng = np.random.default_rng(0)
    a_n, a_np1 = rng.standard_normal(10), rng.standard_normal(10)
    e1 = estimate_error_newmark(a_n, a_np1, dt=0.01)
    e2 = estimate_error_newmark(a_n, a_np1, dt=0.02)
    assert e2 / e1 == pytest.approx(2.0, rel=1e-12)


def test_newmark_estimate_is_the_gamma_velocity_difference():
    """``|v(gamma=0.6) - v(gamma=0.5)|`` for one step: 0.1 * 0.01 * 1000 = 1."""
    assert estimate_error_newmark(np.array([0.0]), np.array([1000.0]), dt=0.01) == pytest.approx(
        1.0, rel=1e-12
    )
