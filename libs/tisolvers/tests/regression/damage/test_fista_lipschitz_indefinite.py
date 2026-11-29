"""Regression: FISTA's Lipschitz estimate on an indefinite operator is the spectral radius.

A non-convex phase-field increment (fem/12 refined, ASB nucleation: AT1 with the rational
degradation) has a dominant negative eigenvalue. The power iterate then aligns with it, the
Rayleigh quotient is negative, and the L_FLOOR clamp made the step 1e12: the box solve ended
at residual 2 on its retry too. ``||A x||`` bounds the spectral radius from below and replaces
the quotient when the two disagree. see lesson L20261106-19f6
"""

import numpy as np
import taichi as ti

from tisolvers.damage import DamageLayout, FISTASolver

N = 64


@ti.data_oriented
class _Diagonal:
    """``A = diag(a)``: half the dofs with negative curvature dominating, half SPD."""

    def __init__(self, a: np.ndarray, b: np.ndarray, dtype=ti.f64):
        self.a = ti.field(dtype=dtype, shape=N)
        self.a.from_numpy(a)
        self.d = ti.field(dtype=dtype, shape=N)
        self.d_old = ti.field(dtype=dtype, shape=N)
        self.rhs = ti.field(dtype=dtype, shape=N)
        self.rhs.from_numpy(b)

    @ti.kernel
    def apply_A(self, y: ti.template(), x: ti.template()):
        for i in y:
            y[i] = self.a[i] * x[i]


def test_indefinite_operator_gets_its_spectral_radius_and_converges():
    a = np.where(np.arange(N) < N // 2, -4.0, 1.0)
    b = np.where(np.arange(N) < N // 2, 1.0, 0.5)
    prob = _Diagonal(a, b)
    layout = DamageLayout(ndim=1, dims=(N,), kind="scalar")
    solver = FISTASolver(layout, dtype=ti.f64)
    solver.set_operator(prob.apply_A)
    solver.set_rhs(prob.rhs)
    solver.finalize()

    seed = np.full(N, 0.1)
    prob.d.from_numpy(seed)
    L = solver.estimate_lipschitz(prob.d)
    assert 4.0 <= L <= 4.0 * 1.1 + 1e-12, L

    result = solver.solve(prob.d, prob.d_old, max_iter=2000, tol=1e-10, verbose=0)
    assert result["lipschitz_clamped"] is False, result
    assert result["converged"], result
    d = prob.d.to_numpy()
    # Negative curvature with a pulling drive: the gradient a d - b < 0 on [0, 1], so d = 1.
    np.testing.assert_allclose(d[: N // 2], 1.0)
    np.testing.assert_allclose(d[N // 2 :], 0.5, atol=1e-8)
