"""The block classes on a node grid: one implicit Cahn-Hilliard step without a matrix.

Two scalar fields on a periodic grid, concentration ``c`` and chemical potential ``mu``:

* ``c - c_old - dt M lap(mu) = 0``
* ``mu - (c^3 - c) + k lap(c) = 0``

Five-point stencils, GMRES on the product with the four blocks. The reference is a dense NumPy
Newton solution of the same equations.
"""

import numpy as np
import taichi as ti

from tisolvers.linear import GMRESSolver
from tisolvers.nonlinear import (
    BlockFallback,
    BlockField,
    BlockLayout,
    BlockNewtonSettings,
    BlockOperator,
    BlockVector,
    BoundedBlockNewton,
)

NX, NY = 8, 6
DT, MOBILITY, GRADIENT = 0.1, 1.0, 0.5


@ti.func
def _laplacian(f: ti.template(), i, j):
    return (
        f[(i + 1) % NX, j]
        + f[(i + NX - 1) % NX, j]
        + f[i, (j + 1) % NY]
        + f[i, (j + NY - 1) % NY]
        - ti.f64(4.0) * f[i, j]
    )


@ti.kernel
def _residual(Rc: ti.template(), Rm: ti.template(), c: ti.template(), m: ti.template(),
              old: ti.template()):  # fmt: skip
    for i, j in Rc:
        Rc[i, j] = c[i, j] - old[i, j] - ti.f64(DT * MOBILITY) * _laplacian(m, i, j)
        well = c[i, j] * c[i, j] * c[i, j] - c[i, j]
        Rm[i, j] = m[i, j] - well + ti.f64(GRADIENT) * _laplacian(c, i, j)


@ti.kernel
def _identity(y: ti.template(), v: ti.template()):
    for i, j in y:
        y[i, j] = v[i, j]


@ti.kernel
def _c_mu(y: ti.template(), v: ti.template()):
    for i, j in y:
        y[i, j] = -ti.f64(DT * MOBILITY) * _laplacian(v, i, j)


@ti.kernel
def _mu_c(y: ti.template(), v: ti.template(), c: ti.template()):
    for i, j in y:
        slope = ti.f64(3.0) * c[i, j] * c[i, j] - ti.f64(1.0)
        y[i, j] = -slope * v[i, j] + ti.f64(GRADIENT) * _laplacian(v, i, j)


def _dense_laplacian():
    n = NX * NY
    lap = np.zeros((n, n))
    for i in range(NX):
        for j in range(NY):
            p = i * NY + j
            lap[p, p] -= 4.0
            for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                lap[p, (a % NX) * NY + b % NY] += 1.0
    return lap


def _dense_step(old):
    """Newton with a dense solve on the same two equations."""
    lap, eye = _dense_laplacian(), np.eye(old.size)
    c, m = old.copy(), np.zeros(old.size)
    for _ in range(30):
        r = np.concatenate([c - old - DT * MOBILITY * lap @ m, m - (c**3 - c) + GRADIENT * lap @ c])
        if np.linalg.norm(r) < 1e-13:
            break
        J = np.block([[eye, -DT * MOBILITY * lap], [-np.diag(3 * c**2 - 1) + GRADIENT * lap, eye]])
        step = np.linalg.solve(J, -r)
        c, m = c + step[: old.size], m + step[old.size :]
    return c, m


def _newton(old, fallback=None):
    """The solver of one step from the concentration ``old``."""
    layout = BlockLayout([BlockField("c", (NX, NY)), BlockField("mu", (NX, NY))])
    at = ti.field(ti.f64, shape=(NX, NY))
    operator = BlockOperator(
        layout,
        residual=lambda R, x: _residual(R["c"], R["mu"], x["c"], x["mu"], old),
        linearize=lambda x: at.copy_from(x["c"]),
        blocks={
            ("c", "c"): _identity,
            ("c", "mu"): _c_mu,
            ("mu", "c"): lambda y, v: _mu_c(y, v, at),
            ("mu", "mu"): _identity,
        },
    )
    return BoundedBlockNewton(
        operator,
        GMRESSolver(layout.flat_layout(), dtype=ti.f64, restart=40),
        settings=BlockNewtonSettings(
            rtol={"c": 1e-12, "mu": 1e-12},
            atol={"c": 1e-11, "mu": 1e-11},
            linear_rtol=1e-10,
        ),
        fallback=fallback,
    )


def _initial(newton):
    start = 0.3 + 0.2 * np.random.default_rng(3).uniform(-1.0, 1.0, size=(NX, NY))
    x = BlockVector(newton.layout)
    x["c"].from_numpy(start)
    x["mu"].fill(0.0)
    return start, x


def test_two_implicit_steps_match_a_dense_solution_and_keep_the_mass():
    old = ti.field(ti.f64, shape=(NX, NY))
    newton = _newton(old)
    start, x = _initial(newton)
    expected = start.ravel()
    for _ in range(2):
        old.copy_from(x["c"])
        result = newton.solve(x)
        assert result.converged, result.status
        assert 1 <= result.iterations <= 8
        expected, potential = _dense_step(expected)
        np.testing.assert_allclose(x["c"].to_numpy().ravel(), expected, rtol=0, atol=1e-9)
        np.testing.assert_allclose(x["mu"].to_numpy().ravel(), potential, rtol=0, atol=1e-9)
    # The stencil of the flux term sums to zero, so the mass changes by the residual only.
    assert abs(x["c"].to_numpy().sum() - start.sum()) <= 1e-9
    assert np.abs(x["c"].to_numpy() - start).max() > 1e-2


def test_a_fallback_that_is_not_needed_leaves_the_iterates():
    iterations, solutions = [], []
    for fallback in (None, BlockFallback(kind="staggered")):
        old = ti.field(ti.f64, shape=(NX, NY))
        newton = _newton(old, fallback)
        _, x = _initial(newton)
        old.copy_from(x["c"])
        result = newton.solve(x)
        assert result.converged and result.fallback is None
        iterations.append((result.iterations, result.linear_solves))
        solutions.append(np.concatenate([x["c"].to_numpy(), x["mu"].to_numpy()]))
    assert iterations[0] == iterations[1]
    # Not bit by bit: the parallel sums of the linear solver may add in another order.
    np.testing.assert_allclose(solutions[1], solutions[0], rtol=0, atol=1e-12)
