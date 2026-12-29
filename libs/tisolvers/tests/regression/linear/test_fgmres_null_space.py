"""FGMRES on a singular consistent system returns no part in the null space.

The residual cannot see such a part. It appears when the Arnoldi process goes on after the
solution is found: the next basis vectors are rounding errors scaled to unit length.
"""

import numpy as np
import pytest
import taichi as ti

from tisolvers.linear import FGMRESSolver, GMRESSolver, LayoutSpec

pytestmark = pytest.mark.regression

SIZE, RANK = 60, 25
RTOL = 1e-8


def _system():
    """A symmetric matrix of rank ``RANK``, a right-hand side in its range, the solution of least
    norm, and the projector on the null space."""
    rng = np.random.default_rng(3)
    basis, _ = np.linalg.qr(rng.standard_normal((SIZE, SIZE)))
    eigenvalues = np.concatenate([np.linspace(1.0, 40.0, RANK), np.zeros(SIZE - RANK)])
    matrix = (basis * eigenvalues) @ basis.T
    least = basis[:, :RANK] @ rng.standard_normal(RANK)
    null = basis[:, RANK:] @ basis[:, RANK:].T
    return matrix, matrix @ least, least, null


@pytest.mark.parametrize("cls", [GMRESSolver, FGMRESSolver])
def test_the_solution_has_no_part_in_the_null_space(taichi_suite_init, cls):
    taichi_suite_init(default_fp=ti.f64)
    matrix, rhs, least, null = _system()
    a = ti.field(ti.f64, shape=(SIZE, SIZE))
    x, b = (ti.field(ti.f64, shape=SIZE) for _ in range(2))
    a.from_numpy(matrix)
    b.from_numpy(rhs)

    @ti.kernel
    def apply(out: ti.template(), vector: ti.template()):
        for i in out:
            total = ti.f64(0.0)
            for j in range(SIZE):
                total += a[i, j] * vector[j]
            out[i] = total

    solver = cls(LayoutSpec(1, (SIZE,), "scalar"), restart=SIZE)
    solver.set_operator(apply)
    info, iterations, _ = solver.solve(b, x, rtol=RTOL, atol=0.0, maxiter=SIZE)

    solution = x.to_numpy()
    assert info == 0
    assert np.linalg.norm(matrix @ solution - rhs) <= 2.0 * RTOL * np.linalg.norm(rhs)
    assert np.linalg.norm(null @ solution) <= 1e-10 * np.linalg.norm(least)
    assert np.linalg.norm(solution - least) <= 1e-6 * np.linalg.norm(least)
    # The Krylov space of the right-hand side has the dimension of the range.
    assert iterations <= RANK + 1
