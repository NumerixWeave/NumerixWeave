"""Distributed MINRES on emulated ranks reproduces serial MINRES.

A shifted 2-D Dirichlet Laplacian (symmetric indefinite) is split into x-slabs of unequal
width. Each emulated rank (``_helpers.fake_ranks.LockstepWorld``) owns one slab, applies its
rows of the operator after gathering the input vector, and reduces its inner products
through its rank's provider. The solution must match the serial solve within the f64
distributed tolerance (rtol 1e-10, atol 1e-10 * max|x|), and every rank must report the
same ``(info, iterations, residual)`` bit for bit.

Iteration counts. The ranks fold their partial sums in rank order, which differs from the
serial summation order in the last bits, so the stopping and breakdown tests see slightly
different scalars. With few iterations (the mildly indefinite case, one negative
eigenvalue) the counts agree. When MINRES runs for nearly n iterations on a strongly
indefinite operator, the Lanczos vectors lose orthogonality and those last-bit differences
grow: the counts may then differ by a few iterations while the solutions still agree well
inside the tolerance.
"""

import numpy as np
import pytest
from _helpers.fake_ranks import LockstepWorld
from _helpers.krylov_problems import new_fields

from tisolvers.linear import LayoutSpec, MINRESSolver

NX, NY = 13, 10
MAXITER = 600
SPLITS = {2: (0, 6, 13), 3: (0, 4, 9, 13)}
# The Dirichlet Laplacian's spectrum on this grid runs from about 0.131 (next 0.278) to 7.87.
# (shift, rtol, largest allowed iteration-count difference)
CASES = {
    "mildly_indefinite": (0.2, 1e-13, 0),
    "strongly_indefinite": (1.3, 1e-12, 3),
}


def _apply_global(x: np.ndarray, shift: float) -> np.ndarray:
    """``(-Laplacian_h - shift I) x`` on the full grid, zero Dirichlet values outside it."""
    p = np.pad(x, 1)
    lap = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4.0 * x
    return -lap - shift * x


def _rhs() -> np.ndarray:
    # Nonseparable and globally indexed, so every slab seam carries a different value.
    rng = np.random.default_rng(20261125)
    i, j = np.meshgrid(np.arange(NX), np.arange(NY), indexing="ij")
    return rng.standard_normal((NX, NY)) + np.sin(0.7 * i * j + 0.3 * i)


def _serial_solve(shift, rtol):
    layout = LayoutSpec(ndim=2, dims=(NX, NY), kind="scalar")
    solver = MINRESSolver(layout)
    solver.set_operator(lambda y, x: y.from_numpy(_apply_global(x.to_numpy(), shift)))
    b, x = new_fields(solver, ["b", "x"])
    b.from_numpy(_rhs())
    out = solver.solve(b, x, rtol=rtol, atol=0.0, maxiter=MAXITER)
    return out, x.to_numpy()


def _rank_program(world, rank, lo, hi, shift, rtol, maxiter=MAXITER):
    layout = LayoutSpec(ndim=2, dims=(hi - lo, NY), kind="scalar")
    solver = MINRESSolver(layout, reductions=world.reductions(rank))

    def apply(y, x):
        full = np.concatenate(world.allgather(rank, x.to_numpy()), axis=0)
        y.from_numpy(_apply_global(full, shift)[lo:hi])

    solver.set_operator(apply)
    b, x = new_fields(solver, ["b", "x"])
    b.from_numpy(_rhs()[lo:hi])

    def run():
        out = solver.solve(b, x, rtol=rtol, atol=0.0, maxiter=maxiter)
        return out, x.to_numpy()

    return run


@pytest.mark.parametrize("case", sorted(CASES))
@pytest.mark.parametrize("ranks", sorted(SPLITS))
def test_split_minres_matches_serial(ranks, case):
    shift, rtol, max_iteration_gap = CASES[case]
    (info_s, it_s, _), x_s = _serial_solve(shift, rtol)
    assert info_s == 0

    world = LockstepWorld(ranks)
    bounds = SPLITS[ranks]
    programs = [
        _rank_program(world, r, bounds[r], bounds[r + 1], shift, rtol) for r in range(ranks)
    ]
    results = world.run(programs)

    outs = [out for out, _ in results]
    # Every rank took the same branches and reports the same scalars, bit for bit.
    assert len({(info, it, np.float64(res).tobytes()) for info, it, res in outs}) == 1
    info_d, it_d, res_d = outs[0]
    assert info_d == 0
    assert abs(it_d - it_s) <= max_iteration_gap, (it_d, it_s)

    x_d = np.concatenate([x for _, x in results], axis=0)
    atol = 1e-10 * np.abs(x_s).max()
    np.testing.assert_allclose(x_d, x_s, rtol=1e-10, atol=atol)
    # The reported residual is the global absolute ||b - A x||: it meets the stopping rule
    # (x0 = 0, so the scale is ||b||) and matches a direct evaluation on the gathered x.
    bnorm = np.linalg.norm(_rhs())
    true_res = np.linalg.norm(_rhs() - _apply_global(x_d, shift))
    assert res_d <= rtol * bnorm
    assert res_d == pytest.approx(true_res, rel=1e-6)


def test_split_minres_maxiter_failure_is_reported_on_every_rank():
    world = LockstepWorld(2)
    bounds = SPLITS[2]
    programs = [
        _rank_program(world, r, bounds[r], bounds[r + 1], 1.3, 1e-13, maxiter=7) for r in range(2)
    ]
    outs = [out for out, _ in world.run(programs)]
    assert outs[0][:2] == (1, 7)
    assert np.float64(outs[0][2]).tobytes() == np.float64(outs[1][2]).tobytes()
    assert outs[0][:2] == outs[1][:2]
