"""``BatchedLOBPCGSolver``: guarded Kahan sums under ``if status[f] == 0`` keep their compensation.

The terms are ``[1, t, t, ...]`` with ``t`` a quarter ulp of 1. A plain sequential sum
returns exactly 1; sequential Kahan returns ``1 + k eps`` for a known ``k``. Strict and
fast math must both return the Kahan value bit for bit.
"""

import numpy as np
import pytest

from tisolvers.eigen import BatchedLOBPCGSolver

pytestmark = pytest.mark.unit

N, BLOCK = 256, 4
TAIL = 2.0**-54


def _tail(count):
    terms = np.full(count, TAIL)
    terms[0] = 1.0
    return terms


def _kahan(terms):
    """Sequential Kahan in f64, returned as ``total - correction`` like the kernels."""
    total = correction = 0.0
    for value in terms:
        y = value - correction
        update = total + y
        correction = (update - total) - y
        total = update
    return total - correction


def _set(field, values):
    field.from_numpy(np.ascontiguousarray(values, dtype=field.to_numpy().dtype))


def test_carried_images_keep_the_compensation():
    solver = BatchedLOBPCGSolver(N, 1, block_size=BLOCK, maxiter=0)
    terms = _tail(solver.c)
    images = np.zeros(solver.AS.shape)
    images[0] = terms
    _set(solver.AS, images)
    _set(solver.T, np.ones(solver.T.shape))
    _set(solver.rank, [solver.c])
    _set(solver.status, [0])
    solver._carry_images()
    expected = _kahan(terms)
    assert expected == 1.0 + 3 * np.finfo(np.float64).eps
    assert solver.AU.to_numpy()[0, 0, 0] == expected


def test_reused_search_image_keeps_the_compensation():
    solver = BatchedLOBPCGSolver(
        N, 1, block_size=BLOCK, maxiter=0, reuse_operator_images=True, image_refresh_interval=20
    )
    terms = _tail(solver.c - BLOCK)
    images = np.zeros(solver.AS.shape)
    images[0, :, BLOCK:] = terms
    _set(solver.AS, images)
    _set(solver.coeff, np.ones(solver.coeff.shape))
    _set(solver.rank, [0])
    _set(solver.status, [0])
    solver._update(True)
    expected = _kahan(terms)
    assert expected == 1.0 + 2 * np.finfo(np.float64).eps
    assert solver.next_AP.to_numpy()[0, 0, 0] == expected
