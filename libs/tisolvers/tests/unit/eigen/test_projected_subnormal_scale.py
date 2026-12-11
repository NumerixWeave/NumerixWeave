"""``ProjectedJacobi`` refuses a projected matrix whose scale is subnormal, like the batched solver.

The matrix scale is the integer maximum of the value bits, so flush-to-zero
cannot change it. A non-zero scale below ``2**-1022`` gives status 3 (dividing
by it depends on the thread's flush mode), and ``LOBPCGSolver`` reports such a
projected solve as ``PROJECTED_FAILURE``.

Every value is built from its bit pattern, never from a float literal or host
float arithmetic: after ``ti.init`` the host thread may itself flush.
"""

import numpy as np
import pytest
import taichi as ti

from tisolvers.eigen import EigenStatus, LOBPCGSolver, ProjectedJacobi

pytestmark = pytest.mark.unit

SIGN = 0x8000_0000_0000_0000
ONE = 0x3FF0_0000_0000_0000
TWO = 0x4000_0000_0000_0000
SMALLEST_NORMAL = 0x0010_0000_0000_0000
NAN = 0x7FF8_0000_0000_0000
REFUSED = {
    "smallest_subnormal": 0x0000_0000_0000_0001,
    "two_pow_minus_1030": 0x0000_1000_0000_0000,
    "two_pow_minus_1024": 0x0004_0000_0000_0000,  # reciprocal overflows
    "largest_subnormal": 0x000F_FFFF_FFFF_FFFF,
}


def _put(field, bits):
    field.from_numpy(np.ascontiguousarray(bits, dtype=np.uint64).view(np.float64))


def _bits(field):
    return field.to_numpy().view(np.uint64)


def _solve(entries, local, order=2, capacity=4):
    """Solve the matrix with ``entries[(i, j)] = bits`` and zeros elsewhere."""
    solver = ProjectedJacobi(capacity, local=local)
    m = np.zeros((capacity, capacity), dtype=np.uint64)
    for (i, j), bits in entries.items():
        m[i, j] = bits
    _put(solver.matrix, m)
    solver.reset_asymmetry()
    n = ti.field(ti.i32, shape=())
    n[None] = order
    solver.solve_device(n)
    return solver


@pytest.mark.parametrize("local", [True, False], ids=["local", "fields"])
@pytest.mark.parametrize("name", list(REFUSED))
def test_subnormal_diagonal_scale_is_status_3(name, local):
    bits = REFUSED[name]
    solver = _solve({(0, 0): bits >> 1, (1, 1): bits | SIGN}, local)
    assert solver.status[None] == 3
    assert _bits(solver.asymmetry) == 0
    np.testing.assert_array_equal(solver.vectors.to_numpy(), np.eye(4))


@pytest.mark.parametrize("local", [True, False], ids=["local", "fields"])
@pytest.mark.parametrize("name", list(REFUSED))
def test_subnormal_off_diagonal_scale_is_status_3(name, local):
    bits = REFUSED[name]
    solver = _solve({(0, 1): bits, (1, 0): bits}, local)
    assert solver.status[None] == 3


@pytest.mark.parametrize("local", [True, False], ids=["local", "fields"])
def test_smallest_normal_scale_is_decomposed(local):
    solver = _solve({(0, 0): SMALLEST_NORMAL, (1, 1): SMALLEST_NORMAL | SIGN}, local)
    assert solver.status[None] == 1
    assert _bits(solver.values)[:2].tolist() == [SMALLEST_NORMAL | SIGN, SMALLEST_NORMAL]


@pytest.mark.parametrize("local", [True, False], ids=["local", "fields"])
def test_zero_matrix_is_still_decomposed(local):
    solver = _solve({(0, 0): SIGN}, local)
    assert solver.status[None] == 1
    assert not _bits(solver.values)[:2].any()


@pytest.mark.parametrize("local", [True, False], ids=["local", "fields"])
def test_nan_entry_stays_out_of_the_scale(local):
    """NaN gives status 3; the asymmetry is measured against the other entries' scale."""
    solver = _solve({(0, 0): NAN, (1, 1): TWO, (0, 1): ONE}, local)
    assert solver.status[None] == 3
    # |M[0, 1] - M[1, 0]| / max |M| = 1 / 2
    assert _bits(solver.asymmetry) == 0x3FE0_0000_0000_0000


@pytest.mark.parametrize("name", list(REFUSED))
def test_lobpcg_reports_a_subnormal_projected_matrix_as_projected_failure(name):
    """The Ritz step reads projected status 3 like any other failed projected solve."""
    bits = REFUSED[name]
    solver = LOBPCGSolver(8, 1, block_size=1, maxiter=0)
    m = np.zeros((solver.c, solver.c), dtype=np.uint64)
    m[0, 0] = bits
    _put(solver.projected.matrix, m)
    solver.orth.rank[None] = 1
    solver.status[None] = 0
    solver.projected.solve_device(solver.orth.rank)
    assert solver.projected.status[None] == 3
    solver._extract_step(False)
    assert solver.status[None] == EigenStatus.PROJECTED_FAILURE
