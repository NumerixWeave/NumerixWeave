"""Identity rows and columns on COO triplets: the CSR pattern does not depend on the values."""

import numpy as np
import pytest

from tisolvers.linear import NpCSR, constrain_coo


def _triplets(values):
    """A 4x4 1-D Laplacian-like stencil as COO triplets with duplicates, values ``values``."""
    rows = np.array([0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 1, 2])
    cols = np.array([0, 1, 0, 1, 2, 1, 2, 3, 2, 3, 1, 2])
    return rows, cols, np.asarray(values, dtype=np.float64)


def test_constrained_dofs_become_identity_and_the_free_block_is_kept():
    rows, cols, data = _triplets(np.arange(1.0, 13.0))
    held = np.array([True, False, False, False])
    r, c, d = constrain_coo(rows, cols, data, held)
    A = NpCSR((d, (r, c)), shape=(4, 4)).toarray()
    full = NpCSR((data, (rows, cols)), shape=(4, 4)).toarray()
    expected = full.copy()
    expected[0, :] = 0.0
    expected[:, 0] = 0.0
    expected[0, 0] = 1.0
    np.testing.assert_array_equal(A, expected)


def test_zero_values_stay_stored_so_the_pattern_is_value_independent():
    held = np.array([False, False, False, True])
    rows, cols, ones = _triplets(np.ones(12))
    _, _, zeros = _triplets(np.zeros(12))
    patterns = []
    for data in (ones, zeros):
        r, c, d = constrain_coo(rows, cols, data, held)
        A = NpCSR((d, (r, c)), shape=(4, 4))
        patterns.append((A.indptr.tolist(), A.indices.tolist()))
    assert patterns[0] == patterns[1]
    # Free stencil of rows 0..2 (7 entries) plus the identity of DOF 3.
    assert len(patterns[1][1]) == 8


def test_no_constraint_returns_the_triplets_unchanged():
    rows, cols, data = _triplets(np.arange(12.0))
    r, c, d = constrain_coo(rows, cols, data, np.zeros(4, dtype=bool))
    np.testing.assert_array_equal(r, rows)
    np.testing.assert_array_equal(c, cols)
    np.testing.assert_array_equal(d, data)


@pytest.mark.parametrize(
    ("rows", "cols", "data", "match"),
    [
        ([0, 1], [0], [1.0, 1.0], "one shape"),
        ([0, 4], [0, 0], [1.0, 1.0], "outside"),
    ],
)
def test_bad_triplets_are_refused(rows, cols, data, match):
    with pytest.raises(ValueError, match=match):
        constrain_coo(np.array(rows), np.array(cols), np.array(data), np.zeros(4, dtype=bool))
