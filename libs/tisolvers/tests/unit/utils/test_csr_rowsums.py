"""``csr_abs_row_sums`` gives each Gershgorin caller its own summation method bitwise
(``add.at``, ``bincount``, ``reduceat``); the methods are not interchangeable.
"""

import numpy as np
import pytest
import scipy.sparse as sp

from tisolvers.eigen.preconditioners import gershgorin_upper_bound
from tisolvers.linear._csr import as_npcsr
from tisolvers.linear.multigrid_vcycle import _gershgorin_lambda_max
from tisolvers.linear.supernode_aggregation import _jacobi_gershgorin
from tisolvers.utils.csr_rowsums import METHODS, csr_abs_row_sums

pytestmark = pytest.mark.unit


def _legacy_add_at(A):
    n = A.shape[0]
    abs_row_sum = np.zeros(n, dtype=np.float64)
    if n > 0 and A.nnz:
        rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(A.indptr.astype(np.int64)))
        np.add.at(abs_row_sum, rows, np.abs(A.data))
    return abs_row_sum


def _legacy_gershgorin_lambda_max(A_csr):
    A = A_csr.tocsr()
    d = A.diagonal()
    n = A.shape[0]
    abs_row_sum = _legacy_add_at(A)
    d_abs = np.abs(np.where(np.abs(d) > 0.0, d, 1.0))
    return float(np.max(abs_row_sum / d_abs)) if n > 0 else 1.0


def _legacy_jacobi_gershgorin(A, dinv):
    rows = np.repeat(np.arange(A.shape[0], dtype=np.int64), np.diff(A.indptr.astype(np.int64)))
    abs_row_sum = np.bincount(rows, weights=np.abs(A.data), minlength=A.shape[0])
    return float(np.max(abs_row_sum * np.abs(dinv)))


def _legacy_gershgorin_upper_bound(matrix, inverse_diagonal=None):
    indptr = np.asarray(matrix.indptr)
    data = np.abs(np.asarray(matrix.data, dtype=np.float64))
    rows = np.add.reduceat(data, indptr[:-1]) if data.size else np.zeros(indptr.size - 1)
    rows[np.diff(indptr) == 0] = 0.0
    if inverse_diagonal is not None:
        rows = rows * np.asarray(inverse_diagonal, dtype=np.float64)
    return float(rows.max())


def _spd(n, density, seed, duplicates=False):
    rng = np.random.default_rng(seed)
    b = sp.random(n, n, density=density, random_state=rng, format="csr")
    a = (b + b.T) * 0.5
    a = a + sp.identity(n) * (np.abs(a).sum(axis=1).max() + 1.0)
    if duplicates:  # explicit duplicate stored entries, summed per row by the callers
        coo = a.tocoo()
        a = sp.csr_matrix(
            (
                np.concatenate([coo.data, 0.25 * coo.data]),
                (np.concatenate([coo.row, coo.row]), np.concatenate([coo.col, coo.col])),
            ),
            shape=a.shape,
        )
    return a.tocsr()


CASES = [
    (40, 0.2, False),
    (257, 0.05, False),
    (600, 0.02, True),
    (400, 0.4, False),
    (60, 0.0, False),
]


@pytest.mark.parametrize(("n", "density", "duplicates"), CASES)
def test_callers_match_their_inlined_references_bitwise(n, density, duplicates):
    a = _spd(n, density, 1000 + n, duplicates)
    dinv = 1.0 / np.where(np.abs(a.diagonal()) > 0.0, a.diagonal(), 1.0)
    assert _gershgorin_lambda_max(a) == _legacy_gershgorin_lambda_max(a)
    assert _gershgorin_lambda_max(a.astype(np.float32)) == _legacy_gershgorin_lambda_max(
        a.astype(np.float32)
    )
    assert _jacobi_gershgorin(as_npcsr(a), dinv) == _legacy_jacobi_gershgorin(as_npcsr(a), dinv)
    assert gershgorin_upper_bound(a) == _legacy_gershgorin_upper_bound(a)
    assert gershgorin_upper_bound(a, dinv) == _legacy_gershgorin_upper_bound(a, dinv)


@pytest.mark.parametrize(("n", "density", "duplicates"), CASES)
def test_helper_methods_match_their_primitives_bitwise(n, density, duplicates):
    a = _spd(n, density, 2000 + n, duplicates)
    add_at = csr_abs_row_sums(a.indptr, a.data, n, method="add_at")
    assert add_at.tobytes() == _legacy_add_at(a).tobytes()
    rows = np.repeat(np.arange(n), np.diff(a.indptr))
    bincount = csr_abs_row_sums(a.indptr, a.data, n, method="bincount")
    assert bincount.tobytes() == np.bincount(rows, weights=np.abs(a.data), minlength=n).tobytes()
    reduceat = csr_abs_row_sums(a.indptr, a.data, n, method="reduceat")
    if a.nnz:
        ref = np.add.reduceat(np.abs(a.data), a.indptr[:-1])
        ref[np.diff(a.indptr) == 0] = 0.0
        assert reduceat.tobytes() == ref.tobytes()
    # sequential methods agree with each other; the pairwise one is only close
    assert add_at.tobytes() == bincount.tobytes()
    np.testing.assert_allclose(reduceat, add_at, rtol=1e-14)


def test_the_methods_are_not_interchangeable_on_a_long_row():
    """One row ``[1, 2^-53 x 200]``: sequential sums drop every tail term, pairwise keeps them."""
    values = np.concatenate([[1.0], np.full(200, 2.0**-53)])
    indptr = np.array([0, values.size])
    sequential = csr_abs_row_sums(indptr, values, 1, method="add_at")
    assert sequential[0] == 1.0
    assert csr_abs_row_sums(indptr, values, 1, method="bincount")[0] == sequential[0]
    assert csr_abs_row_sums(indptr, values, 1, method="reduceat")[0] != sequential[0]


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError, match="method"):
        csr_abs_row_sums(np.array([0, 0]), np.zeros(0), 1, method="pairwise")


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    ("indptr", "expected"),
    [
        ([0, 3, 3], [6.0, 0.0]),
        ([0, 0, 2, 3, 3, 3], [0.0, 3.0, 3.0, 0.0, 0.0]),
        ([0, 0, 0], [0.0, 0.0]),
    ],
)
def test_empty_rows_sum_to_zero_also_at_the_end(method, indptr, expected):
    """Trailing empty rows start at ``len(data)``, which ``reduceat`` rejects as an index."""
    indptr = np.asarray(indptr, dtype=np.int64)
    data = np.array([1.0, -2.0, 3.0])[: indptr[-1]]
    sums = csr_abs_row_sums(indptr, data, indptr.size - 1, method=method)
    np.testing.assert_array_equal(sums, expected)
