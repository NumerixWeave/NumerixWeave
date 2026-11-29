"""``PackedTriangularBlockOperator``: L Y and L^T Y equal numpy for every lane count, with and
without compensation, in strict and fast math.
"""

import gc

import numpy as np
import pytest
import taichi as ti

from tisolvers.linear import PackedTriangularBlockOperator, pack_triangles
from tisolvers.utils.reductions import fast_math_enabled

pytestmark = pytest.mark.unit

N = 97  # not a multiple of any lane count: ragged lane trip counts on every row
C = 6


def factor(n, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((n, n))
    return np.linalg.cholesky(A @ A.T + n * np.eye(n))


def fields(n, c, seed=1):
    Y = np.random.default_rng(seed).standard_normal((n, c))
    inp = ti.field(ti.f64, shape=(n, c))
    out = ti.field(ti.f64, shape=(n, c))
    inp.from_numpy(Y)
    return Y, inp, out


def test_pack_triangles_layout():
    L = np.tril(np.arange(1.0, 17.0).reshape(4, 4))
    lower, upper = pack_triangles(L)
    assert lower.size == upper.size == 10
    # row i of L: L[i, 0..i]
    np.testing.assert_array_equal(lower, [1, 5, 6, 9, 10, 11, 13, 14, 15, 16])
    # row i of L^T: L[i.., i]
    np.testing.assert_array_equal(upper, [1, 5, 9, 13, 6, 10, 14, 11, 15, 16])


@pytest.mark.parametrize("lanes", [1, 3, 32])
@pytest.mark.parametrize("compensated", [True, False])
@pytest.mark.parametrize("columns", [1, 4, C])
def test_lower_and_upper_match_numpy(lanes, compensated, columns):
    L = factor(N)
    Y, inp, out = fields(N, C)
    op = PackedTriangularBlockOperator(L, max_columns=C, lanes=lanes, compensated=compensated)
    scale = np.abs(L).sum(axis=1).max() * np.abs(Y).max()
    op.apply_lower(out, inp, columns)
    got = out.to_numpy()[:, :columns]
    assert np.abs(got - L @ Y[:, :columns]).max() <= 1e-13 * scale
    op.apply_upper(out, inp, columns)
    got = out.to_numpy()[:, :columns]
    assert np.abs(got - L.T @ Y[:, :columns]).max() <= 1e-13 * scale


def test_columns_beyond_the_first_are_untouched_and_staged_forms_compose():
    L = factor(N)
    Y, inp, out = fields(N, C)
    out.from_numpy(np.full((N, C), -7.0))
    op = PackedTriangularBlockOperator(L, max_columns=C, lanes=4)
    op.stage(inp, 2)
    op.apply_lower_staged(out, 2)
    result = out.to_numpy()
    np.testing.assert_allclose(result[:, :2], L @ Y[:, :2], rtol=0, atol=1e-12)
    assert (result[:, 2:] == -7.0).all()
    # A caller may overwrite the staged block (the fused D of L^T D L) and continue with L^T.
    Z = np.random.default_rng(5).standard_normal((N, 2))
    staged = op.staged.to_numpy()
    staged[:2] = Z.T
    op.staged.from_numpy(staged)
    op.apply_upper_staged(out, 2)
    np.testing.assert_allclose(out.to_numpy()[:, :2], L.T @ Z, rtol=0, atol=1e-12)


def test_compensation_matters_on_a_cancelling_row():
    """One row of 1, 2^-54 x (n - 1) terms: a plain sum drops the tail, Kahan keeps it."""
    n = 3 * 256 + 1
    L = np.zeros((n, n))
    L[n - 1, :] = 2.0**-54
    L[n - 1, 0] = 1.0
    Y = np.ones((n, 1))
    inp = ti.field(ti.f64, shape=(n, 1))
    out = ti.field(ti.f64, shape=(n, 1))
    inp.from_numpy(Y)
    exact = 1.0 + (n - 1) * 2.0**-54
    results = {}
    for compensated in (True, False):
        op = PackedTriangularBlockOperator(L, max_columns=1, lanes=1, compensated=compensated)
        assert op.guarded == (compensated and fast_math_enabled())
        op.apply_lower(out, inp, 1)
        results[compensated] = float(out.to_numpy()[n - 1, 0])
    # Sequentially every tail term is below half an ulp of 1 and the plain sum is exactly 1.0;
    # fast math may vectorize the plain chain into several accumulators (CPU), which keeps some
    # of the tail, so only the ordering of the errors is asserted for the plain path.
    assert abs(results[True] - exact) <= 2.0**-52
    assert abs(results[False] - exact) > 8 * abs(results[True] - exact)


def test_plain_kahan_without_fast_math():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, fast_math=False)
    L = factor(N)
    Y, inp, out = fields(N, C)
    op = PackedTriangularBlockOperator(L, max_columns=C, lanes=5)
    assert not op.guarded and op.compensated
    op.apply_upper(out, inp, C)
    scale = np.abs(L).sum(axis=1).max() * np.abs(Y).max()
    assert np.abs(out.to_numpy() - L.T @ Y).max() <= 1e-13 * scale


def test_rejects_bad_arguments():
    L = factor(8)
    with pytest.raises(ValueError):
        PackedTriangularBlockOperator(L, max_columns=0)
    with pytest.raises(ValueError):
        PackedTriangularBlockOperator(L, max_columns=2, lanes=0)
    with pytest.raises(ValueError):
        pack_triangles(np.zeros((3, 4)))
    op = PackedTriangularBlockOperator(L, max_columns=2)
    _, inp, out = fields(8, 2)
    with pytest.raises(ValueError):
        op.apply_lower(out, inp, 3)
