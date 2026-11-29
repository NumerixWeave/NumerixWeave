"""``SymmetricallyScaledPreconditioner`` is exactly ``W P W``: symmetric whenever ``P`` is, a
fixed linear map, reading its base and weight at application time.
"""

# NOTE: no ``from __future__ import annotations`` -- Taichi kernels in the
# module under test.

import gc

import numpy as np
import pytest
import taichi as ti

from tisolvers.linear.base import PreconditionerBase
from tisolvers.linear.scaled_preconditioner import SymmetricallyScaledPreconditioner

N = 6  # sites
M = 2  # components per site, as a matrix field
NX = N * M * M


@pytest.fixture(autouse=True)
def _ti():
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN)
    yield
    gc.collect()
    ti.reset()


def _scalar(n):
    b = ti.FieldsBuilder()
    f = ti.field(ti.f64)
    b.dense(ti.i, n).place(f)
    b.finalize()
    return f


def _matrix(n):
    b = ti.FieldsBuilder()
    f = ti.Matrix.field(M, M, dtype=ti.f64)
    b.dense(ti.i, n).place(f)
    b.finalize()
    return f


class _DenseInverse(PreconditionerBase):
    """``P = A^-1`` as a dense matrix, so the product below is checkable exactly."""

    def __init__(self, A):
        self.P = np.linalg.inv(A)
        self.calls = 0

    def apply(self, z, r):
        self.calls += 1
        z.from_numpy((self.P @ r.to_numpy().reshape(NX)).reshape(N, M, M))


def _spd(seed=5, cond=1.0e2):
    rng = np.random.default_rng(seed)
    Q, _ = np.linalg.qr(rng.normal(size=(NX, NX)))
    A = (Q * np.logspace(0.0, np.log10(cond), NX)) @ Q.T
    return 0.5 * (A + A.T)


def _weight_field(w):
    f = _scalar(N)
    f.from_numpy(np.ascontiguousarray(w, dtype=np.float64))
    return f


def _dense(precond):
    """The preconditioner as a dense matrix, one column per unit vector."""
    e, z = _matrix(N), _matrix(N)
    cols = []
    for j in range(NX):
        v = np.zeros(NX)
        v[j] = 1.0
        e.from_numpy(v.reshape(N, M, M))
        precond.apply(z, e)
        cols.append(z.to_numpy().reshape(NX))
    return np.stack(cols, axis=1)


def _scaled(base, w):
    return SymmetricallyScaledPreconditioner(base, _weight_field(w), make_field=lambda: _matrix(N))


def test_the_scaled_preconditioner_is_exactly_w_base_w():
    A = _spd()
    rng = np.random.default_rng(6)
    w = np.exp(rng.normal(size=N))
    base = _DenseInverse(A)
    want = np.diag(np.repeat(w, M * M)) @ base.P @ np.diag(np.repeat(w, M * M))
    got = _dense(_scaled(base, w))
    assert np.allclose(got, want, rtol=1.0e-12, atol=1.0e-12)


def test_it_preserves_the_symmetry_of_its_base():
    """A Chebyshev semi-iteration on ``M A`` is only a legal object if ``M`` is symmetric."""
    A = _spd(seed=7)
    rng = np.random.default_rng(8)
    dense = _dense(_scaled(_DenseInverse(A), np.exp(rng.normal(size=N))))
    assert np.abs(dense - dense.T).max() < 1.0e-12 * np.abs(dense).max()


def test_it_is_a_fixed_linear_operator():
    """Same input, same output bitwise, and additive: a non-flexible GMRES needs both."""
    A = _spd(seed=9)
    rng = np.random.default_rng(10)
    pre = _scaled(_DenseInverse(A), np.exp(rng.normal(size=N)))
    a, b = rng.normal(size=NX), rng.normal(size=NX)
    e, z = _matrix(N), _matrix(N)

    def apply(v):
        e.from_numpy(v.reshape(N, M, M))
        pre.apply(z, e)
        return z.to_numpy().reshape(NX)

    first = apply(a)
    assert np.array_equal(apply(a), first)
    assert np.allclose(apply(a + 3.0 * b), first + 3.0 * apply(b), rtol=1.0e-11, atol=1.0e-12)


def test_the_base_is_read_through_so_a_caller_may_swap_it():
    """The driver hands back a freshly assembled ``Gamma0`` each pass."""
    A, B = _spd(seed=11), _spd(seed=12)
    w = np.full(N, 2.0)
    pre = _scaled(_DenseInverse(A), w)
    first = _dense(pre)
    pre.base = _DenseInverse(B)
    second = _dense(pre)
    assert not np.allclose(first, second)
    assert np.allclose(second, 4.0 * np.linalg.inv(B), rtol=1.0e-12, atol=1.0e-12)


def test_the_weight_is_applied_to_both_sides_not_one():
    """One-sided scaling would be non-symmetric, which is the failure this avoids."""
    A = _spd(seed=13)
    w = np.linspace(0.5, 3.0, N)
    dense = _dense(_scaled(_DenseInverse(A), w))
    wx = np.repeat(w, M * M)
    assert np.allclose(dense, wx[:, None] * np.linalg.inv(A) * wx[None, :], atol=1.0e-12)


def test_the_weight_field_is_refreshed_in_place_and_read_at_application_time():
    """The caller rewrites the same field per pass; nothing is cached from it."""
    A = _spd(seed=14)
    weight = _weight_field(np.ones(N))
    pre = SymmetricallyScaledPreconditioner(_DenseInverse(A), weight, make_field=lambda: _matrix(N))
    before = _dense(pre)
    weight.from_numpy(np.full(N, 3.0))
    after = _dense(pre)
    assert np.allclose(after, 9.0 * before, rtol=1.0e-12, atol=1.0e-12)


def test_it_refuses_what_it_cannot_build():
    A = _spd(seed=15)
    with pytest.raises(ValueError, match="base preconditioner"):
        SymmetricallyScaledPreconditioner(
            None, _weight_field(np.ones(N)), make_field=lambda: _matrix(N)
        )
    with pytest.raises(ValueError, match="lattice"):
        SymmetricallyScaledPreconditioner(
            _DenseInverse(A), _scalar(N + 1), make_field=lambda: _matrix(N)
        )
