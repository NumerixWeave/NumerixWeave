"""``Math.Tensor_Ops`` field kernels agree with the numpy reference on
random (including rectangular and higher-rank) operands.
"""

import numpy as np
import pytest
import taichi as ti

from tifft.Math.Tensor_Ops import (
    N_inner_product,
    T1_outer_T1,
    T2_ddot_T2,
    T2_dot_T1,
    T2_dot_T2,
    T2_dot_T2t,
    T2_outer_T2,
    T4_contract_T2,
    Tn_times_Tn,
    frobenius_norm,
    tensor_trace,
)


def _field(values):
    values = np.asarray(values, dtype=np.float64)
    f = ti.field(dtype=ti.f64, shape=values.shape)
    f.from_numpy(values)
    return f


def _out(shape):
    return ti.field(dtype=ti.f64, shape=shape)


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.mark.parametrize(
    ("op", "a_shape", "b_shape", "reference"),
    [
        (T2_dot_T2, (4, 5), (5, 3), lambda a, b: a @ b),
        (T2_dot_T2, (10, 10), (10, 10), lambda a, b: a @ b),
        (T2_dot_T2t, (4, 5), (3, 5), lambda a, b: a @ b.T),
        (T2_dot_T1, (4, 5), (5,), lambda a, b: a @ b),
        (T1_outer_T1, (3,), (4,), np.outer),
        (T2_outer_T2, (2, 3), (3, 2), lambda a, b: np.einsum("ij,kl->ijkl", a, b)),
        (T4_contract_T2, (2, 3, 3, 2), (3, 2), lambda a, b: np.einsum("ijkl,kl->ij", a, b)),
        (Tn_times_Tn, (5,), (5,), np.multiply),
        (Tn_times_Tn, (2, 3, 4), (2, 3, 4), np.multiply),
    ],
)
def test_binary_products_match_numpy(op, a_shape, b_shape, reference, rng):
    a = rng.standard_normal(a_shape)
    b = rng.standard_normal(b_shape)
    expected = reference(a, b)
    out = _out(expected.shape)
    op(_field(a), _field(b), out)
    np.testing.assert_allclose(out.to_numpy(), expected, atol=1e-10)


def test_isotropic_stiffness_contraction(rng):
    lam, mu = 1.0, 0.5
    eye = np.eye(3)
    C = lam * np.einsum("ij,kl->ijkl", eye, eye) + mu * (
        np.einsum("ik,jl->ijkl", eye, eye) + np.einsum("il,jk->ijkl", eye, eye)
    )
    eps = rng.standard_normal((3, 3))
    eps = 0.5 * (eps + eps.T)
    out = _out((3, 3))
    T4_contract_T2(_field(C), _field(eps), out)
    np.testing.assert_allclose(out.to_numpy(), lam * np.trace(eps) * eye + 2 * mu * eps, atol=1e-10)


@pytest.mark.parametrize("shape", [(5,), (3, 4)])
def test_scalar_reductions_match_numpy(shape, rng):
    a = rng.standard_normal(shape)
    b = rng.standard_normal(shape)
    assert N_inner_product(_field(a), _field(b)) == pytest.approx(np.sum(a * b), abs=1e-10)
    if len(shape) == 2:
        assert T2_ddot_T2(_field(a), _field(b)) == pytest.approx(np.sum(a * b), abs=1e-10)
        assert frobenius_norm(_field(a), _field(a)) == pytest.approx(
            np.linalg.norm(a, "fro"), abs=1e-10
        )


@pytest.mark.parametrize("size", [2, 3, 10])
def test_tensor_trace_matches_numpy(size, rng):
    a = rng.standard_normal((size, size))
    assert tensor_trace(_field(a)) == pytest.approx(np.trace(a), abs=1e-10)
