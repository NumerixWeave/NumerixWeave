"""``ticonstit.user_law.ops`` against 3x3 tensor algebra in numpy."""

import inspect

import numpy as np
import pytest
import taichi as ti
from _helpers import chaboche_reference as ref

from ticonstit.user_law import ops

EL = np.array([1.6e11, 7.7e10])
M = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])


@pytest.fixture
def results():
    rng = np.random.default_rng(5)
    n = 20
    a, b = rng.normal(size=(n, 6)), rng.normal(size=(n, 6))
    a[0] = [3.0, 3.0, 3.0, 0.0, 0.0, 0.0]
    a[1] = 0.0
    a[2] *= 1.0e180  # q_mises must not overflow in the squares
    out = np.zeros((n, 21))
    mats = np.zeros((n, 3, 6, 6))
    v6 = ti.types.vector(6, ti.f64)

    @ti.kernel
    def run(
        x: ti.types.ndarray(dtype=ti.f64, ndim=2),
        y: ti.types.ndarray(dtype=ti.f64, ndim=2),
        el: ti.types.vector(2, ti.f64),
        o: ti.types.ndarray(dtype=ti.f64, ndim=2),
        m: ti.types.ndarray(dtype=ti.f64, ndim=4),
    ):
        for i in range(x.shape[0]):
            u = v6(ti.f64(0.0))
            v = v6(ti.f64(0.0))
            for k in ti.static(range(6)):
                u[k] = x[i, k]
                v[k] = y[i, k]
            o[i, 0] = ops.trace(u)
            o[i, 1] = ops.ddot(u, v)
            o[i, 2] = ops.q_mises(u)
            d = ops.dev(u)
            s = ops.iso_stress(u, el)
            C = ops.iso_tangent(el)
            P = ops.dev_projector()
            D = ops.dyad(u, v)
            for k in ti.static(range(6)):
                o[i, 3 + k] = d[k]
                o[i, 9 + k] = s[k]
                for c in ti.static(range(6)):
                    m[i, 0, k, c] = C[k, c]
                    m[i, 1, k, c] = P[k, c]
                    m[i, 2, k, c] = D[k, c]

    run(a, b, ti.Vector(EL.tolist(), dt=ti.f64), out, mats)
    return a, b, out, mats


def test_operations_against_tensor_algebra(results):
    a, b, out, mats = results
    for i in range(len(a)):
        A, B = ref.to_tensor(a[i]), ref.to_tensor(b[i])
        size = np.max(np.abs(A))
        tol = {"rtol": 0.0, "atol": 1.0e-14 * size}
        unit = size or 1.0
        np.testing.assert_allclose(out[i, 0], np.trace(A), **tol)
        np.testing.assert_allclose(out[i, 1], np.sum(A * B), rtol=0, atol=2.0e-14 * size)
        np.testing.assert_allclose(out[i, 2] / unit, ref.mises(A / unit), rtol=1e-14, atol=1e-15)
        np.testing.assert_allclose(out[i, 3:9], ref.to_voigt(ref.dev(A)), **tol)
        sigma = EL[0] * np.trace(A) * np.eye(3) + 2.0 * EL[1] * ref.dev(A)
        np.testing.assert_allclose(out[i, 9:15], ref.to_voigt(sigma), rtol=0, atol=1e-2 * size)
        C, P, D = mats[i]
        np.testing.assert_allclose(C @ b[i], EL[0] * np.sum(b[i, :3]) * np.array([1, 1, 1, 0, 0, 0])
                                   + 2.0 * EL[1] * ref.to_voigt(ref.dev(B)), rtol=0, atol=1e-3)  # fmt: skip
        np.testing.assert_allclose(P @ b[i], ref.to_voigt(ref.dev(B)), rtol=0, atol=1e-15 * 10)
        # dyad(a, b) maps e to a (b : e).
        e = a[3]
        np.testing.assert_allclose(D @ e, a[i] * (b[i] @ M @ e), rtol=0, atol=1e-14 * size * 10)
    assert out[0, 2] == 0.0 and out[1, 2] == 0.0
    assert mats[0, 0, 3, 3] == 2.0 * EL[1]


def test_names_and_signatures():
    expected = {
        "trace": ["a"],
        "dev": ["a"],
        "ddot": ["a", "b"],
        "q_mises": ["a"],
        "iso_stress": ["eps", "el"],
        "iso_tangent": ["el"],
        "dev_projector": [],
        "dyad": ["a", "b"],
    }
    assert sorted(ops.__all__) == sorted(expected)
    for name, args in expected.items():
        assert list(inspect.signature(getattr(ops, name)).parameters) == args, name
