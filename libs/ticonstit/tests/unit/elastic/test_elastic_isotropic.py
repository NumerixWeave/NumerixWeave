"""``ElasticIsotropic.apply_C``: the isotropic ``C : t`` contraction, which depends
only on ``sym(t)`` and agrees with the ``get_Lmat`` Voigt matrix."""

from __future__ import annotations

import gc

import numpy as np
import pytest
import taichi as ti

from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic


@pytest.fixture(scope="module")
def taichi_env():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    yield
    gc.collect()
    ti.reset()


@ti.data_oriented
class _ApplyCHarness:
    """Drives the ``@ti.func`` ``apply_C`` from a kernel (material as a member,
    not a ``ti.template()`` arg)."""

    def __init__(self, mat: ElasticIsotropic):
        self.mat = mat
        self.tin = ti.Matrix.field(3, 3, ti.f64, shape=())
        self.out = ti.Matrix.field(3, 3, ti.f64, shape=())

    @ti.kernel
    def run(self):
        self.out[None] = self.mat.apply_C(self.tin[None])


def test_apply_C_matches_isotropic_hooke_on_nonsymmetric_input(taichi_env):
    """apply_C(t) == Lame·tr(t)·I + 2μ·sym(t) for a deliberately non-symmetric t."""
    mat = ElasticIsotropic({"E": 2.08e4, "nu": 0.3, "rho": 1.0})
    h = _ApplyCHarness(mat)

    t = np.array(
        [
            [1.0e-3, 2.0e-4, -1.0e-4],
            [3.0e-4, -5.0e-4, 1.0e-4],
            [0.0, 2.0e-4, 3.0e-4],
        ],
        dtype=np.float64,
    )
    h.tin[None] = t
    h.run()
    got = h.out.to_numpy()

    sym = 0.5 * (t + t.T)
    expected = mat.Lame * np.trace(t) * np.eye(3) + 2.0 * mat.mu * sym
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-15)
    # minor symmetry ⇒ apply_C(t) depends only on sym(t)
    h.tin[None] = sym
    h.run()
    np.testing.assert_allclose(h.out.to_numpy(), got, rtol=1e-13, atol=1e-15)


def test_apply_C_consistent_with_get_Lmat_voigt(taichi_env):
    """apply_C(symmetric ε) equals the get_Lmat() Voigt contraction C_voigt·ε_voigt
    (engineering-shear Voigt), confirming the two C representations agree."""
    mat = ElasticIsotropic({"E": 7.0e4, "nu": 0.25, "rho": 1.0})
    h = _ApplyCHarness(mat)

    eps = np.array(
        [
            [2.0e-3, 5.0e-4, -3.0e-4],
            [5.0e-4, -1.0e-3, 4.0e-4],
            [-3.0e-4, 4.0e-4, 1.5e-3],
        ],
        dtype=np.float64,
    )
    h.tin[None] = eps
    h.run()
    got = h.out.to_numpy()

    # get_Lmat with engineering shear (is_eng=2): ε_voigt uses 2·ε_offdiag.
    Lame, mu = mat.Lame, mat.mu
    L1L2 = Lame + 2 * mu
    C6 = np.array(
        [
            [L1L2, Lame, Lame, 0, 0, 0],
            [Lame, L1L2, Lame, 0, 0, 0],
            [Lame, Lame, L1L2, 0, 0, 0],
            [0, 0, 0, 2 * mu, 0, 0],
            [0, 0, 0, 0, 2 * mu, 0],
            [0, 0, 0, 0, 0, 2 * mu],
        ]
    )
    e_v = np.array([eps[0, 0], eps[1, 1], eps[2, 2], eps[0, 1], eps[0, 2], eps[1, 2]])
    s_v = C6 @ e_v
    expected = np.array(
        [
            [s_v[0], s_v[3], s_v[4]],
            [s_v[3], s_v[1], s_v[5]],
            [s_v[4], s_v[5], s_v[2]],
        ]
    )
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-15)
