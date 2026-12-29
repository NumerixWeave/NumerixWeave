"""Voigt convention of tifem's element stiffness against the storage names of
``ti.nw.elements.stiffness_block`` (engine capabilities 44), on the reference path.

tifem's elements build B with tensorial shear rows (``IS_ENG = 0.5``) and assemble
``K = B^T M C B w`` with ``M = diag(1, 1, 1, 2, 2, 2)`` (``_tl_material_tangent`` with
``BNL = 0``, the composite-boxel stiffness kernel). The order is (xx, yy, zz, xy, xz, yz)
everywhere. For that to be the stiffness of the material, ``C`` must map the tensorial
strain to the stress: ``C = C_gamma M``, where ``C_gamma`` is the usual engineering-shear
matrix. That is the engine's ``voigt`` storage (shear columns doubled, used with tensorial
strain; see ``ticonstit.CompositeBoxelMandel``). ``voigt_gamma`` is ``C_gamma`` itself and
``mandel`` is ``S C_gamma S`` with ``S = diag(1, 1, 1, sqrt2, sqrt2, sqrt2)``.

The test checks the three forms against each other in NumPy, and tifem's assembled block
against the ``voigt`` form, so a native path passing ``C`` unchanged with
``storage="voigt"`` gives the same block. It runs without the engine.
"""

import numpy as np
import pytest
import taichi as ti

from tifem.Elements.Element_class_TL import Element
from tifem.Ref_elements.HEX8 import Hexahedron8R

_ORDER = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
_M = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
_S = np.diag([1.0, 1.0, 1.0, np.sqrt(2.0), np.sqrt(2.0), np.sqrt(2.0)])


def _c_gamma(rng):
    """A general (anisotropic, major-symmetric) engineering-shear Voigt stiffness."""
    A = rng.standard_normal((6, 6))
    return A @ A.T + 6.0 * np.eye(6)


def _b_gamma(grad):
    """Engineering-shear B (6, 3) of one node: gamma_xy = du/dy + dv/dx."""
    B = np.zeros((6, 3))
    for row, (i, j) in enumerate(_ORDER):
        B[row, i] += grad[j]
        if i != j:
            B[row, j] += grad[i]
    return B


def _block_from_storage(grad_a, grad_b, C, storage, w):
    """K_ab (3x3) from the storage definitions above."""
    Ba, Bb = _b_gamma(grad_a), _b_gamma(grad_b)
    if storage == "voigt_gamma":
        Cg = C
    elif storage == "voigt":
        Cg = C @ np.linalg.inv(_M)
    elif storage == "mandel":
        Cg = np.linalg.inv(_S) @ C @ np.linalg.inv(_S)
    else:
        raise ValueError(storage)
    return Ba.T @ Cg @ Bb * w


def test_storage_forms_agree_in_numpy():
    rng = np.random.default_rng(20261220)
    Cg = _c_gamma(rng)
    ga, gb = rng.standard_normal(3), rng.standard_normal(3)
    ref = _block_from_storage(ga, gb, Cg, "voigt_gamma", 0.7)
    np.testing.assert_allclose(_block_from_storage(ga, gb, Cg @ _M, "voigt", 0.7), ref, rtol=1e-14)
    np.testing.assert_allclose(
        _block_from_storage(ga, gb, _S @ Cg @ _S, "mandel", 0.7), ref, rtol=1e-14
    )


@pytest.fixture
def hex8():
    ti.init(arch=ti.cpu, default_fp=ti.f64, offline_cache=False)
    yield Element(Hexahedron8R())
    ti.reset()


def test_tifem_material_tangent_is_the_voigt_storage(hex8):
    """``_tl_material_tangent`` (BNL = 0) per node pair equals the ``voigt`` block of C."""
    el = hex8
    assert el.IS_ENG == 0.5
    from tifem.FE_integrators._tl_assembly import TLAssemblerMixin

    rng = np.random.default_rng(7)
    nv = el.nverts
    grads = rng.standard_normal((nv, 3))
    Cv = _c_gamma(rng) @ _M  # tifem / engine ``voigt`` storage
    w = 0.37
    G = ti.Matrix.field(nv, 3, ti.f64, shape=())
    C = ti.Matrix.field(6, 6, ti.f64, shape=())
    K = ti.Matrix.field(3 * nv, 3 * nv, ti.f64, shape=())
    G[None] = grads.tolist()
    C[None] = Cv.tolist()
    mixin = TLAssemblerMixin()

    @ti.kernel
    def run():
        B = el.get_B_from_grad(G[None])
        K[None] = mixin._tl_material_tangent(C[None], B, B * 0, ti.f64(w))

    run()
    Kn = K.to_numpy()
    for a in range(nv):
        for b in range(nv):
            expected = _block_from_storage(grads[a], grads[b], Cv, "voigt", w)
            np.testing.assert_allclose(
                Kn[3 * a : 3 * a + 3, 3 * b : 3 * b + 3],
                expected,
                rtol=0,
                atol=64 * np.finfo(np.float64).eps * np.abs(expected).max(),
                err_msg=f"pair {a},{b}",
            )
