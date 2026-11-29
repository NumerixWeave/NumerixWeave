"""Element_class_TL.Element kinematics on Tet4 and HEX8: J, F, det F, C, E, Edot, B, BNL and G."""

import gc
import os

import numpy as np
import pytest
import taichi as ti

from tifem.Elements.Element_class_TL import Element
from tifem.Ref_elements.HEX8 import Hexahedron8R
from tifem.Ref_elements.Tet4 import Tet4
from tifem.utils.math_utils import swap_indices

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

TET4_NODES = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
TET4_ZERO = [[0.0, 0.0, 0.0]] * 4

HEX8_REF_NODES = [
    [-1.0, -1.0, -1.0],
    [1.0, -1.0, -1.0],
    [1.0, 1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
    [1.0, -1.0, 1.0],
    [1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0],
]


@pytest.fixture(autouse=True)
def _fresh_taichi():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)


@pytest.fixture
def tet4():
    return Element(Tet4())


@pytest.fixture
def hex8():
    return Element(Hexahedron8R())


def _bnl_norm2(elem, nodes, disp):
    """Squared Frobenius norm of get_BNL(0, nodes, disp)."""
    ncol = 3 * elem.nverts

    @ti.kernel
    def run() -> ti.f64:
        BNL = elem.get_BNL(0, elem.N3vec(nodes), elem.N3vec(disp))
        total = 0.0
        for row in ti.static(range(6)):
            for col in ti.static(range(ncol)):
                total += BNL[row, col] ** 2
        return total

    return run()


def _edot(elem, U1, U2, dt=1.0):
    @ti.kernel
    def run() -> ti.types.vector(6, ti.f64):
        Edot, _F, _FD, _Jdet = elem.get_Edot(
            0, elem.N3vec(TET4_NODES), elem.N3vec(U1), elem.N3vec(U2), dt
        )
        return Edot

    return run().to_numpy()


def _hex8_G(elem):
    ndof = elem.ndof
    G_out = ti.field(ti.f64, shape=(9, ndof))

    @ti.kernel
    def fill():
        G = elem.get_G(0, elem.N3vec(HEX8_REF_NODES))
        for r, c in ti.ndrange(9, ndof):
            G_out[r, c] = G[r, c]

    fill()
    return G_out.to_numpy()


def test_voigt_roundtrip(tet4):
    @ti.kernel
    def run() -> ti.f64:
        mat = ti.Matrix([[1.0, 0.5, 0.3], [0.5, 2.0, 0.4], [0.3, 0.4, 3.0]])
        mat_back = tet4.from_voigt(tet4.to_voigt(mat))
        diff = 0.0
        for i, j in ti.static(ti.ndrange(3, 3)):
            diff += (mat[i, j] - mat_back[i, j]) ** 2
        return diff

    assert run() < 1e-20


def test_jacobian_determinant_scales_with_element_volume(tet4):
    @ti.kernel
    def jdet(scale: ti.f64) -> ti.f64:
        nodes = tet4.N3vec(
            [[0.0, 0.0, 0.0], [scale, 0.0, 0.0], [0.0, scale, 0.0], [0.0, 0.0, scale]]
        )
        J, _dN = tet4.Jacobian_mat(0, nodes)
        return J.determinant()

    assert jdet(2.0) == pytest.approx(8.0, abs=1e-10)
    assert jdet(0.5) == pytest.approx(0.125, abs=1e-10)


def test_zero_displacement_gives_identity_F_unit_detF_identity_C_and_zero_E(tet4):
    out = ti.field(ti.f64, shape=(4,))

    @ti.kernel
    def run():
        nodes = tet4.N3vec(TET4_NODES)
        U = tet4.N3vec(TET4_ZERO)
        _Jdet, _dN, F, detF = tet4.get_DefGrad(0, nodes, U)
        C, _F, _J = tet4.get_C(0, nodes, U)
        E_voigt, _F2, _J2 = tet4.get_E(0, nodes, U)
        dF = 0.0
        dC = 0.0
        for i in ti.static(range(3)):
            for j in ti.static(range(3)):
                expected = 1.0 if i == j else 0.0
                dF += (F[i, j] - expected) ** 2
                dC += (C[i, j] - expected) ** 2
        dE = 0.0
        for i in ti.static(range(6)):
            dE += E_voigt[i] ** 2
        out[0] = detF
        out[1] = dF
        out[2] = dC
        out[3] = dE

    run()
    detF, dF, dC, dE = out.to_numpy()
    assert detF == pytest.approx(1.0, abs=1e-10)
    assert dF < 1e-20
    assert dC < 1e-20
    assert dE < 1e-20


def test_detF_positive_for_stretch_and_inversion_raises_warning_count(tet4):
    out = ti.field(ti.f64, shape=())

    @ti.kernel
    def run(ux: ti.f64):
        U = tet4.N3vec([[0.0, 0.0, 0.0], [ux, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        _Jdet, _dN, _F, detF = tet4.get_DefGrad(0, tet4.N3vec(TET4_NODES), U)
        out[None] = detF

    tet4.reset_detF_warnings()
    run(0.1)
    assert out[None] > 0.0
    assert tet4.check_detF_warnings() == 0

    tet4.reset_detF_warnings()
    run(-2.0)
    assert tet4.check_detF_warnings() > 0


def test_domain_sf_scalar_distributes_gauss_point_integral(tet4):
    @ti.kernel
    def run() -> ti.f64:
        nodes = tet4.N3vec(TET4_NODES)
        scalar_vals = tet4.Nvec([1.0, 2.0, 3.0, 4.0])
        J, _ = tet4.Jacobian_mat(0, nodes)
        Jdet = J.determinant()
        contrib = tet4.Domain_SF_Scalar(0, scalar_vals, Jdet)
        total = 0.0
        for i in ti.static(range(tet4.nverts)):
            total += contrib[i]
        gp_val = 0.25 * (scalar_vals[0] + scalar_vals[1] + scalar_vals[2] + scalar_vals[3])
        return (total - gp_val * Jdet * tet4.GPs[0][3]) ** 2

    assert run() < 1e-20


def test_get_edot_dev_matches_metric_deviator_for_identity_metric(tet4):
    @ti.kernel
    def run() -> ti.f64:
        G_cov = ti.Vector([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], ti.f64)
        G_cnt = ti.Vector([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], ti.f64)
        Edot = ti.Vector([0.3, -0.1, -0.2, 0.05, 0.0, -0.05], ti.f64)
        dev = tet4.get_Edot_dev(G_cov, G_cnt, Edot)
        hyd3 = (Edot.dot(G_cnt) + Edot[3:].dot(G_cnt[3:])) / 3.0
        SEVCO = Edot - hyd3 * G_cov
        SEVCN = swap_indices(SEVCO, G_cnt)
        expected = ti.sqrt(ti.abs((2.0 / 3.0) * (SEVCO.dot(SEVCN) + SEVCO[3:].dot(SEVCN[3:]))))
        return (dev - expected) ** 2

    assert run() < 1e-20


def test_get_edot_zero_for_no_motion(tet4):
    np.testing.assert_allclose(_edot(tet4, TET4_ZERO, TET4_ZERO), np.zeros(6), atol=1e-10)


def test_get_edot_uniaxial_rate_is_F11_times_F11dot(tet4):
    U1 = [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    U2 = [[0.0, 0.0, 0.0], [0.12, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    expected = np.array([1.1 * 0.02, 0.0, 0.0, 0.0, 0.0, 0.0])
    np.testing.assert_allclose(_edot(tet4, U1, U2), expected, atol=1e-10)


def test_get_edot_simple_shear_rate_is_half_gamma(tet4):
    gamma = 0.01
    U2 = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [gamma, 0.0, 0.0], [0.0, 0.0, 0.0]]
    expected = np.array([0.0, 0.0, 0.0, 0.5 * gamma, 0.0, 0.0])
    np.testing.assert_allclose(_edot(tet4, TET4_ZERO, U2), expected, atol=1e-10)


def test_get_bnl_zero_for_zero_displacement_and_rigid_translation(tet4):
    assert _bnl_norm2(tet4, TET4_NODES, TET4_ZERO) < 1e-20
    assert _bnl_norm2(tet4, TET4_NODES, [[0.05, 0.0, 0.0]] * 4) < 1e-20


def test_get_bnl_nonzero_for_stretch_tet4_and_hex8(tet4, hex8):
    stretch_tet = [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    assert _bnl_norm2(tet4, TET4_NODES, stretch_tet) > 0.0

    stretch_hex = [[0.1 * (x + 1.0), 0.0, 0.0] for x, _y, _z in HEX8_REF_NODES]
    norm2 = _bnl_norm2(hex8, HEX8_REF_NODES, stretch_hex)
    assert np.isfinite(norm2) and norm2 > 0.0


def test_get_g_geometric_tangent_is_symmetric_block_form(hex8):
    G = _hex8_G(hex8)
    S = np.array([[120.0, 30.0, -15.0], [30.0, -45.0, 22.0], [-15.0, 22.0, 60.0]])
    S_hat = np.kron(np.eye(3), S)
    K_geo = G.T @ S_hat @ G

    np.testing.assert_allclose(K_geo, K_geo.T, rtol=1e-10, atol=1e-10)
    assert np.max(np.abs(K_geo)) > 1e-8
    dN = np.array([G[0:3, 3 * i] for i in range(hex8.nverts)])
    expected = np.kron(dN @ S @ dN.T, np.eye(3))
    np.testing.assert_allclose(K_geo, expected, atol=1e-8)


def test_get_g_uses_reference_dN_dX_consistent_with_get_b(hex8):
    ndof, nverts = hex8.ndof, hex8.nverts
    G = _hex8_G(hex8)
    B_out = ti.field(ti.f64, shape=(6, ndof))
    dN_out = ti.field(ti.f64, shape=(nverts, 3))

    @ti.kernel
    def fill():
        nodes = hex8.N3vec(HEX8_REF_NODES)
        B = hex8.get_B(0, nodes)
        _J, dN_dxyz = hex8.Jacobian_mat(0, nodes)
        for r, c in ti.ndrange(6, ndof):
            B_out[r, c] = B[r, c]
        for i, k in ti.static(ti.ndrange(nverts, 3)):
            dN_out[i, k] = dN_dxyz[i, k]

    fill()
    B = B_out.to_numpy()
    dN = dN_out.to_numpy()
    for i in range(nverts):
        for blk in range(3):
            np.testing.assert_allclose(G[3 * blk : 3 * blk + 3, 3 * i + blk], dN[i], atol=1e-12)
            assert B[blk, 3 * i + blk] == pytest.approx(dN[i, blk], abs=1e-12)
