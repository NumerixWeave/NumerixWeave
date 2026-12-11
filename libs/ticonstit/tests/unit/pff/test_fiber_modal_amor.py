"""``FiberModalAmorDamage``: the axial modal-Amor basis, the fiber-mode degraded
energy, its stress, tangent and drives, the device/host twin, and every
fail-closed branch of ``axial_modal_amor_basis_from_c4``.  Carrier: a SiC/SiC
warp tow (axis e_x) and its x<->y permuted weft (axis e_y)."""

# NOTE: no ``from __future__ import annotations`` -- Taichi kernels in this module.

import gc
import math

import numpy as np
import pytest
import taichi as ti

from ticonstit.PFF.FiberModalAmorDamage import (
    FiberModalAmorDamage,
    fiber_at1_length,
    fiber_at1_threshold,
    fiber_degradation_host,
    fiber_degradation_slope_host,
    fiber_modal_drives_host,
    fiber_modal_split_host,
)
from ticonstit.PFF.ModalAmorDamage import (
    ModalAmorModes,
    mandel_from_tensor_host,
    tensor_from_mandel_host,
)
from ticonstit.utils.elastic_tensor import (
    MANDEL_HYDROSTATIC,
    AxialModalAmorBasis,
    ModalAmorBasis,
    axial_modal_amor_basis_from_c4,
    mandel_to_tensor4,
    modal_amor_basis_from_c4,
    orthotropic_C4_from_engineering_constants,
    tensor4_to_mandel,
)

KAPPA = 1.0e-4
E2 = 165200.0
NU23 = 0.266
TWIN_RTOL = 1.0e-12
FD_RTOL = 1.0e-9


def _warp_c4():
    return orthotropic_C4_from_engineering_constants(
        195600.0, E2, E2, 0.228, 0.228, NU23, 69300.0, 69300.0, E2 / (2.0 * (1.0 + NU23))
    )


def _weft_c4():
    p = (1, 0, 2)
    C = _warp_c4()
    out = np.empty_like(C)
    for i, j, k, l in np.ndindex(3, 3, 3, 3):
        out[i, j, k, l] = C[p[i], p[j], p[k], p[l]]
    return out


CARRIERS = {
    "warp": (_warp_c4, np.array([1.0, 0.0, 0.0])),
    "weft": (_weft_c4, np.array([0.0, 1.0, 0.0])),
}


def _basis(name):
    make, axis = CARRIERS[name]
    return axial_modal_amor_basis_from_c4(make(), axis)


def _g(d):
    return KAPPA + (1.0 - KAPPA) * (1.0 - d) ** 2


def _g_slope(d):
    return -2.0 * (1.0 - KAPPA) * (1.0 - d)


def _host_stress(basis, eps, d, phi):
    return fiber_modal_split_host(basis, eps, _g(d), fiber_degradation_host(phi, KAPPA))[0]


def _psi(basis, eps, d, phi):
    """Degraded fiber-mode energy evaluated at the host twin's drives."""
    _s, _t, H_d, H_F, psi_minus = fiber_modal_split_host(
        basis, eps, _g(d), fiber_degradation_host(phi, KAPPA)
    )
    return fiber_degradation_host(phi, KAPPA) * H_F + _g(d) * H_d + psi_minus


def _random_state(rng, basis, margin=0.05):
    """A random strain whose traceful modal coefficients are all off zero."""
    weighted = np.asarray(basis.weighted_modes)
    while True:
        raw = rng.normal(scale=1.0e-3, size=(3, 3))
        eps = 0.5 * (raw + raw.T)
        c = weighted @ mandel_from_tensor_host(eps)
        scale = float(np.max(np.abs(c)))
        if all(abs(c[a]) > margin * scale for a in basis.traceful_indices):
            return eps


def _uniaxial_strain(basis, mandel_stress):
    return tensor_from_mandel_host(
        np.linalg.solve(np.asarray(basis.C_mandel), np.asarray(mandel_stress, dtype=np.float64))
    )


# ---------------------------------------------------------------- basis ------


@pytest.mark.parametrize("name", sorted(CARRIERS))
def test_axial_basis_pins_the_tow_numbers(name):
    basis = _basis(name)
    assert isinstance(basis, ModalAmorBasis)
    assert basis.fiber_index == 0
    assert basis.complement_rank == 5
    assert basis.E_axial == pytest.approx(222180.0, abs=1.0)
    np.testing.assert_allclose(
        basis.complement_eigenvalues, [225068.0, 138600.0, 138600.0, 130490.0, 130490.0], atol=1.0
    )
    assert basis.reconstruction_residual <= 1.0e-14
    C_sym = tensor4_to_mandel(CARRIERS[name][0]())
    assert np.linalg.norm(basis.C_mandel - C_sym) <= 1.0e-14 * np.linalg.norm(C_sym)
    q = np.asarray(basis.q_mandel)
    e_a = np.asarray(basis.e_axis_mandel)
    C_perp = np.asarray(basis.C_mandel) - np.outer(q, q) / basis.E_axial
    assert np.max(np.abs(C_perp @ e_a)) <= 1.0e-12 * basis.E_axial
    assert basis.h_dot_w0 > 0.0
    assert float(np.asarray(basis.weighted_modes)[0] @ MANDEL_HYDROSTATIC) == basis.h_dot_w0
    np.testing.assert_allclose(basis.weighted_modes[0], q / math.sqrt(basis.E_axial), rtol=0)
    # Complement modes are exactly orthogonal to e_a; traceful set = {fiber, dilatation}.
    assert np.all(np.asarray(basis.weighted_modes)[1:] @ e_a == 0.0)
    assert basis.traceful_indices == (0, 1)
    np.testing.assert_allclose(basis.eigenvalues[1:], basis.complement_eigenvalues, rtol=0)
    assert basis.eigenvalues[0] == pytest.approx(float(q @ q) / basis.E_axial, rel=1e-14)
    np.testing.assert_allclose(np.linalg.norm(basis.modes, axis=1), 1.0, rtol=1e-14)


def test_axial_basis_is_identical_for_plus_and_minus_axis_and_keeps_the_sign():
    plus = axial_modal_amor_basis_from_c4(_warp_c4(), [2.0, 0.0, 0.0])
    minus = axial_modal_amor_basis_from_c4(_warp_c4(), [-1.0, 0.0, 0.0])
    np.testing.assert_array_equal(plus.weighted_modes, minus.weighted_modes)
    np.testing.assert_array_equal(plus.axis, [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(minus.axis, [-1.0, 0.0, 0.0])
    with pytest.raises(AttributeError):
        plus.E_axial = 1.0


@pytest.mark.parametrize("name", sorted(CARRIERS))
def test_energy_identity_has_no_cross_term(name):
    basis = _basis(name)
    rng = np.random.default_rng(20260926)
    weighted = np.asarray(basis.weighted_modes)
    for _ in range(20):
        raw = rng.normal(scale=1.0e-3, size=(3, 3))
        eps_m = mandel_from_tensor_host(0.5 * (raw + raw.T))
        total = 0.5 * eps_m @ np.asarray(basis.C_mandel) @ eps_m
        s = float(np.asarray(basis.q_mandel) @ eps_m)
        split = s * s / (2.0 * basis.E_axial) + 0.5 * np.sum((weighted[1:] @ eps_m) ** 2)
        assert split == pytest.approx(total, rel=1.0e-13)


def test_eigen_limit_reproduces_the_modal_amor_eigenbasis():
    C_M = tensor4_to_mandel(_warp_c4())
    C_M[0, 1:3] = 0.0
    C_M[1:3, 0] = 0.0
    C4 = mandel_to_tensor4(C_M)
    axial = axial_modal_amor_basis_from_c4(C4, [1.0, 0.0, 0.0])
    eigen = modal_amor_basis_from_c4(C4)
    np.testing.assert_allclose(
        np.sort(axial.eigenvalues), np.sort(eigen.eigenvalues), rtol=1e-12, atol=0
    )

    def spaces(basis):
        out = {}
        for lam, w in zip(basis.eigenvalues, np.asarray(basis.weighted_modes)):
            key = round(float(lam) / 10.0)
            out[key] = out.get(key, 0.0) + np.outer(w, w)
        return out

    a, e = spaces(axial), spaces(eigen)
    assert sorted(a) == sorted(e)
    for key in a:
        np.testing.assert_allclose(a[key], e[key], atol=1e-9 * float(np.max(np.abs(C_M))))


# ------------------------------------------------------------- the law ------


@pytest.mark.parametrize("name", sorted(CARRIERS))
def test_stress_is_the_energy_gradient_and_the_tangent_its_derivative(name):
    basis = _basis(name)
    rng = np.random.default_rng(7)
    for d, phi in ((0.3, 0.6), (0.0, 0.0), (0.9, 0.2), (1.0, 1.0)):
        for _ in range(6):
            eps = _random_state(rng, basis)
            sigma, C_alg, *_ = fiber_modal_split_host(
                basis, eps, _g(d), fiber_degradation_host(phi, KAPPA)
            )
            sigma_m = mandel_from_tensor_host(sigma)
            eps_m = mandel_from_tensor_host(eps)
            h = 1.0e-4 * float(np.max(np.abs(eps_m)))
            grad = np.zeros(6)
            jac = np.zeros((6, 6))
            for i in range(6):
                step = np.zeros(6)
                step[i] = h
                ep = tensor_from_mandel_host(eps_m + step)
                em = tensor_from_mandel_host(eps_m - step)
                grad[i] = (_psi(basis, ep, d, phi) - _psi(basis, em, d, phi)) / (2 * h)
                jac[:, i] = (
                    mandel_from_tensor_host(_host_stress(basis, ep, d, phi))
                    - mandel_from_tensor_host(_host_stress(basis, em, d, phi))
                ) / (2 * h)
            assert np.max(np.abs(grad - sigma_m)) <= FD_RTOL * np.max(np.abs(sigma_m))
            assert np.max(np.abs(jac - C_alg)) <= FD_RTOL * np.max(np.abs(C_alg))
            np.testing.assert_allclose(
                C_alg @ eps_m, sigma_m, rtol=0, atol=1e-10 * np.max(np.abs(sigma_m))
            )


def test_phi_zero_is_the_complement_law_and_intact_at_d_zero():
    basis = _basis("warp")
    weighted = np.asarray(basis.weighted_modes)
    traces = np.asarray(basis.traces)
    rng = np.random.default_rng(11)
    for _ in range(10):
        eps = _random_state(rng, basis)
        eps_m = mandel_from_tensor_host(eps)
        c = weighted @ eps_m
        for d in (0.0, 0.4, 1.0):
            expected = weighted[0] * c[0]
            for b in range(1, 6):
                closed = b in basis.traceful_indices and traces[b] * c[b] <= 0.0
                expected = expected + (1.0 if closed else _g(d)) * c[b] * weighted[b]
            sigma = mandel_from_tensor_host(_host_stress(basis, eps, d, 0.0))
            np.testing.assert_allclose(
                sigma, expected, rtol=0, atol=1e-12 * np.max(np.abs(expected))
            )
        intact = np.asarray(basis.C_mandel) @ eps_m
        sigma0 = mandel_from_tensor_host(_host_stress(basis, eps, 0.0, 0.0))
        assert np.max(np.abs(sigma0 - intact)) <= 1e-13 * np.max(np.abs(intact))


def test_uniaxial_fiber_stress_drives_only_the_fiber_mode():
    basis = _basis("warp")
    for sigma in (100.0, 1682.6):
        eps = _uniaxial_strain(basis, [sigma, 0, 0, 0, 0, 0])
        H_d, H_F, s = fiber_modal_drives_host(basis, eps)
        assert H_d <= 1.0e-30 * sigma**2
        assert abs(H_F * 2.0 * basis.E_axial / sigma**2 - 1.0) <= 1e-12
        assert s == pytest.approx(sigma, rel=1e-12)


@pytest.mark.parametrize(
    "state",
    [
        [0.0, 100.0, 0.0, 0.0, 0.0, 0.0],  # transverse y
        [0.0, 0.0, 100.0, 0.0, 0.0, 0.0],  # transverse z
        [0.0, 0.0, 0.0, 50.0, 0.0, 0.0],  # longitudinal shear ab
        [0.0, 0.0, 0.0, 0.0, 50.0, 0.0],  # longitudinal shear ac
        [-100.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # fiber compression
        [-1682.6, 0.0, 0.0, 0.0, 0.0, 0.0],
    ],
    ids=["trans_y", "trans_z", "shear_ab", "shear_ac", "comp", "comp_Xt"],
)
def test_non_tensile_fiber_states_have_exactly_zero_fiber_drive(state):
    basis = _basis("warp")
    eps = _uniaxial_strain(basis, state)
    _H_d, H_F, _s = fiber_modal_drives_host(basis, eps)
    H_F_split = fiber_modal_split_host(basis, eps, 0.5, 0.5)[3]
    # Host numpy only, so the host BLAS decides the rounding, not the Taichi arch.
    # The fiber coefficient c0 = w0 . eps_m cancels to zero in exact arithmetic. eps_m comes
    # from a linear solve and the dot product sums three nonzero terms. Where the BLAS dot
    # rounds every product (Accelerate on macOS) the cancellation is exact and H_F = 0; where
    # it fuses a product into the sum (OpenBLAS on Linux x64 and arm64) it leaves
    # c0 ~ 3e-18 > 0, the mode classifies open and H_F = c0^2 / 2 ~ 6e-36.
    # Each eps_m entry carries a few ulps of solve error and the dot product adds at most
    # 3 u (u = eps_machine / 2) of sum|w0||eps_m|, so |c0| <= 16 eps_machine sum|w0||eps_m|
    # with margin, and H_F <= (16 eps_machine sum|w0||eps_m|)^2 / 2. w0 carries the square
    # root of the stiffness, so this is (16 eps_machine |eps|)^2 times the stiffness scale,
    # about 1e-31 here against a tensile drive of order 1e-2.
    w0 = np.asarray(basis.weighted_modes, dtype=np.float64)[0]
    c0_bound = (
        16.0 * np.finfo(np.float64).eps * float(np.abs(w0) @ np.abs(mandel_from_tensor_host(eps)))
    )
    bound = 0.5 * c0_bound**2
    assert 0.0 <= H_F <= bound
    assert 0.0 <= H_F_split <= bound


def _uniaxial_modulus(C_alg_mandel, e_a):
    return 1.0 / float(e_a @ np.linalg.solve(C_alg_mandel, e_a))


@pytest.mark.parametrize(
    "d,phi,sigma,expected,rel",
    [
        (1.0, 0.0, 500.0, 1.0, 1e-9),
        (0.0, 1.0, 500.0, 1.1e-4, 0.05),
        (0.0, 1.0, -500.0, 1.0, 1e-12),
    ],
    ids=["bulk_broken_tension", "fiber_broken_tension", "fiber_broken_compression"],
)
def test_uniaxial_fiber_modulus_ratios(d, phi, sigma, expected, rel):
    basis = _basis("warp")
    e_a = np.asarray(basis.e_axis_mandel)
    eps = _uniaxial_strain(basis, sigma * e_a)
    _s, C_deg, *_ = fiber_modal_split_host(basis, eps, _g(d), fiber_degradation_host(phi, KAPPA))
    ratio = _uniaxial_modulus(C_deg, e_a) / _uniaxial_modulus(np.asarray(basis.C_mandel), e_a)
    assert ratio == pytest.approx(expected, rel=rel)
    if phi == 1.0 and sigma > 0:
        # kappa E_a / E1 exactly: the fiber row is the only degraded direction.
        assert _uniaxial_modulus(C_deg, e_a) == pytest.approx(
            1.0 / (1.0 / (KAPPA * basis.E_axial) + (1.0 / 195600.0 - 1.0 / basis.E_axial)),
            rel=1e-9,
        )


# ------------------------------------------------------------ fail closed ------


def _mandel_c4(C_M):
    return mandel_to_tensor4(np.asarray(C_M, dtype=np.float64))


@pytest.mark.parametrize(
    "C4,axis,kwargs,match",
    [
        (np.zeros((6, 6)), [1, 0, 0], {}, "shape"),
        (np.full((3, 3, 3, 3), np.nan), [1, 0, 0], {}, "finite"),
        (None, [1.0, 1.0, 0.0], {}, "not a lattice axis"),
        (None, [1.0, 1e-9, 0.0], {}, "not a lattice axis"),
        (None, [0.0, 0.0, 0.0], {}, "axis is zero"),
        (None, [np.inf, 0.0, 0.0], {}, "axis must be finite"),
        (None, [1.0, 0.0], {}, "axis must have shape"),
        (None, [1.0, 0.0, 0.0], {"reconstruction_rtol": 1e-30}, "reconstruction"),
    ],
    ids=[
        "bad_shape",
        "non_finite",
        "diagonal_axis",
        "near_lattice_axis",
        "zero_axis",
        "inf_axis",
        "axis_shape",
        "reconstruction",
    ],
)
def test_axial_basis_fails_closed(C4, axis, kwargs, match):
    C4 = _warp_c4() if C4 is None else C4
    with pytest.raises(ValueError, match=match):
        axial_modal_amor_basis_from_c4(C4, np.asarray(axis, dtype=np.float64), **kwargs)


def test_axial_basis_refuses_non_symmetric_input():
    C4 = _warp_c4().copy()
    C4[0, 0, 1, 1] *= 1.01  # breaks major symmetry only
    with pytest.raises(ValueError, match="not symmetric"):
        axial_modal_amor_basis_from_c4(C4, [1.0, 0.0, 0.0])


def test_axial_basis_refuses_non_positive_axial_modulus():
    C_M = np.diag([-1.0, 2.0, 2.0, 1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="E_a"):
        axial_modal_amor_basis_from_c4(_mandel_c4(C_M), [1.0, 0.0, 0.0])


def test_axial_basis_refuses_a_rank_deficient_complement():
    C_M = np.diag([4.0, 2.0, 2.0, 1.0, 1.0, 0.0])
    with pytest.raises(ValueError, match=r"rank\(C_perp\) = 4 != 5"):
        axial_modal_amor_basis_from_c4(_mandel_c4(C_M), [1.0, 0.0, 0.0])


def test_axial_basis_refuses_a_negative_complement_eigenvalue():
    C_M = np.diag([4.0, 2.0, 2.0, 1.0, 1.0, -1.0])
    with pytest.raises(ValueError, match="min mu_b"):
        axial_modal_amor_basis_from_c4(_mandel_c4(C_M), [1.0, 0.0, 0.0])


def test_axial_basis_refuses_a_fiber_mode_that_does_not_open_in_tension():
    C_M = np.diag([10.0, 10.0, 10.0, 5.0, 5.0, 5.0])
    C_M[0, 1] = C_M[1, 0] = C_M[0, 2] = C_M[2, 0] = -6.0  # SPD, h . q = -2
    with pytest.raises(ValueError, match=r"h \. w_0"):
        axial_modal_amor_basis_from_c4(_mandel_c4(C_M), [1.0, 0.0, 0.0])


def test_evaluator_refuses_a_non_axial_basis_and_a_bad_kappa():
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN)
    eigen = modal_amor_basis_from_c4(_warp_c4())
    plain_modes = ModalAmorModes(eigen)
    assert plain_modes.has_fiber_row is False
    assert plain_modes.fiber_index == -1
    assert plain_modes.sqrt_E_axial == 0.0

    def g(x):
        return x

    for bad in (eigen, plain_modes, "basis"):
        with pytest.raises(TypeError):
            FiberModalAmorDamage(bad, g, degradation_slope=g, kappa_fiber=KAPPA)
    for kappa in (0.0, 1.0, -1e-4, float("nan")):
        with pytest.raises(ValueError, match="kappa_fiber"):
            FiberModalAmorDamage(_basis("warp"), g, degradation_slope=g, kappa_fiber=kappa)
    model = FiberModalAmorDamage(_basis("warp"), g, degradation_slope=g, kappa_fiber=KAPPA)
    assert model.modes.has_fiber_row and model.modes.fiber_index == 0
    assert model.modes.sqrt_E_axial == pytest.approx(math.sqrt(model.basis.E_axial), rel=1e-15)
    assert model.mechanical_degradation == "fiber_modal_amor"
    assert model.uses_spectral_mechanical_split is True
    assert isinstance(model.basis, AxialModalAmorBasis)
    gc.collect()
    ti.reset()


# ------------------------------------------------------------- AT1 -------------


def test_at1_calibration_helpers():
    ell = fiber_at1_length(2.0, 222180.0, 1682.6, 1.0e-4)
    assert ell == pytest.approx(0.0589, abs=5e-5)
    threshold = fiber_at1_threshold(2.0, ell, 1.0e-4)
    assert threshold == pytest.approx(1682.6**2 / (2.0 * 222180.0), rel=1e-13)
    for bad in ((0.0, 1.0, 1.0, 0.0), (1.0, -1.0, 1.0, 0.0), (1.0, 1.0, np.nan, 0.0)):
        with pytest.raises(ValueError):
            fiber_at1_length(*bad)
    with pytest.raises(ValueError):
        fiber_at1_length(1.0, 1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        fiber_at1_threshold(1.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        fiber_at1_threshold(np.inf, 1.0, 0.0)


def test_fiber_degradation_host():
    assert fiber_degradation_host(0.0, KAPPA) == 1.0
    assert fiber_degradation_host(1.0, KAPPA) == KAPPA
    h = 1e-6
    for phi in (0.1, 0.5, 0.9):
        fd = (fiber_degradation_host(phi + h, KAPPA) - fiber_degradation_host(phi - h, KAPPA)) / (
            2 * h
        )
        assert fiber_degradation_slope_host(phi, KAPPA) == pytest.approx(fd, rel=1e-9)


# ---------------------------------------------------------- device twin ---------

N_TWIN = 24


@pytest.fixture(scope="module")
def device_twin():
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN)

    @ti.data_oriented
    class _Bulk:
        @ti.func
        def degradation(self, d):
            return KAPPA + (1.0 - KAPPA) * (1.0 - d) * (1.0 - d)

        @ti.func
        def degradation_slope(self, d):
            return -2.0 * (1.0 - KAPPA) * (1.0 - d)

    bulk = _Bulk()
    basis = _basis("weft")
    model = FiberModalAmorDamage(
        ModalAmorModes(basis),
        bulk.degradation,
        degradation_slope=bulk.degradation_slope,
        kappa_fiber=KAPPA,
    )
    M3 = ti.Matrix.field(3, 3, dtype=ti.f64, shape=N_TWIN)
    eps_f, deps_f = M3, ti.Matrix.field(3, 3, dtype=ti.f64, shape=N_TWIN)
    dphi = ti.Vector.field(2, dtype=ti.f64, shape=N_TWIN)
    sigma_f = ti.Matrix.field(3, 3, dtype=ti.f64, shape=N_TWIN)
    stress_f = ti.Matrix.field(3, 3, dtype=ti.f64, shape=N_TWIN)
    tangent_f = ti.Vector.field(81, dtype=ti.f64, shape=N_TWIN)
    applied_f = ti.Matrix.field(3, 3, dtype=ti.f64, shape=N_TWIN)
    dsdd_f = ti.Matrix.field(3, 3, dtype=ti.f64, shape=N_TWIN)
    dsdphi_f = ti.Matrix.field(3, 3, dtype=ti.f64, shape=N_TWIN)
    scalars_f = ti.Vector.field(9, dtype=ti.f64, shape=N_TWIN)

    @ti.kernel
    def evaluate():
        for n in range(N_TWIN):
            eps = eps_f[n]
            deps = deps_f[n]
            d = dphi[n][0]
            phi = dphi[n][1]
            sigma, tangent, H_d, H_F, psi_minus = model.eval_small_strain(eps, d, phi)
            sigma_f[n] = sigma
            tangent_f[n] = tangent
            stress_f[n] = model.stress(eps, d, phi)
            applied_f[n] = model.apply_tangent(eps, d, phi, deps)
            dsdd_f[n] = model.dstress_dd(eps, d)
            dsdphi_f[n] = model.dstress_dphi(eps, phi)
            H_d2, H_F2, s = model.drives(eps)
            scalars_f[n] = ti.Vector(
                [
                    H_d,
                    H_F,
                    psi_minus,
                    H_d2,
                    H_F2,
                    s,
                    model.dH_d(eps, deps),
                    model.dH_F(eps, deps),
                    model.modes.fiber_stress_scalar(model.modes.mandel_from_tensor(eps)),
                ],
                dt=ti.f64,
            )

    rng = np.random.default_rng(424242)
    eps_np = np.stack([_random_state(rng, basis) for _ in range(N_TWIN)])
    # Non-symmetric inputs: the law consumes the symmetric part.
    eps_np = eps_np + rng.normal(scale=2e-4, size=eps_np.shape) * np.triu(np.ones((3, 3)), 1)
    deps_np = rng.normal(scale=1e-3, size=(N_TWIN, 3, 3))
    dphi_np = rng.uniform(0.05, 0.95, size=(N_TWIN, 2))
    eps_f.from_numpy(eps_np)
    deps_f.from_numpy(deps_np)
    dphi.from_numpy(dphi_np)
    evaluate()
    out = {
        "basis": basis,
        "eps": eps_np,
        "deps": deps_np,
        "dphi": dphi_np,
        "sigma": sigma_f.to_numpy(),
        "stress": stress_f.to_numpy(),
        "tangent": tangent_f.to_numpy().reshape(N_TWIN, 3, 3, 3, 3),
        "applied": applied_f.to_numpy(),
        "dsdd": dsdd_f.to_numpy(),
        "dsdphi": dsdphi_f.to_numpy(),
        "scalars": scalars_f.to_numpy(),
    }
    yield out
    gc.collect()
    ti.reset()


def _close(a, b, rtol, scale=None):
    scale = max(float(np.max(np.abs(b))), 1e-300) if scale is None else scale
    assert float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) <= rtol * scale


def test_device_twin_matches_host_split(device_twin):
    t = device_twin
    basis = t["basis"]
    for n in range(N_TWIN):
        d, phi = t["dphi"][n]
        sigma, C_alg, H_d, H_F, psi_minus = fiber_modal_split_host(
            basis, t["eps"][n], _g(d), fiber_degradation_host(phi, KAPPA)
        )
        _close(t["sigma"][n], sigma, TWIN_RTOL)
        _close(t["stress"][n], sigma, TWIN_RTOL)
        _close(t["tangent"][n], mandel_to_tensor4(C_alg), TWIN_RTOL)
        sc = t["scalars"][n]
        energy_scale = H_d + H_F + psi_minus
        _close([sc[0], sc[1], sc[2]], [H_d, H_F, psi_minus], TWIN_RTOL, energy_scale)
        hd, hf, s = fiber_modal_drives_host(basis, t["eps"][n])
        _close([sc[3], sc[4]], [hd, hf], TWIN_RTOL, energy_scale)
        assert sc[5] == pytest.approx(s, rel=TWIN_RTOL, abs=1e-12 * abs(sc[5]))
        assert sc[8] == sc[5]
        assert s == pytest.approx(
            float(np.asarray(basis.q_mandel) @ mandel_from_tensor_host(t["eps"][n])), rel=1e-12
        )


def test_device_derivatives_match_host_finite_differences(device_twin):
    t = device_twin
    basis = t["basis"]
    seen_open = seen_closed = False
    for n in range(N_TWIN):
        eps, deps = t["eps"][n], t["deps"][n]
        d, phi = t["dphi"][n]
        sigma = _host_stress(basis, eps, d, phi)
        scale = float(np.max(np.abs(sigma)))

        dsym = 0.5 * (deps + deps.T)
        h = 1.0e-4 * float(np.max(np.abs(eps))) / float(np.max(np.abs(dsym)))
        fd = (
            _host_stress(basis, eps + h * deps, d, phi)
            - _host_stress(basis, eps - h * deps, d, phi)
        ) / (2 * h)
        _close(t["applied"][n], fd, 1e-8, scale / np.max(np.abs(eps)) * np.max(np.abs(dsym)))
        exact = tensor_from_mandel_host(
            fiber_modal_split_host(basis, eps, _g(d), fiber_degradation_host(phi, KAPPA))[1]
            @ mandel_from_tensor_host(deps)
        )
        _close(t["applied"][n], exact, TWIN_RTOL)

        hd = 1e-6
        fd_d = (_host_stress(basis, eps, d + hd, phi) - _host_stress(basis, eps, d - hd, phi)) / (
            2 * hd
        )
        _close(t["dsdd"][n], fd_d, 1e-8, scale)
        fd_phi = (_host_stress(basis, eps, d, phi + hd) - _host_stress(basis, eps, d, phi - hd)) / (
            2 * hd
        )
        _close(t["dsdphi"][n], fd_phi, 1e-8, scale)

        def drives_at(x):
            return np.array(fiber_modal_drives_host(basis, x)[:2])

        fd_H = (drives_at(eps + h * deps) - drives_at(eps - h * deps)) / (2 * h)
        dscale = float(np.sum(drives_at(eps))) / float(np.max(np.abs(eps))) * np.max(np.abs(dsym))
        _close(t["scalars"][n][6:8], fd_H, 1e-8, dscale)
        if fiber_modal_drives_host(basis, eps)[2] > 0.0:
            seen_open = True
        else:
            seen_closed = True
            assert t["scalars"][n][7] == 0.0
            assert np.all(t["dsdphi"][n] == 0.0)
    assert seen_open and seen_closed, "the twin must exercise both fiber branches"
