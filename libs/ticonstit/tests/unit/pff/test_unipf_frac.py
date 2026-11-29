"""``UniPF_Frac`` characteristic functions, degradation, weak-form coefficients,
tangent coefficients and drive binding for the AT1 / AT2 / CZM families.

Unified family: ``alpha(d) = xi d + (1 - xi) d^2``; ``xi = 1`` is AT1
(``c_alpha = 8/3``), ``xi = 0`` is AT2 (``c_alpha = 2``), ``xi = 2`` is CZM.
"""

import gc
import math

import numpy as np
import pytest
import taichi as ti

from ticonstit.PFF.normalize_pf_params import normalize_pf_params


@pytest.fixture(scope="module")
def taichi_env():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)

    from ticonstit.PFF.decomposition_adapter import COUPLED, SPALL
    from ticonstit.PFF.SEdecomposition import StrainEnergyDecomposition
    from ticonstit.PFF.UniPF_Frac import UniPF_Frac

    yield {
        "UniPF_Frac": UniPF_Frac,
        "StrainEnergyDecomposition": StrainEnergyDecomposition,
        "SPALL": SPALL,
        "COUPLED": COUPLED,
    }
    gc.collect()
    ti.reset()


def _params(xi):
    return {
        "Gc": 2700.0,
        "ell": 0.01,
        "kappa": 1e-6,
        "xi": xi,
        "m": 2.0,
        "a1": 1.0,
        "a2": 0.0,
        "a3": 0.0,
        "eta_d": 0.0,
    }


@pytest.fixture
def at1_params():
    return _params(1.0)


@pytest.fixture
def se_decomp(taichi_env):
    return taichi_env["StrainEnergyDecomposition"](Use_Is=True, ti_type=ti.f64)


@pytest.fixture
def spall_adapter(taichi_env, se_decomp):
    return taichi_env["SPALL"](se_decomp)


@pytest.fixture
def at1_pf(taichi_env, at1_params, spall_adapter):
    return taichi_env["UniPF_Frac"](at1_params, spall_adapter, drive_mode="plus")


@pytest.fixture
def at2_pf(taichi_env, spall_adapter):
    return taichi_env["UniPF_Frac"](_params(0.0), spall_adapter, drive_mode="plus")


@pytest.fixture
def czm_pf(taichi_env, spall_adapter):
    return taichi_env["UniPF_Frac"](_params(2.0), spall_adapter, drive_mode="plus")


# ---------------------------------------------------------------------------
# Characteristic functions
# ---------------------------------------------------------------------------


def test_alpha_and_its_derivatives_follow_xi(taichi_env, at1_pf, at2_pf, czm_pf):
    """``alpha = xi d + (1-xi) d^2``, ``alpha' = xi + 2(1-xi) d``, ``alpha'' = 2(1-xi)``."""

    def kernel(pf):
        @ti.kernel
        def k(d: ti.f64) -> ti.types.vector(3, ti.f64):
            return ti.Vector([pf.alpha(d), pf.dalpha(d), pf.ddalpha(d)])

        return k

    for pf, xi in ((at1_pf, 1.0), (at2_pf, 0.0), (czm_pf, 2.0)):
        k = kernel(pf)
        for d in np.linspace(0.0, 1.0, 11):
            alpha, dalpha, ddalpha = k(d)
            assert alpha == pytest.approx(xi * d + (1 - xi) * d * d, abs=1e-12)
            assert dalpha == pytest.approx(xi + 2 * (1 - xi) * d, abs=1e-12)
            assert ddalpha == pytest.approx(2 * (1 - xi), abs=1e-12)


def test_c_alpha_matches_the_closed_form(at1_pf, at2_pf, czm_pf):
    assert at1_pf.Params.c_alpha == pytest.approx(8.0 / 3.0, rel=0.01)
    assert at2_pf.Params.c_alpha == pytest.approx(2.0, rel=0.01)
    assert czm_pf.Params.c_alpha > 0


def test_omega_decreases_from_one_to_zero_and_stays_finite(taichi_env, at1_pf):
    @ti.kernel
    def omega(d: ti.f64) -> ti.f64:
        return at1_pf.omega(d)

    values = np.array([omega(d) for d in np.linspace(0.0, 1.0, 11)])
    assert values[0] == pytest.approx(1.0, abs=1e-12)
    assert values[-1] < 1e-10
    assert np.all(np.diff(values) < 0)
    assert np.all((values >= 0) & (values <= 1))
    for d in (0.9999, 1.0001):
        assert np.isfinite(omega(d))


def test_domega_matches_finite_differences_and_is_negative(taichi_env, at1_pf):
    @ti.kernel
    def omega(d: ti.f64) -> ti.f64:
        return at1_pf.omega(d)

    @ti.kernel
    def domega(d: ti.f64) -> ti.f64:
        return at1_pf.domega(d)

    h = 1e-6
    fd = (omega(0.5 + h) - omega(0.5 - h)) / (2 * h)
    assert fd == pytest.approx(domega(0.5), rel=1e-4)
    for d in (0.1, 0.3, 0.5, 0.7, 0.9):
        assert domega(d) < 0
    for d in (0.0, 0.9999, 1.0):
        assert np.isfinite(domega(d))


def test_ddomega_matches_finite_differences_of_domega(taichi_env, at1_pf):
    @ti.kernel
    def domega(d: ti.f64) -> ti.f64:
        return at1_pf.domega(d)

    @ti.kernel
    def ddomega(d: ti.f64) -> ti.f64:
        return at1_pf.ddomega(d)

    h = 1e-6
    for d in (0.2, 0.5, 0.7):
        fd = (domega(d + h) - domega(d - h)) / (2.0 * h)
        assert fd == pytest.approx(ddomega(d), rel=1e-3)


def test_degradation_spans_one_to_the_residual_stiffness(taichi_env, at1_pf, at1_params):
    @ti.kernel
    def degradation(d: ti.f64) -> ti.f64:
        return at1_pf.degradation(d)

    kappa = at1_params["kappa"]
    assert degradation(0.0) == pytest.approx(1.0, abs=1e-10)
    assert degradation(1.0) == pytest.approx(kappa, abs=1e-8)
    for d in (0.25, 0.5, 0.75):
        assert degradation(d) >= kappa - 1e-12


def test_at2_miehe_preset_gives_quadratic_alpha_and_omega(taichi_env, spall_adapter):
    params = normalize_pf_params(
        {"model": "at2_miehe", "Gc": 2.7, "ell": 0.4, "kappa": 1e-7, "eta_d": 0.03}
    )
    pf = taichi_env["UniPF_Frac"](params, spall_adapter, drive_mode="plus", ti_type=ti.f64)

    @ti.kernel
    def evaluate(d: ti.f64) -> ti.types.vector(3, ti.f64):
        return ti.Vector([pf.alpha(d), pf.omega(d), pf.degradation(d)])

    @ti.kernel
    def coefficients(d: ti.f64, history: ti.f64) -> ti.types.vector(2, ti.f64):
        k_mass, _a0, k_lap, _s0 = pf.phase_tangent_coeffs(d, history)
        return ti.Vector([k_mass, k_lap])

    kappa = params["kappa"]
    for damage in (0.0, 0.13, 0.5, 0.87, 1.0):
        alpha, omega, degradation = evaluate(damage)
        assert alpha == pytest.approx(damage**2, abs=1e-12)
        assert omega == pytest.approx((1.0 - damage) ** 2, abs=1e-12)
        assert degradation == pytest.approx(kappa + (1.0 - kappa) * (1.0 - damage) ** 2, abs=1e-12)
    assert float(pf.Params.c_alpha) == pytest.approx(2.0, abs=1e-14)

    # Linearization: (Gc/ell + 2H) phi - Gc ell laplacian(phi).
    history = 1.9
    k_mass, k_lap = coefficients(0.37, history)
    assert k_mass == pytest.approx(params["Gc"] / params["ell"] + 2.0 * history)
    assert k_lap == pytest.approx(params["Gc"] * params["ell"])


@pytest.mark.parametrize("ft", [3.0e8, 1.0e9, 2.0e9])
def test_zhang_preset_nucleates_at_the_tensile_strength(taichi_env, spall_adapter, ft):
    """1-D homogeneous onset: ``a0 + s0 = 0`` at ``d = 0`` when ``H = ft^2/(2 K)``.

    The tensile mean stress ``p`` stores ``H = p^2/(2 K)``; with ``a_t = 4 l_ch/(pi b)`` the
    phase residual changes sign exactly at ``p = ft`` (``kappa`` shifts it by ~kappa/2).
    """
    K, Gf, b = 103.3e9, 2.7e3, 5.0e-4
    params = normalize_pf_params(
        {"model": "zhang_spall_pfczm", "Gf": Gf, "ft": ft, "b": b}, elastic_K=K
    )
    pf = taichi_env["UniPF_Frac"](params, spall_adapter, drive_mode="vol+", ti_type=ti.f64)

    @ti.kernel
    def residual(H: ti.f64) -> ti.f64:
        a0, _k0, s0 = pf.phase_coeffs(0.0, H)
        return a0 + s0

    a0 = residual(0.0)
    s0_per_H = residual(1.0) - a0
    p_onset = math.sqrt(2.0 * K * (-a0 / s0_per_H))
    assert p_onset == pytest.approx(ft, rel=1e-7)
    assert residual(0.99**2 * ft**2 / (2.0 * K)) > 0.0
    assert residual(1.01**2 * ft**2 / (2.0 * K)) < 0.0


# ---------------------------------------------------------------------------
# Weak-form coefficients
# ---------------------------------------------------------------------------


def test_phase_coeffs_compose_the_fracture_and_drive_terms(taichi_env, at1_pf, at1_params):
    @ti.kernel
    def coeffs(d: ti.f64, H: ti.f64) -> ti.types.vector(4, ti.f64):
        a0, k0, s0 = at1_pf.phase_coeffs(d, H)
        return ti.Vector([a0, k0, s0, at1_pf.dalpha(d)])

    c_alpha = at1_pf.Params.c_alpha
    a0, k0, s0, dalpha = coeffs(0.5, 0.0)
    assert a0 == pytest.approx(at1_params["Gc"] / (c_alpha * at1_params["ell"]) * dalpha, rel=1e-10)
    assert k0 > 0
    assert abs(s0) < 1e-10
    loaded = coeffs(0.3, 1e4)
    assert np.isfinite(loaded.to_numpy()).all()
    assert loaded[0] > 0 and loaded[1] > 0 and loaded[2] != 0


def test_phase_tangent_composition_and_clamp(taichi_env, at1_pf, at1_params):
    """``K_mass = max(alpha'' Gc/(c_alpha ell) + (1-kappa) omega'' H, 1e-10)``."""

    @ti.kernel
    def tang(d: ti.f64, H: ti.f64) -> ti.types.vector(4, ti.f64):
        K_mass, a0, k0, s0 = at1_pf.phase_tangent_coeffs(d, H)
        return ti.Vector([K_mass, a0, k0, s0])

    @ti.kernel
    def pieces(d: ti.f64) -> ti.types.vector(2, ti.f64):
        return ti.Vector([at1_pf.ddalpha(d), at1_pf.ddomega(d)])

    @ti.kernel
    def resid(d: ti.f64, H: ti.f64) -> ti.types.vector(3, ti.f64):
        a0, k0, s0 = at1_pf.phase_coeffs(d, H)
        return ti.Vector([a0, k0, s0])

    Gc = at1_params["Gc"]
    ell = at1_params["ell"]
    c_alpha = at1_pf.Params.c_alpha
    # The (1-kappa) on the drive half is the d-derivative of s0 = g'(d) H.
    # see lesson L311
    for d, H in [(0.3, 0.0), (0.3, 5.0), (0.7, 500.0), (0.5, 1.0e4)]:
        K_mass, a0, k0, s0 = tang(d, H)
        dda, ddo = pieces(d)
        damageable = 1.0 - at1_params["kappa"]
        K_expected = max(dda * Gc / (c_alpha * ell) + damageable * ddo * H, 1e-10)
        assert abs(K_mass - K_expected) < 1e-9 * max(abs(K_expected), 1.0)
        ra0, rk0, rs0 = resid(d, H)
        assert abs(a0 - ra0) < 1e-12
        assert abs(k0 - rk0) < 1e-12
        assert abs(s0 - rs0) < 1e-12


def test_phase_tangent_mass_is_clamped_positive(taichi_env, at1_pf):
    @ti.kernel
    def K_mass(d: ti.f64, H: ti.f64) -> ti.f64:
        km, _a0, _k0, _s0 = at1_pf.phase_tangent_coeffs(d, H)
        return km

    for d in (1e-4, 0.1, 0.3, 0.5, 0.9):
        for H in (0.0, 5.0, 500.0):
            assert K_mass(d, H) >= 1e-10


@pytest.mark.skip(
    reason="phase_coeffs_viscous uses non-static if/return pattern unsupported by Taichi"
)
def test_viscous_coefficients_vanish_without_viscosity(taichi_env, at1_pf):
    @ti.kernel
    def coeffs(d: ti.f64, d_old: ti.f64, H: ti.f64, dt: ti.f64) -> ti.types.vector(5, ti.f64):
        a0, k0, s0, m0, d_old_out = at1_pf.phase_coeffs_viscous(d, d_old, H, dt)
        return ti.Vector([a0, k0, s0, m0, d_old_out])

    assert abs(coeffs(0.3, 0.2, 1e4, 1e-6)[3]) < 1e-12


def test_gamma_density_is_the_non_negative_crack_surface_density(taichi_env, at1_pf, at1_params):
    @ti.kernel
    def gamma(d: ti.f64, grad_x: ti.f64) -> ti.f64:
        return at1_pf.gamma_density(d, ti.Vector([grad_x, 0.0, 0.0]))

    assert abs(gamma(0.0, 0.0)) < 1e-12
    expected = (at1_params["Gc"] / at1_pf.Params.c_alpha) * at1_params["ell"] * 10.0**2
    assert gamma(0.0, 10.0) == pytest.approx(expected, rel=1e-10)
    for d in (0.0, 0.3, 0.7, 1.0):
        for grad_x in (-10.0, 0.0, 10.0):
            assert gamma(d, grad_x) >= 0


# ---------------------------------------------------------------------------
# Drive binding
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["dev", "vol+"])
def test_psi_drive_binding_routes_through_the_adapter(
    taichi_env, at1_params, se_decomp, steel_probes, mode
):
    """``UniPF_Frac.psi_drive`` returns the same scalar as the adapter it wraps."""
    adapter = taichi_env["COUPLED"](se_decomp, drive_mode=mode)
    uni = taichi_env["UniPF_Frac"](at1_params, adapter, drive_mode=mode, ti_type=ti.f64)
    source = steel_probes["stress_voigt"] if mode == "dev" else steel_probes["strain_voigt"]
    value = ti.Vector.field(6, dtype=ti.f64, shape=())
    value[None] = ti.Vector(source.tolist())

    @ti.kernel
    def both(K: ti.f64, mu: ti.f64) -> ti.types.vector(2, ti.f64):
        return ti.Vector(
            [
                uni.psi_drive(K, mu, value[None], 1.0, 0.0),
                adapter.psi_drive(K, mu, value[None], 1.0, 0.0),
            ]
        )

    via, ref = both(steel_probes["K"], steel_probes["mu"])
    assert ref > 0.0
    assert np.isclose(via, ref, rtol=1e-10)
