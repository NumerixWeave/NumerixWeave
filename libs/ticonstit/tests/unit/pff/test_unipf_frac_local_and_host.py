"""Per-voxel (``_local``) coefficient and potential variants of ``UniPF_Frac`` and
the NumPy host twins of its characteristic functions, against the device law."""

import gc
import math

import numpy as np
import pytest
import taichi as ti

from ticonstit.PFF.normalize_pf_params import QUADRATIC_AT1_PROFILE, normalize_pf_params
from ticonstit.PFF.UniPF_Frac import (
    K_MASS_FLOOR,
    alpha_host,
    dalpha_host,
    ddalpha_host,
    ddomega_host,
    degradation_host,
    domega_host,
    fracture_density_host,
    local_energy_density_host,
    omega_host,
)

D_COEFFS = np.array([0.0, 1e-6, 0.05, 0.3, 0.5, 0.8, 0.999])
D_ENERGY = np.array([0.0, 1e-6, 0.05, 0.3, 0.5, 0.8, 0.95])
H_VALS = np.array([0.0, 1e-3, 0.02, 0.1, 0.2, 0.05, 0.4])
N = len(D_COEFFS)


def _make_pf(params):
    from ticonstit.PFF.decomposition_adapter import SPALL
    from ticonstit.PFF.SEdecomposition import StrainEnergyDecomposition
    from ticonstit.PFF.UniPF_Frac import UniPF_Frac

    return UniPF_Frac(
        params,
        decomp_adapter=SPALL(StrainEnergyDecomposition(ti_type=ti.f64), use_EOS=False),
        drive_mode="vol+",
        ti_type=ti.f64,
    )


@pytest.fixture(scope="module")
def env(taichi_initialized, bit_identity_init_kwargs):
    """Wu PF-CZM (xi=2) bulk model plus coefficient and potential runners."""
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu, **bit_identity_init_kwargs)
    pf = _make_pf(
        normalize_pf_params(
            {"model": "wu_pfczm", "Gc": 0.019, "ell": 0.065, "ft": 299.81, "kappa": 1e-4},
            elastic_E=410000.0,
        )
    )
    d_f = ti.field(ti.f64, shape=N)
    d_e = ti.field(ti.f64, shape=N)
    H_f = ti.field(ti.f64, shape=N)
    d_f.from_numpy(D_COEFFS)
    d_e.from_numpy(D_ENERGY)
    H_f.from_numpy(H_VALS)
    base = ti.Vector.field(5, ti.f64, shape=N)  # K_mass, a0, k0, s0, g
    local = ti.Vector.field(5, ti.f64, shape=N)
    energy = ti.field(ti.f64, shape=N)
    plain = ti.field(ti.f64, shape=N)
    resid = ti.field(ti.f64, shape=N)  # a0 + s0

    @ti.kernel
    def run(gc_scale: ti.f64, a1: ti.f64, kappa: ti.f64):
        for i in range(N):
            K, a0, k0, s0 = pf.phase_tangent_coeffs(d_f[i], H_f[i])
            base[i] = ti.Vector([K, a0, k0, s0, pf.degradation(d_f[i])])
            Kl, a0l, k0l, s0l = pf.phase_tangent_coeffs_local(d_f[i], H_f[i], gc_scale, a1, kappa)
            local[i] = ti.Vector([Kl, a0l, k0l, s0l, pf.degradation_local(d_f[i], a1, kappa)])

    @ti.kernel
    def run_energy(shift: ti.f64, gc_scale: ti.f64, a1: ti.f64, kappa: ti.f64):
        for i in range(N):
            d = d_e[i] + shift
            energy[i] = pf.local_energy_density_local(d, H_f[i], gc_scale, a1, kappa)
            plain[i] = pf.local_energy_density(d, H_f[i])
            a0, _k0, s0 = pf.phase_coeffs_local(d, H_f[i], gc_scale, a1, kappa)
            resid[i] = a0 + s0

    yield {
        "pf": pf,
        "run": run,
        "run_energy": run_energy,
        "base": base,
        "local": local,
        "energy": energy,
        "plain": plain,
        "resid": resid,
        "d_f": d_f,
        "d_e": d_e,
        "H_f": H_f,
    }
    gc.collect()
    ti.reset()


# ---------------------------------------------------------------------------
# Local coefficient variants
# ---------------------------------------------------------------------------


def test_shipping_functions_are_the_unit_specialization_bit_for_bit(env):
    pf = env["pf"]
    env["run"](1.0, float(pf.Params.a1), float(pf.Params.kappa))
    np.testing.assert_array_equal(env["local"].to_numpy(), env["base"].to_numpy())
    env["run_energy"](0.0, 1.0, float(pf.Params.a1), float(pf.Params.kappa))
    np.testing.assert_array_equal(env["plain"].to_numpy(), env["energy"].to_numpy())


def test_gc_scale_multiplies_local_and_gradient_terms_only(env):
    pf = env["pf"]
    a1 = float(pf.Params.a1)
    env["run"](1.0, a1, float(pf.Params.kappa))
    one = env["base"].to_numpy().copy()
    env["run"](2.5, a1, float(pf.Params.kappa))
    scaled = env["local"].to_numpy()
    Gc, ell, c_alpha = pf.Params.Gc, pf.Params.ell, pf.Params.c_alpha
    np.testing.assert_allclose(scaled[:, 1], 2.5 * one[:, 1], rtol=1e-14)
    np.testing.assert_allclose(scaled[:, 2], 2.5 * one[:, 2], rtol=1e-14)
    np.testing.assert_array_equal(scaled[:, 3], one[:, 3])
    np.testing.assert_array_equal(scaled[:, 4], one[:, 4])
    # K_mass: only the alpha'' part scales (xi=2 -> alpha'' = -2), floor kept.
    alpha_pp_term = -2.0 * Gc / (c_alpha * ell)
    for i in range(N):
        expected = np.maximum(2.5 * alpha_pp_term + (one[i, 0] - alpha_pp_term), 1e-10)
        if one[i, 0] > 1e-10:
            assert scaled[i, 0] == pytest.approx(expected, rel=1e-12)
        else:
            assert scaled[i, 0] >= 1e-10


def test_a1_changes_degradation_and_drive_terms_as_wu_predicts(env):
    pf = env["pf"]
    a1 = float(pf.Params.a1)
    env["run"](1.0, a1, float(pf.Params.kappa))
    one = env["base"].to_numpy().copy()
    env["run"](1.0, 2.0 * a1, float(pf.Params.kappa))
    dbl = env["local"].to_numpy()
    np.testing.assert_array_equal(dbl[:, 1], one[:, 1])
    np.testing.assert_array_equal(dbl[:, 2], one[:, 2])
    # s0 = (1 - kappa) omega'(d; a1) H with omega'(0) = -a1: row 1 (d = 1e-6)
    # doubles with a1 up to O(d). The (1 - kappa) is the same size as that slack.
    # see lesson L311
    damageable = 1.0 - float(pf.Params.kappa)
    assert one[0, 3] == 0.0 and dbl[0, 3] == 0.0
    assert one[1, 3] < 0.0
    assert dbl[1, 3] == pytest.approx(2.0 * one[1, 3], rel=1e-4)
    assert one[1, 3] == pytest.approx(-damageable * a1 * H_VALS[1], rel=1e-4)
    for i in range(2, 6):
        assert dbl[i, 4] < one[i, 4]


def test_degradation_local_uses_the_supplied_residual(env):
    pf = env["pf"]
    a1 = float(pf.Params.a1)
    kappa_G = 1e-6
    env["run"](1.0, a1, kappa_G)
    g = env["local"].to_numpy()[:, 4]
    expected = kappa_G + (1.0 - kappa_G) * omega_host(
        D_COEFFS, pf.Params.m, a1, pf.Params.a2, pf.Params.a3
    )
    np.testing.assert_allclose(g, expected, rtol=1e-13, atol=1e-16)
    # d = 0.999: the residual floor is visible (omega itself is ~1e-6 there).
    assert kappa_G < g[-1] < 5.0 * kappa_G


def test_viscous_tangent_is_the_raw_mass_plus_mu_floored_after(env):
    """``K = max(K_raw + mu, floor)``; ``mu = 0`` is bit-identical to the floored tangent."""
    pf = env["pf"]
    d_f, H_f = env["d_f"], env["H_f"]
    zero_H = ti.field(ti.f64, shape=N)
    zero_H.fill(0.0)
    raw = ti.Vector.field(4, ti.f64, shape=N)
    floored = ti.Vector.field(4, ti.f64, shape=N)
    visc = ti.Vector.field(4, ti.f64, shape=N)
    visc_unit = ti.Vector.field(4, ti.f64, shape=N)

    @ti.kernel
    def run(H_src: ti.template(), gc_scale: ti.f64, a1: ti.f64, mu: ti.f64):
        kappa = pf.Params.kappa
        for i in range(N):
            Kr, a0r, k0r, s0r = pf.phase_tangent_coeffs_local_raw(
                d_f[i], H_src[i], gc_scale, a1, kappa
            )
            raw[i] = ti.Vector([Kr, a0r, k0r, s0r])
            Kf, a0f, k0f, s0f = pf.phase_tangent_coeffs_local(d_f[i], H_src[i], gc_scale, a1, kappa)
            floored[i] = ti.Vector([Kf, a0f, k0f, s0f])
            Kv, a0v, k0v, s0v = pf.phase_tangent_coeffs_local_visc(
                d_f[i], H_src[i], gc_scale, a1, kappa, mu
            )
            visc[i] = ti.Vector([Kv, a0v, k0v, s0v])
            Ku, a0u, k0u, s0u = pf.phase_tangent_coeffs_visc(d_f[i], H_src[i], mu)
            visc_unit[i] = ti.Vector([Ku, a0u, k0u, s0u])

    gc_scale, a1 = 0.7, 3.0 * float(pf.Params.a1)
    a0_scale = gc_scale * float(pf.Params.Gc) / (float(pf.Params.c_alpha) * float(pf.Params.ell))

    run(H_f, gc_scale, a1, 0.0)
    np.testing.assert_array_equal(visc.to_numpy(), floored.to_numpy())
    r, f = raw.to_numpy(), floored.to_numpy()
    np.testing.assert_array_equal(f[:, 0], np.maximum(r[:, 0], K_MASS_FLOOR))
    np.testing.assert_array_equal(f[:, 1:], r[:, 1:])

    # xi = 2, H = 0: K_raw = -2 a0 on every d; the floor hides it, mu >= 2 a0 does not need it.
    run(zero_H, gc_scale, a1, 0.0)
    r = raw.to_numpy()
    assert float(pf.Params.xi) == 2.0
    np.testing.assert_allclose(r[:, 0], -2.0 * a0_scale, rtol=1e-13)
    assert np.all(floored.to_numpy()[:, 0] == K_MASS_FLOOR)
    mu = 2.5 * a0_scale
    run(zero_H, gc_scale, a1, mu)
    v = visc.to_numpy()
    np.testing.assert_allclose(v[:, 0], 0.5 * a0_scale, rtol=1e-13)
    assert np.all(v[:, 0] > K_MASS_FLOOR)
    np.testing.assert_array_equal(v[:, 0], np.maximum(raw.to_numpy()[:, 0] + mu, K_MASS_FLOOR))

    run(H_f, 1.0, float(pf.Params.a1), mu)
    np.testing.assert_array_equal(visc_unit.to_numpy(), visc.to_numpy())


# ---------------------------------------------------------------------------
# Local potential
# ---------------------------------------------------------------------------


# kappa spans 0 (the (1-kappa) factor must be the identity), the interface
# kappa/beta of the smeared-cohesive family, the bulk 1e-4, and 1e-3.
@pytest.mark.parametrize(("gc_scale", "a1"), [(1.0, None), (2.5, 25.5)])
@pytest.mark.parametrize("kappa", [0.0, 1e-6, 1e-4, 1e-3])
def test_potential_derivative_is_the_local_residual_a0_plus_s0(env, gc_scale, a1, kappa):
    pf = env["pf"]
    a1_v = float(pf.Params.a1) if a1 is None else float(a1)
    h = 1e-6
    env["run_energy"](+h, gc_scale, a1_v, kappa)
    e_plus = env["energy"].to_numpy().copy()
    env["run_energy"](-h, gc_scale, a1_v, kappa)
    e_minus = env["energy"].to_numpy().copy()
    env["run_energy"](0.0, gc_scale, a1_v, kappa)
    fd = (e_plus - e_minus) / (2.0 * h)
    np.testing.assert_allclose(fd, env["resid"].to_numpy(), rtol=1e-6, atol=1e-9)


def test_kappa_zero_is_bit_exact_against_the_unweighted_expressions(env):
    """``kappa = 0`` leaves potential, residual and raw tangent bit-for-bit unchanged."""
    pf = env["pf"]
    P = pf.Params
    d_f, H_f = env["d_e"], env["H_f"]
    de, dr, dk = env["energy"], env["resid"], env["plain"]

    @ti.kernel
    def deltas(gc_scale: ti.f64, a1: ti.f64):
        for i in range(N):
            d, H = d_f[i], H_f[i]
            local = P.Gc / (P.c_alpha * P.ell)
            e_ref = gc_scale * local * pf.alpha(d) + H * pf.omega_a1(d, a1)
            r_ref = gc_scale * local * pf.dalpha(d) + pf.domega_a1(d, a1) * H
            k_ref = gc_scale * pf.ddalpha(d) * local + pf.ddomega_a1(d, a1) * H
            e0 = pf.local_energy_density_local(d, H, gc_scale, a1, 0.0)
            a0, _k0, s0 = pf.phase_coeffs_local(d, H, gc_scale, a1, 0.0)
            k0raw, _a, _k, _s = pf.phase_tangent_coeffs_local_raw(d, H, gc_scale, a1, 0.0)
            de[i] = e0 - e_ref
            dr[i] = (a0 + s0) - r_ref
            dk[i] = k0raw - k_ref

    for gc_scale, a1 in ((1.0, float(P.a1)), (2.5, 25.5)):
        deltas(gc_scale, a1)
        np.testing.assert_array_equal(de.to_numpy(), np.zeros(N))
        np.testing.assert_array_equal(dr.to_numpy(), np.zeros(N))
        np.testing.assert_array_equal(dk.to_numpy(), np.zeros(N))


@pytest.mark.parametrize("kappa", [0.0, 1e-4])
def test_local_energy_host_twin_matches_the_device_value(env, kappa):
    P = env["pf"].Params
    env["run_energy"](0.0, 2.5, 25.5, kappa)
    host = local_energy_density_host(
        D_ENERGY, H_VALS, 2.5, 25.5, kappa, P.Gc, P.ell, P.c_alpha, P.xi, P.m, P.a2, P.a3
    )
    np.testing.assert_allclose(env["energy"].to_numpy(), host, rtol=1e-13, atol=0.0)


def test_length_ratio_preserves_strength_and_consistent_derivatives(env):
    """A frozen length ratio ``r`` keeps the onset, the tangents and ``Gc`` exact."""
    pf = _make_pf(
        normalize_pf_params(
            {"model": "wu_pfczm", "Gc": 0.04, "ell": 0.065, "ft": 83.6}, elastic_E=165200.0
        )
    )
    params = pf.Params
    out = ti.Vector.field(5, ti.f64, shape=())

    @ti.kernel
    def evaluate(d: ti.f64, H: ti.f64, r: ti.f64):
        K, a, q, s = pf.phase_tangent_coeffs_local_raw(d, H, 1.0, params.a1, params.kappa, r)
        e = pf.local_energy_density_local(d, H, 1.0, params.a1, params.kappa, r)
        out[None] = ti.Vector([e, a + s, K, a, q])

    def sample(d, H, r):
        evaluate(d, H, r)
        return out.to_numpy().copy()

    # Wu's a1 places the root of a0 + omega'(0) H at ft^2/(2E); the residual
    # carries g'(0) H = (1 - kappa) omega'(0) H, so the root sits higher by kappa.
    # see lesson L311
    Hcrit = 83.6**2 / (2 * 165200.0) / (1.0 - float(params.kappa))
    for r in (0.7, 1.0, 0.17796875 / 0.065):
        assert abs(sample(0.0, Hcrit, r)[1]) < 1e-12
        assert sample(0.0, 0.99 * Hcrit, r)[1] > 0
        assert sample(0.0, 1.01 * Hcrit, r)[1] < 0
        for d in (0.03, 0.3, 0.8):
            h = 1e-6
            val = sample(d, 0.1, r)
            plus, minus = sample(d + h, 0.1, r), sample(d - h, 0.1, r)
            np.testing.assert_allclose((plus[0] - minus[0]) / (2 * h), val[1], rtol=2e-7, atol=1e-9)
            np.testing.assert_allclose((plus[1] - minus[1]) / (2 * h), val[2], rtol=2e-7, atol=1e-9)
        # Wu's stationary crack-only profile d = 1 - sin(|s|/ell), |s| <= pi ell/2.
        ell = params.ell * r
        s = np.linspace(0, math.pi * ell / 2, 10001)
        d = 1 - np.sin(s / ell)
        grad = -np.cos(s / ell) / ell
        density = params.Gc / math.pi * ((2 * d - d * d) / ell + ell * grad**2)
        assert 2 * np.trapezoid(density, s) == pytest.approx(params.Gc, rel=1e-10)


# ---------------------------------------------------------------------------
# Host twins of the characteristic functions
# ---------------------------------------------------------------------------

DAMAGE_SAMPLES = (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0)


@pytest.fixture(
    params=[
        pytest.param({"model": "at2_miehe", "Gc": 2.7, "ell": 0.4, "kappa": 1e-7}, id="at2_miehe"),
        pytest.param({"Gc": 1.7, "ell": 0.25, "kappa": 1e-6, **QUADRATIC_AT1_PROFILE}, id="at1"),
    ]
)
def pf_model(env, request):
    params = dict(request.param)
    if "model" in params:
        params = normalize_pf_params(params)
    return _make_pf(params)


def test_characteristic_host_twins_match_the_device_law(pf_model):
    @ti.kernel
    def evaluate(d: ti.f64) -> ti.types.vector(7, ti.f64):
        return ti.Vector(
            [
                pf_model.alpha(d),
                pf_model.omega(d),
                pf_model.degradation(d),
                pf_model.dalpha(d),
                pf_model.ddalpha(d),
                pf_model.domega(d),
                pf_model.ddomega(d),
            ]
        )

    p = pf_model.Params
    for damage in DAMAGE_SAMPLES:
        a, om, g, da, dda, dom, ddom = evaluate(damage)
        assert a == pytest.approx(alpha_host(damage, p.xi), abs=1e-12)
        assert om == pytest.approx(omega_host(damage, p.m, p.a1, p.a2, p.a3), abs=1e-12)
        assert g == pytest.approx(
            degradation_host(damage, p.kappa, p.m, p.a1, p.a2, p.a3), abs=1e-12
        )
        assert da == pytest.approx(float(dalpha_host(damage, p.xi)), abs=1e-12)
        assert dda == pytest.approx(float(ddalpha_host(damage, p.xi)), abs=1e-12)
        assert dom == pytest.approx(float(domega_host(damage, p.m, p.a1, p.a2, p.a3)), abs=1e-12)
        assert ddom == pytest.approx(
            float(ddomega_host(damage, p.m, p.a1, p.a2, p.a3)), rel=1e-11, abs=1e-9
        )

    # The twins vectorize over arrays.
    damage = np.asarray(DAMAGE_SAMPLES, dtype=np.float64)
    host = degradation_host(damage, p.kappa, p.m, p.a1, p.a2, p.a3)
    kernel = np.asarray([evaluate(d)[2] for d in DAMAGE_SAMPLES])
    np.testing.assert_allclose(host, kernel, rtol=0.0, atol=1e-12)


def test_fracture_density_host_matches_gamma_density(pf_model):
    @ti.kernel
    def evaluate(d: ti.f64, gx: ti.f64, gy: ti.f64, gz: ti.f64) -> ti.f64:
        return pf_model.gamma_density(d, ti.Vector([gx, gy, gz]))

    p = pf_model.Params
    gx, gy, gz = (0.3, -0.2, 0.55)
    grad_norm_sq = gx * gx + gy * gy + gz * gz
    for damage in DAMAGE_SAMPLES:
        assert evaluate(damage, gx, gy, gz) == pytest.approx(
            fracture_density_host(damage, grad_norm_sq, p.Gc, p.ell, p.c_alpha, p.xi), abs=1e-12
        )


def test_domega_host_is_the_device_twin_on_the_local_fixture(env):
    pf = env["pf"]
    out = ti.field(ti.f64, shape=N)
    d_f = env["d_f"]

    @ti.kernel
    def run():
        for i in range(N):
            out[i] = pf.domega(d_f[i])

    run()
    host = domega_host(D_COEFFS, pf.Params.m, pf.Params.a1, pf.Params.a2, pf.Params.a3)
    np.testing.assert_allclose(out.to_numpy(), host, rtol=1e-12, atol=1e-300)
    assert host[0] == pytest.approx(-float(pf.Params.a1), rel=1e-14)
    assert math.isfinite(float(host[-1]))


def test_canonical_bulk_at1_has_quadratic_device_and_host_law(env):
    pf = _make_pf({"Gc": 1.7, "ell": 0.25, "kappa": 1.0e-4, **QUADRATIC_AT1_PROFILE})
    p = pf.Params
    assert (p.xi, p.m, p.a1, p.a2, p.a3, p.c_alpha) == pytest.approx(
        (1.0, 2.0, 2.0, -0.5, 0.0, 8.0 / 3.0), abs=0.0
    )

    @ti.kernel
    def evaluate(d: ti.f64) -> ti.types.vector(4, ti.f64):
        return ti.Vector([pf.omega(d), pf.domega(d), pf.ddomega(d), pf.degradation(d)])

    for damage in (0.0, 0.25, 0.5, 0.75, 1.0):
        om, dom, ddom, g = evaluate(damage)
        one_minus_d = max(0.0, 1.0 - damage)
        assert om == pytest.approx(one_minus_d**2, abs=1e-14)
        assert dom == pytest.approx(-2.0 * one_minus_d, abs=1e-14)
        assert ddom == pytest.approx(2.0, abs=1e-14)
        assert g == pytest.approx(p.kappa + (1.0 - p.kappa) * one_minus_d**2, abs=1e-14)
        assert omega_host(damage, p.m, p.a1, p.a2, p.a3) == pytest.approx(om, abs=1e-14)
        assert domega_host(damage, p.m, p.a1, p.a2, p.a3) == pytest.approx(dom, abs=1e-14)
        assert ddomega_host(damage, p.m, p.a1, p.a2, p.a3) == pytest.approx(ddom, abs=1e-14)
