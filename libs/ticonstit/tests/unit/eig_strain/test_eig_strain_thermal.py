"""Thermal expansion eigenstrain: device methods against host twins, increments, stretch,
driver derivative, material-card construction and contract validation (f64, CPU)."""

from itertools import pairwise

import numpy as np
import pytest
import taichi as ti

RTOL = 1e-10
ALPHA_ISO = 1.2e-5
ALPHAS_ORTHO = (1.0e-5, 2.5e-5, -4.0e-6)
T_SF = 293.0


@pytest.fixture(scope="module")
def env():
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    from ticonstit import eig_strain
    from ticonstit.orientation import R_from_axis_angle, R_from_euler_xyz, R_from_quaternion

    rotations = {
        "identity": np.eye(3),
        "z90": R_from_axis_angle([0, 0, 1], np.pi / 2),
        "euler": R_from_euler_xyz(0.37, -1.1, 2.3),
        "quat": R_from_quaternion([0.8, -0.3, 0.45, 0.25]),
    }
    out = ti.Matrix.field(3, 3, ti.f64, shape=5)

    @ti.kernel
    def evaluate(
        c: ti.template(), x: ti.f64, x0: ti.f64, x1: ti.f64, Q: ti.types.matrix(3, 3, ti.f64)
    ):
        out[0] = c.strain(x, Q)
        out[1] = c.increment(x0, x1, Q)
        out[2] = c.derivative(x, Q)
        out[3] = c.stretch(x, Q)
        out[4] = c.stretch_inv(x, Q)

    def device(c, x, x0, x1, Q):
        evaluate(c, x, x0, x1, np.asarray(Q, dtype=float))
        return out.to_numpy()

    yield {"mod": eig_strain, "rot": rotations, "device": device}
    ti.reset()


def _contributions(mod):
    return {
        "iso": mod.ThermalExpansion.isotropic(ALPHA_ISO, T_SF),
        "ortho": mod.ThermalExpansion.orthotropic(ALPHAS_ORTHO, T_SF),
    }


@pytest.mark.parametrize("kind", ["iso", "ortho"])
@pytest.mark.parametrize("rot", ["identity", "z90", "euler", "quat"])
def test_thermal_device_methods_match_host_twins(env, kind, rot):
    c = _contributions(env["mod"])[kind]
    Q = env["rot"][rot]
    x, x0, x1 = 612.5, 401.0, 455.25
    dev = env["device"](c, x, x0, x1, Q)
    host = [
        c.strain_np(x, Q),
        c.increment_np(x0, x1, Q),
        c.derivative_np(x, Q),
        c.stretch_np(x, Q),
        c.stretch_inv_np(x, Q),
    ]
    for d, h in zip(dev, host, strict=True):
        np.testing.assert_allclose(d, h, rtol=RTOL, atol=1e-18)


@pytest.mark.parametrize("rot", ["identity", "euler", "quat"])
def test_orthotropic_strain_is_rotated_principal_tensor(env, rot):
    c = _contributions(env["mod"])["ortho"]
    Q = env["rot"][rot]
    dT = 180.0
    ref = Q @ np.diag(np.asarray(ALPHAS_ORTHO) * dT) @ Q.T
    np.testing.assert_allclose(env["device"](c, T_SF + dT, 0, 0, Q)[0], ref, rtol=RTOL, atol=1e-18)


def test_isotropic_strain_ignores_orientation(env):
    c = _contributions(env["mod"])["iso"]
    a = env["device"](c, 500.0, 300.0, 400.0, env["rot"]["identity"])
    b = env["device"](c, 500.0, 300.0, 400.0, env["rot"]["euler"])
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(a[0], ALPHA_ISO * (500.0 - T_SF) * np.eye(3), rtol=RTOL)


@pytest.mark.parametrize("kind", ["iso", "ortho"])
def test_thermal_strain_vanishes_at_stress_free_temperature(env, kind):
    c = _contributions(env["mod"])[kind]
    dev = env["device"](c, T_SF, 0.0, 0.0, env["rot"]["euler"])
    if ti.lang.impl.current_cfg().arch == ti.arm64:
        np.testing.assert_array_equal(dev[0], np.zeros((3, 3)))
    else:
        # alpha (T - T_sf) may be evaluated as fma(alpha, T, -alpha T_sf) (CUDA fuses it whatever
        # fast_math says, lesson L504), which leaves the rounding error of alpha T_sf, up to half
        # an ulp of it, instead of an exact zero. Budget three ulps of max|alpha| T_sf.
        tol = 3.0 * np.spacing(max(np.abs(c.alpha)) * T_SF)
        np.testing.assert_allclose(dev[0], np.zeros((3, 3)), rtol=0, atol=tol)
    np.testing.assert_allclose(dev[3], np.eye(3), rtol=0, atol=1e-15)


@pytest.mark.parametrize("kind", ["iso", "ortho"])
def test_thermal_increments_sum_to_total(env, kind):
    """Many small uneven steps along a heating-cooling path reproduce one step to round-off."""
    c = _contributions(env["mod"])[kind]
    Q = env["rot"]["euler"]
    rng = np.random.default_rng(7)
    path = np.concatenate([[T_SF], T_SF + np.cumsum(rng.uniform(-2.0, 6.0, size=400))])
    acc = np.zeros((3, 3))
    for a, b in pairwise(path):
        acc += env["device"](c, 0.0, a, b, Q)[1]
    total = env["device"](c, path[-1], 0.0, 0.0, Q)[0]
    scale = np.abs(total).max()
    assert np.abs(acc - total).max() <= 1e-12 * scale
    one_step = env["device"](c, 0.0, T_SF, path[-1], Q)[1]
    np.testing.assert_allclose(one_step, total, rtol=RTOL, atol=1e-16 * scale)


@pytest.mark.parametrize("kind", ["iso", "ortho"])
@pytest.mark.parametrize("dT", [-250.0, 35.0, 900.0])
def test_thermal_stretch_inverse_and_determinant(env, kind, dT):
    c = _contributions(env["mod"])[kind]
    Q = env["rot"]["quat"]
    dev = env["device"](c, T_SF + dT, 0.0, 0.0, Q)
    Fs, Fs_inv = dev[3], dev[4]
    np.testing.assert_allclose(Fs @ Fs_inv, np.eye(3), rtol=0, atol=1e-14)
    np.testing.assert_array_equal(Fs, Fs.T)
    tr_alpha = 3 * ALPHA_ISO if kind == "iso" else sum(ALPHAS_ORTHO)
    np.testing.assert_allclose(np.linalg.det(Fs), np.exp(tr_alpha * dT), rtol=RTOL)


@pytest.mark.parametrize("kind", ["iso", "ortho"])
def test_thermal_driver_derivative_matches_central_differences(env, kind):
    """Central differences converge to the analytic derivative over a step sweep.

    The thermal strain is affine in T, so the truncation error is zero and only round-off
    (growing like eps/h) remains: every step down to 1e-3 K must agree to 1e-7 relative.
    """
    c = _contributions(env["mod"])[kind]
    Q = env["rot"]["euler"]
    T = 731.0
    exact = env["device"](c, T, 0.0, 0.0, Q)[2]
    scale = np.abs(exact).max()
    for h in (10.0, 1.0, 1e-1, 1e-2, 1e-3):
        fd = (env["device"](c, T + h, 0, 0, Q)[0] - env["device"](c, T - h, 0, 0, Q)[0]) / (2 * h)
        assert np.abs(fd - exact).max() <= 1e-7 * scale, h


def test_thermal_from_material_card(env):
    mod = env["mod"]
    iso = mod.ThermalExpansion.from_material_card(
        {"thermal_expansion": 1.7e-5, "specific_heat": 385.0, "stress_free_temperature": 300.0}
    )
    assert iso.is_isotropic and iso.alpha == (1.7e-5,) * 3 and iso.reference == 300.0
    ortho = mod.ThermalExpansion.from_material_card(
        {"thermal_expansion_principal": [1e-5, 2e-5, 3e-5]}, stress_free_temperature=280.0
    )
    assert not ortho.is_isotropic and ortho.reference == 280.0


@pytest.mark.parametrize(
    ("params", "T_sf", "match"),
    [
        ({"thermal_expansion": 1e-5}, None, "stress-free temperature"),
        ({"thermal_expansion": 1e-5, "stress_free_temperature": 300.0}, 300.0, "both on the card"),
        ({"specific_heat": 1.0}, 300.0, "neither"),
        (
            {"thermal_expansion": 1e-5, "thermal_expansion_principal": [1e-5] * 3},
            300.0,
            "both",
        ),
    ],
)
def test_thermal_from_material_card_rejects_ambiguous_cards(env, params, T_sf, match):
    with pytest.raises(ValueError, match=match):
        env["mod"].ThermalExpansion.from_material_card(params, stress_free_temperature=T_sf)


@pytest.mark.parametrize("alpha", [float("nan"), (1e-5, 2e-5), (1e-5, float("inf"), 1e-5)])
def test_thermal_rejects_bad_coefficients(env, alpha):
    with pytest.raises(ValueError):
        env["mod"].ThermalExpansion(alpha, T_SF)


def test_three_equal_principal_coefficients_are_isotropic(env):
    c = env["mod"].ThermalExpansion.orthotropic((2e-5, 2e-5, 2e-5), T_SF)
    assert c.is_isotropic


def test_contract_validation_accepts_thermal_and_rejects_incomplete_types(env):
    mod = env["mod"]
    mod.validate_eigenstrain_type(mod.ThermalExpansion)

    class NoDriver(mod.PrincipalEigenstrain):
        pass

    with pytest.raises(TypeError, match="driver"):
        mod.validate_eigenstrain_type(NoDriver)

    class HostOnlyStrain(mod.ThermalExpansion):
        driver = "moisture"

        def strain(self, x, Q):
            return None

    with pytest.raises(TypeError, match="strain"):
        mod.validate_eigenstrain_type(HostOnlyStrain)
