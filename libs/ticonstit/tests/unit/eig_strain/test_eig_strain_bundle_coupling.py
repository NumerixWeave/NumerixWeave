"""Eigenstrain bundle and kinematic coupling: host twins, free expansion, deviatoric mode,
the zero-bundle pass-through, combining non-coaxial contributions and the small/finite
strain consistency (f64, CPU)."""

import numpy as np
import pytest
import taichi as ti

RTOL = 1e-10
T_SF = 293.0
C_REF = 0.0
_V6 = ti.types.vector(6, ti.f64)
_M3 = ti.types.matrix(3, 3, ti.f64)


@pytest.fixture(scope="module")
def env():
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    from ticonstit import eig_strain as mod
    from ticonstit.orientation import R_from_euler_xyz

    @ti.data_oriented
    class Swelling(mod.PrincipalEigenstrain):
        """Test-only moisture swelling: e_i = beta_i (c - c_ref), driver 'moisture'."""

        driver = "moisture"

        def __init__(self, betas, c_ref):
            self.beta = tuple(float(b) for b in betas)
            self._init_principal(isotropic=False, reference=c_ref, ti_type=ti.f64)

        @ti.func
        def _b(self):
            return ti.Vector([self.beta[0], self.beta[1], self.beta[2]])

        @ti.func
        def _axis_strain(self, x):
            return self._b() * (x - self.reference)

        @ti.func
        def _axis_increment(self, x0, x1):
            return self._b() * (x1 - x0)

        @ti.func
        def _axis_derivative(self, x):
            return self._b()

        def _axis_strain_np(self, x):
            return np.asarray(self.beta) * (x - self.reference)

        def _axis_increment_np(self, x0, x1):
            return np.asarray(self.beta) * (x1 - x0)

        def _axis_derivative_np(self, x):
            return np.asarray(self.beta)

    mats = ti.Matrix.field(3, 3, ti.f64, shape=8)
    vecs = ti.Vector.field(6, ti.f64, shape=3)

    @ti.kernel
    def run_coupling(
        cp: ti.template(),
        eps: _V6,
        D: _V6,
        F: _M3,
        x: ti.template(),
        x0: ti.template(),
        x1: ti.template(),
        dt: ti.f64,
        Q: _M3,
    ):
        xv = ti.Vector([x[i] for i in ti.static(range(cp.n_slots))])
        x0v = ti.Vector([x0[i] for i in ti.static(range(cp.n_slots))])
        x1v = ti.Vector([x1[i] for i in ti.static(range(cp.n_slots))])
        vecs[0] = cp.small_strain(eps, xv, Q)
        vecs[1] = cp.strain_increment(eps, x0v, x1v, Q)
        vecs[2] = cp.rate_of_deformation(D, x0v, x1v, dt, Q)
        mats[0] = cp.deformation_gradient(F, xv, Q)
        mats[1] = cp.bundle.strain(xv, Q)
        mats[2] = cp.bundle.increment(x0v, x1v, Q)
        mats[3] = cp.bundle.stretch(xv, Q)
        mats[4] = cp.bundle.stretch_inv(xv, Q)
        vol, dev = cp.bundle.strain_parts(xv, Q)
        mats[5] = vol
        mats[6] = dev
        mats[7] = cp.small_strain_tensor(F, xv, Q)

    xf = {k: ti.field(ti.f64, shape=2) for k in ("x", "x0", "x1")}

    def device(cp, eps, D, F, x, x0, x1, dt, Q):
        for name, val in (("x", x), ("x0", x0), ("x1", x1)):
            arr = np.zeros(2)
            arr[: len(val)] = val
            xf[name].from_numpy(arr)
        run_coupling(
            cp,
            np.asarray(eps, float),
            np.asarray(D, float),
            np.asarray(F, float),
            xf["x"],
            xf["x0"],
            xf["x1"],
            dt,
            np.asarray(Q, float),
        )
        return vecs.to_numpy(), mats.to_numpy()

    th_iso = mod.ThermalExpansion.isotropic(1.2e-5, T_SF)
    th_ortho = mod.ThermalExpansion.orthotropic((1.0e-5, 2.5e-5, -4.0e-6), T_SF)
    swell = Swelling((2e-3, 5e-3, 1e-3), C_REF)
    yield {
        "mod": mod,
        "device": device,
        "Q": R_from_euler_xyz(0.37, -1.1, 2.3),
        "Q2": R_from_euler_xyz(-0.8, 0.4, 0.15),
        "th_iso": th_iso,
        "th_ortho": th_ortho,
        "swell": swell,
        "Swelling": Swelling,
        "mats": mats,
    }
    ti.reset()


def _coupling(env, case):
    mod = env["mod"]
    if case == "iso":
        return mod.EigenstrainCoupling.from_contributions([env["th_iso"]])
    if case == "ortho":
        return mod.EigenstrainCoupling.from_contributions([env["th_ortho"]])
    if case == "ortho_dev":
        return mod.EigenstrainCoupling.from_contributions([env["th_ortho"]], deviatoric_only=True)
    if case == "two":
        return mod.EigenstrainCoupling.from_contributions([env["th_ortho"], env["swell"]])
    if case == "two_iso":
        return mod.EigenstrainCoupling.from_contributions([env["th_iso"], env["swell"]])
    raise KeyError(case)


_ARGS = {
    "eps": [1e-3, -2e-4, 5e-4, 3e-4, -1e-4, 2e-4],
    "D": [0.2, -0.05, 0.1, 0.03, -0.02, 0.07],
    "F": [[1.01, 0.02, -0.003], [0.004, 0.995, 0.01], [-0.006, 0.002, 1.003]],
    "dt": 1e-3,
}


def _drivers(cp):
    x = {"temperature": 640.0, "moisture": 0.8}
    x0 = {"temperature": 410.0, "moisture": 0.1}
    x1 = {"temperature": 455.0, "moisture": 0.35}
    names = cp.drivers or ("temperature",)
    return ([x[n] for n in names], [x0[n] for n in names], [x1[n] for n in names])


@pytest.mark.parametrize("case", ["iso", "ortho", "ortho_dev", "two", "two_iso"])
def test_coupling_device_matches_host_twins(env, case):
    cp = _coupling(env, case)
    Q = env["Q"]
    x, x0, x1 = _drivers(cp)
    vecs, mats = env["device"](cp, _ARGS["eps"], _ARGS["D"], _ARGS["F"], x, x0, x1, _ARGS["dt"], Q)
    b = cp.bundle
    vol, dev = b.strain_parts_np(x, Q)
    host_vecs = [
        cp.small_strain_np(_ARGS["eps"], x, Q),
        cp.strain_increment_np(_ARGS["eps"], x0, x1, Q),
        cp.rate_of_deformation_np(_ARGS["D"], x0, x1, _ARGS["dt"], Q),
    ]
    host_mats = [
        cp.deformation_gradient_np(_ARGS["F"], x, Q),
        b.strain_np(x, Q),
        b.increment_np(x0, x1, Q),
        b.stretch_np(x, Q),
        b.stretch_inv_np(x, Q),
        vol,
        dev,
        cp.small_strain_tensor_np(_ARGS["F"], x, Q),
    ]
    for d, h in zip(vecs, host_vecs, strict=True):
        np.testing.assert_allclose(d, h, rtol=RTOL, atol=1e-16)
    for d, h in zip(mats, host_mats, strict=True):
        np.testing.assert_allclose(d, h, rtol=RTOL, atol=1e-16)


@pytest.mark.parametrize("case", ["iso", "ortho", "two"])
def test_free_expansion_gives_zero_mechanical_kinematics(env, case):
    """eps = eps*, F = F*, d eps = d eps* and D = d eps*/dt leave nothing for the law."""
    cp = _coupling(env, case)
    Q = env["Q"]
    x, x0, x1 = _drivers(cp)
    b = cp.bundle
    eps_star = b.strain_np(x, Q)
    deps_star = b.increment_np(x0, x1, Q)
    eps_v = np.array([eps_star[i, j] for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))])
    deps_v = np.array(
        [deps_star[i, j] for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]
    )
    dt = 2.5e-4
    F_star = b.stretch_np(x, Q)

    vecs, mats = env["device"](cp, eps_v, deps_v / dt, F_star, x, x0, x1, dt, Q)
    scale = np.abs(eps_star).max()
    assert np.abs(vecs[0]).max() <= 1e-15 * scale
    # strain_increment was fed eps (not d eps); check it through the rate path instead.
    assert np.abs(vecs[2]).max() <= 1e-14 * np.abs(deps_v / dt).max()
    np.testing.assert_allclose(mats[0], np.eye(3), rtol=0, atol=1e-15)

    vecs, _ = env["device"](cp, deps_v, deps_v / dt, F_star, x, x0, x1, dt, Q)
    assert np.abs(vecs[1]).max() <= 1e-15 * np.abs(deps_v).max()


def test_deviatoric_mode_drops_isotropic_thermal_exactly(env):
    mod = env["mod"]
    cp = mod.EigenstrainCoupling.from_contributions([env["th_iso"]], deviatoric_only=True)
    assert not cp.has_eigenstrain and cp.bundle.is_zero
    eps = np.array(_ARGS["eps"])
    vecs, mats = env["device"](
        cp, eps, _ARGS["D"], _ARGS["F"], [900.0], [300.0], [700.0], 1e-3, env["Q"]
    )
    np.testing.assert_array_equal(vecs[0], eps)
    np.testing.assert_array_equal(mats[0], np.asarray(_ARGS["F"]))
    np.testing.assert_array_equal(mats[1], np.zeros((3, 3)))
    # The full volumetric part is still reported for the EOS side.
    vol, dev = cp.bundle.strain_parts_np([900.0])
    np.testing.assert_allclose(vol, 1.2e-5 * (900.0 - T_SF) * np.eye(3), rtol=RTOL)
    np.testing.assert_allclose(dev, np.zeros((3, 3)), atol=1e-18)


def test_deviatoric_mode_keeps_orthotropic_deviator(env):
    cp_dev = _coupling(env, "ortho_dev")
    cp_tot = _coupling(env, "ortho")
    Q = env["Q"]
    x, x0, x1 = [700.0], [350.0], [420.0]
    _, m_dev = env["device"](cp_dev, _ARGS["eps"], _ARGS["D"], _ARGS["F"], x, x0, x1, 1e-3, Q)
    _, m_tot = env["device"](cp_tot, _ARGS["eps"], _ARGS["D"], _ARGS["F"], x, x0, x1, 1e-3, Q)
    total, dev_strain, vol, dev = m_tot[1], m_dev[1], m_tot[5], m_tot[6]
    scale = np.abs(total).max()
    assert abs(np.trace(dev_strain)) <= 1e-15 * scale
    np.testing.assert_allclose(dev_strain, dev, rtol=RTOL, atol=1e-18)
    np.testing.assert_allclose(vol + dev, total, rtol=RTOL, atol=1e-18)
    np.testing.assert_allclose(np.trace(vol), np.trace(total), rtol=RTOL)
    # Isochoric stretch in deviatoric mode.
    np.testing.assert_allclose(np.linalg.det(m_dev[3]), 1.0, rtol=0, atol=1e-14)
    # Increment parts reconstruct the increment.
    vi, di = cp_tot.bundle.increment_parts_np(x0, x1, Q)
    np.testing.assert_allclose(vi + di, m_tot[2], rtol=RTOL, atol=1e-18)


def test_zero_bundle_returns_inputs_bitwise(env):
    mod = env["mod"]
    rng = np.random.default_rng(3)
    for cp in (mod.EigenstrainCoupling.none(), mod.EigenstrainCoupling(mod.ZeroEigenstrain())):
        assert not cp.has_eigenstrain and cp.n_slots == 1 and cp.drivers == ()
        for _ in range(3):
            eps = rng.normal(size=6) * 10.0 ** rng.integers(-12, 3)
            D = rng.normal(size=6) * 1e5
            F = np.eye(3) + rng.normal(size=(3, 3)) * 0.3
            vecs, mats = env["device"](cp, eps, D, F, [1e3], [-5.0], [7.0], 1e-9, env["Q"])
            np.testing.assert_array_equal(vecs[0], eps)
            np.testing.assert_array_equal(vecs[1], eps)
            np.testing.assert_array_equal(vecs[2], D)
            np.testing.assert_array_equal(mats[0], F)
            np.testing.assert_array_equal(mats[7], F)
            np.testing.assert_array_equal(mats[1], np.zeros((3, 3)))
            np.testing.assert_array_equal(mats[3], np.eye(3))


def test_non_coaxial_contributions_combine_through_matrix_exponential(env):
    """Two contributions with different principal frames: F* = exp(eps*_1 + eps*_2)."""
    cp = _coupling(env, "two")
    Q = env["Q2"]
    x = [1500.0, 30.0]  # large eigenstrains so the scaling-and-squaring path is exercised
    b = cp.bundle
    eps = b.strain_np(x, Q)
    assert np.abs(eps).max() > 0.05
    _, mats = env["device"](cp, _ARGS["eps"], _ARGS["D"], _ARGS["F"], x, x, x, 1e-3, Q)
    np.testing.assert_allclose(mats[3], b.stretch_np(x, Q), rtol=RTOL)
    np.testing.assert_allclose(mats[3] @ mats[4], np.eye(3), rtol=0, atol=1e-14)
    np.testing.assert_allclose(np.linalg.det(mats[3]), np.exp(np.trace(eps)), rtol=RTOL)


def test_bundle_slot_derivative_matches_central_differences(env):
    """Driver derivative of the moisture slot against a central-difference sweep."""
    cp = _coupling(env, "two")
    b = cp.bundle
    Q = env["Q"]
    slot = b.driver_slot("moisture")
    x = np.array([500.0, 0.4])
    exact = b.derivative_np(x, Q, slot)
    for h in (1e-1, 1e-2, 1e-3, 1e-4):
        xp, xm = x.copy(), x.copy()
        xp[slot] += h
        xm[slot] -= h
        _, mp = env["device"](cp, _ARGS["eps"], _ARGS["D"], _ARGS["F"], xp, xp, xp, 1e-3, Q)
        e_p = mp[1].copy()
        _, mm = env["device"](cp, _ARGS["eps"], _ARGS["D"], _ARGS["F"], xm, xm, xm, 1e-3, Q)
        fd = (e_p - mm[1]) / (2 * h)
        assert np.abs(fd - exact).max() <= 1e-8 * np.abs(exact).max(), h


@ti.kernel
def _slot_derivative(b: ti.template(), x: ti.types.vector(2, ti.f64), Q: _M3) -> _M3:
    return b.derivative(x, Q, 1)


def test_bundle_slot_derivative_device_matches_host(env):
    cp = _coupling(env, "two")
    x = np.array([500.0, 0.4])
    out = _slot_derivative(cp.bundle, x, env["Q"]).to_numpy()
    np.testing.assert_allclose(out, cp.bundle.derivative_np(x, env["Q"], 1), rtol=RTOL)


def test_multiplicative_split_matches_additive_to_second_order(env):
    """Under full constraint (F = I), sym(F_mech - I) = -eps* + O(|eps*|^2).

    The gap to the additive ``-eps*`` halves twice per halving of the temperature change.
    """
    cp = _coupling(env, "ortho")
    Q = env["Q"]
    gaps = []
    for dT in (400.0, 200.0, 100.0, 50.0, 25.0):
        x = [T_SF + dT]
        _, mats = env["device"](cp, _ARGS["eps"], _ARGS["D"], np.eye(3), x, x, x, 1e-3, Q)
        F_mech = mats[0]
        additive = -cp.bundle.strain_np(x, Q)
        gaps.append(np.abs(0.5 * (F_mech + F_mech.T) - np.eye(3) - additive).max())
    ratios = np.array(gaps[:-1]) / np.array(gaps[1:])
    np.testing.assert_allclose(ratios, 4.0, rtol=2e-2)


def test_bundle_rejects_duplicate_drivers_and_unknown_modes(env):
    mod = env["mod"]
    with pytest.raises(ValueError, match="share the driver 'temperature'"):
        mod.EigenstrainBundle([env["th_iso"], env["th_ortho"]])
    with pytest.raises(ValueError, match="Unknown eigenstrain mode"):
        mod.EigenstrainBundle([env["th_iso"]], mode="volumetric")
    b = mod.EigenstrainBundle([env["th_ortho"], env["swell"]])
    assert b.drivers == ("temperature", "moisture") and b.n_slots == 2
    with pytest.raises(KeyError):
        b.driver_slot("phase_fraction")
    with pytest.raises(ValueError, match="driver vector"):
        b.strain_np([300.0])


def test_rate_frame_composes_half_step_rotation(env):
    from ticonstit.orientation import R_from_axis_angle

    cp = _coupling(env, "ortho")
    R_half = R_from_axis_angle([0.2, 1.0, -0.4], 0.01)
    Q_law = cp.rate_frame_np(R_half, env["Q"])
    np.testing.assert_allclose(Q_law, R_half @ env["Q"], rtol=RTOL)
    # An increment in the law frame is the global-frame increment rotated by R_half.
    inc_law = cp.bundle.increment_np([300.0], [360.0], Q_law)
    inc_glob = cp.bundle.increment_np([300.0], [360.0], env["Q"])
    np.testing.assert_allclose(inc_law, R_half @ inc_glob @ R_half.T, rtol=RTOL, atol=1e-18)


def test_advance_rate_frame_carries_a_material_tensor_like_the_stress(env):
    """``Q_{n+1} = R_half R_half Q_n`` reproduces the Hughes-Winget carry of a stress.

    A material-frame tensor ``A`` embedded as ``Q_n A Q_n^T`` and carried as the corotational
    route carries its stress (rotate by ``R_half`` into the law frame, then by ``R_half`` to the
    end) equals ``Q_{n+1} A Q_{n+1}^T``; device and host agree.
    """
    from ticonstit.orientation import R_from_axis_angle

    cp = _coupling(env, "ortho")
    R_half = R_from_axis_angle([0.2, 1.0, -0.4], 0.37)
    Q_n = env["Q"]
    A = np.diag([1.0e-3, -2.0e-4, 5.0e-4])
    Q_next = cp.advance_rate_frame_np(R_half, Q_n)
    carried = R_half @ (R_half @ (Q_n @ A @ Q_n.T) @ R_half.T) @ R_half.T
    np.testing.assert_allclose(Q_next @ A @ Q_next.T, carried, rtol=RTOL, atol=1e-18)
    np.testing.assert_allclose(Q_next.T @ Q_next, np.eye(3), atol=1e-14)
    np.testing.assert_allclose(cp.rate_frame_np(R_half, Q_n), R_half @ Q_n, rtol=RTOL)

    out = env["mats"]  # allocated with the fixture, before any kernel ran

    @ti.kernel
    def run(R: _M3, Q: _M3):
        out[0] = cp.advance_rate_frame(R, Q)
        out[1] = cp.rate_frame(R, Q)

    run(np.asarray(R_half, float), np.asarray(Q_n, float))
    np.testing.assert_allclose(out.to_numpy()[0], Q_next, rtol=RTOL, atol=1e-15)
    np.testing.assert_allclose(out.to_numpy()[1], R_half @ Q_n, rtol=RTOL, atol=1e-15)
