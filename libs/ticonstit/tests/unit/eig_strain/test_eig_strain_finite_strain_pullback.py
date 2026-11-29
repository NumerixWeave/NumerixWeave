"""Finite-strain pull-back of a law's response to the reference configuration (f64, CPU).

``EigenstrainCoupling.pk2_from_mechanical`` / ``pk2_tangent_from_mechanical`` map the PK2 stress
and Pattern-2 tangent a law returns at ``F_mech = F F*^-1`` back to ``E`` of ``F``;
``log_volume_ratio`` gives ``ln det F_mech``. Checked against: the device twins, the derivative
of the stored energy ``W(E) = det(F*) W_mech(E_mech(E))`` by central differences, and the
Cauchy stress, which must be the law's own.
"""

import numpy as np
import pytest
import taichi as ti

RTOL = 1e-10
T_SF = 293.0
_V6 = ti.types.vector(6, ti.f64)
_M3 = ti.types.matrix(3, 3, ti.f64)
_M6 = ti.types.matrix(6, 6, ti.f64)
_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def _svk_c6(E, nu):
    """Pattern-2 isotropic stiffness (shear columns doubled), raw tensorial Voigt."""
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    mu = E / (2 * (1 + nu))
    C = np.zeros((6, 6))
    C[:3, :3] = lam
    C[np.arange(3), np.arange(3)] += 2 * mu
    C[np.arange(3, 6), np.arange(3, 6)] = 2 * mu
    return C


def _voigt(A):
    return np.array([A[i, j] for i, j in _PAIRS])


def _sym(v):
    return np.array([[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]])


@pytest.fixture(scope="module")
def env():
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    from ticonstit import eig_strain as mod
    from ticonstit.orientation import R_from_euler_xyz

    out_m3 = ti.Matrix.field(3, 3, ti.f64, shape=())
    out_m6 = ti.Matrix.field(6, 6, ti.f64, shape=())
    out_s = ti.field(ti.f64, shape=())

    @ti.kernel
    def run(cp: ti.template(), S: _M3, C6: _M6, log_J: ti.f64, T: ti.f64, Q: _M3):
        x = ti.Vector([T])
        out_m3[None] = cp.pk2_from_mechanical(S, x, Q)
        out_m6[None] = cp.pk2_tangent_from_mechanical(C6, x, Q)
        out_s[None] = cp.log_volume_ratio(log_J, x, Q)

    def device(cp, S, C6, log_J, T, Q):
        run(cp, np.asarray(S, float), np.asarray(C6, float), log_J, T, np.asarray(Q, float))
        return out_m3.to_numpy(), out_m6.to_numpy(), float(out_s.to_numpy())

    yield {
        "mod": mod,
        "device": device,
        "Q": R_from_euler_xyz(0.37, -1.1, 2.3),
        "iso": mod.ThermalExpansion.isotropic(1.2e-5, T_SF),
        "ortho": mod.ThermalExpansion.orthotropic((1.0e-5, 2.5e-5, -4.0e-6), T_SF),
    }
    ti.reset()


def _coupling(env, case):
    mod = env["mod"]
    if case == "none":
        return mod.EigenstrainCoupling.none()
    if case == "ortho_dev":
        return mod.EigenstrainCoupling.from_contributions([env["ortho"]], deviatoric_only=True)
    return mod.EigenstrainCoupling.from_contributions([env[case]])


_S = np.array([[3.0e8, 2.0e7, -5.0e6], [2.0e7, -1.2e8, 4.0e7], [-5.0e6, 4.0e7, 7.0e7]])
_C6 = _svk_c6(2.0e11, 0.3) + np.diag([1e9, 2e9, -5e8, 3e8, 1e8, 2e8])
_T = 1100.0  # [K], 807 K above T_sf: large enough that det(F*) F*^-2 is far from I.


@pytest.mark.parametrize("case", ["none", "iso", "ortho", "ortho_dev"])
def test_device_matches_host(env, case):
    cp = _coupling(env, case)
    S, C6, lj = env["device"](cp, _S, _C6, 0.013, _T, env["Q"])
    np.testing.assert_allclose(S, cp.pk2_from_mechanical_np(_S, [_T], env["Q"]), rtol=RTOL)
    np.testing.assert_allclose(
        C6, cp.pk2_tangent_from_mechanical_np(_C6, [_T], env["Q"]), rtol=RTOL, atol=1e-3
    )
    assert lj == pytest.approx(cp.log_volume_ratio_np(0.013, [_T], env["Q"]), rel=RTOL)
    if case == "none":
        assert np.array_equal(S, _S) and np.array_equal(C6, _C6) and lj == 0.013


@pytest.mark.parametrize("case", ["iso", "ortho"])
def test_stress_and_tangent_are_derivatives_of_the_stored_energy(env, case):
    """S = dW/dE and C = dS/dE with W(E) = det(F*) W_svk(E_mech), E_mech = G (E - E*) G."""
    cp = _coupling(env, case)
    Q = env["Q"]
    C6 = _svk_c6(2.0e11, 0.3)
    G = cp.bundle.stretch_inv_np([_T], Q)
    Jstar = 1.0 / np.linalg.det(G)
    metric = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])

    def e_mech(E):
        Fs = np.linalg.inv(G)
        return G @ (E - 0.5 * (Fs.T @ Fs - np.eye(3))) @ G

    def energy(E):
        e = _voigt(e_mech(E))
        return Jstar * 0.5 * e @ (metric * (C6 @ e))

    def pk2(E):
        return cp.pk2_from_mechanical_np(_sym(C6 @ _voigt(e_mech(E))), [_T], Q)

    E0 = _sym([2e-3, -1e-3, 5e-4, 4e-4, -2e-4, 1e-4])
    h = 1e-7
    S_fd = np.zeros((3, 3))
    C_fd = np.zeros((6, 6))
    for b, (k, l) in enumerate(_PAIRS):
        dE = np.zeros((3, 3))
        dE[k, l] = dE[l, k] = h
        # A symmetric perturbation of a shear pair moves two entries, so dW = 2 S_kl h there.
        S_fd[k, l] = S_fd[l, k] = (
            (energy(E0 + dE) - energy(E0 - dE)) / (2 * h) / (1.0 if k == l else 2.0)
        )
        C_fd[:, b] = _voigt(pk2(E0 + dE) - pk2(E0 - dE)) / (2 * h)
    np.testing.assert_allclose(pk2(E0), S_fd, rtol=1e-6, atol=1e-6 * np.abs(S_fd).max())
    # Pattern-2: column b maps the tensorial strain entry, so a shear column holds dS/dE_kl
    # summed over both (k, l) and (l, k): exactly the symmetric finite difference above.
    C_lib = cp.pk2_tangent_from_mechanical_np(C6, [_T], Q)
    np.testing.assert_allclose(C_lib, C_fd, rtol=1e-6, atol=1e-6 * np.abs(C_fd).max())
    # The device route agrees with the host twin (checked separately above) and is not the
    # plain law tangent: det(F*) G G G G differs from the identity by O(alpha dT).
    assert np.abs(C_lib - C6).max() > 1e-3 * np.abs(C6).max()


@pytest.mark.parametrize("case", ["iso", "ortho"])
def test_cauchy_stress_is_the_law_cauchy_stress(env, case):
    cp = _coupling(env, case)
    Q = env["Q"]
    F = np.array([[1.01, 0.02, -0.003], [0.004, 0.995, 0.01], [-0.006, 0.002, 1.003]])
    F_mech = cp.deformation_gradient_np(F, [_T], Q)
    S_mech = _S
    S = cp.pk2_from_mechanical_np(S_mech, [_T], Q)
    sigma = F @ S @ F.T / np.linalg.det(F)
    sigma_mech = F_mech @ S_mech @ F_mech.T / np.linalg.det(F_mech)
    np.testing.assert_allclose(sigma, sigma_mech, rtol=RTOL, atol=1e-6)
    lj = cp.log_volume_ratio_np(np.log(np.linalg.det(F)), [_T], Q)
    assert lj == pytest.approx(np.log(np.linalg.det(F_mech)), rel=1e-9)


def test_isotropic_closed_form(env):
    """Isotropic F* = e^theta I: S = e^theta S_mech, C = e^-theta C_mech."""
    cp = _coupling(env, "iso")
    theta = 1.2e-5 * (_T - T_SF)
    np.testing.assert_allclose(cp.pk2_from_mechanical_np(_S, [_T]), np.exp(theta) * _S, rtol=RTOL)
    np.testing.assert_allclose(
        cp.pk2_tangent_from_mechanical_np(_C6, [_T]), np.exp(-theta) * _C6, rtol=RTOL
    )
