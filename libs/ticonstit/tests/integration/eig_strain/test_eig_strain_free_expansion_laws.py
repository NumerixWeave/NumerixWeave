"""Thermal eigenstrain through real constitutive laws: free expansion gives zero stress and
full constraint gives the analytic thermal stress, for a small-strain elastic law, the
Neo-Hookean hyperelastic law and the rate-form J2 update of ``EVP_Uni`` (f64, CPU).

The laws are unchanged; only the kinematic quantity they receive goes through
``EigenstrainCoupling``, which is what makes the eigenstrain model-independent.
"""

from itertools import pairwise

import numpy as np
import pytest
import taichi as ti

RTOL = 1e-10
E, NU = 210e9, 0.3
K_BULK = E / (3 * (1 - 2 * NU))
MU = E / (2 * (1 + NU))
LAME = NU * E / ((1 + NU) * (1 - 2 * NU))
ALPHA = 12e-6
ALPHAS = (1.0e-5, 2.5e-5, 4.0e-6)
T_SF = 293.0
_V6 = ti.types.vector(6, ti.f64)
_M3 = ti.types.matrix(3, 3, ti.f64)
_PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))

_STEEL_JC = {
    "id": "steel_jc",
    "type": "JohnsonCook",
    "Elastic": {"E": E, "nu": NU, "rho": 7800},
    "Thermal": {"thermal_expansion": ALPHA, "specific_heat": 450.0, "QT_factor": 0.9, "k": 50.0},
    "Plastic": {
        "A": 792e6,
        "B": 510e6,
        "n": 0.26,
        "C": 0.014,
        "edot0": 1.0,
        "m": 1.03,
        "T_ref": 293.0,
        "T_melt": 1793.0,
    },
}


def _voigt(A):
    return np.array([A[i, j] for i, j in _PAIRS])


def _C_voigt():
    """Isotropic tensorial-Voigt stiffness (shear diagonal 2 mu), as ``get_Lmat(2)``."""
    C = np.zeros((6, 6))
    C[:3, :3] = LAME
    C[np.arange(3), np.arange(3)] += 2 * MU
    C[np.arange(3, 6), np.arange(3, 6)] = 2 * MU
    return C


@pytest.fixture(scope="module")
def env():
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    from ticonstit import EVP_Uni as evp
    from ticonstit.eig_strain import EigenstrainCoupling, ThermalExpansion
    from ticonstit.HyperElastic import HyperElasticNeoHookean
    from ticonstit.orientation import R_from_euler_xyz
    from ticonstit.Stress_models import SM_factory
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
    from ticonstit.Stress_models.PlasticityModels import JohnsonCook
    from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic

    elastic = ElasticIsotropic(_STEEL_JC["Elastic"], ti_type=ti.f64)
    neo = HyperElasticNeoHookean(mu=MU, kappa=K_BULK, stress_measure="pk2")
    sm = SM_factory.StressModel(
        _STEEL_JC,
        ElasticIsotropic,
        ThermalIsotropic,
        JohnsonCook,
        PF_model=None,
        EOS=None,
        ti_type=ti.f64,
    )
    plastic = evp.constitutive_model(sm, ti_type=ti.f64)

    @ti.kernel
    def small_strain_stress(cp: ti.template(), eps: _V6, T: ti.f64, Q: _M3) -> _V6:
        eps_mech = cp.small_strain(eps, ti.Vector([T]), Q)
        return elastic.get_Lmat(2) @ eps_mech

    @ti.kernel
    def neo_hookean_pk2(cp: ti.template(), F: _M3, T: ti.f64, Q: _M3) -> _M3:
        F_mech = cp.deformation_gradient(F, ti.Vector([T]), Q)
        return neo.stress_ti(F_mech)

    @ti.kernel
    def rate_form_stress(
        cp: ti.template(), D: _V6, stress: _V6, T0: ti.f64, T1: ti.f64, dt: ti.f64, Q: _M3
    ) -> _V6:
        D_mech = cp.rate_of_deformation(D, ti.Vector([T0]), ti.Vector([T1]), dt, Q)
        inp = evp.make_stress_update_input(D_mech, stress, 0.0, T_SF, dt)
        return plastic.Stress_Update(inp).stress

    Q = R_from_euler_xyz(0.37, -1.1, 2.3)
    iso = EigenstrainCoupling.from_contributions([ThermalExpansion.isotropic(ALPHA, T_SF)])
    ortho = EigenstrainCoupling.from_contributions([ThermalExpansion.orthotropic(ALPHAS, T_SF)])
    yield {
        "small": small_strain_stress,
        "neo": neo_hookean_pk2,
        "neo_host": neo,
        "rate": rate_form_stress,
        "Q": Q,
        "iso": iso,
        "ortho": ortho,
    }
    ti.reset()


# ---------------------------------------------------------------------------
# Small-strain elastic law
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["iso", "ortho"])
def test_small_strain_free_expansion_is_stress_free(env, case):
    cp, Q, T = env[case], env["Q"], T_SF + 250.0
    eps = _voigt(cp.bundle.strain_np([T], Q))
    sigma = env["small"](cp, eps, T, Q).to_numpy()
    assert np.abs(sigma).max() <= 1e-12 * E * np.abs(eps).max()


def test_small_strain_fully_constrained_block(env):
    dT = 120.0
    sigma = env["small"](env["iso"], np.zeros(6), T_SF + dT, env["Q"]).to_numpy()
    ref = _voigt(-3 * K_BULK * ALPHA * dT * np.eye(3))
    np.testing.assert_allclose(sigma, ref, rtol=RTOL, atol=1e-6)


def test_small_strain_clamped_uniaxial_bar(env):
    """Bar clamped along x, free laterally: eps_yy = eps_zz = (1 + nu) alpha dT, sigma = -E alpha dT."""
    dT = 80.0
    lat = (1 + NU) * ALPHA * dT
    sigma = env["small"](env["iso"], np.array([0, lat, lat, 0, 0, 0.0]), T_SF + dT, env["Q"])
    sigma = sigma.to_numpy()
    np.testing.assert_allclose(sigma[0], -E * ALPHA * dT, rtol=RTOL)
    assert np.abs(sigma[1:]).max() <= 1e-9 * E * ALPHA * dT


def test_small_strain_fully_constrained_rotated_orthotropic(env):
    dT = 150.0
    Q = env["Q"]
    eps_star = Q @ np.diag(np.asarray(ALPHAS) * dT) @ Q.T
    ref = _C_voigt() @ _voigt(-eps_star)
    sigma = env["small"](env["ortho"], np.zeros(6), T_SF + dT, Q).to_numpy()
    np.testing.assert_allclose(sigma, ref, rtol=RTOL, atol=1e-9 * np.abs(ref).max())


# ---------------------------------------------------------------------------
# Neo-Hookean (finite strain, multiplicative split)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["iso", "ortho"])
def test_neo_hookean_free_expansion_is_stress_free(env, case):
    cp, Q, T = env[case], env["Q"], T_SF + 900.0
    F_star = cp.bundle.stretch_np([T], Q)
    S = env["neo"](cp, F_star, T, Q).to_numpy()
    assert np.abs(S).max() <= 1e-12 * K_BULK


@pytest.mark.parametrize("dT", [-200.0, 100.0, 600.0])
def test_neo_hookean_fully_constrained_closed_form(env, dT):
    """F = I: F_mech = lam I, lam = exp(-alpha dT); S = kappa (J - 1) J lam^-2 I, J = lam^3."""
    S = env["neo"](env["iso"], np.eye(3), T_SF + dT, env["Q"]).to_numpy()
    lam = np.exp(-ALPHA * dT)
    J = lam**3
    np.testing.assert_allclose(S, K_BULK * (J - 1) * J / lam**2 * np.eye(3), rtol=RTOL, atol=1e-6)


def test_neo_hookean_fully_constrained_rotated_orthotropic(env):
    dT = 400.0
    Q = env["Q"]
    F_mech_ref = Q @ np.diag(np.exp(-np.asarray(ALPHAS) * dT)) @ Q.T
    ref = env["neo_host"].stress(F_mech_ref)
    S = env["neo"](env["ortho"], np.eye(3), T_SF + dT, Q).to_numpy()
    np.testing.assert_allclose(S, ref, rtol=RTOL, atol=1e-9 * np.abs(ref).max())


# ---------------------------------------------------------------------------
# Rate-form elastoplastic update (EVP_Uni, Johnson-Cook J2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", ["iso", "ortho"])
def test_rate_form_free_expansion_is_stress_free(env, case):
    cp, Q, dt = env[case], env["Q"], 1e-3
    T0, T1 = T_SF, T_SF + 300.0
    D = _voigt(cp.bundle.increment_np([T0], [T1], Q)) / dt
    sigma = env["rate"](cp, D, np.zeros(6), T0, T1, dt, Q).to_numpy()
    assert np.abs(sigma).max() <= 1e-12 * E * ALPHA * 300.0


def test_rate_form_fully_constrained_block_over_many_steps(env):
    """Twenty heating steps under full constraint stay elastic (hydrostatic) and sum exactly."""
    dT, n, dt = 200.0, 20, 1e-3
    sigma = np.zeros(6)
    temps = T_SF + np.linspace(0.0, dT, n + 1)
    for T0, T1 in pairwise(temps):
        sigma = env["rate"](env["iso"], np.zeros(6), sigma, T0, T1, dt, env["Q"]).to_numpy()
    ref = _voigt(-3 * K_BULK * ALPHA * dT * np.eye(3))
    np.testing.assert_allclose(sigma, ref, rtol=RTOL, atol=1e-6)


def test_rate_form_clamped_uniaxial_bar(env):
    dT, dt = 100.0, 1e-3  # E alpha dT = 252 MPa < A = 792 MPa: elastic
    lat = (1 + NU) * ALPHA * dT / dt
    D = np.array([0.0, lat, lat, 0, 0, 0])
    sigma = env["rate"](env["iso"], D, np.zeros(6), T_SF, T_SF + dT, dt, env["Q"]).to_numpy()
    np.testing.assert_allclose(sigma[0], -E * ALPHA * dT, rtol=RTOL)
    assert np.abs(sigma[1:]).max() <= 1e-9 * E * ALPHA * dT


def test_rate_form_fully_constrained_rotated_orthotropic(env):
    dT, dt = 50.0, 1e-3
    Q = env["Q"]
    deps_star = Q @ np.diag(np.asarray(ALPHAS) * dT) @ Q.T
    ref = _C_voigt() @ _voigt(-deps_star)
    s_dev = ref - ref[:3].mean() * np.array([1, 1, 1, 0, 0, 0])
    assert np.sqrt(1.5 * (s_dev[:3] @ s_dev[:3] + 2 * s_dev[3:] @ s_dev[3:])) < 792e6
    sigma = env["rate"](env["ortho"], np.zeros(6), np.zeros(6), T_SF, T_SF + dT, dt, Q)
    np.testing.assert_allclose(sigma.to_numpy(), ref, rtol=RTOL, atol=1e-9 * np.abs(ref).max())
