"""``EOS.energy_mode``: the internal energy of the effective-stress EOS return (``CPP_EOS_eff*``).

``plastic_work`` (default): ``E`` gains the dissipated plastic work only, so an elastic path
leaves it unchanged. ``full`` (``CPP_EOS_eff_full``): ``E`` also takes the volumetric work
``-p dJ`` per reference volume, trapezoidal in the EOS pressure with ``p_n+1`` at ``E_n+1``,
solved in closed form. On an elastic uniaxial-strain compression path:

* ``Gamma0 = a = 0``, ``S1 = 1``: ``p = K (1/J - 1) / J`` does not depend on ``E`` and
  ``E(J) = K (1/J + ln J - 1)`` in closed form; the trapezoid converges to it at second order;
* SS304L (``Gamma0 = 1.75``): every step satisfies its implicit trapezoid equation to round-off,
  and the path converges at second order to the ODE ``dE/dJ = -p(J, E)``;
* ``plastic_work`` keeps ``E`` constant on the same path.
"""

import gc

import numpy as np
import pytest
import taichi as ti

_V6 = ti.types.vector(6, ti.f64)
_E_MOD, _NU, _RHO = 183.04e9, 0.28, 7900.0
_MATERIAL = {
    "id": 0,
    "type": "PowerLawSimp",
    "Elastic": {"E": _E_MOD, "nu": _NU, "rho": _RHO},
    # Elastic throughout: the yield stress is never reached.
    "Plastic": {"sigma0": 1.0e15, "K": 0.0, "n": 1.0},
    "Thermal": {"specific_heat": 477.0, "QT_factor": 0.9},
}
_LINEAR = {"rho0": _RHO, "C0": 4570.0, "S1": 1.0, "Gamma0": 0.0, "a": 0.0}
_SS304L = {"rho0": _RHO, "C0": 4570.0, "S1": 1.48, "Gamma0": 1.75, "a": 0.0}
_K = _RHO * 4570.0**2


def _pressure(eos, J, E):
    """Zhang 2023 eqs. 29-30 (alpha = 0) in compression (J < 1)."""
    chi = 1.0 / J - 1.0
    beta = (1.0 + (1.0 - 0.5 * eos["Gamma0"]) * chi) / (1.0 - (eos["S1"] - 1.0) * chi) ** 2
    return beta * eos["rho0"] * eos["C0"] ** 2 * chi + eos["Gamma0"] * E


@pytest.fixture(scope="module", autouse=True)
def _taichi():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    yield
    gc.collect()
    ti.reset()


def _model(eos_params, energy):
    from ticonstit import EVP_Uni
    from ticonstit.EOS.EOS_functions import EOS_functions
    from ticonstit.Stress_models import SM_factory
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
    from ticonstit.Stress_models.PlasticityModels import PowerLawSimp
    from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic

    eos = EOS_functions(dict(eos_params), "Gruneisen", float_ti=ti.f64, energy=energy)
    sm = SM_factory.StressModel(
        _MATERIAL, ElasticIsotropic, ThermalIsotropic, PowerLawSimp, EOS=eos, ti_type=ti.f64
    )
    return EVP_Uni.constitutive_model(sm, is_eng=2, ti_type=ti.f64, do_rate=0)


def _path(model, J_end, n_steps, full):
    """Energies along ``J = 1 -> J_end`` in ``n_steps`` uniaxial-strain steps (dt = 1)."""
    J = np.exp(np.linspace(0.0, np.log(J_end), n_steps + 1))

    @ti.kernel
    def step(D: _V6, s: _V6, J_n: ti.f64, J_np1: ti.f64, E_n: ti.f64) -> ti.f64:
        E_np1 = E_n
        if ti.static(full):
            _s, _se, _p, _e, _t, _vm, _dep, _peos, E_full = model.CPP_EOS_eff_full(
                D, s, 0.0, 293.0, 1.0, J_n, J_np1, E_n
            )
            E_np1 = E_full
        else:
            _s, _se, _p, _e, _t, _vm, _dep, _peos, E_pw = model.CPP_EOS_eff(
                D, s, 0.0, 293.0, 1.0, J_np1, E_n
            )
            E_np1 = E_pw
        return E_np1

    E = np.zeros(n_steps + 1)
    for k in range(n_steps):
        D = [float(np.log(J[k + 1] / J[k])), 0.0, 0.0, 0.0, 0.0, 0.0]
        E[k + 1] = step(D, [0.0] * 6, J[k], J[k + 1], E[k])
    return J, E


def test_energy_mode_defaults_to_plastic_work_and_rejects_unknown():
    from ticonstit.EOS.EOS_functions import EOS_functions

    assert EOS_functions(dict(_SS304L), "Gruneisen").energy_mode == "plastic_work"
    with pytest.raises(ValueError, match="plastic_work"):
        EOS_functions(dict(_SS304L), "Gruneisen", energy="pdv")


def test_plastic_work_keeps_the_energy_on_an_elastic_path():
    _J, E = _path(_model(_SS304L, "plastic_work"), 0.9, 20, full=False)
    assert np.all(E == 0.0)


def test_full_matches_the_closed_form_compression_energy():
    """``p = K (1/J - 1)/J``: ``E(J) = K (1/J + ln J - 1)``; trapezoid error O(dJ^2)."""
    model = _model(_LINEAR, "full")
    errors = []
    for n in (20, 40, 80):
        J, E = _path(model, 0.9, n, full=True)
        exact = _K * (1.0 / J + np.log(J) - 1.0)
        errors.append(np.abs(E - exact).max() / exact[-1])
    assert errors[-1] < 5e-5  # dJ = 1.3e-3 per step, far above an explicit FE step
    rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    np.testing.assert_allclose(rates, 2.0, atol=0.05)


def test_full_is_the_implicit_trapezoid_and_converges_to_the_energy_ode():
    """SS304L: ``E_n+1 = E_n - (p_n + p(J_n+1, E_n+1)) dJ / 2`` exactly; second-order in dJ."""
    from scipy.integrate import solve_ivp

    model = _model(_SS304L, "full")
    J, E = _path(model, 0.85, 40, full=True)
    for k in range(40):
        rhs = E[k] - 0.5 * (
            _pressure(_SS304L, J[k], E[k]) + _pressure(_SS304L, J[k + 1], E[k + 1])
        ) * (J[k + 1] - J[k])
        assert E[k + 1] == pytest.approx(rhs, rel=1e-12, abs=1e-6)

    ref = solve_ivp(
        lambda j, e: [-_pressure(_SS304L, j, e[0])], (1.0, 0.85), [0.0], rtol=1e-12, atol=1e-6
    ).y[0, -1]
    errors = []
    for n in (20, 40, 80):
        _J, E = _path(model, 0.85, n, full=True)
        errors.append(abs(E[-1] - ref) / ref)
    assert errors[-1] < 5e-5  # dJ = 1.3e-3 per step, far above an explicit FE step
    rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    np.testing.assert_allclose(rates, 2.0, atol=0.1)
    # The compression work is positive and the energy feeds back into the pressure.
    assert ref > 0.0
