"""``EOS.energy: full`` with spall damage: ``E`` takes the work of the pressure actually carried.

The carried pressure is ``wt p`` in tension (``p < 0``) and ``p`` in compression, the stress
convention of ``CPP_EOS_eff``. The ``-p dJ`` energy work uses it at both ends of the trapezoid,
so ``E`` is the first-law state of the damaged material. Elastic paths (the yield stress is never
reached), dt = 1, at fixed spall damage:

* a closed volumetric cycle in tension: every step's energy change is the trapezoid of the
  carried pressure the return publishes in its stress, the cycle returns ``E`` to its start, and
  the excursion is about ``wt`` times the intact one;
* steps that cross ``p = 0`` in each direction obey the same balance with the branch each end
  pressure actually takes;
* ``wt = 1`` is the undegraded update, and compression is bit-identical at any ``wt``;
* ``EOS_functions.full_energy_update`` returns the branch consistent with its end pressure.
"""

import gc
from itertools import pairwise

import numpy as np
import pytest
import taichi as ti

_V6 = ti.types.vector(6, ti.f64)
_OUT = ti.types.vector(4, ti.f64)

_E_MOD, _NU, _RHO = 183.04e9, 0.28, 7900.0
_MATERIAL = {
    "id": 0,
    "type": "PowerLawSimp",
    "Elastic": {"E": _E_MOD, "nu": _NU, "rho": _RHO},
    "Plastic": {"sigma0": 1.0e15, "K": 0.0, "n": 1.0},
    "Thermal": {"specific_heat": 477.0, "QT_factor": 0.9},
}
# SS304L, Zhang 2023 Table 1.
_EOS = {"rho0": _RHO, "C0": 4570.0, "S1": 1.48, "Gamma0": 1.75, "a": 0.0}
_PF_CZM = {
    "Gc": 1.0e3,
    "ell": 1.0e-5,
    "kappa": 0.0,
    "xi": 2.0,
    "m": 2.5,
    "a1": 5.0,
    "a2": 0.1748,
    "a3": 0.0,
    "eta_d": 0.0,
    "c_alpha": np.pi,
    "dev_degradation_beta": 1.0,
}
_D_T = 0.5  # wt = 0.061 for this PF-CZM law


def _zhang_pressure(J, E):
    """Zhang 2023 eqs. 29-30 with alpha = 0, ``chi = 1/J - 1``."""
    chi = 1.0 / J - 1.0
    beta = 1.0
    if chi > 0.0:
        beta = (1.0 + (1.0 - 0.5 * _EOS["Gamma0"]) * chi) / (1.0 - (_EOS["S1"] - 1.0) * chi) ** 2
    return beta * _EOS["rho0"] * _EOS["C0"] ** 2 * chi + _EOS["Gamma0"] * E


@pytest.fixture(scope="module")
def model(taichi_initialized, bit_identity_init_kwargs):
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu, **bit_identity_init_kwargs)

    from ticonstit import EVP_Uni
    from ticonstit.EOS.EOS_functions import EOS_functions
    from ticonstit.PFF.decomposition_adapter import SPALL
    from ticonstit.PFF.SEdecomposition import StrainEnergyDecomposition
    from ticonstit.PFF.UniPF_Frac import UniPF_Frac
    from ticonstit.Stress_models import SM_factory
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
    from ticonstit.Stress_models.PlasticityModels import PowerLawSimp
    from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic

    spall = UniPF_Frac(
        dict(_PF_CZM),
        SPALL(StrainEnergyDecomposition(ti_type=ti.f64)),
        drive_mode="vol+",
        ti_type=ti.f64,
    )
    eos = EOS_functions(dict(_EOS), "Gruneisen", float_ti=ti.f64, energy="full")
    sm = SM_factory.StressModel(
        _MATERIAL,
        ElasticIsotropic,
        ThermalIsotropic,
        PowerLawSimp,
        PF_model=[spall],
        EOS=eos,
        ti_type=ti.f64,
    )
    m = EVP_Uni.constitutive_model(sm, is_eng=2, ti_type=ti.f64, do_rate=0)
    yield m
    del m, sm, spall, eos
    gc.collect()
    ti.reset()


_KERNELS: dict = {}


def _step(model, J_n, J_np1, E_n, d_t):
    """One uniaxial-strain ``CPP_EOS_eff_full`` step: ``(E_np1, carried p, p_eos, wt)``.

    The carried pressure is read from the returned physical stress, ``-tr(sigma)/3``.
    """
    if "run" not in _KERNELS:

        @ti.kernel
        def run(D: _V6, J_n: ti.f64, J_np1: ti.f64, E_n: ti.f64, d_t: ti.f64) -> _OUT:
            s, _se, _p, _e, _t, _vm, _dep, p_eos, E_np1 = model.CPP_EOS_eff_full(
                D, ti.Vector.zero(ti.f64, 6), 0.0, 293.0, 1.0, J_n, J_np1, E_n, 0.0, d_t
            )
            return ti.Vector(
                [
                    E_np1,
                    -(s[0] + s[1] + s[2]) / 3.0,
                    p_eos,
                    model.PF_Spall.degradation(d_t),
                ]
            )

        _KERNELS["run"] = run
    D = [float(np.log(J_np1 / J_n)), 0.0, 0.0, 0.0, 0.0, 0.0]
    r = _KERNELS["run"](D, J_n, J_np1, E_n, d_t).to_numpy()
    return float(r[0]), float(r[1]), float(r[2]), float(r[3])


def _carried_at(model, J, E, d_t):
    """Carried pressure of the state ``(J, E)``: a zero-increment step leaves ``E`` unchanged."""
    E_same, p_c, _p, _wt = _step(model, J, J, E, d_t)
    assert E_same == E
    return p_c


def _path(model, J_path, E0, d_t):
    E = [E0]
    p_c = [_carried_at(model, J_path[0], E0, d_t)]
    for J_n, J_np1 in pairwise(J_path):
        E_np1, pc_np1, _p, _wt = _step(model, J_n, J_np1, E[-1], d_t)
        E.append(E_np1)
        p_c.append(pc_np1)
    return np.array(E), np.array(p_c)


def test_tension_cycle_returns_the_work_actually_done(model):
    up = np.linspace(1.0005, 1.006, 60)
    J_path = np.concatenate([up, up[-2::-1]])
    E, p_c = _path(model, J_path, 0.0, _D_T)
    assert np.all(p_c < 0.0)  # in tension throughout
    dJ = np.diff(J_path)
    trapezoid = -0.5 * (p_c[:-1] + p_c[1:]) * dJ
    excursion = np.abs(E - E[0]).max()
    assert excursion > 1.0e4
    # Each step: the energy change is the work of the carried pressure, to round-off.
    np.testing.assert_allclose(np.diff(E), trapezoid, rtol=1e-10, atol=1e-12 * excursion)
    # Net change = integral of the carried pressure over the closed cycle, which is zero.
    assert E[-1] - E[0] == pytest.approx(trapezoid.sum(), abs=1e-12 * excursion)
    assert abs(E[-1] - E[0]) < 1e-11 * excursion
    # The degraded material does about wt of the intact work.
    E_intact, _pc = _path(model, J_path, 0.0, 0.0)
    wt = _step(model, 1.0, 1.0, 0.0, _D_T)[3]
    assert 0.01 < wt < 0.1
    ratio = (E.max() - E[0]) / (E_intact.max() - E_intact[0])
    assert ratio == pytest.approx(wt, rel=1e-2)


@pytest.mark.parametrize(("J_n", "J_np1"), [(0.999, 1.001), (1.001, 0.999)])
def test_step_across_zero_pressure_balances_the_carried_work(model, J_n, J_np1):
    E_n = 0.0
    p_cn = _carried_at(model, J_n, E_n, _D_T)
    E_np1, p_cnp1, p_eos, wt = _step(model, J_n, J_np1, E_n, _D_T)
    p_eos_n = _zhang_pressure(J_n, E_n)
    assert np.sign(p_eos_n) == -np.sign(p_eos)  # the step crosses p = 0
    # Each end carries its own branch: wt p in tension, p in compression.
    # (-tr(sigma)/3 carries the round-off of the deviator's trace, ~1e-16 of the deviator.)
    assert p_cnp1 == pytest.approx(p_eos * (wt if p_eos < 0.0 else 1.0), rel=1e-12, abs=1e-6)
    assert p_cn == pytest.approx(p_eos_n * (wt if p_eos_n < 0.0 else 1.0), rel=1e-12, abs=1e-6)
    assert E_np1 - E_n == pytest.approx(-0.5 * (p_cn + p_cnp1) * (J_np1 - J_n), rel=1e-12)
    # The undegraded trapezoid would give nearly zero net work across the symmetric crossing.
    undegraded = -0.5 * (p_eos_n + _zhang_pressure(J_np1, E_np1)) * (J_np1 - J_n)
    assert abs(undegraded) < 1e-2 * abs(E_np1 - E_n)


def test_intact_point_is_the_undegraded_trapezoid(model):
    """``wt = 1``: ``E_n+1 = (E_n - (p_n + A) dJ/2) / (1 + Gamma dJ/2)``, any pressure sign."""
    for J_n, J_np1, E_n in [
        (1.0, 1.002, 0.0),
        (1.002, 1.004, 2.0e8),
        (0.999, 1.001, 0.0),
        (1.001, 0.999, 0.0),
        (1.0, 0.99, 2.0e8),
    ]:
        E_np1, p_c, p_eos, wt = _step(model, J_n, J_np1, E_n, 0.0)
        assert wt == 1.0
        dJ = J_np1 - J_n
        gamma = _EOS["Gamma0"]
        ref = (E_n - 0.5 * (_zhang_pressure(J_n, E_n) + _zhang_pressure(J_np1, 0.0)) * dJ) / (
            1.0 + 0.5 * gamma * dJ
        )
        assert E_np1 == pytest.approx(ref, rel=1e-12, abs=1e-6)
        assert p_c == pytest.approx(p_eos, rel=1e-12, abs=1e-6)


def test_compression_is_bit_identical_at_any_spall_damage(model):
    for J_n, J_np1, E_n in [(0.999, 0.99, 0.0), (0.99, 0.985, 2.0e8), (1.0, 1.002, 2.0e8)]:
        intact = _step(model, J_n, J_np1, E_n, 0.0)
        damaged = _step(model, J_n, J_np1, E_n, _D_T)
        assert intact[2] > 0.0 and _zhang_pressure(J_n, E_n) > 0.0
        assert damaged[:3] == intact[:3]


_EOS_KERNELS: dict = {}


def test_full_energy_update_keeps_the_branch_of_its_end_pressure(model):
    eos = model.StressModel.EOS
    if "upd" not in _EOS_KERNELS:

        @ti.kernel
        def upd(E_q: ti.f64, p_nc: ti.f64, J_n: ti.f64, J_np1: ti.f64, wt: ti.f64) -> _OUT:
            chi = 1.0 / J_np1 - 1.0
            E = eos.full_energy_update(E_q, p_nc, J_n, J_np1, chi, wt)
            return ti.Vector([E, eos.get_pressure(chi, E), 0.0, 0.0])

        _EOS_KERNELS["upd"] = upd
    rng = np.random.default_rng(7)
    n_tension = n_compression = 0
    for _ in range(200):
        J_n = 1.0 + rng.uniform(-3e-3, 3e-3)
        J_np1 = J_n + rng.uniform(-2e-3, 2e-3)
        E_q = rng.uniform(-2e8, 4e8)
        p_nc = rng.uniform(-1e9, 1e9)
        wt = rng.uniform(1e-3, 1.0)
        E, p, _u, _v = _EOS_KERNELS["upd"](E_q, p_nc, J_n, J_np1, wt).to_numpy()
        c = wt if p < 0.0 else 1.0
        n_tension += p < 0.0
        n_compression += p >= 0.0
        scale = abs(E_q) + abs(p_nc * (J_np1 - J_n)) + 1.0
        balance = E_q - 0.5 * (p_nc + c * p) * (J_np1 - J_n)
        assert abs(E - balance) <= 1e-13 * scale
    assert n_tension > 20 and n_compression > 20
