"""``EOSCoupling`` composes EOS pressure with isotropic and anisotropic plasticity.

Plasticity owns the deviatoric part and the EOS the hydrostatic part: the brick reproduces
``EVP_Uni.CPP_EOS`` for J2, is pressure-shift invariant for Yld2004/Hill48, wrong compositions
are detected, and the plastic integrator carries an inert seam by default.
"""

import gc
import math

import numpy as np
import pytest
import taichi as ti

from ticonstit.bricks.anisotropic_plasticity import (
    AssociativeAnisotropicPlasticityBlock,
)
from ticonstit.bricks.eos_coupling import (
    EOSCoupling,
    compose_stress_voigt,
    compose_tangent_voigt,
    eos_bulk_tangent,
)
from ticonstit.criteria import make_criterion_param_field


@pytest.fixture(autouse=True)
def _fresh_taichi():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN)
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN)


# --------------------------------------------------------------------------- #
#  Group A fixtures: a real EVP_Uni constitutive model + Gruneisen EOS.        #
# --------------------------------------------------------------------------- #
_K_BULK = 80.0e9
_MU_SHEAR = 30.0e9
_E = 9.0 * _K_BULK * _MU_SHEAR / (3.0 * _K_BULK + _MU_SHEAR)
_NU = (3.0 * _K_BULK - 2.0 * _MU_SHEAR) / (2.0 * (3.0 * _K_BULK + _MU_SHEAR))

_STEEL_EOS_PARAMS = {
    "rho0": 7800.0,
    "C0": 4570.0,
    "S1": 1.49,
    "S2": 0.0,
    "S3": 0.0,
    "Gamma0": 1.67,
    "a": 0.0,
    "PSH": 0.0,
}


def _build_evp(*, sigma0, K=0.0, n=1.0, with_eos=True):
    """Build a real ``EVP_Uni.constitutive_model`` (elastic + PowerLawSimp),
    optionally with a Gruneisen EOS attached, for the Group A oracle tests."""
    from ticonstit.EOS.EOS_functions import EOS_functions
    from ticonstit.EVP_Uni import constitutive_model as EVPUniModel
    from ticonstit.Stress_models import SM_factory
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
    from ticonstit.Stress_models.PlasticityModels import PowerLawSimp
    from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic

    material = {
        "id": 0,
        "type": "PowerLawSimp",
        "Elastic": {"E": _E, "nu": _NU, "rho": 7800.0},
        "Plastic": {"sigma0": sigma0, "K": K, "n": n},
        "Thermal": {"specific_heat": 477.0, "QT_factor": 0.9},
    }
    eos = EOS_functions(_STEEL_EOS_PARAMS, "Gruneisen", float_ti=ti.f64) if with_eos else None
    stress_model = SM_factory.StressModel(
        material,
        ElasticIsotropic,
        ThermalIsotropic,
        PowerLawSimp,
        PF_model=None,
        EOS=eos,
        ti_type=ti.f64,
    )
    return EVPUniModel(stress_model, is_eng=2, ti_type=ti.f64)


def _cpp_eos_pair(evp, D, stress_n, peeq_n, dt, *, T=300.0, Jn=1.0, int_energy=0.0):
    """Run ``Closest_Point_Projection`` (no EOS) and ``CPP_EOS`` (EOS-composed)
    on the SAME real EVP_Uni model + inputs; both are always-available public
    methods regardless of ``evp.has_eos`` (the dispatch flag only selects
    which one ``Stress_Update`` would route to).
    Returns ``(intact_stress, eos_stress, mu_np1, int_energy_np1)`` as numpy.
    """
    intact = ti.Vector.field(6, ti.f64, shape=())
    composed = ti.Vector.field(6, ti.f64, shape=())
    scratch = ti.field(ti.f64, shape=2)

    @ti.kernel
    def run(
        d0: ti.f64,
        d1: ti.f64,
        d2: ti.f64,
        d3: ti.f64,
        d4: ti.f64,
        d5: ti.f64,
        s0: ti.f64,
        s1: ti.f64,
        s2: ti.f64,
        s3: ti.f64,
        s4: ti.f64,
        s5: ti.f64,
        peeq: ti.f64,
        dt_: ti.f64,
        Jn_: ti.f64,
        e0: ti.f64,
        T_: ti.f64,
    ):
        Dv = ti.Vector([d0, d1, d2, d3, d4, d5])
        s0v = ti.Vector([s0, s1, s2, s3, s4, s5])
        sig_intact, _p, _e, _t, _v, _psi = evp.Closest_Point_Projection(
            Dv, s0v, peeq, T_, dt_, 0.0, 0.0
        )
        (
            sig_eos,
            _p2,
            _e2,
            _t2,
            _v2,
            _psi2,
            _p_eos,
            Jnp1,
            int_energy_np1,
            _stored,
            _dissipated,
        ) = evp.CPP_EOS(Dv, s0v, peeq, T_, dt_, Jn_, e0, 0.0, 0.0, 0.0, 0.0)
        intact[None] = sig_intact
        composed[None] = sig_eos
        scratch[0] = 1.0 / Jnp1 - 1.0
        scratch[1] = int_energy_np1

    run(*D, *stress_n, peeq_n, dt, Jn, int_energy, T)
    return (
        intact[None].to_numpy(),
        composed[None].to_numpy(),
        float(scratch[0]),
        float(scratch[1]),
    )


def _cpp_intact_only(evp, D, stress_n, peeq_n, dt, *, T=300.0):
    """Run only ``Closest_Point_Projection`` (no EOS) -- for a model whose
    ``StressModel.EOS`` is ``None``, where ``CPP_EOS`` would dereference a
    null EOS reference. Returns the intact stress as numpy."""
    intact = ti.Vector.field(6, ti.f64, shape=())

    @ti.kernel
    def run(
        d0: ti.f64,
        d1: ti.f64,
        d2: ti.f64,
        d3: ti.f64,
        d4: ti.f64,
        d5: ti.f64,
        s0: ti.f64,
        s1: ti.f64,
        s2: ti.f64,
        s3: ti.f64,
        s4: ti.f64,
        s5: ti.f64,
        peeq: ti.f64,
        dt_: ti.f64,
        T_: ti.f64,
    ):
        Dv = ti.Vector([d0, d1, d2, d3, d4, d5])
        s0v = ti.Vector([s0, s1, s2, s3, s4, s5])
        sig_intact, _p, _e, _t, _v, _psi = evp.Closest_Point_Projection(
            Dv, s0v, peeq, T_, dt_, 0.0, 0.0
        )
        intact[None] = sig_intact

    run(*D, *stress_n, peeq_n, dt, T)
    return intact[None].to_numpy()


def _hydro(stress: np.ndarray) -> float:
    return float(np.mean(stress[:3]))


def _deviatoric(stress: np.ndarray) -> np.ndarray:
    out = stress.copy()
    out[:3] -= _hydro(stress)
    return out


def _eos_pressure(mu_np1, int_energy_np1):
    from ticonstit.EOS.EOS_functions import EOS_functions

    eos = EOS_functions(_STEEL_EOS_PARAMS, "Gruneisen", float_ti=ti.f64)
    p_eos_field = ti.field(ti.f64, shape=())

    @ti.kernel
    def _p(mu: ti.f64, e: ti.f64):
        p_eos_field[None] = eos.get_pressure(mu, e)

    _p(mu_np1, int_energy_np1)
    return eos, float(p_eos_field[None])


def _compose_via_brick(stress_intact: np.ndarray, p_eos: float) -> np.ndarray:
    out_field = ti.Vector.field(6, ti.f64, shape=())

    @ti.kernel
    def run(
        s0: ti.f64,
        s1: ti.f64,
        s2: ti.f64,
        s3: ti.f64,
        s4: ti.f64,
        s5: ti.f64,
        p: ti.f64,
    ):
        sig = ti.Vector([s0, s1, s2, s3, s4, s5])
        out_field[None] = compose_stress_voigt(sig, p)

    run(*stress_intact, p_eos)
    return out_field[None].to_numpy()


def _compose_via_coupling(
    coupling: EOSCoupling, stress_intact: np.ndarray, mu_np1: float, e_np1: float
) -> np.ndarray:
    out_field = ti.Vector.field(6, ti.f64, shape=())

    @ti.kernel
    def run(
        s0: ti.f64,
        s1: ti.f64,
        s2: ti.f64,
        s3: ti.f64,
        s4: ti.f64,
        s5: ti.f64,
        mu: ti.f64,
        e: ti.f64,
    ):
        sig = ti.Vector([s0, s1, s2, s3, s4, s5])
        out_field[None] = coupling.compose_stress(sig, mu, e)

    run(*stress_intact, mu_np1, e_np1)
    return out_field[None].to_numpy()


# --------------------------------------------------------------------------- #
#  Group A -- ticonstit-level (isotropic J2 oracle) tests.                    #
#  Required tests 1, 2, 3, 4, 6.                                              #
# --------------------------------------------------------------------------- #
def test_hydrostatic_compression_pressure_owned_exclusively_by_eos():
    """Hydrostatic compression."""
    evp = _build_evp(sigma0=1.0e15)  # effectively pure-elastic (no yield)
    # 5% volumetric compression: Jnp1 = 1/1.05 -> mu_np1 = 0.05.
    trD_dt = np.log(1.0 / 1.05)
    D = np.array([trD_dt / 3.0] * 3 + [0.0, 0.0, 0.0])
    stress_n = np.zeros(6)
    intact, eos_stress, mu_np1, e_np1 = _cpp_eos_pair(evp, D, stress_n, peeq_n=0.0, dt=1.0)
    assert mu_np1 == pytest.approx(0.05, rel=1e-10)

    # No deviatoric strain and no yielding: the intact (linear-elastic)
    # response is PURELY hydrostatic.
    np.testing.assert_allclose(_deviatoric(intact), np.zeros(6), atol=1e-6)

    # EOS composition must ALSO stay purely hydrostatic (no deviatoric
    # leakage), and its hydrostatic value must come EXCLUSIVELY from the
    # EOS -- not from the linear-elastic bulk response.
    np.testing.assert_allclose(_deviatoric(eos_stress), np.zeros(6), atol=1e-6)
    _eos, p_eos = _eos_pressure(mu_np1, e_np1)
    assert p_eos > 0.0  # compression -> positive EOS pressure
    assert _hydro(eos_stress) == pytest.approx(-p_eos, rel=1e-10, abs=1e-6)
    # The linear-elastic hydrostatic response (K * volumetric strain,
    # K=80 GPa) and the EOS pressure (rho0*C0^2 ~ 162.8 GPa reference
    # slope) are materially DIFFERENT -- a composition that silently fell
    # back to linear elasticity instead of the EOS would be caught here.
    assert _hydro(intact) != pytest.approx(-p_eos, rel=1e-3)

    # The extracted brick reproduces the oracle bitwise from the intact
    # stress alone.
    composed_by_brick = _compose_via_brick(intact, p_eos)
    np.testing.assert_allclose(composed_by_brick, eos_stress, rtol=1e-10, atol=1e-10)


def test_pure_shear_zero_pressure_deviatoric_only():
    """Pure shear (no volumetric strain -> p_eos == 0)."""
    evp = _build_evp(sigma0=1.0e15)  # elastic
    D = np.array([0.0, 0.0, 0.0, 4.0e-4, -2.0e-4, 3.0e-4])
    stress_n = np.zeros(6)
    intact, eos_stress, mu_np1, e_np1 = _cpp_eos_pair(evp, D, stress_n, peeq_n=0.0, dt=1.0)
    assert mu_np1 == pytest.approx(0.0, abs=1e-12)
    assert e_np1 == pytest.approx(0.0, abs=1e-12)
    # No volumetric strain, no yielding -> the intact hydrostatic part is
    # already exactly zero, so EOS-mediated pressure is zero too and the
    # composed result equals the intact result exactly.
    np.testing.assert_allclose(_hydro(intact), 0.0, atol=1e-10)
    np.testing.assert_allclose(eos_stress, intact, rtol=1e-10, atol=1e-10)


def test_mixed_pressure_and_deviatoric_loading_with_yielding():
    """Mixed pressure + deviatoric loading (active yield)."""
    evp = _build_evp(sigma0=50.0e6, K=200.0e6, n=0.2)
    D = np.array([-0.02, -0.02, -0.02, 0.30, -0.15, 0.10])
    stress_n = np.array([10.0e6, -5.0e6, 2.0e6, 1.0e6, -0.5e6, 1.5e6])
    intact, eos_stress, mu_np1, e_np1 = _cpp_eos_pair(
        evp, D, stress_n, peeq_n=0.01, dt=1.0e-3, int_energy=5.0e5
    )
    assert mu_np1 != pytest.approx(0.0, abs=1e-9)  # genuinely mixed
    _eos, p_eos = _eos_pressure(mu_np1, e_np1)

    # Deviatoric ownership: anisotropic/J2 plasticity, unaffected by EOS.
    np.testing.assert_allclose(_deviatoric(eos_stress), _deviatoric(intact), rtol=1e-10, atol=1e-6)
    # Hydrostatic ownership: EOS exclusively.
    assert _hydro(eos_stress) == pytest.approx(-p_eos, rel=1e-10, abs=1e-6)
    assert _hydro(intact) != pytest.approx(-p_eos, rel=1e-2)


def test_j2_reduction_matches_cpp_eos_oracle_bitwise():
    """J2 reduction -- the extracted brick reproduces EVP_Uni's own CPP_EOS composition to machine precision."""
    evp = _build_evp(sigma0=80.0e6, K=100.0e6, n=0.3)
    D = np.array([0.01, -0.004, -0.006, 0.20, -0.10, 0.05])
    stress_n = np.array([5.0e6, -2.0e6, 1.0e6, 0.5e6, 0.0, 0.2e6])
    intact, eos_stress, mu_np1, e_np1 = _cpp_eos_pair(
        evp, D, stress_n, peeq_n=0.0, dt=5.0e-4, int_energy=1.0e4
    )
    eos, p_eos = _eos_pressure(mu_np1, e_np1)
    composed_by_brick = _compose_via_brick(intact, p_eos)
    np.testing.assert_allclose(composed_by_brick, eos_stress, rtol=1e-10, atol=1e-10)

    # Also exercise the full EOSCoupling adapter end-to-end.
    coupling = EOSCoupling(eos=eos, has_eos=True)
    composed = _compose_via_coupling(coupling, intact, mu_np1, e_np1)
    np.testing.assert_allclose(composed, eos_stress, rtol=1e-10, atol=1e-10)


def test_eos_disabled_parity():
    """EOS-disabled parity -- ``has_eos=False`` is an exact identity pass-through, matching the existing non-EOS path."""
    evp_no_eos = _build_evp(sigma0=80.0e6, K=100.0e6, n=0.3, with_eos=False)
    assert evp_no_eos.StressModel.EOS is None
    coupling = EOSCoupling.from_constitutive(evp_no_eos)
    assert coupling.has_eos is False

    stress_field = ti.Vector.field(6, ti.f64, shape=())
    cep_field = ti.Matrix.field(6, 6, ti.f64, shape=())

    @ti.kernel
    def _identity_check(
        s0: ti.f64,
        s1: ti.f64,
        s2: ti.f64,
        s3: ti.f64,
        s4: ti.f64,
        s5: ti.f64,
    ):
        sig = ti.Vector([s0, s1, s2, s3, s4, s5])
        stress_field[None] = coupling.compose_stress(sig, 0.05, 1.0e5)
        C = ti.Matrix.identity(ti.f64, 6) * 7.0
        v = ti.Vector([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        cep_field[None] = coupling.compose_tangent(C, 3.0, v, 0.05, 1.0e5)

    probe = np.array([12.0e6, -3.0e6, 1.0e6, 2.0e6, -1.0e6, 0.5e6])
    _identity_check(*probe)
    np.testing.assert_array_equal(stress_field[None].to_numpy(), probe)
    np.testing.assert_array_equal(cep_field[None].to_numpy(), np.eye(6) * 7.0)

    # Cross-check against the real (EOS-absent) constitutive model: its
    # existing Closest_Point_Projection path is untouched by the new brick.
    D = np.array([0.01, -0.004, -0.006, 0.20, -0.10, 0.05])
    stress_n = np.array([5.0e6, -2.0e6, 1.0e6, 0.5e6, 0.0, 0.2e6])
    intact = _cpp_intact_only(evp_no_eos, D, stress_n, peeq_n=0.0, dt=5.0e-4)
    composed = _compose_via_coupling(coupling, intact, 0.05, 1.0e5)
    np.testing.assert_array_equal(composed, intact)


# --------------------------------------------------------------------------- #
#  Group B -- anisotropic-brick level (Yld2004 / Hill48) composition tests.   #
#  Required test 5 (Yld pressure-shift invariance) + Hill48 generality.       #
# --------------------------------------------------------------------------- #
def _isotropic_raw_matrix(K, mu):
    lam = K - 2.0 * mu / 3.0
    C = np.zeros((6, 6), dtype=float)
    C[:3, :3] = lam
    C[range(3), range(3)] += 2.0 * mu
    C[3:, 3:] = np.eye(3) * 2.0 * mu
    return C


class _AnisoElastic:
    def __init__(self, K=_K_BULK, mu=_MU_SHEAR):
        self.C = _isotropic_raw_matrix(K, mu)
        self.K = K
        self.mu = mu

    def raw_voigt_matrix(self):
        return self.C.copy()


class _AnisoHardening:
    def __init__(self, sigma0=200.0e6, modulus=500.0e6):
        self.sigma0 = float(sigma0)
        self.modulus = float(modulus)

    @ti.func
    def eval_components(self, peeq, edot, temperature, yield_scale):
        R = yield_scale * (self.sigma0 + self.modulus * peeq)
        return R, 1.0, 1.0, yield_scale * self.modulus, 0.0, 0.0

    @ti.func
    def static_yield(self, peeq, temperature, yield_scale):
        return (
            yield_scale * (self.sigma0 + self.modulus * peeq),
            yield_scale * self.modulus,
        )

    @ti.func
    def get_dR(self, peeq, yield_scale=1.0):
        return yield_scale * self.modulus

    @ti.func
    def get_dH(self, edot):
        return 0.0

    @ti.func
    def get_dQ(self, temperature):
        return 0.0


class _AnisoStressModel:
    def __init__(self, elastic, hardening):
        self.elastic = elastic
        self.plastic = hardening


def _run_aniso_update_with_tangent(block, sigma_n, deps, *, peeq_n=0.0, dt=1.0):
    dtype = block.float_ti
    sigma_f = ti.Vector.field(6, dtype, shape=())
    deps_f = ti.Vector.field(6, dtype, shape=())
    stress_f = ti.Vector.field(6, dtype, shape=())
    tangent_f = ti.Matrix.field(6, 6, dtype, shape=())
    out_f = ti.field(dtype, shape=8)
    sigma_f[None] = sigma_n
    deps_f[None] = deps

    @ti.kernel
    def run(peeq: dtype, dt_: dtype):
        (
            stress,
            peeq_out,
            edot,
            q,
            _j2_vm,
            dlam,
            work,
            iterations,
            substeps,
            converged,
            tangent,
        ) = block.update_with_tangent(
            sigma_f[None], deps_f[None], peeq, dt_, 300.0, 1.0, block.criterion_params[None]
        )
        stress_f[None] = stress
        tangent_f[None] = tangent
        out_f[0] = peeq_out
        out_f[1] = edot
        out_f[2] = q
        out_f[3] = dlam
        out_f[4] = ti.cast(iterations, dtype)
        out_f[5] = ti.cast(substeps, dtype)
        out_f[6] = 1.0 if converged else 0.0
        out_f[7] = work

    run(peeq_n, dt)
    return (
        stress_f[None].to_numpy(),
        tangent_f[None].to_numpy(),
        out_f.to_numpy(),
    )


def _eos_bulk_tangent_numpy(eos, mu_np1, e_np1, v=None):
    if v is None:
        v = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    Ceos_field = ti.Matrix.field(6, 6, ti.f64, shape=())
    Kt_field = ti.field(ti.f64, shape=())
    v_ti = ti.Vector(v.tolist())

    @ti.kernel
    def run(mu: ti.f64, e: ti.f64):
        Ceos, Kt = eos_bulk_tangent(eos, mu, e, v_ti)
        Ceos_field[None] = Ceos
        Kt_field[None] = Kt

    run(mu_np1, e_np1)
    return Ceos_field[None].to_numpy(), float(Kt_field[None])


def _compose_tangent_via_brick(cep_intact, K_el, v, eos, mu_np1, e_np1):
    out_field = ti.Matrix.field(6, 6, ti.f64, shape=())
    cep_field = ti.Matrix.field(6, 6, ti.f64, shape=())
    cep_field[None] = cep_intact
    v_ti = ti.Vector(v.tolist())

    @ti.kernel
    def run(K: ti.f64, mu: ti.f64, e: ti.f64):
        Ceos, _Kt = eos_bulk_tangent(eos, mu, e, v_ti)
        out_field[None] = compose_tangent_voigt(cep_field[None], K, v_ti, Ceos)

    run(K_el, mu_np1, e_np1)
    return out_field[None].to_numpy()


def _compose_tangent_via_coupling(coupling, cep_intact, K_el, v, mu_np1, e_np1):
    """Drive the FULL ``EOSCoupling.compose_tangent`` adapter method (the
    actual composition path under test), not the bare module-level helper."""
    out_field = ti.Matrix.field(6, 6, ti.f64, shape=())
    cep_field = ti.Matrix.field(6, 6, ti.f64, shape=())
    cep_field[None] = cep_intact
    v_ti = ti.Vector(v.tolist())

    @ti.kernel
    def run(K: ti.f64, mu: ti.f64, e: ti.f64):
        out_field[None] = coupling.compose_tangent(cep_field[None], K, v_ti, mu, e)

    run(K_el, mu_np1, e_np1)
    return out_field[None].to_numpy()


def _fixed_energy_stress_differences(coupling, stress_intact, ln_j, energy, steps):
    """Central differences of the composed mean stress under a volumetric perturbation."""
    result = ti.field(ti.f64, shape=len(steps))
    intact = ti.Vector(stress_intact.tolist())

    @ti.func
    def hydrostatic_at(log_volume, fixed_energy):
        mu = ti.exp(-log_volume) - 1.0
        stress = coupling.compose_stress(intact, mu, fixed_energy)
        return (stress[0] + stress[1] + stress[2]) / 3.0

    @ti.kernel
    def evaluate(index: ti.i32, log_volume: ti.f64, fixed_energy: ti.f64, step: ti.f64):
        plus = hydrostatic_at(log_volume + step, fixed_energy)
        minus = hydrostatic_at(log_volume - step, fixed_energy)
        result[index] = (plus - minus) / (2 * step)

    for index, step in enumerate(steps):
        evaluate(index, ln_j, energy, step)
    return result.to_numpy()


def test_yld_pressure_shift_invariance_of_composition():
    """Composing an anisotropic Yld-driven return with EOS gives the IDENTICAL result regardless of the hydrostatic stress the intact return started from -- the criterion never sees pressure."""
    from ticonstit.criteria import Yld2004Criterion, Yld2004Params

    criterion = Yld2004Criterion(Yld2004Params(2.0, (1.0,) * 18), ti.f64)
    block = AssociativeAnisotropicPlasticityBlock(
        _AnisoStressModel(_AnisoElastic(), _AnisoHardening()), criterion
    )
    deps = np.array([0.20, -0.10, -0.05, 0.31, -0.23, 0.17]) * 1.0e-3
    sigma_lo = np.array([10.0e6, -3.0e6, 1.0e6, 2.0e6, -1.0e6, 4.0e6])
    shift = 37.5e6  # arbitrary hydrostatic shift c * I
    sigma_hi = sigma_lo + np.array([shift, shift, shift, 0.0, 0.0, 0.0])

    stress_lo, cep_lo, out_lo = _run_aniso_update_with_tangent(block, sigma_lo, deps, peeq_n=0.02)
    stress_hi, cep_hi, out_hi = _run_aniso_update_with_tangent(block, sigma_hi, deps, peeq_n=0.02)
    assert out_lo[6] == 1.0 and out_hi[6] == 1.0  # both converged

    # The intact anisotropic return: peeq/edot/q/dlam are IDENTICAL, and the
    # tangent is IDENTICAL (the criterion's normal and Hessian are orthogonal
    # to I); only the hydrostatic part of the stress differs, by exactly the
    # applied shift (elastic passthrough).
    np.testing.assert_allclose(out_lo[:6], out_hi[:6], rtol=1e-10, atol=1e-8)
    np.testing.assert_allclose(cep_lo, cep_hi, rtol=1e-9, atol=1.0)
    np.testing.assert_allclose(_deviatoric(stress_hi), _deviatoric(stress_lo), rtol=1e-9, atol=1e-3)
    assert _hydro(stress_hi) - _hydro(stress_lo) == pytest.approx(shift, rel=1e-9, abs=1e-3)

    # Compose BOTH with the SAME EOS state: the final composed stress is
    # IDENTICAL for both, independent of the intact hydrostatic input.
    eos, _p_ref = _eos_pressure(0.03, 2.0e5)
    coupling = EOSCoupling(eos=eos, has_eos=True)
    mu_np1, e_np1 = 0.03, 2.0e5
    composed_lo = _compose_via_coupling(coupling, stress_lo, mu_np1, e_np1)
    composed_hi = _compose_via_coupling(coupling, stress_hi, mu_np1, e_np1)
    np.testing.assert_allclose(composed_lo, composed_hi, rtol=1e-9, atol=1e-3)

    # Sanity: the criterion itself is structurally pressure-insensitive
    # (q(sigma) == q(sigma + c*I)) -- this is WHY the composition must
    # discard the intact hydrostatic part rather than feed it forward.
    q_field = ti.field(ti.f64, shape=2)
    row = make_criterion_param_field(criterion, ti.f64)

    @ti.kernel
    def _q(
        s0: ti.f64,
        s1: ti.f64,
        s2: ti.f64,
        s3: ti.f64,
        s4: ti.f64,
        s5: ti.f64,
        c: ti.f64,
    ):
        sig = ti.Vector([s0, s1, s2, s3, s4, s5])
        q_field[0] = criterion.value(sig, 0.0, row[None])
        shifted = sig + ti.Vector([c, c, c, 0.0, 0.0, 0.0])
        q_field[1] = criterion.value(shifted, 0.0, row[None])

    _q(*sigma_lo, shift)
    assert float(q_field[0]) == pytest.approx(float(q_field[1]), rel=1e-10)


def test_hill48_anisotropic_composition_split_matches_eos_ownership():
    """Same split, a second (non-Yld) anisotropic criterion: Hill48."""
    from ticonstit.criteria import Hill48Criterion

    coeffs = (0.7, 0.45, 0.6, 1.4, 1.2, 1.6)
    elastic = _AnisoElastic()
    block = AssociativeAnisotropicPlasticityBlock(
        _AnisoStressModel(elastic, _AnisoHardening()), Hill48Criterion(coeffs)
    )
    sigma_n = np.array([15.0e6, -8.0e6, 3.0e6, 4.0e6, -2.0e6, 1.0e6])
    deps = np.array([0.25, -0.12, -0.06, 0.28, -0.19, 0.11]) * 1.0e-3
    stress_intact, cep_intact, out = _run_aniso_update_with_tangent(
        block, sigma_n, deps, peeq_n=0.03
    )
    assert out[6] == 1.0

    mu_np1, e_np1 = -0.02, 1.0e5  # tension (expansion)
    eos, p_eos = _eos_pressure(mu_np1, e_np1)
    assert p_eos < 0.0  # expansion -> negative (tensile) EOS pressure

    composed = _compose_via_brick(stress_intact, p_eos)
    np.testing.assert_allclose(
        _deviatoric(composed), _deviatoric(stress_intact), rtol=1e-10, atol=1e-6
    )
    assert _hydro(composed) == pytest.approx(-p_eos, rel=1e-10, abs=1e-6)

    # Tangent composition: the intact bulk block (K_el * v(x)v) is replaced
    # by the EOS bulk block; the deviatoric block is untouched.
    v = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    K_el = elastic.K
    cep_dev_intact = cep_intact - K_el * np.outer(v, v)
    Ceos, _Kt = _eos_bulk_tangent_numpy(eos, mu_np1, e_np1)
    composed_tangent = _compose_tangent_via_brick(cep_intact, K_el, v, eos, mu_np1, e_np1)
    np.testing.assert_allclose(composed_tangent, cep_dev_intact + Ceos, rtol=1e-6, atol=1e-2)


@pytest.mark.parametrize("ln_j", [-0.04, 0.03], ids=["compression", "tension"])
@pytest.mark.parametrize("energy", [0.0, 2.0e8], ids=["cold", "fixed_energy"])
def test_tangent_composition_detects_wrong_bulk_replacement_against_independent_oracle(
    ln_j, energy
):
    """The bulk block differentiates the composed stress with respect to log volume."""
    from ticonstit.criteria import Hill48Criterion
    from ticonstit.EOS.EOS_functions import EOS_functions

    coeffs = (0.7, 0.45, 0.6, 1.4, 1.2, 1.6)
    elastic = _AnisoElastic()
    block = AssociativeAnisotropicPlasticityBlock(
        _AnisoStressModel(elastic, _AnisoHardening()), Hill48Criterion(coeffs)
    )
    sigma_n = np.array([15.0e6, -8.0e6, 3.0e6, 4.0e6, -2.0e6, 1.0e6])
    deps = np.array([0.25, -0.12, -0.06, 0.28, -0.19, 0.11]) * 1.0e-3
    stress_intact, cep_intact, out = _run_aniso_update_with_tangent(
        block, sigma_n, deps, peeq_n=0.03
    )
    assert out[6] == 1.0  # converged

    K_el = elastic.K
    v = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    mu = math.expm1(-ln_j)
    eos = EOS_functions({**_STEEL_EOS_PARAMS, "a": 0.3}, "Gruneisen", float_ti=ti.f64)
    coupling = EOSCoupling(eos=eos, has_eos=True)
    actual = _compose_tangent_via_coupling(coupling, cep_intact, K_el, v, mu, energy)
    bulk_stress_derivative = _hydro(actual @ (v / 3))
    differences = _fixed_energy_stress_differences(
        coupling, stress_intact, ln_j, energy, steps=(1e-2, 1e-3, 1e-4)
    )
    assert bulk_stress_derivative == pytest.approx(differences[-1], rel=2e-7)
    errors = np.abs(differences - bulk_stress_derivative)
    assert errors[1] < 0.03 * errors[0]
    assert errors[2] < 0.08 * errors[1]

    Ceos_oracle = differences[-1] * np.outer(v, v)
    cep_dev_intact = cep_intact - K_el * np.outer(v, v)
    correct = cep_dev_intact + Ceos_oracle
    np.testing.assert_allclose(actual, correct, rtol=1e-6, atol=1e2)

    # Deliberately wrong (a): forget to subtract the intact elastic bulk
    # block before adding the EOS bulk block -- a real mistake a careless
    # composition could make (leaking the intact hydrostatic stiffness
    # instead of replacing it).
    wrong_forgot_bulk = cep_intact + Ceos_oracle
    assert not np.allclose(wrong_forgot_bulk, correct, rtol=1e-6, atol=1e-6)

    # Deliberately wrong (b): sign-flip the EOS bulk block.
    wrong_sign = cep_dev_intact - Ceos_oracle
    assert not np.allclose(wrong_sign, correct, rtol=1e-6, atol=1e-6)


# --------------------------------------------------------------------------- #
#  Group C -- deliberately-wrong composition is detectable.                   #
# --------------------------------------------------------------------------- #
def test_leaking_intact_hydrostatic_part_is_detected():
    """A wrong composition that does NOT discard the intact hydrostatic part before applying the EOS pressure diverges from the correct composition whenever the intact hydrostatic part is nonzero."""
    evp = _build_evp(sigma0=1.0e15)
    trD_dt = np.log(1.0 / 1.05)
    D = np.array([trD_dt / 3.0] * 3 + [0.0, 0.0, 0.0])
    stress_n = np.array([1.0e6, 1.0e6, 1.0e6, 0.0, 0.0, 0.0])
    intact, eos_stress, mu_np1, e_np1 = _cpp_eos_pair(evp, D, stress_n, peeq_n=0.0, dt=1.0)
    assert _hydro(intact) != pytest.approx(0.0, abs=1e-3)
    _eos, p_eos = _eos_pressure(mu_np1, e_np1)

    correct = _compose_via_brick(intact, p_eos)
    # Deliberately wrong: subtract p_eos WITHOUT first removing the intact
    # hydrostatic part (a "leaked" composition).
    wrong_leak = intact.copy()
    wrong_leak[:3] -= p_eos
    assert not np.allclose(wrong_leak, correct, rtol=1e-6, atol=1e-6)
    assert not np.allclose(wrong_leak, eos_stress, rtol=1e-6, atol=1e-6)

    # Deliberately wrong: flipped sign on the EOS pressure.
    wrong_sign = _compose_via_brick(intact, -p_eos)
    assert not np.allclose(wrong_sign, correct, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(correct, eos_stress, rtol=1e-10, atol=1e-10)


# --------------------------------------------------------------------------- #
#  Group E -- FE_integrator_Disp_Plastic wiring smoke test.                   #
# --------------------------------------------------------------------------- #
class _FakeSim:
    """Minimal Sim stand-in: NELM=0 skips every Taichi field allocation in
    ``MechanicalIntegrator.__init__`` so this stays a pure constructor-level
    wiring check (no mesh/element machinery needed)."""

    def __init__(self, constit):
        self.dim = 3
        self.default_fp = ti.f64
        self.NELM = 0
        self.nverts = 8
        self.element = None
        self.Constit = constit


def test_eos_coupling_seam_wired_but_inert_by_default():
    from tifem.FE_integrators.FE_integrator_Disp_Plastic import MechanicalIntegrator

    evp_with_eos = _build_evp(sigma0=80.0e6, K=100.0e6, n=0.3, with_eos=True)
    integrator = MechanicalIntegrator(_FakeSim(evp_with_eos))

    # Byte-identity default: the seam exists but is not wired into any live
    # kernel.
    assert integrator._compose_eos is False
    assert integrator._eos_coupling.has_eos is True

    # The delegator methods reproduce the brick's own composition exactly
    # (proving the delegation wiring, not re-deriving the physics).
    direct = EOSCoupling.from_constitutive(evp_with_eos)
    stress_a = ti.Vector.field(6, ti.f64, shape=())
    stress_b = ti.Vector.field(6, ti.f64, shape=())
    cep_a = ti.Matrix.field(6, 6, ti.f64, shape=())
    cep_b = ti.Matrix.field(6, 6, ti.f64, shape=())

    @ti.kernel
    def _compare(
        s0: ti.f64,
        s1: ti.f64,
        s2: ti.f64,
        s3: ti.f64,
        s4: ti.f64,
        s5: ti.f64,
        mu: ti.f64,
        e: ti.f64,
    ):
        sig = ti.Vector([s0, s1, s2, s3, s4, s5])
        stress_a[None] = integrator._compose_eos_stress(sig, mu, e)
        stress_b[None] = direct.compose_stress(sig, mu, e)
        # Keep the intact tangent and elastic bulk block on the EOS stiffness scale.
        C = ti.Matrix.identity(ti.f64, 6) * 5.0e11
        v = ti.Vector([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        cep_a[None] = integrator._compose_eos_tangent(C, 2.0e11, v, mu, e)
        cep_b[None] = direct.compose_tangent(C, 2.0e11, v, mu, e)

    mu_probe, fd_eps = 0.03, 1.0e-8  # fd_eps: EOSCoupling.compose_tangent's default
    _compare(1.0e6, -2.0e6, 3.0e5, 1.0e5, -5.0e4, 2.0e4, mu_probe, 1.0e5)
    stress_b_np = stress_b[None].to_numpy()
    np.testing.assert_allclose(stress_a[None].to_numpy(), stress_b_np, rtol=1e-12)
    # Inlined evaluations can round pressure differently. Central differencing
    # amplifies pressure roundoff by (1 + mu) / h. See lesson L499.
    p_eos = abs(float(np.mean(stress_b_np[:3])))
    fd_budget = 3.0 * np.finfo(np.float64).eps * p_eos * (1.0 + mu_probe) / fd_eps
    np.testing.assert_allclose(
        cep_a[None].to_numpy(), cep_b[None].to_numpy(), rtol=0.0, atol=fd_budget
    )


def test_set_constitutive_group_rebuilds_eos_coupling_per_group():
    from tifem.FE_integrators.FE_integrator_Disp_Plastic import MechanicalIntegrator

    evp_with_eos = _build_evp(sigma0=80.0e6, with_eos=True)
    evp_no_eos = _build_evp(sigma0=80.0e6, with_eos=False)
    integrator = MechanicalIntegrator(_FakeSim(evp_with_eos))
    assert integrator._eos_coupling.has_eos is True

    integrator.set_constitutive_group(evp_no_eos, element_ids=np.array([0]))
    assert integrator._eos_coupling.has_eos is False


def test_disp_plastic_constructs_without_constit_attr():
    """The ``self._constit`` / ``EOSCoupling.from_constitutive`` derefs use a defensive ``getattr(Sim, "Constit", None)`` (as the PF/VPF integrators do)."""
    from tifem.FE_integrators.FE_integrator_Disp_Plastic import MechanicalIntegrator

    class _SimNoConstit:
        def __init__(self):
            self.dim = 3
            self.default_fp = ti.f64
            self.NELM = 0  # skip every field allocation
            self.nverts = 8
            self.element = None
            # deliberately NO .Constit attribute

    integ = MechanicalIntegrator(_SimNoConstit())
    assert integ._constit is None
    assert integ._eos_coupling.has_eos is False  # EOSCoupling.from_constitutive(None) no-op

    # When Constit IS present the ungrouped path binds it exactly as before.
    evp = _build_evp(sigma0=80.0e6, with_eos=True)
    integ2 = MechanicalIntegrator(_FakeSim(evp))
    assert integ2._constit is evp
    assert integ2._eos_coupling.has_eos is True
