"""UniPF_Frac psi_drive -> phase_coeffs chain vs StrainEnergyDecomposition references.

ASB (deviatoric), SPALL (volumetric+) and COUPLED(dev) drivers, rtol=1e-10 in f64.
"""

import gc

import numpy as np
import pytest
import taichi as ti

from ticonstit.PFF import ASB, COUPLED, SPALL, StrainEnergyDecomposition, UniPF_Frac

_K = 80e9
_MU = 30e9
_STRESS_VOIGT = np.array([100e6, -50e6, 20e6, 10e6, -5e6, 15e6], dtype=np.float64)
_STRAIN_VOIGT = np.array([1e-3, 2e-3, 1.5e-3, 0.5e-3, -0.3e-3, 0.2e-3], dtype=np.float64)

# Hold sits well below both drives so max(psi, Hold) exercises the psi branch.
_PHI_GP = 0.3
_HOLD = 1.0e-10


def _pf_params() -> dict:
    return {
        "Gc": 2700.0,
        "ell": 0.01,
        "kappa": 1e-6,
        "xi": 1.0,
        "m": 2.0,
        "a1": 1.0,
        "a2": 0.0,
        "a3": 0.0,
        "eta_d": 0.0,
    }


@pytest.fixture(scope="module")
def taichi_env():
    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)
    yield
    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)


@pytest.fixture
def se_decomp(taichi_env):
    return StrainEnergyDecomposition(Use_Is=True, ti_type=ti.f64)


@pytest.fixture
def asb_pf(taichi_env, se_decomp):
    return UniPF_Frac(_pf_params(), ASB(se_decomp), drive_mode="dev", ti_type=ti.f64)


@pytest.fixture
def spall_pf(taichi_env, se_decomp):
    return UniPF_Frac(_pf_params(), SPALL(se_decomp), drive_mode="plus", ti_type=ti.f64)


@pytest.fixture
def coupled_dev_pf(taichi_env, se_decomp):
    return UniPF_Frac(
        _pf_params(),
        COUPLED(se_decomp, drive_mode="dev"),
        drive_mode="dev",
        ti_type=ti.f64,
    )


class TestPsiDriveParity:
    def test_asb_drive_matches_deviatoric_energy(self, taichi_env, asb_pf, se_decomp):
        sigma = ti.Vector.field(6, dtype=ti.f64, shape=())
        sigma[None] = ti.Vector(_STRESS_VOIGT.tolist())

        # Matched (eps, sigma = 2 mu eps) pair for the strain-form second oracle.
        eps_bij_np = _STRESS_VOIGT / (2.0 * _MU)
        sigma_bij_np = 2.0 * _MU * eps_bij_np  # = _STRESS_VOIGT (round-trip)
        eps_bij = ti.Vector.field(6, dtype=ti.f64, shape=())
        sigma_bij = ti.Vector.field(6, dtype=ti.f64, shape=())
        eps_bij[None] = ti.Vector(eps_bij_np.tolist())
        sigma_bij[None] = ti.Vector(sigma_bij_np.tolist())

        @ti.kernel
        def compute_ref(K: ti.f64, mu: ti.f64, phi: ti.f64, hold: ti.f64) -> ti.types.vector(
            3, ti.f64
        ):
            dv = se_decomp.deviatoric_energy_from_stress(mu, sigma[None])
            H_ref = ti.max(dv, hold)
            a0, k0, s0 = asb_pf.phase_coeffs(phi, H_ref)
            return ti.Vector([a0 + s0, k0, H_ref])

        @ti.kernel
        def compute_integrator(K: ti.f64, mu: ti.f64, phi: ti.f64, hold: ti.f64) -> ti.types.vector(
            3, ti.f64
        ):
            H_int = asb_pf.psi_drive(K, mu, sigma[None], 1.0, hold)
            a0, k0, s0 = asb_pf.phase_coeffs(phi, H_int)
            return ti.Vector([a0 + s0, k0, H_int])

        @ti.kernel
        def compute_second_oracle(mu: ti.f64) -> ti.types.vector(2, ti.f64):
            # Second oracle — strain-form sibling on σ = 2μ·ε.
            e_strain = se_decomp.deviatoric_energy(mu, eps_bij[None])
            e_stress = se_decomp.deviatoric_energy_from_stress(mu, sigma_bij[None])
            return ti.Vector([e_strain, e_stress])

        ref = compute_ref(_K, _MU, _PHI_GP, _HOLD).to_numpy()
        integ = compute_integrator(_K, _MU, _PHI_GP, _HOLD).to_numpy()

        assert ref[2] > _HOLD, (
            f"test oracle degenerate (H_ref={ref[2]}); pick non-vacuous stress/Hold"
        )
        assert np.isclose(integ[0], ref[0], rtol=1e-10), (
            f"ASB R1 drift: integrator={integ[0]}, ref={ref[0]}"
        )
        assert np.isclose(integ[1], ref[1], rtol=1e-10), (
            f"ASB R2 drift: integrator={integ[1]}, ref={ref[1]}"
        )
        assert np.isclose(integ[2], ref[2], rtol=1e-10), (
            f"ASB H drift: integrator={integ[2]}, ref={ref[2]}"
        )

        # Second-oracle bijection check, independent of the parity assertion
        # above: fails if the deviatoric-energy divisor regressed from /(4μ)
        # to /(4μ²).
        e_strain, e_stress = compute_second_oracle(_MU).to_numpy()
        assert np.isclose(e_strain, e_stress, rtol=1e-10), (
            f"SE formula bijection broken: deviatoric_energy(μ, ε) = {e_strain} "
            f"!= deviatoric_energy_from_stress(μ, 2μ·ε) = {e_stress}."
        )

    def test_spall_drive_matches_tensile_volumetric_energy(self, taichi_env, spall_pf, se_decomp):
        eps = ti.Vector.field(6, dtype=ti.f64, shape=())
        eps[None] = ti.Vector(_STRAIN_VOIGT.tolist())

        @ti.kernel
        def compute_ref(K: ti.f64, mu: ti.f64, phi: ti.f64, hold: ti.f64) -> ti.types.vector(
            3, ti.f64
        ):
            vp = se_decomp.volumetric_energy_tensile(K, eps[None])
            H_ref = ti.max(vp, hold)
            a0, k0, s0 = spall_pf.phase_coeffs(phi, H_ref)
            return ti.Vector([a0 + s0, k0, H_ref])

        @ti.kernel
        def compute_integrator(K: ti.f64, mu: ti.f64, phi: ti.f64, hold: ti.f64) -> ti.types.vector(
            3, ti.f64
        ):
            H_int = spall_pf.psi_drive(K, mu, eps[None], 1.0, hold)
            a0, k0, s0 = spall_pf.phase_coeffs(phi, H_int)
            return ti.Vector([a0 + s0, k0, H_int])

        ref = compute_ref(_K, _MU, _PHI_GP, _HOLD).to_numpy()
        integ = compute_integrator(_K, _MU, _PHI_GP, _HOLD).to_numpy()

        assert ref[2] > _HOLD, f"SPALL oracle degenerate (H_ref={ref[2]}); use tensile strain"
        assert np.isclose(integ[0], ref[0], rtol=1e-10), (
            f"SPALL R1 drift: integrator={integ[0]}, ref={ref[0]}"
        )
        assert np.isclose(integ[1], ref[1], rtol=1e-10), (
            f"SPALL R2 drift: integrator={integ[1]}, ref={ref[1]}"
        )
        assert np.isclose(integ[2], ref[2], rtol=1e-10), (
            f"SPALL H drift: integrator={integ[2]}, ref={ref[2]}"
        )

    def test_coupled_dev_drive_matches_asb(self, taichi_env, coupled_dev_pf, asb_pf, se_decomp):
        # COUPLED(drive_mode="dev") dispatches to the deviatoric (ASB) branch.
        sigma = ti.Vector.field(6, dtype=ti.f64, shape=())
        sigma[None] = ti.Vector(_STRESS_VOIGT.tolist())

        @ti.kernel
        def compute_asb(K: ti.f64, mu: ti.f64, phi: ti.f64, hold: ti.f64) -> ti.types.vector(
            2, ti.f64
        ):
            H_asb = asb_pf.psi_drive(K, mu, sigma[None], 1.0, hold)
            a0, k0, s0 = asb_pf.phase_coeffs(phi, H_asb)
            return ti.Vector([a0 + s0, k0])

        @ti.kernel
        def compute_coupled(K: ti.f64, mu: ti.f64, phi: ti.f64, hold: ti.f64) -> ti.types.vector(
            2, ti.f64
        ):
            H_cp = coupled_dev_pf.psi_drive(K, mu, sigma[None], 1.0, hold)
            a0, k0, s0 = coupled_dev_pf.phase_coeffs(phi, H_cp)
            return ti.Vector([a0 + s0, k0])

        asb_out = compute_asb(_K, _MU, _PHI_GP, _HOLD).to_numpy()
        cpl_out = compute_coupled(_K, _MU, _PHI_GP, _HOLD).to_numpy()

        assert np.isclose(cpl_out[0], asb_out[0], rtol=1e-10), (
            f"COUPLED(dev) R1 != ASB R1: {cpl_out[0]} vs {asb_out[0]}"
        )
        assert np.isclose(cpl_out[1], asb_out[1], rtol=1e-10), (
            f"COUPLED(dev) R2 != ASB R2: {cpl_out[1]} vs {asb_out[1]}"
        )
