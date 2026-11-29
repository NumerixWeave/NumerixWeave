"""Phase-field decomposition adapters: drive energies, history clamping, the
effective-stress shims, and the tensor-``K_eff`` volumetric drive."""

import gc

import numpy as np
import pytest
import taichi as ti

from ticonstit.utils.elastic_tensor import (
    bulk_modulus_from_tensor4,
    bulk_modulus_from_voigt_pattern2,
    isotropic_C4_from_KG,
    tensor4_to_voigt_pattern1,
    tensor4_to_voigt_pattern2,
    voigt_pattern1_to_tensor4,
)


@pytest.fixture(scope="module")
def taichi_env():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)

    from ticonstit.PFF.decomposition_adapter import ASB, COUPLED, SPALL, SPECTRAL
    from ticonstit.PFF.SEdecomposition import StrainEnergyDecomposition

    yield {
        "StrainEnergyDecomposition": StrainEnergyDecomposition,
        "ASB": ASB,
        "SPALL": SPALL,
        "COUPLED": COUPLED,
        "SPECTRAL": SPECTRAL,
    }
    gc.collect()
    ti.reset()


@pytest.fixture
def se_decomp(taichi_env):
    return taichi_env["StrainEnergyDecomposition"](Use_Is=True, ti_type=ti.f64)


@pytest.fixture
def asb_adapter(taichi_env, se_decomp):
    return taichi_env["ASB"](se_decomp)


@pytest.fixture
def spall_adapter(taichi_env, se_decomp):
    return taichi_env["SPALL"](se_decomp)


# ---------------------------------------------------------------------------
# psi_drive against the decomposition it forwards to
# ---------------------------------------------------------------------------


def test_asb_psi_drive_is_the_deviatoric_energy(taichi_env, asb_adapter, se_decomp, steel_probes):
    """ASB on ``sigma = 2 mu eps`` returns the strain-form ``psi_dev`` oracle."""
    K_val, mu_val = steel_probes["K"], steel_probes["mu"]
    eps_np = steel_probes["strain_voigt"]

    eps_field = ti.Vector.field(6, dtype=ti.f64, shape=())
    sigma_field = ti.Vector.field(6, dtype=ti.f64, shape=())
    eps_field[None] = ti.Vector(eps_np.tolist())
    sigma_field[None] = ti.Vector((2.0 * mu_val * eps_np).tolist())

    @ti.kernel
    def reference(mu: ti.f64) -> ti.f64:
        return se_decomp.deviatoric_energy(mu, eps_field[None])

    @ti.kernel
    def shim(K: ti.f64, mu: ti.f64) -> ti.f64:
        return asb_adapter.psi_drive(K, mu, sigma_field[None], 1.0, 0.0)

    ref = reference(mu_val)
    assert ref > 0.0
    assert np.isclose(shim(K_val, mu_val), ref, rtol=1e-10)


def test_spall_psi_drive_is_the_tensile_volumetric_energy(
    taichi_env, spall_adapter, se_decomp, steel_probes
):
    """SPALL returns ``1/2 K <tr eps>_+^2`` with the ``(K, eps)`` argument order."""
    K_val, mu_val = steel_probes["K"], steel_probes["mu"]
    strain_voigt = steel_probes["strain_voigt"]
    eps_field = ti.Vector.field(6, dtype=ti.f64, shape=())
    eps_field[None] = ti.Vector(strain_voigt.tolist())

    @ti.kernel
    def reference(K: ti.f64) -> ti.f64:
        return se_decomp.volumetric_energy_tensile(K, eps_field[None])

    @ti.kernel
    def shim(K: ti.f64, mu: ti.f64) -> ti.f64:
        return spall_adapter.psi_drive(K, mu, eps_field[None], 1.0, 0.0)

    ref = reference(K_val)
    eps_v = max(float(strain_voigt[:3].sum()), 0.0)
    assert ref > 0.0
    assert np.isclose(ref, 0.5 * K_val * eps_v * eps_v, rtol=1e-10)
    assert np.isclose(shim(K_val, mu_val), ref, rtol=1e-10)


@pytest.mark.parametrize(("mode", "twin"), [("dev", "ASB"), ("vol+", "SPALL")])
def test_coupled_psi_drive_dispatches_to_its_twin(taichi_env, se_decomp, steel_probes, mode, twin):
    coupled = taichi_env["COUPLED"](se_decomp, drive_mode=mode)
    reference = taichi_env[twin](se_decomp)
    K_val, mu_val = steel_probes["K"], steel_probes["mu"]
    source = steel_probes["stress_voigt"] if mode == "dev" else steel_probes["strain_voigt"]
    value = ti.Vector.field(6, dtype=ti.f64, shape=())
    value[None] = ti.Vector(source.tolist())

    @ti.kernel
    def both(K: ti.f64, mu: ti.f64) -> ti.types.vector(2, ti.f64):
        return ti.Vector(
            [
                coupled.psi_drive(K, mu, value[None], 1.0, 0.0),
                reference.psi_drive(K, mu, value[None], 1.0, 0.0),
            ]
        )

    got, want = both(K_val, mu_val)
    assert np.isclose(got, want, rtol=1e-10)


@pytest.mark.parametrize("adapter_name", ["ASB", "SPALL", "COUPLED-dev", "COUPLED-vol+"])
def test_instant_drive_is_the_unclamped_history_max(
    taichi_env, se_decomp, steel_probes, adapter_name
):
    """``psi_drive = max(psi_drive_instant, history)`` for every adapter."""
    if adapter_name.startswith("COUPLED"):
        mode = adapter_name.split("-", 1)[1]
        adapter = taichi_env["COUPLED"](se_decomp, drive_mode=mode)
    else:
        mode = "dev" if adapter_name == "ASB" else "vol+"
        adapter = taichi_env[adapter_name](se_decomp)
    K, mu = steel_probes["K"], steel_probes["mu"]
    value = ti.Vector.field(6, dtype=ti.f64, shape=())
    source = steel_probes["stress_voigt"] if mode == "dev" else steel_probes["strain_voigt"]
    value[None] = ti.Vector(source.tolist())

    @ti.kernel
    def instant() -> ti.f64:
        return adapter.psi_drive_instant(K, mu, value[None], 1.0)

    @ti.kernel
    def drive(history: ti.f64) -> ti.f64:
        return adapter.psi_drive(K, mu, value[None], 1.0, history)

    raw = instant()
    assert raw > 0.0
    assert np.isclose(drive(0.5 * raw), raw, rtol=1e-10)
    assert np.isclose(drive(1.5 * raw), 1.5 * raw, rtol=1e-10)


def test_spectral_adapter_scales_by_j_and_applies_history(taichi_env, se_decomp):
    adapter = taichi_env["SPECTRAL"](se_decomp)
    K, mu = 120.0e9, 45.0e9
    strain = ti.Vector.field(6, dtype=ti.f64, shape=())
    strain[None] = ti.Vector([7.0e-4, -2.0e-4, 1.0e-4, 3.0e-4, -1.0e-4, 2.0e-4], dt=ti.f64)

    @ti.kernel
    def evaluate(J: ti.f64, history: ti.f64) -> ti.types.vector(3, ti.f64):
        return ti.Vector(
            [
                se_decomp.spectral_psi_plus(K, mu, strain[None]),
                adapter.psi_drive_instant(K, mu, strain[None], J),
                adapter.psi_drive(K, mu, strain[None], J, history),
            ],
            dt=ti.f64,
        )

    J = 0.97
    psi_plus = evaluate(J, 0.0)[0]
    expected = J * psi_plus
    low = evaluate(J, 0.25 * expected)
    high = evaluate(J, 1.25 * expected)
    assert np.isclose(low[1], expected, rtol=2.0e-11)
    assert np.isclose(low[2], expected, rtol=2.0e-11)
    assert np.isclose(high[1], expected, rtol=2.0e-11)
    assert np.isclose(high[2], 1.25 * expected, rtol=2.0e-11)


# ---------------------------------------------------------------------------
# Effective-drive shims: recover the undegraded drive from g * sigma_eff
# ---------------------------------------------------------------------------

# Cauchy stress (Voigt, Pa) with a hydrostatic part, so the recovery is
# exercised on a stress whose deviator is not the whole tensor.
SIGMA_EFF = (120.0, -40.0, -80.0, 55.0, -12.0, 7.5)
MU_EFF = 80.0e3
# g = kappa + (1-kappa) omega spans intact -> fully broken at shipped kappa values.
G_VALUES = (1.0, 0.5, 1.0e-2, 1.0e-4, 1.0e-6, 1.0e-8)


@pytest.fixture(scope="module")
def effective_probe(taichi_env):
    decomp = taichi_env["StrainEnergyDecomposition"](Use_Is=True, ti_type=ti.f64)
    asb = taichi_env["ASB"](decomp)
    coupled_dev = taichi_env["COUPLED"](decomp, drive_mode="dev")
    coupled_vol = taichi_env["COUPLED"](decomp, drive_mode="vol+")
    out = ti.field(ti.f64, shape=8)

    @ti.kernel
    def probe(g: ti.f64, history: ti.f64):
        sig_eff = ti.Vector(list(SIGMA_EFF))
        sig_deg = g * sig_eff
        out[0] = asb.psi_drive_instant(1.0, MU_EFF, sig_eff, 1.0)
        out[1] = asb.psi_drive_instant(1.0, MU_EFF, sig_deg, 1.0)
        out[2] = asb.psi_drive_instant_effective(1.0, MU_EFF, sig_deg, 1.0, g)
        out[3] = asb.psi_drive_effective(1.0, MU_EFF, sig_deg, 1.0, g, history)
        out[4] = coupled_dev.psi_drive_instant_effective(1.0, MU_EFF, sig_deg, 1.0, g)
        out[5] = coupled_dev.psi_drive_instant(1.0, MU_EFF, sig_eff, 1.0)
        eps = ti.Vector([1.0e-3, -2.0e-4, 3.0e-4, 1.0e-4, 0.0, 0.0])
        out[6] = coupled_vol.psi_drive_instant_effective(1.0, MU_EFF, eps, 1.0, g)
        out[7] = coupled_vol.psi_drive_instant(1.0, MU_EFF, eps, 1.0)

    return probe, out


def test_effective_drive_recovers_the_undegraded_energy(effective_probe):
    probe, out = effective_probe
    for g in G_VALUES:
        probe(g, 0.0)
        truth, fixed = out[0], out[2]
        assert truth > 0.0
        assert abs(fixed - truth) / truth < 1e-14, f"g={g:g}"
    probe(1.0, 0.0)
    assert out[2] == out[0]
    assert out[4] == out[5]


def test_plain_entry_point_on_a_degraded_stress_is_wrong_by_g_squared(effective_probe):
    probe, out = effective_probe
    for g in G_VALUES:
        probe(g, 0.0)
        assert abs(out[1] / out[0] - g * g) / (g * g) < 1e-12, f"g={g:g}"


def test_effective_drive_applies_the_history_max(effective_probe):
    probe, out = effective_probe
    probe(1.0e-4, 0.0)
    assert out[3] == out[2]
    probe(1.0e-4, 1.0e9)
    assert out[3] == 1.0e9


def test_coupled_dev_mirrors_asb_and_vol_plus_ignores_g(effective_probe):
    probe, out = effective_probe
    for g in G_VALUES:
        probe(g, 0.0)
        assert abs(out[4] - out[5]) / out[5] < 1e-14, f"dev g={g:g}"
        # 'vol+' reads a strain, which carries no degradation.
        assert out[6] == out[7], f"vol+ g={g:g}"


# ---------------------------------------------------------------------------
# Volumetric drive at K_eff = (1/9) I : C : I of a stiffness tensor
# ---------------------------------------------------------------------------


@pytest.fixture
def volumetric_drive(spall_adapter):
    """``(K, eps6) -> psi_vol+`` through the real SPALL ``@ti.func``."""
    eps_field = ti.Vector.field(6, dtype=ti.f64, shape=())

    @ti.kernel
    def _kernel(K: ti.f64, mu: ti.f64) -> ti.f64:
        return spall_adapter.psi_drive_instant(K, mu, eps_field[None], 1.0)

    def _drive(K, eps6, mu=0.0):
        eps_field[None] = ti.Vector([float(v) for v in eps6])
        return float(_kernel(float(K), float(mu)))

    return _drive


def test_isotropic_c_reproduces_the_pure_phase_drive(volumetric_drive, steel_probes):
    K_val, mu_val = steel_probes["K"], steel_probes["mu"]
    C4 = isotropic_C4_from_KG(K_val, mu_val)
    K_eff = bulk_modulus_from_tensor4(C4)
    eps6 = [2.0e-3, 1.0e-3, 5.0e-4, 3.0e-3, -2.0e-3, 1.5e-3]

    pure = volumetric_drive(K_val, eps6, mu_val)
    assert pure > 0.0
    assert np.isclose(volumetric_drive(K_eff, eps6, mu_val), pure, rtol=1e-12)
    assert bulk_modulus_from_voigt_pattern2(tensor4_to_voigt_pattern2(C4)) == pytest.approx(
        K_eff, rel=1e-12
    )


def test_volumetric_drive_is_quadratic_in_the_trace_and_ignores_shear(volumetric_drive):
    K_eff = bulk_modulus_from_tensor4(isotropic_C4_from_KG(150.0, 60.0))
    for e in (1.0e-4, 2.0e-3):
        want = 0.5 * K_eff * (3.0 * e) ** 2
        assert volumetric_drive(K_eff, [e, e, e, 0.0, 0.0, 0.0]) == pytest.approx(want, rel=1e-12)
        assert volumetric_drive(K_eff, [e, e, e, 9.0 * e, -7.0 * e, 4.0 * e]) == pytest.approx(
            want, rel=1e-12
        )


@pytest.mark.parametrize(
    "eps6",
    [
        [1.0e-3, -1.0e-3, 0.0, 0.0, 0.0, 0.0],
        [-1.0e-3, -1.0e-3, -1.0e-3, 0.0, 0.0, 0.0],
        [2.0e-3, -3.0e-3, -2.0e-3, 4.0e-3, 0.0, 0.0],
    ],
    ids=["traceless", "hydrostatic_compression", "net_compressive"],
)
def test_volumetric_drive_vanishes_when_the_trace_is_non_positive(volumetric_drive, eps6):
    K_eff = bulk_modulus_from_tensor4(isotropic_C4_from_KG(150.0, 60.0))
    assert volumetric_drive(K_eff, eps6) == 0.0


def test_anisotropic_c_enters_only_through_its_volumetric_response(volumetric_drive):
    C6 = np.diag([12.0, 9.0, 7.0, 3.0, 2.5, 2.0])
    C6[0, 1] = C6[1, 0] = 4.0
    C6[0, 2] = C6[2, 0] = 3.0
    C6[1, 2] = C6[2, 1] = 2.0
    C4 = voigt_pattern1_to_tensor4(C6)
    stiffer = tensor4_to_voigt_pattern1(C4)
    stiffer[3:, 3:] *= 100.0

    eps6 = [1.0e-3, 8.0e-4, 6.0e-4, 2.0e-3, 0.0, 0.0]
    base = volumetric_drive(bulk_modulus_from_tensor4(C4), eps6)
    assert base > 0.0
    assert volumetric_drive(
        bulk_modulus_from_tensor4(voigt_pattern1_to_tensor4(stiffer)), eps6
    ) == pytest.approx(base, rel=1e-12)
