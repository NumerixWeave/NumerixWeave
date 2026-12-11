"""``StrainEnergyDecomposition`` energies, stresses and spectral split, and the
NumPy host twins of the classical Amor drive, against closed-form oracles."""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers.energy_oracles import strain_energy

from ticonstit.PFF.SEdecomposition import (
    amor_crack_driving_energy_host,
    deviatoric_energy_host,
    volumetric_energy_compressive_host,
    volumetric_energy_tensile_host,
)
from ticonstit.utils.elastic_tensor import (
    bulk_modulus_from_tensor4,
    isotropic_C4,
    isotropic_C4_from_KG,
    orthotropic_C4_from_engineering_constants,
    shear_modulus_from_tensor4,
)

K_ISO = 120.0e9
MU_ISO = 45.0e9
F64_RTOL = 1.0e-10

#: Voigt order ``(xx, yy, zz, xy, xz, yz)`` with TENSORIAL shear slots; both
#: Macaulay branches plus shear-only states a volumetric drive is blind to.
STRAINS = (
    ("tension", (1.2e-3, 3.0e-4, -2.0e-4, 0.0, 0.0, 0.0)),
    ("compression", (-1.1e-3, -4.0e-4, -6.0e-4, 0.0, 0.0, 0.0)),
    ("pure_shear", (0.0, 0.0, 0.0, 7.0e-4, -3.0e-4, 5.0e-4)),
    ("mixed", (9.0e-4, -2.0e-4, 4.0e-4, -6.0e-4, 3.0e-4, 1.5e-4)),
    ("zero", (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
)


@pytest.fixture(scope="module")
def taichi_env():
    gc.collect()
    ti.init(default_fp=ti.f64, arch=ti.cpu)

    from ticonstit.PFF.SEdecomposition import StrainEnergyDecomposition

    yield {"StrainEnergyDecomposition": StrainEnergyDecomposition}
    gc.collect()
    ti.reset()


@pytest.fixture
def se_decomp(taichi_env):
    return taichi_env["StrainEnergyDecomposition"](Use_Is=True, ti_type=ti.f64)


@pytest.fixture
def steel_params():
    E = 200e9
    nu = 0.3
    return {"E": E, "nu": nu, "K": E / (3 * (1 - 2 * nu)), "mu": E / (2 * (1 + nu))}


def _voigt6_to_tensor(eps6):
    e = np.asarray(eps6, dtype=np.float64)
    return np.array([[e[0], e[3], e[4]], [e[3], e[1], e[5]], [e[4], e[5], e[2]]])


def _numpy_spectral_psi_plus(K_value, mu, strain_voigt):
    """Independent eigvalsh oracle for the Miehe tensile energy density."""
    eps = _voigt6_to_tensor(strain_voigt)
    principal_positive = np.maximum(np.linalg.eigvalsh(eps), 0.0)
    trace_positive = max(float(np.trace(eps)), 0.0)
    lam = K_value - 2.0 * mu / 3.0
    return float(0.5 * lam * trace_positive**2 + mu * principal_positive.dot(principal_positive))


# ---------------------------------------------------------------------------
# Brackets and strain split
# ---------------------------------------------------------------------------


def test_macaulay_brackets_split_a_scalar(taichi_env, se_decomp):
    @ti.kernel
    def brackets(x: ti.f64) -> ti.types.vector(2, ti.f64):
        return ti.Vector([se_decomp.macaulay_positive(x), se_decomp.macaulay_negative(x)])

    for x in [-5.0, -1.0, 0.0, 1.0, 5.0]:
        pos, neg = brackets(x)
        assert pos == max(x, 0.0)
        assert neg == min(x, 0.0)
        assert pos + neg == x


def test_volumetric_strain_is_the_trace(taichi_env, se_decomp):
    @ti.kernel
    def volumetric(e0: ti.f64, e1: ti.f64, e2: ti.f64, g: ti.f64) -> ti.f64:
        return se_decomp.volumetric_strain(ti.Vector([e0, e1, e2, g, 0.0, 0.0], ti.f64))

    assert volumetric(0.01, 0.02, 0.03, 0.0) == pytest.approx(0.06, abs=1e-12)
    assert abs(volumetric(0.01, -0.01, 0.0, 0.005)) < 1e-12


def test_deviatoric_strain_is_traceless_and_keeps_the_shears(taichi_env, se_decomp):
    @ti.kernel
    def deviator(e0: ti.f64, e1: ti.f64, e2: ti.f64) -> ti.types.vector(6, ti.f64):
        strain = ti.Vector([e0, e1, e2, 0.001, 0.002, 0.003], ti.f64)
        return se_decomp.deviatoric_strain(strain)

    dev = deviator(0.01, 0.02, 0.03)
    assert abs(dev[0] + dev[1] + dev[2]) < 1e-12
    np.testing.assert_allclose(dev[3:], [0.001, 0.002, 0.003], atol=1e-12)

    hydro = deviator(0.01, 0.01, 0.01)
    np.testing.assert_allclose(hydro[:3], 0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# Energies
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_volumetric_energies_follow_the_macaulay_branch(taichi_env, se_decomp, steel_params, sign):
    @ti.kernel
    def energies(K: ti.f64, s: ti.f64) -> ti.types.vector(2, ti.f64):
        strain = ti.Vector([0.01 * s, 0.01 * s, 0.01 * s, 0.0, 0.0, 0.0], ti.f64)
        return ti.Vector(
            [
                se_decomp.volumetric_energy_tensile(K, strain),
                se_decomp.volumetric_energy_compressive(K, strain),
            ]
        )

    K = steel_params["K"]
    tensile, compressive = energies(K, sign)
    expected = 0.5 * K * 0.03**2
    active, inactive = (tensile, compressive) if sign > 0 else (compressive, tensile)
    assert active == pytest.approx(expected, rel=1e-10)
    assert inactive == 0.0


def test_deviatoric_energy_is_mu_dev_dev_and_non_negative(taichi_env, se_decomp, steel_params):
    mu = steel_params["mu"]

    @ti.kernel
    def shear_energy(mu: ti.f64) -> ti.f64:
        return se_decomp.deviatoric_energy(mu, ti.Vector([0.0, 0.0, 0.0, 0.01, 0.0, 0.0], ti.f64))

    # Tensorial shear slot: dev:dev counts eps_xy twice.
    assert shear_energy(mu) == pytest.approx(mu * 2 * 0.01**2, rel=1e-10)

    energies = ti.field(ti.f64, shape=10)

    @ti.kernel
    def sweep(mu: ti.f64):
        for i in range(10):
            e11 = 0.01 * (i - 5)
            e22 = 0.01 * (i - 3)
            strain = ti.Vector([e11, e22, -e11 - e22, 0.005, 0.003, 0.002])
            energies[i] = se_decomp.deviatoric_energy(mu, strain)

    sweep(mu)
    assert np.all(energies.to_numpy() >= -1e-10)


@pytest.mark.parametrize(
    "case",
    ["pure_shear", "hydrostatic", "biaxial_deviatoric", "random_full_tensor"],
)
def test_deviatoric_energy_from_stress_matches_the_strain_form(
    taichi_env, se_decomp, steel_probes, case
):
    """For ``sigma = 2 mu eps`` the stress- and strain-form deviatoric energies agree."""
    mu_val = steel_probes["mu"]
    if case == "pure_shear":
        strains = [np.array([0.0, 0.0, 0.0, 100e6 / (2 * 30e9), 0.0, 0.0])]
    elif case == "hydrostatic":
        strains = [np.array([1e-3, 1e-3, 1e-3, 0.0, 0.0, 0.0])]
    elif case == "biaxial_deviatoric":
        strains = [np.array([2e-3, -2e-3, 0.0, 0.0, 0.0, 0.0])]
    else:
        strains = [np.random.default_rng(20260426 + d).standard_normal(6) * 1e-3 for d in range(5)]

    eps_field = ti.Vector.field(6, dtype=ti.f64, shape=())
    sigma_field = ti.Vector.field(6, dtype=ti.f64, shape=())

    @ti.kernel
    def both_forms(mu: ti.f64) -> ti.types.vector(2, ti.f64):
        return ti.Vector(
            [
                se_decomp.deviatoric_energy(mu, eps_field[None]),
                se_decomp.deviatoric_energy_from_stress(mu, sigma_field[None]),
            ]
        )

    for eps in strains:
        eps_field[None] = ti.Vector(eps.tolist())
        sigma_field[None] = ti.Vector((2.0 * mu_val * eps).tolist())
        e_strain, e_stress = both_forms(mu_val)
        if case == "hydrostatic":
            assert e_strain == pytest.approx(e_stress, abs=1e-12)
        else:
            assert np.isclose(e_strain, e_stress, rtol=1e-12)


def test_get_all_energy_components_partition_the_total(taichi_env, se_decomp, steel_params):
    @ti.kernel
    def energies(K: ti.f64, mu: ti.f64) -> ti.types.vector(4, ti.f64):
        strain = ti.Vector([0.01, 0.005, -0.005, 0.002, 0.001, 0.003], ti.f64)
        return ti.Vector(se_decomp.get_all_energy_components(mu, K, strain))

    vol_plus, vol_minus, dev, total = energies(steel_params["K"], steel_params["mu"])
    assert min(vol_plus, vol_minus, dev, total) >= 0.0
    assert vol_plus + vol_minus + dev == pytest.approx(total, rel=1e-10)


@pytest.mark.parametrize("e11", [0.01, -0.01])
def test_all_energy_components_select_the_volumetric_branch_by_sign(taichi_env, se_decomp, e11):
    @ti.kernel
    def energies(e: ti.f64) -> ti.types.vector(3, ti.f64):
        strain = ti.Vector([e, -0.3 * e, -0.3 * e, 0.0, 0.0, 0.0])
        return ti.Vector(se_decomp.all_energy_components(175e9, 80e9, strain))

    vol_minus, vol_plus, dev = energies(e11)
    assert dev > 0
    if e11 > 0:
        assert vol_minus == 0.0 and vol_plus > 0
    else:
        assert vol_plus == 0.0 and vol_minus > 0


def test_crack_driving_energy_excludes_compressive_volume(taichi_env, se_decomp):
    @ti.kernel
    def drive(s: ti.f64) -> ti.types.vector(2, ti.f64):
        strain = ti.Vector([0.01 * s, 0.01 * s, 0.01 * s, 0.0, 0.0, 0.0])
        return ti.Vector(se_decomp.crack_driving_energy(175e9, 80e9, strain))

    vol_plus, dev = drive(-1.0)
    assert vol_plus == 0.0
    assert abs(dev) < 1e-10
    assert drive(1.0)[0] > 0


@pytest.mark.parametrize(
    ("strain", "nonzero"),
    [([0.01, 0.01, 0.01, 0.0, 0.0, 0.0], 0), ([0.0, 0.0, 0.0, 0.01, 0.0, 0.0], 2)],
    ids=["hydrostatic_tension", "pure_shear"],
)
def test_pure_states_load_a_single_component(taichi_env, se_decomp, steel_params, strain, nonzero):
    field = ti.Vector.field(6, dtype=ti.f64, shape=())
    field[None] = ti.Vector(strain)

    @ti.kernel
    def energies(K: ti.f64, mu: ti.f64) -> ti.types.vector(4, ti.f64):
        return ti.Vector(se_decomp.get_all_energy_components(mu, K, field[None]))

    result = energies(steel_params["K"], steel_params["mu"])
    assert result[nonzero] > 0
    for i in {0, 1, 2} - {nonzero}:
        assert abs(result[i]) < 1e-10


def test_energies_are_zero_at_zero_strain_and_finite_across_scales(
    taichi_env, se_decomp, steel_params
):
    @ti.kernel
    def energies(K: ti.f64, mu: ti.f64, s: ti.f64) -> ti.types.vector(4, ti.f64):
        strain = ti.Vector([s, s * 0.5, -s * 0.3, s * 0.1, 0.0, 0.0], ti.f64)
        return ti.Vector(se_decomp.get_all_energy_components(mu, K, strain))

    K, mu = steel_params["K"], steel_params["mu"]
    np.testing.assert_array_equal(energies(K, mu, 0.0).to_numpy(), 0.0)
    for scale in [1e-12, 1e-5, 0.01, 0.1]:
        assert np.isfinite(energies(K, mu, scale).to_numpy()).all()


# ---------------------------------------------------------------------------
# Stresses
# ---------------------------------------------------------------------------


def test_volumetric_and_deviatoric_stresses(taichi_env, se_decomp, steel_params):
    @ti.kernel
    def volumetric(K: ti.f64) -> ti.types.vector(6, ti.f64):
        return se_decomp.stress_volumetric_tensile(K, ti.Vector([0.01, 0.01, 0.01, 0.0, 0.0, 0.0]))

    @ti.kernel
    def deviatoric(mu: ti.f64) -> ti.types.vector(6, ti.f64):
        return se_decomp.stress_deviatoric(mu, ti.Vector([0.01, -0.005, -0.005, 0.0, 0.0, 0.0]))

    K = steel_params["K"]
    s_vol = volumetric(K).to_numpy()
    np.testing.assert_allclose(s_vol[:3], K * 0.03, atol=1.0)
    np.testing.assert_allclose(s_vol[3:], 0.0, atol=1e-10)
    assert abs(deviatoric(steel_params["mu"]).to_numpy()[:3].sum()) < 1.0


def test_stress_components_sum_to_the_total(taichi_env, se_decomp, steel_params):
    @ti.kernel
    def residual(K: ti.f64, mu: ti.f64) -> ti.types.vector(2, ti.f64):
        strain = ti.Vector([0.01, 0.005, -0.005, 0.002, 0.001, 0.003], ti.f64)
        vol_plus, vol_minus, dev, total = se_decomp.get_all_stress_components(mu, K, strain)
        return ti.Vector([(vol_plus + vol_minus + dev - total).norm(), total.norm()])

    mismatch, total_norm = residual(steel_params["K"], steel_params["mu"])
    assert total_norm > 0.0
    assert mismatch < 1e-6


# ---------------------------------------------------------------------------
# Spectral (Miehe) split
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "strain",
    [
        [0.01, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-0.01, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.01, -0.005, 0.003, 0.002, 0.001, 0.003],
    ],
    ids=["tension", "compression", "mixed"],
)
def test_spectral_energy_puts_tension_in_psi_plus(taichi_env, se_decomp, steel_params, strain):
    field = ti.Vector.field(6, dtype=ti.f64, shape=())
    field[None] = ti.Vector(strain)

    @ti.kernel
    def spectral(K: ti.f64, mu: ti.f64) -> ti.types.vector(2, ti.f64):
        return ti.Vector(se_decomp.spectral_decomposition_energy(mu, K, field[None]))

    psi_plus, psi_minus = spectral(steel_params["K"], steel_params["mu"])
    assert psi_plus >= 0.0 and psi_minus >= 0.0
    if strain[0] > 0:
        assert psi_plus > 0
    else:
        assert psi_minus > 0


def test_spectral_all_components_are_finite_and_non_negative(taichi_env, se_decomp, steel_params):
    @ti.kernel
    def components(K: ti.f64, mu: ti.f64) -> ti.types.vector(6, ti.f64):
        strain = ti.Vector([0.01, 0.005, -0.005, 0.0, 0.0, 0.0], ti.f64)
        return ti.Vector(se_decomp.spectral_decomposition_all_components(mu, K, strain))

    result = components(steel_params["K"], steel_params["mu"]).to_numpy()
    assert np.isfinite(result).all()
    assert (result >= -1e-20).all()


def test_spectral_history_keeps_the_maximum(taichi_env, se_decomp, steel_params):
    @ti.kernel
    def with_history(K: ti.f64, mu: ti.f64, scale: ti.f64, history: ti.f64) -> ti.types.vector(
        2, ti.f64
    ):
        strain = ti.Vector([scale * 0.01, 0.0, 0.0, 0.0, 0.0, 0.0], ti.f64)
        return ti.Vector(se_decomp.spectral_decomposition_with_history(mu, K, strain, history))

    K, mu = steel_params["K"], steel_params["mu"]
    psi_large = with_history(K, mu, 1.0, 0.0)[1]
    assert psi_large > 0
    assert with_history(K, mu, 1.0, psi_large)[1] == pytest.approx(psi_large, abs=1e-10)
    assert with_history(K, mu, 0.5, psi_large)[1] == pytest.approx(psi_large, abs=1e-10)


@pytest.mark.parametrize(
    "strain_voigt",
    [
        [1.0e-3, 0.0, 0.0, 0.0, 0.0, 0.0],
        [-1.0e-3, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 4.0e-4, 0.0, 0.0],
        [5.0e-4, 5.0e-4, 5.0e-4, 0.0, 0.0, 0.0],
        [2.0e-4, 2.0e-4, -1.0e-4, 0.0, 0.0, 0.0],
        [1.0e-14, -2.0e-14, 0.5e-14, 3.0e-15, -4.0e-15, 2.0e-15],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ],
    ids=[
        "uniaxial_tension",
        "uniaxial_compression",
        "pure_shear",
        "hydrostatic_tension",
        "repeated_eigenvalues",
        "near_zero",
        "exact_zero",
    ],
)
def test_spectral_psi_plus_matches_numpy_eigvalsh(taichi_env, se_decomp, strain_voigt):
    strain_np = np.asarray(strain_voigt, dtype=np.float64)
    strain = ti.Vector.field(6, dtype=ti.f64, shape=())
    strain[None] = ti.Vector(strain_np.tolist(), dt=ti.f64)

    @ti.kernel
    def evaluate(K_value: ti.f64, mu: ti.f64) -> ti.f64:
        return se_decomp.spectral_psi_plus(K_value, mu, strain[None])

    expected = _numpy_spectral_psi_plus(K_ISO, MU_ISO, strain_np)
    tolerance = max(1.0e-26, abs(expected) * 2.0e-11)
    assert np.isclose(evaluate(K_ISO, MU_ISO), expected, rtol=2.0e-11, atol=tolerance)


# ---------------------------------------------------------------------------
# Host twins of the classical Amor drive
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def device_twins(taichi_env):
    """``(K, mu, eps6) -> dict`` of the kernel-scope energies."""
    decomp = taichi_env["StrainEnergyDecomposition"](ti_type=ti.f64)
    eps_field = ti.Vector.field(6, dtype=ti.f64, shape=())
    out = ti.Vector.field(4, dtype=ti.f64, shape=())

    @ti.kernel
    def evaluate(K: ti.f64, mu: ti.f64):
        psi_plus_vol, psi_dev = decomp.crack_driving_energy(K, mu, eps_field[None])
        out[None] = ti.Vector(
            [
                decomp.volumetric_energy_tensile(K, eps_field[None]),
                decomp.volumetric_energy_compressive(K, eps_field[None]),
                decomp.deviatoric_energy(mu, eps_field[None]),
                psi_plus_vol + psi_dev,
            ],
            dt=ti.f64,
        )

    def response(K, mu, eps6):
        eps_field[None] = np.asarray(eps6, dtype=np.float64)
        evaluate(float(K), float(mu))
        vals = out[None].to_numpy()
        return dict(zip(("vol_plus", "vol_minus", "dev", "crack_driving"), map(float, vals)))

    return response


@pytest.mark.parametrize("name,eps6", STRAINS, ids=[s[0] for s in STRAINS])
def test_host_twins_match_the_device_law(device_twins, name, eps6):
    ref = device_twins(K_ISO, MU_ISO, eps6)
    eps = np.asarray(eps6, dtype=np.float64)
    assert volumetric_energy_tensile_host(K_ISO, eps) == pytest.approx(
        ref["vol_plus"], rel=F64_RTOL, abs=0.0
    )
    assert volumetric_energy_compressive_host(K_ISO, eps) == pytest.approx(
        ref["vol_minus"], rel=F64_RTOL, abs=0.0
    )
    assert deviatoric_energy_host(MU_ISO, eps) == pytest.approx(ref["dev"], rel=F64_RTOL, abs=0.0)
    assert amor_crack_driving_energy_host(K_ISO, MU_ISO, eps) == pytest.approx(
        ref["crack_driving"], rel=F64_RTOL, abs=0.0
    )


def test_host_twins_broadcast_over_leading_axes():
    batch = np.array([eps for _, eps in STRAINS[:4]] * 3, dtype=np.float64).reshape(3, 4, 6)
    got = amor_crack_driving_energy_host(K_ISO, MU_ISO, batch)
    assert got.shape == (3, 4)
    for i, eps in enumerate(batch.reshape(-1, 6)):
        assert got.reshape(-1)[i] == pytest.approx(
            amor_crack_driving_energy_host(K_ISO, MU_ISO, eps), rel=F64_RTOL, abs=0.0
        )


def test_amor_split_partitions_the_isotropic_elastic_energy():
    C4 = isotropic_C4_from_KG(K_ISO, MU_ISO)
    for _name, eps6 in STRAINS:
        eps = np.asarray(eps6, dtype=np.float64)
        total = 0.5 * strain_energy(C4, _voigt6_to_tensor(eps))
        split = amor_crack_driving_energy_host(
            K_ISO, MU_ISO, eps
        ) + volumetric_energy_compressive_host(K_ISO, eps)
        assert split == pytest.approx(total, rel=F64_RTOL, abs=1.0e-18)


def test_deviatoric_twin_reads_tensorial_not_engineering_shears():
    tensorial = np.array([0.0, 0.0, 0.0, 5.0e-4, 0.0, 0.0])
    engineering = np.array([0.0, 0.0, 0.0, 1.0e-3, 0.0, 0.0])
    assert deviatoric_energy_host(MU_ISO, tensorial) == pytest.approx(
        2.0 * MU_ISO * (5.0e-4**2), rel=F64_RTOL, abs=0.0
    )
    assert deviatoric_energy_host(MU_ISO, engineering) == pytest.approx(
        4.0 * deviatoric_energy_host(MU_ISO, tensorial), rel=F64_RTOL, abs=0.0
    )


def test_modulus_projections_are_exact_on_isotropy_and_basis_independent():
    """``(K, mu)`` projections recover isotropic moduli and ignore a rotation."""
    C_iso = isotropic_C4(K_ISO - 2.0 * MU_ISO / 3.0, MU_ISO)
    assert shear_modulus_from_tensor4(C_iso) == pytest.approx(MU_ISO, rel=F64_RTOL, abs=0.0)
    assert bulk_modulus_from_tensor4(C_iso) == pytest.approx(K_ISO, rel=F64_RTOL, abs=0.0)

    C4 = orthotropic_C4_from_engineering_constants(
        350.0e9, 210.0e9, 190.0e9, 0.21, 0.19, 0.24, 95.0e9, 88.0e9, 76.0e9
    )
    q, r = np.linalg.qr(np.random.default_rng(20260917).normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0.0:
        q[:, 0] = -q[:, 0]
    rotated = np.einsum("ia,jb,kc,ld,abcd->ijkl", q, q, q, q, C4)
    assert shear_modulus_from_tensor4(rotated) == pytest.approx(
        shear_modulus_from_tensor4(C4), rel=F64_RTOL, abs=0.0
    )
    assert bulk_modulus_from_tensor4(rotated) == pytest.approx(
        bulk_modulus_from_tensor4(C4), rel=F64_RTOL, abs=0.0
    )
