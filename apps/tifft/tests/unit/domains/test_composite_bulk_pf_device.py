"""``DeviceBulkPFLinearOperator`` and the device incremental energies on a real SimData.

Spectral action, conservative bounds, mass-refresh diagnostics and the V0/V1
global value/gradient/HVP, all against the host ``CompositeBulkPFOperator``.
"""

import gc
import os

import numpy as np
import pytest
import taichi as ti

from ticonstit.PFF.normalize_pf_params import QUADRATIC_AT1_PROFILE
from ticonstit.PFF.UniPF_Frac import (
    K_MASS_FLOOR,
    ddomega_host,
    degradation_host,
    domega_host,
    omega_host,
)
from ticonstit.utils.elastic_tensor import isotropic_C4_from_KG
from ticonstit.VariationalBulkEnergy import DegradationParameters, VariationalConstituentEnergy
from tifft.domains import MaterialDomainManager
from tifft.domains.composite_bulk_pf import (
    CompositeBulkPFClosure,
    CompositeBulkPFOperator,
    resolve_constituent_bulk_pf_profile,
)
from tifft.domains.composite_bulk_pf_device import (
    DeviceBulkPFLinearOperator,
    standard_phase_symbol_sq_max,
)
from tifft.domains.composite_bulk_pf_drive import DeviceBulkPFClosure
from tifft.domains.composite_incremental_energy_device import (
    DeviceCompositeFractureEnergy,
    DevicePureV0Energy,
    DeviceV1Energy,
)
from tifft.Operators.GOps import GOps
from tifft.Sim_managers.config.schema import (
    BulkShearElasticParams,
    MaterialConfig,
    PFModelParams,
    PFParams,
)
from tifft.Sim_managers.factories.material_factory import MaterialFactory
from tifft.Sim_managers.wiring.energy_mechanical_projector import SymmetricCompatibleProjector
from tifft.SimManager.SimData import SimData

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

DIMS = (4, 3, 5)
SPACING = (0.20, 0.25, 0.31)


def _reset_taichi(dtype):
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=dtype, **_TI_CACHE, log_level=ti.WARN)


def _real_simdata(dtype, tag, phase_scheme="Standard"):
    phases = np.zeros(DIMS, dtype=np.int32)
    configs = [
        MaterialConfig(
            id=0,
            type="Elastic",
            Elastic=BulkShearElasticParams(K=10.0, G=4.0),
            PF_model=PFModelParams(
                pf_type="spall",
                params=PFParams(Gc=0.038, ell=0.065, **QUADRATIC_AT1_PROFILE),
            ),
        )
    ]
    manager = MaterialDomainManager(phases=phases, materials=configs)
    manager.build_domains()
    manager.build_pff_dof_map()
    manager.build_plastic_dof_map()
    gops = GOps(
        DIMS,
        nphases=1,
        dx=SPACING,
        freq="Standard",
        Lap_freq=phase_scheme,
        ndim=3,
        default_fp=dtype,
        nyquist="component",
    )
    sim_data = SimData(
        steps=1,
        dx=SPACING,
        ndim=3,
        dims=DIMS,
        Solver="Basic",
        domain_manager=manager,
        materials=MaterialFactory.create(configs, ti_type=dtype),
        GOps=gops,
        output_folder=f"/tmp/tifft_test_bulk_pf_device_{tag}",
        sim_name="bulk_pf_device",
        delete_files=True,
        default_fp=dtype,
        torch_device="cpu",
    )
    rng = np.random.default_rng(20260916)
    fractions = np.empty((*DIMS, 2), dtype=np.float64)
    fractions[..., 1] = 0.15 + 0.70 * rng.random(DIMS)
    fractions[..., 0] = 1.0 - fractions[..., 1]
    matrix = resolve_constituent_bulk_pf_profile(
        "matrix",
        0,
        {"Gc": 0.038, "ell": 0.065, "kappa": 1.0e-4},
        bulk_modulus=2.07e5,
    )
    yarn = resolve_constituent_bulk_pf_profile(
        "yarn",
        1,
        {"Gc": 0.20, "ell": 0.065, "kappa": 1.0e-4},
        bulk_modulus=1.07e5,
    )
    closure = CompositeBulkPFClosure((matrix, yarn), fractions)
    oracle = CompositeBulkPFOperator(sim_data, closure, np.prod(SPACING))
    return sim_data, oracle, closure


@pytest.mark.parametrize(
    ("dtype", "rtol", "atol"),
    [(ti.f64, 2.0e-11, 2.0e-11), (ti.f32, 7.0e-5, 7.0e-5)],
)
def test_real_simdata_action_matches_composite_numpy_oracle(dtype, rtol, atol):
    _reset_taichi(dtype)
    sim_data, oracle, closure = _real_simdata(dtype, str(dtype))
    rng = np.random.default_rng(101)
    mass = 0.35 + 0.40 * rng.random(DIMS)
    x = rng.normal(size=DIMS)
    device_op = DeviceBulkPFLinearOperator(sim_data, mass)
    x_dev = ti.field(dtype, shape=DIMS)
    y_dev = ti.field(dtype, shape=DIMS)
    x_dev.from_numpy(x.astype(np.float32 if dtype == ti.f32 else np.float64))

    device_op.apply_A(y_dev, x_dev)
    got = y_dev.to_numpy()
    want = mass * x + oracle.gradient_form_action(x)
    np.testing.assert_allclose(got, want, rtol=rtol, atol=atol)
    check = device_op.power_check(x_dev)
    assert check["rayleigh_le_L_safe"] is True
    assert check["rayleigh"] <= device_op.L_safe * (1.0 + device_op._bound_rtol)
    assert sim_data._pf_rho_D == pytest.approx(device_op.d_hat_sq_max, rel=rtol, abs=atol)

    # The same installed heterogeneous K_b must leave constants in the
    # gradient nullspace, independently of the mass term.
    constant_y = ti.field(dtype, shape=DIMS)
    x_dev.fill(0.73)
    device_op.apply_gradient(constant_y, x_dev)
    np.testing.assert_allclose(
        constant_y.to_numpy(),
        0.0,
        rtol=0.0,
        atol=2.0e-10 if dtype == ti.f64 else 4.0e-5,
    )

    assert device_op.diagnostics().k_b_max == pytest.approx(np.max(oracle.K_b))
    assert np.ptp(closure.gradient_coefficient()) > 0.0


def test_material_factory_host_and_device_consumers_share_quadratic_at1_tuple():
    """The real mechanics carrier and host diagnostics consume one tuple."""
    _reset_taichi(ti.f64)
    sim_data, _oracle, _closure = _real_simdata(ti.f64, "at1_consumers")
    pf = sim_data.materials[0].PF_Spall
    p = pf.Params
    assert (p.xi, p.m, p.a1, p.a2, p.a3, p.c_alpha) == pytest.approx(
        (1.0, 2.0, 2.0, -0.5, 0.0, 8.0 / 3.0), abs=0.0
    )

    @ti.kernel
    def device_values(d: ti.f64) -> ti.types.vector(4, ti.f64):
        return ti.Vector([pf.omega(d), pf.domega(d), pf.ddomega(d), pf.degradation(d)])

    for damage in (0.0, 0.2, 0.5, 0.8, 1.0):
        om, dom, ddom, g = device_values(damage)
        expected_omega = (1.0 - damage) ** 2
        assert om == pytest.approx(expected_omega, abs=1.0e-14)
        assert dom == pytest.approx(-2.0 * (1.0 - damage), abs=1.0e-14)
        assert ddom == pytest.approx(2.0, abs=1.0e-14)
        assert g == pytest.approx(p.kappa + (1.0 - p.kappa) * expected_omega, abs=1.0e-14)
        assert omega_host(damage, p.m, p.a1, p.a2, p.a3) == pytest.approx(om, abs=1.0e-14)
        assert domega_host(damage, p.m, p.a1, p.a2, p.a3) == pytest.approx(dom, abs=1.0e-14)
        assert ddomega_host(damage, p.m, p.a1, p.a2, p.a3) == pytest.approx(ddom, abs=1.0e-14)
        assert degradation_host(damage, p.kappa, p.m, p.a1, p.a2, p.a3) == pytest.approx(
            g, abs=1.0e-14
        )


def test_rayleigh_and_symmetry_diagnostics_are_scalar_only():
    _reset_taichi(ti.f64)
    sim_data, _oracle, _closure = _real_simdata(ti.f64, "diagnostics")
    rng = np.random.default_rng(91)
    mass = 0.35 + 0.40 * rng.random(DIMS)
    x = rng.normal(size=DIMS)
    v = rng.normal(size=DIMS)
    op = DeviceBulkPFLinearOperator(sim_data, mass)
    x_dev = ti.field(ti.f64, shape=DIMS)
    v_dev = ti.field(ti.f64, shape=DIMS)
    x_dev.from_numpy(x)
    v_dev.from_numpy(v)
    check = op.power_check(x_dev, v_dev)
    assert check["symmetry_error"] == pytest.approx(0.0, abs=2.0e-11)
    assert check["power"] is not None
    assert check["L_safe"] == op.L_safe


def test_standard_symbol_bound_matches_exact_pinned_lattice_maximum():
    dims = (4, 3, 5)
    spacing = (0.2, 0.25, 0.31)
    expected = sum(
        (2.0 * np.pi * (N // 2 - 1 if N % 2 == 0 else N // 2) / (N * h)) ** 2
        for N, h in zip(dims, spacing, strict=True)
    )
    assert standard_phase_symbol_sq_max(dims, spacing, nyquist="component") == pytest.approx(
        expected
    )
    assert standard_phase_symbol_sq_max(dims, spacing, nyquist="plane") == pytest.approx(expected)
    with pytest.raises(ValueError, match="component or plane"):
        standard_phase_symbol_sq_max(dims, spacing, nyquist="native")


def test_apply_does_not_reupload_coefficients_and_refresh_is_mass_only():
    _reset_taichi(ti.f64)
    sim_data, _oracle, _closure = _real_simdata(ti.f64, "transfer_guard")
    op = DeviceBulkPFLinearOperator(sim_data, np.ones(DIMS))
    x_dev = ti.field(ti.f64, shape=DIMS)
    y_dev = ti.field(ti.f64, shape=DIMS)
    x_dev.fill(0.23)
    uploads_before = op.coefficient_uploads
    op.apply(y_dev, x_dev)
    op.apply_A(y_dev, x_dev)
    assert op.coefficient_uploads == uploads_before
    with pytest.raises(TypeError, match="owned by SimData"):
        op.refresh(k_b=np.ones(DIMS))
    op.refresh(mass=2.0 * np.ones(DIMS))
    assert op.coefficient_uploads == uploads_before + 1


def test_each_mass_refresh_supplies_and_records_its_exact_conservative_bound():
    _reset_taichi(ti.f64)
    sim_data, _oracle, _closure = _real_simdata(ti.f64, "bound_refresh")
    mass_a = np.linspace(0.25, 1.75, num=np.prod(DIMS), dtype=np.float64).reshape(DIMS)
    op = DeviceBulkPFLinearOperator(sim_data, mass_a)

    for mass in (mass_a, 0.5 + 2.0 * mass_a):
        diag = op.refresh(mass=mass).as_dict()
        expected = float(np.max(mass)) + float(sim_data._pf_bulk_k_max) * op.d_hat_sq_max
        assert diag["mass_max"] == pytest.approx(float(np.max(mass)))
        assert diag["K_b_max"] == pytest.approx(float(sim_data._pf_bulk_k_max))
        assert diag["Dhat_h_sq_max"] == pytest.approx(op.d_hat_sq_max)
        assert diag["L_safe"] == pytest.approx(expected)
        assert diag["L_used"] == pytest.approx(expected)
        assert diag["safe"] is True


def test_operator_requires_installed_simdata_bulk_coefficient():
    _reset_taichi(ti.f64)
    sim_data, _oracle, _closure = _real_simdata(ti.f64, "installed_guard")
    sim_data.clear_pf_bulk_gradient_coefficient()
    with pytest.raises(RuntimeError, match="install K_b"):
        DeviceBulkPFLinearOperator(sim_data, np.ones(DIMS))


def test_operator_uses_live_nonstandard_phase_symbol_bound():
    _reset_taichi(ti.f64)
    sim_data, _oracle, _closure = _real_simdata(ti.f64, "phase_guard", phase_scheme="Central")
    op = DeviceBulkPFLinearOperator(sim_data, np.ones(DIMS))
    assert op.phase_scheme == "Central"
    assert op.d_hat_sq_max == pytest.approx(sim_data.prepare_pf_spectral_bound())
    assert op.L_safe == pytest.approx(
        1.0 + float(sim_data._pf_bulk_k_max) * sim_data.prepare_pf_spectral_bound()
    )


def test_incremental_fracture_device_parity_and_off_equilibrium_derivatives():
    """The real heterogeneous spectral pair acts on FP64 fields, with off-equilibrium derivatives."""
    _reset_taichi(ti.f64)
    sim_data, oracle, closure = _real_simdata(ti.f64, "incremental_energy")
    device_op = DeviceBulkPFLinearOperator(sim_data, np.ones(DIMS))
    fracture = DeviceCompositeFractureEnergy(closure, device_op, voxel_volume=oracle.voxel_volume)
    d = ti.field(ti.f64, shape=DIMS)
    v = ti.field(ti.f64, shape=DIMS)
    g = ti.field(ti.f64, shape=DIMS)
    hv = ti.field(ti.f64, shape=DIMS)
    rng = np.random.default_rng(20260923)
    damage = rng.uniform(0.15, 0.75, size=DIMS)
    direction = rng.normal(size=DIMS)
    d.from_numpy(damage)
    v.from_numpy(direction)

    assert fracture.value(d) == pytest.approx(oracle.fracture_energy(damage), rel=2e-11)
    fracture.gradient(g, d)
    np.testing.assert_allclose(
        g.to_numpy(), oracle.fracture_residual(damage), rtol=2e-11, atol=2e-11
    )
    fracture.hessian_action(hv, v)
    np.testing.assert_allclose(
        hv.to_numpy(), oracle.fracture_jacobian_action(damage, direction), rtol=2e-11, atol=2e-11
    )
    directional = oracle.dof_inner(g.to_numpy(), direction)
    for step in (1e-3, 1e-4, 1e-5, 1e-6):
        plus = ti.field(ti.f64, shape=DIMS)
        minus = ti.field(ti.f64, shape=DIMS)
        plus.from_numpy(damage + step * direction)
        minus.from_numpy(damage - step * direction)
        finite_difference = (fracture.value(plus) - fracture.value(minus)) / (2.0 * step)
        assert finite_difference == pytest.approx(directional, rel=2e-8, abs=2e-9)
    small = 1e-8 * direction
    v.from_numpy(small)
    assert fracture.energy_change(d, v) == pytest.approx(
        oracle.fracture_energy(damage + small) - oracle.fracture_energy(damage),
        rel=5e-7,
        abs=2e-13,
    )
    assert fracture.energy_change(d, v) == pytest.approx(
        oracle.dof_inner(g.to_numpy(), small) + 0.5 * oracle.dof_inner(small, hv.to_numpy() * 1e-8),
        rel=5e-9,
        abs=2e-13,
    )


def test_incremental_fracture_device_reuses_fields_and_has_no_mass_floor():
    _reset_taichi(ti.f64)
    sim_data, oracle, closure = _real_simdata(ti.f64, "incremental_lifetime")
    device_op = DeviceBulkPFLinearOperator(sim_data, np.ones(DIMS))
    fracture = DeviceCompositeFractureEnergy(closure, device_op, voxel_volume=oracle.voxel_volume)
    d = ti.field(ti.f64, shape=DIMS)
    v = ti.field(ti.f64, shape=DIMS)
    out = ti.field(ti.f64, shape=DIMS)
    d.fill(0.3)
    v.fill(1.0)
    scratch = (fracture._spectral, fracture._spectral_direction)
    uploads = device_op.coefficient_uploads
    for _ in range(4):
        fracture.value(d)
        fracture.gradient(out, d)
        fracture.hessian_action(out, v)
        fracture.energy_change(d, v)
        assert (fracture._spectral, fracture._spectral_direction) == scratch
    assert device_op.coefficient_uploads == uploads
    # Quadratic AT1 has no local crack-density curvature: a constant
    # direction sits in the spectral nullspace even though the legacy FISTA
    # operator uses a positive mass floor.
    np.testing.assert_allclose(out.to_numpy(), 0.0, atol=2e-10)


def test_pure_v0_device_global_value_gradient_hvp_with_compatible_mechanics():
    """One coherent field objective uses the real FFT projector."""
    _reset_taichi(ti.f64)
    sim_data, _heterogeneous, closure = _real_simdata(ti.f64, "pure_v0_global")
    pure_closure = CompositeBulkPFClosure(
        (closure.profiles[0],), np.ones((*DIMS, 1), dtype=np.float64)
    )
    oracle = CompositeBulkPFOperator(sim_data, pure_closure, np.prod(SPACING))
    spectral = DeviceBulkPFLinearOperator(sim_data, np.ones(DIMS))
    fracture = DeviceCompositeFractureEnergy(
        pure_closure, spectral, voxel_volume=oracle.voxel_volume
    )
    law = VariationalConstituentEnergy(
        isotropic_C4_from_KG(10.0, 4.0),
        DegradationParameters(kappa=1e-4, m=2.0, a1=2.0, a2=-0.5, a3=0.0),
        split="full_scalar",
    )
    projector = SymmetricCompatibleProjector(sim_data)
    macro = np.diag([0.01, -0.005, 0.004])
    problem = DevicePureV0Energy(
        law,
        fracture,
        projector,
        strain_scale=0.03,
        energy_density_scale=0.5,
        macro_strain=macro,
    )
    x = ti.Matrix.field(3, 3, ti.f64, shape=DIMS)
    v = ti.Matrix.field(3, 3, ti.f64, shape=DIMS)
    projected = ti.Matrix.field(3, 3, ti.f64, shape=DIMS)
    d = ti.field(ti.f64, shape=DIMS)
    dv = ti.field(ti.f64, shape=DIMS)
    gx = ti.Matrix.field(3, 3, ti.f64, shape=DIMS)
    gd = ti.field(ti.f64, shape=DIMS)
    hx = ti.Matrix.field(3, 3, ti.f64, shape=DIMS)
    hd = ti.field(ti.f64, shape=DIMS)
    rng = np.random.default_rng(62023)
    x.from_numpy(rng.normal(size=(*DIMS, 3, 3)))
    projector.project(projected, x)
    x.from_numpy(projected.to_numpy())
    v.from_numpy(rng.normal(size=(*DIMS, 3, 3)))
    projector.project(projected, v)
    v.from_numpy(projected.to_numpy())
    d_np = rng.uniform(0.2, 0.6, size=DIMS)
    dv_np = rng.normal(size=DIMS)
    d.from_numpy(d_np)
    dv.from_numpy(dv_np)

    value = problem.value_and_gradient(x, d, gx, gd)
    x_np = x.to_numpy()
    v_np = v.to_numpy()
    bulk = sum(
        law.evaluate(macro + 0.03 * x_np[I], d_np[I]).energy_density for I in np.ndindex(DIMS)
    )
    expected = (oracle.voxel_volume * bulk + oracle.fracture_energy(d_np)) / (
        np.prod(DIMS) * oracle.voxel_volume * 0.5
    )
    assert value == pytest.approx(expected, rel=2e-11)
    problem.freeze_hessian(x, d)
    problem.hessian_action(v, dv, hx, hd)
    h_x = hx.to_numpy()
    h_d = hd.to_numpy()
    grad_x = gx.to_numpy()
    grad_d = gd.to_numpy()

    step = 1e-5
    x_plus = ti.Matrix.field(3, 3, ti.f64, shape=DIMS)
    x_minus = ti.Matrix.field(3, 3, ti.f64, shape=DIMS)
    d_plus = ti.field(ti.f64, shape=DIMS)
    d_minus = ti.field(ti.f64, shape=DIMS)
    gp_x = ti.Matrix.field(3, 3, ti.f64, shape=DIMS)
    gm_x = ti.Matrix.field(3, 3, ti.f64, shape=DIMS)
    gp_d = ti.field(ti.f64, shape=DIMS)
    gm_d = ti.field(ti.f64, shape=DIMS)
    x_plus.from_numpy(x_np + step * v_np)
    x_minus.from_numpy(x_np - step * v_np)
    d_plus.from_numpy(d_np + step * dv_np)
    d_minus.from_numpy(d_np - step * dv_np)
    value_plus = problem.value_and_gradient(x_plus, d_plus, gp_x, gp_d)
    value_minus = problem.value_and_gradient(x_minus, d_minus, gm_x, gm_d)
    directional = np.mean(np.sum(grad_x * v_np, axis=(-2, -1)) + grad_d * dv_np)
    assert (value_plus - value_minus) / (2.0 * step) == pytest.approx(
        directional, rel=2e-8, abs=2e-10
    )
    np.testing.assert_allclose(
        (gp_x.to_numpy() - gm_x.to_numpy()) / (2.0 * step),
        h_x,
        rtol=4e-8,
        atol=4e-9,
    )
    np.testing.assert_allclose(
        (gp_d.to_numpy() - gm_d.to_numpy()) / (2.0 * step),
        h_d,
        rtol=4e-8,
        atol=4e-9,
    )


def test_v1_device_global_value_gradient_hvp_with_local_condensation():
    """Real fields, FFT projection and frozen V1 local factors."""
    _reset_taichi(ti.f64)
    sim_data, oracle, closure = _real_simdata(ti.f64, "v1_global")
    spectral = DeviceBulkPFLinearOperator(sim_data, np.ones(DIMS))
    fracture = DeviceCompositeFractureEnergy(closure, spectral, voxel_volume=oracle.voxel_volume)
    from ticonstit.CohesiveVariational import resolve_variational_interface_params
    from ticonstit.CompositeLocalEnergy import LocalLaminateEnergy, minimize_local_energy
    from ticonstit.CompositeLocalEnergyDevice import DeviceLocalLaminateEnergy

    deg = DegradationParameters(kappa=1e-4, m=2, a1=2, a2=-0.5, a3=0)
    yarn = VariationalConstituentEnergy(isotropic_C4_from_KG(14, 6), deg, split="full_scalar")
    matrix = VariationalConstituentEnergy(isotropic_C4_from_KG(8, 3), deg, split="full_scalar")
    interface = resolve_variational_interface_params(
        {"t0n": 3.0, "t0t": 2.0, "GIc": 0.5, "GIIc": 0.5, "eta": 0.8}
    )
    fy = closure.fractions[..., 1]
    area = np.full(DIMS, 0.7)
    normals = np.broadcast_to(np.array([0.3, -0.2, 0.9]), (*DIMS, 3)).copy()
    accepted_z = np.full(DIMS, 0.12)
    local = DeviceLocalLaminateEnergy(
        yarn,
        matrix,
        interface,
        fractions_yarn=fy,
        area_density=area,
        normals=normals,
        accepted_interface_damage=accepted_z,
    )
    macro = np.diag([0.005, -0.001, 0.002])
    problem = DeviceV1Energy(
        local,
        fracture,
        SymmetricCompatibleProjector(sim_data),
        strain_scale=0.03,
        energy_density_scale=0.5,
        macro_strain=macro,
    )
    x = ti.Matrix.field(3, 3, ti.f64, shape=DIMS)
    v = ti.Matrix.field(3, 3, ti.f64, shape=DIMS)
    projected = ti.Matrix.field(3, 3, ti.f64, shape=DIMS)
    d = ti.field(ti.f64, shape=DIMS)
    dv = ti.field(ti.f64, shape=DIMS)
    seed = ti.Vector.field(6, ti.f64, shape=DIMS)
    accepted_z_field = ti.field(ti.f64, shape=DIMS)
    gx = ti.Matrix.field(3, 3, ti.f64, shape=DIMS)
    gd = ti.field(ti.f64, shape=DIMS)
    hx = ti.Matrix.field(3, 3, ti.f64, shape=DIMS)
    hd = ti.field(ti.f64, shape=DIMS)
    x.fill(0.0)
    seed.fill(0.0)
    accepted_z_field.from_numpy(accepted_z)
    problem.bind_accepted_state(seed, accepted_z_field)
    damage = np.full(DIMS, 0.25)
    d.from_numpy(damage)
    rng = np.random.default_rng(92026)
    v.from_numpy(rng.normal(size=(*DIMS, 3, 3)))
    problem.projector.project(projected, v)
    v.from_numpy(projected.to_numpy())
    dv_np = rng.normal(size=DIMS)
    dv.from_numpy(dv_np)

    value = problem.value_and_gradient(x, d, gx, gd)
    local_value = 0.0
    for index in np.ndindex(DIMS):
        host = LocalLaminateEnergy(
            yarn,
            matrix,
            f_yarn=fy[index],
            f_matrix=1.0 - fy[index],
            area_density=area[index],
            normal=normals[index],
            accepted_interface_damage=accepted_z[index],
            interface=interface,
        )
        result = minimize_local_energy(host, macro, damage[index], gradient_tol=1e-9)
        assert result.status == "converged"
        local_value += result.evaluation.energy_density
    expected = (oracle.voxel_volume * local_value + oracle.fracture_energy(damage)) / (
        np.prod(DIMS) * oracle.voxel_volume * 0.5
    )
    assert value == pytest.approx(expected, rel=3e-10, abs=3e-11)
    problem.hessian_action(v, dv, hx, hd)
    h_x = hx.to_numpy()
    h_d = hd.to_numpy()
    grad_x = gx.to_numpy()
    grad_d = gd.to_numpy()
    v_np = v.to_numpy()
    # Candidate siblings consume the private accepted snapshot, not later
    # mutations of the caller's staging fields.
    seed.fill(1.0)
    accepted_z_field.fill(0.9)

    step = 1e-5
    x_plus = ti.Matrix.field(3, 3, ti.f64, shape=DIMS)
    x_minus = ti.Matrix.field(3, 3, ti.f64, shape=DIMS)
    d_plus = ti.field(ti.f64, shape=DIMS)
    d_minus = ti.field(ti.f64, shape=DIMS)
    gp_x = ti.Matrix.field(3, 3, ti.f64, shape=DIMS)
    gm_x = ti.Matrix.field(3, 3, ti.f64, shape=DIMS)
    gp_d = ti.field(ti.f64, shape=DIMS)
    gm_d = ti.field(ti.f64, shape=DIMS)
    x_plus.from_numpy(step * v_np)
    x_minus.from_numpy(-step * v_np)
    d_plus.from_numpy(damage + step * dv_np)
    d_minus.from_numpy(damage - step * dv_np)
    vp = problem.value_and_gradient(x_plus, d_plus, gp_x, gp_d)
    vm = problem.value_and_gradient(x_minus, d_minus, gm_x, gm_d)
    directional = np.mean(np.sum(grad_x * v_np, axis=(-2, -1)) + grad_d * dv_np)
    assert (vp - vm) / (2.0 * step) == pytest.approx(directional, rel=2e-6, abs=2e-8)
    np.testing.assert_allclose(
        (gp_x.to_numpy() - gm_x.to_numpy()) / (2.0 * step),
        h_x,
        rtol=2e-5,
        atol=2e-7,
    )
    np.testing.assert_allclose(
        (gp_d.to_numpy() - gm_d.to_numpy()) / (2.0 * step),
        h_d,
        rtol=2e-5,
        atol=2e-7,
    )
    np.testing.assert_array_equal(local.z_accepted.to_numpy(), accepted_z)
    local.restore_accepted_state()
    with pytest.raises(RuntimeError, match="invalidated"):
        problem.hessian_action(v, dv, hx, hd)


def test_mass_floor_diagnostics_expose_what_mass_max_hides():
    """A large damage-growing drive feedback floors voxels the frozen assembly does not."""
    _reset_taichi(ti.f64)
    sim_data, _oracle, closure = _real_simdata(ti.f64, "mass_floor")
    rng = np.random.default_rng(20260920)
    device_op = DeviceBulkPFLinearOperator(sim_data, np.ones(DIMS))
    drive_closure = DeviceBulkPFClosure(closure)
    d = np.full(DIMS, 0.5) + rng.uniform(-0.02, 0.02, size=DIMS)
    H = rng.uniform(0.8, 1.2, size=(*DIMS, 2))
    dH = 1.0e6 * rng.uniform(0.8, 1.2, size=(*DIMS, 2))
    d_field = ti.field(ti.f64, shape=DIMS)
    d_field.from_numpy(d)
    H_field = ti.field(ti.f64, shape=(*DIMS, 2))
    H_field.from_numpy(H)
    dH_field = ti.field(ti.f64, shape=(*DIMS, 2))
    dH_field.from_numpy(dH)
    rhs_scratch = ti.field(ti.f64, shape=DIMS)

    drive_closure.assemble_frozen_system(d_field, H_field, device_op.mass, rhs_scratch)
    frozen = device_op.refresh_device_mass()
    drive_closure.assemble_reduced_system(d_field, H_field, dH_field, device_op.mass, rhs_scratch)
    reduced = device_op.refresh_device_mass()

    assert frozen.mass_floor_count == 0
    assert frozen.mass_floor_fraction == 0.0
    assert frozen.mass_min > 1.0e3 * K_MASS_FLOOR
    assert reduced.mass_floor_count > 0
    assert reduced.mass_floor_fraction == reduced.mass_floor_count / int(np.prod(DIMS))
    assert abs(reduced.mass_min - K_MASS_FLOOR) < 1.0e-15


def test_an_all_negative_device_mass_raises_instead_of_reporting_zero():
    """The max reduction seeds from the data, so a negative-everywhere mass is not ``0.0``."""
    _reset_taichi(ti.f64)
    sim_data, _oracle, _closure = _real_simdata(ti.f64, "allneg")
    device_op = DeviceBulkPFLinearOperator(sim_data, np.ones(DIMS))
    device_op.mass.from_numpy(np.full(DIMS, -1.0, dtype=np.float64))
    with pytest.raises(ValueError, match="device mass maximum is invalid"):
        device_op.refresh_device_mass()


class _FractureShapeOnly:
    dims = (1, 1, 1)
    voxel_volume = 1.0

    def _check_field(self, field, name):
        assert field.shape == self.dims and field.dtype == ti.f64, name


def test_pure_global_rejects_invalid_damage_and_invalidates_frozen_hvp():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    law = VariationalConstituentEnergy(
        isotropic_C4_from_KG(10.0, 4.0),
        DegradationParameters(kappa=1e-4, m=2, a1=2, a2=-0.5, a3=0),
        split="full_scalar",
    )
    problem = DevicePureV0Energy(
        law,
        _FractureShapeOnly(),
        object(),
        strain_scale=1.0,
        energy_density_scale=1.0,
        macro_strain=np.zeros((3, 3)),
    )
    strain = ti.Matrix.field(3, 3, ti.f64, shape=problem.dims)
    damage = ti.field(ti.f64, shape=problem.dims)
    mechanical_out = ti.Matrix.field(3, 3, ti.f64, shape=problem.dims)
    damage_out = ti.field(ti.f64, shape=problem.dims)
    strain.fill(0.0)
    for endpoint in (0.0, 1.0):
        damage.fill(endpoint)
        problem.freeze_hessian(strain, damage)
        assert problem._frozen
    for invalid in (-0.1, 1.1, np.nan, np.inf, -np.inf):
        damage.fill(invalid)
        with pytest.raises(ValueError, match=r"finite and within \[0, 1\]"):
            problem.freeze_hessian(strain, damage)
        assert not problem._frozen
        with pytest.raises(RuntimeError, match="freeze_hessian must bind"):
            problem.hessian_action(strain, damage, mechanical_out, damage_out)
        damage.fill(0.2)
        problem.freeze_hessian(strain, damage)
        damage.fill(invalid)
        with pytest.raises(ValueError, match=r"finite and within \[0, 1\]"):
            problem.value_and_gradient(strain, damage, mechanical_out, damage_out)
        assert not problem._frozen
