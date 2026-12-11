"""Taichi energy-coordinate local laminate against the host oracle: settlement, condensed
HVP, snapshots and runtime reallocation. ``TI_BACKEND=cuda`` runs it on CUDA."""

import gc
import os

import numpy as np
import pytest
import taichi as ti

from ticonstit.CohesiveVariational import resolve_variational_interface_params
from ticonstit.CompositeLocalEnergy import (
    LocalLaminateEnergy,
    condense_local_energy,
    minimize_local_energy,
)
from ticonstit.CompositeLocalEnergyDevice import (
    LOCAL_INVALID_DAMAGE,
    LOCAL_NONFINITE,
    LOCAL_VALID,
    DeviceLocalEnergySnapshot,
    DeviceLocalLaminateEnergy,
)
from ticonstit.PFF.ModalAmorDamage import mandel_from_tensor_host, tensor_from_mandel_host
from ticonstit.utils.elastic_tensor import isotropic_C4_from_KG
from ticonstit.VariationalBulkEnergy import DegradationParameters, VariationalConstituentEnergy

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}


def _init_backend():
    cuda = os.environ.get("TI_BACKEND") == "cuda"
    gc.collect()
    ti.reset()
    ti.init(
        arch=ti.cuda if cuda else ti.cpu,
        default_fp=ti.f64,
        **_TI_CACHE,
        log_level=ti.WARN,
    )
    if cuda and ti.lang.impl.current_cfg().arch != ti.cuda:
        pytest.fail("CUDA was requested but Taichi selected another backend")


def test_device_local_trial_uses_stable_sub_ulp_energy_increment():
    """A tiny descending local step keeps its sign beside the stored energy."""
    _init_backend()
    degradation = DegradationParameters(kappa=1e-4, m=2.0, a1=2.0, a2=-0.5, a3=0.0)
    yarn = VariationalConstituentEnergy(
        isotropic_C4_from_KG(140000.0, 60000.0), degradation, split="full_scalar"
    )
    matrix = VariationalConstituentEnergy(
        isotropic_C4_from_KG(180000.0, 70000.0), degradation, split="full_scalar"
    )
    interface = resolve_variational_interface_params(
        {"t0n": 53.0, "t0t": 105.0, "GIc": 0.5, "GIIc": 0.5, "eta": 0.99}
    )
    dims = (1, 1, 1)
    fraction, area = 0.6408590857704777, 6.153846153846154
    normal = np.array([0.0, 1.0, 0.0])
    local = LocalLaminateEnergy(
        yarn,
        matrix,
        f_yarn=fraction,
        f_matrix=1.0 - fraction,
        area_density=area,
        normal=normal,
        accepted_interface_damage=0.0,
        interface=interface,
    )
    E = np.diag([0.0, 0.0013802181934955502, 0.0])
    optimum = minimize_local_energy(local, E, 0.0, gradient_tol=1e-11)
    assert optimum.status == "converged"
    q = optimum.q.copy()
    q[4] += 1e-12
    base = local.evaluate(q, E, 0.0)
    dq = -np.linalg.solve(base.hessian, base.gradient)
    trial = local.evaluate(q + dq, E, 0.0)
    expected = local.energy_density_change(
        base, trial, base_damage=0.0, trial_damage=0.0, strain_increment=np.zeros((3, 3))
    )
    assert expected < 0.0
    assert abs(expected) < 1e-12 * base.energy_density

    device = DeviceLocalLaminateEnergy(
        yarn,
        matrix,
        interface,
        fractions_yarn=np.full(dims, fraction),
        area_density=np.full(dims, area),
        normals=np.broadcast_to(normal, (*dims, 3)).copy(),
        accepted_interface_damage=np.zeros(dims),
    )
    device.q.from_numpy(q.reshape((*dims, 6)))
    strain = ti.Matrix.field(3, 3, ti.f64, shape=dims)
    damage = ti.field(ti.f64, shape=dims)
    step = ti.Vector.field(6, ti.f64, shape=dims)
    strain.from_numpy(E.reshape((*dims, 3, 3)))
    damage.fill(0.0)
    step.from_numpy(dq.reshape((*dims, 6)))

    @ti.kernel
    def increment(
        constitutive: ti.template(),
        strain_field: ti.template(),
        damage_field: ti.template(),
        step_field: ti.template(),
    ) -> ti.f64:
        I = ti.Vector([0, 0, 0])
        _value, gradient, _H, _stress, _drive, _kkt, _branch, _z, _margin = (
            constitutive._evaluate_local(I, constitutive.q[I], strain_field[I], damage_field[I])
        )
        return constitutive._local_energy_increment(
            I, constitutive.q[I], step_field[I], gradient, damage_field[I]
        )

    assert increment(device, strain, damage, step) == pytest.approx(expected, rel=1e-5, abs=1e-24)

    # At the initiation tie the host oracle selects a one-sided generalized
    # tangent. The device must not invalidate that same settled local state.
    E_tie = np.diag([0.0, 0.0013851301268718523, 0.0])
    tied = minimize_local_energy(local, E_tie, 0.0, gradient_tol=1e-10)
    assert tied.status == "converged"
    assert tied.evaluation.interface.q == pytest.approx(1.0, abs=1e-10)
    assert condense_local_energy(local, tied).status == "valid"
    device.q.from_numpy(tied.q.reshape((*dims, 6)))
    strain.from_numpy(E_tie.reshape((*dims, 3, 3)))
    assert device.settle(strain, damage, tolerance=1e-9) == 0, device.failure_context()

    E_contact = np.zeros((3, 3))
    E_contact[0, 1] = E_contact[1, 0] = 0.005
    contact = minimize_local_energy(local, E_contact, 0.0, gradient_tol=1e-10)
    assert contact.status == "converged"
    assert contact.evaluation.interface.derivative_kind == "generalized_contact"
    assert condense_local_energy(local, contact).status == "valid"
    device.q.from_numpy(contact.q.reshape((*dims, 6)))
    strain.from_numpy(E_contact.reshape((*dims, 3, 3)))
    assert device.settle(strain, damage, tolerance=1e-9) == 0, device.failure_context()


def test_batched_smooth_v1_local_minimum_matches_host_and_preserves_anchor():
    _init_backend()
    deg = DegradationParameters(kappa=1e-4, m=2.0, a1=2.0, a2=-0.5, a3=0.0)
    yarn = VariationalConstituentEnergy(isotropic_C4_from_KG(14.0, 6.0), deg, split="full_scalar")
    matrix = VariationalConstituentEnergy(isotropic_C4_from_KG(8.0, 3.0), deg, split="full_scalar")
    interface = resolve_variational_interface_params(
        {"t0n": 3.0, "t0t": 2.0, "GIc": 0.5, "GIIc": 0.5, "eta": 0.8}
    )
    dims = (4, 1, 1)
    fy = np.array([0.6, 0.4, 1.0, 0.55]).reshape(dims)
    area = np.array([0.7, 0.5, 0.0, 0.0]).reshape(dims)
    normal = np.broadcast_to(np.array([0.3, -0.2, 0.9]), (*dims, 3)).copy()
    normal[2, 0, 0] = 0.0  # pure material has no physical interface frame
    zn = np.array([0.12, 0.2, 0.0, 0.0]).reshape(dims)
    dev = DeviceLocalLaminateEnergy(
        yarn,
        matrix,
        interface,
        fractions_yarn=fy,
        area_density=area,
        normals=normal,
        accepted_interface_damage=zn,
    )
    invalid_area = area.copy()
    invalid_area[2, 0, 0] = 1e-15
    with pytest.raises(ValueError, match="pure constituent"):
        DeviceLocalLaminateEnergy(
            yarn,
            matrix,
            interface,
            fractions_yarn=fy,
            area_density=invalid_area,
            normals=normal,
            accepted_interface_damage=zn,
        )
    E = np.zeros((*dims, 3, 3))
    E[0, 0, 0] = np.array(((0.006, 0.001, 0.0), (0.001, -0.001, 0.0), (0.0, 0.0, 0.002)))
    E[1, 0, 0] = np.array(((0.004, -0.0004, 0.0), (-0.0004, 0.003, 0.0), (0.0, 0.0, -0.001)))
    E[2, 0, 0] = np.diag([0.003, -0.001, 0.002])
    E[3, 0, 0] = np.diag([0.004, 0.001, -0.002])
    d = np.array([0.1, 0.3, 0.2, 0.15]).reshape(dims)
    strain = ti.Matrix.field(3, 3, ti.f64, shape=dims)
    damage = ti.field(ti.f64, shape=dims)
    strain.from_numpy(E)
    damage.from_numpy(d)
    failures = dev.settle(strain, damage, tolerance=1e-9)
    assert failures == 0, dev.status.to_numpy()
    np.testing.assert_array_equal(dev.status.to_numpy(), LOCAL_VALID)
    np.testing.assert_array_equal(dev.local_dimension.to_numpy().ravel(), [6, 6, 0, 3])
    np.testing.assert_array_equal(dev.z_accepted.to_numpy(), zn)

    direction = ti.Matrix.field(3, 3, ti.f64, shape=dims)
    damage_direction = ti.field(ti.f64, shape=dims)
    stress_action = ti.Matrix.field(3, 3, ti.f64, shape=dims)
    drive_action = ti.field(ti.f64, shape=dims)
    dE = np.zeros_like(E)
    dE[0, 0, 0] = np.array(((0.003, 0.001, 0.0), (0.001, -0.002, 0.0), (0.0, 0.0, 0.001)))
    dE[1, 0, 0] = np.array(((-0.001, 0.0004, 0.0), (0.0004, 0.002, 0.0), (0.0, 0.0, 0.001)))
    dE[2, 0, 0] = np.diag([0.002, 0.001, -0.001])
    dE[3, 0, 0] = np.diag([-0.001, 0.002, 0.003])
    dd = np.array([0.03, -0.05, 0.04, -0.02]).reshape(dims)
    direction.from_numpy(dE)
    damage_direction.from_numpy(dd)
    dev.hessian_action(direction, damage_direction, stress_action, drive_action)
    q_before = dev.q.to_numpy().copy()
    for index in np.ndindex(dims):
        problem = LocalLaminateEnergy(
            yarn,
            matrix,
            f_yarn=fy[index],
            f_matrix=1.0 - fy[index],
            area_density=area[index],
            normal=normal[index],
            accepted_interface_damage=zn[index],
            interface=interface,
        )
        oracle = minimize_local_energy(problem, E[index], d[index], gradient_tol=1e-9)
        assert oracle.status in ("converged", "pure_yarn", "pure_matrix")
        condensed = condense_local_energy(problem, oracle)
        assert condensed.factor_valid
        np.testing.assert_allclose(
            dev.q.to_numpy()[index][: problem.dimension], oracle.q, rtol=1e-6, atol=1e-8
        )
        np.testing.assert_array_equal(dev.q.to_numpy()[index][problem.dimension :], 0.0)
        assert dev.energy.to_numpy()[index] == pytest.approx(
            oracle.evaluation.energy_density, rel=1e-9, abs=1e-11
        )
        np.testing.assert_allclose(
            dev.envelope_stress.to_numpy()[index],
            tensor_from_mandel_host(condensed.envelope_gradient[:6]),
            rtol=1e-7,
            atol=1e-9,
        )
        assert dev.envelope_drive.to_numpy()[index] == pytest.approx(
            condensed.envelope_gradient[6], rel=1e-7, abs=1e-9
        )
        physical_direction = np.concatenate((mandel_from_tensor_host(dE[index]), [dd[index]]))
        expected_action = condensed.apply(physical_direction)
        np.testing.assert_allclose(
            stress_action.to_numpy()[index],
            tensor_from_mandel_host(expected_action[:6]),
            rtol=2e-7,
            atol=2e-9,
        )
        assert drive_action.to_numpy()[index] == pytest.approx(
            expected_action[6], rel=2e-7, abs=2e-9
        )
    np.testing.assert_array_equal(dev.q.to_numpy(), q_before)

    # Strong opening crosses an indefinite activation region. The bounded
    # negative-curvature step must reach the same saturated local minimum.
    E[0, 0, 0] = np.diag([0.0, 0.0, 0.5])
    strain.from_numpy(E)
    dev.q.fill(0.0)
    failures = dev.settle(strain, damage, tolerance=1e-9)
    assert failures == 0, dev.status.to_numpy()
    strong_problem = LocalLaminateEnergy(
        yarn,
        matrix,
        f_yarn=fy[0, 0, 0],
        f_matrix=1.0 - fy[0, 0, 0],
        area_density=area[0, 0, 0],
        normal=normal[0, 0, 0],
        accepted_interface_damage=zn[0, 0, 0],
        interface=interface,
    )
    strong_oracle = minimize_local_energy(strong_problem, E[0, 0, 0], d[0, 0, 0])
    assert strong_oracle.status == "converged"
    np.testing.assert_allclose(dev.q.to_numpy()[0, 0, 0], strong_oracle.q, rtol=5e-6, atol=5e-8)
    assert dev.energy.to_numpy()[0, 0, 0] == pytest.approx(
        strong_oracle.evaluation.energy_density, rel=5e-9, abs=5e-10
    )
    assert dev.z_trial.to_numpy()[0, 0, 0] == pytest.approx(
        strong_oracle.evaluation.interface.z, abs=1e-10
    )
    np.testing.assert_array_equal(dev.z_accepted.to_numpy(), zn)


def test_v0_perfect_bond_local_batch_needs_no_interface_law():
    _init_backend()
    deg = DegradationParameters(kappa=1e-4, m=2, a1=2, a2=-0.5, a3=0)
    yarn = VariationalConstituentEnergy(isotropic_C4_from_KG(14, 6), deg, split="full_scalar")
    matrix = VariationalConstituentEnergy(isotropic_C4_from_KG(8, 3), deg, split="full_scalar")
    dims = (2, 1, 1)
    fy = np.array([0.6, 0.0]).reshape(dims)
    area = np.zeros(dims)
    normal = np.broadcast_to(np.array([0.0, 0.0, 1.0]), (*dims, 3)).copy()
    zn = np.zeros(dims)
    dev = DeviceLocalLaminateEnergy(
        yarn,
        matrix,
        None,
        fractions_yarn=fy,
        area_density=area,
        normals=normal,
        accepted_interface_damage=zn,
    )
    E = np.broadcast_to(np.diag([0.003, -0.001, 0.002]), (*dims, 3, 3)).copy()
    strain = ti.Matrix.field(3, 3, ti.f64, shape=dims)
    damage = ti.field(ti.f64, shape=dims)
    strain.from_numpy(E)
    damage.fill(0.2)
    assert dev.settle(strain, damage, tolerance=1e-9) == 0
    np.testing.assert_array_equal(dev.local_dimension.to_numpy().ravel(), [3, 0])
    for ordinal in range(2):
        problem = LocalLaminateEnergy(
            yarn,
            matrix,
            f_yarn=fy[ordinal, 0, 0],
            f_matrix=1 - fy[ordinal, 0, 0],
            area_density=0.0,
            normal=normal[ordinal, 0, 0],
            accepted_interface_damage=0.0,
            interface=None,
        )
        oracle = minimize_local_energy(problem, E[ordinal, 0, 0], 0.2)
        assert dev.energy.to_numpy()[ordinal, 0, 0] == pytest.approx(
            oracle.evaluation.energy_density, rel=1e-9, abs=1e-11
        )
    E[1, 0, 0, 0, 0] = np.nan
    strain.from_numpy(E)
    assert dev.settle(strain, damage, tolerance=1e-9) == 1
    context = dev.failure_context()
    assert context["index"] == (1, 0, 0)
    assert context["status"] != LOCAL_VALID
    assert np.isnan(context["strain"][0][0])


@pytest.fixture
def pure_energy_device():
    _init_backend()
    deg = DegradationParameters(kappa=1e-4, m=2, a1=2, a2=-0.5, a3=0)
    yarn = VariationalConstituentEnergy(isotropic_C4_from_KG(14, 6), deg, split="full_scalar")
    matrix = VariationalConstituentEnergy(isotropic_C4_from_KG(8, 3), deg, split="full_scalar")
    dims = (1, 1, 1)
    dev = DeviceLocalLaminateEnergy(
        yarn,
        matrix,
        None,
        fractions_yarn=np.zeros(dims),
        area_density=np.zeros(dims),
        normals=np.zeros((*dims, 3)),
        accepted_interface_damage=np.zeros(dims),
    )
    return dev, matrix


def test_nonfinite_accepted_state(pure_energy_device):
    dev, _ = pure_energy_device
    seed = ti.Vector.field(6, ti.f64, shape=dev.dims)
    z = ti.field(ti.f64, shape=dev.dims)
    for q_value, z_value in [(np.nan, 0.0), (np.inf, 0.0), (0.0, np.nan), (0.0, np.inf)]:
        seed.fill(q_value)
        z.fill(z_value)
        with pytest.raises(ValueError, match="accepted q/z"):
            dev.bind_accepted_state(seed, z)


def test_pure_v0_rejects_invalid_damage_and_stale_hvp_without_field_download(pure_energy_device):
    dev, matrix = pure_energy_device
    dims = dev.dims
    strain = ti.Matrix.field(3, 3, ti.f64, shape=dims)
    damage = ti.field(ti.f64, shape=dims)
    strain[0, 0, 0] = np.diag([0.003, 0.001, -0.002])
    direction = ti.Matrix.field(3, 3, ti.f64, shape=dims)
    damage_direction = ti.field(ti.f64, shape=dims)
    stress_action = ti.Matrix.field(3, 3, ti.f64, shape=dims)
    drive_action = ti.field(ti.f64, shape=dims)
    direction.fill(0.0)
    damage_direction.fill(0.0)
    for endpoint in (0.0, 1.0):
        damage.fill(endpoint)
        assert dev.settle(strain, damage) == 0
        assert dev.status[0, 0, 0] == LOCAL_VALID
        dev.hessian_action(direction, damage_direction, stress_action, drive_action)
    last_generation = dev.generation
    for invalid in (-0.1, 1.1, np.nan, np.inf):
        with pytest.raises(ValueError, match="finite and lie in"):
            matrix.evaluate(np.zeros((3, 3)), invalid)
        damage.fill(invalid)
        assert dev.settle(strain, damage) == 1
        assert dev.generation == last_generation + 1
        last_generation = dev.generation
        assert dev.status[0, 0, 0] == (
            LOCAL_INVALID_DAMAGE if np.isfinite(invalid) else LOCAL_NONFINITE
        )
        assert dev.iterations[0, 0, 0] == 0
        with pytest.raises(RuntimeError, match="factors are absent"):
            dev.hessian_action(direction, damage_direction, stress_action, drive_action)


def test_device_local_snapshot_restores_hvp_and_stable_increment_without_resolve(monkeypatch):
    _init_backend()
    deg = DegradationParameters(kappa=1e-4, m=2.0, a1=2.0, a2=-0.5, a3=0.0)
    yarn = VariationalConstituentEnergy(isotropic_C4_from_KG(14.0, 6.0), deg, split="full_scalar")
    matrix = VariationalConstituentEnergy(isotropic_C4_from_KG(8.0, 3.0), deg, split="full_scalar")
    params = resolve_variational_interface_params(
        {"t0n": 3.0, "t0t": 2.0, "GIc": 0.5, "GIIc": 0.5, "eta": 0.8}
    )
    dims = (1, 1, 1)
    dev = DeviceLocalLaminateEnergy(
        yarn,
        matrix,
        params,
        fractions_yarn=np.full(dims, 0.6),
        area_density=np.full(dims, 0.7),
        normals=np.broadcast_to([1.0, 0.0, 0.0], (*dims, 3)),
        accepted_interface_damage=np.full(dims, 0.2),
    )
    seed = ti.Vector.field(6, ti.f64, shape=dims)
    zn, d, correction = (ti.field(ti.f64, shape=dims) for _ in range(3))
    E, v, hv = (ti.Matrix.field(3, 3, ti.f64, shape=dims) for _ in range(3))
    vd, hd = ti.field(ti.f64, shape=dims), ti.field(ti.f64, shape=dims)
    seed.fill(0.0)
    zn.fill(0.2)
    dev.bind_accepted_state(seed, zn)
    E0 = np.diag([0.003, 0.001, -0.002])
    E.from_numpy(E0.reshape((*dims, 3, 3)))
    d.fill(0.15)
    assert dev.settle(E, d) == 0
    base, trial = DeviceLocalEnergySnapshot(dev), DeviceLocalEnergySnapshot(dev)
    dev.capture_into(base)
    v.from_numpy(np.diag([0.1, -0.2, 0.03]).reshape((*dims, 3, 3)))
    vd.fill(0.07)
    dev.hessian_action(v, vd, hv, hd)
    expected_hv, expected_hd = hv.to_numpy(), hd.to_numpy()
    E1 = E0 + np.diag([1e-5, -2e-5, 1e-5])
    E.from_numpy(E1.reshape((*dims, 3, 3)))
    d.fill(0.1503)
    dev.restore_accepted_state()
    assert dev.settle(E, d) == 0
    dev.capture_into(trial)
    host = LocalLaminateEnergy(
        yarn,
        matrix,
        f_yarn=0.6,
        f_matrix=0.4,
        normal=np.array([1.0, 0.0, 0.0]),
        area_density=0.7,
        interface=params,
        accepted_interface_damage=0.2,
    )
    q0, q1 = base.q.to_numpy().reshape(6), trial.q.to_numpy().reshape(6)
    before = host.evaluate(q0, E0, 0.15)
    local_work, _, _, remainder = host.energy_increment_terms(
        before, E1 - E0, q1 - q0, base_damage=0.15, trial_damage=0.1503
    )
    dev.increment_correction(correction, base, trial)
    assert correction[0, 0, 0] == pytest.approx(local_work + remainder, rel=1e-10, abs=1e-18)
    monkeypatch.setattr(dev, "settle", lambda *a, **kw: pytest.fail("HVP must not settle"))
    dev.restore_snapshot(base)
    dev.hessian_action(v, vd, hv, hd)
    np.testing.assert_array_equal(hv.to_numpy(), expected_hv)
    np.testing.assert_array_equal(hd.to_numpy(), expected_hd)
    dev.bind_accepted_state(seed, zn)
    with pytest.raises(ValueError, match="old physical anchor"):
        dev.restore_snapshot(base)


def test_local_batch_can_be_reallocated_after_runtime_reset():
    degradation = DegradationParameters(kappa=1e-4, m=2, a1=2, a2=-0.5, a3=0)
    yarn = VariationalConstituentEnergy(
        isotropic_C4_from_KG(14.0, 6.0), degradation, split="full_scalar"
    )
    matrix = VariationalConstituentEnergy(
        isotropic_C4_from_KG(8.0, 3.0), degradation, split="full_scalar"
    )
    interface = resolve_variational_interface_params(
        {"t0n": 3.0, "t0t": 2.0, "GIc": 0.5, "GIIc": 0.5, "eta": 0.8}
    )
    dims = (2, 1, 1)
    fraction = np.array([0.6, 0.0]).reshape(dims)
    area = np.array([0.7, 0.0]).reshape(dims)
    normals = np.broadcast_to(np.array([0.0, 0.0, 1.0]), (*dims, 3)).copy()
    accepted_z = np.array([0.1, 0.0]).reshape(dims)
    E = np.broadcast_to(np.diag([0.001, 0.002, 0.003]), (*dims, 3, 3)).copy()
    for _cycle in range(2):
        _init_backend()
        local = DeviceLocalLaminateEnergy(
            yarn,
            matrix,
            interface,
            fractions_yarn=fraction,
            area_density=area,
            normals=normals,
            accepted_interface_damage=accepted_z,
        )
        strain = ti.Matrix.field(3, 3, ti.f64, shape=dims)
        damage = ti.field(ti.f64, shape=dims)
        strain.from_numpy(E)
        damage.fill(0.2)
        assert local.settle(strain, damage, tolerance=1e-9) == 0
        np.testing.assert_array_equal(local.status.to_numpy(), LOCAL_VALID)
        for ordinal in range(2):
            law = yarn if ordinal == 0 else matrix
            problem = LocalLaminateEnergy(
                law,
                matrix,
                f_yarn=fraction[ordinal, 0, 0],
                f_matrix=1 - fraction[ordinal, 0, 0],
                area_density=area[ordinal, 0, 0],
                normal=normals[ordinal, 0, 0],
                accepted_interface_damage=accepted_z[ordinal, 0, 0],
                interface=interface,
            )
            expected = minimize_local_energy(problem, E[ordinal, 0, 0], 0.2)
            assert local.energy.to_numpy()[ordinal, 0, 0] == pytest.approx(
                expected.evaluation.energy_density, rel=1e-9, abs=1e-11
            )
        del local, strain, damage
        gc.collect()


def test_nonfinite_curvature_probes(pure_energy_device):
    device, _ = pure_energy_device

    @ti.kernel
    def probe(pivot: ti.f64) -> ti.i32:
        H = ti.Matrix.identity(ti.f64, 6)
        H[5, 5] = pivot
        _factor, valid, _minimum = device._cholesky(H)
        return valid

    assert probe(1.0) == 1
    assert probe(np.nan) == 0
    assert probe(np.inf) == 0


def test_nan_mode_norm_preserves_direction(pure_energy_device):
    device, _ = pure_energy_device

    @ti.kernel
    def probe(pivot: ti.f64) -> ti.types.vector(6, ti.f64):
        H = ti.Matrix.identity(ti.f64, 6)
        H[5, 5] = pivot
        direction, _ = device._negative_mode(H)
        return direction

    initial = np.arange(1.0, 7.0)
    np.testing.assert_allclose(probe(np.nan).to_numpy(), initial / np.linalg.norm(initial))
