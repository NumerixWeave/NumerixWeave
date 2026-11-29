"""Variational constituent bulk energy: derivatives, splits, validation and the Taichi device law."""

import gc
import os

import numpy as np
import pytest
import taichi as ti

from ticonstit.utils.elastic_tensor import isotropic_C4_from_KG, mandel_to_tensor4
from ticonstit.VariationalBulkEnergy import (
    DegradationParameters,
    VariationalConstituentEnergy,
)
from ticonstit.VariationalBulkEnergyDevice import DeviceVariationalConstituentEnergy

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

DEG = DegradationParameters(kappa=1.0e-4, m=2.0, a1=2.0, a2=-0.5, a3=0.0)
K = 170000.0
MU = 90000.0
C4 = isotropic_C4_from_KG(K, MU)


@pytest.mark.parametrize("split", ["full_scalar", "isotropic_amor", "modal_amor"])
def test_energy_derivatives_reproduce_stress_drive_and_mixed_partial(split: str) -> None:
    kwargs = {"bulk_modulus": K, "shear_modulus": MU} if split == "isotropic_amor" else {}
    law = VariationalConstituentEnergy(C4, DEG, split=split, **kwargs)
    eps = np.array([[0.0012, 0.0002, 0.0], [0.0002, -0.0001, 0.0001], [0.0, 0.0001, 0.0003]])
    deps = np.array([[0.2, -0.1, 0.0], [-0.1, 0.05, 0.03], [0.0, 0.03, -0.02]])
    d = 0.23
    state = law.evaluate(eps, d)
    h = 2.0e-7

    e_plus = law.evaluate(eps + h * deps, d).energy_density
    e_minus = law.evaluate(eps - h * deps, d).energy_density
    assert (e_plus - e_minus) / (2.0 * h) == pytest.approx(
        float(np.tensordot(state.stress, deps, axes=2)), rel=2.0e-7, abs=1.0e-8
    )
    d_plus = law.evaluate(eps, d + h).energy_density
    d_minus = law.evaluate(eps, d - h).energy_density
    assert (d_plus - d_minus) / (2.0 * h) == pytest.approx(
        state.damage_residual, rel=2.0e-7, abs=1.0e-8
    )
    sigma_plus = law.evaluate(eps, d + h).stress
    sigma_minus = law.evaluate(eps, d - h).stress
    np.testing.assert_allclose(
        (sigma_plus - sigma_minus) / (2.0 * h),
        state.mixed_stress_damage,
        rtol=5.0e-7,
        atol=2.0e-5,
    )
    stress_plus = law.evaluate(eps + h * deps, d).stress
    stress_minus = law.evaluate(eps - h * deps, d).stress
    np.testing.assert_allclose(
        (stress_plus - stress_minus) / (2.0 * h),
        law.apply_tangent(state, deps),
        rtol=5.0e-7,
        atol=2.0e-5,
    )
    residual_plus = law.evaluate(eps, d + h).damage_residual
    residual_minus = law.evaluate(eps, d - h).damage_residual
    assert (residual_plus - residual_minus) / (2.0 * h) == pytest.approx(
        state.damage_curvature, rel=5.0e-7, abs=2.0e-6
    )


def test_amor_compression_protects_only_volumetric_negative_energy() -> None:
    law = VariationalConstituentEnergy(
        C4, DEG, split="isotropic_amor", bulk_modulus=K, shear_modulus=MU
    )
    eps = -0.001 * np.eye(3)
    intact = law.evaluate(eps, 0.0)
    damaged = law.evaluate(eps, 0.8)
    assert intact.psi_plus == pytest.approx(0.0)
    assert damaged.energy_density == pytest.approx(intact.energy_density)
    np.testing.assert_allclose(damaged.stress, intact.stress)
    assert intact.branch_signature == "amor_compression"
    assert law.evaluate(-eps, 0.8).branch_signature == "amor_tension"


def test_modal_energy_is_covariant_under_frame_rotation() -> None:
    C_material = mandel_to_tensor4(np.diag((31.0, 23.0, 17.0, 11.0, 8.0, 6.0)))
    angle = 0.37
    Q = np.array(
        ((np.cos(angle), -np.sin(angle), 0.0), (np.sin(angle), np.cos(angle), 0.0), (0.0, 0.0, 1.0))
    )
    C_rotated = np.einsum("ia,jb,kc,ld,abcd->ijkl", Q, Q, Q, Q, C_material)
    eps = np.array(((0.003, 0.0004, 0.0), (0.0004, -0.001, 0.0002), (0.0, 0.0002, 0.002)))
    base = VariationalConstituentEnergy(C_material, DEG, split="modal_amor").evaluate(eps, 0.3)
    rotated = VariationalConstituentEnergy(C_rotated, DEG, split="modal_amor").evaluate(
        Q @ eps @ Q.T, 0.3
    )
    assert rotated.energy_density == pytest.approx(base.energy_density, rel=2.0e-13)
    np.testing.assert_allclose(rotated.stress, Q @ base.stress @ Q.T, rtol=2.0e-13, atol=2.0e-15)


def test_modal_branch_signature_tracks_exact_closed_mode_set() -> None:
    law = VariationalConstituentEnergy(C4, DEG, split="modal_amor")
    tension = law.evaluate(0.001 * np.eye(3), 0.2)
    compression = law.evaluate(-0.001 * np.eye(3), 0.2)
    assert tension.branch_signature.startswith("modal_amor_closed_0b")
    assert compression.branch_signature.startswith("modal_amor_closed_0b")
    assert tension.branch_signature != compression.branch_signature
    assert law.evaluate(0.001 * np.eye(3), 0.2).branch_signature == tension.branch_signature


def test_isotropic_amor_rejects_stiffness_inconsistent_with_supplied_moduli() -> None:
    inconsistent = C4.copy()
    inconsistent[0, 0, 0, 0] *= 1.01
    with pytest.raises(ValueError, match="requires C4 to match"):
        VariationalConstituentEnergy(
            inconsistent,
            DEG,
            split="isotropic_amor",
            bulk_modulus=K,
            shear_modulus=MU,
        )


def test_tangent_is_energy_hessian_and_symmetric() -> None:
    law = VariationalConstituentEnergy(C4, DEG, split="modal_amor")
    eps = np.diag((0.001, -0.0003, 0.0002))
    a = np.array([[0.3, 0.1, 0.0], [0.1, -0.2, 0.02], [0.0, 0.02, 0.1]])
    b = np.array([[-0.1, 0.03, 0.0], [0.03, 0.2, -0.04], [0.0, -0.04, 0.05]])
    state = law.evaluate(eps, 0.2)
    lhs = float(np.tensordot(a, law.apply_tangent(state, b), axes=2))
    rhs = float(np.tensordot(b, law.apply_tangent(state, a), axes=2))
    assert lhs == pytest.approx(rhs, rel=1.0e-12, abs=1.0e-12)


def test_unsupported_or_nonfinite_inputs_fail_closed() -> None:
    with pytest.raises(ValueError):
        DegradationParameters(kappa=np.inf, m=2, a1=2, a2=-0.5, a3=0)
    with pytest.raises(ValueError, match="unsupported"):
        VariationalConstituentEnergy(C4, DEG, split="spectral")


# ---------------------------------------------------------------------------
# Device law (full_scalar split)
# ---------------------------------------------------------------------------
def _setup():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE, log_level=ti.WARN)
    law = VariationalConstituentEnergy(
        isotropic_C4_from_KG(10.0, 4.0),
        DegradationParameters(kappa=1e-4, m=2.0, a1=2.0, a2=-0.5, a3=0.0),
        split="full_scalar",
    )
    dims = (2, 1, 1)
    device = DeviceVariationalConstituentEnergy(law, dims)
    tensors = [ti.Matrix.field(3, 3, ti.f64, shape=dims) for _ in range(3)]
    scalars = [ti.field(ti.f64, shape=dims) for _ in range(4)]
    return law, device, dims, tensors, scalars


def test_full_scalar_device_value_stress_drive_and_hvp():
    (
        law,
        device,
        dims,
        (strain, stress, stress_hvp),
        (
            damage,
            energy,
            drive,
            drive_hvp,
        ),
    ) = _setup()
    strain_direction = ti.Matrix.field(3, 3, ti.f64, shape=dims)
    damage_direction = ti.field(ti.f64, shape=dims)
    rng = np.random.default_rng(92023)
    eps = rng.normal(size=(*dims, 3, 3)) * 0.02
    deps = rng.normal(size=(*dims, 3, 3)) * 0.01
    d = np.array([0.2, 0.6], dtype=np.float64).reshape(dims)
    dd = np.array([0.11, -0.17], dtype=np.float64).reshape(dims)
    strain.from_numpy(eps)
    damage.from_numpy(d)
    strain_direction.from_numpy(deps)
    damage_direction.from_numpy(dd)

    device.evaluate(strain, damage, energy, stress, drive)
    device.hessian_action(strain, damage, strain_direction, damage_direction, stress_hvp, drive_hvp)
    got_energy = energy.to_numpy()
    got_stress = stress.to_numpy()
    got_drive = drive.to_numpy()
    for index in np.ndindex(dims):
        state = law.evaluate(eps[index], d[index])
        assert got_energy[index] == pytest.approx(state.energy_density, rel=2e-13)
        np.testing.assert_allclose(got_stress[index], state.stress, rtol=2e-13, atol=1e-14)
        assert got_drive[index] == pytest.approx(state.damage_residual, rel=2e-13)
        expected_stress_hvp = law.apply_tangent(state, deps[index]) + (
            state.mixed_stress_damage * dd[index]
        )
        expected_drive_hvp = np.sum(state.mixed_stress_damage * deps[index]) + (
            state.damage_curvature * dd[index]
        )
        np.testing.assert_allclose(
            stress_hvp.to_numpy()[index], expected_stress_hvp, rtol=2e-13, atol=2e-14
        )
        assert drive_hvp.to_numpy()[index] == pytest.approx(expected_drive_hvp, rel=2e-13)

    step = 1e-5
    e_plus = ti.Matrix.field(3, 3, ti.f64, shape=dims)
    e_minus = ti.Matrix.field(3, 3, ti.f64, shape=dims)
    d_plus = ti.field(ti.f64, shape=dims)
    d_minus = ti.field(ti.f64, shape=dims)
    en_plus = ti.field(ti.f64, shape=dims)
    en_minus = ti.field(ti.f64, shape=dims)
    s_plus = ti.Matrix.field(3, 3, ti.f64, shape=dims)
    s_minus = ti.Matrix.field(3, 3, ti.f64, shape=dims)
    g_plus = ti.field(ti.f64, shape=dims)
    g_minus = ti.field(ti.f64, shape=dims)
    e_plus.from_numpy(eps + step * deps)
    e_minus.from_numpy(eps - step * deps)
    d_plus.from_numpy(d + step * dd)
    d_minus.from_numpy(d - step * dd)
    device.evaluate(e_plus, d_plus, en_plus, s_plus, g_plus)
    device.evaluate(e_minus, d_minus, en_minus, s_minus, g_minus)
    np.testing.assert_allclose(
        (s_plus.to_numpy() - s_minus.to_numpy()) / (2.0 * step),
        stress_hvp.to_numpy(),
        rtol=2e-9,
        atol=2e-11,
    )
    np.testing.assert_allclose(
        (g_plus.to_numpy() - g_minus.to_numpy()) / (2.0 * step),
        drive_hvp.to_numpy(),
        rtol=2e-9,
        atol=2e-11,
    )
    directional = np.sum(got_stress * 0.5 * (deps + deps.swapaxes(-1, -2)), axis=(-2, -1))
    directional += got_drive * dd
    np.testing.assert_allclose(
        (en_plus.to_numpy() - en_minus.to_numpy()) / (2.0 * step),
        directional,
        rtol=2e-9,
        atol=2e-11,
    )


def test_device_bulk_rejects_unqualified_split():
    law, _device, dims, _tensors, _scalars = _setup()
    with pytest.raises(ValueError, match="full_scalar"):
        DeviceVariationalConstituentEnergy(
            VariationalConstituentEnergy(
                law.C4,
                law.degradation,
                split="isotropic_amor",
                bulk_modulus=10.0,
                shear_modulus=4.0,
            ),
            dims,
        )


def test_direct_constituent_rejects_invalid_resident_damage_without_field_download():
    law, device, dims, (strain, stress, stress_hvp), (damage, energy, drive, drive_hvp) = _setup()
    strain.fill(0.0)
    direction = ti.Matrix.field(3, 3, ti.f64, shape=dims)
    damage_direction = ti.field(ti.f64, shape=dims)
    direction.fill(0.0)
    damage_direction.fill(0.0)
    for endpoint in (0.0, 1.0):
        damage.fill(endpoint)
        device.evaluate(strain, damage, energy, stress, drive)
        device.hessian_action(strain, damage, direction, damage_direction, stress_hvp, drive_hvp)
    for invalid in (-0.1, 1.1, np.nan):
        with pytest.raises(ValueError, match="finite and lie in"):
            law.evaluate(np.zeros((3, 3)), invalid)
        damage.fill(invalid)
        with pytest.raises(ValueError, match=r"finite and within \[0, 1\]"):
            device.evaluate(strain, damage, energy, stress, drive)
        with pytest.raises(ValueError, match=r"finite and within \[0, 1\]"):
            device.hessian_action(
                strain, damage, direction, damage_direction, stress_hvp, drive_hvp
            )
