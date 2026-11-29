"""The EnergyBlockVector contract and its Taichi device vector: metric-aware mixed algebra, compatibility checks and the independent compatible basis."""

import math
import os
from dataclasses import replace

import numpy as np
import pytest
import taichi as ti

from tisolvers.utils import (
    EnergyBlockNorms,
    EnergyBlockVector,
    EnergyVectorSpace,
    TaichiEnergyBlockVector,
    independent_compatible_basis,
)


def _space(**updates: object) -> EnergyVectorSpace:
    values: dict[str, object] = {
        "layout_id": "test-layout",
        "metric_id": "volume_weighted_mandel_rms_v1",
        "voxel_weights_id": "weights-generation-3",
        "tensor_convention": "mandel_symmetric_3d",
        "strain_scale": 2.0,
        "energy_density_scale": 0.1,
    }
    values.update(updates)
    return EnergyVectorSpace(**values)  # type: ignore[arg-type]


class _ArrayBlock(EnergyBlockVector):
    def __init__(self, *, space: EnergyVectorSpace | None = None) -> None:
        self.mechanical = np.zeros((2, 6))
        self.damage = np.zeros(2)
        self.weights = np.array((1.0, 3.0))
        self.space = space or _space()

    def copy_from(self, other: EnergyBlockVector) -> None:
        self.require_compatible(other)
        self.mechanical[...] = other.mechanical
        self.damage[...] = other.damage

    def zero(self) -> None:
        self.mechanical.fill(0.0)
        self.damage.fill(0.0)

    def axpy(self, alpha: float, other: EnergyBlockVector) -> None:
        self.require_compatible(other)
        self.mechanical += alpha * other.mechanical
        self.damage += alpha * other.damage

    def scale(self, alpha: float) -> None:
        self.mechanical *= alpha
        self.damage *= alpha

    def dot(self, other: EnergyBlockVector) -> float:
        self.require_compatible(other)
        mechanical = np.einsum(
            "i,ij,ij->",
            self.weights,
            self.mechanical,
            other.mechanical,
        )
        damage = np.einsum("i,i,i->", self.weights, self.damage, other.damage)
        return float((mechanical + damage) / self.weights.sum())

    def rms_norm(self) -> float:
        return self.dot(self) ** 0.5

    def block_max_norms(self) -> EnergyBlockNorms:
        return EnergyBlockNorms(
            mechanical_max=float(np.max(np.abs(self.mechanical))),
            damage_max=float(np.max(np.abs(self.damage))),
        )

    def all_finite(self) -> bool:
        return bool(np.isfinite(self.mechanical).all() and np.isfinite(self.damage).all())

    def project_mechanics(self) -> None:
        self.mechanical -= np.average(self.mechanical, axis=0, weights=self.weights)

    def project_damage(self, lower: np.ndarray, upper: np.ndarray) -> None:
        np.clip(self.damage, lower, upper, out=self.damage)

    def apply_damage_mask(self, mask: np.ndarray) -> None:
        self.damage *= mask


def _mandel_to_symmetric(value: np.ndarray) -> np.ndarray:
    xx, yy, zz, xy, yz, zx = value
    root_two = np.sqrt(2.0)
    return np.array(
        [
            [xx, xy / root_two, zx / root_two],
            [xy / root_two, yy, yz / root_two],
            [zx / root_two, yz / root_two, zz],
        ]
    )


def test_energy_block_contract_defines_alias_safe_mixed_operations() -> None:
    block = _ArrayBlock()
    block.mechanical[:] = np.arange(12).reshape(2, 6)
    block.damage[:] = (-1.0, 2.0)

    block.axpy(1.0, block)
    block.project_mechanics()
    block.project_damage(np.zeros(2), np.ones(2))
    block.apply_damage_mask(np.array((True, False)))

    assert np.allclose(np.average(block.mechanical, axis=0, weights=block.weights), 0.0)
    assert np.array_equal(block.damage, (0.0, 0.0))
    assert block.block_max_norms() == EnergyBlockNorms(9.0, 0.0)
    assert block.all_finite()


def test_volume_weighted_mandel_pairing_equals_frobenius_pairing() -> None:
    left = _ArrayBlock()
    right = _ArrayBlock()
    left.mechanical[:] = (
        (1.0, 2.0, 3.0, 4.0, 5.0, 6.0),
        (2.0, -1.0, 0.5, 3.0, -2.0, 1.0),
    )
    right.mechanical[:] = (
        (-1.0, 0.5, 2.0, 1.0, -3.0, 4.0),
        (1.0, 2.0, -2.0, 0.5, 1.5, -1.0),
    )

    frobenius = (
        sum(
            weight * np.sum(_mandel_to_symmetric(a) * _mandel_to_symmetric(b))
            for weight, a, b in zip(left.weights, left.mechanical, right.mechanical)
        )
        / left.weights.sum()
    )

    assert left.dot(right) == pytest.approx(frobenius)


def test_dimensionless_strain_chain_rule_uses_one_strain_scale_factor() -> None:
    direction = _ArrayBlock()
    gradient = _ArrayBlock()
    direction.mechanical[:] = (
        (0.1, -0.2, 0.3, 0.4, 0.0, -0.1),
        (-0.3, 0.2, 0.1, 0.0, 0.5, 0.2),
    )
    stress = np.array(
        (
            (4.0, -1.0, 2.0, 0.5, 0.0, 1.5),
            (2.0, 3.0, -2.0, 1.0, -0.5, 0.25),
        )
    )
    gradient.mechanical[:] = (
        direction.space.strain_scale * stress / (direction.space.energy_density_scale)
    )
    physical_derivative = np.einsum(
        "i,ij,ij->",
        direction.weights,
        stress,
        direction.space.strain_scale * direction.mechanical,
    ) / (direction.weights.sum() * direction.space.energy_density_scale)
    assert gradient.dot(direction) == pytest.approx(physical_derivative)


@pytest.mark.parametrize(
    "changed_space",
    [
        replace(_space(), layout_id="other-layout"),
        replace(_space(), metric_id="other-metric"),
        replace(_space(), voxel_weights_id="other-weights"),
        replace(_space(), strain_scale=1.0),
        replace(_space(), energy_density_scale=1.0),
    ],
)
def test_binary_operations_reject_metric_layout_weight_and_scale_mismatch(
    changed_space: EnergyVectorSpace,
) -> None:
    left = _ArrayBlock()
    right = _ArrayBlock(space=changed_space)
    with pytest.raises(ValueError, match="incompatible energy vector spaces"):
        left.dot(right)
    with pytest.raises(ValueError, match="incompatible energy vector spaces"):
        left.copy_from(right)


def test_independent_basis_reconstructs_weighted_projector_and_chain_rule() -> None:
    weights = np.array((1.0, 2.0, 4.0, 3.0))
    seed = np.array(
        (
            (1.0, 0.0),
            (1.0, 1.0),
            (0.0, 1.0),
            (-1.0, 0.5),
        )
    )
    root_w = np.sqrt(weights)
    orthonormal, _ = np.linalg.qr(root_w[:, None] * seed)
    q = orthonormal / root_w[:, None]
    projector = q @ (q.T * weights[None, :])

    basis = independent_compatible_basis(projector, weights=weights)
    np.testing.assert_allclose(
        basis.vectors.T @ (weights[:, None] * basis.vectors),
        np.eye(2),
        atol=2.0e-15,
    )
    np.testing.assert_allclose(
        basis.vectors @ (basis.vectors.T * weights[None, :]),
        projector,
        atol=2.0e-12,
    )
    full_gradient = np.array((0.3, -0.7, 1.2, 0.4))
    direction = np.array((0.6, -0.2))
    lhs = float(np.dot(weights * full_gradient, basis.lift(direction)))
    rhs = float(np.dot(basis.restrict(full_gradient), direction))
    assert lhs == pytest.approx(rhs, abs=2.0e-14)


def test_independent_basis_rejects_nonorthogonal_or_nonfinite_projector() -> None:
    with pytest.raises(ValueError, match="self-adjoint"):
        independent_compatible_basis(np.array(((1.0, 0.2), (0.0, 0.0))))
    with pytest.raises(ValueError, match="idempotent"):
        independent_compatible_basis(np.array(((0.8, 0.0), (0.0, 0.0))))
    with pytest.raises(ValueError, match="finite"):
        independent_compatible_basis(np.array(((1.0, 0.0), (0.0, np.nan))))


@ti.data_oriented
class _ZeroMeanSymmetricProjector:
    def __init__(self, shape: tuple[int, ...], dtype, weights) -> None:
        self.shape = shape
        self.dtype = dtype
        self.weights = weights
        self.mean = ti.Matrix.field(3, 3, dtype, shape=())

    @ti.kernel
    def _mean(self, value: ti.template()):
        self.mean[None] = ti.Matrix.zero(self.dtype, 3, 3)
        ti.loop_config(serialize=True)
        for index in ti.grouped(value):
            self.mean[None] += self.weights[index] * 0.5 * (value[index] + value[index].transpose())
        self.mean[None] /= 4.0

    @ti.kernel
    def _subtract(self, out: ti.template(), value: ti.template()):
        for index in ti.grouped(value):
            out[index] = 0.5 * (value[index] + value[index].transpose()) - self.mean[None]

    def project(self, out, value) -> None:
        self._mean(value)
        self._subtract(out, value)


def _device_space() -> EnergyVectorSpace:
    return EnergyVectorSpace(
        layout_id="wave2-device-grid",
        metric_id="volume_weighted_frobenius_rms_v1",
        voxel_weights_id="wave2-weights-1",
        tensor_convention="symmetric_tensor_3x3",
        strain_scale=2.0,
        energy_density_scale=5.0,
    )


def _device_vector(shape: tuple[int, ...] = (2,)):
    if (
        os.environ.get("NW_WAVE5_TEST_ARCH") == "cuda"
        and ti.lang.impl.current_cfg().arch != ti.cuda
    ):
        pytest.fail("CUDA was requested but Taichi selected another backend")
    mechanical = ti.Matrix.field(3, 3, ti.f64, shape=shape)
    damage = ti.field(ti.f64, shape=shape)
    weights = ti.field(ti.f64, shape=shape)
    weights[0] = 1.0
    weights[1] = 3.0
    projector = _ZeroMeanSymmetricProjector(shape, ti.f64, weights)
    vector = TaichiEnergyBlockVector(
        mechanical,
        damage,
        weights,
        space=_device_space(),
        projector=projector.project,
    )
    return vector, projector


def test_device_mixed_algebra_metric_aliasing_projection_and_bounds() -> None:
    left, _ = _device_vector()
    right, _ = _device_vector()
    left.mechanical[0] = np.array(((1.0, 2.0, 0.0), (2.0, -1.0, 0.0), (0.0, 0.0, 0.5)))
    left.mechanical[1] = np.array(((3.0, -1.0, 0.0), (-1.0, 2.0, 0.5), (0.0, 0.5, -2.0)))
    right.mechanical[0] = np.array(((0.5, 1.0, 0.0), (1.0, 2.0, 0.0), (0.0, 0.0, -1.0)))
    right.mechanical[1] = np.array(((-1.0, 0.5, 0.0), (0.5, 1.0, 1.0), (0.0, 1.0, 0.25)))
    left.damage[0], left.damage[1] = -0.2, 1.4
    right.damage[0], right.damage[1] = 0.5, -0.25

    expected_mechanical = (
        np.sum(np.asarray(left.mechanical[0]) * np.asarray(right.mechanical[0]))
        + 3.0 * np.sum(np.asarray(left.mechanical[1]) * np.asarray(right.mechanical[1]))
    ) / 4.0
    expected_damage = ((-0.2 * 0.5) + 3.0 * (1.4 * -0.25)) / 4.0
    assert left.dot(right) == pytest.approx(expected_mechanical + expected_damage, abs=2.0e-13)

    before = left.dot(left)
    left.axpy(1.0, left)
    assert left.dot(left) == pytest.approx(4.0 * before, abs=2.0e-12)
    left.scale(0.5)
    assert left.rms_norm() == pytest.approx(math.sqrt(before), abs=2.0e-13)

    left.project_mechanics()
    mean = (np.asarray(left.mechanical[0]) + 3.0 * np.asarray(left.mechanical[1])) / 4.0
    np.testing.assert_allclose(mean, 0.0, atol=2.0e-14)
    np.testing.assert_allclose(left.mechanical[0], np.asarray(left.mechanical[0]).T)
    projected = np.asarray(left.mechanical[0]).copy()
    left.project_mechanics()
    np.testing.assert_allclose(left.mechanical[0], projected, atol=2.0e-14)

    lower = ti.field(ti.f64, shape=(2,))
    upper = ti.field(ti.f64, shape=(2,))
    mask = ti.field(ti.i32, shape=(2,))
    lower[0], lower[1] = 0.0, 0.3
    upper[0], upper[1] = 0.8, 1.0
    mask[0], mask[1] = 1, 0
    left.project_damage(lower, upper)
    assert left.damage[0] == pytest.approx(0.0)
    assert left.damage[1] == pytest.approx(1.0)
    left.apply_damage_mask(mask)
    assert left.damage[1] == pytest.approx(0.0)
    assert left.all_finite()


def test_device_vector_nonfinite_is_detected_before_projection_can_hide_it() -> None:
    vector, _ = _device_vector()
    lower = ti.field(ti.f64, shape=(2,))
    upper = ti.field(ti.f64, shape=(2,))
    lower.fill(0.0)
    upper.fill(1.0)
    vector.damage[0] = float("nan")
    assert not vector.all_finite()
    with pytest.raises(ValueError, match="nonfinite"):
        vector.project_damage(lower, upper)
    assert math.isnan(float(vector.damage[0]))


def test_device_operations_reuse_persistent_allocations(monkeypatch: pytest.MonkeyPatch) -> None:
    left, _ = _device_vector()
    right, _ = _device_vector()
    left.dot(right)  # compile and warm every reduction kernel before the guard
    left.block_max_norms()
    left.project_mechanics()

    def fail_allocation(*_args, **_kwargs):
        raise AssertionError("mixed-vector operation allocated a new Taichi field")

    monkeypatch.setattr(ti, "field", fail_allocation)
    left.copy_from(right)
    left.axpy(0.25, right)
    left.scale(2.0)
    left.dot(right)
    left.block_max_norms()
    left.project_mechanics()
