"""Correctness tests for the displacement J-FFT operator and preconditioners."""

from __future__ import annotations

import gc

import numpy as np
import pytest
import taichi as ti
import torch

from tifft.Math.fft_pytorch import FFT3D_PyTorch
from tifft.Operators.DisplacementElastic import (
    DisplacementElasticJFFT,
    isotropic_pattern2,
)
from tifft.PreCond.Eps_hom import HomogeneousElasticGreenPreconditioner
from tifft.PreCond.Eps_hom_damage import DamageAwareJFFTPreconditioner
from tisolvers.utils.layout import Layout


@pytest.fixture(scope="module", autouse=True)
def _taichi_cpu() -> None:
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, kernel_profiler=False)


def _operator(C: np.ndarray, dims: tuple[int, int, int] = (8, 8, 8)):
    stiffness = np.broadcast_to(C, (*dims, 6, 6)).copy()
    fft = FFT3D_PyTorch(dims, device="cpu", dtype=torch.float64)
    return DisplacementElasticJFFT(
        dims=dims,
        spacing=(1.0, 1.0, 1.0),
        stiffness_p2=stiffness,
        fft_backend=fft,
        dtype=ti.f64,
    )


def _zero_mean_random(dims: tuple[int, int, int], seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    value = torch.randn((*dims, 3), generator=generator, dtype=torch.float64)
    return value - value.mean(dim=(0, 1, 2), keepdim=True)


def _green(operator: DisplacementElasticJFFT):
    layout = Layout(ndim=3, dims=operator.dims, kind="vector", vec_dim=3)
    return HomogeneousElasticGreenPreconditioner.from_operator(
        layout=layout,
        operator=operator,
        reference_mode="intact_mean",
        relative_regularization=1.0e-12,
    )


def test_homogeneous_isotropic_green_inverse_exactness() -> None:
    """Verify the Green inverse for homogeneous isotropic elasticity."""
    operator = _operator(isotropic_pattern2(7.0, 3.0))
    green = _green(operator)
    displacement = _zero_mean_random(operator.dims, seed=11)
    rhs = torch.empty_like(displacement)
    recovered = torch.empty_like(displacement)

    operator.apply_torch(rhs, displacement)
    green.apply_tensor(recovered, rhs)

    relative_error = torch.linalg.vector_norm(recovered - displacement) / torch.linalg.vector_norm(
        displacement
    )
    assert float(relative_error) <= 1.0e-10
    assert float(recovered.mean(dim=(0, 1, 2)).abs().max()) <= 1.0e-12


def test_homogeneous_anisotropic_green_inverse_exactness() -> None:
    """Catch acoustic-index and tensorial-shear convention errors."""
    C = np.diag([19.0, 23.0, 31.0, 8.0, 12.0, 16.0])
    operator = _operator(C)
    green = _green(operator)
    displacement = _zero_mean_random(operator.dims, seed=22)
    rhs = torch.empty_like(displacement)
    recovered = torch.empty_like(displacement)

    operator.apply_torch(rhs, displacement)
    green.apply_tensor(recovered, rhs)

    relative_error = torch.linalg.vector_norm(recovered - displacement) / torch.linalg.vector_norm(
        displacement
    )
    assert float(relative_error) <= 1.0e-10


def test_operator_symmetry_and_rigid_translation_nullspace() -> None:
    """Establish the symmetry and nullspace required by CG."""
    operator = _operator(isotropic_pattern2(5.0, 2.0), dims=(4, 4, 4))
    x = _zero_mean_random(operator.dims, seed=33)
    y = _zero_mean_random(operator.dims, seed=44)
    Kx = torch.empty_like(x)
    Ky = torch.empty_like(y)
    operator.apply_torch(Kx, x)
    operator.apply_torch(Ky, y)

    xKy = torch.sum(x * Ky)
    yKx = torch.sum(y * Kx)
    defect = torch.abs(xKy - yKx) / max(abs(float(xKy)), abs(float(yKx)), 1.0)
    assert float(defect) <= 1.0e-10
    assert float(torch.sum(x * Kx)) > 0.0

    constant = torch.full_like(x, 2.75)
    response = torch.empty_like(constant)
    operator.apply_torch(response, constant)
    assert float(torch.linalg.vector_norm(response)) <= 1.0e-12


def test_discrete_energy_identity() -> None:
    """Verify the operator is the derivative of its elastic energy."""
    operator = _operator(isotropic_pattern2(9.0, 4.0), dims=(4, 4, 4))
    displacement = _zero_mean_random(operator.dims, seed=55)
    response = torch.empty_like(displacement)
    operator.apply_torch(response, displacement)
    lhs = float(torch.sum(displacement * response))

    field = ti.Vector.field(3, dtype=ti.f64, shape=operator.dims)
    field.from_numpy(displacement.numpy())
    twice_energy = 2.0 * operator.energy(field)

    assert twice_energy == pytest.approx(lhs, rel=1.0e-12, abs=1.0e-12)


def test_green_jacobi_diagonal_is_exact() -> None:
    """Verify the 24-action parity coloring assembles diag(K_phi)."""
    dims = (4, 4, 4)
    operator = _operator(isotropic_pattern2(6.0, 2.5), dims=dims)
    damage = torch.linspace(0.2, 1.0, int(np.prod(dims)), dtype=torch.float64).reshape(dims)
    operator.set_damage_scale(damage)
    green = _green(operator)
    layout = Layout(ndim=3, dims=dims, kind="vector", vec_dim=3)
    preconditioner = DamageAwareJFFTPreconditioner(layout, operator, green)
    preconditioner.assemble()

    for index in ((0, 0, 0, 0), (1, 2, 3, 1), (3, 3, 2, 2)):
        impulse = torch.zeros((*dims, 3), dtype=torch.float64)
        impulse[index] = 1.0
        response = torch.empty_like(impulse)
        operator.apply_torch(response, impulse)
        assert float(preconditioner.diagonal[index]) == pytest.approx(
            float(response[index]), rel=1.0e-13, abs=1.0e-13
        )


def test_green_jacobi_preconditioner_is_symmetric() -> None:
    """Verify the symmetric Jacobi-Green-Jacobi PCG composition."""
    dims = (4, 4, 4)
    operator = _operator(isotropic_pattern2(8.0, 3.0), dims=dims)
    damage = torch.linspace(0.35, 1.0, int(np.prod(dims)), dtype=torch.float64).reshape(dims)
    operator.set_damage_scale(damage)
    green = _green(operator)
    layout = Layout(ndim=3, dims=dims, kind="vector", vec_dim=3)
    preconditioner = DamageAwareJFFTPreconditioner(layout, operator, green)
    preconditioner.assemble()
    x = _zero_mean_random(dims, seed=66)
    y = _zero_mean_random(dims, seed=77)
    Minv_x = torch.empty_like(x)
    Minv_y = torch.empty_like(y)

    preconditioner.apply_tensor(Minv_x, x)
    preconditioner.apply_tensor(Minv_y, y)

    xMy = torch.sum(x * Minv_y)
    yMx = torch.sum(y * Minv_x)
    defect = torch.abs(xMy - yMx) / max(abs(float(xMy)), abs(float(yMx)), 1.0)
    assert float(defect) <= 1.0e-10
