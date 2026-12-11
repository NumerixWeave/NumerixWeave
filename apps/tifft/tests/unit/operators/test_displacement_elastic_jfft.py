"""Correctness tests for the displacement J-FFT operator and preconditioners."""

from __future__ import annotations

import gc
import math
from types import SimpleNamespace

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


@pytest.mark.gpu
@pytest.mark.parametrize("dims", [(4, 4, 6), (5, 4, 7)])
@pytest.mark.parametrize("fp32", [False, True], ids=["f64", "f32"])
def test_field_cufft_displacement_green_matches_legacy_inverse(
    require_cufft, dims, monkeypatch, fp32
):
    from tifft.PreCond import Eps_hom

    taichi_dtype = ti.f32 if fp32 else ti.f64
    torch_dtype = torch.float32 if fp32 else torch.float64
    atol = 2e-6 if fp32 else 2e-12
    rtol = 2e-5 if fp32 else 2e-12
    ti.reset()
    ti.init(arch=ti.cuda, default_fp=taichi_dtype, enable_fallback=False, fast_math=False)
    C = np.diag([19.0, 23.0, 31.0, 8.0, 12.0, 16.0])
    stiffness = np.broadcast_to(C, (*dims, 6, 6)).copy()
    operator = DisplacementElasticJFFT(
        dims=dims,
        spacing=(0.25, 0.3, 0.5),
        stiffness_p2=stiffness,
        fft_backend=FFT3D_PyTorch(dims, device="cuda", dtype=torch_dtype),
        dtype=taichi_dtype,
    )
    green = _green(operator)
    source = _zero_mean_random(dims, seed=19).to("cuda", dtype=torch_dtype)
    rhs = torch.empty_like(source)
    control = torch.empty_like(source)
    operator.apply_torch(rhs, source)
    green.apply_tensor(control, rhs)
    v = ti.Vector.field(3, taichi_dtype, shape=dims)
    u = ti.Vector.field(3, taichi_dtype, shape=dims)
    v.from_numpy(rhs.cpu().numpy())

    def refuse(*args, **kwargs):
        pytest.fail("field-native JFFT Green called a CUDA tensor adapter or Torch FFT")

    monkeypatch.setattr(Eps_hom, "_copy_vector_field_to_ndarray", refuse)
    monkeypatch.setattr(Eps_hom, "_copy_ndarray_to_vector_field", refuse)
    monkeypatch.setattr(torch.fft, "fftn", refuse)
    monkeypatch.setattr(torch.fft, "ifftn", refuse)
    green.enable_field_fft()
    try:
        green.apply(u, v)
        np.testing.assert_allclose(u.to_numpy(), control.cpu().numpy(), rtol=rtol, atol=atol)
        np.testing.assert_allclose(
            u.to_numpy(), source.cpu().numpy(), rtol=max(rtol, 1e-10), atol=max(atol, 1e-10)
        )
        assert green.field_apply_calls == 1
    finally:
        green.close_field_fft()


@pytest.mark.gpu
def test_field_jfft_stencil_matches_tensor_oracle_with_heterogeneous_damage(
    require_cufft, monkeypatch
):
    from tifft.Operators import DisplacementElastic as legacy

    ti.reset()
    ti.init(arch=ti.cuda, default_fp=ti.f64, enable_fallback=False, fast_math=False)
    dims = (4, 5, 6)
    C = isotropic_pattern2(7.0, 3.0)
    stiffness = np.broadcast_to(C, (*dims, 6, 6)).copy()
    stiffness[2:] *= 1.7
    operator = DisplacementElasticJFFT(
        dims=dims,
        spacing=(0.21, 0.3, 0.55),
        stiffness_p2=stiffness,
        fft_backend=FFT3D_PyTorch(dims, device="cuda", dtype=torch.float64),
        dtype=ti.f64,
    )
    u = _zero_mean_random(dims, 31).to("cuda")
    oracle = torch.empty_like(u)
    macro_rhs = torch.empty_like(u)
    g = np.linspace(0.3, 1.0, math.prod(dims)).reshape(dims)
    operator.set_damage_scale(g)
    macro = np.array([[0.1, 0.07, -0.02], [0.07, -0.01, -0.04], [-0.02, -0.04, 0.02]])
    operator.apply_torch(oracle, u)
    operator.rhs_from_macro_strain_torch(macro_rhs, macro)
    e, s = [v.cpu().numpy().copy() for v in operator.state_tensors(u, macro)]
    src = ti.Vector.field(3, ti.f64, shape=dims)
    out = ti.Vector.field(3, ti.f64, shape=dims)
    src.from_numpy(u.cpu().numpy())
    energy = operator.energy(src, macro)

    def refuse(*args, **kwargs):
        pytest.fail("native displacement stencil called a tensor field adapter")

    for name in (
        "_copy_vector_field_to_ndarray",
        "_copy_ndarray_to_vector_field",
        "_copy_ndarray_to_matrix_field",
    ):
        monkeypatch.setattr(legacy, name, refuse)
    operator.enable_field_stencil()
    try:
        operator.apply(out, src)
        np.testing.assert_allclose(out.to_numpy(), oracle.cpu().numpy(), rtol=1e-12, atol=1e-10)
        operator.rhs_from_macro_strain(out, macro)
        np.testing.assert_allclose(out.to_numpy(), macro_rhs.cpu().numpy(), rtol=1e-12, atol=1e-11)
        sd = SimpleNamespace(
            strain=ti.Matrix.field(3, 3, ti.f64, shape=dims),
            stress=ti.Matrix.field(3, 3, ti.f64, shape=dims),
            strain_nr=ti.Matrix.field(3, 3, ti.f64, shape=dims),
            staggered=True,
        )
        operator.commit_to_sim_data(sd, src, macro)
        np.testing.assert_allclose(sd.strain.to_numpy(), e, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(sd.strain_nr.to_numpy(), e, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(sd.stress.to_numpy(), s, rtol=1e-12, atol=1e-11)
        assert operator.energy(src, macro) == pytest.approx(energy, rel=1e-12)
    finally:
        operator.close_field_stencil()


@pytest.mark.gpu
@pytest.mark.parametrize("fp32", [False, True], ids=["f64", "f32"])
def test_field_jfft_green_jacobi_matches_tensor_oracle(require_cufft, monkeypatch, fp32):
    from tifft.Operators import DisplacementElastic as legacy
    from tifft.PreCond import Eps_hom, Eps_hom_damage

    taichi_dtype = ti.f32 if fp32 else ti.f64
    torch_dtype = torch.float32 if fp32 else torch.float64
    atol = 2e-6 if fp32 else 2e-12
    rtol = 2e-5 if fp32 else 2e-12
    ti.reset()
    ti.init(arch=ti.cuda, default_fp=taichi_dtype, enable_fallback=False, fast_math=False)
    dims = (4, 6, 4)
    C = isotropic_pattern2(7.0, 3.0)
    stiffness = np.broadcast_to(C, (*dims, 6, 6)).copy()
    stiffness[2:] *= 1.7
    operator = DisplacementElasticJFFT(
        dims=dims,
        spacing=(0.22, 0.34, 0.56),
        stiffness_p2=stiffness,
        fft_backend=FFT3D_PyTorch(dims, device="cuda", dtype=torch_dtype),
        dtype=taichi_dtype,
    )
    operator.set_damage_scale(np.linspace(0.4, 1.0, math.prod(dims)).reshape(dims))
    green = _green(operator)
    layout = Layout(ndim=3, dims=dims, kind="vector", vec_dim=3)
    pc = DamageAwareJFFTPreconditioner(layout, operator, green)
    pc.assemble()
    expected_diagonal = pc.diagonal.cpu().numpy().copy()
    u = _zero_mean_random(dims, 15).to("cuda", dtype=torch_dtype)
    expected = torch.empty_like(u)
    pc.apply_tensor(expected, u)
    source = ti.Vector.field(3, taichi_dtype, shape=dims)
    result = ti.Vector.field(3, taichi_dtype, shape=dims)
    source.from_numpy(u.cpu().numpy())

    def refuse(*args, **kwargs):
        pytest.fail("field-native JFFT Green–Jacobi used the tensor stencil, adapter, or FFT")

    operator.enable_field_stencil()
    green.enable_field_fft()
    pc.enable_field_path()
    try:
        with monkeypatch.context() as guard:
            for m in (legacy, Eps_hom, Eps_hom_damage):
                guard.setattr(m, "_copy_vector_field_to_ndarray", refuse)
                guard.setattr(m, "_copy_ndarray_to_vector_field", refuse)
            guard.setattr(operator, "apply_torch", refuse)
            guard.setattr(torch.fft, "fftn", refuse)
            guard.setattr(torch.fft, "ifftn", refuse)
            pc.assemble()
            np.testing.assert_allclose(
                pc._field_diagonal.to_numpy(), expected_diagonal, rtol=rtol, atol=atol
            )
            pc.apply(result, source)
            np.testing.assert_allclose(
                result.to_numpy(), expected.cpu().numpy(), rtol=max(rtol, 1e-11), atol=atol
            )
            assert operator.field_apply_calls == 24
            assert pc.field_apply_calls == green.field_apply_calls == 1
    finally:
        pc.close_field_path()
        green.close_field_fft()
        operator.close_field_stencil()
