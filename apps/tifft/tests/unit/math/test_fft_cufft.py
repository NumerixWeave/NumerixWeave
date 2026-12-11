"""Numerical and lifecycle checks for direct cuFFT on the rest of TiFFT's CUDA layouts."""

import numpy as np
import pytest
import torch

from tifft.Math.fft_cufft import FFT3D_CuFFT
from tifft.Math.fft_pytorch import FFT3D_PyTorch


@pytest.mark.gpu
@pytest.mark.parametrize("dims", [(6, 5, 4), (5, 4, 7)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cuda_cufft_matches_numpy_without_torch_fft(require_cufft, dims, dtype, monkeypatch):
    rng = np.random.default_rng(24)
    a = torch.as_tensor(rng.normal(size=(*dims, 3, 3)), dtype=dtype, device="cuda")
    b = torch.as_tensor(rng.normal(size=a.shape), dtype=dtype, device="cuda")
    ah, bh = a.cpu().numpy(), b.cpu().numpy()
    ref = np.fft.fftn(ah + 1j * bh, axes=(0, 1, 2))
    tol = 2e-5 if dtype == torch.float32 else 2e-12

    def refuse(*args, **kwargs):
        pytest.fail("cuFFT called the legacy Torch FFT")

    monkeypatch.setattr(FFT3D_PyTorch, "_do_fft", staticmethod(refuse))
    monkeypatch.setattr(torch.fft, "fftn", refuse)
    monkeypatch.setattr(torch.fft, "ifftn", refuse)
    fft = FFT3D_CuFFT(dims, a.device, dtype)
    try:
        ar, br = a.clone(), b.clone()
        fft.fft_tensor(ar, br)
        np.testing.assert_allclose(
            ar.cpu().numpy() + 1j * br.cpu().numpy(), ref, rtol=tol, atol=tol
        )
        fft.ifft_tensor(ar, br)
        torch.testing.assert_close(ar, a, rtol=tol, atol=tol)
        torch.testing.assert_close(br, b, rtol=tol, atol=tol)
        fft.fft3d(ar, br, component=(0, 2))
        np.testing.assert_allclose(
            ar[..., 0, 2].cpu().numpy() + 1j * br[..., 0, 2].cpu().numpy(),
            ref[..., 0, 2],
            rtol=tol,
            atol=tol,
        )
        torch.testing.assert_close(ar[..., 1:, :], a[..., 1:, :], rtol=tol, atol=tol)
        c = torch.complex(a[..., 0, :], b[..., 0, :])
        z = fft.transform_complex(c)
        # Follow-up transform with the same plan must not overwrite the first result.
        value = fft.transform_complex(z, inverse=True)
        torch.testing.assert_close(value, c, rtol=tol, atol=tol)
        np.testing.assert_allclose(z.cpu().numpy(), ref[..., 0, :], rtol=tol, atol=tol)
        first = fft.transform_complex(a[..., 0, :])
        np.testing.assert_allclose(
            first.cpu().numpy(), np.fft.fftn(ah[..., 0, :], axes=(0, 1, 2)), rtol=tol, atol=tol
        )
        assert fft.calls == 6
    finally:
        fft.close()
    assert not fft._plans


@pytest.mark.gpu
def test_cuda_cufft_matches_spectral_displacement_and_phase_gradient(require_cufft, monkeypatch):
    """Cover consumers that used to bypass the configured FFT backend."""
    import taichi as ti

    from tifft.Operators.matched_green import MatchedGreenOperator
    from tifft.Operators.mechanical_discretization import MechanicalDiscretization
    from tifft.Sim_managers.wiring.sim_data_bridge import SimDataBridge

    ti.reset()
    ti.init(arch=ti.cuda, default_fp=ti.f64, enable_fallback=False, fast_math=False)
    dims = (5, 4, 7)
    spacing = (0.1, 0.2, 0.3)
    fft = FFT3D_CuFFT(dims, "cuda", torch.float64)
    rng = np.random.default_rng(45)
    u = torch.as_tensor(rng.normal(size=(*dims, 3)), dtype=torch.float64, device="cuda")
    h = torch.as_tensor(rng.normal(size=(*dims, 3, 3)), dtype=torch.float64, device="cuda")
    phi = rng.normal(size=dims)
    base = MechanicalDiscretization(dims, spacing, "fd", nyquist_policy="native", device="cuda")
    direct = MechanicalDiscretization(
        dims, spacing, "fd", nyquist_policy="native", device="cuda", fft_backend=fft
    )

    def results(discretization):
        return (
            discretization.gradient(torch.empty_like(h), u),
            discretization.gradient_adjoint(torch.empty_like(u), h),
            discretization.project_unknown(torch.empty_like(u), u),
            MatchedGreenOperator(discretization).apply_G_H(torch.empty_like(h), h),
        )

    expected = results(base)
    phase = [
        SimDataBridge._standard_phase_gradient(phi, spacing, nyquist_plane=plane)
        for plane in (False, True)
    ]

    def refuse(*args, **kwargs):
        pytest.fail("cuFFT path called a legacy FFT implementation")

    monkeypatch.setattr(torch.fft, "fftn", refuse)
    monkeypatch.setattr(torch.fft, "ifftn", refuse)
    monkeypatch.setattr(np.fft, "fftn", refuse)
    monkeypatch.setattr(np.fft, "ifftn", refuse)
    try:
        actual = results(direct)
        for x, y in zip(actual, expected, strict=True):
            torch.testing.assert_close(x, y, rtol=1e-11, atol=1e-11)
        for expected_phase, plane in zip(phase, (False, True), strict=True):
            actual_phase = SimDataBridge._standard_phase_gradient(
                phi, spacing, nyquist_plane=plane, fft_backend=fft
            )
            np.testing.assert_allclose(actual_phase, expected_phase, rtol=1e-11, atol=1e-11)
        assert fft.calls > 8
    finally:
        fft.close()
