"""``FFT3D_PyTorch``: forward transform, round trips on scalar and 3x3-component
tensors, per-component isolation, argument validation, and the MPS layout.
"""

import numpy as np
import pytest
import torch

from tifft.Math.fft_pytorch import FFT3D_PyTorch
from tifft.Math.fft_torch import FFT3D_Torch

DIMS = (8, 8, 8)


def _random(shape, seed):
    rng = np.random.default_rng(seed)
    return rng.random(shape), rng.random(shape)


def test_legacy_name_is_the_same_backend():
    assert FFT3D_Torch is FFT3D_PyTorch


def test_forward_matches_numpy_fftn():
    fft = FFT3D_PyTorch(DIMS, device="cpu")
    re, im = _random(DIMS, 7)
    real = torch.from_numpy(re.copy())
    imag = torch.from_numpy(im.copy())
    fft.fft3d(real, imag, inverse=-1)
    expected = np.fft.fftn(re + 1j * im)
    np.testing.assert_allclose(real.numpy() + 1j * imag.numpy(), expected, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("dims", [(8, 8, 8), (9, 7, 9)])
def test_scalar_roundtrip(dims):
    fft = FFT3D_PyTorch(dims, device="cpu")
    re, im = _random(dims, 42)
    real = torch.from_numpy(re.copy())
    imag = torch.from_numpy(im.copy())
    fft.fft3d(real, imag, inverse=-1)
    fft.fft3d(real, imag, inverse=1)
    np.testing.assert_allclose(real.numpy(), re, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(imag.numpy(), im, rtol=1e-10, atol=1e-12)


def test_tensor_roundtrip_and_fft_tensor_equals_fft3d_all_components():
    re, im = _random((*DIMS, 3, 3), 7)
    fft = FFT3D_PyTorch(DIMS, device="cpu")

    r1, i1 = torch.from_numpy(re.copy()), torch.from_numpy(im.copy())
    fft.fft_tensor(r1, i1)
    r2, i2 = torch.from_numpy(re.copy()), torch.from_numpy(im.copy())
    fft.fft3d(r2, i2, inverse=-1, component=None)
    np.testing.assert_allclose(r1.numpy(), r2.numpy(), rtol=1e-14)
    np.testing.assert_allclose(i1.numpy(), i2.numpy(), rtol=1e-14)

    fft.ifft_tensor(r1, i1)
    np.testing.assert_allclose(r1.numpy(), re, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(i1.numpy(), im, rtol=1e-10, atol=1e-12)


def test_component_roundtrip_leaves_other_components_untouched():
    fft = FFT3D_PyTorch(DIMS, device="cpu")
    re, im = _random((*DIMS, 3, 3), 99)
    real = torch.from_numpy(re.copy())
    imag = torch.from_numpy(im.copy())

    fft.fft3d(real, imag, inverse=-1, component=(0, 0))
    r = real.numpy()
    assert not np.allclose(r[..., 0, 0], re[..., 0, 0])
    np.testing.assert_allclose(r[..., 1, 1], re[..., 1, 1])
    np.testing.assert_allclose(r[..., 0, 1], re[..., 0, 1])

    fft.fft3d(real, imag, inverse=1, component=(0, 0))
    np.testing.assert_allclose(real.numpy(), re, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(imag.numpy(), im, rtol=1e-10, atol=1e-12)


def test_invalid_inverse_rejected():
    fft = FFT3D_PyTorch(DIMS, device="cpu")
    real = torch.randn(DIMS, dtype=torch.float64)
    imag = torch.randn(DIMS, dtype=torch.float64)
    with pytest.raises(ValueError, match="inverse must be -1"):
        fft.fft3d(real, imag, inverse=0)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple MPS unavailable")
@pytest.mark.parametrize("components", [(), (3,), (3, 3)])
def test_mps_spatial_fft_matches_cpu_and_roundtrips(components):
    """Spatial axes precede one or two component axes on MPS too."""
    shape = (3, 4, 5, *components)
    generator = torch.Generator().manual_seed(21)
    real_cpu = torch.randn(shape, generator=generator)
    imag_cpu = torch.randn(shape, generator=generator)
    real = real_cpu.to("mps")
    imag = imag_cpu.to("mps")
    fft = FFT3D_PyTorch((3, 4, 5), device="mps", dtype=torch.float32)
    expected = torch.fft.fftn(torch.complex(real_cpu, imag_cpu), dim=(0, 1, 2))
    fft.fft3d(real, imag)
    torch.testing.assert_close(
        torch.complex(real.cpu(), imag.cpu()), expected, rtol=1e-5, atol=1e-5
    )
    fft.ifft3d(real, imag)
    torch.testing.assert_close(real.cpu(), real_cpu, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(imag.cpu(), imag_cpu, rtol=1e-5, atol=1e-6)
