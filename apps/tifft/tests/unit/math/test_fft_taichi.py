"""Taichi FFT backends: ``FFT3D`` (shifted radix-2) against numpy and round trips,
its bit reversal, and the radix-4 Stockham round trip.
"""

import numpy as np
import pytest
import taichi as ti

from tifft.Math.fft import FFT3D
from tifft.Math.fft_refact import FFT3D_R4Stockham


@pytest.mark.parametrize("dims", [(8, 8, 8), (16, 8, 16)])
def test_fft3d_matches_shifted_numpy_and_roundtrips(dims):
    """Forward = ifftshift(fftn(ifftshift(x))); forward then inverse recovers x."""
    fft_solver = FFT3D(dims)
    rng = np.random.default_rng(3)
    re = rng.random(dims)
    im = rng.random(dims)
    data_real = ti.field(dtype=ti.f64, shape=dims)
    data_imag = ti.field(dtype=ti.f64, shape=dims)
    data_real.from_numpy(re)
    data_imag.from_numpy(im)

    fft_solver.fft3d(data_real, data_imag, -1)
    expected = np.fft.ifftshift(np.fft.fftn(np.fft.ifftshift(re + 1j * im)))
    assert np.allclose(expected.real, data_real.to_numpy())
    assert np.allclose(expected.imag, data_imag.to_numpy())

    fft_solver.fft3d(data_real, data_imag, 1)
    assert np.allclose(re, data_real.to_numpy())
    assert np.allclose(im, data_imag.to_numpy())


@pytest.mark.parametrize("dims", [(8, 8, 8), (16, 8, 16)])
def test_fft_tensor_roundtrip(dims):
    fft_solver = FFT3D(dims)
    rng = np.random.default_rng(4)
    re = rng.random((*dims, 3, 3))
    im = rng.random((*dims, 3, 3))
    tensor_real = ti.Matrix.field(3, 3, dtype=ti.f64, shape=dims)
    tensor_imag = ti.Matrix.field(3, 3, dtype=ti.f64, shape=dims)
    tensor_real.from_numpy(re)
    tensor_imag.from_numpy(im)
    fft_solver.fft_tensor(tensor_real, tensor_imag)
    fft_solver.ifft_tensor(tensor_real, tensor_imag)
    assert np.allclose(re, tensor_real.to_numpy())
    assert np.allclose(im, tensor_imag.to_numpy())


def test_bit_reverse_matches_reference_for_powers_of_two():
    def py_bit_reverse(index, n):
        result = 0
        for k in range(n.bit_length() - 1):
            result = (result << 1) | ((index >> k) & 1)
        return result

    for n in [2, 4, 8, 16, 32]:
        fft = FFT3D((n, n, n))
        out = ti.field(dtype=ti.i32, shape=(n,))

        @ti.kernel
        def run(size: ti.i32):
            for i in range(size):
                out[i] = fft.bit_reverse(i, size)

        run(n)
        assert [out[i] for i in range(n)] == [py_bit_reverse(i, n) for i in range(n)]


def test_r4_stockham_roundtrip():
    """Single-stage (N=4) path; ``dc_centered=True`` so the inverse modulation cancels."""
    dims = (4, 4, 4)
    fft = FFT3D_R4Stockham(dims=dims, dtype=ti.f64, dc_centered=True)
    data = np.random.default_rng(42).standard_normal((*dims, 2))
    fld = ti.field(dtype=ti.types.vector(2, ti.f64), shape=dims)
    fld.from_numpy(data)
    fft.fft3d(fld)
    fft.ifft3d(fld)
    assert float(np.max(np.abs(fld.to_numpy() - data))) < 1e-10


def test_r4_stockham_radix2_axis_matches_numpy_and_roundtrips():
    """A size-2 y axis takes the radix-2 stage; forward = fftn, then round trip."""
    dims = (4, 2, 4)
    data = np.random.default_rng(99).standard_normal((*dims, 2))
    fld = ti.field(dtype=ti.types.vector(2, ti.f64), shape=dims)

    fld.from_numpy(data)
    FFT3D_R4Stockham(dims=dims, dtype=ti.f64, dc_centered=False).fft3d(fld)
    out = fld.to_numpy()
    expected = np.fft.fftn(data[..., 0] + 1j * data[..., 1])
    assert float(np.max(np.abs(out[..., 0] + 1j * out[..., 1] - expected))) < 1e-10

    fld.from_numpy(data)
    fft = FFT3D_R4Stockham(dims=dims, dtype=ti.f64, dc_centered=True)
    fft.fft3d(fld)
    fft.ifft3d(fld)
    assert float(np.max(np.abs(fld.to_numpy() - data))) < 1e-10
