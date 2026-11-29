"""PyTorch FFT backend on split real/imaginary ``(nx, ny, nz, ...)`` tensors.

Plain ``fftn``/``ifftn`` in natural ordering (DC at bin 0); no fftshift.
"""

import torch


class FFT3D_PyTorch:
    """FFT backend operating in place on PyTorch tensors (CPU, CUDA or MPS)."""

    def __init__(self, dims, device=None, dtype=None):
        self.dims = dims
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        self.dtype = dtype if dtype is not None else torch.float64

    def fft3d(self, real_arr, imag_arr, inverse=-1, component=None):
        """In-place 3-D FFT (``inverse=-1``) or IFFT (``inverse=1``) of split tensors.

        ``component`` = ``(i, j)`` or ``i`` transforms one component; ``None`` the whole array.
        """
        if inverse not in (-1, 1):
            raise ValueError(f"inverse must be -1 (forward) or 1 (inverse), got {inverse}")
        v_real, v_imag = self._select_component(real_arr, imag_arr, component)
        result = self._do_fft(v_real, v_imag, inverse)

        if component is not None:
            v_real[:] = result.real
            v_imag[:] = result.imag
        else:
            real_arr.copy_(result.real)
            imag_arr.copy_(result.imag)

    def ifft3d(self, real_arr, imag_arr, component=None):
        self.fft3d(real_arr, imag_arr, inverse=1, component=component)

    def fft_tensor(self, real_arr, imag_arr):
        self.fft3d(real_arr, imag_arr, inverse=-1, component=None)

    def ifft_tensor(self, real_arr, imag_arr):
        self.fft3d(real_arr, imag_arr, inverse=1, component=None)

    @staticmethod
    def _do_fft(view_real, view_imag, inverse):
        """Plain ``fftn``/``ifftn``; bin ``I`` holds wavenumber ``Frequencies.get_q(I)``.

        A doubled ``ifftshift`` would roll odd grids by ``N-1``; natural ordering is parity-robust.
        """
        c = torch.complex(view_real, view_imag)
        dims = (0, 1, 2)
        if c.device.type == "mps":
            # MPS FFTs only the trailing axes; see lesson L249
            c = c.movedim(dims, (-3, -2, -1))
            c = (
                torch.fft.fftn(c, dim=(-3, -2, -1))
                if inverse == -1
                else torch.fft.ifftn(c, dim=(-3, -2, -1))
            )
            c = c.movedim((-3, -2, -1), dims)
        else:
            c = torch.fft.fftn(c, dim=dims) if inverse == -1 else torch.fft.ifftn(c, dim=dims)
        return c

    @staticmethod
    def _select_component(t_real, t_imag, component):
        """Return views for the requested component, or full arrays."""
        if component is None:
            return t_real, t_imag
        if isinstance(component, tuple):
            return (
                t_real[..., component[0], component[1]],
                t_imag[..., component[0], component[1]],
            )
        return t_real[..., component], t_imag[..., component]
