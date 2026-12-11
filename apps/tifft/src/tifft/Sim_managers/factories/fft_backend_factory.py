"""Build the configured tensor FFT. Automatic field-route selection belongs to the manager."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from tifft.Math.fft import FFT3D
from tifft.Math.fft_pytorch import FFT3D_PyTorch
from tifft.Sim_managers.config.schema import FFTSolverConfig, resolve_torch_device


@dataclass(frozen=True)
class FFTBackend:
    """Uniform tensor FFT interface. ``backend_name`` identifies the implementation in use."""

    backend_name: str
    backend_obj: Any

    def forward(self, real: Any, imag: Any) -> None:
        """Forward FFT in-place over the 3×3 tensor field (real / imag)."""
        self.backend_obj.fft_tensor(real, imag)

    def backward(self, real: Any, imag: Any) -> None:
        """Inverse FFT in-place over the 3×3 tensor field (real / imag)."""
        self.backend_obj.ifft_tensor(real, imag)


class FFTBackendFactory:
    """Construct the tensor backend for the requested device and precision."""

    @staticmethod
    def build(
        cfg: FFTSolverConfig,
        dims: tuple[int, int, int],
        ti_type: str = "f64",
        torch_device: str | None = None,
    ) -> FFTBackend:
        """Build the backend; ``ti_type`` sets the Torch dtype (f32 -> complex64, f64 -> complex128).

        ``torch_device`` (``'auto'``/None, ``'cuda'``, ``'mps'``, ``'cpu'``) goes through
        ``resolve_torch_device``: auto picks cuda -> mps -> cpu for f32 and cuda -> cpu for f64.

        Raises:
            ValueError: an explicit cuda/mps device is unavailable, or ``'mps'`` with f64.
        """
        if cfg.backend in ("auto", "pytorch", "cufft"):
            import torch

            torch_dtype = torch.float32 if ti_type == "f32" else torch.float64
            # Resolve here too so direct callers never hand 'auto' to torch.device; MPS has no complex128,
            # so explicit 'mps' + f64 is rejected (see lesson L019).
            requested_device = "auto" if torch_device is None else torch_device
            device_str = resolve_torch_device(requested_device, allow_mps=(ti_type == "f32"))
            if device_str == "mps" and ti_type != "f32":
                raise ValueError(
                    "torch_device='mps' is incompatible with ti_type='f64': MPS "
                    "provides complex64 only, not the complex128 that f64 FFTs "
                    "require. Use ti_type='f32' for MPS, or torch_device='cpu' / "
                    "'auto' for f64."
                )
            if cfg.backend == "cufft":
                if device_str != "cuda":
                    raise ValueError("solver.fft.backend='cufft' requires a CUDA tensor device")
                from tifft.Math.fft_cufft import FFT3D_CuFFT

                return FFTBackend("cufft", FFT3D_CuFFT(dims, device=device_str, dtype=torch_dtype))
            return FFTBackend(
                backend_name="pytorch",
                backend_obj=FFT3D_PyTorch(dims=dims, dtype=torch_dtype, device=device_str),
            )
        if cfg.backend == "taichi_f64":
            return FFTBackend(
                backend_name="taichi_f64",
                backend_obj=FFT3D(dims=dims),
            )
        raise ValueError(
            f"Unsupported FFT backend {cfg.backend!r}; expected 'auto', 'pytorch', 'taichi_f64', or 'cufft'."
        )
