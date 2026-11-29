"""Math module - FFT and tensor operations for Taichi."""

from .fft import FFT3D, FFT3D_specialized
from .fft_pytorch import FFT3D_PyTorch
from .fft_torch import FFT3D_Torch
from .Tensor_Ops import (
    N_inner_product,
    T1_outer_T1,
    T2_ddot_T2,
    T2_dot_T1,
    T2_dot_T2,
    T2_dot_T2t,
    T2_outer_T2,
    T4_contract_T2,
    Tn_times_Tn,
    frobenius_norm,
    tensor_trace,
)

__all__ = [
    "FFT3D",
    "FFT3D_PyTorch",
    "FFT3D_Torch",
    "FFT3D_specialized",
    "N_inner_product",
    "T1_outer_T1",
    "T2_ddot_T2",
    "T2_dot_T1",
    "T2_dot_T2",
    "T2_dot_T2t",
    "T2_outer_T2",
    "T4_contract_T2",
    "Tn_times_Tn",
    "frobenius_norm",
    "tensor_trace",
]
