"""GPU->CPU transfer warnings for hot paths: :class:`GPUCPUFallbackWarning`, :func:`warn_gpu_cpu_fallback`.

The default ``warnings`` filter shows each call site once per session; silence with
``warnings.filterwarnings("ignore", category=GPUCPUFallbackWarning)``.
"""

from __future__ import annotations

import warnings


class GPUCPUFallbackWarning(UserWarning):
    """Warning emitted when a GPU->CPU data transfer occurs in a hot path."""


def warn_gpu_cpu_fallback(hot_path: str, operation: str, stacklevel: int = 2) -> None:
    """Emit a ``GPUCPUFallbackWarning`` naming the hot path and the transferring operation."""
    msg = (
        f"GPU->CPU fallback: {operation} called in {hot_path} — "
        "consider keeping data on GPU device to avoid PCIe round-trips"
    )
    warnings.warn(msg, GPUCPUFallbackWarning, stacklevel=stacklevel)
