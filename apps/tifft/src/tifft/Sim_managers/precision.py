"""Runtime precision invariant for the unified simulation manager.

``assert_precision_invariant`` checks that ``optimization.ti_type``, ``SimData.default_fp`` and the
FFT backend dtype agree, and rejects MPS with f64 (MPS has complex64 only).
"""

from __future__ import annotations

from typing import Any

import taichi as ti

_TI_TYPE_TO_TAICHI: dict[str, ti.DataType] = {
    "f32": ti.f32,
    "f64": ti.f64,
}

# One MPS+f64 message for all three enforcement layers.
MPS_F64_ERROR = (
    "torch_device='mps' is incompatible with ti_type='f64': "
    "PyTorch MPS supports complex64 (float32-backed) FFTs only. "
    "Set ti_type: f32 in your config to use the MPS backend."
)


def _resolve_optimization_ti_type(value: str) -> ti.DataType:
    try:
        return _TI_TYPE_TO_TAICHI[value]
    except KeyError as exc:
        raise ValueError(
            f"optimization.ti_type {value!r} is not one of {sorted(_TI_TYPE_TO_TAICHI)}."
        ) from exc


def _resolve_pytorch_dtype(backend_obj: Any) -> str:
    """Best-effort dtype tag of a lazily allocating PyTorch backend (default ``'f64'``)."""
    dtype = getattr(backend_obj, "dtype", None)
    if dtype is None:
        return "f64"
    name = str(dtype)
    if "float32" in name:
        return "f32"
    if "float64" in name:
        return "f64"
    return "f64"


def _normalise_dtype(value: Any) -> str:
    """Canonical ``'f32'``/``'f64'`` tag of a Taichi dtype or string."""
    if isinstance(value, str):
        return value
    if value is ti.f32:
        return "f32"
    if value is ti.f64:
        return "f64"
    name = str(value)
    if "f32" in name:
        return "f32"
    if "f64" in name:
        return "f64"
    return name


def assert_precision_invariant(
    *,
    optimization_ti_type: str,
    sim_data_default_fp: Any,
    fft_backend: Any,
    torch_device: str | None = None,
) -> None:
    """Raise ``ValueError`` if the three precision sources disagree, or on MPS with f64.

    The MPS guard repeats the schema check for callers that bypass ``OptimizationConfig``.
    """
    if torch_device == "mps" and _normalise_dtype(optimization_ti_type) == "f64":
        raise ValueError(f"Precision invariant: {MPS_F64_ERROR}")

    optimization_tag = _normalise_dtype(optimization_ti_type)
    sim_data_tag = _normalise_dtype(sim_data_default_fp)
    backend_obj = getattr(fft_backend, "backend_obj", fft_backend)
    backend_name = getattr(fft_backend, "backend_name", "")
    if "Torch" in type(backend_obj).__name__ or backend_name in ("pytorch", "cufft"):
        backend_tag = _resolve_pytorch_dtype(backend_obj)
    else:
        backend_tag = _normalise_dtype(getattr(backend_obj, "default_fp", "f64"))

    # invalid tags fail here with a clear message
    _resolve_optimization_ti_type(optimization_tag)

    if optimization_tag == sim_data_tag == backend_tag:
        return

    raise ValueError(
        "Precision invariant violated — the three dtype sources do not agree:\n"
        f"  optimization.ti_type   = {optimization_tag!r}\n"
        f"  SimData.default_fp     = {sim_data_tag!r}\n"
        f"  FFT backend dtype      = {backend_tag!r}\n"
        "Set optimization.ti_type in your config and let the factories "
        "propagate it (UnifiedSimManager forwards the resolved Taichi dtype "
        "to SimData and the FFT backend at construction time)."
    )


__all__ = ["assert_precision_invariant"]
