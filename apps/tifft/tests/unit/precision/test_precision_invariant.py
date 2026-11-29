"""``assert_precision_invariant``: optimization.ti_type, SimData.default_fp and the
FFT backend dtype must agree, and MPS rejects f64.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import taichi as ti
import torch

from tifft.Sim_managers.precision import assert_precision_invariant


def _backend(name: str, dtype_tag: str) -> SimpleNamespace:
    """Minimal FFTBackend-shaped fake."""
    if name == "pytorch":
        torch_dtype = torch.float64 if dtype_tag == "f64" else torch.float32
        backend_obj = SimpleNamespace(dtype=torch_dtype)
    else:
        # a uniquely named class so the "Torch" name check does not fire
        backend_obj = type("FFT3D", (), {})()
        backend_obj.default_fp = ti.f64 if dtype_tag == "f64" else ti.f32
    return SimpleNamespace(backend_name=name, backend_obj=backend_obj)


@pytest.mark.parametrize(
    ("tag", "fp", "backend", "device"),
    [
        ("f64", ti.f64, "pytorch", None),
        ("f32", ti.f32, "taichi_f64", None),
        ("f32", ti.f32, "pytorch", "mps"),
        ("f64", ti.f64, "pytorch", "cuda"),
        ("f64", ti.f64, "pytorch", "cpu"),
    ],
)
def test_agreeing_sources_pass(tag, fp, backend, device) -> None:
    kwargs = {} if device is None else {"torch_device": device}
    assert_precision_invariant(
        optimization_ti_type=tag,
        sim_data_default_fp=fp,
        fft_backend=_backend(backend, tag),
        **kwargs,
    )


def test_mismatch_names_all_three_sources() -> None:
    with pytest.raises(ValueError, match="Precision invariant violated") as excinfo:
        assert_precision_invariant(
            optimization_ti_type="f32",
            sim_data_default_fp=ti.f64,
            fft_backend=_backend("pytorch", "f64"),
        )
    msg = str(excinfo.value)
    assert "optimization.ti_type" in msg
    assert "SimData.default_fp" in msg
    assert "FFT backend dtype" in msg


def test_invalid_optimization_value_rejected() -> None:
    with pytest.raises(ValueError, match=r"optimization.ti_type"):
        assert_precision_invariant(
            optimization_ti_type="f128",
            sim_data_default_fp=ti.f64,
            fft_backend=_backend("pytorch", "f64"),
        )


def test_mps_f64_rejected_and_names_f32() -> None:
    with pytest.raises(ValueError) as exc_info:
        assert_precision_invariant(
            optimization_ti_type="f64",
            sim_data_default_fp=ti.f64,
            fft_backend=_backend("pytorch", "f64"),
            torch_device="mps",
        )
    err_str = str(exc_info.value)
    assert "f32" in err_str
    assert "mps" in err_str.lower()
