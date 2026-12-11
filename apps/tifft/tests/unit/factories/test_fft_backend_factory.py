"""``FFTBackendFactory`` backend selection and torch-device resolution for the PyTorch path.

``resolve_torch_device`` orders cuda -> mps -> cpu (MPS skipped for f64) and
rejects explicit devices that are unavailable; the factory and SimData use the
resolved device. CUDA/MPS availability is mocked, so this runs on CPU-only hosts.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from unittest import mock

import numpy as np
import pytest
import taichi as ti
import torch
from pydantic import ValidationError
from tifft_reference_deck import reference_deck

from nw_capabilities.experimental import experimental_options_in_use
from tifft.domains import MaterialDomainManager
from tifft.Math.fft import FFT3D
from tifft.Math.fft_pytorch import FFT3D_PyTorch
from tifft.Operators.GOps import GOps
from tifft.Sim_managers import unified_manager
from tifft.Sim_managers.config.schema import (
    BulkShearElasticParams,
    FFTSolverConfig,
    MaterialConfig,
    OptimizationConfig,
    SimConfig,
    resolve_torch_device,
)
from tifft.Sim_managers.factories import FFTBackendFactory
from tifft.Sim_managers.factories.material_factory import MaterialFactory
from tifft.SimManager.SimData import SimData

_DIMS = (8, 8, 8)


@contextmanager
def _host(cuda: bool, mps: bool):
    with (
        mock.patch("torch.cuda.is_available", return_value=cuda),
        mock.patch("torch.backends.mps.is_available", return_value=mps),
    ):
        yield


class TestResolveTorchDevice:
    @pytest.mark.parametrize(
        ("cuda", "mps", "allow_mps", "expected"),
        [
            (True, False, True, "cuda"),
            (False, True, True, "mps"),
            (False, True, False, "cpu"),
            (False, False, True, "cpu"),
        ],
        ids=["cuda_first", "mps_fallback", "f64_skips_mps", "cpu_fallback"],
    )
    def test_auto_resolution_order(self, cuda, mps, allow_mps, expected) -> None:
        with _host(cuda, mps):
            assert resolve_torch_device("auto", allow_mps=allow_mps) == expected

    @pytest.mark.parametrize(
        ("device", "cuda", "mps"),
        [("cuda", True, False), ("mps", False, True), ("cpu", False, False)],
    )
    def test_explicit_available_device_is_honoured(self, device, cuda, mps) -> None:
        with _host(cuda, mps):
            assert resolve_torch_device(device) == device

    @pytest.mark.parametrize("device", ["cuda", "mps"])
    def test_explicit_unavailable_device_raises(self, device) -> None:
        with (
            _host(False, False),
            pytest.raises(
                ValueError, match=rf"{device}.*is_available.*False|is_available.*False.*{device}"
            ),
        ):
            resolve_torch_device(device)

    def test_optimization_config_rejects_mps_with_f64(self) -> None:
        assert OptimizationConfig(torch_device="mps", ti_type="f32").torch_device == "mps"
        with pytest.raises(ValidationError) as exc_info:
            OptimizationConfig(torch_device="mps", ti_type="f64")
        message = str(exc_info.value)
        assert "f32" in message and "mps" in message.lower()

    def test_simdata_tensors_live_on_the_requested_device(self, tmp_path) -> None:
        dims, ndim, dx = (4, 4, 4), 3, 0.25
        cfgs = [MaterialConfig(id=0, type="Elastic", Elastic=BulkShearElasticParams(K=10.0, G=4.0))]
        mgr = MaterialDomainManager(phases=np.zeros(dims, dtype=np.int32), materials=cfgs)
        mgr.build_domains()
        mgr.build_pff_dof_map()
        mgr.build_plastic_dof_map()
        sd = SimData(
            steps=1,
            dx=dx,
            ndim=ndim,
            dims=dims,
            Solver="Basic",
            domain_manager=mgr,
            materials=MaterialFactory.create(cfgs, ti_type=ti.f64),
            GOps=GOps(dims, 1, dx, freq="Standard", ndim=ndim, default_fp=ti.f64),
            output_folder=str(tmp_path),
            sim_name="device_placement",
            delete_files=True,
            default_fp=ti.f64,
            torch_device="cpu",
        )
        assert sd.res1.device.type == "cpu"
        assert sd.res2.device.type == "cpu"


class TestFFTBackendFactory:
    def test_default_backend_is_pytorch_and_taichi_f64_is_selectable(self) -> None:
        backend = FFTBackendFactory.build(FFTSolverConfig(), dims=_DIMS, torch_device="cpu")
        assert backend.backend_name == "pytorch"
        assert isinstance(backend.backend_obj, FFT3D_PyTorch)
        assert str(backend.backend_obj.device) == "cpu"

        taichi = FFTBackendFactory.build(
            FFTSolverConfig(backend="taichi_f64"), dims=_DIMS, torch_device="cpu"
        )
        assert taichi.backend_name == "taichi_f64"
        assert isinstance(taichi.backend_obj, FFT3D)

    def test_invalid_backend_is_rejected_at_the_schema_layer(self) -> None:
        with pytest.raises(ValidationError):
            FFTSolverConfig(backend="not_a_backend")

    def test_unset_device_resolves_to_cuda_when_available(self) -> None:
        captured = {}
        original_device = torch.device

        def _capturing_device(dev_str):
            captured["device"] = str(dev_str)
            return original_device("cpu")  # no GPU needed to allocate

        with (
            _host(True, False),
            mock.patch("tifft.Math.fft_pytorch.torch.device", side_effect=_capturing_device),
        ):
            FFTBackendFactory.build(FFTSolverConfig(), dims=_DIMS, torch_device=None)
        assert captured.get("device") == "cuda"

    def test_unset_device_with_f64_skips_mps(self) -> None:
        with _host(False, True):
            backend = FFTBackendFactory.build(
                FFTSolverConfig(), dims=_DIMS, ti_type="f64", torch_device=None
            )
        assert str(backend.backend_obj.device) == "cpu"

    def test_public_auto_value_is_resolved_not_forwarded(self) -> None:
        with _host(False, False):
            backend = FFTBackendFactory.build(
                FFTSolverConfig(), dims=_DIMS, ti_type="f32", torch_device="auto"
            )
        assert str(backend.backend_obj.device) == "cpu"

    def test_explicit_unavailable_cuda_is_rejected(self) -> None:
        with _host(False, False), pytest.raises(ValueError, match="cuda"):
            FFTBackendFactory.build(FFTSolverConfig(), dims=_DIMS, torch_device="cuda")

    def test_explicit_mps_with_f64_is_rejected(self) -> None:
        with _host(False, True), pytest.raises(ValueError, match="f64"):
            FFTBackendFactory.build(
                FFTSolverConfig(), dims=_DIMS, ti_type="f64", torch_device="mps"
            )


def _config(fft, precision="f64", opt_in=False):
    deck = reference_deck()
    deck["solver"]["fft"] = fft
    deck["optimization"]["ti_type"] = precision
    deck["allow_experimental"] = opt_in
    return SimConfig.model_validate(deck)


@pytest.mark.parametrize(
    "arch,device,reason,level",
    [
        (ti.cpu, "cpu", "Taichi CUDA", logging.INFO),
        (ti.cuda, "cpu", "CUDA tensor device", logging.WARNING),
        (ti.cuda, "cuda", "missing libcufft", logging.WARNING),
        (ti.cuda, "cuda", "missing libcuda.so.1", logging.WARNING),
    ],
)
def test_unavailable_cufft_falls_back_only_for_auto(
    monkeypatch, caplog, arch, device, reason, level
):
    def missing():
        if reason == "missing libcuda.so.1":
            raise OSError(reason)
        raise RuntimeError("missing libcufft")

    monkeypatch.setattr(unified_manager, "check_cufft_libraries", missing)
    with caplog.at_level(logging.INFO):
        fft, selection, detail = unified_manager._select_fft(_config({}), arch, device, False)
    assert (fft.backend, fft.mechanical_backend, fft.phase_backend) == (
        "pytorch",
        "legacy",
        "legacy",
    )
    assert selection == "fallback" and reason in detail
    assert caplog.record_tuples == [
        (unified_manager.__name__, level, f"Using PyTorch FFT: {detail}")
    ]
    for request in (
        {"backend": "cufft"},
        {"mechanical_backend": "cufft_fields"},
        {"phase_backend": "cufft_fields"},
    ):
        with pytest.raises(ValueError, match=rf"solver\.fft requested cuFFT but .*{reason}"):
            unified_manager._select_fft(_config(request), arch, device, False)


@pytest.mark.parametrize(
    "options,expected",
    [
        ({}, ("cufft", "cufft_fields", "cufft_fields", "default")),
        (
            {"mechanical_backend": "legacy"},
            ("cufft", "legacy", "cufft_fields", "default"),
        ),
        ({"backend": "pytorch"}, ("pytorch", "legacy", "legacy", "explicit")),
    ],
)
def test_cuda_defaults(monkeypatch, options, expected):
    monkeypatch.setattr(unified_manager, "check_cufft_libraries", lambda: None)
    cfg = _config(options)
    fft, selection, _ = unified_manager._select_fft(cfg, ti.cuda, "cuda", False)
    assert (fft.backend, fft.mechanical_backend, fft.phase_backend, selection) == expected


@pytest.mark.parametrize(
    "key,value",
    [
        ("backend", "cufft"),
        ("mechanical_backend", "cufft_fields"),
        ("phase_backend", "cufft_fields"),
    ],
)
def test_only_fp32_cufft_requires_opt_in(key, value):
    assert not experimental_options_in_use(_config({key: value}))
    with pytest.raises(ValueError, match="allow_experimental"):
        _config({key: value}, "f32")
    assert experimental_options_in_use(_config({key: value}, "f32", True)) == (
        f"solver.fft.{key}='{value}'",
    )


@pytest.mark.parametrize(
    "precision,overrides,reason",
    [
        ("f32", False, "FP32 defaults to PyTorch FFT"),
        ("f64", True, "override callables use PyTorch FFT"),
    ],
)
def test_auto_uses_legacy_storage_without_probing_cuda(monkeypatch, precision, overrides, reason):
    def unexpected_probe():
        pytest.fail("PyTorch selection must not probe cuFFT libraries")

    monkeypatch.setattr(unified_manager, "check_cufft_libraries", unexpected_probe)
    cfg = _config({}, precision)
    fft, selection, detail = unified_manager._select_fft(cfg, ti.cuda, "cuda", overrides)
    assert (fft.backend, fft.mechanical_backend, fft.phase_backend) == (
        "pytorch",
        "legacy",
        "legacy",
    )
    assert (selection, detail) == ("default", reason)
