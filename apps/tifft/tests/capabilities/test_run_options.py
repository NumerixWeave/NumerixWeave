"""TiFFT run options: a backend and a GPU for one process."""

from __future__ import annotations

import copy
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import taichi

from nw_capabilities.contracts import DocumentSource, MachineFacts, RunOptions, SourceFormat
from nw_capabilities.gpu_claims import gpu_claim
from nw_capabilities.machine import provide_machine_facts
from nw_capabilities.run_refusals import RunRefusal
from tifft.capabilities import runner
from tifft.capabilities.provider import TifftCapabilityProvider
from tifft.capabilities.runs import RunPreparationError

REPO_ROOT = Path(__file__).resolve().parents[4]
DEMO = "examples/fft/demos/03_linear_elasticity_homogenization/config.yaml"
COMMAND = ("-m", "tifft.capabilities.runner", "config.yaml", "--backend")


@pytest.fixture(autouse=True)
def _machine(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("TI_BACKEND", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    provide_machine_facts(
        MachineFacts(
            platform="linux",
            cpu_count=8,
            gpu_count=2,
            gpu_source="nvidia-smi",
            torch_installed=True,
            tree_stop=True,
        )
    )
    yield
    provide_machine_facts(None)


def _prepare(*options: RunOptions) -> Any:
    provider = TifftCapabilityProvider(repository_root=REPO_ROOT)
    parsed = provider.parse(
        (REPO_ROOT / DEMO).read_bytes(), DocumentSource(format=SourceFormat.YAML, path=DEMO)
    )
    assert parsed.ok and parsed.document is not None
    return provider.prepare_run(parsed.document, *options)


def test_the_provider_offers_one_process() -> None:
    descriptor = TifftCapabilityProvider(repository_root=REPO_ROOT).run_options()

    assert (descriptor.app_id, descriptor.supported) == ("tifft", True)
    assert [choice.value for choice in descriptor.backends] == ["cpu", "cuda", "vulkan"]
    assert [choice.value for choice in descriptor.launchers] == ["none"]
    assert descriptor.options_schema["properties"]["processes"]["maximum"] == 1


def test_commands() -> None:
    plain = (*COMMAND, "cpu", "--default-fp", "f64")

    assert _prepare().argv[1:] == plain
    assert _prepare(RunOptions()).argv[1:] == plain
    assert _prepare(RunOptions(backend="cuda", devices=(1,))).argv[1:] == (
        *(*COMMAND, "cuda", "--default-fp", "f64"),
        *("--cuda-visible-devices", "1", "--cuda-device-order", "PCI_BUS_ID"),
        "--require-backend",
    )


@pytest.mark.parametrize("device", ["auto", "cuda", "cpu"])
def test_a_cpu_run_says_whether_torch_may_take_a_gpu(device: str) -> None:
    provider = TifftCapabilityProvider(repository_root=REPO_ROOT)
    parsed = provider.parse(
        (REPO_ROOT / DEMO).read_bytes(), DocumentSource(format=SourceFormat.YAML, path=DEMO)
    )
    assert parsed.ok and parsed.document is not None
    authored = copy.deepcopy(parsed.document.authored)
    authored.setdefault("optimization", {})["torch_device"] = device

    spec = provider.prepare_run(parsed.document.model_copy(update={"authored": authored}))

    claim = gpu_claim(spec)
    assert (claim is not None) is (device != "cpu")
    assert claim is None or claim.entries is None


@pytest.mark.parametrize(
    ("options", "pointers"),
    [
        ({"processes": 2}, ["/processes"]),
        ({"processes": 2, "launcher": "loopback"}, ["/processes", "/launcher"]),
        ({"backend": "metal"}, ["/backend"]),
        ({"backend": "cpu", "devices": (0,)}, ["/devices", "/backend"]),
    ],
)
def test_options_outside_the_app_are_refused(options: dict[str, Any], pointers: list[str]) -> None:
    with pytest.raises(RunRefusal) as raised:
        _prepare(RunOptions(**options))

    assert raised.value.code == "run_options_invalid"
    assert [item.pointer for item in raised.value.diagnostics] == pointers


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("backend", "cufft"),
        ("mechanical_backend", "cufft_fields"),
        ("phase_backend", "cufft_fields"),
    ],
)
def test_cufft_is_refused_when_the_run_is_not_on_cuda(field: str, value: str) -> None:
    provider = TifftCapabilityProvider(repository_root=REPO_ROOT)
    parsed = provider.parse(
        (REPO_ROOT / DEMO).read_bytes(), DocumentSource(format=SourceFormat.YAML, path=DEMO)
    )
    assert parsed.ok and parsed.document is not None
    authored = copy.deepcopy(parsed.document.authored)
    authored["solver"].setdefault("fft", {})[field] = value
    document = parsed.document.model_copy(update={"authored": authored})

    for options in ((), (RunOptions(backend="cpu"),), (RunOptions(backend="vulkan"),)):
        with pytest.raises(RunPreparationError) as raised:
            provider.prepare_run(document, *options)
        assert [(item.code, item.pointer) for item in raised.value.diagnostics] == [
            ("tifft.run.cufft_needs_cuda", f"/solver/fft/{field}")
        ]
    assert provider.prepare_run(document, RunOptions(backend="cuda")).backend == "cuda"


def _taichi_start(
    monkeypatch: pytest.MonkeyPatch, folder: Path, *flags: str, route: str
) -> dict[str, Any]:
    """The keywords the runner gives ``ti.init``; the start stops there."""
    monkeypatch.chdir(folder)  # the runner leaves the traceback of a failure in its folder
    seen: dict[str, Any] = {}

    def init(**keywords: Any) -> None:
        seen.update(keywords)
        raise RuntimeError("stop here")

    config = SimpleNamespace(
        optimization=SimpleNamespace(ti_type="f64", torch_device="cpu"),
        solver=SimpleNamespace(route=route),
    )
    monkeypatch.setattr(taichi, "init", init)
    monkeypatch.setattr(runner, "_load_config", lambda _path: config)
    monkeypatch.setenv("TI_BACKEND", "cpu")
    command = ["config.yaml", "--backend", "vulkan", "--default-fp", "f64", *flags]
    assert runner.main(command) == 3
    return seen


@pytest.mark.parametrize("required", [False, True])
def test_only_a_chosen_backend_forbids_the_fallback_to_the_cpu(
    required: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen = _taichi_start(monkeypatch, tmp_path, *["--require-backend"] * required, route="residual")

    assert (seen["arch"], seen["enable_fallback"]) == (taichi.vulkan, not required)
    assert ("chosen backend 'vulkan'" in capsys.readouterr().out) is required


def test_only_the_energy_route_starts_without_fast_math(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _taichi_start(monkeypatch, tmp_path, route="variational_energy")["fast_math"] is False
    assert "fast_math" not in _taichi_start(monkeypatch, tmp_path, route="residual")


def test_the_runner_refuses_several_processes() -> None:
    flags = "config.yaml --backend cpu --default-fp f64 --launcher loopback --processes 2"
    with pytest.raises(SystemExit):
        runner.main(flags.split())
