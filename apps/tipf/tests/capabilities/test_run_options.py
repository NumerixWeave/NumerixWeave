"""TiPF run options: backends with the Metal limits, and x-slab runs on several processes."""

from __future__ import annotations

import argparse
import copy
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import taichi

from nw_capabilities.contracts import DocumentSource, MachineFacts, RunOptions, SourceFormat
from nw_capabilities.machine import provide_machine_facts
from nw_capabilities.rank_output import RANK_OUTPUT_ENV
from nw_capabilities.run_refusals import RunRefusal
from tipf.backend import init_taichi_from_env
from tipf.capabilities import runner
from tipf.capabilities.provider import TipfCapabilityProvider
from tipf.capabilities.runs import RunPreparationError
from tipf.parallel import launch

REPO_ROOT = Path(__file__).resolve().parents[4]
DEMO = REPO_ROOT / "examples/pf/demos/05_binary_allen_cahn_mixed_bc_3d/config.yaml"
COMMAND = ("-m", "tipf.capabilities.runner", "config.yaml", "--backend")
SPLIT = {"decomposition": "x_slab"}


def _facts(platform: str = "linux") -> MachineFacts:
    return MachineFacts(
        platform=platform,
        cpu_count=8,
        gpu_count=2,
        gpu_source="nvidia-smi",
        torch_installed=True,
        tree_stop=True,
    )


@pytest.fixture(autouse=True)
def _machine(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("TI_BACKEND", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    provide_machine_facts(_facts())
    yield
    provide_machine_facts(None)


def _prepare(parallel: dict[str, Any] | None = None, options: RunOptions | None = None) -> Any:
    provider = TipfCapabilityProvider(repository_root=REPO_ROOT)
    parsed = provider.parse(
        DEMO.read_bytes(), DocumentSource(format=SourceFormat.YAML, path=str(DEMO))
    )
    assert parsed.ok and parsed.document is not None
    authored = copy.deepcopy(parsed.document.authored)
    if parallel is not None:
        authored |= {"parallel": parallel, "allow_experimental": True}
    document = parsed.document.model_copy(update={"authored": authored})
    return provider.prepare_run(document, *(() if options is None else (options,)))


def test_the_provider_offers_metal_as_experimental() -> None:
    descriptor = TipfCapabilityProvider(repository_root=REPO_ROOT).run_options()

    maturity = {choice.value: choice.maturity.value for choice in descriptor.backends}
    assert maturity == {
        "cpu": "stable",
        "cuda": "stable",
        "vulkan": "stable",
        "metal": "experimental",
    }
    assert [choice.value for choice in descriptor.launchers] == ["none", "loopback", "torchrun"]


def test_commands() -> None:
    plain = (*COMMAND, "cpu", "--default-fp", "f64")

    assert _prepare().argv[1:] == plain
    assert _prepare(options=RunOptions()).argv[1:] == plain
    assert _prepare(SPLIT, RunOptions(processes=2)).argv[1:] == (
        *plain,
        *("--launcher", "loopback", "--processes", "2"),
    )
    decomposed = _prepare(
        {**SPLIT, "transport": "nccl"}, RunOptions(backend="cuda", processes=2, devices=(1, 0))
    )
    assert decomposed.argv[1:] == (
        *(*COMMAND, "cuda", "--default-fp", "f64", "--cuda-visible-devices", "1,0"),
        *("--cuda-device-order", "PCI_BUS_ID"),
        *("--launcher", "torchrun", "--processes", "2"),
    )
    assert any(item.path.endswith("/shards_manifest.json") for item in decomposed.artifacts)


@pytest.mark.parametrize(
    ("parallel", "options", "pointers"),
    [
        (None, {"processes": 2}, ["/processes", "/parallel/decomposition"]),
        (SPLIT, {}, ["/processes", "/parallel/decomposition"]),
        ({**SPLIT, "transport": "host"}, {"processes": 2}, ["/launcher", "/parallel/transport"]),
        (
            {**SPLIT, "transport": "nccl_native"},
            {"backend": "cuda", "processes": 2},
            ["/launcher", "/parallel/transport"],
        ),
    ],
)
def test_options_and_document_that_disagree(
    parallel: dict[str, Any] | None, options: dict[str, Any], pointers: list[str]
) -> None:
    with pytest.raises(RunRefusal) as raised:
        _prepare(parallel, RunOptions(**options))

    assert raised.value.code == "run_refused"
    assert [item.pointer for item in raised.value.diagnostics] == pointers


def test_metal_limits_point_at_the_option_and_the_document() -> None:
    provide_machine_facts(_facts("darwin"))

    with pytest.raises(RunPreparationError, match="f32 only") as raised:
        _prepare(options=RunOptions(backend="metal"))

    option, field = raised.value.diagnostics
    assert (option.scope, option.pointer) == ("run_options", "/backend")
    assert field.pointer == "/optimization"


def test_the_runner_starts_tipf_parallel_on_every_rank(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("name: case\nparallel: {decomposition: x_slab, transport: auto}\n")
    seen: dict[str, Any] = {}

    def run_decomposed(arguments: argparse.Namespace, **keywords: Any) -> int:
        seen.update(vars(arguments), **keywords)
        return 7

    monkeypatch.setattr(runner, "run_decomposed", run_decomposed)
    flags = [
        "--backend",
        "cpu",
        "--default-fp",
        "f64",
        "--launcher",
        "loopback",
        "--processes",
        "2",
    ]

    assert runner.main([str(config), *flags]) == 7

    assert (seen["module"], seen["transport"]) == ("tipf.parallel", "auto")
    assert ("visualization", "results/case/*.pvd") in seen["artifacts"]


@pytest.mark.parametrize("required", [False, True])
def test_only_a_chosen_backend_forbids_the_fallback_to_the_cpu(
    required: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(taichi, "init", lambda **keywords: seen.append(keywords))
    monkeypatch.setattr(taichi, "set_logging_level", lambda _level: None)
    monkeypatch.setenv("TI_BACKEND", "vulkan")

    runner._initialize_taichi("vulkan", "f64", required)
    init_taichi_from_env(enable_fallback=not required)

    assert [call["arch"] for call in seen] == [taichi.vulkan] * 2
    assert [call["enable_fallback"] for call in seen] == [not required] * 2


def test_a_rank_marks_its_log_records(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    logger = logging.getLogger("tipf")
    monkeypatch.setattr(logger, "handlers", [])
    monkeypatch.setenv(RANK_OUTPUT_ENV, "1")
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("WORLD_SIZE", "2")

    launch._log_to_stderr()
    logger.warning("simplex error")

    (line,) = [
        text.removeprefix("NW_RUN_EVENT ")
        for text in capfd.readouterr().err.splitlines()
        if text.startswith("NW_RUN_EVENT ")
    ]
    log = json.loads(line)["log"]
    assert (log["rank"], log["level"]) == (1, "WARNING")
