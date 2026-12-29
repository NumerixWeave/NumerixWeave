"""TiFEM run options: the descriptor, the command of a start, refusals, the launcher mode."""

from __future__ import annotations

import argparse
import copy
import json
import logging
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import taichi

from nw_capabilities.contracts import DocumentSource, MachineFacts, RunOptions, SourceFormat
from nw_capabilities.machine import provide_machine_facts
from nw_capabilities.provider import RunOptionsProvider
from nw_capabilities.rank_output import RANK_OUTPUT_ENV
from nw_capabilities.run_refusals import RunRefusal
from tifem.capabilities import mesh_check, runner
from tifem.capabilities.provider import TifemCapabilityProvider
from tifem.capabilities.support import runner_subprocess
from tifem.parallel import launch

REPO_ROOT = Path(__file__).resolve().parents[4]
DEMO = REPO_ROOT / "examples/fem/demos/26_zhang2023_expanding_shell/config_3d_ranks.yaml"
HEAD = ("-m", "tifem.capabilities.runner", "config.yaml", "--backend")
FACTS = MachineFacts(
    platform="linux",
    cpu_count=8,
    gpu_count=4,
    gpu_source="nvidia-smi",
    torch_installed=True,
    tree_stop=True,
)


@pytest.fixture(autouse=True)
def _machine(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("TI_BACKEND", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    provide_machine_facts(FACTS)
    yield
    provide_machine_facts(None)


@pytest.fixture
def document(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The decomposed demo config with a mesh file that exists; its ``parallel`` is changed."""
    # The comparison of a case with its mesh has its own tests.
    monkeypatch.setattr(mesh_check, "mesh_findings", lambda config: [])
    mesh = tmp_path / "mesh.inp"
    mesh.write_text("")
    parsed = TifemCapabilityProvider(repository_root=REPO_ROOT).parse(
        DEMO.read_bytes(), DocumentSource(format=SourceFormat.YAML, path=str(DEMO))
    )
    assert parsed.ok and parsed.document is not None

    def factory(**parallel: Any) -> Any:
        authored = copy.deepcopy(parsed.document.authored)
        authored["mesh"]["file"] = str(mesh)
        if parallel.get("decomposition") == "none":
            del authored["parallel"]
        else:
            authored["parallel"].update(parallel)
        return parsed.document.model_copy(update={"authored": authored})

    return factory


def _prepare(document: Any, *options: RunOptions) -> Any:
    return TifemCapabilityProvider(repository_root=REPO_ROOT).prepare_run(document, *options)


def test_the_provider_offers_its_backends_and_launchers() -> None:
    provider = TifemCapabilityProvider(repository_root=REPO_ROOT)
    assert isinstance(provider, RunOptionsProvider)

    descriptor = provider.run_options()

    assert (descriptor.app_id, descriptor.supported) == ("tifem", True)
    assert [choice.value for choice in descriptor.backends] == ["cpu", "cuda", "vulkan"]
    assert [choice.value for choice in descriptor.launchers] == ["none", "loopback", "torchrun"]
    backend = descriptor.options_schema["properties"]["backend"]
    assert backend["anyOf"][0]["enum"] == ["cpu", "cuda", "vulkan"]


@pytest.mark.parametrize("backend", ["cpu", "cuda", "vulkan"])
def test_without_options_the_command_is_the_one_of_a_single_process(
    document: Any, backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TI_BACKEND", backend)

    spec = _prepare(document())

    assert spec.argv[1:] == (*HEAD, backend, "--default-fp", "f64")
    assert "processes" not in spec.model_extra
    assert "cuda_visible_devices" not in spec.model_extra


@pytest.mark.parametrize("parallel", [{}, {"decomposition": "recursive_bisection", "axis": "auto"}])
def test_two_processes_on_the_cpu(document: Any, parallel: dict[str, Any]) -> None:
    spec = _prepare(document(**parallel), RunOptions(processes=2))

    assert spec.argv[1:] == (
        *(*HEAD, "cpu", "--default-fp", "f64"),
        *("--launcher", "loopback", "--processes", "2"),
    )
    assert [entry.name for entry in spec.env] == ["HOME"]


def test_two_processes_on_chosen_gpus_of_the_service_mask(
    document: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-a1,5,GPU-c3")
    options = RunOptions(backend="cuda", processes=2, devices=(2, 1))

    spec = _prepare(document(transport="nccl"), options)

    assert spec.argv[1:] == (
        *(*HEAD, "cuda", "--default-fp", "f64", "--cuda-visible-devices", "GPU-c3,5"),
        *("--launcher", "torchrun", "--processes", "2"),
    )


@pytest.mark.parametrize(
    ("parallel", "options", "code", "pointers"),
    [
        (
            {"decomposition": "none"},
            {"processes": 2},
            "run_refused",
            ["run_options:/processes", "document:/parallel/decomposition"],
        ),
        (
            {},
            {"processes": 1},
            "run_refused",
            ["run_options:/processes", "document:/parallel/decomposition"],
        ),
        (
            {"transport": "host"},
            {"processes": 2},
            "run_refused",
            ["run_options:/launcher", "document:/parallel/transport"],
        ),
        ({}, {"backend": "metal"}, "run_options_invalid", ["run_options:/backend"]),
        (
            {},
            {"devices": (0,)},
            "run_options_invalid",
            ["run_options:/devices", "run_options:/backend"],
        ),
        (
            {},
            {"backend": "cuda", "processes": 5},
            "run_option_unavailable",
            ["run_options:/processes"],
        ),
    ],
)
def test_refusals_point_at_the_option_and_the_field(
    document: Any,
    parallel: dict[str, Any],
    options: dict[str, Any],
    code: str,
    pointers: list[str],
) -> None:
    with pytest.raises(RunRefusal) as raised:
        _prepare(document(**parallel), RunOptions(**options))

    assert raised.value.code == code
    assert [f"{item.scope}:{item.pointer}" for item in raised.value.diagnostics] == pointers


def test_the_runner_starts_tifem_parallel_on_every_rank(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("parallel: {decomposition: centroid_slab, transport: nccl}\n")
    seen: dict[str, Any] = {}

    def run_decomposed(arguments: argparse.Namespace, **keywords: Any) -> int:
        seen.update(vars(arguments), **keywords)
        return 7

    monkeypatch.setattr(runner, "run_decomposed", run_decomposed)
    monkeypatch.setattr(runner, "_legacy_main", lambda _argv: pytest.fail("ran in this process"))
    flags = ["--cuda-visible-devices", "GPU-c3,5", "--launcher", "torchrun", "--processes", "2"]

    assert runner.main([str(config), "--backend", "cuda", *flags]) == 7

    assert (seen["module"], seen["transport"]) == ("tifem.parallel", "nccl")
    assert (seen["launcher"], seen["processes"]) == ("torchrun", 2)
    assert seen["cuda_visible_devices"] == "GPU-c3,5"


def test_a_single_process_run_selects_its_gpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("name: test\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    seen: list[tuple[str, list[str]]] = []

    def simulate(argv: list[str]) -> int:
        seen.append((os.environ["CUDA_VISIBLE_DEVICES"], argv[1:]))
        return 0

    monkeypatch.setattr(runner, "_legacy_main", simulate)
    flags = [str(config), "--backend", "cuda", "--cuda-visible-devices", "GPU-b"]
    assert runner.main(flags) == 0
    assert runner.main([*flags, "--require-backend"]) == 0
    assert seen == [("GPU-b", []), ("GPU-b", ["--require-backend"])]


@pytest.mark.parametrize("required", [False, True])
def test_only_a_chosen_backend_forbids_the_fallback_to_the_cpu(
    required: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}

    def init(**keywords: Any) -> None:
        seen.update(keywords)
        raise RuntimeError("stop here")

    monkeypatch.setattr(taichi, "init", init)
    monkeypatch.setenv("TI_BACKEND", "vulkan")
    assert runner_subprocess.main(["config.yaml", *["--require-backend"] * required]) == 1
    assert (seen["arch"], seen["enable_fallback"]) == (taichi.vulkan, not required)


def test_a_rank_marks_its_log_records(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    logger = logging.getLogger("tifem")
    monkeypatch.setattr(logger, "handlers", [])
    monkeypatch.setattr(logger, "level", logging.NOTSET)
    monkeypatch.setenv(RANK_OUTPUT_ENV, "1")

    launch._log_to_stderr(3)
    logging.getLogger("tifem.something").warning("dt was cut")
    logging.getLogger("tifem.something").info("step 1")

    (line,) = [
        text.removeprefix("NW_RUN_EVENT ")
        for text in capfd.readouterr().err.splitlines()
        if text.startswith("NW_RUN_EVENT ")
    ]
    log = json.loads(line)["log"]
    assert (log["rank"], log["level"]) == (3, "WARNING")
    assert log["text"].endswith("dt was cut")
