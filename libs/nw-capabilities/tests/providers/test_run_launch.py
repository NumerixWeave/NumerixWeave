"""Run options against an app, a machine and a document: the plan or the refusal."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

from nw_capabilities.contracts import MachineFacts, RunOptions, RunSpec
from nw_capabilities.machine import NO_TREE_STOP, provide_machine_facts
from nw_capabilities.run_launch import (
    LaunchPlan,
    describe_run_options,
    launch_without_options,
    plan_launch,
)
from nw_capabilities.run_refusals import RunRefusal

SPLIT = {"decomposition": "slab", "transport": "auto"}


def _facts(**changes: Any) -> MachineFacts:
    facts: dict[str, Any] = {
        "platform": "linux",
        "cpu_count": 8,
        "gpu_count": 4,
        "gpu_source": "nvidia-smi",
        "torch_installed": True,
        "tree_stop": True,
    }
    return MachineFacts(**{**facts, **changes})


@pytest.fixture(autouse=True)
def _machine(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("TI_BACKEND", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    provide_machine_facts(_facts())
    yield
    provide_machine_facts(None)


def _on_gpus(mask: str, processes: int = 1) -> LaunchPlan:
    """A chosen CUDA run on a machine whose GPUs ``nvidia-smi`` counted."""
    launcher = "none" if processes == 1 else "torchrun"
    return LaunchPlan("cuda", processes, launcher, mask, "PCI_BUS_ID", processes == 1)


def _plan(parallel: dict[str, Any] | None = None, **options: Any) -> LaunchPlan:
    return plan_launch(
        RunOptions(**options),
        options_model=RunOptions,
        parallel=parallel,
        decomposition="slab",
    )


def _refusal(parallel: dict[str, Any] | None = None, **options: Any) -> tuple[str, str, list[str]]:
    with pytest.raises(RunRefusal) as raised:
        _plan(parallel, **options)
    pointers = [f"{item.scope}:{item.pointer}" for item in raised.value.diagnostics]
    return raised.value.code, str(raised.value), pointers


def test_plans() -> None:
    assert _plan() == LaunchPlan("cpu")
    assert _plan(backend="vulkan") == LaunchPlan("vulkan", require_backend=True)
    assert _plan(backend="cuda") == _on_gpus("0")
    assert _plan(SPLIT, processes=3) == LaunchPlan("cpu", 3, "loopback")
    assert _plan(SPLIT, processes=2, backend="cuda") == _on_gpus("0,1", 2)
    assert _plan(SPLIT, processes=2, backend="cuda", devices=(3, 1)) == _on_gpus("3,1", 2)


def test_runner_arguments() -> None:
    assert LaunchPlan("cpu").runner_arguments() == ()
    assert LaunchPlan("cuda", 2, "torchrun", "3,1").runner_arguments() == (
        "--cuda-visible-devices",
        "3,1",
        "--launcher",
        "torchrun",
        "--processes",
        "2",
    )
    assert _on_gpus("1").runner_arguments() == (
        *("--cuda-visible-devices", "1", "--cuda-device-order", "PCI_BUS_ID"),
        "--require-backend",
    )


def test_only_several_ranks_get_the_lifeline_and_a_longer_grace() -> None:
    for plan in (LaunchPlan("cpu"), _on_gpus("1")):
        spec = RunSpec(argv=("runner",), **plan.record())
        assert (spec.lifeline, spec.limits.terminate_grace_seconds) == (False, None)
    for plan in (LaunchPlan("cpu", 3, "loopback"), _on_gpus("0,1", 2)):
        spec = RunSpec(argv=("runner",), **plan.record())
        assert (spec.lifeline, spec.limits.terminate_grace_seconds) == (True, 10.0)
        assert spec.model_extra is not None and spec.model_extra["processes"] == plan.processes


def test_the_service_backend_decides_when_none_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TI_BACKEND", "cuda")
    assert _plan(SPLIT, processes=2) == _on_gpus("0,1", 2)
    code, _, pointers = _refusal(SPLIT, processes=2, launcher="loopback")
    assert (code, pointers) == (
        "run_options_invalid",
        ["run_options:/launcher", "run_options:/backend"],
    )

    monkeypatch.setenv("TI_BACKEND", "vulkan")
    code, message, pointers = _refusal(SPLIT, processes=2)
    assert code == "run_options_invalid"
    assert "TI_BACKEND" in message
    assert pointers == ["run_options:/backend", "run_options:/processes"]


def test_gpu_numbers_count_the_entries_of_the_service_mask(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-a1, 6,MIG-c3")
    provide_machine_facts(_facts(gpu_count=3, gpu_source="mask"))

    assert _plan(backend="cuda").cuda_visible_devices == "GPU-a1"
    assert _plan(SPLIT, backend="cuda", processes=2, devices=(2, 0)).cuda_visible_devices == (
        "MIG-c3,GPU-a1"
    )
    code, _, pointers = _refusal(SPLIT, backend="cuda", processes=2, devices=(1, 3))
    assert (code, pointers) == ("run_option_unavailable", ["run_options:/devices/1"])


@pytest.mark.parametrize("order", ["", "PCI_BUS_ID", "FASTEST_FIRST"])
def test_the_order_of_the_service_goes_with_its_mask(
    order: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,0")
    if order:
        monkeypatch.setenv("CUDA_DEVICE_ORDER", order)
    provide_machine_facts(_facts(gpu_count=2, gpu_source="mask"))

    for plan in (_plan(backend="cuda"), launch_without_options("cuda")):
        assert (plan.cuda_visible_devices, plan.cuda_device_order) == ("1", order)
        assert plan.record().get("cuda_device_order", "") == order
        assert ("--cuda-device-order" in plan.runner_arguments()) is bool(order)


def test_a_start_without_options_keeps_the_gpus_of_the_service(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert launch_without_options("cuda") == LaunchPlan("cuda")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-b2,1")
    assert launch_without_options("cuda") == LaunchPlan("cuda", cuda_visible_devices="GPU-b2")
    assert launch_without_options("cpu") == LaunchPlan("cpu")
    for mask in ("", "-1", "NoDevFiles"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
        assert launch_without_options("cuda").cuda_visible_devices == "-1"


@pytest.mark.parametrize(
    ("facts", "options", "pointers"),
    [
        ({"gpu_count": 0}, {"backend": "cuda"}, ["/backend"]),
        ({}, {"backend": "metal"}, ["/backend"]),
        ({}, {"processes": 9}, ["/processes"]),
        ({}, {"backend": "cuda", "processes": 5}, ["/processes"]),
        ({"gpu_count": 1}, {"backend": "cuda", "processes": 2}, ["/processes"]),
        ({"platform": "win32"}, {"processes": 2}, ["/processes"]),
        (
            {"torch_installed": False},
            {"backend": "cuda", "processes": 2, "launcher": "torchrun"},
            ["/launcher", "/processes"],
        ),
        ({}, {"backend": "cuda", "devices": (4,)}, ["/devices/0"]),
    ],
)
def test_what_this_machine_lacks(
    facts: dict[str, Any], options: dict[str, Any], pointers: list[str]
) -> None:
    provide_machine_facts(_facts(**facts))

    code, _, found = _refusal(SPLIT if options.get("processes") else None, **options)

    assert code == "run_option_unavailable"
    assert found == [f"run_options:{pointer}" for pointer in pointers]


def test_gpus_that_could_not_be_counted_are_not_called_missing() -> None:
    provide_machine_facts(_facts(gpu_count=0, gpu_source="none", gpu_error="nvidia-smi hung"))

    for options in ({}, {"processes": 2}):
        code, message, _ = _refusal(SPLIT, backend="cuda", **options)

        assert code == "run_option_unavailable"
        assert message == "The GPUs could not be counted: nvidia-smi hung. Try again."


def test_torchrun_needs_a_service_that_can_stop_its_ranks() -> None:
    provide_machine_facts(_facts(tree_stop=False))

    code, message, _ = _refusal(SPLIT, backend="cuda", processes=2)

    assert (code, message) == ("run_option_unavailable", NO_TREE_STOP)


@pytest.mark.parametrize(
    ("parallel", "options", "pointers"),
    [
        (None, {"processes": 2}, ["run_options:/processes", "document:/parallel/decomposition"]),
        (SPLIT, {}, ["run_options:/processes", "document:/parallel/decomposition"]),
        (
            {**SPLIT, "transport": "host"},
            {"processes": 2},
            ["run_options:/launcher", "document:/parallel/transport"],
        ),
        (
            {**SPLIT, "transport": "nccl_native"},
            {"processes": 2, "backend": "cuda"},
            ["run_options:/launcher", "document:/parallel/transport"],
        ),
    ],
)
def test_options_and_document_that_disagree(
    parallel: dict[str, Any] | None, options: dict[str, Any], pointers: list[str]
) -> None:
    code, _, found = _refusal(parallel, **options)

    assert code == "run_refused"
    assert found == pointers


@pytest.mark.parametrize("transport", ["auto", "host", "nccl"])
def test_transports_under_torchrun(transport: str) -> None:
    parallel = {**SPLIT, "transport": transport}

    assert _plan(parallel, processes=2, backend="cuda").launcher == "torchrun"


def test_a_descriptor_gives_the_reasons_of_the_refusals() -> None:
    provide_machine_facts(_facts(gpu_count=0, gpu_source="none", cpu_count=100))

    descriptor = describe_run_options(
        "mockapp", RunOptions, backends=("cpu", "cuda"), decomposed=True
    )

    _, reason, _ = _refusal(backend="cuda")
    cpu, cuda = descriptor.backends
    assert cpu.available
    assert (cuda.available, cuda.unavailable_reason) == (False, reason)
    none, loopback, torchrun = descriptor.launchers
    assert (none.max_processes, loopback.max_processes) == (1, 64)
    assert loopback.maturity.value == "experimental"
    assert not torchrun.available
    single = describe_run_options("mockapp", RunOptions, backends=("cpu",))
    assert [choice.value for choice in single.launchers] == ["none"]
