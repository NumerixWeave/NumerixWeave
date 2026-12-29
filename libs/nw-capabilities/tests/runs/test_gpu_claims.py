"""Two runs of one service on the same GPU: who is refused, and when a GPU is free again."""

from __future__ import annotations

import asyncio
import sys
from typing import Any

import pytest

from nw_capabilities.contracts import RunEventKind, RunSpec, StagingAction, StagingEntry
from nw_capabilities.gpu_claims import GpusInUseError, gpu_claim, refuse_gpus_in_use
from nw_capabilities.process_supervisor import ProcessSupervisor

SLEEP = (sys.executable, "-c", "import time; time.sleep(120)")


def _spec(mask: str | None = None, **changes: Any) -> RunSpec:
    extra = {} if mask is None else {"cuda_visible_devices": mask}
    return RunSpec(**{"argv": SLEEP, "backend": "cuda", **extra, **changes})


def _refusal(wanted: RunSpec, *held: RunSpec) -> str:
    claims = [claim for claim in map(gpu_claim, held) if claim is not None]
    claim = gpu_claim(wanted)
    assert claim is not None
    try:
        refuse_gpus_in_use(claim, claims)
    except GpusInUseError as exception:
        return str(exception)
    return ""


@pytest.mark.parametrize(
    ("service_mask", "wanted", "held", "taken"),
    [
        (None, "0", "0", "GPU 0 is"),
        (None, "0", "1", ""),
        (None, "0,1", "1,2", "GPU 1 is"),
        (None, "2,1,0", "0,2", "GPUs 2, 0 are"),
        # A number of the message counts the entries of the service's mask.
        ("6,4", "4", "4", "GPU 1 is"),
        ("GPU-a1b2,GPU-c3d4", "GPU-c3d4", "GPU-c3d4", "GPU 1 is"),
        ("GPU-a1b2,GPU-c3d4", "GPU-c3d4", "GPU-a1b2", ""),
        # CUDA ignores the case of a UUID and accepts its beginning.
        (None, "GPU-A1", "GPU-a1b2", "GPU GPU-A1 is"),
        ("MIG-a1,MIG-a2", "MIG-a1", "MIG-a2", ""),
        # Two entries of one mask are two GPUs; otherwise a number may be any UUID.
        ("GPU-a1,6", "6", "GPU-a1", ""),
        (None, "6", "GPU-a1", "GPU 6 is"),
    ],
)
def test_masks_are_compared_as_cuda_reads_them(
    service_mask: str | None,
    wanted: str,
    held: str,
    taken: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    if service_mask is not None:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", service_mask)

    message = _refusal(_spec(wanted), _spec(held))

    assert message.startswith(taken)
    assert bool(message) is bool(taken)
    assert not message or "outside this service is not seen" in message


def test_a_run_without_a_mask_counts_as_using_every_gpu() -> None:
    assert "does not say which GPUs" in _refusal(_spec("1"), _spec())
    assert "does not say which GPUs" in _refusal(_spec(), _spec("1"))
    torch_only = _spec(backend="cpu", may_use_cuda=True)
    assert "does not say which GPUs" in _refusal(_spec("1"), torch_only)


def test_runs_that_use_no_gpu_hold_none() -> None:
    assert gpu_claim(RunSpec(argv=SLEEP)) is None
    assert gpu_claim(_spec(backend="cpu")) is None
    assert gpu_claim(_spec(backend="cpu", may_use_cuda=False)) is None
    assert gpu_claim(_spec("-1")) is None


def test_numbers_in_different_orders_cannot_be_told_apart() -> None:
    by_bus = {"cuda_device_order": "PCI_BUS_ID"}
    assert _refusal(_spec("0", **by_bus), _spec("1"))
    assert not _refusal(_spec("0", **by_bus), _spec("1", **by_bus))
    assert not _refusal(_spec("0", cuda_device_order="FASTEST_FIRST"), _spec("1"))


@pytest.mark.anyio
async def test_of_two_starts_at_once_one_is_refused(supervisor: ProcessSupervisor) -> None:
    starts = [supervisor.start(_spec("0"), refuse_busy_gpus=True) for _ in range(4)]
    results = await asyncio.gather(*starts, return_exceptions=True)

    refused = [result for result in results if isinstance(result, GpusInUseError)]
    assert len(refused) == 3, results
    other = await supervisor.start(_spec("1"), refuse_busy_gpus=True)
    assert other.active


@pytest.mark.anyio
async def test_a_plain_start_is_not_refused_and_still_holds_its_gpu(
    supervisor: ProcessSupervisor,
) -> None:
    for spec in (_spec("0"), _spec("0"), _spec()):
        assert (await supervisor.start(spec)).active
    with pytest.raises(GpusInUseError):
        await supervisor.start(_spec("1"), refuse_busy_gpus=True)
    # A start that is not on CUDA is let through, also when Torch may pick a GPU for it.
    torch_only = _spec(backend="cpu", may_use_cuda=True)
    assert (await supervisor.start(torch_only, refuse_busy_gpus=True)).active


@pytest.mark.anyio
@pytest.mark.parametrize("ending", ["cancel", "complete", "spawn", "staging", "abandoned"])
async def test_the_gpu_is_free_when_the_run_has_ended(
    supervisor: ProcessSupervisor, ending: str
) -> None:
    changes: dict[str, Any] = {
        "complete": {"argv": (sys.executable, "-c", "pass")},
        "spawn": {"argv": ("no-such-program-anywhere",)},
        "staging": {
            "staging": (StagingEntry(action=StagingAction.MKDIR, target="twice"),) * 2,
        },
    }.get(ending, {})
    spec = _spec("0", **changes)
    if ending == "abandoned":
        # The caller goes away while the files are written.
        start = asyncio.create_task(supervisor.start(spec, refuse_busy_gpus=True))
        while not supervisor._runs:
            await asyncio.sleep(0)
        start.cancel()
        with pytest.raises(asyncio.CancelledError):
            await start
        (run_id,) = supervisor._runs
    else:
        run_id = (await supervisor.start(spec, refuse_busy_gpus=True)).run_id
    if ending == "cancel":
        with pytest.raises(GpusInUseError):
            await supervisor.start(_spec("0"), refuse_busy_gpus=True)
        await supervisor.cancel(run_id)
    terminal = await supervisor.wait(run_id, timeout=60)
    if ending in ("spawn", "staging"):
        assert (terminal.kind, terminal.reason) == (RunEventKind.FAILED, "launch_failed")

    assert (await supervisor.start(_spec("0"), refuse_busy_gpus=True)).active
