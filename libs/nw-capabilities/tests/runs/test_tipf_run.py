"""P4-3 TiPF behavior through the provider-neutral process supervisor."""

from __future__ import annotations

import asyncio
import os
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from nw_capabilities.contracts import DocumentSource, RunEventKind, SourceFormat
from nw_capabilities.process_supervisor import ProcessSupervisor
from tipf.capabilities.provider import TipfCapabilityProvider

REPO_ROOT = Path(__file__).resolve().parents[4]
DEMO = REPO_ROOT / "examples/pf/demos/05_binary_allen_cahn_mixed_bc_3d/config.yaml"


def _document(*, name: str, steps: int):
    provider = TipfCapabilityProvider(repository_root=REPO_ROOT)
    parsed = provider.parse(
        DEMO.read_bytes(),
        DocumentSource(format=SourceFormat.YAML, path=str(DEMO)),
    )
    assert parsed.ok and parsed.document is not None
    authored = deepcopy(parsed.document.authored)
    authored["name"] = name
    authored["time"]["n_steps"] = steps
    return provider, parsed.document.model_copy(update={"authored": authored})


def _service_environment() -> dict[str, str]:
    roots = (
        REPO_ROOT / "apps/tipf/src",
        REPO_ROOT / "libs/nw-capabilities/src",
        REPO_ROOT / "libs/tiprpo/src",
        REPO_ROOT / "libs/tisolvers/src",
        REPO_ROOT / "libs/ticonstit/src",
    )
    environment = {
        "PYTHONPATH": os.pathsep.join(str(root) for root in roots),
        "TI_OFFLINE_CACHE": "0",
    }
    if "PATH" in os.environ:
        environment["PATH"] = os.environ["PATH"]
    return environment


def _artifact_path(supervisor: ProcessSupervisor, run_id: str, name: str) -> Path:
    event = next(
        event
        for event in supervisor.events(run_id)
        if event.artifact is not None and event.artifact.name == name
    )
    prefix = f"artifact:{run_id}/"
    relative = event.artifact.handle.handle.removeprefix(prefix)
    path = supervisor.run_root / run_id / relative
    assert path.is_file()
    return path


async def _wait_for_running(supervisor: ProcessSupervisor, run_id: str, timeout: float) -> None:
    """Wait until the run reports its time loop; the run imports TiPF and compiles first."""

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if any(
            event.progress is not None and event.progress.stage == "running"
            for event in supervisor.events(run_id)
        ):
            return
        if supervisor.status(run_id).active is False:
            pytest.fail("TiPF run ended before it reached its manager-owned time loop")
        await asyncio.sleep(0.05)
    pytest.fail(f"TiPF run did not reach its manager-owned time loop within {timeout:.0f} s")


async def _assert_group_is_gone(group_id: int) -> None:
    """The pid of a run leads its process group, and signal 0 reaches any member left in it.

    Killed members count until the system has reaped them, which may follow the end of the run.
    """

    deadline = time.monotonic() + 2.0
    while True:
        try:
            os.killpg(group_id, 0)
        except ProcessLookupError:
            return
        except PermissionError:
            pass  # macOS, for a group whose members are all waiting to be reaped.
        assert time.monotonic() < deadline, f"process group {group_id} survived its run"
        await asyncio.sleep(0.02)


def test_neutral_service_contains_no_tipf_model_or_taichi_initialization_branch() -> None:
    for relative in (
        "libs/nw-capabilities/src/nw_capabilities/services/runs.py",
        "libs/nw-capabilities/src/nw_capabilities/process_supervisor.py",
    ):
        source = (REPO_ROOT / relative).read_text(encoding="utf-8").lower()
        assert "tipf" not in source
        assert "taichi" not in source


@pytest.mark.integration
def test_binary_allen_cahn_cpu_handoffs_cancellation_and_backend_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cold_start_seconds: float,
) -> None:
    asyncio.run(
        _binary_allen_cahn_cpu_handoffs_cancellation_and_backend_restart(
            tmp_path, monkeypatch, cold_start_seconds
        )
    )


async def _binary_allen_cahn_cpu_handoffs_cancellation_and_backend_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cold_start_seconds: float,
) -> None:
    # Every run starts a fresh interpreter with the Taichi offline cache off, so each one
    # imports TiPF and compiles its kernels from scratch before its first step.
    pytest.importorskip("taichi")
    monkeypatch.setenv("TI_BACKEND", "cpu")
    supervisor = ProcessSupervisor(
        run_root=tmp_path / "runs",
        env_allowlist={"HOME"},
        service_environment=_service_environment(),
        terminate_grace_seconds=0.5,
    )
    try:
        provider, smoke_document = _document(name="p4_3_cpu_smoke", steps=2)
        smoke_spec = provider.prepare_run(smoke_document)
        first = await supervisor.start(smoke_spec)
        first_terminal = await supervisor.wait(first.run_id, timeout=cold_start_seconds)
        assert first_terminal.kind == RunEventKind.COMPLETED

        first_events = supervisor.events(first.run_id)
        assert first_events[0].kind == RunEventKind.STARTED
        assert first_events[-1].kind == RunEventKind.COMPLETED
        assert any(event.kind == RunEventKind.PROGRESS for event in first_events)
        assert any(event.kind == RunEventKind.LOG for event in first_events)
        artifact_names = [
            event.artifact.name for event in first_events if event.artifact is not None
        ]
        assert artifact_names.count("handoff-label") == 1
        assert artifact_names.count("handoff-continuous") == 1
        first_label = _artifact_path(supervisor, first.run_id, "handoff-label")
        first_continuous = _artifact_path(supervisor, first.run_id, "handoff-continuous")
        with np.load(first_label) as archive:
            first_phase = archive["phase"].copy()
        with np.load(first_continuous) as archive:
            first_phis = archive["phis"].copy()
            assert int(archive["schema_version"]) == 1

        cancel_provider, cancel_document = _document(name="p4_3_cancel", steps=1_000_000)
        cancel_spec = cancel_provider.prepare_run(cancel_document)
        cancelling = await supervisor.start(cancel_spec)
        await _wait_for_running(supervisor, cancelling.run_id, cold_start_seconds)
        cancelled = await supervisor.cancel(cancelling.run_id, reason="p4-3-test")
        assert cancelled.terminal_kind == RunEventKind.CANCELLED
        assert cancelled.pid is not None
        if os.name != "nt":
            await _assert_group_is_gone(cancelled.pid)

        restarted = await supervisor.start(smoke_spec)
        restarted_terminal = await supervisor.wait(restarted.run_id, timeout=cold_start_seconds)
        assert restarted_terminal.kind == RunEventKind.COMPLETED
        restarted_label = _artifact_path(supervisor, restarted.run_id, "handoff-label")
        restarted_continuous = _artifact_path(supervisor, restarted.run_id, "handoff-continuous")
        with np.load(restarted_label) as archive:
            np.testing.assert_array_equal(archive["phase"], first_phase)
        with np.load(restarted_continuous) as archive:
            np.testing.assert_array_equal(archive["phis"], first_phis)
    finally:
        await supervisor.shutdown()
