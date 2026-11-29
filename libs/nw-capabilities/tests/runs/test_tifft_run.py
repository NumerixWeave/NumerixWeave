"""T4-3 TiFFT provider integration through the neutral process supervisor."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from nw_capabilities.contracts import (
    DocumentSource,
    RunEventKind,
    SourceFormat,
    validate_run_event_order,
)
from nw_capabilities.process_supervisor import ProcessSupervisor
from tifft.capabilities.provider import TifftCapabilityProvider

REPO_ROOT = Path(__file__).resolve().parents[4]
DEMO = "examples/fft/demos/03_linear_elasticity_homogenization/config.yaml"


def _spec(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TI_BACKEND", "cpu")
    provider = TifftCapabilityProvider(repository_root=REPO_ROOT)
    parsed = provider.parse(
        (REPO_ROOT / DEMO).read_bytes(),
        DocumentSource(format=SourceFormat.YAML, path=DEMO),
    )
    assert parsed.ok and parsed.document is not None
    return provider.prepare_run(parsed.document).model_copy(
        update={"env_passthrough": ("PYTHONPATH",)}
    )


def test_tifft_cpu_golden_smoke_projects_contained_artifacts(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The canonical linear-elasticity document completes through the service seam."""

    async def run() -> tuple[object, tuple[object, ...], str]:
        supervisor = ProcessSupervisor(
            run_root=tmp_path / "runs",
            env_allowlist={"HOME"},
            env_passthrough_allowlist={"PYTHONPATH"},
        )
        try:
            started = await supervisor.start(_spec(monkeypatch))
            terminal = await supervisor.wait(started.run_id, timeout=120)
            return terminal, supervisor.events(started.run_id), started.run_id
        finally:
            await supervisor.shutdown()

    terminal, events, run_id = asyncio.run(run())
    assert terminal.kind == RunEventKind.COMPLETED
    assert validate_run_event_order(events) == ()
    artifacts = [event.artifact for event in events if event.artifact is not None]
    assert artifacts
    assert all(item.declared for item in artifacts), [
        (item.name, item.handle.handle, item.declared) for item in artifacts
    ]
    assert all(f"artifact:{run_id}/results/" in item.handle.handle for item in artifacts)


def test_tifft_run_cancellation_reaps_the_supervised_child(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    async def run() -> tuple[object, tuple[object, ...], ProcessSupervisor, str]:
        supervisor = ProcessSupervisor(
            run_root=tmp_path / "runs",
            env_allowlist={"HOME"},
            env_passthrough_allowlist={"PYTHONPATH"},
            terminate_grace_seconds=0.15,
        )
        try:
            started = await supervisor.start(_spec(monkeypatch))
            cancelled = await supervisor.cancel(started.run_id, reason="test")
            return cancelled, supervisor.events(started.run_id), supervisor, started.run_id
        finally:
            await supervisor.shutdown()

    cancelled, events, supervisor, run_id = asyncio.run(run())
    assert cancelled.terminal_kind == RunEventKind.CANCELLED
    assert not supervisor.status(run_id).active
    assert validate_run_event_order(events) == ()
