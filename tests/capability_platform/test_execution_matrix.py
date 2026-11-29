"""X4-2 real three-app CPU execution through one neutral supervisor."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from nw_capabilities.contracts import (
    DocumentSource,
    RunEventKind,
    RunSpec,
    SourceFormat,
)
from nw_capabilities.process_supervisor import ProcessSupervisor
from tifem.capabilities.provider import TifemCapabilityProvider
from tifft.capabilities.provider import TifftCapabilityProvider
from tipf.capabilities.provider import TipfCapabilityProvider

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class ExecutionCase:
    app_id: str
    provider_type: type[Any]
    config: str


CASES = (
    ExecutionCase(
        "tifem",
        TifemCapabilityProvider,
        "examples/fem/demos/00_elastic_smoke/config.yaml",
    ),
    ExecutionCase(
        "tifft",
        TifftCapabilityProvider,
        "examples/fft/demos/03_linear_elasticity_homogenization/config.yaml",
    ),
    ExecutionCase(
        "tipf",
        TipfCapabilityProvider,
        "examples/pf/demos/05_binary_allen_cahn_mixed_bc_3d/config.yaml",
    ),
)


def _probe() -> dict[str, Any]:
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "nw_capabilities",
            "probe",
            "--json",
            "--required-protocol",
            "1.0.0",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


def _provider(case: ExecutionCase) -> Any:
    return case.provider_type(repository_root=REPO_ROOT)


def _document(case: ExecutionCase) -> Any:
    provider = _provider(case)
    path = REPO_ROOT / case.config
    parsed = provider.parse(
        path.read_bytes(),
        DocumentSource(format=SourceFormat.YAML, path=str(path)),
    )
    assert parsed.ok and parsed.document is not None, parsed.diagnostics
    return parsed.document


def _pid_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


async def _wait_pid_gone(pid: int, timeout: float = 5.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while _pid_exists(pid) and asyncio.get_running_loop().time() < deadline:
        await asyncio.sleep(0.02)
    assert not _pid_exists(pid), f"provider process {pid} survived cleanup"


def _specs(monkeypatch: pytest.MonkeyPatch) -> dict[str, RunSpec]:
    monkeypatch.setenv("TI_BACKEND", "cpu")
    specs = {case.app_id: _provider(case).prepare_run(_document(case)) for case in CASES}
    assert set(specs) == {"tifem", "tifft", "tipf"}
    assert all(spec.backend == "cpu" for spec in specs.values())
    assert all(isinstance(spec, RunSpec) for spec in specs.values())
    return specs


def _save_reopen_and_detect(tmp_path: Path) -> None:
    providers = {case.app_id: _provider(case) for case in CASES}
    for case in CASES:
        provider = providers[case.app_id]
        document = _document(case)
        rendered = provider.render(document, "canonical", SourceFormat.YAML)
        saved = tmp_path / f"{case.app_id}.yaml"
        saved.write_text(rendered.text, encoding="utf-8")

        candidates = {
            app_id: candidate_provider.recognize(saved.read_bytes(), document.source)
            for app_id, candidate_provider in providers.items()
        }
        winner = max(candidates, key=lambda app_id: candidates[app_id].score)
        assert winner == case.app_id
        reopened = provider.parse(saved.read_bytes(), document.source)
        assert reopened.ok and reopened.document is not None
        assert reopened.document.app_id == case.app_id


async def _exercise_execution_matrix(
    supervisor: ProcessSupervisor,
    specs: dict[str, RunSpec],
) -> None:
    # A failed TiFFT-owned run must not poison the shared supervisor or the
    # other providers. It deliberately produces no required artifact.
    failed_spec = specs["tifft"].model_copy(
        update={
            "argv": (sys.executable, "-c", "raise SystemExit(9)"),
            "artifacts": (),
        }
    )
    failed = await supervisor.start(failed_spec)
    failed_terminal = await supervisor.wait(failed.run_id, timeout=10)
    assert failed_terminal.kind == RunEventKind.FAILED
    assert failed_terminal.exit_code == 9

    for case in CASES:
        started = await supervisor.start(specs[case.app_id])
        terminal = await supervisor.wait(started.run_id, timeout=90)
        events = supervisor.events(started.run_id)
        assert terminal.kind == RunEventKind.COMPLETED
        assert terminal.exit_code == 0
        assert [event.sequence for event in events] == list(range(len(events)))
        assert any(event.kind == RunEventKind.PROGRESS for event in events)
        artifacts = [event.artifact for event in events if event.artifact is not None]
        assert artifacts, f"{case.app_id} completed without an artifact"
        for artifact in artifacts:
            resolved = supervisor.resolve_artifact(artifact.handle.handle)
            assert resolved.is_file()
            with resolved.open("rb") as stream:
                assert stream.read(1), f"{case.app_id} emitted an empty artifact"

    # Cancel a real provider-produced TiFFT spec after it is owned by the same
    # supervisor. The child may still be importing when cancellation arrives.
    cancelling = await supervisor.start(specs["tifft"])
    assert cancelling.pid is not None
    cancelled = await supervisor.cancel(cancelling.run_id, reason="x4-2-matrix")
    assert cancelled.terminal_kind == RunEventKind.CANCELLED
    await _wait_pid_gone(cancelling.pid)

    # Shutdown owns the same process-tree cleanup contract as sidecar exit.
    shutdown_spec = specs["tifem"].model_copy(
        update={
            "argv": (sys.executable, "-c", "import time; time.sleep(30)"),
            "artifacts": (),
        }
    )
    active = await supervisor.start(shutdown_spec)
    assert active.pid is not None
    await supervisor.shutdown()
    await _wait_pid_gone(active.pid)
    assert supervisor.status(active.run_id).terminal_kind == RunEventKind.CANCELLED


@pytest.mark.e2e
def test_three_app_packaged_execution_matrix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    demo_meshes,
) -> None:
    demo_meshes("fem00_block")
    probe = _probe()
    assert probe["classification"] == "ready"
    assert probe["server_dependencies"] == {"fastapi": True, "uvicorn": True}
    assert {
        provider["app_id"]
        for provider in probe["providers"]
        if provider["classification"] == "available"
    } == {"tifem", "tifft", "tipf"}

    _save_reopen_and_detect(tmp_path)
    specs = _specs(monkeypatch)
    supervisor = ProcessSupervisor(
        run_root=tmp_path / "runs",
        env_allowlist=("HOME",),
        terminate_grace_seconds=0.5,
    )
    asyncio.run(_exercise_execution_matrix(supervisor, specs))

    # A provider child failure/cancellation never mutates installed discovery.
    assert _probe()["classification"] == "ready"
