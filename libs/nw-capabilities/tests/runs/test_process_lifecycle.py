"""Real subprocess concurrency, cancellation, disconnect, and shutdown tests."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

import pytest

from nw_capabilities.contracts import RunEventKind, validate_run_event_order
from nw_capabilities.process_supervisor import ProcessSupervisor

HOSTILE_PROCESS = Path(__file__).parent / "fixtures" / "hostile_process.py"


class _BarrierSupervisor(ProcessSupervisor):
    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self.stage_entered = threading.Event()
        self.release_stage = threading.Event()
        self.spawn_calls = 0

    def _stage(self, record: object) -> None:
        self.stage_entered.set()
        if not self.release_stage.wait(timeout=3):
            raise TimeoutError("test did not release staging barrier")
        super()._stage(record)  # type: ignore[arg-type]

    async def _spawn(self, record: object) -> asyncio.subprocess.Process:
        self.spawn_calls += 1
        return await super()._spawn(record)  # type: ignore[arg-type]


async def _wait_for_file(path: Path, timeout: float = 3.0) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists() and path.read_text(encoding="utf-8").strip():
            return path.read_text(encoding="utf-8").strip()
        await __import__("asyncio").sleep(0.02)
    raise AssertionError(f"{path} was not written")


def _pid_exists(pid: int) -> bool:
    if os.name == "nt":
        import ctypes

        process = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
        if process:
            ctypes.windll.kernel32.CloseHandle(process)
            return True
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


async def _wait_pid_gone(pid: int, timeout: float = 3.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_exists(pid):
            return
        await __import__("asyncio").sleep(0.02)
    raise AssertionError(f"process {pid} survived group termination")


@pytest.mark.anyio
async def test_structured_and_plain_events_are_ordered_and_terminal_once(
    supervisor: ProcessSupervisor,
    run_spec: object,
) -> None:
    started = await supervisor.start(run_spec("events", "--tag", "mixed"))
    terminal = await supervisor.wait(started.run_id, timeout=5)
    events = supervisor.events(started.run_id)

    assert terminal.kind == RunEventKind.COMPLETED
    assert validate_run_event_order(events) == ()
    assert len([event for event in events if event.is_terminal]) == 1
    assert {event.log.stream.value for event in events if event.log is not None} == {
        "stdout",
        "stderr",
    }
    assert any(event.kind == RunEventKind.PROGRESS for event in events)


@pytest.mark.anyio
async def test_two_concurrent_runs_stay_isolated(
    supervisor: ProcessSupervisor,
    run_spec: object,
) -> None:
    first = await supervisor.start(run_spec("concurrent", "--tag", "first"))
    second = await supervisor.start(run_spec("concurrent", "--tag", "second"))
    await supervisor.wait(first.run_id, timeout=5)
    await supervisor.wait(second.run_id, timeout=5)

    first_text = "".join(event.log.text for event in supervisor.events(first.run_id) if event.log)
    second_text = "".join(event.log.text for event in supervisor.events(second.run_id) if event.log)
    assert "first:" in first_text and "second:" not in first_text
    assert "second:" in second_text and "first:" not in second_text


@pytest.mark.anyio
async def test_cancel_kills_descendants_with_graceful_escalation(
    supervisor: ProcessSupervisor,
    run_spec: object,
    tmp_path: Path,
) -> None:
    child_pid_path = tmp_path / "child.pid"
    started = await supervisor.start(
        run_spec("ignore-term-tree", "--child-pid-file", str(child_pid_path))
    )
    child_pid = int(await _wait_for_file(child_pid_path))

    cancelled = await supervisor.cancel(started.run_id, reason="user")
    await _wait_pid_gone(child_pid)
    events = supervisor.events(started.run_id)

    assert cancelled.terminal_kind == RunEventKind.CANCELLED
    assert len([event for event in events if event.is_terminal]) == 1
    assert not supervisor.status(started.run_id).active


@pytest.mark.anyio
async def test_disconnect_policy_and_shutdown_reap_every_process(
    supervisor: ProcessSupervisor,
    run_spec: object,
    tmp_path: Path,
) -> None:
    disconnect_pid = tmp_path / "disconnect.pid"
    disconnected = await supervisor.start(run_spec("sleep", "--pid-file", str(disconnect_pid)))
    pid = int(await _wait_for_file(disconnect_pid))
    await supervisor.handle_disconnect(disconnected.run_id)
    await _wait_pid_gone(pid)
    assert supervisor.status(disconnected.run_id).terminal_kind == RunEventKind.CANCELLED

    shutdown_pid = tmp_path / "shutdown.pid"
    active = await supervisor.start(run_spec("sleep", "--pid-file", str(shutdown_pid)))
    second_pid = int(await _wait_for_file(shutdown_pid))
    await supervisor.shutdown()
    await _wait_pid_gone(second_pid)
    assert supervisor.status(active.run_id).terminal_kind == RunEventKind.CANCELLED


@pytest.mark.skipif(os.name == "nt", reason="POSIX owner-pipe contract")
@pytest.mark.anyio
async def test_posix_guard_kills_exact_run_group_when_owner_pipe_closes(
    tmp_path: Path,
) -> None:
    provider_pid_path = tmp_path / "provider.pid"
    child_pid_path = tmp_path / "child.pid"
    status_read, status_write = os.pipe()
    try:
        guard = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "import sys; "
            "from nw_capabilities.process_supervisor import _posix_run_guard; "
            "_posix_run_guard(int(sys.argv[1]))",
            str(status_write),
            cwd=tmp_path,
            env=os.environ.copy(),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
            pass_fds=(status_write,),
        )
    finally:
        os.close(status_write)
    assert guard.stdin is not None
    payload = json.dumps(
        {
            "argv": [
                sys.executable,
                str(HOSTILE_PROCESS),
                "ignore-term-tree",
                "--pid-file",
                str(provider_pid_path),
                "--child-pid-file",
                str(child_pid_path),
            ],
            "cwd": str(tmp_path),
            "env": os.environ.copy(),
        },
        separators=(",", ":"),
    ).encode("utf-8")
    guard.stdin.write(payload + b"\n")
    await guard.stdin.drain()
    status = json.loads(await asyncio.to_thread(os.read, status_read, 4096))
    os.close(status_read)
    assert status["ok"] is True

    provider_pid = int(await _wait_for_file(provider_pid_path))
    child_pid = int(await _wait_for_file(child_pid_path))
    guard_group = os.getpgid(guard.pid)
    assert guard_group == guard.pid
    assert os.getpgid(provider_pid) == guard_group
    assert os.getpgid(child_pid) == guard_group

    # Closing the capability service's ownership pipe models a forced service
    # death. The hostile provider ignores SIGTERM, but the exact run group must
    # still be reaped without touching any other concurrently owned group.
    guard.stdin.close()
    await asyncio.wait_for(guard.wait(), timeout=3)
    await _wait_pid_gone(provider_pid)
    await _wait_pid_gone(child_pid)
    assert guard.returncode == -signal.SIGKILL


@pytest.mark.anyio
async def test_crash_is_failed_not_inferred_from_stdout(
    supervisor: ProcessSupervisor,
    run_spec: object,
) -> None:
    started = await supervisor.start(run_spec("crash"))
    terminal = await supervisor.wait(started.run_id, timeout=5)
    assert terminal.kind == RunEventKind.FAILED
    assert terminal.exit_code == 7
    assert terminal.error is not None


@pytest.mark.anyio
async def test_launch_failure_is_registered_and_immediately_terminal(
    supervisor: ProcessSupervisor,
    run_spec: object,
    tmp_path: Path,
) -> None:
    started = await supervisor.start(
        run_spec("events").model_copy(update={"argv": (str(tmp_path / "missing-executable"),)})
    )
    terminal = await supervisor.wait(started.run_id, timeout=1)

    assert terminal.kind == RunEventKind.FAILED
    assert terminal.reason == "launch_failed"
    assert not supervisor.status(started.run_id).active


@pytest.mark.anyio
async def test_cancelling_start_during_staging_terminalizes_and_cleans_up(
    tmp_path: Path,
    run_spec: object,
) -> None:
    supervisor = _BarrierSupervisor(run_root=tmp_path / "runs")
    start_task = asyncio.create_task(supervisor.start(run_spec("sleep")))
    try:
        assert await asyncio.to_thread(supervisor.stage_entered.wait, 1)
        run_id = next(iter(supervisor._runs))
        run_directory = supervisor._runs[run_id].run_directory

        start_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await start_task
        status = supervisor.status(run_id)
        assert status.terminal_kind == RunEventKind.CANCELLED
        assert not status.active

        supervisor.release_stage.set()
        deadline = time.monotonic() + 2
        while run_directory.exists() and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        assert not run_directory.exists()
        assert supervisor.spawn_calls == 0
    finally:
        supervisor.release_stage.set()


@pytest.mark.anyio
async def test_shutdown_racing_staging_finishes_promptly_and_prevents_spawn(
    tmp_path: Path,
    run_spec: object,
) -> None:
    supervisor = _BarrierSupervisor(run_root=tmp_path / "runs")
    start_task = asyncio.create_task(supervisor.start(run_spec("sleep")))
    try:
        assert await asyncio.to_thread(supervisor.stage_entered.wait, 1)
        run_id = next(iter(supervisor._runs))
        run_directory = supervisor._runs[run_id].run_directory

        await asyncio.wait_for(supervisor.shutdown(), timeout=0.5)
        assert supervisor.status(run_id).terminal_kind == RunEventKind.CANCELLED

        supervisor.release_stage.set()
        status = await asyncio.wait_for(start_task, timeout=2)
        assert status.terminal_kind == RunEventKind.CANCELLED
        assert supervisor.spawn_calls == 0
        assert not run_directory.exists()
    finally:
        supervisor.release_stage.set()
        if not start_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(start_task), timeout=1)
            except (TimeoutError, asyncio.CancelledError):
                start_task.cancel()
        for record in tuple(supervisor._runs.values()):
            if record.process is not None and not record.done.is_set():
                await supervisor.cancel(record.run_id)
