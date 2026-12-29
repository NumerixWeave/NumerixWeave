"""Every stop of a run ends all its processes, keeps its reason, and returns in time."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from nw_capabilities import process_supervisor
from nw_capabilities.contracts import ResourceLimits, RunEventKind, RunSpec
from nw_capabilities.process_supervisor import ProcessSupervisor

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX process groups")

SERVICE = Path(__file__).parent / "fixtures" / "supervising_service.py"
#: Longest any stop below may take; the bounds inside the supervisor add up to less.
STOP_SECONDS = 15.0


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _wait_written(path: Path) -> str:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if path.exists() and path.read_text(encoding="utf-8"):
            return path.read_text(encoding="utf-8")
        time.sleep(0.01)
    raise AssertionError(f"{path} was not written")


def _read_pid(path: Path) -> int:
    return int(_wait_written(path))


def _assert_gone(pid: int, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while _alive(pid):
        assert time.monotonic() < deadline, f"process {pid} survived the end of its run"
        time.sleep(0.01)


@pytest.mark.anyio
async def test_the_grace_belongs_to_the_program_not_to_its_output(
    tmp_path: Path, run_spec: object
) -> None:
    marker = tmp_path / "marker"
    supervisor = ProcessSupervisor(run_root=tmp_path / "runs", terminate_grace_seconds=20)
    try:
        started = await supervisor.start(run_spec("slow-stop", "--marker", str(marker)))
        ready = marker.with_suffix(".ready")
        await asyncio.to_thread(_wait_written, ready)
        cancelled = await asyncio.wait_for(supervisor.cancel(started.run_id), STOP_SECONDS)
    finally:
        await supervisor.shutdown()

    assert marker.read_text(encoding="utf-8") == "stopped"
    assert cancelled.terminal_kind == RunEventKind.CANCELLED
    assert cancelled.exit_code == 0


@pytest.mark.anyio
async def test_a_program_that_never_stops_writing_ends_at_the_output_limit(
    supervisor: ProcessSupervisor, run_spec: object
) -> None:
    # Whether the pipe is full when the limit is reached differs from run to run.
    for _ in range(20):
        started = await supervisor.start(
            run_spec("endless-output", limits=ResourceLimits(max_output_bytes=64 * 1024))
        )
        terminal = await supervisor.wait(started.run_id, timeout=STOP_SECONDS)
        assert terminal.kind == RunEventKind.FAILED
        assert terminal.reason == "output_limit"
        assert started.pid is not None
        _assert_gone(started.pid)


@pytest.mark.anyio
async def test_a_crashed_program_does_not_leave_its_children_running(
    supervisor: ProcessSupervisor, run_spec: object, tmp_path: Path
) -> None:
    child = tmp_path / "child.pid"
    started = await supervisor.start(run_spec("crash-with-child", "--child-pid-file", str(child)))
    terminal = await supervisor.wait(started.run_id, timeout=STOP_SECONDS)

    _assert_gone(_read_pid(child))
    assert terminal.kind == RunEventKind.FAILED
    assert terminal.reason == "process_exit"
    assert terminal.exit_code == -signal.SIGKILL


@pytest.mark.anyio
@pytest.mark.parametrize("ending", ["cancel", "timeout", "shutdown"])
async def test_a_foreign_process_that_holds_the_output_is_reported_not_waited_for(
    tmp_path: Path, run_spec: object, monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    monkeypatch.setattr(process_supervisor, "_KILL_DRAIN_SECONDS", 0.3)
    supervisor = ProcessSupervisor(run_root=tmp_path / "runs", terminate_grace_seconds=0.2)
    child = tmp_path / "child.pid"
    limits = ResourceLimits(wall_time_seconds=3 if ending == "timeout" else None)
    started = await supervisor.start(
        run_spec("escaped-child", "--child-pid-file", str(child), limits=limits)
    )
    child_pid = await asyncio.to_thread(_read_pid, child)
    try:
        if ending == "cancel":
            await asyncio.wait_for(supervisor.cancel(started.run_id), STOP_SECONDS)
        elif ending == "shutdown":
            await asyncio.wait_for(supervisor.shutdown(), 5)
        terminal = await supervisor.wait(started.run_id, timeout=STOP_SECONDS)
        assert terminal.kind == RunEventKind.FAILED
        assert terminal.reason == "cleanup_incomplete"
        assert terminal.error is not None
        expected = {"cancel": "user", "timeout": "timeout", "shutdown": "service_shutdown"}
        assert terminal.error.details == {"reason": expected[ending]}
        assert _alive(child_pid), "a process outside the run group is not the service's to kill"
    finally:
        os.kill(child_pid, signal.SIGKILL)
        await supervisor.shutdown()


@pytest.mark.anyio
async def test_the_end_of_the_service_cuts_a_long_grace_short(
    tmp_path: Path, run_spec: object
) -> None:
    supervisor = ProcessSupervisor(
        run_root=tmp_path / "runs", terminate_grace_seconds=60, shutdown_grace_seconds=0.3
    )
    child = tmp_path / "child.pid"
    started = await supervisor.start(run_spec("ignore-term-tree", "--child-pid-file", str(child)))
    child_pid = await asyncio.to_thread(_read_pid, child)
    cancelling = asyncio.create_task(supervisor.cancel(started.run_id, reason="user"))
    await asyncio.sleep(0.2)
    assert not cancelling.done()

    before = time.monotonic()
    await supervisor.shutdown()
    assert time.monotonic() - before < 4
    _assert_gone(child_pid)
    status = await cancelling
    assert status.terminal_kind == RunEventKind.CANCELLED
    assert supervisor.events(started.run_id)[-1].reason == "user"


@pytest.mark.anyio
async def test_the_run_ends_when_its_guard_is_killed_alone(
    supervisor: ProcessSupervisor, run_spec: object, tmp_path: Path
) -> None:
    child = tmp_path / "child.pid"
    started = await supervisor.start(run_spec("ignore-term-tree", "--child-pid-file", str(child)))
    child_pid = await asyncio.to_thread(_read_pid, child)
    assert started.pid is not None
    os.kill(started.pid, signal.SIGKILL)

    terminal = await supervisor.wait(started.run_id, timeout=STOP_SECONDS)
    _assert_gone(child_pid)
    assert terminal.kind == RunEventKind.FAILED
    assert terminal.reason == "process_exit"


@pytest.mark.anyio
async def test_no_signal_goes_to_a_group_id_that_the_system_may_reuse(
    tmp_path: Path, run_spec: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(process_supervisor, "_KILL_DRAIN_SECONDS", 0.3)
    signals: list[object] = []
    monkeypatch.setattr(
        ProcessSupervisor, "_signal_posix_group", staticmethod(lambda *args: signals.append(args))
    )
    supervisor = ProcessSupervisor(run_root=tmp_path / "runs", terminate_grace_seconds=30)
    child = tmp_path / "child.pid"
    started = await supervisor.start(run_spec("escaped-child", "--child-pid-file", str(child)))
    child_pid = await asyncio.to_thread(_read_pid, child)
    try:
        assert started.pid is not None
        os.killpg(started.pid, signal.SIGKILL)
        # Nothing is left to stop, so the grace is not waited for either.
        terminal = await supervisor.wait(started.run_id, timeout=STOP_SECONDS)
    finally:
        os.kill(child_pid, signal.SIGKILL)
        await supervisor.shutdown()

    assert terminal.reason == "cleanup_incomplete"
    assert terminal.exit_code == -signal.SIGKILL
    assert signals == []


@pytest.mark.anyio
@pytest.mark.parametrize("ending", ["error", "cancel"])
async def test_an_error_while_reading_stops_the_run_and_keeps_its_reason(
    supervisor: ProcessSupervisor, run_spec: object, monkeypatch: pytest.MonkeyPatch, ending: str
) -> None:
    def broken(_line: str, _stream: object) -> object:
        raise LookupError("no such event")

    entered = asyncio.Event()

    async def cancelled_first(record: object, *_args: object) -> None:
        entered.set()
        await record.stop_requested.wait()  # type: ignore[attr-defined]
        raise LookupError("no such event")

    if ending == "error":
        monkeypatch.setattr(process_supervisor, "parse_process_line", broken)
    else:
        monkeypatch.setattr(supervisor, "_emit_process_line", cancelled_first)
    started = await supervisor.start(run_spec("endless-output"))
    if ending == "cancel":
        await asyncio.wait_for(entered.wait(), 60)
        await asyncio.wait_for(supervisor.cancel(started.run_id), STOP_SECONDS)
    terminal = await supervisor.wait(started.run_id, timeout=60)

    assert terminal.reason == "supervisor_error"
    assert terminal.error is not None
    assert terminal.error.details == {
        "reason": "supervisor_error" if ending == "error" else "user",
        "exception_type": "LookupError",
    }


@pytest.mark.anyio
@pytest.mark.parametrize("path", ["bad\x00name", "loop"])
async def test_an_artifact_path_that_cannot_be_resolved_is_rejected(
    supervisor: ProcessSupervisor, path: str
) -> None:
    payload = {"kind": "artifact", "artifact": {"name": "result", "path": path}}
    code = (
        "import os; os.symlink('loop', 'loop'); "
        f"print('NW_RUN_EVENT ' + {json.dumps(payload)!r}, flush=True)"
    )
    started = await supervisor.start(RunSpec(argv=(sys.executable, "-c", code)))
    terminal = await supervisor.wait(started.run_id, timeout=60)
    codes = [
        event.diagnostic.code for event in supervisor.events(started.run_id) if event.diagnostic
    ]

    assert terminal.kind == RunEventKind.COMPLETED
    assert codes == ["artifact_path_rejected"]


@pytest.mark.parametrize("ending", ["exit", "killed", "killed-while-cancelling"])
def test_no_process_outlives_the_service(tmp_path: Path, run_spec: object, ending: str) -> None:
    child = tmp_path / "child.pid"
    program = tmp_path / "program.pid"
    spec: RunSpec = run_spec(
        "ignore-term-tree", "--pid-file", str(program), "--child-pid-file", str(child)
    )
    mode = {"exit": "exit", "killed": "hold", "killed-while-cancelling": "cancel"}[ending]
    service = subprocess.Popen(
        [
            sys.executable,
            str(SERVICE),
            mode,
            str(tmp_path / "runs"),
            spec.model_dump_json(),
            str(child),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        pids = (_read_pid(program), _read_pid(child))
        if ending != "exit":
            assert service.stdout is not None
            assert service.stdout.readline().strip() in {"RUNNING", "CANCELLING"}
            assert all(_alive(pid) for pid in pids)
            service.kill()
        service.wait(timeout=STOP_SECONDS)
        for pid in pids:
            _assert_gone(pid)
    finally:
        if service.poll() is None:
            service.kill()
        service.wait()
        if service.stdout is not None:
            service.stdout.close()
