"""Platform-abstraction probes for Windows Job Object tree ownership."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from nw_capabilities.process_supervisor import (
    ProcessSupervisor,
    _claim_windows_job,
    _WindowsJob,
)


class _FakeJobApi:
    def __init__(self) -> None:
        self.created_for: list[int] = []
        self.terminated: list[tuple[int, int]] = []
        self.closed: list[int] = []

    def create_kill_on_close_job(self, pid: int) -> int:
        self.created_for.append(pid)
        return 41

    def terminate_job(self, handle: int, exit_code: int) -> None:
        self.terminated.append((handle, exit_code))

    def close_handle(self, handle: int) -> None:
        self.closed.append(handle)


class _FailingJobApi(_FakeJobApi):
    def create_kill_on_close_job(self, pid: int) -> int:
        self.created_for.append(pid)
        raise OSError("assignment denied")


class _BlockedLauncher:
    pid = 4321

    def __init__(self) -> None:
        self.returncode: int | None = None
        self.kill_calls = 0
        self.wait_calls = 0

    def kill(self) -> None:
        self.kill_calls += 1
        self.returncode = 1

    async def wait(self) -> int:
        self.wait_calls += 1
        return self.returncode or 0


@pytest.mark.anyio
async def test_windows_job_owns_and_kills_survivors_after_root_exit(tmp_path: object) -> None:
    api = _FakeJobApi()
    job = _WindowsJob.assign(1234, api=api)
    supervisor = ProcessSupervisor(run_root=tmp_path / "runs")  # type: ignore[operator]
    record = SimpleNamespace(group_id=1234, windows_job=job)

    await supervisor._terminate_group_survivors(record)  # type: ignore[arg-type]
    job.close()

    assert api.created_for == [1234]
    assert api.terminated == [(41, 1)]
    assert api.closed == [41]


@pytest.mark.anyio
async def test_windows_job_assignment_failure_reaps_blocked_launcher() -> None:
    api = _FailingJobApi()
    launcher = _BlockedLauncher()

    with pytest.raises(OSError, match="assignment denied"):
        await _claim_windows_job(launcher, api=api)  # type: ignore[arg-type]

    assert api.created_for == [4321]
    assert launcher.kill_calls == 1
    assert launcher.wait_calls == 1


def test_windows_job_handle_closes_exactly_once() -> None:
    api = _FakeJobApi()
    job = _WindowsJob.assign(9876, api=api)

    job.close()
    job.close()

    assert api.closed == [41]
