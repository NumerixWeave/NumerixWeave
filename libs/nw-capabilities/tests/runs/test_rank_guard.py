"""No rank survives its run, whether or not the launcher moves it out of the run group."""

from __future__ import annotations

import asyncio
import importlib.util
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from nw_capabilities.contracts import (
    ResourceLimits,
    RunEvent,
    RunEventKind,
    RunSpec,
    StagingAction,
    StagingEntry,
)
from nw_capabilities.process_supervisor import ProcessSupervisor

pytestmark = pytest.mark.skipif(os.name == "nt", reason="POSIX process groups")

FIXTURES = Path(__file__).parent / "fixtures"
LAUNCHER = FIXTURES / "stand_in_launcher.py"
SERVICE = FIXTURES / "supervising_service.py"
#: Longest any stop below may take. The stand-in for torchrun would wait 30 s.
STOP_SECONDS = 15.0


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _pids(directory: Path, ranks: int = 2, timeout: float = 60.0) -> list[tuple[int, int]]:
    """Wait for the ranks and return each one's pid and parent pid (its rank guard)."""

    deadline = time.monotonic() + timeout
    files = [directory / f"rank{number}.pid" for number in range(ranks)]
    while not all(path.exists() for path in files):
        assert time.monotonic() < deadline, f"the ranks did not start in {directory}"
        time.sleep(0.01)
    pairs = [path.read_text(encoding="utf-8").split() for path in files]
    return [(int(pid), int(parent)) for pid, parent in pairs]


def _assert_gone(pairs: list[tuple[int, int]], timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    for pid in {pid for pair in pairs for pid in pair}:
        while _alive(pid):
            assert time.monotonic() < deadline, f"process {pid} survived the end of its run"
            time.sleep(0.01)


def _spec(role: str, directory: Path, *args: str, **overrides: object) -> RunSpec:
    guarded = role != "flat"
    options = ("--guarded", *args) if guarded else args
    return RunSpec.model_validate(
        {
            "argv": (sys.executable, str(LAUNCHER), role, str(directory), *options),
            "lifeline": guarded,
            **overrides,
        }
    )


@pytest.mark.anyio
@pytest.mark.parametrize("ending", ["cancel", "timeout", "output_limit", "event_limit", "shutdown"])
@pytest.mark.parametrize("on_term", ["obey", "ignore"])
@pytest.mark.parametrize("launcher", ["flat", "elastic", "runner"])
async def test_every_ending_reaches_every_rank_and_keeps_its_reason(
    tmp_path: Path, launcher: str, on_term: str, ending: str
) -> None:
    supervisor = ProcessSupervisor(
        run_root=tmp_path / "runs",
        terminate_grace_seconds=0.5,
        max_events_per_run=64 if ending == "event_limit" else 100_000,
    )
    bystander = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    noisy = ("--noisy",) if ending.endswith("_limit") else ()
    wall_time = 15 if ending == "timeout" else 0
    limits = ResourceLimits(
        wall_time_seconds=wall_time or None,
        max_output_bytes=64 * 1024 if ending == "output_limit" else None,
    )
    try:
        started = await supervisor.start(
            _spec(launcher, tmp_path, "--on-term", on_term, *noisy, limits=limits)
        )
        pairs = await asyncio.to_thread(_pids, tmp_path)
        if ending == "cancel":
            await asyncio.wait_for(supervisor.cancel(started.run_id), STOP_SECONDS)
        elif ending == "shutdown":
            await asyncio.wait_for(supervisor.shutdown(), 5)
        terminal = await supervisor.wait(started.run_id, timeout=wall_time + STOP_SECONDS)

        await asyncio.to_thread(_assert_gone, pairs)
        assert bystander.poll() is None
        reasons = {"cancel": "user", "shutdown": "service_shutdown"}
        assert terminal.reason == reasons.get(ending, ending)
        cancelled = ending in reasons
        assert terminal.kind == (RunEventKind.CANCELLED if cancelled else RunEventKind.FAILED)
    finally:
        await supervisor.shutdown()
        bystander.kill()
        bystander.wait()


@pytest.mark.anyio
@pytest.mark.parametrize("launcher", ["elastic", "runner"])
async def test_a_run_can_ask_for_a_grace_that_reaches_its_ranks(
    supervisor: ProcessSupervisor, tmp_path: Path, launcher: str
) -> None:
    # The supervisor's own grace, 0.15 s, is shorter than what the ranks need.
    started = await supervisor.start(
        _spec(
            launcher,
            tmp_path,
            *("--on-term", "slow"),
            limits=ResourceLimits(terminate_grace_seconds=20),
        )
    )
    pairs = await asyncio.to_thread(_pids, tmp_path)
    status = await asyncio.wait_for(supervisor.cancel(started.run_id), STOP_SECONDS)

    assert status.terminal_kind == RunEventKind.CANCELLED
    assert all((tmp_path / f"rank{number}.stopped").exists() for number in range(2))
    _assert_gone(pairs)


@pytest.mark.anyio
async def test_a_stop_during_the_start_of_the_ranks_leaves_none_behind(
    supervisor: ProcessSupervisor, tmp_path: Path
) -> None:
    started = await supervisor.start(_spec("elastic", tmp_path, "--spawn-delay", "30"))
    pairs = await asyncio.to_thread(_pids, tmp_path, 1)
    await asyncio.wait_for(supervisor.cancel(started.run_id), STOP_SECONDS)
    await asyncio.to_thread(_assert_gone, pairs)


@pytest.mark.anyio
@pytest.mark.parametrize("victim", ["launcher", "run_guard", "rank_guard"])
@pytest.mark.parametrize("role", ["elastic", "runner"])
async def test_the_ranks_end_when_a_process_above_them_is_killed(
    supervisor: ProcessSupervisor, tmp_path: Path, role: str, victim: str
) -> None:
    # The runner reads the output to its end, so it outlives a launcher killed alone.
    started = await supervisor.start(_spec(role, tmp_path, "--on-term", "ignore"))
    pairs = await asyncio.to_thread(_pids, tmp_path)
    assert started.pid is not None
    launcher = int(
        subprocess.run(
            ["ps", "-o", "ppid=", "-p", str(pairs[0][1])],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    victims = {"launcher": launcher, "run_guard": started.pid, "rank_guard": pairs[0][1]}
    os.kill(victims[victim], signal.SIGKILL)
    if victim == "rank_guard":
        # The launcher sees one rank fail and waits for the other, as torchrun does.
        await asyncio.to_thread(_assert_gone, pairs[:1])
        await asyncio.wait_for(supervisor.cancel(started.run_id), STOP_SECONDS)
    else:
        terminal = await supervisor.wait(started.run_id, timeout=STOP_SECONDS)
        assert terminal.reason == "process_exit"
    await asyncio.to_thread(_assert_gone, pairs)


@pytest.mark.anyio
@pytest.mark.parametrize("output", ["quiet", "loud"])
@pytest.mark.parametrize("launcher", ["elastic", "runner"])
async def test_what_a_finished_rank_leaves_behind_ends_with_the_run(
    supervisor: ProcessSupervisor, tmp_path: Path, launcher: str, output: str
) -> None:
    started = await supervisor.start(_spec(launcher, tmp_path, "--leave-child", output))
    terminal = await supervisor.wait(started.run_id, timeout=60)
    children = [int((tmp_path / f"child{number}.pid").read_text()) for number in range(2)]

    assert terminal.kind == RunEventKind.COMPLETED
    await asyncio.to_thread(_assert_gone, [(pid, pid) for pid in children])


@pytest.mark.parametrize("ending", ["exit", "hold", "cancel"])
@pytest.mark.parametrize("launcher", ["flat", "elastic", "runner"])
def test_no_rank_outlives_the_service(tmp_path: Path, launcher: str, ending: str) -> None:
    spec = _spec(launcher, tmp_path, "--on-term", "ignore")
    files = [str(tmp_path / f"rank{number}.pid") for number in range(2)]
    service = subprocess.Popen(
        [
            sys.executable,
            str(SERVICE),
            ending,
            str(tmp_path / "runs"),
            spec.model_dump_json(),
            *files,
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        pairs = _pids(tmp_path)
        if ending != "exit":
            assert service.stdout is not None
            assert service.stdout.readline().strip() in {"RUNNING", "CANCELLING"}
            assert all(_alive(pid) for pid, _ in pairs)
            service.kill()
        service.wait(timeout=STOP_SECONDS)
        _assert_gone(pairs)
    finally:
        if service.poll() is None:
            service.kill()
        service.wait()
        if service.stdout is not None:
            service.stdout.close()


@pytest.mark.anyio
@pytest.mark.parametrize("launcher", ["flat", "elastic"])
async def test_a_failing_rank_ends_the_run_and_its_traceback_arrives(
    supervisor: ProcessSupervisor, tmp_path: Path, launcher: str
) -> None:
    started = await supervisor.start(_spec(launcher, tmp_path, "--fail-rank", "1"))
    terminal = await supervisor.wait(started.run_id, timeout=60)
    text = "".join(event.log.text for event in supervisor.events(started.run_id) if event.log)

    assert terminal.reason == "process_exit"
    assert terminal.exit_code == 1
    assert "rank 1 has failed on purpose" in text
    await asyncio.to_thread(_assert_gone, _pids(tmp_path))


@pytest.mark.anyio
async def test_a_start_that_fails_after_the_launch_leaves_no_rank(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    supervisor = ProcessSupervisor(run_root=tmp_path / "runs")

    async def broken_report(_reader: asyncio.StreamReader) -> dict[str, object]:
        await asyncio.to_thread(_pids, tmp_path)
        raise OSError("the report was lost")

    monkeypatch.setattr(supervisor, "_read_launch_report", broken_report)
    status = await supervisor.start(_spec("elastic", tmp_path, "--on-term", "ignore"))

    assert status.terminal_kind == RunEventKind.FAILED
    assert supervisor.events(status.run_id)[-1].reason == "launch_failed"
    await asyncio.to_thread(_assert_gone, _pids(tmp_path))


@pytest.mark.anyio
async def test_the_grace_of_a_run_is_capped_and_other_runs_keep_the_default(
    supervisor: ProcessSupervisor,
) -> None:
    def grace(**limits: float) -> float:
        spec = RunSpec(argv=("program",), limits=ResourceLimits(**limits))
        return supervisor._validate_spec(spec).terminate_grace_seconds

    assert grace() == 0.15
    assert grace(terminate_grace_seconds=10) == 10
    assert grace(terminate_grace_seconds=3600) == 30


@pytest.mark.anyio
async def test_a_program_without_a_lifeline_still_reads_an_empty_standard_input(
    supervisor: ProcessSupervisor,
) -> None:
    code = "import sys; raise SystemExit(len(sys.stdin.read()))"
    started = await supervisor.start(RunSpec(argv=(sys.executable, "-c", code)))
    terminal: RunEvent = await supervisor.wait(started.run_id, timeout=60)
    assert terminal.kind == RunEventKind.COMPLETED


def _guard(*args: str, stdin: int, own_session: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "nw_capabilities.rank_guard", *args],
        stdin=stdin,
        start_new_session=own_session,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_the_rank_guard_refuses_what_it_cannot_guard() -> None:
    read_fd, write_fd = os.pipe()
    try:
        no_lifeline = _guard("-c", "pass", stdin=subprocess.DEVNULL)
        no_group = _guard("-c", "pass", stdin=read_fd, own_session=False)
        no_program = _guard(stdin=read_fd)
    finally:
        os.close(read_fd)
        os.close(write_fd)
    assert (no_lifeline.returncode, no_group.returncode, no_program.returncode) == (2, 2, 2)
    assert "lifeline" in no_lifeline.stderr
    assert "process group" in no_group.stderr
    assert "module" in no_program.stderr


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("pass", 0),
        ("raise SystemExit(7)", 7),
        ("import os; os.kill(os.getpid(), 9)", 137),
        ("raise SystemExit(len(__import__('sys').stdin.read()))", 0),
    ],
)
def test_the_rank_guard_returns_the_status_of_its_rank(code: str, expected: int) -> None:
    read_fd, write_fd = os.pipe()
    try:
        assert _guard("-c", code, stdin=read_fd).returncode == expected
    finally:
        os.close(read_fd)
        os.close(write_fd)


@pytest.mark.anyio
@pytest.mark.parametrize("ending", ["cancel", "complete"])
async def test_the_ranks_of_the_real_loopback_launcher_end_with_the_run(
    tmp_path: Path, cold_start_seconds: float, ending: str
) -> None:
    if importlib.util.find_spec("tidist") is None:
        pytest.skip("nw-tidist is not installed")
    wait = "import time; time.sleep(600)" if ending == "cancel" else ""
    target = (
        "import os, pathlib\n"
        f"d = pathlib.Path({str(tmp_path)!r})\n"
        "k = os.environ['RANK']\n"
        "(d / f'w{k}').write_text(f'{os.getpid()} {os.getppid()}')\n"
        "(d / f'w{k}').rename(d / f'rank{k}.pid')\n"
        f"{wait}\n"
    )
    supervisor = ProcessSupervisor(run_root=tmp_path / "runs")
    try:
        started = await supervisor.start(
            RunSpec(
                argv=(sys.executable, "-m", "tidist.loopback", "-n", "2", "target.py"),
                staging=(
                    StagingEntry(action=StagingAction.WRITE, target="target.py", content=target),
                ),
            )
        )
        pairs = await asyncio.to_thread(_pids, tmp_path, 2, cold_start_seconds)
        if ending == "cancel":
            await asyncio.wait_for(supervisor.cancel(started.run_id), STOP_SECONDS)
        terminal = await supervisor.wait(started.run_id, timeout=cold_start_seconds)
        await asyncio.to_thread(_assert_gone, pairs)
    finally:
        await supervisor.shutdown()
    expected = {"cancel": RunEventKind.CANCELLED, "complete": RunEventKind.COMPLETED}
    assert terminal.kind == expected[ending]


@pytest.mark.anyio
@pytest.mark.parametrize("on_term", ["slow", "ignore"])
async def test_the_ranks_of_the_real_torch_launcher_end_with_the_run(
    tmp_path: Path, cold_start_seconds: float, on_term: str
) -> None:
    if importlib.util.find_spec("torch") is None or not sys.platform.startswith("linux"):
        pytest.skip("needs torch on Linux")
    grace = 10 if on_term == "slow" else 1
    supervisor = ProcessSupervisor(run_root=tmp_path / "runs")
    try:
        started = await supervisor.start(
            RunSpec(
                argv=(
                    *(sys.executable, "-m", "torch.distributed.run"),
                    *("--standalone", "--nproc-per-node=2", "-m", "nw_capabilities.rank_guard"),
                    *(str(LAUNCHER), "rank", str(tmp_path), "--guarded", "--on-term", on_term),
                ),
                lifeline=True,
                limits=ResourceLimits(terminate_grace_seconds=grace),
            )
        )
        pairs = await asyncio.to_thread(_pids, tmp_path, 2, cold_start_seconds)
        status = await asyncio.wait_for(supervisor.cancel(started.run_id), STOP_SECONDS)
        await asyncio.to_thread(_assert_gone, pairs)
    finally:
        await supervisor.shutdown()
    assert status.terminal_kind == RunEventKind.CANCELLED
    stopped = [(tmp_path / f"rank{number}.stopped").exists() for number in range(2)]
    assert stopped == [on_term == "slow"] * 2
