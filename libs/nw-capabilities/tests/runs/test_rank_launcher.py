"""The runner's launcher mode, with a stand-in for tidist and for the app's rank program."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from nw_capabilities import rank_launcher
from nw_capabilities.contracts import RunEventKind, RunSpec, StagingAction, StagingEntry
from nw_capabilities.process_supervisor import ProcessSupervisor
from nw_capabilities.rank_launcher import (
    STOPPED,
    add_launch_arguments,
    launcher_command,
    launcher_environment,
    parse_launch,
)
from nw_capabilities.rank_output import RANK_OUTPUT_ENV
from nw_capabilities.run_launch import LaunchPlan

PREFIX = "NW_RUN_EVENT "
SOURCE = Path(__file__).resolve().parents[2] / "src"
FIXTURES = Path(__file__).resolve().parent / "fixtures"

#: Starts the ranks in its own process group and fails when one of them does.
LAUNCHER = """
import os, subprocess, sys
from pathlib import Path
count, program = int(sys.argv[2]), sys.argv[3:]
if Path(program[-1]).read_text() == "linger":
    # Leaves a process outside the group behind that holds the output.
    sleeper = [sys.executable, "-c", "import time; time.sleep(120)"]
    left = subprocess.Popen(sleeper, start_new_session=True)
    Path("left.pid").write_text(str(left.pid))
    sys.exit(3)
ranks = [
    subprocess.Popen([sys.executable, "-m", *program], env={**os.environ, "RANK": str(rank)})
    for rank in range(count)
]
sys.exit(1 if any([rank.wait() for rank in ranks]) else 0)
"""
TORCH_RUN = f"""
import sys
sys.path.insert(0, {str(FIXTURES)!r})
from stand_in_launcher import torch_run
sys.exit(torch_run())
"""
RANKS = """
import logging, os, signal, sys, time
from pathlib import Path
from nw_capabilities.rank_output import rank_log_handler, write_rank_failure

rank, mode = int(os.environ["RANK"]), Path(sys.argv[1]).read_text()
stopping = []
if mode == "slow":
    signal.signal(signal.SIGTERM, lambda number, _frame: stopping.append(number))
if mode == "stubborn":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
Path(f"pid{rank}").write_text(str(os.getpid()))
logger = logging.getLogger("app")
logger.addHandler(rank_log_handler(rank))
logger.setLevel(logging.INFO)
logger.info("step 1")
logger.warning("small step " + "x" * 6000)
if mode in ("sleep", "stubborn"):
    time.sleep(120)
if mode == "slow":
    while not stopping:
        time.sleep(0.01)
    # More than a pipe holds: the rank gets to its last line only while somebody reads.
    for line in range(3000):
        print("closing", line, "x" * 100)
    time.sleep(1)
    print("last words")
    sys.stdout.flush()
    Path(f"stopped{rank}").write_text("")
    sys.exit(0)
if mode == "flood":
    # Far more than a pipe holds, so the rank blocks when nobody reads.
    for line in range(20000):
        print("line", line, "x" * 100)
if mode == "fail":
    if rank == 0:
        for line in range(2000):
            print("line", line)
    if rank == 1:
        write_rank_failure("Traceback of rank 1\\nValueError: bad step\\n", rank)
        sys.exit(1)
Path(f"results/rank{rank:04d}").mkdir(parents=True)
Path(f"results/rank{rank:04d}/manifest.json").write_text("{}")
"""
RUNNER = """
import argparse, sys
from pathlib import Path
from nw_capabilities.rank_launcher import add_launch_arguments, parse_launch, run_decomposed

parser = argparse.ArgumentParser()
parser.add_argument("config", type=Path)
parser.add_argument("--backend")
add_launch_arguments(parser)
sys.exit(
    run_decomposed(
        parse_launch(parser, None),
        app_id="mock",
        module="mock_ranks",
        transport="auto",
        artifacts=(("results", "results/rank*/manifest.json"), ("results", "results/*/*")),
        media_type=lambda path: "application/json",
    )
)
"""


@pytest.fixture
def python_path(tmp_path: Path) -> str:
    """``PYTHONPATH`` with the stand-ins in front of the real launchers."""
    modules = tmp_path / "modules"
    for package in ("tidist", "torch", "torch/distributed"):
        (modules / package).mkdir(parents=True)
        (modules / package / "__init__.py").write_text("")
    (modules / "tidist" / "loopback.py").write_text(LAUNCHER)
    (modules / "torch" / "distributed" / "run.py").write_text(TORCH_RUN)
    (modules / "mock_ranks.py").write_text(RANKS)
    (modules / "mock_runner.py").write_text(RUNNER)
    return os.pathsep.join((str(modules), str(SOURCE)))


@pytest.fixture
def start(tmp_path: Path, python_path: str) -> Any:
    """Start the runner with two ranks in ``mode``, in a process group of its own."""
    run = tmp_path / "run"
    run.mkdir()

    def factory(mode: str, unwritable: tuple[str, ...] = ()) -> tuple[subprocess.Popen[str], Path]:
        for name in unwritable:
            # Opening a directory fails for every user, unlike a file without write permission.
            (run / "diagnostics" / name).mkdir(parents=True)
        (run / "config.yaml").write_text(mode)
        flags = ["config.yaml", "--backend", "cpu", "--launcher", "loopback", "--processes", "2"]
        process = subprocess.Popen(
            [sys.executable, "-m", "mock_runner", *flags],
            cwd=run,
            env={**os.environ, "PYTHONPATH": python_path},
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        return process, run

    return factory


def _events(output: str) -> list[dict[str, Any]]:
    lines = [line for line in output.splitlines() if line.startswith(PREFIX)]
    return [json.loads(line[len(PREFIX) :]) for line in lines]


def _logs(events: list[dict[str, Any]], rank: int) -> str:
    logs = [event["log"] for event in events if event["kind"] == "log"]
    return "".join(log["text"] for log in logs if log.get("rank") == rank)


@pytest.mark.skipif(os.name != "posix", reason="a run on Windows has one process")
def test_ranks_report_progress_of_rank_0_and_warnings_of_all(
    start: Any, cold_start_seconds: float
) -> None:
    process, run = start("ok")
    output, _ = process.communicate(timeout=cold_start_seconds)
    events = _events(output)

    assert process.returncode == 0, output
    assert "step 1" in _logs(events, 0)
    assert "step 1" not in _logs(events, 1)
    # Longer than an atomic write to a pipe, so it arrives in pieces.
    for rank in (0, 1):
        assert "small step " + "x" * 6000 in _logs(events, rank)
    assert "step 1" in (run / "diagnostics" / "rank0001.log").read_text()
    paths = [event["artifact"]["path"] for event in events if event["kind"] == "artifact"]
    assert paths == ["results/rank0000/manifest.json", "results/rank0001/manifest.json"]
    assert events[0]["progress"]["fraction"] == 0.0
    assert events[-1]["progress"]["fraction"] == 1.0


@pytest.mark.skipif(os.name != "posix", reason="a run on Windows has one process")
def test_a_failed_rank_shows_its_traceback_within_the_event_limit(
    start: Any, cold_start_seconds: float
) -> None:
    process, run = start("fail")
    output, _ = process.communicate(timeout=cold_start_seconds)
    events = _events(output)

    assert process.returncode == 1
    assert "ValueError: bad step" in _logs(events, 1)
    assert events[-1]["diagnostic"]["code"] == "mock.run.ranks_failed"
    assert "line 0" in output.splitlines()
    assert "line 1999" in output.splitlines()
    assert "line 1000" not in output.splitlines()
    assert "line 1000" in (run / "diagnostics" / "launcher.log").read_text().splitlines()
    assert len(output.splitlines()) < 1000


@pytest.mark.skipif(os.name != "posix", reason="a run on Windows has one process")
def test_sigterm_to_the_group_ends_runner_and_ranks(start: Any, cold_start_seconds: float) -> None:
    process, run = start("sleep")
    deadline = time.monotonic() + cold_start_seconds
    pids = [run / f"pid{rank}" for rank in range(2)]
    while not all(path.exists() and path.read_text() for path in pids):
        assert time.monotonic() < deadline and process.poll() is None
        time.sleep(0.05)

    os.killpg(process.pid, signal.SIGTERM)
    output, _ = process.communicate(timeout=30)

    assert process.returncode == STOPPED
    assert not [event for event in _events(output) if event["kind"] == "diagnostic"]
    for path in pids:
        with pytest.raises(ProcessLookupError):
            os.kill(int(path.read_text()), 0)


@pytest.mark.skipif(os.name != "posix", reason="a run on Windows has one process")
def test_a_log_that_cannot_be_written_does_not_stop_the_reading(
    start: Any, cold_start_seconds: float
) -> None:
    process, run = start("flood", unwritable=("launcher.log", "rank0000.log"))
    try:
        output, _ = process.communicate(timeout=cold_start_seconds)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)

    assert process.returncode == 0, output[-2000:]
    assert output.count("cannot be written") == 1
    # Warnings have a limit of their own. "step 1" shares one with the flood of the other rank,
    # which may come first.
    assert "small step" in _logs(_events(output), 0)
    assert "step 1" in (run / "diagnostics" / "rank0001.log").read_text()


@pytest.mark.skipif(os.name != "posix", reason="a run on Windows has one process")
def test_the_runner_ends_with_the_launcher_and_not_with_the_output(
    start: Any, cold_start_seconds: float
) -> None:
    process, run = start("linger")
    try:
        # What is left behind holds the pipes of the launcher, not those of the runner.
        output, _ = process.communicate(timeout=min(60.0, cold_start_seconds))
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
        if (run / "left.pid").exists():
            os.kill(int((run / "left.pid").read_text()), signal.SIGKILL)

    assert process.returncode == 3
    events = _events(output)
    codes = [event["diagnostic"]["code"] for event in events if event["kind"] == "diagnostic"]
    assert codes == ["run_output_left_open", "mock.run.ranks_failed"]


@pytest.fixture
async def supervised(tmp_path: Path, python_path: str) -> Any:
    """Start a run of two ranks as an app does, on the plan of a torchrun start."""
    supervisor = ProcessSupervisor(
        run_root=tmp_path / "runs",
        service_environment={"PYTHONPATH": python_path},
        terminate_grace_seconds=0.15,
    )

    async def factory(mode: str) -> tuple[ProcessSupervisor, str, Path]:
        plan = LaunchPlan("cuda", 2, "torchrun", "0,1")
        started = await supervisor.start(
            RunSpec(
                argv=(
                    *(sys.executable, "-m", "mock_runner", "config.yaml", "--backend", "cuda"),
                    *plan.runner_arguments(),
                ),
                staging=(
                    StagingEntry(action=StagingAction.WRITE, target="config.yaml", content=mode),
                ),
                **plan.record(),
            )
        )
        return supervisor, started.run_id, tmp_path / "runs" / started.run_id

    yield factory
    await supervisor.shutdown()


async def _rank_pids(
    supervisor: ProcessSupervisor, run_id: str, run: Path, seconds: float
) -> list[int]:
    deadline = time.monotonic() + seconds
    files = [run / f"pid{rank}" for rank in range(2)]
    while not all(path.exists() and path.read_text() for path in files):
        assert supervisor.status(run_id).active, supervisor.events(run_id)
        assert time.monotonic() < deadline
        await asyncio.sleep(0.02)
    return [int(path.read_text()) for path in files]


async def _assert_gone(pids: list[int]) -> None:
    deadline = time.monotonic() + 5
    for pid in pids:
        while True:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            assert time.monotonic() < deadline, f"rank {pid} survived its run"
            await asyncio.sleep(0.02)


@pytest.mark.anyio
@pytest.mark.skipif(os.name != "posix", reason="a run on Windows has one process")
async def test_the_ranks_of_a_torchrun_start_finish_within_their_grace(
    supervised: Any, cold_start_seconds: float
) -> None:
    supervisor, run_id, run = await supervised("slow")
    pids = await _rank_pids(supervisor, run_id, run, cold_start_seconds)

    status = await asyncio.wait_for(supervisor.cancel(run_id), 25)

    assert status.terminal_kind == RunEventKind.CANCELLED
    assert all((run / f"stopped{rank}").exists() for rank in range(2))
    written = (run / "diagnostics" / "launcher.log").read_text().splitlines()
    assert written.count("last words") == 2
    await _assert_gone(pids)


@pytest.mark.anyio
@pytest.mark.skipif(os.name != "posix", reason="a run on Windows has one process")
async def test_the_ranks_of_a_torchrun_start_end_with_a_killed_launcher(
    supervised: Any, cold_start_seconds: float
) -> None:
    supervisor, run_id, run = await supervised("stubborn")
    pids = await _rank_pids(supervisor, run_id, run, cold_start_seconds)

    os.kill(int((run / "launcher.pid").read_text()), signal.SIGKILL)
    terminal = await supervisor.wait(run_id, timeout=25)

    assert terminal.reason == "process_exit"
    await _assert_gone(pids)


def test_the_reader_drains_the_pipe_when_a_line_cannot_be_handled() -> None:
    read, write = os.pipe()
    seen: list[str] = []

    def consume(line: str) -> None:
        seen.append(line)
        if line == "one":
            raise RuntimeError("cannot handle this")

    with os.fdopen(read, "rb") as pipe:
        os.write(write, b"one\ntwo\nthree")
        os.close(write)
        with pytest.raises(RuntimeError, match="cannot handle"):
            rank_launcher._relay(pipe, consume)

    assert seen == ["one", "two", "three"]


def test_launch_commands() -> None:
    loopback = launcher_command("loopback", 3, "app.parallel", "config.yaml")
    torchrun = launcher_command("torchrun", 2, "app.parallel", "config.yaml")

    assert loopback[1:] == ["-m", "tidist.loopback", "-n", "3", "app.parallel", "config.yaml"]
    assert torchrun[1:] == [
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=2",
        "-m",
        "nw_capabilities.rank_guard",
        "-m",
        "app.parallel",
        "config.yaml",
    ]


def test_the_launcher_environment_leaves_no_second_opinion() -> None:
    inherited = {
        "HOME": "runtime-home",
        "NW_TIDIST_TRANSPORT": "nccl",
        "PET_NPROC_PER_NODE": "8",
        "CUDA_VISIBLE_DEVICES": "7",
    }
    common = {"HOME": "runtime-home", "PYTHONUNBUFFERED": "1", RANK_OUTPUT_ENV: "1"}

    assert launcher_environment("cpu", "", inherited) == {
        **common,
        "TI_BACKEND": "cpu",
        "CUDA_VISIBLE_DEVICES": "",
    }
    assert launcher_environment("cuda", "GPU-a,3", inherited) == {
        **common,
        "TI_BACKEND": "cuda",
        "CUDA_VISIBLE_DEVICES": "GPU-a,3",
    }
    ordered = launcher_environment("cuda", "3", inherited, cuda_device_order="PCI_BUS_ID")
    assert ordered["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"


def test_runner_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "untouched")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "untouched")
    parser = argparse.ArgumentParser()
    add_launch_arguments(parser)

    assert parse_launch(parser, []).processes == 1
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "untouched"
    parse_launch(parser, ["--cuda-visible-devices", "GPU-a"])
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-a"
    assert os.environ["CUDA_DEVICE_ORDER"] == "untouched"
    hidden = parse_launch(
        parser, ["--cuda-visible-devices", "-1", "--cuda-device-order", "PCI_BUS_ID"]
    )
    assert not hidden.require_backend
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1"
    assert os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    for flags in (["--processes", "2"], ["--launcher", "loopback"], ["--processes", "0"]):
        with pytest.raises(SystemExit):
            parse_launch(parser, flags)


def test_torchrun_with_transport_auto_warns(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rank_launcher, "_run_launcher", lambda *_: 0)
    arguments = argparse.Namespace(
        config=Path("config.yaml"),
        backend="cuda",
        launcher="torchrun",
        processes=2,
        cuda_visible_devices="0,1",
        cuda_device_order="PCI_BUS_ID",
    )
    for transport in ("auto", "nccl"):
        rank_launcher.run_decomposed(
            arguments,
            app_id="mock",
            module="mock_ranks",
            transport=transport,
            artifacts=(),
            media_type=str,
        )

    warnings = [
        event["diagnostic"]
        for event in _events(capsys.readouterr().out)
        if event["kind"] == "diagnostic"
    ]
    assert [item["code"] for item in warnings] == ["mock.run.transport_through_host"]
    assert warnings[0]["severity"] == "warning"
