"""Launchers and ranks that behave like the real ones, without Torch or Taichi.

``flat`` keeps its ranks in its own process group, as ``tidist.loopback`` does.
``elastic`` gives each rank a session of its own, as ``torch.distributed.run`` does:
it forwards SIGTERM to the group of every rank it knows, waits up to 30 s, then kills
them. A signal that arrives while the ranks are being started leaves them behind.
:func:`torch_run` is the same launcher behind the command line of ``torch.distributed.run``.
``runner`` starts another launcher and forwards its output, as an application's
capability runner does. ``rank`` is one rank.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

SELF = str(Path(__file__).resolve())
CLOSE_SECONDS = 30.0


class _Terminated(Exception):
    pass


def _rank(args: argparse.Namespace) -> int:
    number = int(os.environ.get("RANK", "0"))
    stopping: list[int] = []
    if args.on_term == "ignore":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    elif args.on_term == "slow":
        signal.signal(signal.SIGTERM, lambda signum, _frame: stopping.append(signum))
    if args.guarded:
        assert sys.stdin.read() == "", "the rank must not see the lifeline"
    pids = args.directory / f"rank{number}.writing"
    pids.write_text(f"{os.getpid()} {os.getppid()}", encoding="utf-8")
    pids.rename(args.directory / f"rank{number}.pid")
    if args.leave_child:
        _leave_child(args.directory / f"child{number}.pid", redirected=args.leave_child == "quiet")
        return 0
    if args.fail_rank == number:
        time.sleep(0.2)
        raise RuntimeError(f"rank {number} has failed on purpose")
    while not stopping:
        if args.noisy and len(list(args.directory.glob("rank*.pid"))) == args.ranks:
            print("x" * 200, flush=True)
        else:
            time.sleep(0.01)
    time.sleep(0.6)
    (args.directory / f"rank{number}.stopped").write_text("stopped", encoding="utf-8")
    return 0


def _leave_child(pid_file: Path, *, redirected: bool) -> None:
    """Start a process that ignores SIGTERM and outlives the rank."""

    code = (
        "import os,pathlib,signal,sys,time;"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN);"
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()));"
        "time.sleep(600)"
    )
    output = subprocess.DEVNULL if redirected else None
    subprocess.Popen([sys.executable, "-c", code, str(pid_file)], stdout=output, stderr=output)
    while not pid_file.exists() or not pid_file.read_text(encoding="utf-8"):
        time.sleep(0.01)


def _rank_command(args: argparse.Namespace) -> list[str]:
    guard = ["-m", "nw_capabilities.rank_guard"] if args.guarded else []
    return [sys.executable, "-u", *guard, SELF, "rank", *sys.argv[2:]]


def _start(command: list[str], number: int, *, own_session: bool) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        command,
        env={**os.environ, "RANK": str(number)},
        start_new_session=own_session,
    )


def _wait(ranks: list[subprocess.Popen[bytes]]) -> int:
    while True:
        codes = [rank.poll() for rank in ranks]
        if any(code for code in codes):
            return 1
        if all(code == 0 for code in codes):
            return 0
        time.sleep(0.02)


def _flat(args: argparse.Namespace) -> int:
    command = _rank_command(args)
    ranks = [_start(command, number, own_session=False) for number in range(args.ranks)]
    try:
        return _wait(ranks)
    finally:
        for rank in ranks:
            rank.kill()


def _elastic(command: list[str], ranks: int, spawn_delay: float = 0.0) -> int:
    def terminated(_signum: int, _frame: object) -> None:
        raise _Terminated

    signal.signal(signal.SIGTERM, terminated)
    known: list[subprocess.Popen[bytes]] = []
    try:
        started = []
        for number in range(ranks):
            started.append(_start(command, number, own_session=True))
            time.sleep(spawn_delay)
        known = started
        return _wait(known)
    except _Terminated:
        return 1
    finally:
        for sig, seconds in ((signal.SIGTERM, CLOSE_SECONDS), (signal.SIGKILL, CLOSE_SECONDS)):
            living = [rank for rank in known if rank.poll() is None]
            for rank in living:
                os.killpg(rank.pid, sig)
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline and any(rank.poll() is None for rank in living):
                time.sleep(0.02)


def torch_run() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--standalone", action="store_true", required=True)
    parser.add_argument("--nproc-per-node", type=int, required=True)
    parser.add_argument("-m", "--module", action="store_true", required=True)
    parser.add_argument("training_script")
    parser.add_argument("training_script_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    Path("launcher.pid").write_text(str(os.getpid()), encoding="utf-8")
    command = [sys.executable, "-u", "-m", args.training_script, *args.training_script_args]
    return _elastic(command, args.nproc_per_node)


def _runner(args: argparse.Namespace) -> int:
    signal.signal(signal.SIGTERM, lambda _signum, _frame: None)
    launcher = subprocess.Popen(
        [sys.executable, SELF, "elastic", *sys.argv[2:]],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    assert launcher.stdout is not None
    while chunk := os.read(launcher.stdout.fileno(), 4096):
        os.write(1, chunk)
    return launcher.wait()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=("flat", "elastic", "runner", "rank"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--ranks", type=int, default=2)
    parser.add_argument("--guarded", action="store_true")
    parser.add_argument("--on-term", choices=("obey", "ignore", "slow"), default="obey")
    parser.add_argument("--noisy", action="store_true")
    parser.add_argument("--fail-rank", type=int, default=-1)
    parser.add_argument("--leave-child", choices=("quiet", "loud"))
    parser.add_argument("--spawn-delay", type=float, default=0.0)
    args = parser.parse_args()
    if args.role == "elastic":
        return _elastic(_rank_command(args), args.ranks, args.spawn_delay)
    roles = {"flat": _flat, "runner": _runner, "rank": _rank}
    return roles[args.role](args)


if __name__ == "__main__":
    raise SystemExit(main())
