"""Tie one rank to its run when the launcher moves it out of the run's process group.

::

    torchrun ... -m nw_capabilities.rank_guard -m <module> [args ...]

The arguments are passed to this Python, so ``script.py args`` works as well.

``torch.distributed.run`` starts every rank in a session of its own. No signal to the
run's process group reaches it there, and it goes on computing, with its GPU, when the
launcher is killed. The run guard of the service therefore holds a *lifeline*: a pipe
whose read end is the standard input of the program (``RunSpec.lifeline``) and, by
inheritance, of the launcher and of this process. Nothing is ever written to it. Its end
of file means that the run is over, and this process then kills its whole group, the rank
included. It does the same when its parent, the launcher, is gone: a program between the
service and the launcher may go on reading the output that the ranks hold open, and then
the lifeline stays open as well.

SIGTERM is left to the rank. A launcher signals the group of the rank, so the rank gets
the signal itself and may use the grace of the run; the lifeline ends the grace.

A second process, the *sentinel*, stays in the group and outlives this one. It ends what
is left of the group after the rank has ended, or when this process is killed alone.
Processes that the rank moves to another group are out of reach.

Every process between the service and the launcher must hand its standard input on, and
must end when the launcher does, not only when the output does: a launcher that dies
before this process has read its parent's id is noticed through the lifeline alone. The
rank itself reads from the null device. Status 2 reports a start without a lifeline or
without a process group of its own; otherwise the status is that of the rank, with
``128 + n`` for a rank ended by signal ``n``.
"""

from __future__ import annotations

import os
import select
import signal
import stat
import subprocess
import sys
from collections.abc import Sequence
from typing import NoReturn

_POLL_SECONDS = 0.05
_LIFELINE_FD = 0
#: How long processes that the rank left behind may take to end after SIGTERM.
_LEFTOVER_GRACE_SECONDS = 0.5


def _refusal() -> str:
    if os.name == "nt":
        return "is not available on Windows"
    if os.getpgrp() != os.getpid():
        return "must lead its own process group, as the ranks of torch.distributed.run do"
    try:
        mode = os.fstat(_LIFELINE_FD).st_mode
    except OSError:
        mode = 0
    if not (stat.S_ISFIFO(mode) or stat.S_ISSOCK(mode)):
        return "needs the lifeline of the run as its standard input (RunSpec.lifeline)"
    return ""


def _run_is_over(timeout: float) -> bool:
    readable, _, _ = select.select([_LIFELINE_FD], [], [], timeout)
    return bool(readable) and not os.read(_LIFELINE_FD, 4096)


def _kill_group() -> NoReturn:
    os.killpg(os.getpgrp(), signal.SIGKILL)
    raise AssertionError("unreachable: this process is in the killed group")


def _start_sentinel() -> None:
    """Fork the process that empties the group once this guard has ended.

    The guard cannot do it: the SIGKILL would replace the status of the rank. As a
    member of the group the sentinel also keeps the group id from being used again.
    """

    guard_ended, guard_alive = os.pipe()
    if os.fork():
        # The guard never closes its end, and the rank does not inherit it, so the end
        # of file comes with the end of the guard, however it ends.
        os.close(guard_ended)
        return
    try:
        os.close(guard_alive)
        # The end of the output must not wait for the sentinel.
        null_fd = os.open(os.devnull, os.O_WRONLY)
        os.dup2(null_fd, 1)
        os.dup2(null_fd, 2)
        os.read(guard_ended, 1)
        os.killpg(os.getpgrp(), signal.SIGTERM)
        _run_is_over(_LEFTOVER_GRACE_SECONDS)
    finally:
        _kill_group()


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    refusal = _refusal() if arguments else "needs a module (-m NAME) or a script to run"
    if refusal:
        print(f"nw_capabilities.rank_guard {refusal}", file=sys.stderr)
        return 2

    launcher = os.getppid()
    terminated = False

    def note_termination(_signum: int, _frame: object) -> None:
        nonlocal terminated
        terminated = True

    # The guard has to outlive the SIGTERM: a launcher that sees it end takes the rank
    # for finished. Installed before the rank and the sentinel exist, for the same reason.
    signal.signal(signal.SIGTERM, note_termination)
    if _run_is_over(0) or terminated:
        return 128 + signal.SIGTERM
    _start_sentinel()
    # Unbuffered, as torch.distributed.run starts its own ranks: the output is a pipe.
    rank = subprocess.Popen(
        [sys.executable, "-u", *arguments],
        stdin=subprocess.DEVNULL,
    )
    if terminated:
        # The signal may have come before the rank could receive it.
        rank.terminate()
    while rank.poll() is None:
        if _run_is_over(_POLL_SECONDS) or os.getppid() != launcher:
            _kill_group()
    return rank.returncode if rank.returncode >= 0 else 128 - rank.returncode


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["main"]
