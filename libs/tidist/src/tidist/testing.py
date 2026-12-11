"""Multi-process test harness: run a function on R loopback-connected ranks.

:func:`run_ranks` starts R processes with the multiprocessing ``spawn`` context (the default
on macOS, and the only one that is safe after Taichi or Torch have started threads), connects
them with :class:`~tidist.transport.LoopbackTransport`, optionally initializes Taichi on the
CPU in each, and calls ``fn(ctx, *args)`` on every rank with that rank's
:class:`~tidist.context.DistributedContext`. Inside a rank, ``tidist.init()`` returns the
same context, so code that calls ``init()`` itself runs unchanged.

``fn`` and ``args`` are pickled into the children, so ``fn`` must be importable by name: a
module-level function in an importable module (a test helper module, not a test file loaded
by pytest's importlib mode). The children inherit the parent's ``sys.path``.

Failure handling. When a rank raises, the harness keeps collecting reports for a short grace
period (peers that were waiting on the failed rank see its pipe close and fail too), then
stops every rank still running with ``SIGTERM``, which makes each dump its Python stack. It
then raises :class:`RankFailure` with every reported traceback and every dumped stack. On
timeout it does the same and raises :class:`RankTimeout`. No rank outlives the call.
"""

from __future__ import annotations

import faulthandler
import multiprocessing as mp
import os
import shutil
import signal
import sys
import tempfile
import time
import traceback
from collections.abc import Callable, Mapping
from multiprocessing.connection import Connection, wait
from pathlib import Path
from typing import Any

from .context import _install_ambient
from .transport import LoopbackTransport, loopback_pipes

DEFAULT_RUN_TIMEOUT_S = 120.0
"""Default wall-time limit of one :func:`run_ranks` call, in seconds."""

FAILURE_GRACE_S = 0.5
"""How long reports are still collected after the first failure, in seconds."""

TAICHI_CPU_INIT = {"offline_cache": False, "cpu_max_num_threads": 1}
"""Keyword arguments of the per-rank ``ti.init(arch=ti.cpu, ...)``."""

__all__ = [
    "DEFAULT_RUN_TIMEOUT_S",
    "TAICHI_CPU_INIT",
    "RankFailure",
    "RankTimeout",
    "run_ranks",
]


class RankFailure(RuntimeError):
    """One or more ranks failed. ``str()`` is the full report.

    Attributes:
        tracebacks: rank -> formatted traceback of the exception that rank raised.
        stacks: rank -> Python stack dumped when the harness stopped that rank.
        exitcodes: rank -> process exit code (negative: killed by that signal).
    """

    def __init__(
        self,
        summary: str,
        tracebacks: Mapping[int, str],
        stacks: Mapping[int, str],
        exitcodes: Mapping[int, int | None],
    ) -> None:
        self.tracebacks = dict(tracebacks)
        self.stacks = dict(stacks)
        self.exitcodes = dict(exitcodes)
        super().__init__(_report(summary, self.tracebacks, self.stacks, self.exitcodes))


class RankTimeout(RankFailure, TimeoutError):
    """The ranks did not all finish within the timeout."""


def run_ranks(
    n: int,
    fn: Callable[..., Any],
    *args: Any,
    timeout: float | None = DEFAULT_RUN_TIMEOUT_S,
    init_taichi: bool = True,
    ti_init_kwargs: Mapping[str, Any] | None = None,
    transport_timeout: float | None = None,
) -> list[Any]:
    """Run ``fn(ctx, *args)`` on ``n`` loopback-connected ranks and return the results.

    Args:
        n: number of ranks (>= 1).
        fn: importable callable; its return value must be picklable.
        args: picklable positional arguments, the same on every rank.
        timeout: wall-time limit for the whole run in seconds; ``None`` for no limit.
        init_taichi: call ``ti.init(arch=ti.cpu, offline_cache=False, cpu_max_num_threads=1)``
            in each rank before ``fn``. Turn off for code that does not use Taichi (faster)
            or that initializes Taichi itself.
        ti_init_kwargs: extra or overriding ``ti.init`` keyword arguments, e.g.
            ``{"default_fp": ti.f64}``.
        transport_timeout: default timeout of each blocking transport call in the ranks;
            ``None`` uses ``NW_TIDIST_TIMEOUT`` or 600 s.

    Returns:
        The per-rank return values, in rank order.

    Raises:
        RankFailure: a rank raised or exited abnormally.
        RankTimeout: the run exceeded ``timeout``.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"n must be a positive int, got {n!r}")
    if timeout is not None and timeout <= 0:
        raise ValueError(f"timeout must be positive or None, got {timeout!r}")
    ti_kwargs = {**TAICHI_CPU_INIT, **(ti_init_kwargs or {})}
    spawn = mp.get_context("spawn")
    workdir = Path(tempfile.mkdtemp(prefix="tidist-ranks-"))
    pipes = loopback_pipes(n, spawn)
    procs: list[Any] = []
    readers: list[Connection] = []
    try:
        for rank in range(n):
            reader, writer = spawn.Pipe(duplex=False)
            proc = spawn.Process(
                target=_rank_main,
                args=(
                    rank,
                    n,
                    pipes[rank],
                    writer,
                    fn,
                    args,
                    init_taichi,
                    ti_kwargs,
                    transport_timeout,
                    str(workdir / f"stack_rank{rank}.txt"),
                ),
                name=f"tidist-rank-{rank}",
                daemon=True,
            )
            proc.start()
            writer.close()
            procs.append(proc)
            readers.append(reader)
        # The children hold their own copies now. Closing ours lets a rank's exit close its
        # pipes for the peers.
        for ends in pipes:
            for conn in ends.values():
                conn.close()
        return _collect(procs, readers, timeout, workdir)
    finally:
        _stop(procs)
        for reader in readers:
            reader.close()
        shutil.rmtree(workdir, ignore_errors=True)


def _collect(
    procs: list[Any], readers: list[Connection], timeout: float | None, workdir: Path
) -> list[Any]:
    n = len(procs)
    results: dict[int, Any] = {}
    tracebacks: dict[int, str] = {}
    exitcodes: dict[int, int | None] = {}
    pending = set(range(n))
    deadline = None if timeout is None else time.monotonic() + timeout
    grace_end: float | None = None
    timed_out = False

    def receive(rank: int) -> None:
        try:
            status, payload = readers[rank].recv()
        except (EOFError, OSError):
            return
        if status == "ok":
            results[rank] = payload
        else:
            tracebacks[rank] = payload
        pending.discard(rank)

    while pending:
        now = time.monotonic()
        limits = [t for t in (deadline, grace_end) if t is not None]
        remaining = None if not limits else max(0.0, min(limits) - now)
        if grace_end is not None and now >= grace_end:
            break
        if deadline is not None and now >= deadline:
            timed_out = True
            break
        handles = {readers[r]: r for r in pending}
        handles.update({procs[r].sentinel: r for r in pending})
        for ready in wait(list(handles), timeout=remaining):
            rank = handles[ready]
            if rank not in pending:
                continue
            if ready is readers[rank]:
                receive(rank)
            else:  # the process exited; take a result it sent just before, if any
                if readers[rank].poll():
                    receive(rank)
                if rank in pending:
                    procs[rank].join()
                    exitcodes[rank] = procs[rank].exitcode
                    tracebacks[rank] = (
                        f"exited with code {procs[rank].exitcode} before reporting a result "
                        "(its own stderr has the details)\n"
                    )
                    pending.discard(rank)
        if tracebacks and grace_end is None:
            grace_end = time.monotonic() + FAILURE_GRACE_S

    if not tracebacks and not timed_out:
        end = time.monotonic() + 10.0  # every rank has reported; let them exit on their own
        for proc in procs:
            proc.join(max(0.0, end - time.monotonic()))
        return [results[r] for r in range(n)]

    stopped = sorted(pending)
    end = time.monotonic() + 2.0  # ranks that reported are exiting; do not count them as stopped
    for rank in set(range(n)) - pending:
        procs[rank].join(max(0.0, end - time.monotonic()))
    _stop(procs)
    for rank in range(n):
        exitcodes.setdefault(rank, procs[rank].exitcode)
    stacks = {}
    for rank in stopped:
        path = workdir / f"stack_rank{rank}.txt"
        text = path.read_text(errors="replace") if path.exists() else ""
        stacks[rank] = text or "(no stack dump)\n"
    if tracebacks:
        failed = ", ".join(str(r) for r in sorted(tracebacks))
        summary = (
            f"{len(tracebacks)} of {n} ranks failed (rank {failed}); "
            f"the first report came from rank {next(iter(tracebacks))}"
        )
        if stopped:
            summary += f"; stopped rank {', '.join(map(str, stopped))}"
        raise RankFailure(summary, tracebacks, stacks, exitcodes)
    summary = f"timed out after {timeout} s; stopped rank {', '.join(map(str, stopped))}"
    raise RankTimeout(summary, tracebacks, stacks, exitcodes)


def _stop(procs: list[Any]) -> None:
    """SIGTERM every live rank (each dumps its stack), then SIGKILL what remains."""
    live = [p for p in procs if p.is_alive()]
    for proc in live:
        proc.terminate()
    end = time.monotonic() + 5.0
    for proc in live:
        proc.join(max(0.0, end - time.monotonic()))
    for proc in live:
        if proc.is_alive():
            proc.kill()
            proc.join()


def _report(
    summary: str,
    tracebacks: Mapping[int, str],
    stacks: Mapping[int, str],
    exitcodes: Mapping[int, int | None],
) -> str:
    parts = [summary]
    for rank in sorted(tracebacks):
        parts.append(
            f"\n--- rank {rank} failed (exit code {exitcodes.get(rank)}) ---\n{tracebacks[rank]}"
        )
    for rank in sorted(stacks):
        parts.append(f"\n--- rank {rank} was stopped; its stack at that point ---\n{stacks[rank]}")
    return "".join(parts).rstrip("\n")


def _rank_main(
    rank: int,
    size: int,
    connections: dict[int, Connection],
    result: Connection,
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    init_taichi: bool,
    ti_kwargs: dict[str, Any],
    transport_timeout: float | None,
    stack_path: str,
) -> None:
    """Body of one rank process."""
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(size), LOCAL_RANK=str(rank))
    os.environ.pop("NW_LOCAL_RANK", None)
    stack_file = open(stack_path, "w")  # noqa: SIM115 -- kept open for the signal handler
    if hasattr(faulthandler, "register"):  # not on Windows
        faulthandler.register(signal.SIGTERM, file=stack_file, all_threads=True, chain=True)
    transport = None
    try:
        if init_taichi:
            import taichi as ti

            ti.init(arch=ti.cpu, **ti_kwargs)
        transport = LoopbackTransport(rank, size, connections, timeout=transport_timeout)
        ctx = _install_ambient(transport, rank)
        value = fn(ctx, *args)
        transport.close()
        result.send(("ok", value))
    except BaseException:
        report = traceback.format_exc()
        try:
            result.send(("error", report))
        except Exception:  # the parent is gone; stderr is the last resort
            sys.stderr.write(report)
        sys.stderr.flush()
        os._exit(1)
    finally:
        if transport is not None:
            transport.close()
