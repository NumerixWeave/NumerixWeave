"""Start the ranks of a decomposed run from an app's runner, and relay what they write.

The runner stays the process the service supervises. It starts ``tidist.loopback`` or
``torch.distributed.run`` as a child in its own process group and passes its stdin on:

- **Stopping.** The service signals the whole group, so the launcher gets SIGTERM directly and
  the runner only notes it and keeps reading until the launcher has ended. It does not repeat
  the signal: a second one interrupts the clean-up of ``torch.distributed.run``.
- **Lifeline.** torch gives every rank a session of its own, out of reach of a group signal.
  Its ranks therefore run under ``python -m nw_capabilities.rank_guard -m <module> <args>``,
  which kills its rank when stdin ends. That stdin is the run's lifeline
  (``RunSpec.lifeline``), inherited from the service's run guard through runner and launcher.
- **A dead launcher.** Its ranks can hold the output open, so the runner waits for the end of
  the launcher itself. It then ends too, which cuts the lifeline.
- **Output.** Every line goes to ``diagnostics/``: ``rank<k>.log`` when the rank is known,
  else ``launcher.log``. The run's event stream is limited, so it gets rank 0 and lines of
  unknown origin up to a budget, warnings and errors of every rank up to their own, and after
  a failure the last lines that were held back. A log file that cannot be written is given up;
  reading never stops, because a rank whose pipe is full would block for ever.

Nothing here imports Taichi, Torch or tidist.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, BinaryIO, TextIO

from .rank_output import RANK_OUTPUT_ENV

EVENT_PREFIX = "NW_RUN_EVENT "
#: Exit status of a run that ended because it was told to stop.
STOPPED = 128 + signal.SIGTERM

#: The service ends a run at 1024 events. These budgets, the artifacts and the runner's own
#: few events stay below that together.
_PLAIN_LINES = 400
_WARNING_LINES = 200
_HELD_BACK_LINES = 100
_ARTIFACTS = 250
_MAX_LINE_CHARACTERS = 4000
_MAX_LOG_BYTES = 16 * 1024 * 1024
_READ_BYTES = 64 * 1024
#: How long the output may stay open after the launcher has ended.
_DRAIN_SECONDS = 5.0

_WARNING_LEVELS = frozenset({"WARNING", "ERROR", "CRITICAL"})


def add_launch_arguments(parser: argparse.ArgumentParser) -> None:
    """The flags of :meth:`nw_capabilities.run_launch.LaunchPlan.runner_arguments`."""
    parser.add_argument("--cuda-visible-devices", default="")
    parser.add_argument("--cuda-device-order", default="")
    parser.add_argument(
        "--require-backend",
        action="store_true",
        help="fail when --backend cannot start here, instead of running on the CPU",
    )
    parser.add_argument("--launcher", choices=("none", "loopback", "torchrun"), default="none")
    parser.add_argument("--processes", type=int, default=1)


def parse_launch(parser: argparse.ArgumentParser, argv: list[str] | None) -> argparse.Namespace:
    """Parse the runner's flags; the GPUs of a run in this process are selected here.

    CUDA reads ``CUDA_VISIBLE_DEVICES`` and ``CUDA_DEVICE_ORDER`` when it starts, which
    importing Taichi does not do.
    """
    arguments = parser.parse_args(argv)
    if (arguments.launcher == "none") != (arguments.processes == 1) or arguments.processes < 1:
        parser.error("--launcher and --processes above 1 belong together")
    if arguments.launcher == "none" and arguments.cuda_visible_devices:
        os.environ["CUDA_VISIBLE_DEVICES"] = arguments.cuda_visible_devices
        if arguments.cuda_device_order:
            os.environ["CUDA_DEVICE_ORDER"] = arguments.cuda_device_order
    return arguments


def launcher_command(launcher: str, processes: int, module: str, config: str) -> list[str]:
    if launcher == "loopback":
        return [sys.executable, "-m", "tidist.loopback", "-n", str(processes), module, config]
    return [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        f"--nproc-per-node={processes}",
        "-m",
        "nw_capabilities.rank_guard",
        "-m",
        module,
        config,
    ]


def launcher_environment(
    backend: str,
    cuda_visible_devices: str,
    environ: Mapping[str, str],
    *,
    cuda_device_order: str = "",
) -> dict[str, str]:
    """The runner's environment, with everything removed that would change the launch.

    The document names the transport, and ``PET_*`` variables are command line defaults of
    ``torch.distributed.run``. On the CPU the GPUs are hidden, because an app may bind one GPU
    per rank whatever its backend is.
    """
    kept = {
        name: value
        for name, value in environ.items()
        if name != "NW_TIDIST_TRANSPORT" and not name.startswith("PET_")
    }
    kept["TI_BACKEND"] = backend
    kept["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices if backend == "cuda" else ""
    if backend == "cuda" and cuda_device_order:
        kept["CUDA_DEVICE_ORDER"] = cuda_device_order
    kept["PYTHONUNBUFFERED"] = "1"
    kept[RANK_OUTPUT_ENV] = "1"
    return kept


def _emit(kind: str, **payload: Any) -> None:
    event = json.dumps({"kind": kind, **payload}, separators=(",", ":"))
    sys.stdout.write(EVENT_PREFIX + event + "\n")
    sys.stdout.flush()


class _RankOutput:
    """Sorts the lines of all ranks into log files and the event stream."""

    def __init__(self, directory: Path, processes: int) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self._directory = directory
        self._processes = processes
        self._lock = threading.Lock()
        #: Open file and its size per name; ``None`` for a file that could not be written.
        self._files: dict[str, tuple[BinaryIO, int] | None] = {}
        self._left = {"plain": _PLAIN_LINES, "warning": _WARNING_LINES}
        self._closed = False
        self._held_back: deque[tuple[TextIO, str, int | None]] = deque(maxlen=_HELD_BACK_LINES)

    def line(self, stream: TextIO, line: str) -> None:
        text, rank, level = self._parse(line)
        with self._lock:
            self._keep(stream, text, rank)
            warning = level in _WARNING_LEVELS
            if rank not in (None, 0) and not warning:
                return
            budget = "warning" if warning else "plain"
            if self._left[budget] == 0:
                self._held_back.append((stream, text, rank))
                return
            self._forward(stream, text, rank)
            self._left[budget] -= 1
            if self._left[budget] == 0:
                notice = f"Further {budget} lines are in the log files under diagnostics only."
                self._forward(stream, notice, None)

    def finish(self, *, failed: bool) -> None:
        """Close the files; after a failure show the end of what was held back."""
        with self._lock:
            if failed:
                for stream, text, rank in self._held_back:
                    self._forward(stream, text, rank)
            self._held_back.clear()
            for entry in self._files.values():
                if entry is not None:
                    self._close(entry[0])
            self._files.clear()
            self._left = dict.fromkeys(self._left, 0)
            self._closed = True

    def _parse(self, line: str) -> tuple[str, int | None, str]:
        """``(text, rank, level)``; anything but a marked rank line is text without a rank."""
        if line.startswith(EVENT_PREFIX):
            try:
                log = json.loads(line[len(EVENT_PREFIX) :])["log"]
                rank = log["rank"]
                if type(rank) is int and 0 <= rank < self._processes:
                    return str(log["text"]), rank, str(log.get("level", ""))
            except (ValueError, KeyError, TypeError):
                pass
        return line, None, ""

    def _keep(self, stream: TextIO, text: str, rank: int | None) -> None:
        if self._closed:
            return
        name = "launcher.log" if rank is None else f"rank{rank:04d}.log"
        entry = self._files.get(name)
        if entry is None and name in self._files:
            return
        try:
            if entry is None:
                entry = self._files[name] = ((self._directory / name).open("wb"), 0)
            file, size = entry
            data = text.encode("utf-8", "replace") + b"\n"
            if size < _MAX_LOG_BYTES:
                if size + len(data) >= _MAX_LOG_BYTES:
                    data = b"[the rest is not kept]\n"
                    size = _MAX_LOG_BYTES
                file.write(data)
                file.flush()
            self._files[name] = (file, size + len(data))
        except OSError as exception:
            # A full disk or a quota. The run may still finish, so only this file ends. It is
            # said once, because the other files usually follow and events are limited.
            announced = None in self._files.values()
            self._files[name] = None
            if entry is not None:
                self._close(entry[0])
            if not announced:
                reason = exception.strerror or type(exception).__name__
                notice = f"Log files under diagnostics cannot be written ({name}): {reason}"
                self._forward(stream, notice, None)

    @staticmethod
    def _close(file: BinaryIO) -> None:
        """Closing writes what is still buffered and can fail like the write before it."""
        with contextlib.suppress(OSError):
            file.close()

    @staticmethod
    def _forward(stream: TextIO, text: str, rank: int | None) -> None:
        text = text[:_MAX_LINE_CHARACTERS]
        if rank is not None:
            log = {"kind": "log", "log": {"text": text, "rank": rank}}
            text = EVENT_PREFIX + json.dumps(log, separators=(",", ":"))
        try:
            stream.write(text + "\n")
            stream.flush()
        except (OSError, ValueError):
            # The service is gone. Reading goes on, so that no rank blocks on a full pipe.
            pass


def _relay(pipe: BinaryIO, consume: Callable[[str], None]) -> None:
    """Read lines until every writer has closed the pipe, also when ``consume`` fails.

    The first failure is raised at the end.
    """
    failure: Exception | None = None

    def deliver(line: bytes) -> None:
        nonlocal failure
        try:
            consume(line.decode("utf-8", "replace").rstrip("\r"))
        except Exception as exception:
            failure = failure or exception

    pending = b""
    while chunk := os.read(pipe.fileno(), _READ_BYTES):
        *lines, pending = (pending + chunk).split(b"\n")
        if len(pending) > _READ_BYTES:
            lines.append(pending)
            pending = b""
        for line in lines:
            deliver(line)
    if pending:
        deliver(pending)
    if failure is not None:
        raise failure


def _run_launcher(command: list[str], environment: dict[str, str], output: _RankOutput) -> int:
    """Run the launcher to its end; :data:`STOPPED` when SIGTERM or SIGINT arrived."""
    signals: list[int] = []
    previous = {
        number: signal.signal(number, lambda received, _frame: signals.append(received))
        for number in (signal.SIGTERM, signal.SIGINT)
    }
    try:
        # Neither a session of its own nor another stdin: see "Stopping" and "Lifeline" above.
        process = subprocess.Popen(
            command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        if signals:
            # The signal came before the launcher existed.
            process.terminate()
        readers = [
            threading.Thread(
                target=_relay,
                args=(pipe, lambda line, stream=stream: output.line(stream, line)),
                daemon=True,
            )
            for pipe, stream in ((process.stdout, sys.stdout), (process.stderr, sys.stderr))
            if pipe is not None
        ]
        for reader in readers:
            reader.start()
        status = process.wait()
        deadline = time.monotonic() + _DRAIN_SECONDS
        for reader in readers:
            reader.join(max(0.0, deadline - time.monotonic()))
        output.finish(failed=status != 0 and not signals)
        if any(reader.is_alive() for reader in readers):
            _emit(
                "diagnostic",
                diagnostic={
                    "code": "run_output_left_open",
                    "severity": "warning",
                    "message": "A process kept the output open after the launcher had ended.",
                    "source": "provider",
                },
            )
        return STOPPED if signals else status
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def _announce(
    run_directory: Path, artifacts: Iterable[tuple[str, str]], media_type: Callable[[Path], str]
) -> None:
    """Name the files, in the order of the patterns, until the budget is used up."""
    named: set[Path] = set()
    for name, pattern in artifacts:
        for path in sorted(run_directory.glob(pattern)):
            if path in named or not path.is_file():
                continue
            if len(named) == _ARTIFACTS:
                _emit("log", log={"text": "The run directory holds more files than are listed."})
                return
            named.add(path)
            _emit(
                "artifact",
                artifact={
                    "name": name,
                    "path": path.relative_to(run_directory).as_posix(),
                    "media_type": media_type(path),
                },
            )


def run_decomposed(
    arguments: argparse.Namespace,
    *,
    app_id: str,
    module: str,
    transport: str,
    artifacts: Iterable[tuple[str, str]],
    media_type: Callable[[Path], str],
) -> int:
    """Run ``python -m <module> <config>`` on every rank and return the runner's exit status.

    ``artifacts`` are ``(name, glob)`` pairs inside the run directory, announced after success,
    the most useful ones first.
    ``arguments`` come from :func:`parse_launch`; they include ``config`` and ``backend``.
    """
    launcher, processes = arguments.launcher, arguments.processes
    _emit(
        "progress",
        progress={
            "fraction": 0.0,
            "stage": "initializing",
            "message": f"Starting {processes} processes on {arguments.backend} with {launcher}",
        },
    )
    if launcher == "torchrun" and transport == "auto":
        _emit(
            "diagnostic",
            diagnostic={
                "code": f"{app_id}.run.transport_through_host",
                "severity": "warning",
                "message": "parallel.transport 'auto' exchanges through host memory under "
                "torchrun. Set it to 'nccl' to keep the exchange on the GPUs.",
                "source": "provider",
                "pointer": "/parallel/transport",
            },
        )
    run_directory = Path.cwd().resolve()
    status = _run_launcher(
        launcher_command(launcher, processes, module, str(arguments.config)),
        launcher_environment(
            arguments.backend,
            arguments.cuda_visible_devices,
            os.environ,
            cuda_device_order=arguments.cuda_device_order,
        ),
        _RankOutput(run_directory / "diagnostics", processes),
    )
    if status == STOPPED:
        return status
    if status != 0:
        _emit(
            "diagnostic",
            diagnostic={
                "code": f"{app_id}.run.ranks_failed",
                "severity": "error",
                "message": f"{launcher} ended with status {status}; the output of the ranks "
                "says why.",
                "source": "provider",
                "details": {
                    "exit_code": status,
                    "launcher": launcher,
                    "processes": processes,
                    "backend": arguments.backend,
                },
            },
        )
        return status if status > 0 else 128 - status
    _announce(run_directory, artifacts, media_type)
    _emit(
        "progress",
        progress={"fraction": 1.0, "stage": "finished", "message": "All processes completed"},
    )
    return 0


__all__ = [
    "STOPPED",
    "add_launch_arguments",
    "launcher_command",
    "launcher_environment",
    "parse_launch",
    "run_decomposed",
]
