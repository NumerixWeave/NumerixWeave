"""Provider-neutral asynchronous subprocess supervision for structured RunSpec data."""

from __future__ import annotations

import asyncio
import atexit
import fnmatch
import json
import os
import select
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar, Protocol

from pydantic import BaseModel, ConfigDict

from .contracts import (
    Diagnostic,
    DiagnosticSource,
    ErrorCode,
    ErrorEnvelope,
    LogStream,
    ResourceHandle,
    ResourceKind,
    RunArtifact,
    RunEvent,
    RunEventKind,
    RunSpec,
    Severity,
    StagingAction,
)
from .gpu_claims import GpuClaim, gpu_claim, refuse_gpus_in_use
from .kept_kernels import KeptKernels, kernel_request
from .run_events import (
    RUN_EVENT_VERSION,
    ArtifactAnnouncement,
    OrderedRunEvents,
    parse_process_line,
)

_ACTIVE_PIDS: set[int] = set()
_ACTIVE_PIDS_LOCK = threading.Lock()
_GUARD_PAYLOAD_LIMIT = 4 * 1024 * 1024
_GUARD_POLL_SECONDS = 0.05
#: No run may ask for a longer grace than this.
_MAX_GRACE_SECONDS = 30.0
#: How long the guard may take to start the program.
_LAUNCH_SECONDS = 30.0
#: How long the output may stay open after the program ended by itself.
_EXIT_DRAIN_SECONDS = 0.5
#: How long the output may stay open after the run group was killed.
_KILL_DRAIN_SECONDS = 5.0
#: The same bound while the service itself is ending.
_SHUTDOWN_DRAIN_SECONDS = 1.0
#: How long a killed process may take to be reaped.
_REAP_SECONDS = 2.0


def _windows_job_launcher() -> None:
    """Wait for post-assignment authorization, then run structured argv on Windows."""

    payload = json.loads(sys.stdin.buffer.readline())
    kernels = KeptKernels(payload.get("kernels"), payload["env"])
    kernels.announce()
    child = subprocess.Popen(
        payload["argv"],
        cwd=payload["cwd"],
        env=kernels.environment,
        stdin=subprocess.DEVNULL,
        shell=False,
    )
    kernels.clean_up()
    raise SystemExit(child.wait())


def _read_guard_payload() -> dict[str, Any]:
    """Read one bounded JSON line without buffering beyond the owner pipe."""

    payload = bytearray()
    while b"\n" not in payload:
        chunk = os.read(sys.stdin.fileno(), 64 * 1024)
        if not chunk:
            raise EOFError("run owner closed before sending the launch payload")
        payload.extend(chunk)
        if len(payload) > _GUARD_PAYLOAD_LIMIT:
            raise ValueError("run guard payload exceeds its size limit")
    line, trailing = payload.split(b"\n", 1)
    if trailing:
        raise ValueError("run guard received trailing launch data")
    value = json.loads(line)
    if not isinstance(value, dict):
        raise TypeError("run guard payload must be an object")
    return value


def _write_guard_status(status_fd: int, payload: Mapping[str, object]) -> None:
    encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8") + b"\n"
    while encoded:
        encoded = encoded[os.write(status_fd, encoded) :]


def _posix_run_guard(status_fd: int) -> None:
    """Lead one POSIX run group, stop it on request, and end only with it.

    The guard is the one process that outlives a crash of the program and a
    death of the service, so it owns the stop:

    - ``stop SECONDS`` on the owner pipe sends SIGTERM to the group and, after
      that time, SIGKILL. A later ``stop`` can only shorten the time.
    - End of file on the owner pipe means that the service is gone or has
      finished with the run. The group is killed at once, also during a grace.
    - The end of the program is reported on the status pipe. The guard stays,
      because a living leader keeps the group id from being used again.

    A run can ask for a lifeline. The program then gets the read end of a pipe
    as its standard input, and the guard holds the only write end. It closes
    when the program ends, when the group is killed and when the guard itself
    is killed. :mod:`nw_capabilities.rank_guard` uses it to end ranks that a
    launcher started outside the group.

    It always ends by the SIGKILL that it sends to its own group.
    """

    if os.name == "nt":  # pragma: no cover - POSIX-only construction
        raise OSError("the POSIX run guard is unavailable on Windows")
    group_id = os.getpgrp()
    if group_id != os.getpid():
        raise RuntimeError("the POSIX run guard must be its own process-group leader")

    terminated = False

    def note_termination(_signum: int, _frame: object) -> None:
        nonlocal terminated
        terminated = True

    # A handler, not SIG_IGN: the program would inherit an ignored signal.
    signal.signal(signal.SIGTERM, note_termination)

    payload = _read_guard_payload()
    grace_seconds = float(payload.get("terminate_grace_seconds", 1.0))
    lifeline_read, lifeline_write = os.pipe() if payload.get("lifeline") else (None, None)
    # The guard outlives the program, so it holds the lock of the kernel folder.
    kernels = KeptKernels(payload.get("kernels"), payload["env"])
    kernels.announce()
    try:
        child = subprocess.Popen(
            payload["argv"],
            cwd=payload["cwd"],
            env=kernels.environment,
            stdin=subprocess.DEVNULL if lifeline_read is None else lifeline_read,
            shell=False,
            pass_fds=kernels.pass_fds,
        )
    except Exception as exception:
        _write_guard_status(
            status_fd,
            {
                "ok": False,
                "error": str(exception),
                "exception_type": type(exception).__name__,
            },
        )
        raise SystemExit(127) from None

    # End of file on the run's output must mean that the program and its
    # descendants closed it, so the guard lets go of its own copies.
    null_fd = os.open(os.devnull, os.O_RDWR)
    os.dup2(null_fd, 1)
    os.dup2(null_fd, 2)
    os.close(null_fd)

    def cut_lifeline() -> None:
        nonlocal lifeline_write
        if lifeline_write is not None:
            os.close(lifeline_write)
            lifeline_write = None

    if lifeline_read is not None:
        os.close(lifeline_read)

    def kill_group() -> None:
        cut_lifeline()
        os.killpg(group_id, signal.SIGKILL)

    try:
        _write_guard_status(status_fd, {"ok": True, "pid": child.pid})
    except OSError:
        # The service disappeared before it could take the acknowledgement.
        kill_group()
    kernels.clean_up()

    owner_fd = sys.stdin.fileno()
    deadline: float | None = None
    exit_reported = False
    commands = b""
    while True:
        if not exit_reported and child.poll() is not None:
            exit_reported = True
            cut_lifeline()
            try:
                _write_guard_status(status_fd, {"exit": child.returncode})
            except OSError:
                pass  # The owner pipe reports the loss of the service.
        if terminated and deadline is None:
            # Somebody outside the service asked for the end of the run.
            deadline = time.monotonic() + grace_seconds
            os.killpg(group_id, signal.SIGTERM)
        if deadline is not None and time.monotonic() >= deadline:
            kill_group()
        readable, _, _ = select.select([owner_fd], [], [], _GUARD_POLL_SECONDS)
        if not readable:
            continue
        try:
            received = os.read(owner_fd, 4096)
        except OSError:
            received = b""
        if not received:
            kill_group()
        *lines, commands = (commands + received).split(b"\n")
        for line in lines:
            verb, _, seconds = line.partition(b" ")
            if verb != b"stop":
                continue
            requested = time.monotonic() + float(seconds)
            if deadline is None:
                deadline = requested
                os.killpg(group_id, signal.SIGTERM)
            else:
                deadline = min(deadline, requested)


class DisconnectPolicy(str, Enum):
    """Whether an SSE disconnect is ownership loss or only a detached view."""

    CANCEL = "cancel"
    KEEP_RUNNING = "keep_running"


class RunPolicyError(ValueError):
    """A provider RunSpec violates service-owned execution policy."""


class UnknownRunError(LookupError):
    """A run id is absent or has aged out of the bounded registry."""


class ArtifactResolutionError(LookupError):
    """An opaque artifact handle cannot be projected to a safe local file."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class RunStatus(BaseModel):
    """Connection-independent snapshot returned by start, status, and cancel."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    state: str
    active: bool
    terminal_kind: str = ""
    exit_code: int | None = None
    event_count: int
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    pid: int | None = None


@dataclass(frozen=True)
class _StagedFile:
    relative_path: Path
    content: bytes


@dataclass(frozen=True)
class _StagingSnapshot:
    is_directory: bool
    directories: tuple[Path, ...]
    files: tuple[_StagedFile, ...]
    byte_length: int


@dataclass(frozen=True)
class _PreparedSpec:
    environment: dict[str, str]
    cwd_relative: Path
    staging_snapshots: dict[int, _StagingSnapshot]
    output_limit: int
    terminate_grace_seconds: float
    #: For :class:`nw_capabilities.kept_kernels.KeptKernels` in the guard of the run.
    kernels: dict[str, Any] | None = None


@dataclass
class _RunRecord:
    run_id: str
    spec: RunSpec
    run_directory: Path
    prepared: _PreparedSpec
    events: OrderedRunEvents
    #: Held from the registration of the run until ``done`` is set, however the run ends.
    gpu_claim: GpuClaim | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    started_at: datetime | None = None
    finished_at: datetime | None = None
    process: asyncio.subprocess.Process | None = None
    group_id: int | None = None
    guard_status: asyncio.StreamReader | None = None
    guard_status_transport: asyncio.ReadTransport | None = None
    windows_job: _WindowsJob | None = None
    monitor_task: asyncio.Task[None] | None = None
    stage_task: asyncio.Task[None] | None = None
    cleanup_task: asyncio.Task[None] | None = None
    readers: tuple[asyncio.Task[None], ...] = ()
    state: str = "starting"
    stop_kind: str = ""
    stop_reason: str = ""
    #: Event-loop time at which a requested stop turns into a kill.
    stop_deadline: float | None = None
    stop_requested: asyncio.Event = field(default_factory=asyncio.Event)
    tree_killed: bool = False
    output_bytes: int = 0
    announced_artifacts: set[tuple[str, Path]] = field(default_factory=set)
    done: asyncio.Event = field(default_factory=asyncio.Event)
    stop_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    lifecycle_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    output_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


def _is_contained(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
    except ValueError:
        return False
    return True


def _relative_path(value: str, label: str, *, allow_empty: bool = False) -> Path:
    normalized = value.strip().replace("\\", "/")
    if not normalized:
        if allow_empty:
            return Path(".")
        raise RunPolicyError(f"{label} must name a relative path")
    parts = normalized.split("/")
    if normalized.startswith("/") or ":" in parts[0] or ".." in parts:
        raise RunPolicyError(f"{label} {value!r} escapes the service run directory")
    return Path(*parts)


def _kill_pid_tree_at_exit(pid: int) -> None:
    """Last-resort synchronous cleanup after the normal async shutdown hook."""

    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return
    # The guard's pid is the group id. The group is addressed directly, because
    # it can outlive a guard that was killed alone.
    try:
        if pid > 1 and pid != os.getpgrp():
            os.killpg(pid, signal.SIGKILL)
    except OSError:
        return


def _reap_active_at_exit() -> None:
    with _ACTIVE_PIDS_LOCK:
        pids = tuple(_ACTIVE_PIDS)
    for pid in pids:
        _kill_pid_tree_at_exit(pid)


atexit.register(_reap_active_at_exit)


class _WindowsJobApi(Protocol):
    def create_kill_on_close_job(self, pid: int) -> int: ...

    def terminate_job(self, handle: int, exit_code: int) -> None: ...

    def close_handle(self, handle: int) -> None: ...


class _CtypesWindowsJobApi:
    """Minimal Win32 Job Object binding, constructed only on Windows."""

    def __init__(self) -> None:
        if os.name != "nt":  # pragma: no cover - Windows-only construction
            raise OSError("Windows Job Objects are only available on Windows")
        import ctypes
        from ctypes import wintypes

        self._ctypes = ctypes
        self._wintypes = wintypes
        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._kernel32.CreateJobObjectW.argtypes = (ctypes.c_void_p, wintypes.LPCWSTR)
        self._kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        self._kernel32.SetInformationJobObject.argtypes = (
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        )
        self._kernel32.SetInformationJobObject.restype = wintypes.BOOL
        self._kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        self._kernel32.OpenProcess.restype = wintypes.HANDLE
        self._kernel32.AssignProcessToJobObject.argtypes = (wintypes.HANDLE, wintypes.HANDLE)
        self._kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
        self._kernel32.TerminateJobObject.argtypes = (wintypes.HANDLE, wintypes.UINT)
        self._kernel32.TerminateJobObject.restype = wintypes.BOOL
        self._kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        self._kernel32.CloseHandle.restype = wintypes.BOOL

    def _error(self, operation: str) -> OSError:
        return OSError(self._ctypes.get_last_error(), f"{operation} failed")

    def create_kill_on_close_job(self, pid: int) -> int:
        ctypes = self._ctypes
        wintypes = self._wintypes

        class _IoCounters(ctypes.Structure):
            _fields_: ClassVar[list[tuple[str, Any]]] = [
                ("ReadOperationCount", ctypes.c_ulonglong),
                ("WriteOperationCount", ctypes.c_ulonglong),
                ("OtherOperationCount", ctypes.c_ulonglong),
                ("ReadTransferCount", ctypes.c_ulonglong),
                ("WriteTransferCount", ctypes.c_ulonglong),
                ("OtherTransferCount", ctypes.c_ulonglong),
            ]

        class _BasicLimitInformation(ctypes.Structure):
            _fields_: ClassVar[list[tuple[str, Any]]] = [
                ("PerProcessUserTimeLimit", ctypes.c_longlong),
                ("PerJobUserTimeLimit", ctypes.c_longlong),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class _ExtendedLimitInformation(ctypes.Structure):
            _fields_: ClassVar[list[tuple[str, Any]]] = [
                ("BasicLimitInformation", _BasicLimitInformation),
                ("IoInfo", _IoCounters),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        kernel32 = self._kernel32
        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            raise self._error("CreateJobObjectW")
        handle = job if isinstance(job, int) else job.value
        try:
            information = _ExtendedLimitInformation()
            information.BasicLimitInformation.LimitFlags = 0x00002000
            if not kernel32.SetInformationJobObject(
                job,
                9,
                ctypes.byref(information),
                ctypes.sizeof(information),
            ):
                raise self._error("SetInformationJobObject")
            process = kernel32.OpenProcess(0x0001 | 0x0100 | 0x1000, False, pid)
            if not process:
                raise self._error("OpenProcess")
            try:
                if not kernel32.AssignProcessToJobObject(job, process):
                    raise self._error("AssignProcessToJobObject")
            finally:
                kernel32.CloseHandle(process)
        except Exception:
            kernel32.CloseHandle(job)
            raise
        return handle

    def terminate_job(self, handle: int, exit_code: int) -> None:
        if not self._kernel32.TerminateJobObject(handle, exit_code):
            raise self._error("TerminateJobObject")

    def close_handle(self, handle: int) -> None:
        if not self._kernel32.CloseHandle(handle):
            raise self._error("CloseHandle")


@dataclass
class _WindowsJob:
    """Owned kill-on-close Job Object handle for one Windows process tree."""

    handle: int
    api: _WindowsJobApi
    closed: bool = False

    @classmethod
    def assign(cls, pid: int, *, api: _WindowsJobApi | None = None) -> _WindowsJob:
        selected_api = _CtypesWindowsJobApi() if api is None else api
        return cls(handle=selected_api.create_kill_on_close_job(pid), api=selected_api)

    def terminate(self, exit_code: int = 1) -> None:
        if self.closed:
            return
        self.api.terminate_job(self.handle, exit_code)

    def close(self) -> None:
        if self.closed:
            return
        self.api.close_handle(self.handle)
        self.closed = True


async def _claim_windows_job(
    process: asyncio.subprocess.Process,
    *,
    api: _WindowsJobApi | None = None,
) -> _WindowsJob:
    """Claim a blocked launcher or kill it before reporting assignment failure."""

    try:
        return _WindowsJob.assign(process.pid, api=api)
    except Exception:
        if process.returncode is None:
            process.kill()
        await process.wait()
        raise


class ProcessSupervisor:
    """Own process groups, event history, cancellation, limits, and artifacts.

    On POSIX a guard process leads a new session and starts the program in it.
    The guard sends the signals of a stop, so the stop also completes when the
    service dies in the middle of it. The end of a run follows from the guard's
    report and from the end of the output, and every wait for them has a bound:
    a process that survives and keeps the output open turns the run into a
    ``cleanup_incomplete`` failure instead of leaving it active.

    Windows children use ``CREATE_NEW_PROCESS_GROUP`` and a kill-on-close Job
    Object; graceful cancellation sends ``CTRL_BREAK_EVENT`` before the whole
    owned job is terminated, including after the root process exits naturally.
    """

    def __init__(
        self,
        *,
        run_root: Path,
        staging_roots: Iterable[Path] = (),
        staging_source_resolver: Callable[[str], Path] | None = None,
        env_allowlist: Iterable[str] = (),
        env_passthrough_allowlist: Iterable[str] = (),
        service_environment: Mapping[str, str] | None = None,
        disconnect_policy: DisconnectPolicy = DisconnectPolicy.CANCEL,
        terminate_grace_seconds: float = 1.0,
        shutdown_grace_seconds: float | None = None,
        max_staging_bytes: int = 16 * 1024 * 1024,
        max_output_bytes: int = 8 * 1024 * 1024,
        max_events_per_run: int = 1024,
        max_completed_runs: int = 64,
    ) -> None:
        if terminate_grace_seconds <= 0:
            raise ValueError("terminate_grace_seconds must be positive")
        if shutdown_grace_seconds is not None and shutdown_grace_seconds <= 0:
            raise ValueError("shutdown_grace_seconds must be positive")
        if max_staging_bytes <= 0 or max_output_bytes <= 0 or max_completed_runs <= 0:
            raise ValueError("staging, output, and registry limits must be positive")
        if max_events_per_run < 4:
            raise ValueError("max_events_per_run must be at least four")
        run_root.mkdir(parents=True, exist_ok=True)
        self.run_root = run_root.resolve()
        self.staging_roots = tuple(Path(root).resolve() for root in staging_roots)
        self.staging_source_resolver = staging_source_resolver
        self.env_allowlist = frozenset(env_allowlist)
        self.env_passthrough_allowlist = frozenset(env_passthrough_allowlist)
        self.service_environment = dict(
            self._platform_environment() if service_environment is None else service_environment
        )
        self.disconnect_policy = disconnect_policy
        self.terminate_grace_seconds = terminate_grace_seconds
        #: The longest grace of any run while the service itself is ending.
        self.shutdown_grace_seconds = (
            terminate_grace_seconds if shutdown_grace_seconds is None else shutdown_grace_seconds
        )
        self.max_staging_bytes = max_staging_bytes
        self.max_output_bytes = max_output_bytes
        self.max_events_per_run = max_events_per_run
        self.max_completed_runs = max_completed_runs
        self._runs: dict[str, _RunRecord] = {}
        self._runs_lock = asyncio.Lock()
        self._closing = False

    @staticmethod
    def tree_stop_supported() -> bool:
        """Whether a run can be ended whose launcher starts ranks in sessions of their own.

        It takes a run with ``RunSpec.lifeline`` whose launcher starts its ranks
        through :mod:`nw_capabilities.rank_guard`, which needs POSIX process
        groups. A launcher that keeps its ranks in the run's process group, such
        as ``tidist.loopback``, needs none of this.
        """

        return os.name != "nt"

    @staticmethod
    def _platform_environment() -> dict[str, str]:
        if os.name != "nt":
            return {}
        required = ("SystemRoot", "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP")
        return {name: os.environ[name] for name in required if name in os.environ}

    def _validate_spec(self, spec: RunSpec) -> _PreparedSpec:
        self._reject_shell_execution(spec.argv)
        cwd = _relative_path(spec.cwd, "cwd", allow_empty=True)
        environment = dict(self.service_environment)
        explicit_names = {entry.name for entry in spec.env}
        for entry in spec.env:
            if entry.name not in self.env_allowlist:
                raise RunPolicyError(
                    f"environment entry {entry.name!r} is not in the service allowlist"
                )
            if "\x00" in entry.value:
                raise RunPolicyError(f"environment entry {entry.name!r} contains a NUL")
            environment[entry.name] = entry.value
        if len(set(spec.env_passthrough)) != len(spec.env_passthrough):
            raise RunPolicyError("environment passthrough names must be unique")
        for name in spec.env_passthrough:
            if name in explicit_names:
                raise RunPolicyError(f"environment name {name!r} is both explicit and passthrough")
            if name not in self.env_passthrough_allowlist:
                raise RunPolicyError(
                    f"environment passthrough {name!r} is not in the service allowlist"
                )
            if name in os.environ:
                environment[name] = os.environ[name]

        staging_snapshots: dict[int, _StagingSnapshot] = {}
        staging_bytes = 0
        for index, entry in enumerate(spec.staging):
            _relative_path(entry.target, "staging target")
            if entry.action is StagingAction.WRITE:
                staging_bytes += len(entry.content.encode("utf-8"))
                if staging_bytes > self.max_staging_bytes:
                    raise RunPolicyError(
                        f"staging writes total {staging_bytes} bytes, "
                        f"limit is {self.max_staging_bytes}"
                    )
            if entry.action is not StagingAction.COPY:
                continue
            if self.staging_source_resolver is None:
                raise RunPolicyError("copy staging requires a service staging source resolver")
            try:
                unresolved_source = Path(self.staging_source_resolver(entry.source))
                snapshot = self._snapshot_staging_source(
                    unresolved_source,
                    byte_limit=self.max_staging_bytes - staging_bytes,
                )
            except RunPolicyError:
                raise
            except (OSError, ValueError) as exception:
                raise RunPolicyError(
                    f"staging source {entry.source!r} could not be resolved"
                ) from exception
            staging_bytes += snapshot.byte_length
            staging_snapshots[index] = snapshot
        if staging_bytes > self.max_staging_bytes:
            raise RunPolicyError(
                f"staging writes total {staging_bytes} bytes, limit is {self.max_staging_bytes}"
            )
        for artifact in spec.artifacts:
            _relative_path(artifact.path, "artifact path")
        return _PreparedSpec(
            environment=environment,
            cwd_relative=cwd,
            staging_snapshots=staging_snapshots,
            output_limit=min(
                spec.limits.max_output_bytes or self.max_output_bytes,
                self.max_output_bytes,
            ),
            terminate_grace_seconds=min(
                spec.limits.terminate_grace_seconds or self.terminate_grace_seconds,
                max(_MAX_GRACE_SECONDS, self.terminate_grace_seconds),
            ),
            kernels=kernel_request(spec),
        )

    @staticmethod
    def _executable_name(value: str) -> str:
        name = value.replace("\\", "/").rsplit("/", 1)[-1].casefold()
        for suffix in (".exe", ".com", ".bat", ".cmd"):
            if name.endswith(suffix):
                return name[: -len(suffix)]
        return name

    @classmethod
    def _reject_shell_execution(cls, argv: tuple[str, ...]) -> None:
        shells = {"sh", "bash", "zsh", "dash", "fish", "cmd", "powershell", "pwsh"}
        lowered_executable = argv[0].replace("\\", "/").rsplit("/", 1)[-1].casefold()
        if lowered_executable.endswith((".sh", ".bash", ".zsh", ".fish", ".ps1", ".bat", ".cmd")):
            raise RunPolicyError(f"shell interpreter execution is forbidden: {argv[0]!r}")
        executable = cls._executable_name(argv[0])
        if executable in shells:
            raise RunPolicyError(f"shell interpreter execution is forbidden: {argv[0]!r}")
        if executable != "env":
            return
        index = 1
        while index < len(argv):
            argument = argv[index]
            if argument == "--":
                index += 1
                break
            if (
                argument.startswith("-S")
                or argument == "--split-string"
                or argument.startswith("--split-string=")
            ):
                raise RunPolicyError("shell interpreter indirection through env is forbidden")
            if argument in {"-u", "--unset", "-C", "--chdir", "-a", "--argv0"}:
                index += 2
                continue
            if argument.startswith(("-u", "-C", "-a")) and len(argument) > 2:
                index += 1
                continue
            if argument.startswith("-"):
                index += 1
                continue
            name, separator, _value = argument.partition("=")
            if separator and name and name.replace("_", "a").isalnum():
                index += 1
                continue
            break
        if index < len(argv) and cls._executable_name(argv[index]) in shells:
            raise RunPolicyError("shell interpreter indirection through env is forbidden")

    def _snapshot_staging_source(self, source: Path, *, byte_limit: int) -> _StagingSnapshot:
        lexical = Path(os.path.abspath(source))
        containing_root = next(
            (root for root in self.staging_roots if _is_contained(lexical, root)),
            None,
        )
        if containing_root is None:
            raise RunPolicyError(f"staging source {source} is outside configured staging roots")
        if os.name != "nt" and hasattr(os, "O_NOFOLLOW"):
            return self._snapshot_posix_source(
                containing_root,
                lexical.relative_to(containing_root),
                byte_limit=byte_limit,
            )
        return self._snapshot_portable_source(
            lexical,
            containing_root,
            byte_limit=byte_limit,
        )

    @staticmethod
    def _read_snapshot_file(descriptor: int, byte_limit: int) -> bytes:
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(descriptor, min(64 * 1024, byte_limit - total + 1))
            if not chunk:
                return b"".join(chunks)
            total += len(chunk)
            if total > byte_limit:
                raise RunPolicyError("staging copy exceeds the service staging-byte limit")
            chunks.append(chunk)

    def _snapshot_posix_source(
        self,
        root: Path,
        relative: Path,
        *,
        byte_limit: int,
    ) -> _StagingSnapshot:
        directory_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW
        descriptor = os.open(root, directory_flags)
        try:
            for index, part in enumerate(relative.parts):
                flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
                if index < len(relative.parts) - 1:
                    flags |= os.O_DIRECTORY
                child = os.open(part, flags, dir_fd=descriptor)
                os.close(descriptor)
                descriptor = child
            source_stat = os.fstat(descriptor)
            if stat.S_ISREG(source_stat.st_mode):
                content = self._read_snapshot_file(descriptor, byte_limit)
                return _StagingSnapshot(
                    is_directory=False,
                    directories=(),
                    files=(_StagedFile(Path("."), content),),
                    byte_length=len(content),
                )
            if not stat.S_ISDIR(source_stat.st_mode):
                raise RunPolicyError("staging source is not a regular file or directory")
            directories: list[Path] = []
            files: list[_StagedFile] = []
            total = self._snapshot_posix_directory(
                descriptor,
                Path("."),
                directories,
                files,
                byte_limit,
            )
            return _StagingSnapshot(True, tuple(directories), tuple(files), total)
        except OSError as exception:
            raise RunPolicyError(
                "staging source contains a symbolic link or changed"
            ) from exception
        finally:
            os.close(descriptor)

    def _snapshot_posix_directory(
        self,
        descriptor: int,
        relative: Path,
        directories: list[Path],
        files: list[_StagedFile],
        byte_limit: int,
    ) -> int:
        total = 0
        for name in sorted(os.listdir(descriptor)):
            child_relative = relative / name
            before = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
            if stat.S_ISLNK(before.st_mode):
                raise RunPolicyError("staging source tree contains a symbolic link")
            flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
            if stat.S_ISDIR(before.st_mode):
                flags |= os.O_DIRECTORY
            elif not stat.S_ISREG(before.st_mode):
                raise RunPolicyError("staging source tree contains a special file")
            child = os.open(name, flags, dir_fd=descriptor)
            try:
                after = os.fstat(child)
                if (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino):
                    raise RunPolicyError("staging source changed while it was snapshotted")
                if stat.S_ISDIR(after.st_mode):
                    directories.append(child_relative)
                    total += self._snapshot_posix_directory(
                        child,
                        child_relative,
                        directories,
                        files,
                        byte_limit - total,
                    )
                else:
                    content = self._read_snapshot_file(child, byte_limit - total)
                    files.append(_StagedFile(child_relative, content))
                    total += len(content)
            finally:
                os.close(child)
        return total

    def _snapshot_portable_source(
        self,
        source: Path,
        containing_root: Path,
        *,
        byte_limit: int,
    ) -> _StagingSnapshot:
        """Snapshot with identity checks where dir-fd traversal is unavailable."""

        try:
            before = source.lstat()
        except OSError as exception:
            raise RunPolicyError("staging source could not be opened") from exception
        if stat.S_ISLNK(before.st_mode):
            raise RunPolicyError("staging source must not be a symbolic link")
        binary_flag = getattr(os, "O_BINARY", 0)
        if stat.S_ISREG(before.st_mode):
            descriptor = os.open(source, os.O_RDONLY | binary_flag)
            try:
                after = os.fstat(descriptor)
                if (before.st_dev, before.st_ino) != (after.st_dev, after.st_ino):
                    raise RunPolicyError("staging source changed while it was snapshotted")
                self._assert_windows_descriptor_contained(descriptor, containing_root)
                content = self._read_snapshot_file(descriptor, byte_limit)
            finally:
                os.close(descriptor)
            return _StagingSnapshot(
                is_directory=False,
                directories=(),
                files=(_StagedFile(Path("."), content),),
                byte_length=len(content),
            )
        if not stat.S_ISDIR(before.st_mode):
            raise RunPolicyError("staging source is not a regular file or directory")
        directories: list[Path] = []
        files: list[_StagedFile] = []
        total = 0
        for candidate in sorted(source.rglob("*")):
            relative = candidate.relative_to(source)
            candidate_before = candidate.lstat()
            if stat.S_ISLNK(candidate_before.st_mode):
                raise RunPolicyError("staging source tree contains a symbolic link")
            if stat.S_ISDIR(candidate_before.st_mode):
                if not _is_contained(candidate.resolve(strict=True), containing_root):
                    raise RunPolicyError("staging source tree escaped its configured root")
                directories.append(relative)
                continue
            if not stat.S_ISREG(candidate_before.st_mode):
                raise RunPolicyError("staging source tree contains a special file")
            descriptor = os.open(candidate, os.O_RDONLY | binary_flag)
            try:
                candidate_after = os.fstat(descriptor)
                if (candidate_before.st_dev, candidate_before.st_ino) != (
                    candidate_after.st_dev,
                    candidate_after.st_ino,
                ):
                    raise RunPolicyError("staging source changed while it was snapshotted")
                self._assert_windows_descriptor_contained(descriptor, containing_root)
                content = self._read_snapshot_file(descriptor, byte_limit - total)
            finally:
                os.close(descriptor)
            files.append(_StagedFile(relative, content))
            total += len(content)
        return _StagingSnapshot(True, tuple(directories), tuple(files), total)

    @staticmethod
    def _assert_windows_descriptor_contained(descriptor: int, root: Path) -> None:
        """Validate the canonical path of the opened Windows file handle."""

        if os.name != "nt":
            return
        import ctypes
        import msvcrt
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetFinalPathNameByHandleW.argtypes = (
            wintypes.HANDLE,
            wintypes.LPWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
        )
        kernel32.GetFinalPathNameByHandleW.restype = wintypes.DWORD
        handle = msvcrt.get_osfhandle(descriptor)
        required = kernel32.GetFinalPathNameByHandleW(handle, None, 0, 0)
        if required == 0:
            raise OSError(ctypes.get_last_error(), "GetFinalPathNameByHandleW failed")
        buffer = ctypes.create_unicode_buffer(required + 1)
        written = kernel32.GetFinalPathNameByHandleW(handle, buffer, len(buffer), 0)
        if written == 0 or written >= len(buffer):
            raise OSError(ctypes.get_last_error(), "GetFinalPathNameByHandleW failed")
        final_name = buffer.value
        if final_name.startswith("\\\\?\\UNC\\"):
            final_name = "\\\\" + final_name[8:]
        elif final_name.startswith("\\\\?\\"):
            final_name = final_name[4:]
        final_path = Path(final_name).resolve(strict=True)
        if not _is_contained(final_path, root):
            raise RunPolicyError("opened staging source escaped its configured root")

    async def start(
        self,
        spec: RunSpec,
        *,
        refuse_busy_gpus: bool = False,
        abandoned: Callable[[], Awaitable[bool]] | None = None,
    ) -> RunStatus:
        """Validate, register, stage, and exec without ever invoking a shell.

        Every run holds the GPUs its spec names. ``refuse_busy_gpus`` makes this start fail
        when an active run holds one of them; the default starts it all the same.

        ``abandoned`` is asked once the run folder is staged. When it says that nobody waits
        for this run any more, the run is cancelled before it has a process: its GPUs are free
        again and its folder is removed.

        Raises:
            GpusInUseError: the run was refused and nothing was started.
        """

        if not isinstance(spec, RunSpec):
            raise TypeError("ProcessSupervisor.start requires a validated RunSpec")
        # Resolver calls and copied-tree sizing may touch a slow filesystem.
        # Keep that work off the server event loop so /health remains live.
        prepared = await asyncio.to_thread(self._validate_spec, spec)
        claim = gpu_claim(spec)
        async with self._runs_lock:
            if self._closing:
                raise RuntimeError("the process supervisor is shutting down")
            self._prune_completed_locked()
            if refuse_busy_gpus and claim is not None and claim.on_cuda:
                # Under the lock that registers a run: of two starts at once, one sees the other.
                refuse_gpus_in_use(
                    claim,
                    [
                        record.gpu_claim
                        for record in self._runs.values()
                        if record.gpu_claim is not None and not record.done.is_set()
                    ],
                )
            run_id = uuid.uuid4().hex
            run_directory = (self.run_root / run_id).resolve()
            if not _is_contained(run_directory, self.run_root):  # pragma: no cover - uuid invariant
                raise RunPolicyError("generated output directory escaped the configured run root")
            record = _RunRecord(
                run_id=run_id,
                spec=spec,
                run_directory=run_directory,
                prepared=prepared,
                events=OrderedRunEvents(run_id, max_events=self.max_events_per_run),
                gpu_claim=claim,
            )
            await record.events.append(
                RunEventKind.STARTED,
                details={
                    "platform": os.name,
                    "phase": "staging",
                },
            )
            self._runs[run_id] = record

        stage_task = asyncio.create_task(asyncio.to_thread(self._stage, record))
        record.stage_task = stage_task
        try:
            await asyncio.shield(stage_task)
            left = abandoned is not None and await abandoned()
        except asyncio.CancelledError:
            await self._terminalize_before_spawn(record, reason="start_cancelled")
            record.cleanup_task = asyncio.create_task(
                self._cleanup_after_staging(record, stage_task)
            )
            raise
        except Exception as exception:
            async with record.lifecycle_lock:
                if not record.done.is_set():
                    await self._finish_failed(record, "launch_failed", None, exception)
                    self._finalize_record(record)
            await self._cleanup_run_directory(record)
            return self._status(record)

        if left:  # without a process, the end of this method removes the folder
            await self._terminalize_before_spawn(record, reason="client_disconnect")

        caller_cancelled = False
        launch_exception: Exception | None = None
        async with record.lifecycle_lock:
            if record.done.is_set() or record.stop_reason:
                process = None
            else:
                spawn_task = asyncio.create_task(self._spawn(record))
                try:
                    process = await asyncio.shield(spawn_task)
                except asyncio.CancelledError:
                    caller_cancelled = True
                    try:
                        process = await spawn_task
                    except (
                        Exception
                    ) as exception:  # pragma: no cover - rare cancelled launch failure
                        process = None
                        launch_exception = exception
                except Exception as exception:
                    process = None
                    launch_exception = exception
                if process is not None:
                    record.process = process
                    record.group_id = process.pid
                    record.started_at = datetime.now(timezone.utc)
                    record.state = "running"
                    with _ACTIVE_PIDS_LOCK:
                        _ACTIVE_PIDS.add(process.pid)
                    record.readers = (
                        asyncio.create_task(
                            self._read_output(record, process.stdout, LogStream.STDOUT)
                        ),
                        asyncio.create_task(
                            self._read_output(record, process.stderr, LogStream.STDERR)
                        ),
                    )
                    record.monitor_task = asyncio.create_task(self._monitor(record))
                    if self._closing:
                        # The shutdown may have given up waiting for this start.
                        await self._stop(record, RunEventKind.CANCELLED, "service_shutdown")
                elif launch_exception is not None and not record.done.is_set():
                    await self._finish_failed(record, "launch_failed", None, launch_exception)
                    self._finalize_record(record)

        if process is None:
            await self._cleanup_run_directory(record)
        if caller_cancelled:
            if process is not None:
                await self.cancel(record.run_id, reason="start_cancelled")
            raise asyncio.CancelledError
        return self._status(record)

    async def _terminalize_before_spawn(self, record: _RunRecord, *, reason: str) -> bool:
        async with record.lifecycle_lock:
            if record.process is not None or record.done.is_set():
                return False
            await self._set_stop(record, RunEventKind.CANCELLED, reason)
            await self._finish_cancelled(record, None)
            self._finalize_record(record)
            return True

    async def _cleanup_after_staging(
        self,
        record: _RunRecord,
        stage_task: asyncio.Task[None],
    ) -> None:
        try:
            await stage_task
        except Exception:
            pass
        await self._cleanup_run_directory(record)

    async def _cleanup_run_directory(self, record: _RunRecord) -> None:
        if not _is_contained(
            record.run_directory, self.run_root
        ):  # pragma: no cover - UUID invariant
            return
        await asyncio.to_thread(shutil.rmtree, record.run_directory, True)

    @staticmethod
    def _finalize_record(record: _RunRecord) -> None:
        record.finished_at = datetime.now(timezone.utc)
        terminal = record.events.terminal
        record.state = terminal.kind if terminal is not None else "failed"
        record.done.set()

    def _stage(self, record: _RunRecord) -> None:
        record.run_directory.mkdir(mode=0o700, parents=False, exist_ok=False)
        for index, entry in enumerate(record.spec.staging):
            target_relative = _relative_path(entry.target, "staging target")
            target = (record.run_directory / target_relative).resolve()
            if not _is_contained(target, record.run_directory):
                raise RunPolicyError(f"staging target {entry.target!r} escaped the run directory")
            if target.exists():
                raise RunPolicyError(f"staging target {entry.target!r} is declared more than once")
            if entry.action is StagingAction.MKDIR:
                target.mkdir(parents=True, exist_ok=False)
            elif entry.action is StagingAction.WRITE:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(entry.content, encoding="utf-8")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                snapshot = record.prepared.staging_snapshots[index]
                if snapshot.is_directory:
                    target.mkdir(parents=False, exist_ok=False)
                    for directory in snapshot.directories:
                        (target / directory).mkdir(parents=True, exist_ok=False)
                    for staged_file in snapshot.files:
                        staged_target = target / staged_file.relative_path
                        staged_target.parent.mkdir(parents=True, exist_ok=True)
                        staged_target.write_bytes(staged_file.content)
                else:
                    target.write_bytes(snapshot.files[0].content)
        cwd = (record.run_directory / record.prepared.cwd_relative).resolve()
        if not _is_contained(cwd, record.run_directory) or not cwd.is_dir():
            raise RunPolicyError(f"cwd {record.spec.cwd!r} does not name a staged directory")

    async def _spawn(self, record: _RunRecord) -> asyncio.subprocess.Process:
        cwd = (record.run_directory / record.prepared.cwd_relative).resolve()
        kwargs: dict[str, Any] = {
            "cwd": str(cwd),
            "env": record.prepared.environment,
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
        }
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            kwargs["stdin"] = asyncio.subprocess.PIPE
        else:
            kwargs["start_new_session"] = True
            kwargs["stdin"] = asyncio.subprocess.PIPE
            status_read, status_write = os.pipe()
            status_transport: asyncio.ReadTransport | None = None
            try:
                try:
                    process = await asyncio.create_subprocess_exec(
                        sys.executable,
                        "-c",
                        "import sys; "
                        "from nw_capabilities.process_supervisor import _posix_run_guard; "
                        "_posix_run_guard(int(sys.argv[1]))",
                        str(status_write),
                        pass_fds=(status_write,),
                        **kwargs,
                    )
                finally:
                    os.close(status_write)
                try:
                    assert process.stdin is not None  # PIPE invariant
                    payload = json.dumps(
                        {
                            "argv": list(record.spec.argv),
                            "cwd": str(cwd),
                            "env": record.prepared.environment,
                            "terminate_grace_seconds": record.prepared.terminate_grace_seconds,
                            "lifeline": record.spec.lifeline,
                            "kernels": record.prepared.kernels,
                        },
                        separators=(",", ":"),
                    ).encode("utf-8")
                    process.stdin.write(payload + b"\n")
                    await process.stdin.drain()
                    record.guard_status, status_transport = await self._open_guard_status(
                        status_read
                    )
                    status = await asyncio.wait_for(
                        self._read_launch_report(record.guard_status),
                        timeout=_LAUNCH_SECONDS,
                    )
                    if status.get("ok") is not True:
                        raise OSError(
                            f"{status.get('exception_type', 'ProcessError')}: "
                            f"{status.get('error', 'provider launch failed')}"
                        )
                    # Keep stdin open: EOF is the exact owner-death signal that
                    # makes the guard kill only this run's process group.
                except Exception:
                    # EOF lets the guard end the group itself. The signal is for
                    # a guard that is stuck; no wait here depends on the output,
                    # which a stray descendant could hold open.
                    process.stdin.close()
                    if not await self._reaped(process, _REAP_SECONDS):
                        self._signal_posix_group(process.pid, signal.SIGKILL)
                        await self._reaped(process, _REAP_SECONDS)
                    raise
                record.guard_status_transport = status_transport
                status_transport = None
                return process
            finally:
                if status_transport is not None:
                    status_transport.close()
                elif record.guard_status_transport is None:
                    os.close(status_read)

        # The trusted launcher cannot create the requested descendant until it
        # receives its payload. This closes the create-to-AssignProcessToJobObject
        # race without depending on asyncio's private Windows transport handles.
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            "from nw_capabilities.process_supervisor import _windows_job_launcher; "
            "_windows_job_launcher()",
            **kwargs,
        )
        try:
            record.windows_job = await _claim_windows_job(process)
            assert process.stdin is not None  # PIPE invariant
            payload = json.dumps(
                {
                    "argv": list(record.spec.argv),
                    "cwd": str(cwd),
                    "env": record.prepared.environment,
                    "kernels": record.prepared.kernels,
                },
                separators=(",", ":"),
            ).encode("utf-8")
            process.stdin.write(payload + b"\n")
            await process.stdin.drain()
            process.stdin.close()
        except Exception:
            if record.windows_job is not None:
                try:
                    record.windows_job.terminate()
                finally:
                    record.windows_job.close()
                    record.windows_job = None
            if process.returncode is None:
                process.kill()
            await self._reaped(process, _REAP_SECONDS)
            raise
        return process

    @staticmethod
    async def _open_guard_status(
        status_fd: int,
    ) -> tuple[asyncio.StreamReader, asyncio.ReadTransport]:
        """Read the guard's status pipe in the event loop; the transport owns the pipe."""

        loop = asyncio.get_running_loop()
        reader = asyncio.StreamReader()
        transport, _ = await loop.connect_read_pipe(
            lambda: asyncio.StreamReaderProtocol(reader),
            os.fdopen(status_fd, "rb", buffering=0),
        )
        return reader, transport

    @staticmethod
    async def _read_launch_report(reader: asyncio.StreamReader) -> dict[str, Any]:
        line = await reader.readline()
        if not line:
            raise EOFError("run guard closed without reporting launch status")
        value = json.loads(line)
        if not isinstance(value, dict):
            raise TypeError("run guard status must be an object")
        return value

    @staticmethod
    async def _reaped(process: asyncio.subprocess.Process, timeout: float) -> bool:
        """Wait for the process alone.

        ``process.wait()`` also waits until its output is closed, and any
        surviving descendant can keep that open for ever.
        """

        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while process.returncode is None:
            if loop.time() >= deadline:
                return False
            await asyncio.sleep(0.01)
        return True

    async def _read_output(
        self,
        record: _RunRecord,
        stream: asyncio.StreamReader | None,
        stream_name: LogStream,
    ) -> None:
        """Consume one stream; an error stops the run instead of blocking it.

        Without a reader the program would wait for ever on a full pipe. The
        monitor reports the error when the run has ended.
        """

        try:
            await self._consume_output(record, stream, stream_name)
        except Exception:
            await self._stop(record, RunEventKind.FAILED, "supervisor_error")
            while stream is not None and await stream.read(64 * 1024):
                pass
            raise

    async def _consume_output(
        self,
        record: _RunRecord,
        stream: asyncio.StreamReader | None,
        stream_name: LogStream,
    ) -> None:
        if stream is None:  # pragma: no cover - PIPE invariant
            return
        buffered = b""
        discarding = False
        while True:
            chunk = await stream.read(4096)
            if not chunk:
                if buffered:
                    await self._emit_process_line(
                        record, buffered.decode("utf-8", errors="replace"), stream_name
                    )
                return
            if discarding:
                # Keep reading: with a full pipe the stream never reports its end.
                continue
            async with record.output_lock:
                record.output_bytes += len(chunk)
                exceeded = record.output_bytes > record.prepared.output_limit
            if exceeded:
                await self._stop(record, RunEventKind.FAILED, "output_limit")
                discarding = True
                buffered = b""
                continue
            buffered += chunk
            while b"\n" in buffered:
                raw_line, buffered = buffered.split(b"\n", 1)
                await self._emit_process_line(
                    record,
                    raw_line.decode("utf-8", errors="replace") + "\n",
                    stream_name,
                )
            if len(buffered) > 64 * 1024:
                await self._emit_process_line(
                    record,
                    buffered.decode("utf-8", errors="replace"),
                    stream_name,
                )
                buffered = b""

    async def _emit_process_line(
        self,
        record: _RunRecord,
        line: str,
        stream: LogStream,
    ) -> None:
        parsed = parse_process_line(line, stream)
        if parsed.kind != RunEventKind.ARTIFACT:
            await self._append_nonterminal(record, parsed.kind, **parsed.payload)
            return
        announcement = parsed.payload["artifact"]
        assert isinstance(announcement, ArtifactAnnouncement)
        await self._announce_artifact(record, announcement)

    async def _announce_artifact(
        self,
        record: _RunRecord,
        announcement: ArtifactAnnouncement,
    ) -> bool:
        try:
            relative = _relative_path(announcement.path, "artifact path")
            resolved = (record.run_directory / relative).resolve(strict=True)
        except (OSError, ValueError, RuntimeError):
            # Also a NUL in the path and, before Python 3.13, a loop of symbolic links.
            await self._artifact_rejected(record, announcement.path)
            return False
        if not _is_contained(resolved, record.run_directory) or not resolved.is_file():
            await self._artifact_rejected(record, announcement.path)
            return False
        artifact_key = (announcement.name, resolved)
        if artifact_key in record.announced_artifacts:
            return True
        record.announced_artifacts.add(artifact_key)
        relative_name = resolved.relative_to(record.run_directory).as_posix()
        declared = any(
            declaration.name == announcement.name
            and fnmatch.fnmatch(relative_name, declaration.path.replace("\\", "/"))
            for declaration in record.spec.artifacts
        )
        await self._append_nonterminal(
            record,
            RunEventKind.ARTIFACT,
            artifact=RunArtifact(
                name=announcement.name,
                declared=declared,
                handle=ResourceHandle(
                    handle=f"artifact:{record.run_id}/{relative_name}",
                    kind=ResourceKind.FILE,
                    label=announcement.name,
                    media_type=announcement.media_type,
                    byte_length=resolved.stat().st_size,
                ),
            ),
        )
        return True

    async def _artifact_rejected(self, record: _RunRecord, path: str) -> None:
        await self._append_nonterminal(
            record,
            RunEventKind.DIAGNOSTIC,
            diagnostic=Diagnostic(
                code="artifact_path_rejected",
                severity=Severity.ERROR,
                message=f"artifact path {path!r} is missing or outside the run directory",
                source=DiagnosticSource.SERVICE,
            ),
        )

    async def _append_nonterminal(
        self,
        record: _RunRecord,
        kind: str,
        **payload: Any,
    ) -> RunEvent | None:
        event = await record.events.append(kind, **payload)
        if (
            event is not None
            and event.diagnostic is not None
            and event.diagnostic.code == "run_event_limit_reached"
        ):
            await self._stop(record, RunEventKind.FAILED, "event_limit")
        return event

    async def _collect_declared_artifacts(self, record: _RunRecord) -> tuple[str, ...]:
        found, missing = await asyncio.to_thread(self._scan_declared_artifacts, record)
        for name, path, media_type in found:
            await self._announce_artifact(
                record,
                ArtifactAnnouncement(name=name, path=path, media_type=media_type),
            )
        return missing

    @staticmethod
    def _scan_declared_artifacts(
        record: _RunRecord,
    ) -> tuple[tuple[tuple[str, str, str], ...], tuple[str, ...]]:
        found: list[tuple[str, str, str]] = []
        missing: list[str] = []
        for declaration in record.spec.artifacts:
            matched = False
            for candidate in record.run_directory.glob(declaration.path.replace("\\", "/")):
                try:
                    resolved = candidate.resolve(strict=True)
                except (OSError, RuntimeError):
                    continue
                if not _is_contained(resolved, record.run_directory) or not resolved.is_file():
                    continue
                matched = True
                found.append(
                    (
                        declaration.name,
                        resolved.relative_to(record.run_directory).as_posix(),
                        declaration.media_type,
                    )
                )
            if not matched and not declaration.optional:
                missing.append(declaration.name)
        return tuple(found), tuple(missing)

    async def _program_exit(self, record: _RunRecord) -> int | None:
        """Return the program's exit code, or the guard's own if it died first."""

        process = record.process
        assert process is not None
        if record.guard_status is None:
            # ``process.wait()`` would also wait for children that hold the output.
            while process.returncode is None:
                await asyncio.sleep(_GUARD_POLL_SECONDS)
            return process.returncode
        line = await record.guard_status.readline()
        if line:
            return int(json.loads(line)["exit"])
        await self._reaped(process, _REAP_SECONDS)
        return process.returncode

    @staticmethod
    async def _finished_before(
        tasks: Iterable[asyncio.Task[Any]],
        deadline: Callable[[], float],
    ) -> bool:
        """Wait for the tasks up to a deadline that may move while waiting."""

        loop = asyncio.get_running_loop()
        while True:
            pending = [task for task in tasks if not task.done()]
            if not pending:
                return True
            remaining = deadline() - loop.time()
            if remaining <= 0:
                return False
            await asyncio.wait(pending, timeout=min(remaining, 0.05))

    async def _monitor(self, record: _RunRecord) -> None:
        process = record.process
        assert process is not None
        loop = asyncio.get_running_loop()
        return_code: int | None = None
        program_exit = asyncio.create_task(self._program_exit(record))
        stop_requested = asyncio.create_task(record.stop_requested.wait())
        ending = (program_exit, *record.readers)
        try:
            done, _ = await asyncio.wait(
                {program_exit, stop_requested},
                timeout=record.spec.limits.wall_time_seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                await self._stop(record, RunEventKind.FAILED, "timeout")
            drained_by = loop.time() + _EXIT_DRAIN_SECONDS
            if record.stop_requested.is_set() or not await self._finished_before(
                ending, lambda: 0.0 if self._group_is_gone(record) else drained_by
            ):
                # Either a stop is under way, or the program left descendants.
                self._request_stop(record)
                await self._finished_before(
                    ending,
                    lambda: 0.0 if self._group_is_gone(record) else record.stop_deadline or 0.0,
                )
            self._kill_run_tree(record)
            killed_at = loop.time()
            clean = await self._finished_before(
                ending,
                lambda: (
                    killed_at + (_SHUTDOWN_DRAIN_SECONDS if self._closing else _KILL_DRAIN_SECONDS)
                ),
            )
            for reader in record.readers:
                if not reader.done():
                    reader.cancel()
            if program_exit.done():
                return_code = program_exit.result()
            await self._reaped(process, _REAP_SECONDS)
            if not clean:
                # asyncio has no public way to let go of a pipe that never ends.
                transport = getattr(process, "_transport", None)
                if transport is not None:
                    transport.close()
            for reader in record.readers:
                if reader.done() and not reader.cancelled():
                    reader.result()
            missing = await self._collect_declared_artifacts(record)
            if not clean:
                await self._finish_failed(
                    record,
                    "cleanup_incomplete",
                    return_code,
                    details={"reason": record.stop_reason or "process_exit"},
                )
            elif record.stop_kind == RunEventKind.CANCELLED:
                await self._finish_cancelled(record, return_code)
            elif record.stop_reason:
                await self._finish_failed(record, record.stop_reason, return_code)
            elif return_code != 0:
                await self._finish_failed(record, "process_exit", return_code)
            elif missing:
                await self._finish_failed(
                    record,
                    "missing_artifact",
                    return_code,
                    details={"missing": list(missing)},
                )
            else:
                await record.events.append(RunEventKind.COMPLETED, exit_code=return_code)
        except Exception as exception:  # pragma: no cover - defensive terminal invariant
            details = {"reason": record.stop_reason} if record.stop_reason else None
            await self._finish_failed(
                record, "supervisor_error", return_code, exception, details=details
            )
        finally:
            # Also reached when the event loop is closed under a running program.
            self._kill_run_tree(record)
            for task in (program_exit, stop_requested, *record.readers):
                task.cancel()
            if process.stdin is not None:
                process.stdin.close()
            if record.guard_status_transport is not None:
                record.guard_status_transport.close()
            with _ACTIVE_PIDS_LOCK:
                _ACTIVE_PIDS.discard(process.pid)
            if record.windows_job is not None:
                try:
                    record.windows_job.close()
                except OSError:
                    pass
                record.windows_job = None
            self._finalize_record(record)

    async def _set_stop(self, record: _RunRecord, kind: str, reason: str) -> None:
        async with record.stop_lock:
            if not record.stop_reason and record.events.terminal is None:
                record.stop_kind = kind
                record.stop_reason = reason

    async def _stop(self, record: _RunRecord, kind: str, reason: str) -> None:
        """Record why the run ends, unless a reason exists, and start its stop."""

        await self._set_stop(record, kind, reason)
        self._request_stop(record)

    def _request_stop(self, record: _RunRecord) -> None:
        """Ask the program to end and set the time of the kill; the monitor waits.

        A second request can only bring the kill forward, which is how the end
        of the service shortens a stop that is already under way.
        """

        process = record.process
        if process is None or record.tree_killed or self._group_is_gone(record):
            return
        grace = record.prepared.terminate_grace_seconds
        if self._closing:
            grace = min(grace, self.shutdown_grace_seconds)
        deadline = asyncio.get_running_loop().time() + grace
        first = record.stop_deadline is None
        if record.stop_deadline is not None and record.stop_deadline <= deadline:
            return
        record.stop_deadline = deadline
        if os.name == "nt":
            if first and process.returncode is None:
                try:
                    os.kill(process.pid, signal.CTRL_BREAK_EVENT)
                except (OSError, ProcessLookupError):
                    process.terminate()
        elif process.returncode is None:
            assert process.stdin is not None  # PIPE invariant
            process.stdin.write(b"stop %.3f\n" % grace)
        elif first and record.group_id is not None:
            # The guard was killed alone; its group can still be running.
            self._signal_posix_group(record.group_id, signal.SIGTERM)
        record.stop_requested.set()

    @staticmethod
    def _group_is_gone(record: _RunRecord) -> bool:
        """Notice the end of a run group whose guard has been reaped, and forget its id.

        The system may give the id to another group from then on, so nothing may
        be sent to it any more. Until then the living guard, or a member that
        outlived it, keeps the id reserved.
        """

        if os.name == "nt" or record.process is None or record.process.returncode is None:
            return False
        if record.group_id is None:
            return True
        try:
            os.killpg(record.group_id, 0)
        except ProcessLookupError:
            with _ACTIVE_PIDS_LOCK:
                _ACTIVE_PIDS.discard(record.group_id)
            record.group_id = None
            record.tree_killed = True
            return True
        except OSError:
            pass
        return False

    def _kill_run_tree(self, record: _RunRecord) -> None:
        """Kill everything the service owns of this run, once."""

        if record.process is None or record.tree_killed:
            return
        record.tree_killed = True
        if record.windows_job is not None:
            try:
                record.windows_job.terminate()
            except OSError:
                record.windows_job.close()
                record.windows_job = None
            return
        if os.name == "nt":  # pragma: no cover - spawn enforces ownership
            if record.process.returncode is None:
                record.process.kill()
            return
        if not self._group_is_gone(record) and record.group_id is not None:
            self._signal_posix_group(record.group_id, signal.SIGKILL)

    @staticmethod
    def _signal_posix_group(group_id: int, sig: signal.Signals) -> None:
        try:
            own_group = os.getpgid(0)
            if group_id > 1 and group_id != own_group:
                os.killpg(group_id, sig)
        except (OSError, ProcessLookupError):
            return

    async def _finish_cancelled(self, record: _RunRecord, exit_code: int | None) -> None:
        await record.events.append(
            RunEventKind.CANCELLED,
            exit_code=exit_code,
            reason=record.stop_reason or "cancelled",
        )

    async def _finish_failed(
        self,
        record: _RunRecord,
        reason: str,
        exit_code: int | None,
        exception: Exception | None = None,
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        message = {
            "launch_failed": "the service could not create the run process",
            "timeout": "the run exceeded its wall-clock limit",
            "output_limit": "the run exceeded its output-byte limit",
            "event_limit": "the run exceeded its retained-event limit",
            "process_exit": f"the run process exited with code {exit_code}",
            "missing_artifact": "the run did not produce every required artifact",
            "cleanup_incomplete": (
                "a process of the run still holds its output after the stop and may be running"
            ),
            "supervisor_error": "the run supervisor encountered an internal error",
        }.get(reason, "the run failed")
        error_details = dict(details or {})
        if exception is not None:
            error_details["exception_type"] = type(exception).__name__
        await record.events.append(
            RunEventKind.FAILED,
            exit_code=exit_code,
            reason=reason,
            error=ErrorEnvelope(
                code=ErrorCode.RUN_FAILED,
                message=message,
                details=error_details,
                producer_version=RUN_EVENT_VERSION,
            ),
        )

    async def cancel(self, run_id: str, *, reason: str = "user") -> RunStatus:
        record = self._record(run_id)
        if record.done.is_set():
            return self._status(record)
        before_spawn = False
        async with record.lifecycle_lock:
            if record.done.is_set():
                return self._status(record)
            await self._stop(record, RunEventKind.CANCELLED, reason)
            if record.process is None:
                await self._finish_cancelled(record, None)
                self._finalize_record(record)
                before_spawn = True
        if before_spawn:
            if record.stage_task is not None and record.cleanup_task is None:
                record.cleanup_task = asyncio.create_task(
                    self._cleanup_after_staging(record, record.stage_task)
                )
            return self._status(record)
        await record.done.wait()
        return self._status(record)

    async def handle_disconnect(self, run_id: str) -> None:
        if self.disconnect_policy is DisconnectPolicy.KEEP_RUNNING:
            return
        try:
            await self.cancel(run_id, reason="client_disconnect")
        except UnknownRunError:
            return

    async def shutdown(self) -> None:
        """Stop every run, and return within a bound even if one does not end.

        A client that ends the service kills it a few seconds later, so the
        grace of a run is cut to ``shutdown_grace_seconds`` here.
        """

        async with self._runs_lock:
            self._closing = True
            active = [record for record in self._runs.values() if not record.done.is_set()]
        if not active:
            return
        stops = [
            asyncio.create_task(self.cancel(record.run_id, reason="service_shutdown"))
            for record in active
        ]
        _, pending = await asyncio.wait(
            stops, timeout=self.shutdown_grace_seconds + _SHUTDOWN_DRAIN_SECONDS + 0.5
        )
        for record in active:
            if not record.done.is_set():
                self._kill_run_tree(record)
        for stop in pending:
            stop.cancel()
        await asyncio.gather(*stops, return_exceptions=True)

    async def wait(self, run_id: str, *, timeout: float | None = None) -> RunEvent:
        record = self._record(run_id)
        await asyncio.wait_for(asyncio.shield(record.done.wait()), timeout=timeout)
        terminal = record.events.terminal
        if terminal is None:  # pragma: no cover - done invariant
            raise RuntimeError("a completed run has no terminal event")
        return terminal

    def status(self, run_id: str) -> RunStatus:
        return self._status(self._record(run_id))

    def events(self, run_id: str) -> tuple[RunEvent, ...]:
        return self._record(run_id).events.snapshot()

    def resolve_artifact(self, handle: str) -> Path:
        """Resolve one service-issued opaque handle after successful completion.

        The returned path is never derived from provider text alone: it must
        identify a retained run, name an artifact announced by that run, and
        still resolve to the same non-symlink regular file under the run root.
        """

        if self._closing or not isinstance(handle, str) or not handle.startswith("artifact:"):
            raise ArtifactResolutionError("unavailable")
        identity, separator, raw_path = handle[len("artifact:") :].partition("/")
        if not separator or not identity or not raw_path:
            raise ArtifactResolutionError("unavailable")
        try:
            record = self._record(identity)
            relative = _relative_path(raw_path, "artifact handle")
        except (UnknownRunError, RunPolicyError) as exception:
            raise ArtifactResolutionError("unavailable") from exception

        terminal = record.events.terminal
        if not record.done.is_set() or terminal is None or terminal.kind != RunEventKind.COMPLETED:
            raise ArtifactResolutionError("not_completed")

        lexical = record.run_directory / relative
        try:
            resolved = lexical.resolve(strict=True)
        except OSError as exception:
            raise ArtifactResolutionError("unavailable") from exception
        if (
            resolved != lexical.absolute()
            or not _is_contained(resolved, record.run_directory)
            or not resolved.is_file()
            or not any(path == resolved for _name, path in record.announced_artifacts)
        ):
            raise ArtifactResolutionError("unavailable")
        return resolved

    async def subscribe(self, run_id: str, *, after: int = -1) -> AsyncIterator[RunEvent]:
        record = self._record(run_id)
        async for event in record.events.subscribe(after):
            yield event

    def _record(self, run_id: str) -> _RunRecord:
        try:
            return self._runs[run_id]
        except KeyError as exception:
            raise UnknownRunError(f"unknown run id {run_id!r}") from exception

    @staticmethod
    def _status(record: _RunRecord) -> RunStatus:
        terminal = record.events.terminal
        return RunStatus(
            run_id=record.run_id,
            state=record.state,
            active=terminal is None and not record.done.is_set(),
            terminal_kind=terminal.kind if terminal is not None else "",
            exit_code=terminal.exit_code if terminal is not None else None,
            event_count=len(record.events.snapshot()),
            created_at=record.created_at,
            started_at=record.started_at,
            finished_at=record.finished_at,
            pid=record.process.pid if record.process is not None else None,
        )

    def _prune_completed_locked(self) -> None:
        completed = [record for record in self._runs.values() if record.done.is_set()]
        overflow = len(completed) - self.max_completed_runs + 1
        if overflow <= 0:
            return
        for record in sorted(completed, key=lambda item: item.finished_at or item.created_at)[
            :overflow
        ]:
            self._runs.pop(record.run_id, None)


__all__ = [
    "ArtifactResolutionError",
    "DisconnectPolicy",
    "ProcessSupervisor",
    "RunPolicyError",
    "RunStatus",
    "UnknownRunError",
]
