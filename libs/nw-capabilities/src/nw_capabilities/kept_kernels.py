"""Kernel folders that outlive a run, so that the next run does not compile everything again.

A run has a HOME of its own, and Taichi keeps compiled kernels below HOME. The run is therefore
pointed at a folder of the user instead::

    <cache folder of the user>/numerixweave/kernels/<Taichi build>/slot-<n>

Processes that write one such folder at the same time can damage it. A run holds the lock of its
slot from before its program starts until everything has ended, and the system releases the lock
however the process ends. The ranks of a decomposed run share the slot of the run but not a folder:
``tidist.cache`` gives each one ``rank<k>`` below it.

The service makes the request (:func:`kernel_request`), and the guard process of the run takes the
slot (:class:`KeptKernels`). Nothing here may make a run fail, and nothing imports Taichi.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import threading
import time
from collections.abc import Mapping
from concurrent.futures import Future, InvalidStateError, wait
from importlib import metadata
from pathlib import Path
from typing import IO, Any

from .contracts import RunSpec
from .run_events import STRUCTURED_EVENT_PREFIX

#: Variable of the service; ``0`` gives every run an empty kernel folder of its own.
SWITCH = "NW_KEEP_KERNELS"
#: How many runs at once can have a kept folder.
SLOT_LIMIT = 8
#: Taichi's size cap for one folder. Taichi reads a 32-bit integer, so 4 GB would overflow.
CACHE_BYTES = 2_000_000_000
#: Slots of another Taichi build are deleted when no run has taken them for this long.
UNUSED_SECONDS = 30 * 24 * 3600
#: How long a run waits for its slot. The folder can be on a network file system that hangs.
TAKE_SECONDS = 5.0

_ENABLED = "TI_OFFLINE_CACHE"
_PATH = "TI_OFFLINE_CACHE_FILE_PATH"
_SIZE = "TI_OFFLINE_CACHE_MAX_SIZE_OF_FILES"
_PACKAGES = ("nw-engine", "taichi")
#: The names that backend_key makes. Cleaning leaves every other folder alone.
_BUILD_NAME = re.compile(rf"({'|'.join(_PACKAGES)})-.+-[0-9a-f]{{12}}")
_SLOT_NAMES = tuple(f"slot-{number}" for number in range(SLOT_LIMIT))
#: Windows keeps others from reading a locked byte, so the lock is far behind the text.
_LOCKED_BYTE = 1 << 30
_HELD = frozenset({errno.EAGAIN, errno.EWOULDBLOCK, errno.EACCES})


class _NotKept(Exception):
    """Why no folder can be used, in words for the log of the run."""


def kernel_root(environ: Mapping[str, str], platform: str = sys.platform) -> Path:
    """The folder of all kept kernels, by the convention of the platform."""
    home = Path(environ.get("HOME") or os.path.expanduser("~"))
    if platform == "darwin":
        caches = home / "Library" / "Caches"
    elif platform == "win32":
        caches = Path(environ.get("LOCALAPPDATA") or home / "AppData" / "Local")
    else:
        # A relative XDG_CACHE_HOME is invalid by its specification.
        given = Path(environ.get("XDG_CACHE_HOME", ""))
        caches = given if given.is_absolute() else home / ".cache"
    if not caches.is_absolute():
        raise _NotKept("the user has no home folder")
    return caches / "numerixweave" / "kernels"


def backend_key() -> str:
    """Name, version and build of the installed Taichi.

    The build is the hash that the installer recorded for Taichi's library. The commit is compiled
    into the library, so the hash tells commits apart, and also two builds of one commit.
    """
    found = []
    for name in _PACKAGES:
        try:
            files = metadata.files(name) or []
        except metadata.PackageNotFoundError:
            continue
        for file in files:
            library = file.name.startswith("taichi_python") and file.name.endswith(
                (".so", ".pyd", ".dylib")
            )
            if library and file.hash is not None:
                build = hashlib.sha256(file.hash.value.encode()).hexdigest()[:12]
                found.append(f"{name}-{metadata.version(name)}-{build}")
    if not found:
        raise _NotKept("the installed Taichi build cannot be identified")
    return "+".join(found)


def kernel_request(
    spec: RunSpec, environ: Mapping[str, str] | None = None
) -> dict[str, Any] | None:
    """What the guard of a run needs to know, as JSON data; ``None`` when switched off.

    A run does not inherit the environment of the service, so the user's own cache variables are
    part of the request.
    """
    environ = os.environ if environ is None else environ
    if environ.get(SWITCH, "").strip().lower() in {"0", "off", "false", "no"}:
        return None
    extra = spec.model_extra or {}
    request: dict[str, Any] = {
        "use": " ".join(
            str(extra.get(name) or "-") for name in ("app_id", "backend", "taichi_default_fp")
        ),
        "variables": {
            name: environ[name] for name in (_ENABLED, _PATH, _SIZE) if environ.get(name)
        },
        "folder": "",
        "problem": "",
    }
    try:
        request["folder"] = str(kernel_root(environ) / backend_key())
    except Exception as exception:
        request["problem"] = _reason(exception)
    return request


def take_slot(folder: Path, use: str) -> tuple[Path, IO[bytes]] | None:
    """Lock a free slot; ``None`` when there is none.

    The slot is the caller's until the returned file is closed or the process ends. The slot that
    was used last for the same ``use`` comes first, then the lowest number. A slot whose folder or
    lock file is a link is not used, because two slots could then be one folder.
    """
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    base = folder.resolve()
    label = use.encode()
    same_use: dict[int, float] = {}
    for number in range(SLOT_LIMIT):
        lock_file = folder / f"slot-{number}.lock"
        if _refused(lock_file):
            continue
        with contextlib.suppress(FileNotFoundError):
            if lock_file.read_bytes().split(b"\n", 1)[0] == label:
                same_use[number] = lock_file.stat().st_mtime
    for number in sorted(
        range(SLOT_LIMIT), key=lambda n: (n not in same_use, -same_use.get(n, 0.0), n)
    ):
        slot = folder / f"slot-{number}"
        if slot.resolve() != base / slot.name:
            continue  # a link leads elsewhere
        lock = _open_locked(folder / f"slot-{number}.lock")
        if lock is None:
            continue
        try:
            slot.mkdir(mode=0o700, exist_ok=True)
            if not os.access(slot, os.W_OK):
                raise _NotKept("the kernel folder cannot be written")
            # Writing also sets the time of the last use, which remove_unused reads.
            lock.write(label + b"\n")
            lock.flush()
        except BaseException:
            lock.close()
            raise
        return slot, lock
    return None


def _take_slot_in_time(folder: Path, use: str) -> tuple[Path, IO[bytes]] | None:
    """:func:`take_slot`, given up after ``TAKE_SECONDS``."""
    outcome: Future[tuple[Path, IO[bytes]] | None] = Future()

    def take() -> None:
        try:
            taken = take_slot(folder, use)
        except Exception as exception:
            with contextlib.suppress(InvalidStateError):
                outcome.set_exception(exception)
            return
        try:
            outcome.set_result(taken)
        except InvalidStateError:  # too late: the run goes on without this slot
            if taken is not None:
                taken[1].close()

    threading.Thread(target=take, daemon=True).start()
    wait([outcome], timeout=TAKE_SECONDS)
    # Cancelling succeeds only without an outcome, and then the thread can no longer set one.
    if outcome.cancel():
        raise _NotKept(f"the kernel folder did not answer within {TAKE_SECONDS:g} seconds")
    return outcome.result()


def remove_unused(root: Path, keep: str) -> None:
    """Delete the slots of other Taichi builds that no run has taken for a long time.

    The small lock files stay. Without them two runs could lock two files of the same name and
    share one slot.
    """
    base = root.resolve()
    for slot in root.glob("*/slot-*"):
        build = slot.parent.name
        if build == keep or not _BUILD_NAME.fullmatch(build) or slot.name not in _SLOT_NAMES:
            continue
        lock_file = slot.with_name(f"{slot.name}.lock")
        try:
            if slot.resolve() != base / build / slot.name or _refused(lock_file):
                continue  # a link leads elsewhere
            if not _unused(lock_file.stat()):
                continue
            lock = _open_locked(lock_file)
            if lock is None:
                continue
            with lock:
                # Another run may have come and gone since the first look.
                if _unused(os.fstat(lock.fileno())):
                    shutil.rmtree(slot, ignore_errors=True)
        except OSError:
            continue


def _unused(status: os.stat_result) -> bool:
    return time.time() - status.st_mtime > UNUSED_SECONDS


def _refused(lock_file: Path) -> bool:
    """Whether something else is in the place of a lock file: a link, or a FIFO that blocks."""
    try:
        return not stat.S_ISREG(os.lstat(lock_file).st_mode)
    except FileNotFoundError:
        return False


def _open_locked(path: Path) -> IO[bytes] | None:
    """Open and lock a file without waiting; ``None`` when it is refused or somebody holds it."""
    if _refused(path):
        return None
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags, 0o600)
    handle = os.fdopen(descriptor, "r+b")
    try:
        _lock(descriptor)
        os.lseek(descriptor, 0, os.SEEK_SET)
    except OSError as exception:
        handle.close()
        if exception.errno in _HELD:
            return None
        raise
    return handle


def _lock(descriptor: int) -> None:
    if os.name == "nt":  # pragma: no cover - Windows only
        import msvcrt

        os.lseek(descriptor, _LOCKED_BYTE, os.SEEK_SET)
        msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)


def _reason(exception: Exception) -> str:
    """The cause without a path: the log of a run can leave the machine."""
    if isinstance(exception, _NotKept):
        return str(exception)
    return getattr(exception, "strerror", None) or type(exception).__name__


class KeptKernels:
    """The kernel folder of one run, held by the process that creates this object."""

    def __init__(self, request: Mapping[str, Any] | None, environment: Mapping[str, str]) -> None:
        #: The environment for the program of the run.
        self.environment = dict(environment)
        #: One line for the log of the run; empty when the service has switched this off.
        self.note = ""
        self._folder: Path | None = None
        self._lock: IO[bytes] | None = None
        try:
            if request is not None:
                self._take(request)
        except Exception as exception:
            self.note = f"Compiled kernels are not kept for later runs: {_reason(exception)}."
        if sys.platform == "win32" and not self._has_folder():
            # Taichi's default on Windows is one folder for all processes, wherever HOME is.
            # HOME is relative to the folder of the run, in which this process works.
            home = self.environment.get("HOME", "")
            self.environment[_PATH] = os.path.abspath(
                os.path.join(home, ".cache", "taichi", "ticache")
            )

    def _has_folder(self) -> bool:
        """Whether the variables name a folder already or switch Taichi's cache off."""
        off = self.environment.get(_ENABLED, "").strip() == "0"
        return off or bool(self.environment.get(_PATH))

    def _take(self, request: Mapping[str, Any]) -> None:
        for name, value in request["variables"].items():
            self.environment.setdefault(name, value)
        if self._has_folder():
            self.note = "Compiled kernels: the TI_OFFLINE_CACHE variables of the service apply."
            return
        if request["problem"]:
            raise _NotKept(request["problem"])
        folder = Path(request["folder"])
        taken = _take_slot_in_time(folder, request["use"])
        if taken is None:
            raise _NotKept(f"none of the {SLOT_LIMIT} kernel folders is free")
        slot, self._lock = taken
        self._folder = folder
        self.environment[_PATH] = str(slot)
        self.environment.setdefault(_SIZE, str(CACHE_BYTES))
        self.note = (
            f"Compiled kernels are kept in numerixweave/kernels/{folder.name}/{slot.name} "
            "of the user's cache folder."
        )

    @property
    def pass_fds(self) -> tuple[int, ...]:
        """For the program on POSIX: it then holds the lock too, should its guard die first."""
        return () if self._lock is None else (self._lock.fileno(),)

    def announce(self) -> None:
        """Write the note to the output of the run, where the service reads its log."""
        if self.note:
            event = json.dumps({"kind": "log", "log": {"text": self.note}})
            with contextlib.suppress(OSError):
                print(STRUCTURED_EVENT_PREFIX + event, flush=True)

    def clean_up(self) -> None:
        """Delete old slots in the background; call it after the program has started."""
        if self._folder is None:
            return
        arguments = (self._folder.parent, self._folder.name)
        with contextlib.suppress(RuntimeError):  # the system gives no further thread
            threading.Thread(target=remove_unused, args=arguments, daemon=True).start()


__all__ = [
    "CACHE_BYTES",
    "SLOT_LIMIT",
    "SWITCH",
    "TAKE_SECONDS",
    "UNUSED_SECONDS",
    "KeptKernels",
    "backend_key",
    "kernel_request",
    "kernel_root",
    "remove_unused",
    "take_slot",
]
