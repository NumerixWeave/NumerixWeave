"""Hash files and write them whole."""

from __future__ import annotations

import contextlib
import hashlib
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

from ..input_files import folder_files


def file_sha256(path: Path) -> str:
    """The hash of a file, or of a folder with the names and the content of all its files.

    A linked folder inside it counts with its files, as if they stood there.
    """
    if not path.is_dir():
        with path.open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()
    digest = hashlib.sha256()
    for name, place, _ in folder_files(path):
        digest.update(f"{name}\0{file_sha256(place)}\n".encode())
    return digest.hexdigest()


def write_whole(path: Path, content: bytes) -> None:
    """Write ``path`` so that a reader sees the old file or the new one, never a part."""
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(content)
        # mkstemp makes the file private; keep the mode that the file had, or the usual one.
        mode = path.stat().st_mode & 0o777 if path.exists() else 0o666 & ~_umask()
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)
        raise


@contextlib.contextmanager
def changing(path: Path) -> Iterator[None]:
    """Let one process at a time read ``path``, decide, and write it.

    The lock is a file in the user's temporary folder, so nothing appears beside the case. The
    system releases it when the process ends, however it ends.
    """
    name = hashlib.sha256(os.fsencode(path.resolve())).hexdigest()[:32]
    folder = Path(tempfile.gettempdir()) / f"numerixweave-locks-{_user()}"
    folder.mkdir(mode=0o700, exist_ok=True)
    with (folder / name).open("a+b") as handle:
        _lock(handle.fileno())
        yield  # closing the file releases the lock


def _user() -> str:
    # Windows has no user number, and gives every user a temporary folder of their own.
    return str(os.getuid()) if hasattr(os, "getuid") else "user"


def _lock(descriptor: int) -> None:
    if os.name == "nt":  # pragma: no cover - Windows only
        import msvcrt

        os.lseek(descriptor, 0, os.SEEK_SET)
        msvcrt.locking(descriptor, msvcrt.LK_LOCK, 1)
    else:
        import fcntl

        fcntl.flock(descriptor, fcntl.LOCK_EX)


def _umask() -> int:
    current = os.umask(0)
    os.umask(current)
    return current


__all__ = ["changing", "file_sha256", "write_whole"]
