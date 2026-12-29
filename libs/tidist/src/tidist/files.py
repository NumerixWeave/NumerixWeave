"""Bounded-memory file primitives of rank-sharded data: NPY members in ZIP64, atomic files.

Taichi-free. Nothing here holds a whole array: data arrive and leave as chunks.

NPY members in a ZIP archive (``.npz``)
    :func:`write_npy_member` opens one ``<key>.npy`` member with ``force_zip64=True`` (the
    size is not known to :mod:`zipfile` in advance and may exceed 4 GiB), writes the NPY
    header for the declared shape and dtype, and takes the C-order bytes in pieces. It
    checks that exactly ``prod(shape) * itemsize`` bytes arrived. :func:`read_npy_member`
    reads the header back and yields the data in pieces of at most ``chunk_bytes``.
    ``numpy.load`` reads the archives these functions write.

Atomic files
    :func:`partial_path` names the temporary a writer fills before ``os.replace`` moves it
    to its final name, so a reader never sees a half-written file under a final name. The
    temporary is the final name with a leading dot and a ``.partial`` suffix.
    :func:`atomic_file_group` does the same for several files that must appear together.
"""

from __future__ import annotations

import math
import os
import zipfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

import numpy as np

PARTIAL_SUFFIX = ".partial"


def partial_path(path: Path) -> Path:
    """The temporary a writer of ``path`` fills before renaming it into place."""
    path = Path(path)
    return path.with_name(f".{path.name}{PARTIAL_SUFFIX}")


def is_partial(path: Path) -> bool:
    """Whether ``path`` is a temporary named by :func:`partial_path`."""
    name = Path(path).name
    return name.startswith(".") and name.endswith(PARTIAL_SUFFIX)


@contextmanager
def atomic_file(path: Path, mode: str = "wb", *, sync: bool = False) -> Iterator[IO[Any]]:
    """Open the temporary of ``path``; on success move it to ``path``, on failure delete it.

    ``sync`` flushes the data to the storage device before the move, so that a machine that
    stops afterwards cannot leave an empty or short file under the final name.
    """
    path = Path(path)
    temporary = partial_path(path)
    try:
        with open(temporary, mode) as handle:
            yield handle
            if sync:
                handle.flush()
                os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


class AtomicFileGroup:
    """Files written through temporaries that :func:`atomic_file_group` moves into place together."""

    def __init__(self) -> None:
        self.pending: list[tuple[Path, Path]] = []

    @contextmanager
    def open(self, path: Path, mode: str = "wb") -> Iterator[IO[Any]]:
        """Open the temporary of ``path``; it is moved into place when the group commits."""
        path = Path(path)
        temporary = partial_path(path)
        self.pending.append((path, temporary))
        with open(temporary, mode) as handle:
            yield handle


@contextmanager
def atomic_file_group() -> Iterator[AtomicFileGroup]:
    """Write several files so that either all of them appear under their final names or none.

    Files opened through the yielded :class:`AtomicFileGroup` are filled as temporaries and
    renamed only after the ``with`` body completes. On any failure, while writing or while
    renaming, every temporary and every file the group already renamed are removed.
    """
    group = AtomicFileGroup()
    moved: list[Path] = []
    try:
        yield group
        for path, temporary in group.pending:
            os.replace(temporary, path)
            moved.append(path)
    except BaseException:
        for path in moved:
            path.unlink(missing_ok=True)
        for _, temporary in group.pending:
            temporary.unlink(missing_ok=True)
        raise


def atomic_write_text(path: Path, text: str, *, sync: bool = False) -> Path:
    """Write ``text`` to ``path`` through its temporary (see :func:`atomic_file`)."""
    with atomic_file(path, "w", sync=sync) as handle:
        handle.write(text)
    return Path(path)


# ── NPY members ──────────────────────────────────────────────────────────────


class CountingWriter:
    """Forwards writes to a binary stream and counts the bytes."""

    def __init__(self, stream: IO[bytes]) -> None:
        self._stream = stream
        self.count = 0

    def write(self, data: Any) -> int:
        view = memoryview(data).cast("B")
        self._stream.write(view)
        self.count += view.nbytes
        return view.nbytes


def _npy_header(shape: tuple[int, ...], dtype: np.dtype) -> dict[str, Any]:
    return {
        "descr": np.lib.format.dtype_to_descr(np.dtype(dtype)),
        "fortran_order": False,
        "shape": tuple(int(n) for n in shape),
    }


@contextmanager
def write_npy_member(
    archive: zipfile.ZipFile, key: str, shape: tuple[int, ...], dtype: Any
) -> Iterator[Callable[[np.ndarray], None]]:
    """Stream the C-order data of array ``key`` into ``archive`` as ``<key>.npy``.

    Yields ``write(chunk)``; the chunks, in C order of the whole array, must add up to
    exactly ``shape`` elements of ``dtype``. A chunk is converted to ``dtype`` if needed
    and written without a copy when it is contiguous already.

    Raises:
        ValueError: the written byte count does not match ``shape`` and ``dtype``.
    """
    dtype = np.dtype(dtype)
    expected = math.prod(shape) * dtype.itemsize
    with archive.open(f"{key}.npy", "w", force_zip64=True) as member:
        header = _npy_header(shape, dtype)
        try:
            np.lib.format.write_array_header_1_0(member, header)
        except ValueError:  # header too long for format 1.0
            np.lib.format.write_array_header_2_0(member, header)
        counter = CountingWriter(member)

        def write(chunk: np.ndarray) -> None:
            counter.write(np.ascontiguousarray(chunk, dtype=dtype))

        yield write
        if counter.count != expected:
            raise ValueError(
                f"member {key!r}: wrote {counter.count} bytes, expected {expected} for shape "
                f"{tuple(shape)} of {dtype}."
            )


def write_npy_array(archive: zipfile.ZipFile, key: str, value: Any) -> None:
    """Write a small array (metadata, a scalar) as member ``<key>.npy``."""
    array = np.asarray(value)
    with write_npy_member(archive, key, array.shape, array.dtype) as write:
        write(array)


@dataclass(frozen=True)
class NpyHeader:
    """Shape and dtype of an NPY member, C order."""

    shape: tuple[int, ...]
    dtype: np.dtype

    @property
    def nbytes(self) -> int:
        return math.prod(self.shape) * self.dtype.itemsize


def _read_header(stream: IO[bytes]) -> NpyHeader:
    version = np.lib.format.read_magic(stream)
    if version == (1, 0):
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
    else:
        shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream)
    if fortran:
        raise ValueError("Fortran-ordered NPY members are not supported by the shard reader.")
    if dtype.hasobject:
        raise ValueError("object arrays are not allowed in output shards.")
    return NpyHeader(tuple(int(n) for n in shape), np.dtype(dtype))


def npy_member_header(archive: zipfile.ZipFile, key: str) -> NpyHeader:
    """The header of member ``<key>.npy`` of ``archive``."""
    with archive.open(f"{key}.npy") as stream:
        return _read_header(stream)


def read_npy_member(
    archive: zipfile.ZipFile, key: str, chunk_bytes: int
) -> Iterator[tuple[NpyHeader, bytes]]:
    """Yield ``(header, data)`` pieces of member ``<key>.npy``, each at most ``chunk_bytes``.

    The pieces are whole elements and concatenate to the member's C-order data.

    Raises:
        ValueError: the member ends before its declared size.
    """
    with archive.open(f"{key}.npy") as stream:
        header = _read_header(stream)
        item = header.dtype.itemsize
        step = max(item, (int(chunk_bytes) // item) * item)
        remaining = header.nbytes
        while remaining > 0:
            data = stream.read(min(step, remaining))
            if not data:
                raise ValueError(f"member {key!r} ends {remaining} bytes early.")
            remaining -= len(data)
            yield header, data
        if header.nbytes == 0:
            yield header, b""


def npz_members(archive: zipfile.ZipFile) -> list[str]:
    """The array keys of an ``.npz`` archive, in archive order."""
    return [name[: -len(".npy")] for name in archive.namelist() if name.endswith(".npy")]


__all__ = [
    "PARTIAL_SUFFIX",
    "AtomicFileGroup",
    "CountingWriter",
    "NpyHeader",
    "atomic_file",
    "atomic_file_group",
    "atomic_write_text",
    "is_partial",
    "npy_member_header",
    "npz_members",
    "partial_path",
    "read_npy_member",
    "write_npy_array",
    "write_npy_member",
]
