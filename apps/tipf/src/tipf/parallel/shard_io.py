"""Bounded-memory file primitives of the sharded output: NPY members in ZIP64, VTI pieces.

Taichi-free, so the offline compatibility export (:mod:`tipf.parallel.export`) runs without
a device. Nothing here holds a whole array: data arrive and leave as chunks.

NPY members in a ZIP archive (``.npz``)
    :func:`write_npy_member` opens one ``<key>.npy`` member with ``force_zip64=True`` (the
    size is not known to :mod:`zipfile` in advance and may exceed 4 GiB), writes the NPY
    header for the declared shape and dtype, and takes the C-order bytes in pieces. It
    checks that exactly ``prod(shape) * itemsize`` bytes arrived. :func:`read_npy_member`
    reads the header back and yields the data in pieces of at most ``chunk_bytes``.
    ``numpy.load`` reads the archives these functions write.

VTI pieces
    A piece is a VTK XML ``ImageData`` file holding the cell data of one rank's owned x
    range of the global grid. Its ``Extent`` is in global node indices: N cells along an
    axis span N + 1 nodes, so a rank owning cells ``[a, b)`` along x has the x extent
    ``a b``. A 2-D grid is the single z layer ``0 1``. The data follow the conventions of
    :class:`tiprpo.post.voxel.vti_writer.VTIWriter`: cell data, i-fastest (Fortran) cell
    order, the component axes flattened in C order and interleaved per cell. Arrays are
    stored raw in the appended section with UInt64 byte-count headers, so they can be
    streamed without a full copy in memory. A ``.pvti`` index lists the pieces with the
    global ``WholeExtent``; ``VTIWriter.write_pvd`` style ``.pvd`` files list the indexes
    over time.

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
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any
from xml.sax.saxutils import quoteattr

import numpy as np

PARTIAL_SUFFIX = ".partial"

#: VTK XML type names of the NumPy dtypes the writers accept.
VTK_TYPES: dict[str, str] = {
    "float64": "Float64",
    "float32": "Float32",
    "int64": "Int64",
    "int32": "Int32",
    "int16": "Int16",
    "int8": "Int8",
    "uint64": "UInt64",
    "uint32": "UInt32",
    "uint16": "UInt16",
    "uint8": "UInt8",
}


def partial_path(path: Path) -> Path:
    """The temporary a writer of ``path`` fills before renaming it into place."""
    path = Path(path)
    return path.with_name(f".{path.name}{PARTIAL_SUFFIX}")


def is_partial(path: Path) -> bool:
    """Whether ``path`` is a temporary named by :func:`partial_path`."""
    name = Path(path).name
    return name.startswith(".") and name.endswith(PARTIAL_SUFFIX)


@contextmanager
def atomic_file(path: Path, mode: str = "wb") -> Iterator[IO[Any]]:
    """Open the temporary of ``path``; on success move it to ``path``, on failure delete it."""
    path = Path(path)
    temporary = partial_path(path)
    try:
        with open(temporary, mode) as handle:
            yield handle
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


def atomic_write_text(path: Path, text: str) -> Path:
    """Write ``text`` to ``path`` through its temporary (see :func:`atomic_file`)."""
    with atomic_file(path, "w") as handle:
        handle.write(text)
    return Path(path)


# ── NPY members ──────────────────────────────────────────────────────────────


class _CountingWriter:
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
        counter = _CountingWriter(member)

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


# ── VTI pieces ───────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class VtiArray:
    """One cell-data array of a VTI piece: name, dtype, components and its data source.

    ``chunks`` yields the array's raw bytes in VTK order (i-fastest cells, components
    interleaved per cell); together they must be exactly ``cells * components`` elements.
    """

    name: str
    dtype: np.dtype
    components: int
    chunks: Callable[[], Iterable[np.ndarray]]


def vtk_type(dtype: Any) -> str:
    """The VTK XML type name of ``dtype``.

    Raises:
        TypeError: ``dtype`` has no VTK type here.
    """
    name = np.dtype(dtype).name
    if name not in VTK_TYPES:
        raise TypeError(f"no VTK type for dtype {name}.")
    return VTK_TYPES[name]


def extent_text(extent: Iterable[int]) -> str:
    return " ".join(str(int(v)) for v in extent)


def _floats(values: Iterable[float]) -> str:
    return " ".join(repr(float(v)) for v in values)


def write_vti_piece(
    path: Path,
    *,
    extent: tuple[int, int, int, int, int, int],
    origin: tuple[float, float, float],
    spacing: tuple[float, float, float],
    arrays: list[VtiArray],
) -> Path:
    """Write one VTI piece with raw appended cell data, through its temporary.

    ``extent`` is ``(x0, x1, y0, y1, z0, z1)`` in global node indices.

    Raises:
        ValueError: an array delivers a byte count that does not match the extent.
    """
    cells = (extent[1] - extent[0]) * (extent[3] - extent[2]) * (extent[5] - extent[4])
    sizes = [cells * a.components * np.dtype(a.dtype).itemsize for a in arrays]
    lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="ImageData" version="1.0" byte_order="LittleEndian" header_type="UInt64">',
        f'  <ImageData WholeExtent="{extent_text(extent)}" Origin="{_floats(origin)}" '
        f'Spacing="{_floats(spacing)}">',
        f'    <Piece Extent="{extent_text(extent)}">',
        "      <PointData>",
        "      </PointData>",
        "      <CellData>",
    ]
    offset = 0
    for array, size in zip(arrays, sizes, strict=True):
        lines.append(
            f'        <DataArray type="{vtk_type(array.dtype)}" Name={quoteattr(array.name)} '
            f'NumberOfComponents="{int(array.components)}" format="appended" '
            f'offset="{offset}"/>'
        )
        offset += 8 + size
    lines += [
        "      </CellData>",
        "    </Piece>",
        "  </ImageData>",
        '  <AppendedData encoding="raw">',
    ]
    with atomic_file(path) as handle:
        handle.write(("\n".join(lines) + "\n   _").encode("ascii"))
        for array, size in zip(arrays, sizes, strict=True):
            handle.write(np.uint64(size).astype("<u8").tobytes())
            counter = _CountingWriter(handle)
            dtype = np.dtype(array.dtype).newbyteorder("<")
            for chunk in array.chunks():
                counter.write(np.ascontiguousarray(chunk, dtype=dtype))
            if counter.count != size:
                raise ValueError(
                    f"VTI array {array.name!r}: wrote {counter.count} bytes, expected {size}."
                )
        handle.write(b"\n  </AppendedData>\n</VTKFile>\n")
    return Path(path)


def write_pvti(
    path: Path,
    *,
    whole_extent: tuple[int, int, int, int, int, int],
    origin: tuple[float, float, float],
    spacing: tuple[float, float, float],
    arrays: list[tuple[str, Any, int]],
    pieces: list[tuple[tuple[int, int, int, int, int, int], str]],
) -> Path:
    """Write a ``.pvti`` index: ``arrays`` are ``(name, dtype, components)``, ``pieces``
    ``(extent, source)`` with ``source`` relative to ``path``'s directory."""
    lines = [
        '<?xml version="1.0"?>',
        '<VTKFile type="PImageData" version="1.0" byte_order="LittleEndian" header_type="UInt64">',
        f'  <PImageData WholeExtent="{extent_text(whole_extent)}" GhostLevel="0" '
        f'Origin="{_floats(origin)}" Spacing="{_floats(spacing)}">',
        "    <PPointData>",
        "    </PPointData>",
        "    <PCellData>",
    ]
    for name, dtype, components in arrays:
        lines.append(
            f'      <PDataArray type="{vtk_type(dtype)}" Name={quoteattr(name)} '
            f'NumberOfComponents="{int(components)}"/>'
        )
    lines.append("    </PCellData>")
    for extent, source in pieces:
        lines.append(f'    <Piece Extent="{extent_text(extent)}" Source={quoteattr(source)}/>')
    lines += ["  </PImageData>", "</VTKFile>", ""]
    return atomic_write_text(path, "\n".join(lines))


def write_pvd(path: Path, entries: list[tuple[float, str]]) -> Path:
    """Write a ``.pvd`` time series of ``(time, file)``, files relative to ``path``'s directory.

    Same layout as :meth:`tiprpo.post.voxel.vti_writer.VTIWriter.write_pvd`, written through
    the temporary.
    """
    lines = ['<?xml version="1.0"?>', '<VTKFile type="Collection" version="0.1">', "  <Collection>"]
    for t, name in entries:
        lines.append(
            f'    <DataSet timestep="{float(t)}" group="" part="0" file={quoteattr(name)}/>'
        )
    lines += ["  </Collection>", "</VTKFile>", ""]
    return atomic_write_text(path, "\n".join(lines))


__all__ = [
    "PARTIAL_SUFFIX",
    "VTK_TYPES",
    "AtomicFileGroup",
    "NpyHeader",
    "VtiArray",
    "atomic_file",
    "atomic_file_group",
    "atomic_write_text",
    "extent_text",
    "is_partial",
    "npy_member_header",
    "npz_members",
    "partial_path",
    "read_npy_member",
    "vtk_type",
    "write_npy_array",
    "write_npy_member",
    "write_pvd",
    "write_pvti",
    "write_vti_piece",
]
