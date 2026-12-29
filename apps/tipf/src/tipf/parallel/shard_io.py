"""Bounded-memory file primitives of the sharded output: NPY members in ZIP64, VTI pieces.

Taichi-free, so the offline compatibility export (:mod:`tipf.parallel.export`) runs without
a device. Nothing here holds a whole array: data arrive and leave as chunks.

The NPY members and the atomic files are those of :mod:`tidist.files`, which the sharded
checkpoints (:mod:`tidist.checkpoint`) use too; they are re-exported here.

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
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from xml.sax.saxutils import quoteattr

import numpy as np

from tidist.files import (
    PARTIAL_SUFFIX,
    AtomicFileGroup,
    CountingWriter,
    NpyHeader,
    atomic_file,
    atomic_file_group,
    atomic_write_text,
    is_partial,
    npy_member_header,
    npz_members,
    partial_path,
    read_npy_member,
    write_npy_array,
    write_npy_member,
)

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
            counter = CountingWriter(handle)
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
