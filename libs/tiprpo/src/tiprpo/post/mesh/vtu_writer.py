"""VTK UnstructuredGrid (``.vtu``) and ``.pvd`` writers for FEM meshes."""

from __future__ import annotations

import struct
from collections.abc import Iterable
from pathlib import Path

import numpy as np


def _vtk_type(array: np.ndarray) -> bytes:
    """VTK's name of the array's number type (``Float32``, ``Int32``, ``UInt8``, ...)."""
    kinds = {"f": "Float", "i": "Int", "u": "UInt"}
    if array.dtype.kind not in kinds:
        raise TypeError(f"a VTU file cannot hold values of type {array.dtype}")
    return f"{kinds[array.dtype.kind]}{8 * array.dtype.itemsize}".encode()


class VTUWriter:
    """Stateless ``.vtu`` / ``.pvd`` writer (static methods)."""

    @staticmethod
    def write_vtu(
        filename: str | Path,
        points: np.ndarray,
        conn: np.ndarray,
        types: np.ndarray,
        point_arrays: dict[str, np.ndarray],
        cell_arrays: dict[str, np.ndarray],
    ) -> None:
        """Write one ``.vtu`` with raw appended binary data (Float32 points/fields).

        ``points`` is ``(Np, 3)``, ``conn`` ``(Ne, nv)``, ``types`` the ``(Ne,)`` VTK cell codes.
        """
        filename = Path(filename)

        def add_chunk(
            chunks: list[bytes],
            offsets: dict[str, int],
            name: str,
            arr: np.ndarray,
        ) -> None:
            arr = np.ascontiguousarray(arr)
            raw = arr.tobytes(order="C")
            n = len(raw)
            prefix = struct.pack("<I", n)
            offsets[name] = sum(len(c) for c in chunks)
            chunks.append(prefix + raw)

        chunks: list[bytes] = []
        offsets: dict[str, int] = {}
        add_chunk(chunks, offsets, "Points", points.astype(np.float32))
        add_chunk(chunks, offsets, "Connectivity", conn.astype(np.int32).ravel())
        nv = np.int32(conn.shape[1])
        offs = np.cumsum(np.full(conn.shape[0], nv, dtype=np.int32), dtype=np.int32)
        add_chunk(chunks, offsets, "Offsets", offs)
        add_chunk(chunks, offsets, "Types", types.astype(np.uint8))

        for k, a in point_arrays.items():
            add_chunk(chunks, offsets, f"PD::{k}", a.reshape(-1))
        for k, a in cell_arrays.items():
            add_chunk(chunks, offsets, f"CD::{k}", a.reshape(-1))

        appended = b"".join(chunks)

        with open(filename, "wb") as f:
            f.write(b'<?xml version="1.0"?>\n')
            f.write(b'<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian">\n')
            f.write(b"  <UnstructuredGrid>\n")
            f.write(
                b'    <Piece NumberOfPoints="%d" NumberOfCells="%d">\n'
                % (points.shape[0], conn.shape[0])
            )

            f.write(b"      <Points>\n")
            f.write(
                b'        <DataArray type="Float32" NumberOfComponents="3"'
                b' format="appended" offset="%d"/>\n' % offsets["Points"]
            )
            f.write(b"      </Points>\n")

            f.write(b"      <Cells>\n")
            f.write(
                b'        <DataArray type="Int32" Name="connectivity"'
                b' format="appended" offset="%d"/>\n' % offsets["Connectivity"]
            )
            f.write(
                b'        <DataArray type="Int32" Name="offsets"'
                b' format="appended" offset="%d"/>\n' % offsets["Offsets"]
            )
            f.write(
                b'        <DataArray type="UInt8" Name="types"'
                b' format="appended" offset="%d"/>\n' % offsets["Types"]
            )
            f.write(b"      </Cells>\n")

            if point_arrays:
                f.write(b"      <PointData>\n")
                for k, a in point_arrays.items():
                    comps = a.shape[1] if a.ndim == 2 else 1
                    f.write(
                        b'        <DataArray type="%s" Name="%s"'
                        b' NumberOfComponents="%d" format="appended" offset="%d"/>\n'
                        % (_vtk_type(a), k.encode(), comps, offsets[f"PD::{k}"])
                    )
                f.write(b"      </PointData>\n")

            if cell_arrays:
                f.write(b"      <CellData>\n")
                for k, a in cell_arrays.items():
                    comps = a.shape[1] if a.ndim == 2 else 1
                    f.write(
                        b'        <DataArray type="%s" Name="%s"'
                        b' NumberOfComponents="%d" format="appended" offset="%d"/>\n'
                        % (_vtk_type(a), k.encode(), comps, offsets[f"CD::{k}"])
                    )
                f.write(b"      </CellData>\n")

            f.write(b"    </Piece>\n")
            f.write(b"  </UnstructuredGrid>\n")
            f.write(b'  <AppendedData encoding="raw">\n_')
            f.write(appended)
            f.write(b"\n  </AppendedData>\n")
            f.write(b"</VTKFile>\n")

    @staticmethod
    def write_pvd(path: str | Path, entries: Iterable[tuple[float, str]]) -> None:
        """Write a ``.pvd`` index from ``(time, vtu_filename)`` pairs."""
        with open(path, "w") as f:
            f.write(
                '<?xml version="1.0"?>\n<VTKFile type="Collection" version="0.1">\n  <Collection>\n'
            )
            for t, fn in entries:
                f.write(f'    <DataSet timestep="{t}" group="" part="0" file="{fn}"/>\n')
            f.write("  </Collection>\n</VTKFile>\n")

    write = write_vtu
