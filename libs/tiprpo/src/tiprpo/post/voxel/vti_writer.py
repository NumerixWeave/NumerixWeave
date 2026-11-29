"""VTK ImageData (``.vti``) writer for dense voxel fields, via the ``vtk`` bindings."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import vtk
from vtk.util import numpy_support as vtk_np


class VTIWriter:
    """Write dense voxel fields to ``.vti`` (VTK ImageData) files.

    Fields are **cell data**: ``dims`` voxels on a ``dims + 1`` node lattice,
    one value per voxel (same layout as tifft's ``IOPost/output.py``). Arrays
    are ``dims`` or ``dims + (n_components,)`` and are flattened in Fortran
    order (VTK is i-fastest).
    """

    @staticmethod
    def write(
        path: str | Path,
        origin: tuple[float, float, float],
        spacing: tuple[float, float, float],
        dims: tuple[int, int, int],
        fields: dict[str, np.ndarray],
    ) -> Path:
        """Write one voxel snapshot to ``path`` (``.vti`` suffix enforced).

        Raises:
            ValueError: If a field's leading shape is not ``dims``.
        """
        path = Path(path)
        if path.suffix.lower() != ".vti":
            path = path.with_suffix(".vti")

        nx, ny, nz = (int(dims[0]), int(dims[1]), int(dims[2]))

        image = vtk.vtkImageData()
        image.SetOrigin(float(origin[0]), float(origin[1]), float(origin[2]))
        image.SetSpacing(float(spacing[0]), float(spacing[1]), float(spacing[2]))
        # Cell-centred: nx*ny*nz cells need (nx+1)(ny+1)(nz+1) nodes.
        image.SetDimensions(nx + 1, ny + 1, nz + 1)

        cell_data = image.GetCellData()
        for name, arr in fields.items():
            arr = np.asarray(arr)
            if arr.shape[:3] != (nx, ny, nz):
                raise ValueError(
                    f"Field '{name}' has leading shape {arr.shape[:3]}, expected {(nx, ny, nz)}"
                )
            n_components = int(np.prod(arr.shape[3:])) if arr.ndim > 3 else 1
            # VTK expects (n_cells, n_components), cells in Fortran order.
            if n_components == 1:
                flat = np.ascontiguousarray(arr.reshape(nx, ny, nz)).flatten(order="F")
                vtk_arr = vtk_np.numpy_to_vtk(flat, deep=True)
            else:
                spatial = arr.reshape(nx, ny, nz, n_components)
                cols = [spatial[..., c].flatten(order="F") for c in range(n_components)]
                stacked = np.ascontiguousarray(np.stack(cols, axis=1))
                vtk_arr = vtk_np.numpy_to_vtk(stacked, deep=True)
            vtk_arr.SetName(name)
            cell_data.AddArray(vtk_arr)

        writer = vtk.vtkXMLImageDataWriter()
        writer.SetFileName(str(path))
        writer.SetInputData(image)
        writer.SetDataModeToBinary()
        writer.Write()

        return path

    @staticmethod
    def write_pvd(
        path: str | Path,
        entries: list[tuple[float, str]],
    ) -> Path:
        """Write a ``.pvd`` index of ``(time, vti_name)``; names are relative to ``path``'s dir."""
        path = Path(path)
        with open(path, "w") as f:
            f.write('<?xml version="1.0"?>\n')
            f.write('<VTKFile type="Collection" version="0.1">\n')
            f.write("  <Collection>\n")
            for t, fn in entries:
                f.write(f'    <DataSet timestep="{float(t)}" group="" part="0" file="{fn}"/>\n')
            f.write("  </Collection>\n")
            f.write("</VTKFile>\n")
        return path


__all__ = ["VTIWriter"]
