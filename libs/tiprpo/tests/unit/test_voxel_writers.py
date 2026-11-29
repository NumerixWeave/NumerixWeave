"""tiprpo.post voxel output: ``VTIWriter``/``VTIAssembler`` (cell-centred ``.vti`` + ``.pvd``), ``NPZWriter``, manifests.

VTK is the optional ``nw-tiprpo[viz]`` extra; the VTK round trips skip without it.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from tiprpo.post.manifest import ManifestEntry, MeshManifest, VoxelManifest
from tiprpo.post.voxel.npz_writer import NPZWriter
from tiprpo.post.voxel.vti_assembler import VTIAssembler
from tiprpo.post.voxel.vti_writer import VTIWriter


def _read_image(path: Path):
    vtk = pytest.importorskip("vtk")
    reader = vtk.vtkXMLImageDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    return reader.GetOutput()


def test_vti_round_trip_is_cell_centred(tmp_path: Path) -> None:
    """``(nx, ny, nz)`` voxels become cell data on a ``(nx+1, ny+1, nz+1)``-node image."""
    pytest.importorskip("vtk")
    from vtk.util import numpy_support as vtk_np

    dims = (8, 6, 4)
    nx, ny, nz = dims
    rng = np.random.default_rng(42)
    fields = {"phi": rng.standard_normal(dims), "damage": rng.standard_normal(dims)}

    written = VTIWriter.write(
        tmp_path / "round_trip.vti",
        origin=(0.0, 0.0, 0.0),
        spacing=(1.0, 1.0, 1.0),
        dims=dims,
        fields=fields,
    )
    image = _read_image(written)

    assert image.GetDimensions() == (nx + 1, ny + 1, nz + 1)
    assert image.GetPointData().GetNumberOfArrays() == 0
    assert image.GetCellData().GetNumberOfArrays() == len(fields)
    for name, field in fields.items():
        flat = vtk_np.vtk_to_numpy(image.GetCellData().GetArray(name))
        assert flat.shape == (nx * ny * nz,)
        np.testing.assert_array_equal(flat.reshape(dims, order="F"), field)


@pytest.mark.parametrize("bad_shape", [(6, 6, 6), (9, 8, 8)], ids=["smaller", "node-shaped"])
def test_vti_writer_rejects_fields_not_shaped_like_the_voxels(tmp_path: Path, bad_shape) -> None:
    pytest.importorskip("vtk")
    with pytest.raises(ValueError, match="leading shape"):
        VTIWriter.write(
            tmp_path / "bad.vti",
            origin=(0.0, 0.0, 0.0),
            spacing=(1.0, 1.0, 1.0),
            dims=(8, 8, 8),
            fields={"phi": np.zeros(bad_shape)},
        )


def test_vti_assembler_writes_every_step_and_indexes_them_in_order(tmp_path: Path) -> None:
    pytest.importorskip("vtk")

    dims = (4, 4, 4)
    chunk_dir = tmp_path / "dump"
    chunk_dir.mkdir()
    entries: list[ManifestEntry] = []
    for step in range(3):
        step_dir = chunk_dir / f"step_{step:06d}"
        step_dir.mkdir()
        field = np.full(dims, float(step), dtype=np.float64)
        field.tofile(step_dir / "phi.bin")
        (step_dir / "meta.json").write_text(
            json.dumps({"fields": {"phi": {"shape": list(field.shape), "dtype": str(field.dtype)}}})
        )
        entries.append(
            ManifestEntry(
                step=step, time=0.1 * step, file=Path(f"step_{step:06d}.vti"), format="vti"
            )
        )

    out_dir = tmp_path / "vti_out"
    pvd_path = VTIAssembler(
        manifest=VoxelManifest(entries=entries),
        chunk_dir=chunk_dir,
        out_dir=out_dir,
        origin=(0.0, 0.0, 0.0),
        spacing=(1.0, 1.0, 1.0),
        dims=dims,
    ).assemble(pvd_name="series.pvd")

    expected_files = [Path(e.file).name for e in entries]
    assert all((out_dir / name).exists() for name in expected_files)
    listed = [ds.attrib["file"] for ds in ET.parse(pvd_path).findall(".//DataSet")]
    assert listed == expected_files


def test_voxel_manifest_carries_only_step_to_file_indexing() -> None:
    assert set(VoxelManifest.model_fields) == {"entries", "kind"}
    assert VoxelManifest().kind == "voxel"
    assert MeshManifest().kind == "mesh"

    dumped = VoxelManifest(
        entries=[ManifestEntry(step=0, time=0.0, file=Path("step_000000.vti"), format="vti")]
    ).model_dump()
    assert set(dumped["entries"][0]) <= set(ManifestEntry.model_fields)
    assert dumped["entries"][0]["step"] == 0


def test_npz_writer_writes_exactly_the_requested_fields(tmp_path: Path) -> None:
    fields = {
        "strain": np.zeros((4, 4, 4, 3, 3), dtype=np.float64),
        "stress": np.ones((4, 4, 4, 3, 3), dtype=np.float64),
        "damage": np.full((4, 4, 4), 0.5, dtype=np.float64),
    }
    written = NPZWriter.write(tmp_path / "fields.npz", fields)

    with np.load(written) as archive:
        assert set(archive.files) == set(fields)
        for name, expected in fields.items():
            np.testing.assert_array_equal(archive[name], expected)
