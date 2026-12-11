"""Streaming NPY-in-ZIP members, VTI pieces with a .pvti index, and the shard exporter.

Taichi-free: the shards are built here from NumPy blocks with the same writers the ranks
use, so the exporter and the VTI layout are checked on hand-made global arrays (3-D, f32,
several components, uneven slabs) without running a simulation.
"""

from __future__ import annotations

import json
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pytest

from tipf.parallel import export
from tipf.parallel.shard_io import (
    VtiArray,
    atomic_file,
    atomic_file_group,
    is_partial,
    partial_path,
    read_npy_member,
    write_npy_array,
    write_npy_member,
    write_pvti,
    write_vti_piece,
)
from tipf.Sim_managers.handoff import HandoffState, dump_all_handoffs, phase_labels

RANGES = [[0, 3], [3, 5], [5, 7]]  # uneven x slabs of a 7-plane grid


def _write_shard(path: Path, arrays: dict[str, np.ndarray], chunk_planes: int = 1) -> None:
    with (
        atomic_file(path) as handle,
        zipfile.ZipFile(handle, "w", zipfile.ZIP_STORED, allowZip64=True) as archive,
    ):
        for key, value in arrays.items():
            if value.ndim == 0:
                write_npy_array(archive, key, value)
                continue
            with write_npy_member(archive, key, value.shape, value.dtype) as write:
                for first in range(0, value.shape[0], chunk_planes):
                    write(value[first : first + chunk_planes])


def test_streamed_members_load_with_numpy(tmp_path) -> None:
    values = np.arange(7 * 4 * 3, dtype=np.float32).reshape(7, 4, 3)
    path = tmp_path / "a.npz"
    _write_shard(path, {"phis": values, "step": np.int64(5), "t": np.float64(0.25)}, 2)
    with np.load(path) as archive:
        np.testing.assert_array_equal(archive["phis"], values)
        assert archive["step"].shape == () and archive["step"].dtype == np.int64
        assert float(archive["t"]) == 0.25
    with zipfile.ZipFile(path) as archive:
        pieces = [data for _, data in read_npy_member(archive, "phis", 10)]
    assert all(0 < len(p) <= 10 and len(p) % 4 == 0 for p in pieces)
    assert np.frombuffer(b"".join(pieces), dtype=np.float32).tolist() == values.ravel().tolist()


def test_short_member_raises_and_leaves_no_file(tmp_path) -> None:
    path = tmp_path / "short.npz"
    with (
        pytest.raises(ValueError, match="expected 96"),
        atomic_file(path) as handle,
        zipfile.ZipFile(handle, "w", allowZip64=True) as archive,
        write_npy_member(archive, "x", (3, 4), np.float64) as write,
    ):
        write(np.zeros(4))
    assert list(tmp_path.iterdir()) == []


def test_partial_names() -> None:
    temp = partial_path(Path("d/shards/x_rank0001.npz"))
    assert temp == Path("d/shards/.x_rank0001.npz.partial")
    assert is_partial(temp) and not is_partial(Path("d/x.npz"))


def _vtk_cells(path: Path) -> tuple[tuple[int, ...], dict[str, np.ndarray]]:
    vtk = pytest.importorskip("vtk")
    from vtk.util.numpy_support import vtk_to_numpy

    reader = vtk.vtkXMLPImageDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    image = reader.GetOutput()
    data = image.GetCellData()
    with warnings.catch_warnings():
        # vtk_to_numpy sets ndarray.shape, which NumPy 2.5 deprecates.
        warnings.simplefilter("ignore", DeprecationWarning)
        arrays = {
            data.GetArrayName(i): vtk_to_numpy(data.GetArray(i)).copy()
            for i in range(data.GetNumberOfArrays())
        }
    return image.GetExtent(), arrays


@pytest.mark.parametrize("shape", [(7, 4, 3), (7, 5)], ids=["3d", "2d"])
def test_vti_pieces_open_as_the_global_dataset(shape: tuple[int, ...], tmp_path) -> None:
    rng = np.random.default_rng(3)
    phis = rng.random((*shape, 2)).astype(np.float32)
    label = rng.integers(0, 3, size=shape).astype(np.int32)
    ndim = len(shape)
    dims = (*shape, 1)[:3]

    def order(block: np.ndarray) -> np.ndarray:
        flat = block.reshape((*block.shape[:ndim], -1))
        return np.transpose(flat, (*range(ndim - 1, -1, -1), ndim))

    pieces = []
    for rank, (start, stop) in enumerate(RANGES):
        extent = (start, stop, 0, dims[1], 0, dims[2])
        source = f"shards/p_rank{rank:04d}.vti"
        (tmp_path / "shards").mkdir(exist_ok=True)
        write_vti_piece(
            tmp_path / source,
            extent=extent,
            origin=(0.0, 0.0, 0.0),
            spacing=(0.5, 0.5, 0.5),
            arrays=[
                VtiArray("phis", np.float32, 2, lambda b=phis[start:stop]: [order(b)]),
                VtiArray("label", np.int32, 1, lambda b=label[start:stop]: [order(b)]),
            ],
        )
        pieces.append((extent, source))
    write_pvti(
        tmp_path / "x.pvti",
        whole_extent=(0, dims[0], 0, dims[1], 0, dims[2]),
        origin=(0.0, 0.0, 0.0),
        spacing=(0.5, 0.5, 0.5),
        arrays=[("phis", np.float32, 2), ("label", np.int32, 1)],
        pieces=pieces,
    )
    extent, arrays = _vtk_cells(tmp_path / "x.pvti")
    assert extent == (0, dims[0], 0, dims[1], 0, dims[2])
    # i-fastest cell order, components interleaved: tiprpo's VTIWriter layout.
    expected = phis.reshape((*dims, 2))
    want = np.stack([expected[..., c].flatten(order="F") for c in range(2)], axis=1)
    assert arrays["phis"].dtype == np.float32
    np.testing.assert_array_equal(arrays["phis"], want)
    np.testing.assert_array_equal(arrays["label"], label.reshape(dims).flatten(order="F"))


def _handoff_run(directory: Path, phis: np.ndarray, c_i: np.ndarray) -> dict:
    """Shards and manifest as a three-rank slab run writes them."""
    (directory / "shards").mkdir(parents=True)
    common = {"axis": np.int64(0), "step": np.int64(9), "t": np.float64(2.0), "dt": np.float64(0.2)}
    shards = []
    for rank, (start, stop) in enumerate(RANGES):
        names = {
            channel: f"shards/handoff_{channel}_rank{rank:04d}.npz"
            for channel in ("label", "continuous")
        }
        start_key = {"global_start": np.int64(start)}
        _write_shard(
            directory / names["label"],
            {"phase": phase_labels(phis[start:stop]), **start_key, **common},
        )
        _write_shard(
            directory / names["continuous"],
            {"phis": phis[start:stop], "c_i": c_i[start:stop], **start_key, **common},
        )
        shards.append({"rank": rank, "owned_range": [start, stop], **names})
    return {
        "format": export.HANDOFF_FORMAT,
        "format_version": export.MANIFEST_VERSION,
        "global_shape": list(phis.shape[:-1]),
        "owned_ranges": RANGES,
        "step": 9,
        "t": 2.0,
        "dt": 0.2,
        "configured_dt": None,
        "channels": {
            "label": {"arrays": {"phase": {"dtype": "int32", "global_shape": [7, 4]}}},
            "continuous": {
                "arrays": {
                    "phis": {"dtype": "float64", "global_shape": [7, 4, 3]},
                    "c_i": {"dtype": "float64", "global_shape": [7, 4, 3, 2]},
                }
            },
        },
        "shards": shards,
    }


def test_handoff_export_matches_the_serial_writer(tmp_path) -> None:
    rng = np.random.default_rng(5)
    phis = rng.random((7, 4, 3))
    phis[0, 0] = (0.5, 0.5, 0.0)
    c_i = rng.random((7, 4, 3, 2))
    manifest = _handoff_run(tmp_path / "run", phis, c_i)
    (tmp_path / "run" / export.HANDOFF_MANIFEST).write_text(json.dumps(manifest))
    result = export.export_handoff(tmp_path / "run", chunk_bytes=24)
    assert result.largest_chunk_bytes <= 24
    (tmp_path / "serial").mkdir()
    dump_all_handoffs(tmp_path / "serial", HandoffState(phis=phis, c_i=c_i, step=9, t=2.0, dt=0.2))
    for channel, path in result.paths.items():
        with np.load(path) as got, np.load(tmp_path / "serial" / path.name) as want:
            assert sorted(got.files) == sorted(want.files), channel
            for key in want.files:
                assert got[key].dtype == want[key].dtype
                np.testing.assert_array_equal(got[key], want[key], err_msg=key)


def test_export_refuses_a_shard_that_does_not_match(tmp_path) -> None:
    phis = np.zeros((7, 4, 3))
    manifest = _handoff_run(tmp_path, phis, np.zeros((7, 4, 3, 2)))
    manifest["shards"][1]["owned_range"] = [3, 6]
    with pytest.raises(ValueError, match="shape"):
        export.export_handoff(tmp_path, manifest=manifest)
    assert not (tmp_path / "handoff_label.npz").exists()
    assert not any(is_partial(p) for p in tmp_path.iterdir())


def test_file_group_moves_all_files_or_none(tmp_path) -> None:
    with atomic_file_group() as files:
        for name in ("a.bin", "b.bin"):
            with files.open(tmp_path / name) as handle:
                handle.write(name.encode())
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.bin", "b.bin"]
    with pytest.raises(OSError, match="second"), atomic_file_group() as files:
        with files.open(tmp_path / "c.bin") as handle:
            handle.write(b"complete")
        with files.open(tmp_path / "d.bin") as handle:
            raise OSError("second file failed")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.bin", "b.bin"]


def test_failed_continuous_export_leaves_no_label_archive(tmp_path) -> None:
    # The label archive is complete when the continuous one fails on its last array.
    manifest = _handoff_run(tmp_path, np.zeros((7, 4, 3)), np.zeros((7, 4, 3, 2)))
    manifest["channels"]["continuous"]["arrays"]["c_i"]["global_shape"] = [7, 4, 3, 3]
    with pytest.raises(ValueError, match="c_i"):
        export.export_handoff(tmp_path, manifest=manifest)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["shards"]


def test_recorded_export_marks_failure_then_success_in_the_manifest(tmp_path) -> None:
    rng = np.random.default_rng(3)
    manifest = _handoff_run(tmp_path, rng.random((7, 4, 3)), rng.random((7, 4, 3, 2)))
    manifest.update(export={"status": "pending"}, published=[])
    broken = json.loads(json.dumps(manifest))
    broken["channels"]["continuous"]["arrays"]["c_i"]["global_shape"] = [7, 4, 3, 3]
    path = tmp_path / export.HANDOFF_MANIFEST
    path.write_text(json.dumps(broken))
    with pytest.raises(export.HandoffExportError, match="--handoff") as failure:
        export.export_and_record_handoff(tmp_path)
    assert isinstance(failure.value.__cause__, ValueError)
    recorded = json.loads(path.read_text())
    assert recorded["export"]["status"] == "failed"
    assert "c_i" in recorded["export"]["error"]
    assert recorded["export"]["fallback"] == f"python -m tipf.parallel.export {tmp_path} --handoff"
    assert recorded["published"] == []
    assert not (tmp_path / "handoff_label.npz").exists()
    # The offline export of the CLI records its outcome the same way.
    path.write_text(json.dumps(manifest))
    assert export.main([str(tmp_path), "--handoff"]) == 0
    recorded = json.loads(path.read_text())
    files = ["handoff_continuous.npz", "handoff_label.npz"]
    assert recorded["export"] == {"status": "complete", "files": files}
    assert recorded["published"] == files
    assert all((tmp_path / name).is_file() for name in files)


def test_export_needs_a_published_manifest(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="never published"):
        export.export_handoff(tmp_path)
    with pytest.raises(FileNotFoundError, match="never published"):
        export.export_field_dumps(tmp_path)
    (tmp_path / export.SHARD_MANIFEST).write_text(
        json.dumps({"format": export.FIELDS_FORMAT, "format_version": 99})
    )
    with pytest.raises(ValueError, match="format_version 99"):
        export.export_field_dumps(tmp_path)


def test_field_dump_export_is_one_deflated_archive_per_step(tmp_path) -> None:
    values = {s: np.random.default_rng(s).random((7, 4, 1)) for s in (0, 4)}
    steps = []
    (tmp_path / "shards").mkdir()
    for step, global_values in values.items():
        files = []
        for rank, (start, stop) in enumerate(RANGES):
            name = f"shards/sim_t{step:06d}_rank{rank:04d}.npz"
            _write_shard(
                tmp_path / name,
                {"phis": global_values[start:stop], "global_start": np.int64(start)},
            )
            files.append(name)
        steps.append({"step": step, "time": step + 1.0, "epoch": step + 1, "files": files})
    manifest = {
        "format": export.FIELDS_FORMAT,
        "format_version": export.MANIFEST_VERSION,
        "sim_name": "sim",
        "output_format": "npz",
        "owned_ranges": RANGES,
        "fields": {"phis": {"dtype": "float64", "global_shape": [7, 4, 1]}},
        "steps": steps,
    }
    (tmp_path / export.SHARD_MANIFEST).write_text(json.dumps(manifest))
    result = export.export_field_dumps(tmp_path, steps=[4], chunk_bytes=8)
    assert list(result.paths) == ["4"] and result.largest_chunk_bytes == 8
    with zipfile.ZipFile(result.paths["4"]) as archive:
        assert archive.getinfo("phis.npy").compress_type == zipfile.ZIP_DEFLATED
    with np.load(result.paths["4"]) as archive:
        assert archive.files == ["phis"]
        np.testing.assert_array_equal(archive["phis"], values[4])
    with pytest.raises(ValueError, match=r"steps \[2\] were not dumped"):
        export.export_field_dumps(tmp_path, steps=[2])
