"""Sharded x-slab output against the serial run: NPZ dumps, VTI pieces, handoff, recovery.

Every case runs as x_slab on R = 2 and R = 3 loopback ranks (uneven slabs) with a staging
budget below one plane, so each buffer holds exactly one plane and every chunk loop runs
many times; rank 0 also runs the case serially. Then, on the files:

- the streamed compatibility export of the NPZ dumps and the serial-format handoff archives
  have the serial run's keys, shapes, dtypes and values, bit for bit;
- the VTI pieces opened through their ``.pvti`` index with VTK's reader give the serial
  ``.vti`` dataset: extents, spacing, origin, array names, components and values; the
  ``.pvd`` times are the serial ones;
- manifests carry the global shape, the owned ranges, the dumped steps with epoch and time,
  and the handoff time metadata;
- no output path calls ``to_numpy``, and every staging buffer is one plane, far below a
  global field;
- label ties resolve to the lowest phase index within ``LABEL_TIE_ATOL`` across the seams;
- a write that dies on one rank raises the same error on every rank and leaves no
  published manifest for it, and the next run in the directory clears every leftover;
- the serial-format handoff export runs on rank 0 after the last collective: a failed
  export is raised on rank 0 only, leaves no archive and is recorded in the manifest, the
  offline export then succeeds, and an export slower than the transport timeout does not
  fail the other ranks.

The KKS case runs once the distributed KKS route admits it, and is skipped before.
"""

from __future__ import annotations

import json
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tipf_slab_output_programs import (
    CASES,
    FREQUENCY,
    N_STEPS,
    case_admitted,
    case_precision,
    rank_interrupted,
    rank_label_ties,
    rank_output_run,
    rank_slow_export,
)
from tipf_slab_programs import ti_init_kwargs

from tidist.testing import run_ranks

RANKS = (2, 3)
#: Below one plane of the smallest case: every staging buffer holds exactly one plane.
TINY_CHUNK = 16
DUMPED = list(range(0, N_STEPS, FREQUENCY))

_RUNS: dict[tuple[str, int, str], tuple[Path, list[dict[str, Any]]]] = {}


@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> Any:
    """``get(case, ranks, fmt)``: run once per module and return ``(root, rank results)``."""

    def get(case: str, ranks: int, fmt: str) -> tuple[Path, list[dict[str, Any]]]:
        if not case_admitted(case):
            pytest.skip(f"{case} is not admitted under x_slab in this tree")
        key = (case, ranks, fmt)
        if key not in _RUNS:
            root = tmp_path_factory.mktemp(f"{case}_{ranks}_{fmt}")
            results = run_ranks(
                ranks,
                rank_output_run,
                case,
                str(root),
                fmt,
                TINY_CHUNK,
                ti_init_kwargs=ti_init_kwargs(case_precision(case)),
                timeout=600,
            )
            _RUNS[key] = (root, results)
        return _RUNS[key]

    yield get
    _RUNS.clear()


def _out(root: Path, kind: str, case: str) -> Path:
    return root / kind / case


def _assert_same_archive(distributed: Path, serial: Path) -> None:
    with np.load(distributed) as d, np.load(serial) as s:
        assert sorted(d.files) == sorted(s.files)
        for key in s.files:
            assert d[key].dtype == s[key].dtype, key
            assert d[key].shape == s[key].shape, key
            np.testing.assert_array_equal(d[key], s[key], err_msg=key)


@pytest.mark.parametrize("ranks", RANKS)
@pytest.mark.parametrize("case", CASES)
def test_npz_dump_export_equals_serial(case: str, ranks: int, runs: Any) -> None:
    from tipf.parallel.export import export_field_dumps

    root, _ = runs(case, ranks, "npz")
    out = _out(root, "x_slab", case)
    target = root / "export"
    target.mkdir(exist_ok=True)
    exported = export_field_dumps(out, out_dir=target, chunk_bytes=TINY_CHUNK)
    assert sorted(int(s) for s in exported.paths) == DUMPED
    assert 0 < exported.largest_chunk_bytes <= TINY_CHUNK
    for step in DUMPED:
        name = f"{case}_t{step:06d}.npz"
        _assert_same_archive(target / name, _out(root, "serial", case) / name)


@pytest.mark.parametrize("ranks", RANKS)
@pytest.mark.parametrize("case", CASES)
def test_handoff_archives_equal_serial(case: str, ranks: int, runs: Any) -> None:
    root, _ = runs(case, ranks, "npz")
    for name in ("handoff_label.npz", "handoff_continuous.npz"):
        _assert_same_archive(_out(root, "x_slab", case) / name, _out(root, "serial", case) / name)


@pytest.mark.parametrize("ranks", RANKS)
@pytest.mark.parametrize("case", CASES)
def test_manifests_carry_extents_epochs_and_time(case: str, ranks: int, runs: Any) -> None:
    root, results = runs(case, ranks, "npz")
    out = _out(root, "x_slab", case)
    manifest = json.loads((out / "shards_manifest.json").read_text())
    assert manifest["format"] == "tipf.x_slab.fields" and manifest["format_version"] == 1
    assert manifest["status"] == "complete"
    assert manifest["owned_ranges"] == [r["owned"] for r in results]
    assert manifest["owned_ranges"][-1][1] == manifest["global_shape"][0]
    assert [s["step"] for s in manifest["steps"]] == DUMPED
    for entry in manifest["steps"]:
        assert entry["epoch"] == entry["step"] + 1
        for rank, name in enumerate(entry["files"]):
            with np.load(out / name) as shard:
                assert int(shard["step"]) == entry["step"]
                assert float(shard["t"]) == entry["time"]
                assert int(shard["global_start"]) == manifest["owned_ranges"][rank][0]
                for field, meta in manifest["fields"].items():
                    start, stop = manifest["owned_ranges"][rank]
                    assert shard[field].shape == (stop - start, *meta["global_shape"][1:])
                    assert shard[field].dtype == np.dtype(meta["dtype"])
    # Time advances by the same dt between dumps.
    times = [s["time"] for s in manifest["steps"]]
    assert times[0] > 0 and np.allclose(np.diff(times), 2 * times[0])

    handoff = json.loads((out / "handoff_manifest.json").read_text())
    assert handoff["format"] == "tipf.x_slab.handoff" and handoff["format_version"] == 1
    assert handoff["step"] == N_STEPS - 1 and handoff["epoch"] == N_STEPS
    assert set(handoff["published"]) == {"handoff_continuous.npz", "handoff_label.npz"}
    with np.load(_out(root, "serial", case) / "handoff_continuous.npz") as serial:
        assert handoff["t"] == float(serial["t"])
        assert handoff["dt"] == float(serial["dt"])
        assert handoff["configured_dt"] == float(serial["configured_dt"])
        for key, meta in handoff["channels"]["continuous"]["arrays"].items():
            assert list(serial[key].shape) == meta["global_shape"]
            assert serial[key].dtype == np.dtype(meta["dtype"])


def _read_image(path: Path) -> Any:
    import vtk

    reader = vtk.vtkXMLPImageDataReader() if path.suffix == ".pvti" else vtk.vtkXMLImageDataReader()
    reader.SetFileName(str(path))
    reader.Update()
    return reader.GetOutput()


def _cell_arrays(image: Any) -> dict[str, np.ndarray]:
    from vtk.util.numpy_support import vtk_to_numpy

    data = image.GetCellData()
    with warnings.catch_warnings():
        # vtk_to_numpy sets ndarray.shape, which NumPy 2.5 deprecates.
        warnings.simplefilter("ignore", DeprecationWarning)
        return {
            data.GetArrayName(i): vtk_to_numpy(data.GetArray(i)).copy()
            for i in range(data.GetNumberOfArrays())
        }


def _pvd(path: Path) -> list[tuple[float, str]]:
    return [
        (float(d.attrib["timestep"]), d.attrib["file"])
        for d in ET.parse(path).getroot().iter("DataSet")
    ]


@pytest.mark.parametrize("ranks", RANKS)
@pytest.mark.parametrize("case", CASES)
def test_vti_pieces_round_trip_to_the_serial_dataset(case: str, ranks: int, runs: Any) -> None:
    root, results = runs(case, ranks, "vti")
    out = _out(root, "x_slab", case)
    serial_out = _out(root, "serial", case)
    pvd = _pvd(out / f"{case}.pvd")
    serial_pvd = _pvd(serial_out / f"{case}.pvd")
    assert [t for t, _ in pvd] == [t for t, _ in serial_pvd]
    assert len(pvd) == len(DUMPED)
    for (_, index), (_, serial_name), step in zip(pvd, serial_pvd, DUMPED, strict=True):
        assert index == f"{case}_t{step:06d}.pvti"
        pieces = ET.parse(out / index).getroot().iter("Piece")
        extents = [[int(v) for v in p.attrib["Extent"].split()] for p in pieces]
        assert [e[:2] for e in extents] == [r["owned"] for r in results]
        image = _read_image(out / index)
        serial = _read_image(serial_out / serial_name)
        assert image.GetExtent() == serial.GetExtent()
        assert image.GetDimensions() == serial.GetDimensions()
        assert image.GetSpacing() == serial.GetSpacing()
        assert image.GetOrigin() == serial.GetOrigin()
        got, want = _cell_arrays(image), _cell_arrays(serial)
        assert sorted(got) == sorted(want)
        for name in want:
            assert got[name].dtype == want[name].dtype, name
            np.testing.assert_array_equal(got[name], want[name], err_msg=name)
    manifest = json.loads((out / "shards_manifest.json").read_text())
    assert manifest["output_format"] == "vti"
    assert set(manifest["published"]) == {f"{case}.pvd", *(i for _, i in pvd)}


@pytest.mark.parametrize("fmt", ["npz", "vti"])
@pytest.mark.parametrize("ranks", RANKS)
@pytest.mark.parametrize("case", CASES)
def test_no_rank_stages_a_global_array(case: str, ranks: int, fmt: str, runs: Any) -> None:
    root, results = runs(case, ranks, fmt)
    out = _out(root, "x_slab", case)
    for result in results:
        assert not [c for c in result["to_numpy"] if c["from_output"]], result["to_numpy"]
        smallest_global = min(result["global_bytes"].values())
        assert result["staging"], "no staging buffer was recorded"
        for buffer in result["staging"]:
            # One plane per buffer: far below the smallest global field.
            assert buffer["bytes"] * 2 < smallest_global, buffer
        record = json.loads((out / f"parallel_rank{result['rank']:04d}.json").read_text())
        assert record["staging_allocated"] == result["staging"]
        planned = {a["field"]: a for a in record["allocations"] if a["kind"] == "staging"}
        assert {"staging.handoff", "staging.dump" if fmt == "npz" else "staging.vti"} <= set(
            planned
        )
        for buffer in result["staging"]:
            assert planned[f"staging.{buffer['purpose']}"]["bytes"] >= buffer["bytes"]
            assert planned[f"staging.{buffer['purpose']}"]["device_temporary_bytes"] > 0


def _tie_field(shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """A three-phase field with exact ties, near ties and clear maxima, and its labels."""
    patterns = [
        ((0.5, 0.5, 0.0), 0),  # exact tie: lowest index
        ((0.3, 0.7, 0.7 - 5.0e-10), 1),  # near tie below the max: lowest index
        ((0.2, 0.4, 0.4 + 5.0e-10), 1),  # near tie above: still the lowest index
        ((0.2, 0.4, 0.4 + 2.0e-9), 2),  # beyond LABEL_TIE_ATOL: the max wins
        ((1 / 3, 1 / 3, 1 / 3), 0),
        ((0.1, 0.1, 0.8), 2),
    ]
    index = np.indices(shape).sum(axis=0) % len(patterns)
    values = np.empty((*shape, 3))
    labels = np.empty(shape, dtype=np.int32)
    for k, (pattern, label) in enumerate(patterns):
        values[index == k] = pattern
        labels[index == k] = label
    return values, labels


@pytest.mark.parametrize("ranks", RANKS)
def test_label_ties_take_the_lowest_index_across_seams(ranks: int, tmp_path) -> None:
    from tipf.Sim_managers.handoff import dump_label_handoff

    values, expected = _tie_field((11, 7))
    run_ranks(ranks, rank_label_ties, str(tmp_path), values, ti_init_kwargs=ti_init_kwargs("f64"))
    with np.load(tmp_path / "ties" / "handoff_label.npz") as label:
        assert label["phase"].dtype == np.int32
        np.testing.assert_array_equal(label["phase"], expected)
        assert int(label["step"]) == 3 and float(label["t"]) == 4.0
        assert float(label["configured_dt"]) == 1.5
    dump_label_handoff(
        tmp_path / "serial_label.npz", values, step=3, t=4.0, dt=1.0, configured_dt=1.5
    )
    _assert_same_archive(tmp_path / "ties" / "handoff_label.npz", tmp_path / "serial_label.npz")
    with np.load(tmp_path / "ties" / "handoff_continuous.npz") as continuous:
        np.testing.assert_array_equal(continuous["phis"], values)
        np.testing.assert_array_equal(continuous["dims"], np.array([11, 7], dtype=np.int32))


_CLEAN_RUN = {
    "run_metadata.json",
    "parallel.json",
    "parallel_rank0000.json",
    "parallel_rank0001.json",
    "shards_manifest.json",
    "handoff_manifest.json",
    "handoff_label.npz",
    "handoff_continuous.npz",
    *(f"shards/2d_periodic_f64_t{s:06d}_rank{r:04d}.npz" for s in DUMPED for r in (0, 1)),
    *(f"shards/handoff_{c}_rank{r:04d}.npz" for c in ("label", "continuous") for r in (0, 1)),
}


@pytest.mark.parametrize("where", ["first_dump", "second_dump", "handoff"])
def test_interrupted_write_publishes_nothing_and_is_cleared(where: str, tmp_path) -> None:
    results = run_ranks(
        2, rank_interrupted, str(tmp_path), where, ti_init_kwargs=ti_init_kwargs("f64")
    )
    assert {r["type"] for r in results} == {"OSError"}
    assert len({r["message"] for r in results}) == 1
    assert "injected" in results[0]["message"]
    after = set(results[0]["after_failure"])
    assert not any(Path(f).name.endswith(".partial") for f in after)
    assert "handoff_manifest.json" not in after
    assert not {"handoff_label.npz", "handoff_continuous.npz"} & after
    assert not any(f.startswith("shards/handoff_") for f in after)
    dump_manifest = results[0]["dump_manifest"]
    if where == "first_dump":
        assert dump_manifest is None
        assert not any(f.startswith("shards/") for f in after)
    elif where == "second_dump":
        assert [s["step"] for s in dump_manifest["steps"]] == [0]
        assert dump_manifest["status"] == "running"
        assert {f for f in after if f.startswith("shards/")} == {
            f"shards/2d_periodic_f64_t000000_rank{r:04d}.npz" for r in (0, 1)
        }
    else:
        assert dump_manifest["status"] == "complete"
        assert [s["step"] for s in dump_manifest["steps"]] == DUMPED
    for result in results:
        assert set(result["after_rerun"]) == _CLEAN_RUN


def test_failed_export_is_raised_on_rank_0_only_and_recorded(tmp_path) -> None:
    results = run_ranks(
        2, rank_interrupted, str(tmp_path), "export", ti_init_kwargs=ti_init_kwargs("f64")
    )
    # Rank 0 exported alone after the last collective: rank 1 had already finished.
    assert [r["type"] for r in results] == ["HandoffExportError", None]
    message = results[0]["message"]
    assert "injected" in message and "python -m tipf.parallel.export" in message
    after = set(results[0]["after_failure"])
    # The label archive was complete when the continuous one failed; neither is left.
    assert not {"handoff_label.npz", "handoff_continuous.npz"} & after
    assert not any(Path(f).name.endswith(".partial") for f in after)
    # The collective part is complete, so the offline export has everything it needs.
    assert {
        f"shards/handoff_{c}_rank{r:04d}.npz" for c in ("label", "continuous") for r in (0, 1)
    } <= after
    assert results[0]["dump_manifest"]["status"] == "complete"
    handoff = results[0]["handoff_manifest"]
    assert handoff["export"]["status"] == "failed"
    assert "injected" in handoff["export"]["error"]
    assert "--handoff" in handoff["export"]["fallback"]
    assert handoff["published"] == []
    # The offline export, unpatched, publishes both archives and records it.
    assert {"handoff_label.npz", "handoff_continuous.npz"} <= set(results[0]["after_fallback"])
    fallback = results[0]["fallback_manifest"]
    assert fallback["export"] == {
        "status": "complete",
        "files": ["handoff_continuous.npz", "handoff_label.npz"],
    }
    assert fallback["published"] == fallback["export"]["files"]
    for result in results:
        assert set(result["after_rerun"]) == _CLEAN_RUN


def test_export_slower_than_the_transport_timeout_does_not_fail_the_run(tmp_path) -> None:
    timeout, delay = 10.0, 15.0
    results = run_ranks(
        2,
        rank_slow_export,
        str(tmp_path),
        delay,
        ti_init_kwargs=ti_init_kwargs("f64"),
        transport_timeout=timeout,
        timeout=300,
    )
    assert results[0]["seconds"] >= delay
    out = tmp_path / "run" / "2d_periodic_f64"
    manifest = json.loads((out / "handoff_manifest.json").read_text())
    assert manifest["export"]["status"] == "complete"
    for name in ("handoff_label.npz", "handoff_continuous.npz"):
        with np.load(out / name) as archive:
            assert archive["phis" if "continuous" in name else "phase"].shape[:2] == (11, 7)
