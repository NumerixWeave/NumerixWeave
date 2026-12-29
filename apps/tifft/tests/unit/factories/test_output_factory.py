"""``OutputFactory`` / ``TifftOutputManager``: npz, staged vti and fastdump outputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tifft.Sim_managers.config.schema import GridConfig, OutputConfig
from tifft.Sim_managers.factories import (
    GridFactory,
    OutputFactory,
    TifftOutputManager,
)
from tifft.Sim_managers.factories.output_factory import DUMP_RECORD, SHARD_INDEX


def _cfg(tmp_path: Path, **overrides: object) -> OutputConfig:
    base = {
        "directory": tmp_path / "results",
        "format": "npz",
        "frequency": 1,
        "fields": ["stress", "strain"],
    }
    base.update(overrides)
    return OutputConfig(**base)  # type: ignore[arg-type]


def _grid() -> object:
    return GridFactory.build(GridConfig(dims=(4, 4, 4), spacing=0.25))


def test_build_creates_the_directory_without_clearing_it(tmp_path: Path) -> None:
    existing = tmp_path / "results"
    existing.mkdir()
    sentinel = existing / "do_not_delete.txt"
    sentinel.write_text("preserve me")
    mgr = OutputFactory.build(_cfg(tmp_path, format="npz"))
    assert isinstance(mgr, TifftOutputManager)
    assert mgr.format == "npz"
    assert mgr.directory == existing
    assert sentinel.read_text() == "preserve me"

    fresh = tmp_path / "fresh" / "results"
    OutputFactory.build(_cfg(tmp_path, directory=fresh))
    assert fresh.is_dir()


def test_vtu_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="vtu"):
        OutputFactory.build(_cfg(tmp_path, format="vtu"))


def test_frequency_controls_should_dump(tmp_path: Path) -> None:
    mgr = OutputFactory.build(_cfg(tmp_path, frequency=5))
    assert mgr.frequency == 5
    assert [mgr.should_dump(step=s) for s in (0, 4, 5)] == [True, False, True]


@pytest.mark.parametrize("fmt", ["npz", "vti", "fastdump"])
def test_finalize_without_steps_returns_none(tmp_path: Path, fmt: str) -> None:
    assert OutputFactory.build(_cfg(tmp_path, format=fmt)).finalize() is None


def test_npz_dump_round_trips_the_configured_fields_only(tmp_path: Path) -> None:
    mgr = OutputFactory.build(_cfg(tmp_path, format="npz"))
    fields = {
        "stress": np.full((2, 2, 2), 3.14, dtype=np.float64),
        "strain": np.zeros((2, 2, 2), dtype=np.float64),
        "extra": np.ones((2, 2, 2)),
    }
    loaded = np.load(mgr.dump(step=7, fields=fields))
    assert set(loaded.files) == {"stress", "strain"}
    np.testing.assert_array_equal(loaded["stress"], fields["stress"])


def test_vti_dump_stages_chunks_and_finalize_writes_vti_and_pvd(tmp_path: Path) -> None:
    mgr = OutputFactory.build(_cfg(tmp_path, format="vti"))
    fields = {
        "stress": np.zeros((4, 4, 4), dtype=np.float64),
        "strain": np.zeros((4, 4, 4), dtype=np.float64),
    }
    out_path = mgr.dump(step=0, fields=fields, grid=_grid(), time=0.0)
    assert out_path.name == "meta.json"
    assert out_path.parent.name == "step_000000"
    assert (out_path.parent / "stress.bin").exists()
    assert (out_path.parent / "strain.bin").exists()

    pvd_path = mgr.finalize()
    assert pvd_path.suffix == ".pvd"
    assert pvd_path.exists()
    assert (mgr.directory / "sim_t000000.vti").exists()


ONES = {"stress": np.ones((4, 4, 4)), "strain": np.ones((4, 4, 4))}
IDENTITY = {"config.loading": "a", "phases": "b"}


def _dumped(cfg: OutputConfig, steps: range, identity: dict | None = IDENTITY):
    manager = OutputFactory.build(cfg, identity=identity)
    for step in steps:
        manager.dump(step=step, fields=ONES, grid=_grid(), time=float(step + 1))
    return manager


def _record(folder: Path) -> dict:
    return json.loads((folder / DUMP_RECORD).read_text())


@pytest.mark.parametrize("fmt", ["npz", "vti"])
def test_a_restarted_run_continues_the_record_of_its_own_dumps(tmp_path: Path, fmt: str) -> None:
    cfg = _cfg(tmp_path, format=fmt)
    folder = _dumped(cfg, range(4)).directory
    resumed = OutputFactory.build(cfg, identity=IDENTITY)
    resumed.plan_resume(2, _grid())
    assert [entry["step"] for entry in _record(folder)["steps"]] == [0, 1, 2, 3]
    resumed.resume()
    assert [entry["step"] for entry in _record(folder)["steps"]] == [0, 1]
    resumed.dump(step=3, fields=ONES, grid=_grid(), time=4.0)
    entries = [(entry["step"], entry["time"]) for entry in _record(folder)["steps"]]
    assert entries == [(0, 1.0), (1, 2.0), (3, 4.0)]
    if fmt == "vti":
        series = resumed.finalize().read_text()
        assert [f"sim_t00000{step}.vti" in series for step in range(4)] == [True, True, False, True]


def test_a_run_without_an_identity_writes_no_record(tmp_path: Path) -> None:
    manager = _dumped(_cfg(tmp_path), range(1), identity=None)
    assert [path.name for path in manager.directory.iterdir()] == ["sim_t000000.npz"]
    assert manager._manifest_entries == []  # nor does it collect one in memory


@pytest.mark.parametrize("fmt", ["npz", "vti"])
def test_a_folder_without_dumps_is_a_new_one(tmp_path: Path, fmt: str) -> None:
    manager = OutputFactory.build(_cfg(tmp_path, format=fmt), identity=IDENTITY)
    (manager.directory / "notes.txt").write_text("mine")
    manager.plan_resume(2, _grid())
    manager.resume()
    assert _record(manager.directory)["steps"] == []


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda folder: (folder / DUMP_RECORD).unlink(), f"but no {DUMP_RECORD}"),
        (lambda folder: (folder / "sim_t000001.npz").unlink(), r"sim_t000001\.npz is missing"),
        (lambda folder: (folder / DUMP_RECORD).write_text("{}"), "does not say which run"),
    ],
    ids=["no record", "no file", "no identity"],
)
def test_dumps_that_cannot_be_told_are_refused(tmp_path: Path, change, message: str) -> None:
    folder = _dumped(_cfg(tmp_path), range(3)).directory
    change(folder)
    before = {path.name: path.read_bytes() for path in folder.iterdir()}
    with pytest.raises(ValueError, match=message):
        OutputFactory.build(_cfg(tmp_path), identity=IDENTITY).plan_resume(2, _grid())
    assert {path.name: path.read_bytes() for path in folder.iterdir()} == before


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("stress.bin", None, r"stress\.bin is missing"),
        ("stress.bin", b"half", r"stress\.bin holds 4 bytes, expected 512"),
        ("meta.json", b"{", r"meta\.json is damaged"),
    ],
    ids=["lost", "cut", "broken"],
)
def test_a_damaged_staged_step_is_refused(
    tmp_path: Path, name: str, content: bytes | None, message: str
) -> None:
    """The .vti files are made from the staged steps when the run ends, which is too late."""
    cfg = _cfg(tmp_path, format="vti")
    folder = _dumped(cfg, range(3)).directory
    damaged = folder / "_chunks/step_000001" / name
    damaged.unlink()
    if content is not None:
        damaged.write_bytes(content)
    before = {path: path.read_bytes() for path in folder.rglob("*") if path.is_file()}
    with pytest.raises(ValueError, match=message):
        OutputFactory.build(cfg, identity=IDENTITY).plan_resume(2, _grid())
    assert {path: path.read_bytes() for path in folder.rglob("*") if path.is_file()} == before


def test_the_dumps_of_another_run_or_format_are_refused_by_name(tmp_path: Path) -> None:
    _dumped(_cfg(tmp_path), range(3))
    other = OutputFactory.build(_cfg(tmp_path), identity={**IDENTITY, "phases": "c"})
    with pytest.raises(ValueError, match="of another run: phases not the same there"):
        other.plan_resume(2, _grid())
    vti = OutputFactory.build(_cfg(tmp_path, format="vti"), identity=IDENTITY)
    with pytest.raises(ValueError, match="output_format is 'npz' there and 'vti' in this run"):
        vti.plan_resume(2, _grid())


def test_a_serial_run_does_not_continue_shards(tmp_path: Path) -> None:
    manager = OutputFactory.build(_cfg(tmp_path), identity=IDENTITY)
    (manager.directory / SHARD_INDEX).write_text("{}")
    with pytest.raises(ValueError, match=f"holds {SHARD_INDEX} but no {DUMP_RECORD}"):
        manager.plan_resume(2, _grid())


def test_fastdump_round_trips_native_dtypes(tmp_path: Path) -> None:
    from tiprpo.post import VoxelFieldDumper

    mgr = OutputFactory.build(_cfg(tmp_path, format="fastdump"))
    assert mgr.format == "fastdump"
    fields = {
        "stress": np.arange(64, dtype=np.float32).reshape(4, 4, 4),
        "strain": np.arange(64, dtype=np.float64).reshape(4, 4, 4),
    }
    step_dir = mgr.dump(step=0, fields=fields, time=0.0)
    assert mgr.finalize() is None  # drains the async writer
    assert step_dir == mgr.directory / "t000000"
    assert (step_dir / "meta.json").exists()
    back = VoxelFieldDumper.load_step(step_dir)
    for name, arr in fields.items():
        assert back[name].dtype == arr.dtype
        np.testing.assert_array_equal(back[name], arr)
