"""``OutputFactory`` / ``TifftOutputManager``: npz, staged vti and fastdump outputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tifft.Sim_managers.config.schema import GridConfig, OutputConfig
from tifft.Sim_managers.factories import (
    GridFactory,
    OutputFactory,
    TifftOutputManager,
)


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
