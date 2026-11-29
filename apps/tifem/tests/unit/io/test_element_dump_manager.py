"""ElementDumpManager schedules steps, writes per-step arrays atomically and keeps a manifest."""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from tifem.IOPost.element_dump import MANIFEST_VERSION, STORED_QUANTITIES, ElementDumpManager
from tifem.Sim_managers.config.schema import ElementDumpConfig

NELM = 4
NGP = 8


def _fake_arrays(seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    F = rng.standard_normal((NELM, NGP, 3, 3)) + np.eye(3)
    PK2 = rng.standard_normal((NELM, NGP, 3, 3))
    C_PK2 = rng.standard_normal((NELM, NGP, 6, 6))
    return {
        "F": F,
        "PK2": 0.5 * (PK2 + PK2.swapaxes(-1, -2)),
        "C_PK2": 0.5 * (C_PK2 + C_PK2.swapaxes(-1, -2)),
    }


def _manager(tmp_path: Path, **kwargs) -> ElementDumpManager:
    return ElementDumpManager(ElementDumpConfig(enabled=True, **kwargs), parent_dir=tmp_path)


def _manifest(mgr: ElementDumpManager) -> dict:
    return json.loads((mgr.root / "manifest.json").read_text())


@pytest.fixture
def mgr(tmp_path: Path) -> ElementDumpManager:
    return _manager(tmp_path, steps=[3, 10, 33, 47])


def test_rejects_disabled_config(tmp_path):
    with pytest.raises(ValueError, match="disabled config"):
        ElementDumpManager(ElementDumpConfig(enabled=False), parent_dir=tmp_path)


def test_rejects_derived_quantity_that_bypassed_schema(tmp_path):
    cfg = ElementDumpConfig.model_construct(
        enabled=True, steps=[1], quantities=["PK1"], directory=Path("element_dumps")
    )
    with pytest.raises(ValueError, match="not a stored quantity"):
        ElementDumpManager(cfg, parent_dir=tmp_path)


def test_creates_root_directory(tmp_path):
    mgr = _manager(tmp_path, steps=[1])
    assert mgr.root == tmp_path / "element_dumps"
    assert mgr.root.is_dir()


@pytest.mark.parametrize(
    ("schedule", "on", "off"),
    [
        ({"steps": [3, 10, 33, 47]}, [3, 10, 33, 47], [0, 1, 2, 4, 11, 32, 48, 100]),
        ({"steps": [], "every": 5}, [0, 5, 10, 15, 100, 1000], [1, 2, 4, 6, 11, 99, 1001]),
        ({"steps": [3, 7], "every": 10}, [0, 3, 7, 10, 20, 30], [1, 2, 4, 5, 6, 8, 9, 11, 99]),
    ],
    ids=["explicit", "every", "union"],
)
def test_should_write_follows_schedule(tmp_path, schedule, on, off):
    mgr = _manager(tmp_path, **schedule)
    assert all(mgr.should_write(s) for s in on)
    assert not any(mgr.should_write(s) for s in off)
    assert mgr.requested_steps == frozenset(schedule["steps"])
    assert mgr.every == schedule.get("every")

    mgr.write_step(on[1], time=0.1, arrays=_fake_arrays(1), dt=0.1)
    assert (mgr.root / f"step_{on[1]:08d}").is_dir()
    assert mgr.should_write(on[1]) is False
    assert mgr.should_write(on[2]) is True
    with pytest.raises(ValueError, match="not on the configured schedule"):
        mgr.write_step(off[1], time=0.1, arrays=_fake_arrays(1), dt=0.1)


def test_write_step_round_trips_arrays_and_meta(mgr):
    arrs = _fake_arrays(33)
    mgr.write_step(33, time=3.3, arrays=arrs, dt=0.25)
    step_dir = mgr.root / "step_00000033"
    for name in ("F", "PK2", "C_PK2"):
        np.testing.assert_array_equal(np.load(step_dir / f"{name}.npy"), arrs[name])
    assert not list(step_dir.glob("*.tmp"))
    meta = np.load(step_dir / "meta.npz", allow_pickle=False)
    assert int(meta["step"]) == 33
    assert float(meta["time"]) == pytest.approx(3.3)
    assert float(meta["dt"]) == pytest.approx(0.25)


def test_dt_none_stored_as_nan(mgr):
    mgr.write_step(3, time=0.1, arrays=_fake_arrays(3), dt=None)
    assert np.isnan(float(np.load(mgr.root / "step_00000003" / "meta.npz")["dt"]))


def test_float32_input_written_as_float64(mgr):
    arrs = {k: v.astype(np.float32) for k, v in _fake_arrays(3).items()}
    mgr.write_step(3, time=0.0, arrays=arrs, dt=0.0)
    assert np.load(mgr.root / "step_00000003" / "F.npy").dtype == np.float64


def test_rejects_missing_quantity(mgr):
    arrs = _fake_arrays(3)
    del arrs["C_PK2"]
    with pytest.raises(KeyError, match="missing arrays for"):
        mgr.write_step(3, time=0.3, arrays=arrs, dt=0.1)


def test_quantity_subset_written_and_listed(tmp_path):
    mgr = _manager(tmp_path, steps=[3], quantities=["F"])
    mgr.write_step(3, time=0.0, arrays=_fake_arrays(3), dt=0.0)
    assert (mgr.root / "step_00000003" / "F.npy").exists()
    assert _manifest(mgr)["stored_quantities"] == ["F"]


def test_manifest_contents(mgr):
    mgr.write_step(3, time=0.3, arrays=_fake_arrays(3), dt=0.1)
    mgr.write_step(33, time=3.3, arrays=_fake_arrays(33), dt=0.1)
    manifest = _manifest(mgr)
    assert manifest["version"] == MANIFEST_VERSION
    assert manifest["steps_requested"] == [3, 10, 33, 47]
    assert manifest["steps_written"] == [3, 33]
    assert manifest["every"] is None
    assert set(manifest["stored_quantities"]) == STORED_QUANTITIES
    assert {"PK1", "C_PK1"} <= set(manifest["derived_quantities"])
    assert manifest["frame"] == "material"
    assert manifest["voigt_metric"] == "tensorial"
    assert manifest["voigt_order"] == ["xx", "yy", "zz", "xy", "xz", "yz"]
    assert manifest["step_index_origin"] == 0
    assert manifest["dtype"] == "float64"
    assert manifest["tangent_kind"] == "algorithmic"
    assert manifest["shapes"] == {
        "F": [NELM, NGP, 3, 3],
        "PK2": [NELM, NGP, 3, 3],
        "C_PK2": [NELM, NGP, 6, 6],
    }


def test_manifest_records_every_cadence(tmp_path):
    mgr = _manager(tmp_path, steps=[], every=5)
    mgr.write_step(5, time=0.5, arrays=_fake_arrays(5), dt=0.1)
    manifest = _manifest(mgr)
    assert (manifest["every"], manifest["steps_requested"], manifest["steps_written"]) == (
        5,
        [],
        [5],
    )


def test_continuum_tangent_kind_recorded(tmp_path):
    mgr = _manager(tmp_path, steps=[5], tangent_kind="continuum")
    assert mgr.tangent_kind == "continuum"
    mgr.write_step(5, time=0.5, arrays=_fake_arrays(5), dt=0.1)
    assert _manifest(mgr)["tangent_kind"] == "continuum"


@pytest.mark.parametrize(
    ("schedule", "written", "missed"),
    [
        ({"steps": [3, 10, 33, 47]}, [3], r"\[10, 33, 47\]"),
        ({"steps": [3, 7], "every": 10}, [7], r"\[3\]"),
        ({"steps": [3, 10, 33, 47]}, [3, 10, 33, 47], None),
        ({"steps": [], "every": 5}, [5], None),
    ],
    ids=["explicit_missed", "union_missed", "all_written", "every_only"],
)
def test_close_warns_only_for_missed_explicit_steps(tmp_path, schedule, written, missed):
    mgr = _manager(tmp_path, **schedule)
    for step in written:
        mgr.write_step(step, time=step * 0.1, arrays=_fake_arrays(step), dt=0.1)
    if missed is None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            mgr.close()
    else:
        with pytest.warns(RuntimeWarning, match=missed):
            mgr.close()
