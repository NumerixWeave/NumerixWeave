"""Debug snapshots and handoff archives round-trip through their writers, readers and inspectors."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tipf.debug.checkpoint_inspector import inspect_handoff, inspect_label_handoff
from tipf.Sim_managers.handoff import dump_continuous_handoff, dump_label_handoff


def _make_phis_2d(nx: int = 4, ny: int = 3, n_phases: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed=42)
    raw = rng.random((nx, ny, n_phases), dtype=np.float64)
    raw /= raw.sum(axis=-1, keepdims=True)
    return raw


class TestFieldDumper:
    @pytest.mark.taichi
    def test_round_trip_dump_load_preserves_fields(
        self,
        live_manager: Any,
        tmp_path: Path,
        taichi_initialized: Any,
    ) -> None:
        if taichi_initialized is None:
            pytest.skip("taichi not installed")

        from tipf.debug.field_dumper import DebugSnapshot, dump_state, load_state

        snap_orig: DebugSnapshot = dump_state(live_manager, path=None, in_memory=True)
        out_path = tmp_path / "debug_dump.npz"
        dump_state(live_manager, path=out_path, label="round_trip_test")
        snap_loaded: DebugSnapshot = load_state(out_path)

        with pytest.raises((AttributeError, TypeError)):
            snap_loaded.step = 999  # type: ignore[misc]

        for attr in ("phis", "c", "c_i", "T"):
            actual = getattr(snap_loaded, attr)
            assert actual is not None, f"{attr} must be present after round-trip"
            np.testing.assert_array_equal(getattr(snap_orig, attr), actual, err_msg=attr)

        for attr in ("phis_rates", "antitrapping", "energy_density"):
            orig_val = getattr(snap_orig, attr)
            if orig_val is not None:
                np.testing.assert_array_equal(orig_val, getattr(snap_loaded, attr), err_msg=attr)

        assert snap_loaded.step == snap_orig.step
        assert snap_loaded.t == snap_orig.t
        assert snap_loaded.dt == snap_orig.dt
        assert isinstance(snap_loaded.kernel_args, dict)

    @pytest.mark.unit
    def test_dump_file_is_readable_by_order_parameter_voxel(self, tmp_path: Path) -> None:
        from tipf.debug.field_dumper import DebugSnapshot, _write_npz
        from tiprpo.pre.microstructure.order_parameter_voxel import order_parameter_voxel

        nx, ny, n_phases, n_species = 4, 6, 3, 1
        rng = np.random.default_rng(42)
        phis_raw = rng.random((nx, ny, n_phases), dtype=np.float64)
        phis_raw /= phis_raw.sum(axis=-1, keepdims=True)
        c_raw = rng.random((nx, ny, n_species), dtype=np.float64)

        snap = DebugSnapshot(
            phis=phis_raw,
            c=c_raw,
            c_i=None,
            T=None,
            phis_rates=rng.random((nx, ny, n_phases), dtype=np.float64),
            antitrapping=None,
            energy_density=rng.random((nx, ny), dtype=np.float64),
            step=0,
            t=0.0,
            dt=1e-9,
            kernel_args={"time_step": 1e-9, "number_of_phases": 3},
        )

        out_path = tmp_path / "schema_compat.npz"
        _write_npz(out_path, snap, label="schema_compat_test")
        result = order_parameter_voxel(out_path, fields=("phis", "c"))

        assert result["phis"].dtype == np.float64
        assert result["c"].dtype == np.float64
        np.testing.assert_array_equal(result["phis"], phis_raw)
        np.testing.assert_array_equal(result["c"], c_raw)


class TestCheckpointInspector:
    @pytest.mark.unit
    def test_continuous_handoff_report_stats(self, tmp_path):
        phis = _make_phis_2d(nx=4, ny=3, n_phases=3)
        cont_path = tmp_path / "handoff_continuous.npz"
        dump_continuous_handoff(cont_path, phis, step=5, t=1.0e-8, dt=2.0e-9)

        report = inspect_handoff(cont_path)

        assert report.schema_version == 1
        assert report.shape == phis.shape
        assert report.dtype == str(phis.dtype)
        assert report.min == pytest.approx(float(np.min(phis)), rel=1e-12)
        assert report.max == pytest.approx(float(np.max(phis)), rel=1e-12)
        expected_dev = float(np.max(np.abs(phis.sum(axis=-1) - 1.0)))
        assert report.simplex_deviation == pytest.approx(expected_dev, rel=1e-12)
        assert report.simplex_deviation < 1e-14

    @pytest.mark.unit
    def test_label_handoff_voxel_counts(self, tmp_path):
        phis = _make_phis_2d(nx=4, ny=3, n_phases=3)
        label_path = tmp_path / "handoff_label.npz"
        dump_label_handoff(label_path, phis)

        n_phases = phis.shape[-1]
        report = inspect_label_handoff(label_path, n_phases=n_phases)

        assert np.issubdtype(np.dtype(report.dtype), np.integer)
        assert report.n_phases == n_phases
        assert report.shape == phis.shape[:-1]
        counts_ref = np.bincount(np.argmax(phis, axis=-1).ravel(), minlength=n_phases)
        assert report.voxel_counts == {i: int(counts_ref[i]) for i in range(n_phases)}
