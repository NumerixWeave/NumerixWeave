"""SolveStrategyBase runs the initialize/step/finalize loop with per-step diagnostics CSV;
OutputManager gates and writes step outputs; check_fields_finite rejects NaN/Inf fields."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tifem.Sim_managers.config.schema import OutputConfig, SimConfig
from tifem.Sim_managers.strategies.base import (
    OutputManager,
    SolveStrategyBase,
    StepResult,
    check_fields_finite,
)


@pytest.fixture
def output_config(tmp_path):
    return OutputConfig(
        directory=tmp_path / "results",
        frequency=2,
        format="vtu",
        fields=["displacement", "stress"],
    )


@pytest.fixture
def minimal_sim_config(tmp_path):
    return SimConfig.model_validate(
        {
            "name": "test",
            "mesh": {"file": "mesh.inp", "element_type": "hex8"},
            "physics": {"mechanics": {"analysis_type": "quasi_static"}},
            "materials": [
                {
                    "id": 0,
                    "regions": [1],
                    "type": "Elastic",
                    "Elastic": {"E": 210000, "nu": 0.3, "rho": 7850},
                }
            ],
            "boundary_conditions": {"dirichlet": [], "loads": []},
            "solver": {"time": {"total": 1.0, "dt": 0.25}},
            "output": {
                "directory": str(tmp_path / "out"),
                "frequency": 2,
                "fields": ["displacement"],
            },
        }
    )


class ConcreteStrategy(SolveStrategyBase):
    def __init__(self, config, components=None):
        super().__init__(config, components)
        self._initialized = False
        self._finalized = False

    def initialize(self):
        self._initialized = True
        self.dt = (
            self._config.solver.time.dt if isinstance(self._config.solver.time.dt, float) else 0.25
        )

    def _step(self):
        new_time = self._time + self._dt
        return StepResult(
            step=self._step_count,
            time=new_time,
            dt=self._dt,
            converged=True,
        )

    def _get_output_fields(self):
        return {"displacement": np.zeros((10, 3))}

    def finalize(self):
        self._finalized = True


class TestOutputManager:
    def test_frequency_gating(self, output_config):
        mgr = OutputManager(output_config)
        assert mgr.should_write(0) is True
        assert mgr.should_write(1) is False
        assert mgr.should_write(2) is True
        assert mgr.should_write(3) is False

    def test_time_interval_gating(self, tmp_path):
        mgr = OutputManager(
            OutputConfig(
                directory=tmp_path / "interval_results",
                mode="time_interval",
                time_interval=0.25,
                fields=["displacement"],
            )
        )

        mgr.write_step(step=0, time=0.10, fields={"displacement": np.ones((2, 3))})
        assert not (mgr.directory / "step_00000000").exists()

        mgr.write_step(step=1, time=0.25, fields={"displacement": np.ones((2, 3))})
        assert (mgr.directory / "step_00000001").exists()

        mgr.write_step(step=2, time=0.49, fields={"displacement": np.ones((2, 3))})
        assert not (mgr.directory / "step_00000002").exists()

        mgr.write_step(step=3, time=0.50, fields={"displacement": np.ones((2, 3))})
        assert (mgr.directory / "step_00000003").exists()

    def test_write_step_writes_listed_fields_and_metadata(self, output_config):
        mgr = OutputManager(output_config)
        displacement = np.random.rand(10, 3)
        fields = {
            "displacement": displacement,
            "stress": np.ones((10, 6)),
            "strain": np.ones((10, 6)),
        }
        mgr.write_step(step=0, time=0.0, fields=fields, dt=0.125)
        mgr.write_step(step=1, time=0.1, fields=fields)

        step_dir = mgr.directory / "step_00000000"
        np.testing.assert_array_equal(np.load(step_dir / "displacement.npy"), displacement)
        assert (step_dir / "stress.npy").exists()
        assert not (step_dir / "strain.npy").exists()
        meta = np.load(step_dir / "metadata.npz")
        assert float(meta["step"]) == pytest.approx(0.0)
        assert float(meta["time"]) == pytest.approx(0.0)
        assert float(meta["dt"]) == pytest.approx(0.125)
        assert not (mgr.directory / "step_00000001").exists()

    def test_vtu_manifest_uses_mesh_ngp(self, tmp_path):
        mgr = OutputManager(
            OutputConfig(
                directory=tmp_path / "vtu_results",
                frequency=1,
                format="vtu",
                fields=["displacement"],
            )
        )

        class _Field:
            def __init__(self, arr):
                self._arr = np.asarray(arr)

            def to_numpy(self):
                return self._arr

        mesh = SimpleNamespace(
            X0=_Field(
                np.array(
                    [
                        [0.0, 0.0, 0.0],
                        [1.0, 0.0, 0.0],
                        [1.0, 1.0, 0.0],
                        [0.0, 1.0, 0.0],
                        [0.0, 0.0, 1.0],
                        [1.0, 0.0, 1.0],
                        [1.0, 1.0, 1.0],
                        [0.0, 1.0, 1.0],
                    ],
                    dtype=np.float32,
                )
            ),
            ICON=_Field(np.array([[0, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int32)),
            vtk_cell_types=np.array([12], dtype=np.uint8),
            nGP=1,
        )

        mgr.write_step(
            step=0,
            time=0.0,
            fields={"displacement": np.zeros((8, 3), dtype=np.float32)},
            mesh=mesh,
            dt=1.0e-7,
        )
        mgr.close()

        with open(mgr.directory / "manifest.json", encoding="utf-8") as handle:
            manifest = json.load(handle)

        assert manifest["nGP"] == 1


class TestCheckFieldsFinite:
    def test_clean_fields_pass(self):
        check_fields_finite({"u": np.ones(10), "v": np.zeros(10)}, step=0)

    @pytest.mark.parametrize("bad, label", [(np.nan, "NaN"), (np.inf, "Inf")])
    def test_non_finite_value_names_step_and_field(self, bad, label):
        with pytest.raises(RuntimeError, match=label) as exc_info:
            check_fields_finite({"stress": np.array([1.0, bad, 3.0])}, step=42)
        assert "step 42" in str(exc_info.value)
        assert "stress" in str(exc_info.value)

    def test_only_named_fields_are_checked(self):
        fields = {"u": np.ones(10), "bad": np.array([np.nan])}
        check_fields_finite(fields, step=0, field_names=["u", "nonexistent"])


class TestSolveStrategyBase:
    def test_execute_runs_correct_steps(self, minimal_sim_config):
        strategy = ConcreteStrategy(minimal_sim_config)
        strategy.execute()
        # total=1.0, dt=0.25 => 4 steps
        assert strategy._initialized is True
        assert strategy._finalized is True
        assert strategy.step_count == 4

    def test_progress_line_logs_the_first_step_then_on_the_wall_clock(
        self, minimal_sim_config, caplog, monkeypatch
    ):
        # A long run must say where it is: the first step (JIT included), then one line per
        # _PROGRESS_INTERVAL_S of wall time (a long GPU run once logged nothing for 11 h 45 min).
        import tifem.Sim_managers.strategies.base as base_mod

        clock = iter([0.0, 5.0, 10.0, 75.0, 80.0])
        monkeypatch.setattr(base_mod, "_wall_clock", lambda: next(clock))
        strategy = ConcreteStrategy(minimal_sim_config)
        with caplog.at_level("INFO", logger=base_mod.logger.name):
            strategy.execute()
        lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("step ")]
        # wall 0 at the start; steps 0-3 end at 5, 10, 75, 80 s: lines after steps 0 and 2.
        assert len(lines) == 2
        assert lines[0].startswith("step 0: t = 2.500000e-01 / 1.000000e+00 s, dt = 2.5000e-01 s")
        assert "(5 s/step over 1)" in lines[0]
        assert lines[1].startswith("step 2: t = 7.500000e-01")
        assert "wall 75.0 s (35 s/step over 2)" in lines[1]

    def test_dt_must_be_positive(self, minimal_sim_config):
        strategy = ConcreteStrategy(minimal_sim_config)
        with pytest.raises(ValueError, match="positive"):
            strategy.dt = -0.1

    def test_output_written_at_frequency(self, minimal_sim_config):
        strategy = ConcreteStrategy(minimal_sim_config)
        strategy.execute()
        out_dir = Path(minimal_sim_config.output.directory)
        # frequency=2, steps 0-3 => writes at step 0, 2
        assert (out_dir / "step_00000000").exists()
        assert not (out_dir / "step_00000001").exists()
        assert (out_dir / "step_00000002").exists()
        assert not (out_dir / "step_00000003").exists()

    def test_step_diagnostics_csv_written(self, minimal_sim_config, tmp_path):
        cfg_dict = minimal_sim_config.model_dump(mode="python")
        diag_path = tmp_path / "step_diagnostics.csv"
        cfg_dict["debug"] = {"step_diagnostics_csv": diag_path}
        config = SimConfig.model_validate(cfg_dict)

        strategy = ConcreteStrategy(config)
        strategy.execute()

        assert diag_path.exists()
        rows = diag_path.read_text(encoding="utf-8").strip().splitlines()
        assert rows[0] == (
            "step,time,dt,wrote_output,converged,iterations,residual_norm,"
            "vz_min,vz_max,von_mises_min,von_mises_max"
        )
        assert len(rows) == 5  # header + 4 steps
        assert rows[1].startswith("1,0.25,0.25,True,True,0,0.0")
        assert rows[2].startswith("2,0.5,0.25,False,True,0,0.0")
        assert rows[1].endswith(",nan,nan,nan,nan")
        assert rows[2].endswith(",nan,nan,nan,nan")

    def test_coerce_csv_path_rejects_non_paths(self):
        """Only str/Path values name a CSV; anything else (e.g. an auto-vivified mock) is none."""
        from unittest.mock import MagicMock

        coerce = SolveStrategyBase._coerce_csv_path

        # Genuine path-likes round-trip to a Path.
        assert coerce("results/diag.csv") == Path("results/diag.csv")
        assert coerce(Path("results/diag.csv")) == Path("results/diag.csv")

        # Unset / empty / non-path values yield None (writer no-ops).
        assert coerce(None) is None
        assert coerce("") is None
        assert coerce(MagicMock()) is None
        assert coerce(MagicMock().debug.step_diagnostics_csv) is None
        assert coerce(123) is None

    def test_step_diagnostics_no_stray_files_with_mock_sim(
        self, minimal_sim_config, tmp_path, monkeypatch
    ):
        """A MagicMock sim's auto-vivified ``debug.step_diagnostics_csv`` creates no file."""
        from unittest.mock import MagicMock

        # Run inside an isolated cwd so any stray file is easy to detect.
        monkeypatch.chdir(tmp_path)

        class MockSimStrategy(ConcreteStrategy):
            def _get_sim(self):
                return MagicMock()  # no .debug configured

        strategy = MockSimStrategy(minimal_sim_config)
        strategy.execute()

        stray = list(tmp_path.glob("<MagicMock*"))
        assert stray == [], f"diagnostics writer created stray files: {stray}"
        # And the writer correctly treated the mock as "no CSV requested".
        assert strategy._step_diag_path is None
        assert strategy._step_diag_writer is None
