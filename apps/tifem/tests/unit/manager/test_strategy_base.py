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


def _written(directory):
    """Step numbers of the written step directories."""
    return sorted(int(path.name.removeprefix("step_")) for path in directory.glob("step_*"))


def _record_writes(strategy, monkeypatch):
    """Step numbers handed to the output manager, one entry per call."""
    calls = []
    write = strategy._output_mgr.write_step

    def record(step, *args, **kwargs):
        calls.append(step)
        write(step, *args, **kwargs)

    monkeypatch.setattr(strategy._output_mgr, "write_step", record)
    return calls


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

    def test_a_listed_field_that_does_not_exist_is_named_once(self, tmp_path, caplog):
        mgr = OutputManager(
            OutputConfig(directory=tmp_path / "out", format="npz", fields=["stress", "stresss"])
        )
        for step in range(3):
            mgr.write_step(step=step, time=float(step), fields={"stress": np.ones((2, 6))})
        (record,) = [item for item in caplog.records if "output.fields" in item.getMessage()]
        assert "['stresss']" in record.getMessage() and "['stress']" in record.getMessage()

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

    def test_vtu_output_without_a_point_count_is_refused(self, tmp_path):
        """No element is assumed: a mesh that gives no nGP stops the output."""
        mgr = OutputManager(
            OutputConfig(
                directory=tmp_path / "vtu_results",
                frequency=1,
                format="vtu",
                fields=["displacement"],
            )
        )
        mesh = SimpleNamespace(
            X0=np.zeros((8, 3), dtype=np.float32),
            ICON=np.arange(8, dtype=np.int32).reshape(1, 8),
            vtk_cell_types=np.array([12], dtype=np.uint8),
            nGP=None,
        )
        try:
            with pytest.raises(ValueError, match="number of integration points"):
                mgr.write_step(
                    step=0, time=0.0, fields={"displacement": np.zeros((8, 3))}, mesh=mesh, dt=1.0
                )
        finally:
            mgr.close()  # an open writer would keep the process alive


class TestFieldLocations:
    """Where each output field lives, as the dump records it."""

    def test_the_shape_decides_when_it_fits_one_place(self):
        from tifem.Sim_managers.strategies._output_fields import field_locations

        fields = {
            "displacement": np.zeros((12, 3)),
            "stress": np.zeros((2, 8, 6)),
            "q": np.zeros((2, 8)),
            "eroded": np.zeros(2, dtype=np.int8),
            "interface_z": np.zeros(5),
        }
        assert field_locations(fields, 12, 2, 8) == {
            "displacement": "node",
            "stress": "point",
            "q": "point",
            "eroded": "element",
            "interface_z": None,
        }

    def test_the_name_decides_with_as_many_nodes_as_elements(self):
        """120 nodes and 120 wedges of 6 points: a (120, 6) array fits the nodes, the elements
        and the points."""
        from tifem.Sim_managers.strategies._output_fields import field_locations

        fields = {
            "displacement": np.zeros((120, 3)),
            "stress": np.zeros((120, 6, 6)),
            "peeq": np.zeros((120, 6)),
            "p": np.zeros((120, 6)),
            "temperature": np.zeros(120),
            "eroded": np.zeros(120, dtype=np.int8),
            "unknown": np.zeros((120, 6)),
        }
        assert field_locations(fields, 120, 120, 6, point_fields={"p"}) == {
            "displacement": "node",
            "stress": "point",
            "peeq": "point",
            "p": "point",
            "temperature": "node",
            "eroded": "element",
            "unknown": None,
        }

    def test_the_phase_field_names_of_both_modes_are_known(self):
        """12 one-point elements on 12 nodes: a (12, 1) array fits the nodes and the points."""
        from tifem.Sim_managers.strategies._output_fields import field_locations

        nodal = ("phi", "phase_field", "phi_spall", "phi_shear")
        point = ("history", "history_spall", "history_shear")
        fields = {name: np.zeros(12) for name in nodal}
        fields |= {name: np.zeros((12, 1)) for name in point}
        assert field_locations(fields, 12, 12, 1) == {
            **dict.fromkeys(nodal, "node"),
            **dict.fromkeys(point, "point"),
        }

    def test_one_point_per_element_is_the_element(self):
        from tifem.Sim_managers.strategies._output_fields import field_locations

        assert field_locations({"q": np.zeros((4, 1))}, 9, 4, 1) == {"q": "point"}

    def test_the_output_mesh_gives_the_law_state_to_the_points(self):
        from tifem.Sim_managers.strategies.base import SolveStrategyBase

        integrator = SimpleNamespace(state_output_names=lambda: ("p", "alpha"))
        strategy = SimpleNamespace(
            _components=SimpleNamespace(mesh=object()),
            _get_sim=lambda: SimpleNamespace(position=None, ICON=None),
            _mech_op=SimpleNamespace(integrator=integrator),
        )
        view = SolveStrategyBase._get_mesh(strategy)
        assert view.point_fields == {"p", "alpha"}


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
        # frequency=2, steps 0-3 => writes at step 0, 2, and the last step 3
        assert _written(out_dir) == [0, 2, 3]

    @pytest.mark.parametrize(
        ("output", "expected"),
        [
            ({"frequency": 3}, [0, 3]),  # the last step is due anyway: written once
            ({"frequency": 100}, [0, 3]),
            ({"mode": "time_interval", "time_interval": 0.6}, [2, 3]),
            ({"mode": "time_interval", "time_interval": 50.0}, [3]),
        ],
        ids=["due", "frequency", "time_interval", "long_time_interval"],
    )
    def test_the_last_step_is_written_once_on_any_schedule(
        self, minimal_sim_config, monkeypatch, output, expected
    ):
        raw = minimal_sim_config.model_dump(mode="python")
        raw["output"].update(output)
        strategy = ConcreteStrategy(SimConfig.model_validate(raw))
        calls = _record_writes(strategy, monkeypatch)
        strategy.execute()
        out_dir = Path(minimal_sim_config.output.directory)
        assert _written(out_dir) == calls == expected
        last = np.load(out_dir / "step_00000003" / "metadata.npz")
        assert float(last["time"]) == 1.0

    def test_a_requested_stop_writes_the_step_it_stops_at(self, minimal_sim_config):
        class Stopping(ConcreteStrategy):
            def _step(self):
                result = super()._step()
                self._stop_requested = self._step_count == 2
                return result

        strategy = Stopping(minimal_sim_config)
        strategy.execute()
        assert strategy.step_count == 2
        assert _written(Path(minimal_sim_config.output.directory)) == [0, 1]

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


class _CountingIntegrator:
    """An integrator of a GTN card whose search solved some local returns."""

    def __init__(self, searched, jumped):
        self._counts = searched, jumped

    def return_search_counts(self):
        return self._counts


@pytest.mark.parametrize(
    ("ranks", "completed", "words"),
    [
        (1, True, "state of 5 local return(s) that"),
        (2, True, "state of 12 local return(s) that"),
        (2, False, "state of 5 local return(s) in the elements of this rank that"),
    ],
)
def test_the_count_of_searched_gtn_returns_covers_all_ranks(
    minimal_sim_config, caplog, ranks, completed, words
):
    """The ranks add their counts at the end of a run. After a failure they do not wait for each
    other."""
    sums = []

    def total(*values):
        sums.append(values)
        return tuple(float(own + peer) for own, peer in zip(values, (7, 3), strict=True))

    strategy = ConcreteStrategy(minimal_sim_config)
    parts = [SimpleNamespace(integrator=_CountingIntegrator(*c)) for c in ((4, 1), (1, 0))]
    strategy._mech_op = SimpleNamespace(group_operators=(*parts, SimpleNamespace(integrator=None)))
    if ranks > 1:
        strategy.parallel_run = SimpleNamespace(ctx=SimpleNamespace(size=ranks), sum=total)
    with caplog.at_level("INFO"):
        strategy._report_gtn_searches(completed=completed)
    assert words in caplog.text
    assert f"{4 if sums else 1} of them behind a drop" in caplog.text
    assert sums == ([(5, 1)] if ranks > 1 and completed else [])
