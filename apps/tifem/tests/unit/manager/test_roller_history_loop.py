"""The run loop and ``roller_history.csv``: the sampling cadence with the first and last step,
and a failing close that neither skips the rest of the cleanup nor masks the run's error."""

import csv
from types import SimpleNamespace

import numpy as np
import pytest

from tifem.Sim_managers.config.schema import SimConfig
from tifem.Sim_managers.strategies._roller_history import RollerHistoryWriter
from tifem.Sim_managers.strategies.base import SolveStrategyBase, StepResult


class _Rollers:
    """Host stand-in for ``RollerContact``: one roller whose axis point follows the time."""

    names = ("nose",)
    radii = np.array([1.0])

    def __init__(self, strategy):
        self.strategy = strategy
        self.reads = 0

    def history_summary(self):
        self.reads += 1
        t = float(self.strategy._time)
        return {
            "reactions": np.array([[0.0, 0.0, -t]]),
            "max_penetration": np.array([0.0]),
            "n_active": np.array([1]),
            "centres": np.array([[t, 0.0, 0.0]]),
        }

    def loads(self, reactions):
        return -np.asarray(reactions)[:, 2]

    def actuator_load(self, reactions):
        return float(self.loads(reactions).sum())


class _Strategy(SolveStrategyBase):
    def __init__(self, config, every, fail_at=None):
        super().__init__(config, None)
        self.every = every
        self.fail_at = fail_at
        self.rollers = _Rollers(self)

    def initialize(self):
        self.dt = 0.125

    def _step(self):
        if self.fail_at is not None and self._step_count - 1 == self.fail_at:
            raise RuntimeError("the step failed")
        return StepResult(
            step=self._step_count, time=self._time + self._dt, dt=self._dt, converged=True
        )

    def _get_output_fields(self):
        return {"displacement": np.zeros((2, 3))}

    def finalize(self):
        pass

    def _roller_contact(self):
        return self.rollers

    def _roller_history_every(self):
        return self.every


def _config(tmp_path, n_steps):
    return SimConfig.model_validate(
        {
            "name": "loop",
            "mesh": {"file": "mesh.inp", "element_type": "hex8"},
            "physics": {"mechanics": {"analysis_type": "quasi_static"}},
            "materials": [
                {
                    "id": 0,
                    "regions": [1],
                    "type": "Elastic",
                    "Elastic": {"E": 1.0, "nu": 0.3, "rho": 1.0},
                }
            ],
            "boundary_conditions": {"dirichlet": [], "loads": []},
            "solver": {"time": {"total": 1.0, "dt": 0.125, "n_steps": n_steps}},
            "output": {
                "directory": str(tmp_path / "out"),
                "frequency": 1_000_000,
                "fields": ["displacement"],
            },
        }
    )


def _rows(tmp_path):
    with (tmp_path / "out" / "roller_history.csv").open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.mark.parametrize(
    ("every", "n_steps", "written"),
    [(1, 3, ["0", "1", "2"]), (3, 7, ["0", "3", "6"]), (3, 8, ["0", "3", "6", "7"])],
)
def test_cadence_keeps_the_first_and_the_last_step(tmp_path, every, n_steps, written):
    strategy = _Strategy(_config(tmp_path, n_steps), every)
    strategy.execute()
    rows = _rows(tmp_path)
    assert [row["step"] for row in rows] == written
    # Only the written steps were read from the device.
    assert strategy.rollers.reads == len(written)
    # The last row holds the state of the last step.
    assert float(rows[-1]["time"]) == pytest.approx(0.125 * n_steps)
    assert float(rows[-1]["nose_cx"]) == pytest.approx(0.125 * n_steps)


def test_a_second_run_in_a_used_vtu_directory_keeps_its_history(tmp_path):
    """Its first output clears the dump of the first run; the history is open by then."""
    for n_steps in (3, 4):
        config = _config(tmp_path, n_steps)
        config.output.format, config.output.frequency = "vtu", 1
        strategy = _Strategy(config, 1)
        strategy._get_output_fields = lambda: {"displacement": np.zeros((8, 3))}
        strategy._get_mesh = lambda: SimpleNamespace(
            X0=np.arange(24.0).reshape(8, 3),
            ICON=np.arange(8, dtype=np.int32).reshape(1, 8),
            vtk_cell_types=np.array([12], dtype=np.uint8),
            nGP=8,
        )
        strategy.execute()
        assert (tmp_path / "out" / "manifest.json").is_file()
        assert [row["step"] for row in _rows(tmp_path)] == [str(n) for n in range(n_steps)]


@pytest.mark.parametrize(
    ("every", "n_steps", "checkpoint", "before", "after"),
    [
        (1, 4, 2, ["0", "1", "2"], ["0", "1", "2", "3"]),
        # The cadence skips the last step; a restart from its checkpoint takes no step.
        (3, 8, 7, ["0", "3", "6", "7"], ["0", "3", "6", "7"]),
        # A checkpoint between two samples adds no row.
        (3, 8, 4, ["0", "3"], ["0", "3", "6", "7"]),
    ],
)
def test_the_rows_up_to_a_checkpoint_are_in_the_file_when_it_is_published(
    tmp_path, every, n_steps, checkpoint, before, after
):
    """A process killed after the checkpoint loses none of them."""
    strategy = _Strategy(_config(tmp_path, n_steps), every)
    found = []
    strategy._checkpoint_fields = object()
    strategy._checkpoint_mgr = SimpleNamespace(
        restart_requested=False,
        set_aside_later=lambda step: None,
        should_save=lambda step: step == checkpoint,
        save=lambda *args, **kwargs: found.append([row["step"] for row in _rows(tmp_path)]),
    )
    strategy.execute()
    assert found == [before]
    assert [row["step"] for row in _rows(tmp_path)] == after


def _failing_close(monkeypatch):
    """``close`` writes and closes the file, then fails as a full disk would."""
    original = RollerHistoryWriter.close

    def close(self):
        original(self)
        raise OSError("disk full")

    monkeypatch.setattr(RollerHistoryWriter, "close", close)


def _watch_output_close(strategy):
    closed = SimpleNamespace(output=False)
    original = strategy._output_mgr.close

    def close():
        closed.output = True
        original()

    strategy._output_mgr.close = close
    return closed


def test_a_close_error_after_a_good_run_is_raised_after_the_cleanup(tmp_path, monkeypatch):
    _failing_close(monkeypatch)
    strategy = _Strategy(_config(tmp_path, 2), 1)
    closed = _watch_output_close(strategy)
    with pytest.raises(OSError, match="disk full"):
        strategy.execute()
    assert closed.output


def test_a_close_error_does_not_mask_the_run_error(tmp_path, monkeypatch):
    _failing_close(monkeypatch)
    strategy = _Strategy(_config(tmp_path, 4), 1, fail_at=2)
    closed = _watch_output_close(strategy)
    with pytest.raises(RuntimeError, match="the step failed"):
        strategy.execute()
    assert closed.output
    assert [row["step"] for row in _rows(tmp_path)] == ["0", "1"]


@pytest.mark.parametrize("fail_at", [None, 2])
def test_a_failed_write_found_at_the_end_fails_a_good_run_and_masks_no_error(tmp_path, fail_at):
    strategy = _Strategy(_config(tmp_path, 4), 1, fail_at=fail_at)

    def close():
        raise RuntimeError("the last write failed")

    strategy._output_mgr.close = close
    message = "the last write failed" if fail_at is None else "the step failed"
    with pytest.raises(RuntimeError, match=message):
        strategy.execute()
