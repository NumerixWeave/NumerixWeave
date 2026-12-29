"""``roller_history.csv``: rows of accepted steps, the held row, limit-point tags, the warning."""

import csv
import logging
from types import SimpleNamespace

import numpy as np
import pytest

from tifem.Sim_managers.strategies._csv_resume import kept_csv_rows
from tifem.Sim_managers.strategies._roller_history import (
    RollerHistoryWriter,
    roller_history_fields,
)

_RADIUS = 2.0


def _rollers():
    return SimpleNamespace(names=("nose", "support"), radii=np.array([_RADIUS, _RADIUS]))


def _snapshot(load, penetration=0.0):
    return {
        "reactions": np.array([[0.0, 0.0, -load], [0.0, 0.0, load]]),
        "loads": np.array([load, load]),
        "P": load,
        "diagnostics": {
            "n_active": np.array([2, 1]),
            "max_penetration": np.array([penetration, 0.0]),
            "axis_hits": np.array([0, 0]),
            "min_gap": np.array([-penetration, 0.0]),
        },
        "centres": np.array([[0.0, 0.0, 3.0], [-4.0, 0.0, -2.0]]),
    }


def _resumed(path, rollers, until):
    """The writer of a run restarted at the time ``until``."""
    with kept_csv_rows([(path, roller_history_fields(rollers), "time", until)]) as kept:
        pass
    return RollerHistoryWriter(path, rollers, append=path in kept)


def _rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def test_rows_are_held_one_step_and_the_last_is_written_on_close(tmp_path):
    path = tmp_path / "out" / "roller_history.csv"
    writer = RollerHistoryWriter(path, _rollers())
    writer.write(step=0, time=0.1, lam=None, snapshot=_snapshot(1.0))
    assert _rows(path) == []  # header only
    writer.write(step=1, time=0.2, lam=None, snapshot=_snapshot(2.0))
    assert writer._pending["step"] == 1  # step 0 is written (buffered), step 1 held
    writer.close()
    rows = _rows(path)
    assert [row["step"] for row in rows] == ["0", "1"]
    assert rows[1]["P"] == "2.0"
    assert rows[1]["nose_Fz"] == "-2.0"
    assert rows[1]["support_n_active"] == "1"
    assert rows[0]["lam"] == ""
    writer.close()  # a second close does nothing


def test_a_limit_point_tags_the_previous_row(tmp_path):
    """The tangent sign changes one step after the limit point, whose row is still held."""
    path = tmp_path / "roller_history.csv"
    writer = RollerHistoryWriter(path, _rollers())
    writer.write(step=0, time=1.0, lam=0.1, snapshot=_snapshot(1.0))
    writer.write(step=1, time=2.0, lam=0.2, snapshot=_snapshot(3.0))
    # Step 2 detects that step 1 was the limit point.
    writer.mark_limit_point()
    writer.write(step=2, time=3.0, lam=0.19, snapshot=_snapshot(2.5), turning=["load"])
    writer.close()
    rows = _rows(path)
    assert [row["limit_point"] for row in rows] == ["", "True", ""]
    assert rows[2]["turning"] == "['load']"
    assert rows[2]["lam"] == "0.19"


def test_a_commit_puts_the_held_row_in_the_file_except_on_a_path(tmp_path):
    """The row of a path step may still get its limit-point tag, so it stays held."""
    for name, lam, written in (("time", None, ["0", "1"]), ("path", 0.1, ["0"])):
        path = tmp_path / name / "roller_history.csv"
        writer = RollerHistoryWriter(path, _rollers())
        for step in range(2):
            writer.write(step=step, time=float(step), lam=lam, snapshot=_snapshot(1.0))
        assert _rows(path) == []
        writer.commit()
        assert [row["step"] for row in _rows(path)] == written
        writer.mark_limit_point()
        writer.close()
        rows = _rows(path)
        assert [row["step"] for row in rows] == ["0", "1"]
        assert rows[1]["limit_point"] == ("True" if name == "path" else "")


def test_a_failed_run_keeps_its_accepted_rows(tmp_path):
    path = tmp_path / "roller_history.csv"
    writer = RollerHistoryWriter(path, _rollers())
    try:
        writer.write(step=0, time=1.0, lam=None, snapshot=_snapshot(1.0))
        raise RuntimeError("the next step failed")
    except RuntimeError:
        pass
    finally:
        writer.close()
    assert [row["step"] for row in _rows(path)] == ["0"]


def test_a_restart_appends_without_a_second_header(tmp_path):
    path = tmp_path / "roller_history.csv"
    first = RollerHistoryWriter(path, _rollers())
    first.write(step=0, time=1.0, lam=None, snapshot=_snapshot(1.0))
    first.close()
    second = _resumed(path, _rollers(), 1.0)
    second.write(step=1, time=2.0, lam=None, snapshot=_snapshot(2.0))
    second.close()
    assert [row["step"] for row in _rows(path)] == ["0", "1"]


def test_a_restart_drops_the_rows_after_its_checkpoint(tmp_path):
    path = tmp_path / "roller_history.csv"
    first = RollerHistoryWriter(path, _rollers())
    for step in range(4):
        first.write(step=step, time=0.1 * (step + 1), lam=None, snapshot=_snapshot(1.0))
    first.close()
    kept = path.read_text(encoding="utf-8").splitlines()[:3]
    with path.open("a", encoding="utf-8") as handle:
        handle.write("4,0.0")  # a row cut off by a killed run
    second = _resumed(path, _rollers(), 0.1 * 2)
    assert path.read_text(encoding="utf-8").splitlines() == kept
    second.write(step=2, time=0.25, lam=None, snapshot=_snapshot(2.0))
    second.close()
    assert [row["time"] for row in _rows(path)] == ["0.1", "0.2", "0.25"]


def test_a_restart_with_other_rollers_starts_a_new_file(tmp_path, caplog):
    """Appending rows of other columns under the old header would corrupt the file."""
    path = tmp_path / "roller_history.csv"
    first = RollerHistoryWriter(path, _rollers())
    first.write(step=0, time=1.0, lam=None, snapshot=_snapshot(1.0))
    first.close()
    other = SimpleNamespace(names=("nose", "anvil"), radii=np.array([_RADIUS, _RADIUS]))
    with caplog.at_level(logging.WARNING):
        second = _resumed(path, other, 1.0)
    second.write(step=1, time=2.0, lam=None, snapshot=_snapshot(2.0))
    second.close()
    rows = _rows(path)
    assert [row["step"] for row in rows] == ["1"]
    assert "anvil_Fz" in rows[0]
    assert any("other columns" in r.getMessage() for r in caplog.records)


def test_rows_are_flushed_periodically(tmp_path, monkeypatch):
    import tifem.Sim_managers.strategies._roller_history as history

    monkeypatch.setattr(history, "FLUSH_EVERY", 3)
    path = tmp_path / "roller_history.csv"
    writer = RollerHistoryWriter(path, _rollers())
    for step in range(3):
        writer.write(step=step, time=float(step), lam=None, snapshot=_snapshot(1.0))
    assert _rows(path) == []  # two rows written, not yet flushed
    writer.write(step=3, time=3.0, lam=None, snapshot=_snapshot(1.0))
    assert [row["step"] for row in _rows(path)] == ["0", "1", "2"]
    writer.close()
    assert [row["step"] for row in _rows(path)] == ["0", "1", "2", "3"]


def test_close_closes_the_file_when_the_held_row_fails(tmp_path):
    writer = RollerHistoryWriter(tmp_path / "roller_history.csv", _rollers())
    handle = writer._handle
    writer.write(step=0, time=1.0, lam=None, snapshot=_snapshot(1.0))

    def fail(_row):
        raise OSError("disk full")

    writer._writer.writerow = fail
    with pytest.raises(OSError, match="disk full"):
        writer.close()
    assert handle.closed
    writer.close()  # a second close does nothing


def test_penetration_above_two_percent_of_the_radius_warns_once(tmp_path, caplog):
    writer = RollerHistoryWriter(tmp_path / "roller_history.csv", _rollers())
    with caplog.at_level(logging.WARNING):
        writer.write(step=0, time=1.0, lam=None, snapshot=_snapshot(1.0, 0.01 * _RADIUS))
        assert not caplog.records
        writer.write(step=1, time=2.0, lam=None, snapshot=_snapshot(1.0, 0.03 * _RADIUS))
        writer.write(step=2, time=3.0, lam=None, snapshot=_snapshot(1.0, 0.04 * _RADIUS))
    writer.close()
    warnings = [r for r in caplog.records if "penetration" in r.getMessage()]
    assert len(warnings) == 1
    assert "'nose'" in warnings[0].getMessage()
