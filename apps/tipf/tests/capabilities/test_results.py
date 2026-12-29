"""Run summaries: phase fractions, the drift of a species, and what is said about a bad run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from nw_capabilities.contracts import SUMMARIZE_RUN_OPERATION_ID, OperationRequest
from tipf.capabilities.operations import invoke_tipf_operation
from tipf.capabilities.results import STATUS_FILE, ResultsError, summarize_run


def _run(folder: Path, steps: dict[int, dict[str, np.ndarray]], *, done: bool = True) -> Path:
    config = {
        "name": "grains",
        "grid": {"dims": 2},
        "physics": {"model": "multiphase"},
        "output": {"directory": "results", "format": "npz"},
    }
    (folder / "config.yaml").write_text(yaml.safe_dump(config))
    output = folder / "results/grains"
    output.mkdir(parents=True)
    for step, fields in steps.items():
        np.savez(output / f"grains_t{step:06d}.npz", **fields)
    np.savez(output / "handoff_label.npz", phase=np.zeros((4, 4), dtype=np.int32))
    if done:
        (folder / STATUS_FILE).write_text('{"completed": true}')
    return folder


def _phases(first: float, second: float) -> np.ndarray:
    """A quarter of the domain with ``first`` of phase 1, half of it with ``second`` of 2."""
    phis = np.zeros((4, 4, 2))
    phis[0, :, 0] = first
    phis[2:, :, 1] = second
    return phis


def _tables(folder: Path) -> dict[str, list[dict[str, Any]]]:
    return {
        table.title: [
            dict(zip([column.label for column in table.columns], row, strict=True))
            for row in table.rows
        ]
        for table in summarize_run(folder).tables
    }


def test_fractions_interface_and_drift(tmp_path: Path) -> None:
    start = {"phis": _phases(1.0, 1.0), "c": np.full((4, 4, 1), 0.2)}
    end = {"phis": _phases(0.5, 1.0), "c": np.full((4, 4, 1), 0.21)}
    folder = _run(tmp_path, {0: start, 10: end})
    summary = summarize_run(folder)
    assert summary.output == {"steps": [0, 10], "finished": True} and not summary.diagnostics
    tables = _tables(folder)
    first, last = next(rows for title, rows in tables.items() if title.startswith("Phase"))
    assert [first[f"mean phase {index}"] for index in range(3)] == [0.25, 0.25, 0.5]
    assert last["mean phase 1"] == 0.125 and last["highest phase 0"] == 1.0
    shares = [list(row.values())[1] for row in tables["Share of the points in an interface"]]
    assert shares == [0.0, 0.25]
    (drift,) = tables["Change of the mean concentration from step 0 to 10"]
    assert drift["change"] == pytest.approx(0.01) and drift["relative"] == pytest.approx(0.05)


def test_a_bad_run_is_named(tmp_path: Path) -> None:
    high = tmp_path / "high"
    high.mkdir()
    summary = summarize_run(_run(high, {0: {"phis": _phases(1.3, 1.0)}}, done=False))
    codes = [note.code.rpartition(".")[2] for note in summary.diagnostics]
    assert codes == ["unfinished", "phase_out_of_range"] and "1.3" not in codes
    broken = tmp_path / "broken"
    broken.mkdir()
    summary = summarize_run(_run(broken, {0: {"phis": _phases(float("nan"), 1.0)}}))
    assert [note.code for note in summary.diagnostics] == ["tipf.results.not_finite"]
    json.dumps([table.model_dump(mode="json") for table in summary.tables], allow_nan=False)


def test_the_operation_answers_and_refuses(tmp_path: Path) -> None:
    inside = tmp_path / "run"
    inside.mkdir()
    _run(inside, {0: {"phis": _phases(1.0, 1.0)}})

    def invoke(path: Path):
        return invoke_tipf_operation(
            OperationRequest(
                app_id="tipf", operation_id=SUMMARIZE_RUN_OPERATION_ID, input={"path": str(path)}
            ),
            repository_root=inside,
        )

    assert invoke(inside).ok
    outside = invoke(tmp_path)
    assert outside.error is not None and outside.error.code == "tipf.resource.outside_root"
    (inside / "config.yaml").unlink()
    assert not invoke(inside).ok
    with pytest.raises(ResultsError):
        summarize_run(inside)


def test_a_damaged_step_is_named(tmp_path: Path) -> None:
    folder = _run(tmp_path, {0: {"phis": _phases(1.0, 1.0)}, 5: {"phis": _phases(1.0, 1.0)}})
    file = folder / "results/grains/grains_t000005.npz"
    for content in (b"", file.read_bytes()[:200], b"not an archive"):
        file.write_bytes(content)
        with pytest.raises(ResultsError, match=r"grains_t000005\.npz is damaged"):
            summarize_run(folder)


def test_a_run_that_stood_still_or_did_not_write_its_end_is_told(tmp_path: Path) -> None:
    fields = {"phis": _phases(1.0, 1.0)}
    folder = _run(tmp_path, {0: fields, 100: fields})
    config = yaml.safe_load((folder / "config.yaml").read_text())
    config["time"] = {"n_steps": 150}
    (folder / "config.yaml").write_text(yaml.safe_dump(config))
    codes = [note.code.rpartition(".")[2] for note in summarize_run(folder).diagnostics]
    assert codes == ["nothing_moved", "end_not_written"]
