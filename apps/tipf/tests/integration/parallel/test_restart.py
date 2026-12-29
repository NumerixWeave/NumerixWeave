"""A stopped and resumed TiPF run against the uninterrupted one, bit for bit.

Compared are the result of every step after the stop (time, step size, iterations and
residuals of the solves), the state at the end, and every file of the output folder: the dumps
from before the stop, the ones after it, their manifest and time series, the diagnostics and
the handoff archives. Serial and on R = 1, 2, 3 loopback ranks with uneven slabs.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from tipf_restart_programs import (
    CASES,
    CUT,
    STEPS,
    rank_folders,
    rank_go_back,
    rank_other_frequency,
    rank_other_run,
    rank_record_fails,
    rank_refused,
    rank_serial_then_slab,
    rank_stop_and_resume,
    rank_write,
)
from tipf_slab_programs import ti_init_kwargs

from tidist.testing import run_ranks

F64 = [case for case in CASES if not case.endswith("_f32")]
F32 = [case for case in CASES if case.endswith("_f32")]
#: One case per strategy and model, among them the solver that starts from its last solution.
SOME = ["binary_imex_gmres", "binary_implicit_gmres", "kks_explicit", "kks_implicit_subcycled"]

#: Written anew by every run with facts of that run: options, timings, buffers, the export.
_RUN_RECORDS = ("run_metadata.json", "handoff_manifest.json", "parallel_rank")


def _run(ranks: int, program: Any, *args: Any, precision: str = "f64") -> list[Any]:
    kwargs = ti_init_kwargs(precision)
    # The ranks compile the kernels of every case in one start, which takes long on a busy host.
    return run_ranks(ranks, program, *args, ti_init_kwargs=kwargs, timeout=3000)


def _output(directory: str) -> dict[str, Any]:
    """Every output file by name: the arrays of an archive, the bytes of any other file."""
    root = Path(directory)
    out: dict[str, Any] = {}
    for path in sorted(root.rglob("*")):
        name = str(path.relative_to(root))
        if not path.is_file() or name.startswith(("checkpoints", *_RUN_RECORDS)):
            continue
        if path.suffix == ".npz":
            with np.load(path) as archive:
                out[name] = {k: (archive[k].shape, archive[k].tobytes()) for k in archive.files}
        else:
            out[name] = path.read_bytes()
    return out


def _assert_same(result: dict[str, Any], case: str, *, output: bool = True) -> None:
    whole, resumed = result["whole"], result["resumed"]
    assert len(whole["steps"]) == STEPS
    assert resumed["steps"] == whole["steps"][CUT:], case
    for name, value in whole["state"].items():
        assert resumed["state"][name].tobytes() == value.tobytes(), (case, name)
    if output:
        expected, got = _output(whole["directory"]), _output(resumed["directory"])
        assert sorted(got) == sorted(expected), case
        for name, value in expected.items():
            assert got[name] == value, (case, name)


@pytest.mark.parametrize(
    ("ranks", "cases", "precision"),
    [
        pytest.param(1, SOME, "f64", id="1-f64"),
        pytest.param(2, SOME, "f64", id="2-f64"),
        pytest.param(3, F64, "f64", id="3-f64"),
        pytest.param(3, F32, "f32", id="3-f32"),
    ],
)
def test_resumed_slab_run_has_the_bits_of_the_whole_run(
    ranks: int, cases: list[str], precision: str, tmp_path: Path
) -> None:
    results = _run(ranks, rank_stop_and_resume, cases, str(tmp_path), precision=precision)
    for result in results:
        for case in cases:
            _assert_same(result[case], case)


@pytest.mark.parametrize(("cases", "precision"), [(F64, "f64"), (F32, "f32")], ids=["f64", "f32"])
def test_resumed_serial_run_has_the_bits_of_the_whole_run(
    cases: list[str], precision: str, tmp_path: Path
) -> None:
    (result,) = _run(1, rank_stop_and_resume, cases, str(tmp_path), True, precision=precision)
    for case in cases:
        _assert_same(result[case], case)


@pytest.mark.parametrize("serial", [True, False], ids=["serial", "x_slab"])
def test_resume_replaces_the_later_dumps_of_a_run_that_went_on(
    serial: bool, tmp_path: Path
) -> None:
    """The first run went on past the checkpoint; its VTI files and time series are continued."""
    case = "kks_explicit"
    args = ([case], str(tmp_path), serial, STEPS, "vti")
    for result in _run(1 if serial else 2, rank_stop_and_resume, *args):
        _assert_same(result[case], case)
    series = next((tmp_path / case / "split").rglob("*.pvd")).read_text()
    assert series.count("<DataSet") == 2


def test_a_serial_checkpoint_continues_on_one_slab(tmp_path: Path) -> None:
    (result,) = _run(1, rank_serial_then_slab, "kks_explicit", str(tmp_path))
    _assert_same(result, "kks_explicit", output=False)


@pytest.fixture(scope="module")
def written(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    """A run on two ranks with checkpoints of 2 and 3 steps: its root and checkpoint folder."""
    root = tmp_path_factory.mktemp("written")
    directory = _run(2, rank_write, "binary_explicit", str(root))[0]
    folder = Path(directory) / "checkpoints"
    assert sorted(p.name for p in folder.glob("*.json")) == [
        "step_00000002.json",
        "step_00000003.json",
    ]
    return root, str(folder)


@pytest.mark.parametrize(
    ("ranks", "changes", "expected"),
    [
        (3, {}, "was written by 2 rank(s) and this run has 3"),
        (2, {"time": {"dt": 1.0e9}}, "config.time is not that of this run"),
        (2, {"n_steps": 3}, "has 3 completed steps and time.n_steps is 3"),
        (2, {"restart": {"restart_step": 1}}, "no checkpoint of step 1"),
        (2, {"file_format": "vti"}, "output_format is 'npz' there and 'vti' in this run"),
        (2, {"fields": ["T"]}, "cannot be continued: fields is {'phis'"),
    ],
    ids=["ranks", "dt", "nothing left", "pruned", "dump format", "dump fields"],
)
def test_a_checkpoint_that_does_not_fit_is_refused_and_the_output_stays(
    ranks: int, changes: dict[str, Any], expected: str, written: tuple[Path, str]
) -> None:
    root, folder = written
    results = _run(ranks, rank_refused, "binary_explicit", str(root), folder, changes)
    assert all(result["error"] == results[0]["error"] for result in results)
    kind, message = results[0]["error"]
    assert kind == ("ValueError" if {"file_format", "fields"} & set(changes) else "CheckpointError")
    assert expected in message
    assert all(result["untouched"] for result in results)


def test_the_dumps_are_checked_before_the_checkpoint_is_loaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A run that cannot continue the dumps is refused with its own state still in place."""
    from tipf.Sim_managers.unified_manager import UnifiedSimManager

    calls: list[str] = []

    def refuse(completed: int) -> None:
        calls.append(f"plan {completed}")
        raise ValueError("other dumps")

    checkpoint = SimpleNamespace(
        open=lambda: calls.append("open") or CUT, load=lambda: calls.append("load")
    )
    manager = object.__new__(UnifiedSimManager)
    manager.cfg = SimpleNamespace(restart=SimpleNamespace(restart_from=Path("checkpoints")))
    manager._viz_output_manager = SimpleNamespace(plan_resume=refuse)
    monkeypatch.setattr(manager, "_run_checkpoint", lambda: checkpoint)
    with pytest.raises(ValueError, match="other dumps"):
        manager.run()
    assert calls == ["open", f"plan {CUT}"]


@pytest.mark.parametrize("serial", [True, False], ids=["serial", "x_slab"])
def test_the_latest_checkpoint_is_never_one_of_an_abandoned_run(
    serial: bool, tmp_path: Path
) -> None:
    for result in _run(1 if serial else 2, rank_go_back, str(tmp_path), serial):
        names = [name for name in result["found"] if "abandoned" not in name]
        assert names == ["step_00000001.json", "step_00000002.json"]
        assert len(result["found"]) == len(names) + 3  # the steps 2, 3 and 4 of the first run
        assert result["steps"] == result["whole"][2:]


@pytest.mark.parametrize("serial", [True, False], ids=["serial", "x_slab"])
def test_only_checkpoints_that_the_run_replaces_are_set_aside(serial: bool, tmp_path: Path) -> None:
    steps = [f"step_{step:08d}" for step in (1, 2, 3)]
    for found in _run(1 if serial else 2, rank_folders, str(tmp_path), serial):
        for case in ("copied", "read", "written", "no checkpoints"):
            assert found[case] == [f"{step}.json" for step in steps], case
        current = [name for name in found["new run"] if "abandoned" not in name]
        aside = [name.split(".")[0] for name in found["new run"] if "abandoned" in name]
        assert current == ["step_00000001.json"] and aside == steps


@pytest.mark.parametrize("recorded", [True, False], ids=["manifest", "staged steps"])
def test_a_serial_restart_with_another_frequency_keeps_the_earlier_dumps(
    recorded: bool, tmp_path: Path
) -> None:
    (series,) = _run(1, rank_other_frequency, str(tmp_path), recorded)
    # Dumps of every step up to the checkpoint of two steps, then of every fourth step.
    assert [name[-11:] for name in series] == ["t000000.vti", "t000001.vti", "t000004.vti"]


@pytest.mark.parametrize("recorded", [True, False], ids=["recorded", "no record"])
@pytest.mark.parametrize("serial", [True, False], ids=["serial", "x_slab"])
def test_the_output_folder_of_another_run_is_refused(
    serial: bool, recorded: bool, tmp_path: Path
) -> None:
    results = _run(1 if serial else 2, rank_other_run, str(tmp_path), serial, recorded)
    for result in results:
        if recorded:
            assert result["error"] == results[0]["error"]
            kind, message = result["error"]
            assert kind == "ValueError"
            assert "are of another run: config.time not the same there" in message
            assert result["untouched"]
        else:
            assert result["error"] is None


@pytest.mark.parametrize("record", ["run_metadata.json", "parallel_rank0001.json"])
def test_a_run_record_that_cannot_be_written_stops_every_rank(record: str, tmp_path: Path) -> None:
    results = _run(3, rank_record_fails, str(tmp_path), record)
    assert results[0] is not None and results[0][0] == "OSError"
    failing = 1 if "rank0001" in record else 0
    assert results[0][1].startswith(f"rank {failing}: ") and record in results[0][1]
    assert results == [results[0]] * 3
