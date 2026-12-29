"""Run summaries: the three output layouts, the moduli, and what is said about a bad run."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from nw_capabilities.contracts import SUMMARIZE_RUN_OPERATION_ID, OperationRequest
from tifft.capabilities import results
from tifft.capabilities.operations import invoke_tifft_operation
from tifft.capabilities.results import (
    ResultsError,
    effective_stiffness,
    engineering_constants,
    summarize_run,
)
from tiprpo.post import NPZWriter, VoxelFieldDumper

#: A phase of modulus 1 and one of modulus 9, both with a Poisson ratio of zero.
SOFT, STIFF = {"E": 1.0, "nu": 0.0}, {"E": 9.0, "nu": 0.0}
_PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (2, 0), (0, 1))


def _tensor(index: int, size: float) -> np.ndarray:
    tensor = np.zeros((3, 3))
    i, j = _PAIRS[index]
    tensor[i, j] = tensor[j, i] = size
    return tensor


def _isotropic(young: float, poisson: float) -> np.ndarray:
    lame = young * poisson / ((1 + poisson) * (1 - 2 * poisson))
    shear = young / (2 * (1 + poisson))
    stiffness = np.diag([2 * shear] * 3 + [shear] * 3)
    stiffness[:3, :3] += lame
    return stiffness


def _run(
    folder: Path,
    strains: list[np.ndarray],
    *,
    layout: str = "vti",
    config: dict[str, Any] | None = None,
    manifest: bool = True,
    converged: bool = True,
) -> Path:
    """A run folder of a cell with two layers under equal strain."""
    phase = np.zeros((4, 2, 2), dtype=np.int32)
    phase[2:] = 1
    young = np.where(phase == 0, 1.0, 9.0)[..., None, None]
    case = {
        "name": "layers",
        "grid": {"dims": [4, 2, 2]},
        "physics": {"mechanics": {"formulation": "small_strain"}},
        "materials": [{"id": 0, "Elastic": SOFT}, {"id": 1, "Elastic": STIFF, "PF_model": None}],
        "output": {"directory": "results", "fields": ["stress", "strain", "phase_indicator"]},
        **(config or {}),
    }
    output = folder / "results"
    output.mkdir(parents=True)
    (folder / "config.yaml").write_text(yaml.safe_dump(case))
    dumper = VoxelFieldDumper(output, step_dir_fmt="t{step:06d}") if layout == "fastdump" else None
    for step, strain in enumerate(strains):
        field = np.broadcast_to(strain, (4, 2, 2, 3, 3)).copy()
        fields = {"stress": young * field, "strain": field, "phase_indicator": phase}
        if layout == "npz":
            NPZWriter.write(output / f"layers_t{step:06d}", fields)
        elif dumper is not None:
            dumper.write_step(step, fields, time=float(step))
        else:
            chunk = output / f"_chunks/step_{step:06d}"
            chunk.mkdir(parents=True)
            meta: dict[str, Any] = {"step": step, "time": float(step), "fields": {}}
            for name, values in fields.items():
                (chunk / f"{name}.bin").write_bytes(values.tobytes())
                meta["fields"][name] = {"shape": values.shape, "dtype": str(values.dtype)}
            (chunk / "meta.json").write_text(json.dumps(meta))
    if dumper is not None:
        dumper.close()
    if manifest:
        steps = [
            {"step": step, "time": float(step), "mech_converged": converged}
            for step in range(len(strains))
        ]
        (output / "manifest.json").write_text(json.dumps({"steps": steps}))
    return folder


def _table(summary: results.RunSummary, start: str) -> list[dict[str, Any]]:
    (table,) = [item for item in summary.tables if item.title.startswith(start)]
    labels = [column.label for column in table.columns]
    return [dict(zip(labels, row, strict=True)) for row in table.rows]


@pytest.mark.parametrize("layout", ["vti", "npz", "fastdump"])
def test_six_load_steps_give_every_elastic_constant(tmp_path: Path, layout: str) -> None:
    run = _run(tmp_path / "run", [_tensor(k, 1.0e-3) for k in range(6)], layout=layout)
    summary = summarize_run(run)
    constants = {row["constant"]: row["value"] for row in _table(summary, "Effective elastic")}
    assert constants == pytest.approx(
        {"E_x": 5.0, "E_y": 5.0, "E_z": 5.0, "G_yz": 2.5, "G_zx": 2.5, "G_xy": 2.5}
        | {"nu_xy": 0.0, "nu_xz": 0.0, "nu_yz": 0.0},
        rel=1.0e-8,
    )
    assert summary.output["finished"] and summary.output["converged"]
    phases = _table(summary, "Averages by phase")
    assert [(row["phase"], row["volume fraction"]) for row in phases] == [(0, 0.5), (1, 0.5)]
    assert [row["stress xy"] for row in phases] == pytest.approx([1.0e-3, 9.0e-3])
    (extreme,) = _table(summary, "Lowest")
    assert extreme["highest"] == pytest.approx(np.sqrt(3) * 9.0e-3)


def test_one_load_step_gives_its_own_column_only(tmp_path: Path) -> None:
    summary = summarize_run(_run(tmp_path / "run", [_tensor(0, 1.0e-3)]))
    (first, *_) = _table(summary, "Effective stiffness")
    assert first["xx"] == pytest.approx(5.0) and first["yy"] is None
    assert not [item for item in summary.tables if "constants" in item.title]
    assert "Six steps" in summary.diagnostics[0].message


def test_the_fit_recovers_a_known_stiffness_from_mixed_steps() -> None:
    stiffness = _isotropic(210.0, 0.3)
    strains = np.random.default_rng(1).normal(size=(9, 6))
    stresses = (strains * [1, 1, 1, 2, 2, 2]) @ stiffness
    fit = effective_stiffness(strains, stresses)
    assert fit["complete"] and fit["relative_misfit"] < 1.0e-12
    assert np.allclose(fit["stiffness"], stiffness)
    constants = engineering_constants(stiffness)
    assert constants["E_x"] == pytest.approx(210.0) and constants["nu_yz"] == pytest.approx(0.3)
    assert constants["G_xy"] == pytest.approx(210.0 / 2.6)


def test_a_strain_that_is_never_loaded_alone_stays_unknown() -> None:
    both = np.array([[1.0, 1.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]])
    fit = effective_stiffness(both, both @ _isotropic(1.0, 0.3))
    assert fit["stiffness"][0][:2] == [None, None] and fit["stiffness"][2][2] is not None
    nothing = effective_stiffness(np.zeros((2, 6)), np.zeros((2, 6)))
    assert not nothing["complete"] and nothing["stiffness"][0] == [None] * 6


def test_steps_that_no_stiffness_explains_give_no_moduli(tmp_path: Path) -> None:
    run = _run(tmp_path / "run", [_tensor(0, 1.0e-3), _tensor(0, 2.0e-3)])
    softened = run / "results/_chunks/step_000001/stress.bin"
    softened.write_bytes((np.frombuffer(softened.read_bytes()) * 0.8).tobytes())
    summary = summarize_run(run)
    assert summary.output["effective_stiffness"] is None
    assert "No single stiffness explains all steps" in summary.diagnostics[0].message


@pytest.mark.parametrize(
    "config",
    [
        {"physics": {"damage": {"enabled": True}}},
        {"materials": [{"id": 0, "Elastic": SOFT, "Plastic": {"sigma_y": 1.0}}]},
    ],
    ids=["damage", "plasticity"],
)
def test_a_nonlinear_case_reports_averages_without_moduli(
    tmp_path: Path, config: dict[str, Any]
) -> None:
    summary = summarize_run(_run(tmp_path / "run", [_tensor(0, 1.0e-3)], config=config))
    assert summary.output["effective_stiffness"] is None
    assert _table(summary, "Volume averages")[0]["stress xx"] == pytest.approx(5.0e-3)


def test_a_run_that_stopped_or_did_not_converge_says_so(tmp_path: Path) -> None:
    steps = [_tensor(0, 1.0e-3)]
    stopped = summarize_run(_run(tmp_path / "stopped", steps, manifest=False))
    assert not stopped.output["finished"]
    assert "did not finish" in stopped.diagnostics[0].message
    failed = summarize_run(_run(tmp_path / "failed", steps, converged=False))
    assert not failed.output["converged"]
    assert "did not converge at step 0" in failed.diagnostics[0].message
    broken = summarize_run(_run(tmp_path / "broken", [np.full((3, 3), np.nan)]))
    assert _table(broken, "Volume averages")[0]["stress xx"] is None
    assert any("NaN" in item.message for item in broken.diagnostics)


def test_long_runs_are_read_at_evenly_spread_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(results, "MAX_STEPS", 3)
    steps = [_tensor(0, 1.0e-3 * (step + 1)) for step in range(9)]
    summary = summarize_run(_run(tmp_path / "run", steps))
    assert summary.output["steps"] == [0, 4, 8]
    assert any("3 of 9 written steps" in item.message for item in summary.diagnostics)


@pytest.mark.skipif(os.name == "nt", reason="needs symbolic links")
def test_a_result_file_that_leads_out_of_its_folder_is_not_read(tmp_path: Path) -> None:
    run = _run(tmp_path / "run", [_tensor(0, 1.0e-3)])
    file = run / "results/_chunks/step_000000/stress.bin"
    file.rename(tmp_path / "elsewhere.bin")
    file.symlink_to(tmp_path / "elsewhere.bin")
    with pytest.raises(ResultsError, match="lies outside its folder"):
        summarize_run(run)


def _invoke(path: Path, root: Path) -> Any:
    request = OperationRequest(
        app_id="tifft", operation_id=SUMMARIZE_RUN_OPERATION_ID, input={"path": str(path)}
    )
    return invoke_tifft_operation(request, repository_root=root)


def test_the_operation_answers_and_refuses_with_a_reason(tmp_path: Path) -> None:
    answer = _invoke(_run(tmp_path / "run", [_tensor(0, 1.0e-3)]), tmp_path)
    assert answer.ok and answer.inspection.fact("Steps written").value == 1

    (tmp_path / "empty").mkdir()
    assert "not a run folder" in _invoke(tmp_path / "empty", tmp_path).error.message
    outside = _run(tmp_path / "out", [_tensor(0, 1.0)], config={"output": {"directory": "../.."}})
    with pytest.raises(ResultsError, match="outside its folder"):
        summarize_run(outside)
    assert not _invoke(tmp_path.parent, tmp_path).ok
