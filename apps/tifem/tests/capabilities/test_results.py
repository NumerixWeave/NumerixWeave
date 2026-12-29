"""Run summaries: both output formats, volumes as weights, and what is said about a bad run."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from nw_capabilities.contracts import SUMMARIZE_RUN_OPERATION_ID, OperationRequest
from tifem.capabilities.operations import invoke_tifem_operation
from tifem.capabilities.results import STATUS_FILE, ResultsError, summarize_run, von_mises
from tiprpo.post import FastDumpManager

from ._block import block_arrays, stretched_block, write_block, write_case

HEXAHEDRON, TETRAHEDRON = 12, 10


def _run(
    folder: Path,
    points: np.ndarray,
    connectivity: np.ndarray,
    fields: list[dict[str, np.ndarray]],
    *,
    code: int = HEXAHEDRON,
    layout: str = "vtu",
    status: dict[str, Any] | None = None,
) -> Path:
    mesh = write_block(folder / "block.inp")
    config = {**stretched_block(str(mesh)), "output": {"directory": "results", "format": layout}}
    (folder / "config.yaml").write_text(yaml.safe_dump(config))
    output = folder / "results"
    if layout == "vtu":
        manager = FastDumpManager(output, nGP=2, use_async=False)
        manager.write_mesh_once(points, connectivity, np.full(len(connectivity), code))
        for step, values in enumerate(fields):
            manager.begin_step(step, time=step + 1.0, dt=1.0)
            for name, value in values.items():
                manager.dump_field(value, name)
            manager.end_step()
        manager.close()
    else:
        for step, values in enumerate(fields):
            place = output / f"step_{step:08d}"
            place.mkdir(parents=True)
            for name, value in values.items():
                np.save(place / f"{name}.npy", value)
            np.savez(place / "metadata.npz", step=step, time=step + 1.0, dt=1.0)
    if status is not None:
        (folder / STATUS_FILE).parent.mkdir()
        (folder / STATUS_FILE).write_text(json.dumps(status))
    return folder


def _stretched(points: np.ndarray, elements: int, strain: float) -> dict[str, np.ndarray]:
    """A uniform stretch along z in a material of modulus 200 without lateral contraction."""
    tensor = np.zeros((elements, 2, 6))
    tensor[..., 2] = strain
    return {
        "displacement": points * np.array([0.0, 0.0, strain]),
        "strain": tensor,
        "stress": 200.0 * tensor,
        "temperature": 300.0 + points[:, 0],
    }


def _tables(folder: Path) -> dict[str, list[dict[str, Any]]]:
    return {
        table.title: [
            dict(zip([column.label for column in table.columns], row, strict=True))
            for row in table.rows
        ]
        for table in summarize_run(folder).tables
    }


@pytest.mark.parametrize("layout", ["vtu", "npz"])
def test_displacements_averages_and_extremes(tmp_path: Path, layout: str) -> None:
    points, connectivity, _ = block_arrays()
    fields = [_stretched(points, len(connectivity), strain) for strain in (0.001, 0.002)]
    done = {"completed": True, "unconverged_steps": []}
    folder = _run(tmp_path, points, connectivity, fields, layout=layout, status=done)
    summary = summarize_run(folder)
    assert summary.output == {"steps": [0, 1], "finished": True, "converged": True}
    assert summary.diagnostics == ()
    tables = _tables(folder)
    last = tables["Displacement at every step"][-1]
    assert last["time"] == 2.0 and last["highest uz"] == pytest.approx(0.002)
    averages = next(rows for title, rows in tables.items() if "verages" in title)[-1]
    assert averages["strain zz"] == pytest.approx(0.002)
    assert averages["stress zz"] == pytest.approx(0.4) and averages["stress xy"] == 0.0
    ranges = {row["field"]: row for row in tables["Lowest and highest value at step 1"]}
    assert ranges["von Mises stress"]["highest"] == pytest.approx(0.4)
    assert (ranges["temperature"]["lowest"], ranges["temperature"]["highest"]) == (300.0, 301.0)
    facts = {fact.label: fact.value for fact in summary.facts}
    if layout == "vtu":
        assert facts["Volume"] == pytest.approx(1.0) and facts["Elements"] == 8
        assert ranges["temperature"]["highest at"].startswith("node at (1, ")
        moved = tables["Average displacement of the node sets at step 1"]
        assert {row["node set"]: row["uz"] for row in moved}["z1"] == pytest.approx(0.002)


@pytest.mark.parametrize("code", [HEXAHEDRON, TETRAHEDRON])
def test_a_large_element_counts_for_more_than_a_small_one(tmp_path: Path, code: int) -> None:
    points, connectivity, _ = block_arrays((2, 1, 1))
    # The plane between the two elements moves from the middle to 0.9 of the length.
    points[points[:, 0] == 0.5, 0] = 0.9
    if code == TETRAHEDRON:
        connectivity = connectivity[:, [0, 1, 3, 4]]
    tensor = np.zeros((2, 2, 6))
    tensor[0, :, 0], tensor[1, :, 0] = 1.0, 11.0
    folder = _run(tmp_path, points, connectivity, [{"stress": tensor}], code=code)
    (row,) = _tables(folder)["Volume averages at every step"]
    assert row["stress xx"] == pytest.approx(2.0, rel=1e-6)


def test_a_bad_run_is_named(tmp_path: Path) -> None:
    points, connectivity, _ = block_arrays()
    good = _stretched(points, len(connectivity), 0.001)
    bad = {**good, "stress": np.full_like(good["stress"], np.nan)}
    status = {"completed": False, "unconverged_steps": [3, 4]}
    summary = summarize_run(_run(tmp_path, points, connectivity, [good, bad], status=status))
    codes = [note.code.rpartition(".")[2] for note in summary.diagnostics]
    assert codes == ["unfinished", "not_converged", "not_finite"]
    assert "step 3, 4" in summary.diagnostics[1].message
    assert not summary.output["finished"] and not summary.output["converged"]
    json.dumps([table.model_dump(mode="json") for table in summary.tables], allow_nan=False)


def test_the_operation_answers_and_refuses(tmp_path: Path) -> None:
    points, connectivity, _ = block_arrays()
    inside = tmp_path / "run"
    inside.mkdir()
    _run(inside, points, connectivity, [_stretched(points, len(connectivity), 0.001)])

    def invoke(path: Path):
        return invoke_tifem_operation(
            OperationRequest(
                app_id="tifem", operation_id=SUMMARIZE_RUN_OPERATION_ID, input={"path": str(path)}
            ),
            repository_root=inside,
        )

    result = invoke(inside)
    assert result.ok and result.inspection is not None and result.inspection.tables
    outside = invoke(tmp_path)
    assert outside.error is not None and outside.error.code == "tifem.resource.outside_root"
    (inside / "config.yaml").unlink()
    empty = invoke(inside)
    assert empty.error is not None and "config.yaml" in empty.error.message
    with pytest.raises(ResultsError):
        summarize_run(inside)


def test_von_mises_reads_the_order_of_the_output() -> None:
    assert von_mises([5.0, 0, 0, 0, 0, 0]) == pytest.approx(5.0)
    assert von_mises([0, 0, 0, 0, 2.0, 0]) == pytest.approx(2.0 * np.sqrt(3.0))
    assert von_mises([7.0, 7.0, 7.0, 0, 0, 0]) == 0.0


def test_a_run_of_the_block_gives_its_modulus(tmp_path: Path) -> None:
    """From the case to the summary, with the exact answer of a bar in tension."""
    mesh = write_block(tmp_path / "block.inp")
    case = stretched_block(str(mesh))
    case["output"]["directory"] = "results"
    write_case(tmp_path, case).rename(tmp_path / "config.yaml")
    (tmp_path / STATUS_FILE).parent.mkdir()
    done = subprocess.run(
        [sys.executable, "-m", "tifem.capabilities.runner", "config.yaml", "--backend", "cpu"],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    summary = summarize_run(tmp_path)
    assert summary.output["finished"] and summary.output["converged"]
    last = _tables(tmp_path)["Volume averages at every step"][-1]
    assert last["strain zz"] == pytest.approx(1.0e-3, rel=1e-6)
    assert last["stress zz"] == pytest.approx(0.2, rel=1e-6)
    assert last["strain xx"] == pytest.approx(-0.3e-3, rel=1e-5)
    assert abs(last["stress xx"]) < 1e-7


@pytest.mark.parametrize("name", ["types.bin", "conn.bin", "step_000000/stress.bin"])
def test_a_damaged_file_is_an_answer_and_no_crash(tmp_path: Path, name: str) -> None:
    points, connectivity, _ = block_arrays()
    folder = _run(tmp_path, points, connectivity, [_stretched(points, len(connectivity), 0.001)])
    file = folder / "results" / name
    file.write_bytes(b"\xff" * (file.stat().st_size // 2 // 32 * 32))
    with pytest.raises(ResultsError, match="damaged or incomplete"):
        summarize_run(folder)


@pytest.mark.skipif(os.name == "nt", reason="needs symbolic links")
def test_a_result_file_that_leads_out_of_its_folder_is_not_read(tmp_path: Path) -> None:
    points, connectivity, _ = block_arrays()
    folder = tmp_path / "run"
    folder.mkdir()
    _run(folder, points, connectivity, [_stretched(points, len(connectivity), 0.001)])
    file = folder / "results/step_000000/stress.bin"
    file.rename(tmp_path / "elsewhere.bin")
    file.symlink_to(tmp_path / "elsewhere.bin")
    with pytest.raises(ResultsError, match="lies outside its folder"):
        summarize_run(folder)


def test_a_mesh_out_of_reach_is_left_out_with_a_note(tmp_path: Path) -> None:
    points, connectivity, _ = block_arrays()
    folder = _run(tmp_path, points, connectivity, [_stretched(points, len(connectivity), 0.001)])

    def titles(root: Path) -> str:
        return " ".join(item.title for item in summarize_run(folder, mesh_root=root).tables)

    assert "node sets" in titles(tmp_path) and "node sets" not in titles(tmp_path / "other")
    notes = summarize_run(folder, mesh_root=tmp_path / "other").diagnostics
    assert notes[-1].code.endswith("mesh_not_read") and "block.inp" in notes[-1].message


def test_a_mesh_that_includes_a_file_out_of_reach_is_left_out(tmp_path: Path) -> None:
    points, connectivity, _ = block_arrays()
    folder = tmp_path / "run"
    folder.mkdir()
    _run(folder, points, connectivity, [_stretched(points, len(connectivity), 0.001)])
    (folder / "block.inp").rename(tmp_path / "outside.inp")
    (folder / "block.inp").write_text("*INCLUDE, INPUT=../outside.inp\n")

    def is_read(*usable: Path) -> bool:
        summary = summarize_run(folder, mesh_root=folder, usable=usable)
        noted = any(item.code.endswith("mesh_not_read") for item in summary.diagnostics)
        listed = any("node sets" in item.title for item in summary.tables)
        assert listed is not noted
        return listed

    assert not is_read(folder.resolve())
    assert is_read(tmp_path.resolve())
    # Without allowed folders only the place of the mesh itself counts.
    assert is_read()


def test_a_run_on_several_processes_says_what_reads_it(tmp_path: Path) -> None:
    (tmp_path / "config.yaml").write_text("output: {directory: results}\n")
    (tmp_path / "results/rank0000").mkdir(parents=True)
    (tmp_path / "results/rank0000/manifest.json").write_text("{}")
    with pytest.raises(ResultsError, match="tifem-to-vtu"):
        summarize_run(tmp_path)
