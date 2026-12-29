"""The generated block, against the exact answers of a bar and of a held block."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import meshio
import numpy as np
import pytest
import yaml

from nw_capabilities.contracts import OperationRequest
from nw_capabilities.run_summaries import RunSummary
from tifem.capabilities.blocks import BLOCK, generate_block
from tifem.capabilities.operations import invoke_tifem_operation
from tifem.capabilities.results import summarize_run
from tifem.capabilities.support.mesh import probe

STEEL = {"E": 210.0, "nu": 0.3}
SMALL: dict[str, Any] = {
    "size": [2.0, 1.0, 4.0],
    "elements": [2, 1, 3],
    "material": STEEL,
    "strain": 0.001,
    "steps": 2,
    "formulation": "small_strain",
}

PLY = {"E1": 140.0, "E2": 10.0, "G12": 5.0, "nu12": 0.3, "nu23": 0.4}
LAMINATE: dict[str, Any] = {
    "size": [2.0, 1.0, 0.5],
    "elements": [2, 2, 2],
    "axis": "x",
    "strain": 0.01,
    "steps": 1,
}


def _run(folder: Path, parameters: dict[str, Any]) -> RunSummary:
    case = generate_block(parameters, folder / "block.yaml")["authored"]
    case["output"]["directory"] = "results"
    (folder / "config.yaml").write_text(yaml.safe_dump(case))
    (folder / "diagnostics").mkdir()
    done = subprocess.run(
        [sys.executable, "-m", "tifem.capabilities.runner", "config.yaml", "--backend", "cpu"],
        cwd=folder,
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    summary = summarize_run(folder)
    assert summary.output["converged"], summary.diagnostics
    return summary


def _rows(summary: RunSummary, title: str) -> list[dict[str, Any]]:
    table = next(item for item in summary.tables if item.title.startswith(title))
    labels = [column.label for column in table.columns]
    return [dict(zip(labels, row, strict=True)) for row in table.rows]


def _last_averages(folder: Path, parameters: dict[str, Any]) -> dict[str, float]:
    return _rows(_run(folder, parameters), "Volume averages at every step")[-1]


def test_the_mesh_has_its_size_and_faces(tmp_path: Path) -> None:
    answer = generate_block(SMALL, tmp_path / "block.yaml")
    facts = probe(tmp_path / answer["files"][0])
    assert facts.elements == {"hex8": 6} and facts.nodes == 24
    assert facts.bounds == ((0.0, 0.0, 0.0), (2.0, 1.0, 4.0))
    sets = {item.name: item for item in facts.node_set_facts}
    assert set(answer["node_sets"]) <= set(sets)
    assert sets["zmax"].nodes == 6 and sets["zmax"].bounds == ((0, 0, 4.0), (2.0, 1.0, 4.0))


def test_free_sides_give_uniaxial_stress(tmp_path: Path) -> None:
    last = _last_averages(tmp_path, {**SMALL, "axis": "x", "strain": -0.001})
    assert last["stress xx"] == pytest.approx(-0.21, rel=1e-6)
    assert last["strain yy"] == pytest.approx(0.0003, rel=1e-5)
    assert abs(last["stress yy"]) < 1e-6 and abs(last["stress zz"]) < 1e-6


def test_held_sides_give_uniaxial_strain(tmp_path: Path) -> None:
    last = _last_averages(tmp_path, {**SMALL, "sides": "held"})
    modulus = 210.0 * 0.7 / (1.3 * 0.4)
    assert last["stress zz"] == pytest.approx(modulus * 0.001, rel=1e-6)
    assert last["strain xx"] == 0.0


def test_a_plastic_block_follows_its_hardening_law(tmp_path: Path) -> None:
    """sigma = sigma0 + K p, with the strain split into sigma / E and p."""
    law = {"sigma0": 0.35, "K": 2.1, "n": 1.0}
    parameters = {
        **SMALL,
        "material": {**STEEL, "plasticity": law},
        "strain": 0.02,
        "steps": 8,
        "formulation": "total_lagrangian",
    }
    last = _last_averages(tmp_path, parameters)
    total = math.log(1.02)
    plastic = (210.0 * total - 0.35) / (210.0 + 2.1)
    assert last["stress zz"] == pytest.approx(0.35 + 2.1 * plastic, rel=2e-3)
    assert abs(last["stress xx"]) < 1e-3 * last["stress zz"]


OPEN_HOLE: dict[str, Any] = {
    "size": [20.0, 10.0, 0.25],
    "elements": [16, 16, 1],
    "hole": {"diameter": 1.0, "rings": 20, "growth": 30},
    "axis": "x",
    "strain": 1.0e-6,
    "steps": 1,
}


def test_the_mesh_around_a_hole_fills_the_plate(tmp_path: Path) -> None:
    answer = generate_block({**OPEN_HOLE, "material": STEEL}, tmp_path / "plate.yaml")
    mesh = meshio.read(tmp_path / answer["files"][0])
    corners = mesh.points[mesh.cells[0].data]
    edges = [corners[:, node] - corners[:, 0] for node in (1, 3, 4)]
    assert np.einsum("ij,ij->i", np.cross(edges[0], edges[1]), edges[2]).min() > 0
    first = np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])[:, 2]
    polygon = 0.5 * 64 * 0.25 * math.sin(2 * math.pi / 64)
    assert 0.125 * first.sum() == pytest.approx(0.25 * (200.0 - polygon), rel=1e-3)
    assert set(answer["node_sets"]) == set(mesh.point_sets)
    radii = np.linalg.norm(mesh.points[mesh.point_sets["hole"], :2] - [10.0, 5.0], axis=1)
    assert np.allclose(radii, 0.5)
    middle = mesh.points[mesh.point_sets["xmin_middle"]]
    assert middle.tolist() == [[0.0, 5.0, 0.0], [0.0, 5.0, 0.25]]


def test_a_hole_raises_the_stress_three_times(tmp_path: Path) -> None:
    """The plate theory gives 3.03 at the edge for a hole of a tenth of the width."""
    summary = _run(tmp_path, {**OPEN_HOLE, "material": STEEL})
    stress = np.fromfile(tmp_path / "results/step_000000/stress.bin", dtype=np.float32)
    mean = _rows(summary, "Volume averages at every step")[-1]["stress xx"]
    # Force balance: the mean over the volume is the end stress times the ends' share of it.
    remote = mean * (200.0 - math.pi / 4) / 200.0
    assert stress.reshape(-1, 6)[:, 0].max() / remote == pytest.approx(3.03, abs=0.12)
    highest = _rows(summary, "Lowest and highest value")[0]["highest at"]
    x, y, _ = (float(part) for part in highest.partition("(")[2].rstrip(")").split(","))
    assert abs(x - 10.0) < 0.1 and abs(abs(y - 5.0) - 0.5) < 0.05


def _turned(angle_deg: float) -> np.ndarray:
    """Stiffness of the ply turned about z, in the order xx, yy, zz, xy, xz, yz.

    Both sides use the engineering shear strain, so the matrix of the strains is T^-T and
    ``C' = T^-1 C T^-T`` holds with the usual stress transformation T.
    """
    c, s = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    back = np.zeros((6, 6))
    back[0, [0, 1, 3]] = c * c, s * s, -2 * c * s
    back[1, [0, 1, 3]] = s * s, c * c, 2 * c * s
    back[3, [0, 1, 3]] = c * s, -c * s, c * c - s * s
    back[2, 2] = 1.0
    back[4, [4, 5]] = c, -s
    back[5, [4, 5]] = s, c
    plane = PLY["E2"] / (2.0 * (1.0 + PLY["nu23"]))
    compliance = np.diag(
        [1 / PLY["E1"], 1 / PLY["E2"], 1 / PLY["E2"], 1 / PLY["G12"], 1 / PLY["G12"], 1 / plane]
    )
    compliance[0, 1:3] = compliance[1:3, 0] = -PLY["nu12"] / PLY["E1"]
    compliance[1, 2] = compliance[2, 1] = -PLY["nu23"] / PLY["E2"]
    return back @ np.linalg.inv(compliance) @ back.T


@pytest.mark.parametrize("angles", [[30.0], [45.0, 0.0, 90.0]])
def test_a_held_laminate_gives_the_mean_of_its_plies(tmp_path: Path, angles: list[float]) -> None:
    """The plies share the strain along x; across them the stress is equal and the height fixed.

    One element in the plane has all its nodes on held faces, so the plies cannot shear.
    """
    parameters = {**LAMINATE, "laminate": {"ply": PLY, "angles_deg": angles}}
    parameters |= {"elements": [1, 1, 2 * len(angles)], "sides": "held", "strain": 1.0e-6}
    summary = _run(tmp_path, parameters)
    last = _rows(summary, "Volume averages at every step")[-1]
    plies = [_turned(angle) for angle in angles]
    pull = 1.0e-6
    across = sum(c[2, 0] / c[2, 2] for c in plies) / sum(1 / c[2, 2] for c in plies) * pull
    strains = [np.array([pull, 0, (across - c[2, 0] * pull) / c[2, 2], 0, 0, 0]) for c in plies]
    stresses = [c @ strain for c, strain in zip(plies, strains, strict=True)]
    expected = np.mean(stresses, axis=0)
    for place, name in enumerate(("xx", "yy", "zz", "xy")):
        assert last[f"stress {name}"] == pytest.approx(expected[place], rel=2e-5), name
    if len(angles) > 1:
        rows = _rows(summary, "Volume averages in every element set")
        assert [row["element set"] for row in rows] == [str(ply) for ply in range(len(angles))]
        for row, stress in zip(rows, stresses, strict=True):
            assert row["elements"] == 2
            assert row["stress xx"] == pytest.approx(stress[0], rel=2e-5)
            assert row["stress yy"] == pytest.approx(stress[1], rel=2e-5)
    assert abs(expected[3]) > 0.05 * expected[0]


def test_free_plies_across_the_fibre_have_the_modulus_e2(tmp_path: Path) -> None:
    parameters = {**LAMINATE, "laminate": {"ply": PLY, "angles_deg": [90.0, 90.0]}}
    last = _last_averages(tmp_path, {**parameters, "strain": 1.0e-6})
    assert last["stress xx"] == pytest.approx(PLY["E2"] * 1.0e-6, rel=1e-5)


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"size": [1.0, 1.0]}, "size"),
        ({"size": [1.0, 0.0, 1.0]}, "above zero"),
        ({"elements": [0, 1, 1]}, "at least 1"),
        ({"elements": [1000, 1000, 1000]}, "limit"),
        ({"strain": 0.0}, "not be loaded"),
        ({"material": {"E": 1.0, "nu": 0.5}}, "nu"),
        ({"material": {**STEEL, "plasticity": {"sigma0": 1, "K": 1, "n": 1}}}, "total_lagrangian"),
        ({"young": 3}, "young"),
        ({"hole": {"diameter": 0.95}}, "wider than 0.9"),
        ({"hole": {"diameter": 0.5}}, "along x or y"),
        ({"hole": {"diameter": 0.5}, "axis": "x"}, "even numbers"),
        (
            {"material": None, "laminate": {"ply": PLY, "angles_deg": [0]}},
            "turned plies need formulation total_lagrangian",
        ),
        ({"laminate": {"ply": PLY, "angles_deg": [0.0]}}, "either material or laminate"),
        ({"material": None}, "either material or laminate"),
        ({"material": None, "laminate": {"ply": PLY, "angles_deg": [0, 90]}}, "shared equally"),
        (
            {
                "material": None,
                "laminate": {"ply": {**PLY, "nu23": 0.99}, "angles_deg": [0]},
                "formulation": "total_lagrangian",
            },
            "no material has",
        ),
    ],
)
def test_a_block_that_cannot_be_built_is_named(
    tmp_path: Path, changes: dict[str, Any], expected: str
) -> None:
    request = OperationRequest(
        app_id="tifem",
        operation_id=BLOCK,
        input={"path": str(tmp_path / "block.yaml"), "parameters": {**SMALL, **changes}},
    )
    result = invoke_tifem_operation(request, repository_root=tmp_path)
    assert result.error is not None and expected in result.error.message
    assert list(tmp_path.iterdir()) == []


def test_a_mesh_is_never_replaced_or_written_elsewhere(tmp_path: Path) -> None:
    inside = tmp_path / "cases"
    inside.mkdir()
    (inside / "block.inp").write_text("mine")
    for path in (inside / "block.yaml", tmp_path / "block.yaml"):
        request = OperationRequest(
            app_id="tifem",
            operation_id=BLOCK,
            input={"path": str(path), "parameters": SMALL},
        )
        assert not invoke_tifem_operation(request, repository_root=inside).ok
    assert (inside / "block.inp").read_text() == "mine"
    assert [item.name for item in tmp_path.iterdir()] == ["cases"]
