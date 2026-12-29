"""Cases built from parameters, against the exact stiffness of a stack of layers."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nw_capabilities.contracts import OperationRequest
from tifft.capabilities import cells, operations
from tifft.capabilities.cells import CELLS, generate_case
from tifft.capabilities.operations import invoke_tifft_operation
from tifft.Sim_managers.config.schema import SimConfig
from tifft.Sim_managers.layer_resolution import layer_errors

WOVEN, LAMINATE = "case.generate.woven_cell", "case.generate.laminate_cell"
PLY = {"E1": 140.0, "E2": 10.0, "G12": 5.0, "nu12": 0.3, "nu23": 0.4}
FABRIC: dict[str, Any] = {
    "tow_spacing": 1.0,
    "tow_width": 0.8,
    "tow_height": 0.2,
    "layer_thickness": 0.44,
    "crossover_gap": 0.02,
    "matrix": {"E": 3.5, "nu": 0.35},
    "tow": PLY,
    "voxels_per_tow": 8,
}
#: The order of ``C_voigt`` and, in the same terms, of the six load steps.
VOIGT = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def _turned(angle_deg: float) -> np.ndarray:
    """The 6x6 stiffness of the ply turned about z, from its fourth-order tensor."""
    ply = cells.FibrousInputs(**PLY).stiffness()
    tensor = np.zeros((3, 3, 3, 3))
    for a, (i, j) in enumerate(VOIGT):
        for b, (k, m) in enumerate(VOIGT):
            for p, q in {(i, j), (j, i)}:
                for r, s in {(k, m), (m, k)}:
                    tensor[p, q, r, s] = ply[a][b]
    c, s = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    tensor = np.einsum("ai,bj,ck,dl,ijkl->abcd", turn, turn, turn, turn, tensor)
    return np.array([[tensor[i, j, k, m] for k, m in VOIGT] for i, j in VOIGT])


def _stacked(angles: list[float]) -> np.ndarray:
    """Exact stiffness of the stack: equal strains in the plane, equal tractions across it."""
    inside, across = [0, 1, 3], [2, 4, 5]
    layers = [_turned(angle) for angle in angles]
    soft = [np.linalg.inv(c[np.ix_(across, across)]) for c in layers]
    normal = np.linalg.inv(np.mean(soft, axis=0))
    link = np.mean([s @ c[np.ix_(across, inside)] for s, c in zip(soft, layers)], axis=0)
    plane = np.mean(
        [
            c[np.ix_(inside, inside)] - c[np.ix_(inside, across)] @ s @ c[np.ix_(across, inside)]
            for s, c in zip(soft, layers)
        ],
        axis=0,
    )
    result = np.zeros((6, 6))
    result[np.ix_(inside, inside)] = plane + link.T @ normal @ link
    result[np.ix_(inside, across)] = link.T @ normal
    result[np.ix_(across, inside)] = normal @ link
    result[np.ix_(across, across)] = normal
    return result


def _solve(
    tmp_path: Path, kind: str, parameters: dict[str, Any], fft: dict[str, str] | None = None
) -> np.ndarray:
    """Run the case and return its stiffness in the order of ``VOIGT``. ``fft`` replaces the
    ``solver.fft`` block that the generator chose."""
    from tifft.Sim_managers.unified_manager import UnifiedSimManager

    tmp_path.mkdir(exist_ok=True)
    case = generate_case(kind, parameters, tmp_path / "cell.yaml")["authored"]
    if fft is not None:
        case["solver"]["fft"] = fft
    case["microstructure"]["params"]["path"] = str(tmp_path / "cell.npz")
    case["output"]["directory"] = str(tmp_path / "out")
    case["optimization"]["torch_device"] = "cpu"
    UnifiedSimManager(config=SimConfig(**case)).run()
    stresses, strains = [], []
    for file in sorted((tmp_path / "out").glob("*.npz")):
        with np.load(file) as fields:
            stress = fields["stress"].reshape(-1, 3, 3).mean(axis=0)
            strain = fields["strain"].reshape(-1, 3, 3).mean(axis=0)
        stresses.append([stress[i, j] for i, j in VOIGT])
        strains.append([strain[i, j] * (1 if i == j else 2) for i, j in VOIGT])
    return np.linalg.solve(np.array(strains), np.array(stresses)).T


@pytest.fixture
def _cpu() -> None:
    import taichi as ti

    ti.init(arch=ti.cpu, default_fp=ti.f64)


@pytest.mark.usefixtures("_cpu")
@pytest.mark.parametrize("angles", [[30.0], [0.0, 90.0], [0.0, 90.0, 45.0, -45.0], [20.0, 65.0]])
def test_a_laminate_has_the_exact_stiffness_of_its_stack(
    tmp_path: Path, angles: list[float]
) -> None:
    parameters = {"angles_deg": angles, "ply_thickness": 0.125, "ply": PLY}
    measured = _solve(tmp_path, LAMINATE, parameters)
    assert np.allclose(measured, _stacked(angles), atol=1.0e-5 * PLY["E1"])


NATIVE = {"mechanical_scheme": "rotated", "nyquist": "native"}


@pytest.mark.parametrize("voxels", [1, 3, 5])
def test_odd_plies_would_be_too_stiff_with_the_default_rule(tmp_path: Path, voxels: int) -> None:
    """Closed form for a carbon ply with G12 5 and G23 3.5: 3.2, 0.35 and 0.12 % for 0/90."""
    ply = {**PLY, "nu23": 10.0 / 7.0 - 1.0}
    share = (1 / 3.5 - 1 / 5.0) / (1 / 3.5 + 1 / 5.0) / voxels
    expected = {(0.0, 90.0): 1.0 / (1.0 - share**2) - 1.0, (0.0, 45.0, 90.0, -45.0): 0.0}
    for angles, error in expected.items():
        file = tmp_path / f"{len(angles)}.yaml"
        parameters = {"angles_deg": list(angles), "ply_thickness": 0.125, "ply": ply}
        case = generate_case(LAMINATE, {**parameters, "voxels_per_ply": voxels}, file)["authored"]
        assert case["solver"]["fft"] == NATIVE
        with np.load(file.with_suffix(".npz")) as archive:
            errors = layer_errors(archive["phase"], SimConfig(**case).materials)
        assert errors[2] == pytest.approx(error, abs=1e-9)


@pytest.mark.parametrize(("angles", "voxels"), [([0.0, 90.0], 4), ([0.0, 90.0, 0.0], 1)])
def test_other_laminates_keep_the_default_rule(
    tmp_path: Path, angles: list[float], voxels: int
) -> None:
    parameters = {"angles_deg": angles, "ply_thickness": 0.125, "ply": PLY}
    parameters["voxels_per_ply"] = voxels
    case = generate_case(LAMINATE, parameters, tmp_path / "cell.yaml")["authored"]
    assert "fft" not in case["solver"]


@pytest.mark.usefixtures("_cpu")
@pytest.mark.parametrize("voxels", [1, 3])
@pytest.mark.parametrize("angles", [[0.0, 90.0], [0.0, 90.0, 45.0, -45.0]])
def test_odd_plies_have_the_exact_stiffness_of_their_stack(
    tmp_path: Path, angles: list[float], voxels: int
) -> None:
    parameters = {"angles_deg": angles, "ply_thickness": 0.125, "ply": PLY}
    measured = _solve(tmp_path, LAMINATE, {**parameters, "voxels_per_ply": voxels})
    assert np.allclose(measured, _stacked(angles), atol=1.0e-5 * PLY["E1"])


@pytest.mark.usefixtures("_cpu")
def test_even_plies_have_the_same_stiffness_with_both_rules(tmp_path: Path) -> None:
    parameters = {"angles_deg": [0.0, 90.0], "ply_thickness": 0.125, "ply": PLY}
    default = _solve(tmp_path / "default", LAMINATE, parameters)
    native = _solve(tmp_path / "native", LAMINATE, parameters, NATIVE)
    assert np.allclose(default, native, atol=1.0e-6 * PLY["E1"])


@pytest.mark.usefixtures("_cpu")
def test_a_run_warns_once_about_layers_it_cannot_resolve(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    parameters = {"angles_deg": [0.0, 90.0], "ply_thickness": 0.125, "ply": PLY}
    parameters["voxels_per_ply"] = 1
    _solve(tmp_path / "default", LAMINATE, parameters, {})
    [message] = [text for text in caplog.messages if "nyquist" in text]
    assert "about 2.9 % too high across layers normal to z (2 voxels)" in message
    caplog.clear()
    _solve(tmp_path / "native", LAMINATE, parameters)
    assert not [text for text in caplog.messages if "nyquist" in text]


@pytest.mark.usefixtures("_cpu")
def test_a_plain_weave_is_as_stiff_along_both_tows(tmp_path: Path) -> None:
    pytest.importorskip("nw_microgen")
    measured = _solve(tmp_path, WOVEN, {**FABRIC, "voxels_through_thickness": 11})
    assert np.allclose(measured, measured.T, atol=1.0e-4 * PLY["E1"])
    # Turning the cell by a right angle exchanges the tows.
    assert measured[0, 0] == pytest.approx(measured[1, 1], rel=1.0e-4)
    assert measured[4, 4] == pytest.approx(measured[5, 5], rel=1.0e-4)
    # The stiffness lies between those of the matrix and of the straight fibre direction.
    assert FABRIC["matrix"]["E"] < measured[2, 2] < measured[0, 0] < PLY["E1"]


@pytest.mark.parametrize("weave", ["plain", "twill 2/2", "satin 5"])
def test_every_weave_fills_the_cell_with_both_tows(tmp_path: Path, weave: str) -> None:
    pytest.importorskip("nw_microgen")
    cell = generate_case(WOVEN, {**FABRIC, "weave": weave}, tmp_path / "cell.yaml")
    phases = cell["phases"]
    assert [phase["id"] for phase in phases] == list(range(len(phases)))
    assert sum(phase["volume_fraction"] for phase in phases) == pytest.approx(1.0, abs=1e-5)
    assert min(phase["volume_fraction"] for phase in phases) > 0.0
    tows = {
        name: sum(p["volume_fraction"] for p in phases if p["name"].startswith(name))
        for name in ("warp", "weft")
    }
    assert tows["warp"] == pytest.approx(tows["weft"], rel=0.02)
    for phase in phases[1:]:
        along = 0 if phase["name"].startswith("warp") else 1
        assert abs(phase["fibre_direction"][along]) > 0.8
    assert cell["largest_direction_error_deg"] < 10.0
    SimConfig(**cell["authored"])


def test_the_voxel_file_keeps_where_it_came_from(tmp_path: Path) -> None:
    parameters = {"angles_deg": [0.0, 90.0], "ply_thickness": 0.2, "ply": PLY}
    generate_case(LAMINATE, parameters, tmp_path / "cell.yaml")
    with np.load(tmp_path / "cell.npz") as archive:
        origin = json.loads(str(archive["origin_json"]))
        assert archive["phase"].shape == (4, 4, 8)
        assert archive["spacing"] == pytest.approx([0.05] * 3)
    assert origin["kind"] == LAMINATE and origin["parameters"]["angles_deg"] == [0.0, 90.0]


def _invoke(kind: str, parameters: dict[str, Any], path: Path):
    return invoke_tifft_operation(
        OperationRequest(
            app_id="tifft",
            operation_id=kind,
            input={"path": str(path), "parameters": parameters},
        ),
        repository_root=path.parent,
    )


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"angles_deg": []}, "angles_deg"),
        ({"ply_thickness": 0}, "ply_thickness"),
        ({"ply": {**PLY, "nu12": 0.9, "nu23": 0.99}}, "release energy"),
        ({"angles_deg": [float("nan")]}, "angles_deg"),
        ({"plies": 3}, "plies"),
        ({"strain": 0.5}, "strain"),
    ],
)
def test_a_cell_that_cannot_be_built_is_named(
    tmp_path: Path, changes: dict[str, Any], expected: str
) -> None:
    parameters = {"angles_deg": [0.0], "ply_thickness": 0.125, "ply": PLY, **changes}
    result = _invoke(LAMINATE, parameters, tmp_path / "cell.yaml")
    assert not result.ok and result.error is not None
    assert expected in result.error.message
    assert list(tmp_path.iterdir()) == []


def test_a_voxel_file_is_never_replaced(tmp_path: Path) -> None:
    (tmp_path / "cell.npz").write_text("mine")
    parameters = {"angles_deg": [0.0], "ply_thickness": 0.125, "ply": PLY}
    result = _invoke(LAMINATE, parameters, tmp_path / "cell.yaml")
    assert not result.ok and (tmp_path / "cell.npz").read_text() == "mine"


def test_only_the_fabric_needs_the_optional_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(operations, "generator_available", lambda: False)
    result = _invoke(WOVEN, FABRIC, tmp_path / "cell.yaml")
    assert not result.ok and result.error is not None
    assert "nw-microgen" in result.error.message
    parameters = {"angles_deg": [0.0], "ply_thickness": 0.125, "ply": PLY}
    assert _invoke(LAMINATE, parameters, tmp_path / "cell.yaml").ok
    assert [kind for kind, cell in CELLS.items() if cell.needs_generator] == [WOVEN]


VOXELS = "case.generate.voxel_cell"
SOFT = {"phase": 0, "isotropic": {"E": 1.0, "nu": 0.0}}
STIFF = {"phase": 1, "isotropic": {"E": 9.0, "nu": 0.0}}


def _layers(folder: Path, name: str = "mine.npz", dtype: str = "int32") -> None:
    phase = np.zeros((4, 4, 4), dtype=dtype)
    phase[:, :, 2:] = 1
    np.savez(folder / name, phase=phase)


@pytest.mark.usefixtures("_cpu")
def test_a_voxel_file_of_your_own_gives_its_stiffness(tmp_path: Path) -> None:
    """Layers without a Poisson effect: the mean along them and the harmonic mean across."""
    _layers(tmp_path, "cell.npz")
    parameters = {"voxels": "cell.npz", "phases": [STIFF, SOFT]}
    measured = _solve(tmp_path, VOXELS, parameters)
    assert np.allclose(np.diag(measured), [5.0, 5.0, 1.8, 2.5, 0.9, 0.9], atol=1e-6)


@pytest.mark.usefixtures("_cpu")
def test_a_fibrous_phase_follows_its_direction(tmp_path: Path) -> None:
    np.savez(tmp_path / "cell.npz", phase=np.zeros((4, 4, 4), dtype=np.uint8))
    turn = math.radians(30.0)
    fibre = {"phase": 0, "fibrous": PLY, "fibre_direction": [math.cos(turn), math.sin(turn), 0]}
    measured = _solve(tmp_path, VOXELS, {"voxels": "cell.npz", "phases": [fibre]})
    assert np.allclose(measured, _turned(30.0), atol=1.0e-6 * PLY["E1"])


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"voxels": "../mine.npz"}, "plain name"),
        ({"voxels": "other.npz"}, "no file other.npz"),
        ({"phases": [SOFT]}, "has the phases [0, 1]"),
        ({"phases": [SOFT, SOFT, STIFF]}, "given twice"),
        ({"phases": [SOFT, {"phase": 1}]}, "either isotropic or fibrous"),
        ({"phases": [SOFT, {"phase": 1, "fibrous": PLY}]}, "fibre_direction"),
        ({"voxels": "floats.npz"}, "not three axes of integers"),
    ],
)
def test_a_voxel_file_that_does_not_fit_is_named(
    tmp_path: Path, changes: dict[str, Any], expected: str
) -> None:
    _layers(tmp_path)
    _layers(tmp_path, "floats.npz", "float64")
    result = _invoke(
        VOXELS, {"voxels": "mine.npz", "phases": [SOFT, STIFF], **changes}, tmp_path / "cell.yaml"
    )
    assert result.error is not None and expected in result.error.message
    assert sorted(item.name for item in tmp_path.iterdir()) == ["floats.npz", "mine.npz"]


def test_the_inspection_tells_the_axes_along_which_phases_stay(tmp_path: Path) -> None:
    _layers(tmp_path)
    result = invoke_tifft_operation(
        OperationRequest(
            app_id="tifft",
            operation_id=operations.VOXEL_INSPECT_OPERATION_ID,
            input={"path": str(tmp_path / "mine.npz")},
        ),
        repository_root=tmp_path,
    )
    assert result.inspection is not None
    facts = {fact.label: fact.value for fact in result.inspection.facts}
    assert facts["Phases do not change along"] == "x and y"
