"""The stress that a small-strain run writes for an oriented elastic phase.

The solve applies the local orientation; the written stress has to apply it as well. Two exact
answers check it: a uniform ply under six strains, and a stack of a 0 and a 90 degree ply, whose
in-plane stiffness along x and y is the same by symmetry.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import taichi as ti

from tifft.Sim_managers.config.schema import SimConfig
from tifft.Sim_managers.unified_manager import UnifiedSimManager

COMPONENTS = ("eps_xx", "eps_yy", "eps_zz", "eps_xy", "eps_zx", "eps_yz")
PAIRS = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
SIZE = 1.0e-3


def _ply_stiffness() -> np.ndarray:
    """E1 = 140, E2 = 10, G12 = 5, nu12 = 0.3, nu23 = 0.4 with the fibre along 1."""
    compliance = np.array(
        [
            [1 / 140, -0.3 / 140, -0.3 / 140],
            [-0.3 / 140, 1 / 10, -0.4 / 10],
            [-0.3 / 140, -0.4 / 10, 1 / 10],
        ]
    )
    stiffness = np.zeros((6, 6))
    stiffness[:3, :3] = np.linalg.inv(compliance)
    stiffness[:3, :3] = 0.5 * (stiffness[:3, :3] + stiffness[:3, :3].T)
    stiffness[3, 3] = stiffness[4, 4] = 5.0
    stiffness[5, 5] = 10 / (2 * 1.4)
    return stiffness


def _rotated(stiffness: np.ndarray, angle: float) -> np.ndarray:
    """The 6x6 stiffness of the ply turned by ``angle`` about z, from its fourth-order tensor."""
    tensor = np.zeros((3, 3, 3, 3))
    for a, (i, j) in enumerate(PAIRS):
        for b, (k, l) in enumerate(PAIRS):
            for p, q in {(i, j), (j, i)}:
                for r, s in {(k, l), (l, k)}:
                    tensor[p, q, r, s] = stiffness[a, b]
    c, s = math.cos(angle), math.sin(angle)
    turn = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    tensor = np.einsum("ai,bj,ck,dl,ijkl->abcd", turn, turn, turn, turn, tensor)
    return np.array([[tensor[i, j, k, l] for k, l in PAIRS] for i, j in PAIRS])


def _mean_stresses(tmp_path: Path, angles: list[float]) -> np.ndarray:
    """Average written stress per engineering strain, one column for each strain component."""
    phase = np.zeros((4, 4, 4 * len(angles)), dtype=np.int32)
    for index in range(len(angles)):
        phase[:, :, 4 * index : 4 * (index + 1)] = index
    np.savez(tmp_path / "cell.npz", phase=phase)
    steps = range(1, 7)
    config = SimConfig(
        name="plies",
        grid={"dims": phase.shape, "spacing": 1.0},
        materials=[
            {
                "id": index,
                "type": "Elastic",
                "Elastic": {"model": "anisotropic", "C_voigt": _ply_stiffness().tolist()},
                "orientation": {
                    "palette": [{"input_form": "axis_angle", "axis": [0, 0, 1], "angle": angle}]
                },
            }
            for index, angle in enumerate(angles)
        ],
        microstructure={
            "type": "voxel_file",
            "params": {"type": "voxel_file", "path": str(tmp_path / "cell.npz")},
        },
        loading={
            "control": "strain",
            "components": [
                {
                    "field": name,
                    "value": {
                        "type": "tabular",
                        "table": [[t, SIZE if t == column else 0.0] for t in steps],
                    },
                }
                for column, name in enumerate(COMPONENTS, start=1)
            ],
        },
        solver={
            "time": {"total": 6.0, "n_steps": 6, "dt": 1.0},
            "fft": {"backend": "pytorch"},
            "mechanical": {"linear_solver": "cg", "rtol": 1.0e-10, "atol": 1.0e-14},
        },
        output={"directory": str(tmp_path / "out"), "format": "npz", "fields": ["stress"]},
        optimization={"torch_device": "cpu"},
    )
    UnifiedSimManager(config=config).run()
    columns = []
    for file in sorted((tmp_path / "out").glob("*.npz")):
        with np.load(file) as fields:
            mean = fields["stress"].reshape(-1, 3, 3).mean(axis=0)
        columns.append([mean[i, j] / SIZE for i, j in PAIRS])
    # A shear strain of SIZE is an engineering shear strain of twice that.
    return np.array(columns).T / np.array([1, 1, 1, 2, 2, 2])


@pytest.fixture(autouse=True)
def _cpu() -> None:
    ti.init(arch=ti.cpu, default_fp=ti.f64)


@pytest.mark.parametrize("degrees", [0.0, 30.0, 90.0])
def test_a_turned_ply_has_the_turned_stiffness(tmp_path: Path, degrees: float) -> None:
    angle = math.radians(degrees)
    measured = _mean_stresses(tmp_path, [angle])
    assert np.allclose(measured, _rotated(_ply_stiffness(), angle), rtol=1e-8, atol=1e-8 * 140)


def test_a_cross_ply_is_symmetric_and_equally_stiff_along_both_fibres(tmp_path: Path) -> None:
    measured = _mean_stresses(tmp_path, [0.0, math.pi / 2])
    assert np.allclose(measured, measured.T, atol=1e-6 * 140)
    assert measured[0, 0] == pytest.approx(measured[1, 1], rel=1e-8)
    # Along the plies the strains are uniform, so the shear stiffness is that of one ply.
    assert measured[3, 3] == pytest.approx(5.0, rel=1e-8)
    assert 70.0 < measured[0, 0] < 80.0
