"""End-to-end smoke tests for the FFT-Galerkin PFF demos.

Each demo's ``run.py`` runs as a ``TI_BACKEND=cpu`` subprocess (its ``ti.init``
would reset the Taichi root under every sibling test); the run must exit clean,
the ParaView ``.pvd`` time-series must index per-step ``.vti`` files that carry
the ``stress``, ``strain``, ``damage`` and ``phase_indicator`` cell-data arrays,
and the final damage range must have grown above the FISTA seed floor (a
stuck-at-seed run cannot pass vacuously). Skipped without ``vtk``.
"""

from __future__ import annotations

import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

vtk = pytest.importorskip("vtk")


REPO_ROOT = Path(__file__).resolve().parents[5]
DEMO_01 = REPO_ROOT / "examples" / "fft" / "demos" / "01_elastic_pff_random_spheres"
DEMO_02 = REPO_ROOT / "examples" / "fft" / "demos" / "02_constrained_damage"
WU_24_CONFIG = DEMO_01 / "config_wu_pfczm_24.yaml"

# The pvd file is ``<sim_name>.pvd`` under ``results/<sim_name>/`` (see
# ``TifftOutputManager.finalize``).
DEMO_01_OUTPUT = REPO_ROOT / "results" / "sim01_elastic_pff_random_spheres"
DEMO_02_OUTPUT = REPO_ROOT / "results" / "sim02_constrained_damage"
WU_24_OUTPUT = REPO_ROOT / "results" / "sim01_wu_pfczm_24"
DEMO_01_PVD_NAME = "sim01_elastic_pff_random_spheres.pvd"
DEMO_02_PVD_NAME = "sim02_constrained_damage.pvd"
WU_24_PVD_NAME = "sim01_wu_pfczm_24.pvd"

EXPECTED_FIELDS = {"stress", "strain", "damage", "phase_indicator"}

# The demos run in ~5 minutes on CPU; the ceiling is headroom for slow runners.
DEMO_TIMEOUT_SECONDS = 600
# PFF voxels are seeded at 1e-6 so FISTA's Lipschitz power iteration does not
# collapse on an all-zero phi; damage has to grow above that.
SEED_FLOOR_MARGIN = 5e-6


def _run_demo_subprocess(
    demo_dir: Path, config_path: Path | None = None
) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["TI_BACKEND"] = "cpu"
    command = [sys.executable, str(demo_dir / "run.py")]
    if config_path is not None:
        command.append(str(config_path))
    return subprocess.run(
        command,
        env=env,
        cwd=str(REPO_ROOT),
        timeout=DEMO_TIMEOUT_SECONDS,
        capture_output=True,
        text=True,
        check=False,
    )


def _enumerate_vti_files(pvd_path: Path) -> list[Path]:
    """The per-step ``.vti`` paths indexed by the ``.pvd`` manifest (relative to it)."""
    tree = ET.parse(pvd_path)
    root = tree.getroot()
    pvd_dir = pvd_path.parent
    paths: list[Path] = []
    for ds in root.iter("DataSet"):
        rel = ds.get("file")
        assert rel is not None, "PVD DataSet entry missing file= attribute"
        paths.append(pvd_dir / rel)
    return paths


def _assert_vti_paraview_contract(vti_path: Path):
    """Open ``vti_path`` with ``vtkXMLImageDataReader``, require the expected
    cell-data arrays, and return the damage array."""
    from vtk.util.numpy_support import vtk_to_numpy

    reader = vtk.vtkXMLImageDataReader()
    reader.SetFileName(str(vti_path))
    reader.Update()
    image = reader.GetOutput()
    assert image is not None, f"vtkXMLImageDataReader failed to load {vti_path.name}"

    cell_data = image.GetCellData()
    present = {cell_data.GetArrayName(i) for i in range(cell_data.GetNumberOfArrays())}
    missing = EXPECTED_FIELDS - present
    assert not missing, (
        f"{vti_path.name}: expected cell-data fields {sorted(EXPECTED_FIELDS)}; "
        f"missing {sorted(missing)}; got {sorted(present)}."
    )

    damage_arr = cell_data.GetArray("damage")
    assert damage_arr is not None, f"{vti_path.name}: damage array missing"
    return vtk_to_numpy(damage_arr).copy()


def _run_and_assert_demo(
    demo_dir: Path,
    output_dir: Path,
    pvd_name: str,
    config_path: Path | None = None,
    *,
    frozen: bool = False,
) -> None:
    """Run the demo; a frozen crack must equal the seed in every frame, else damage must not
    decrease, must stay in [0, 1] and must be above the seed floor."""
    result = _run_demo_subprocess(demo_dir, config_path)
    assert result.returncode == 0, (
        f"{demo_dir.name} exited {result.returncode}\n"
        f"--- STDOUT ---\n{result.stdout}\n--- STDERR ---\n{result.stderr}"
    )

    pvd_path = output_dir / pvd_name
    assert pvd_path.exists(), (
        f"{demo_dir.name}: expected pvd at {pvd_path}; "
        f"got {sorted(p.name for p in output_dir.glob('*'))}"
    )

    vti_files = _enumerate_vti_files(pvd_path)
    assert len(vti_files) > 0, f"{pvd_name} indexed no per-step VTI files"

    frames = []
    for vti in vti_files:
        assert vti.exists(), f"{pvd_name} references missing VTI file: {vti}"
        frames.append(_assert_vti_paraview_contract(vti))

    if frozen:
        # the seeded crack is written unchanged at every step
        assert float(frames[0].max()) > 0.1, f"{demo_dir.name}: the seeded crack is missing"
        for i, frame in enumerate(frames[1:], start=1):
            np.testing.assert_array_equal(frame, frames[0], err_msg=f"frame {i} moved")
        return
    for i in range(1, len(frames)):
        # irreversible and inside the box [0, 1] in every written frame
        assert np.all(frames[i] >= frames[i - 1]), f"{demo_dir.name}: damage decreased at frame {i}"
        assert frames[i].min() >= 0.0 and frames[i].max() <= 1.0
    assert float(frames[-1].max()) > SEED_FLOOR_MARGIN, (
        f"{demo_dir.name}: damage stayed flat (max = {float(frames[-1].max()):e}); the FISTA "
        "seeding or the damage_full -> SimData.damage gather-back is not reaching the output."
    )


class TestDemo01Smoke:
    """Demo 01 — a frozen seeded crack (``physics.damage.frozen``)."""

    @pytest.mark.slow
    def test_demo_01_smoke_with_paraview_assertions(self):
        _run_and_assert_demo(DEMO_01, DEMO_01_OUTPUT, DEMO_01_PVD_NAME, frozen=True)


class TestDemo02Smoke:
    """Demo 02 — the seeded crack evolves under the constrained PDAS-CG phase solver."""

    @pytest.mark.slow
    def test_demo_02_smoke_with_paraview_assertions(self):
        _run_and_assert_demo(DEMO_02, DEMO_02_OUTPUT, DEMO_02_PVD_NAME)


class TestWuPFCZM24Smoke:
    """Wu PF-CZM calibration through the demo-01 production path."""

    @pytest.mark.slow
    def test_wu_pfczm_24_cubed_smoke(self):
        """A 24^3 two-phase run consumes per-phase strength calibration."""
        _run_and_assert_demo(
            DEMO_01,
            WU_24_OUTPUT,
            WU_24_PVD_NAME,
            config_path=WU_24_CONFIG,
        )
