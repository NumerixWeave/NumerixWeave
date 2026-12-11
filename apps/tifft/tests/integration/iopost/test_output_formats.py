"""Output formats end to end: FastDump through ``TifftOutputManager`` and the
``output.format: vti`` run that post-converts to ``.vti`` files plus a ``.pvd`` index.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import taichi as ti

from tifft.Sim_managers.config.schema import OutputConfig, SimConfig
from tifft.Sim_managers.factories import OutputFactory
from tifft.Sim_managers.unified_manager import UnifiedSimManager
from tiprpo.post import VoxelFieldDumper

FASTDUMP_DIMS = (8, 8, 4)


def test_fastdump_steps_round_trip_bit_identically(tmp_path: Path) -> None:
    """N dumps + finalize: per-step field files, requested fields only, native dtypes, no .tmp."""
    cfg = OutputConfig(
        directory=tmp_path / "results",
        format="fastdump",
        frequency=1,
        fields=["stress", "strain", "damage"],
    )
    mgr = OutputFactory.build(cfg, sim_name="fd")

    expected: dict[int, dict[str, np.ndarray]] = {}
    for step in range(5):
        rng = np.random.default_rng(1000 + step)
        fields = {
            "stress": rng.standard_normal((*FASTDUMP_DIMS, 6)).astype(np.float32),
            "strain": rng.standard_normal((*FASTDUMP_DIMS, 6)).astype(np.float32),
            "damage": rng.random(FASTDUMP_DIMS).astype(np.float16),
        }
        expected[step] = fields
        out = mgr.dump(
            step=step,
            fields={**fields, "not_requested": np.ones(FASTDUMP_DIMS)},
            time=0.1 * step,
        )
        assert out == cfg.directory / f"t{step:06d}"

    assert mgr.finalize() is None

    for step, fields in expected.items():
        step_dir = cfg.directory / f"t{step:06d}"
        assert (step_dir / "meta.json").exists()
        back = VoxelFieldDumper.load_step(step_dir)
        assert set(back) == {"stress", "strain", "damage"}
        for name, arr in fields.items():
            assert back[name].dtype == arr.dtype
            np.testing.assert_array_equal(back[name], arr)
        single = VoxelFieldDumper.load_step(step_dir, field="damage")
        assert single.dtype == np.float16
        np.testing.assert_array_equal(single, fields["damage"])

    assert list(cfg.directory.rglob("*.tmp")) == []


def _tiny_config_dict(out_dir: Path, n_steps: int = 1) -> dict[str, Any]:
    """4^3 elastic + phase-field run in the shape of demo 01, with vti output."""
    return {
        "version": "1.0",
        "name": "vti_round_trip",
        # canonical default a1 = 1 is below the AT1 onset floor m + a2 = 2
        "allow_pfczm_nonconvex_onset": True,
        "grid": {"dims": [4, 4, 4], "spacing": 0.25, "dim": 3, "periodic": True},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "small_strain",
                "analysis_type": "quasi_static",
            },
            "damage": {
                "enabled": True,
                "model": "phase_field",
                "coupling": "staggered",
                "pf_type": "spall",
                "pf_viscosity": 0.0,
            },
        },
        "materials": [
            {
                "id": 0,
                "phase": "matrix",
                "type": "Elastic",
                "Elastic": {"K": 17.3e3, "G": 8.0e3},
                "PF_model": {
                    "pf_type": "spall",
                    "params": {"Gc": 4.7, "ell": 0.125, "xi": 1.0, "a1": 1.0, "a2": 0.0},
                },
            },
            {
                "id": 1,
                "phase": "inclusion",
                "type": "Elastic",
                "Elastic": {"K": 5.77e3, "G": 1.0e3},
                "PF_model": {
                    "pf_type": "spall",
                    "params": {"Gc": 1.7, "ell": 0.1875, "xi": 1.0, "a1": 1.0, "a2": 0.0},
                },
            },
        ],
        "microstructure": {
            "type": "random_spheres",
            "params": {
                "nphases": 2,
                "volume_fraction": 0.10,
                "r_min": 1.0,
                "r_max": 1.0,
                "seed": 7,
            },
        },
        "loading": {
            "control": "strain",
            "components": [
                {
                    "field": "eps_xx",
                    "value": {
                        "type": "ramp",
                        "start": 0.0,
                        "end": 0.001,
                        "t_start": 0.0,
                        "t_end": 1.0,
                    },
                },
                {"field": "eps_yy", "value": 0.0},
                {"field": "eps_zz", "value": 0.0},
                {"field": "eps_xy", "value": 0.0},
                {"field": "eps_yz", "value": 0.0},
                {"field": "eps_zx", "value": 0.0},
            ],
        },
        "solver": {
            "time": {"total": 1.0, "n_steps": n_steps, "dt": 1.0 / max(n_steps, 1)},
            "fft": {
                "backend": "pytorch",
                "scheme": "standard",
                "laplacian_scheme": "standard",
            },
            "mechanical": {
                "type": "implicit_stag",
                "linear_solver": "cg",
                "preconditioner": "none",
                "rtol": 1.0e-6,
                "atol": 1.0e-7,
                "maxiter": 50,
            },
            "damage": {
                "type": "staggered_iteration",
                "max_stagger": 2,
                "stagger_tol": 1.0e-6,
                "phi_solver": {
                    "type": "fista",
                    "rtol": 1.0e-7,
                    "maxiter": 50,
                    "preconditioner": "none",
                },
            },
        },
        "output": {
            "directory": str(out_dir),
            "frequency": 1,
            "format": "vti",
            "fields": ["stress", "strain", "damage", "phase_indicator"],
        },
        "optimization": {"ti_type": "f64"},
        "debug": {"print_solver_diagnostics": False},
    }


def test_vti_run_emits_one_vti_per_step_and_a_pvd_index(tmp_path: Path) -> None:
    n_steps = 3
    ti.set_logging_level("critical")
    out_dir = tmp_path / "results"
    UnifiedSimManager(config=SimConfig(**_tiny_config_dict(out_dir, n_steps=n_steps))).run()

    pvd_files = sorted(out_dir.glob("*.pvd"))
    assert len(pvd_files) == 1
    assert pvd_files[0].read_text().count("<DataSet ") == n_steps
    vti_files = sorted(out_dir.glob("*.vti"))
    assert len(vti_files) == n_steps

    vtk = pytest.importorskip("vtk")
    reader = vtk.vtkXMLImageDataReader()
    reader.SetFileName(str(vti_files[0]))
    reader.Update()
    image = reader.GetOutput()
    # Cell-centred topology: one extra node per axis, fields on cell data.
    assert tuple(image.GetDimensions()) == (5, 5, 5)
    assert image.GetPointData().GetNumberOfArrays() == 0
    cell_data = image.GetCellData()
    for name in ("stress", "strain", "damage", "phase_indicator"):
        arr = cell_data.GetArray(name)
        assert arr is not None, name
        assert arr.GetNumberOfTuples() == 64
