"""Elastic FFT homogenization through ``UnifiedSimManager``: a homogeneous medium
returns uniform strain and Hooke stress on even, odd and rectangular grids, and
a heterogeneous cell gives a ``dx``-invariant mean stress for every scheme.
"""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti

from tifft.Sim_managers.config.schema import SimConfig
from tifft.Sim_managers.unified_manager import UnifiedSimManager

SHEAR = 0.386
EPS_XY = 0.01


def _config(name, dims, spacing, scheme, inclusion, microstructure, outdir, maxiter=500):
    return {
        "version": "1.0",
        "name": name,
        "grid": {"dims": list(dims), "dim": 3, "periodic": True, "spacing": spacing},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "small_strain",
                "analysis_type": "quasi_static",
            }
        },
        "materials": [
            {"id": 0, "phase": "matrix", "type": "Elastic", "Elastic": {"K": 0.833, "G": SHEAR}},
            {"id": 1, "phase": "inclusion", "type": "Elastic", "Elastic": inclusion},
        ],
        "microstructure": {"type": "random_spheres", "params": microstructure},
        "loading": {
            "control": "strain",
            "components": [
                {"field": f, "value": EPS_XY if f == "eps_xy" else 0.0}
                for f in ("eps_xx", "eps_yy", "eps_zz", "eps_xy", "eps_yz", "eps_zx")
            ],
        },
        "solver": {
            "time": {"total": 1.0, "n_steps": 1, "dt": 1.0},
            "fft": {
                "backend": "pytorch",
                "mechanical_scheme": scheme,
                "phase_field_scheme": "standard",
            },
            "mechanical": {
                "type": "implicit_stag",
                "linear_solver": "cg",
                "preconditioner": "none",
                "rtol": 1e-10,
                "atol": 1e-12,
                "maxiter": maxiter,
            },
        },
        "output": {"directory": outdir, "frequency": 1, "format": "npz", "fields": ["stress"]},
        "optimization": {"ti_type": "f64"},
    }


def _solve(cfg):
    bridge = UnifiedSimManager(config=SimConfig(**cfg))._bridge
    applied = np.zeros((3, 3))
    applied[0, 1] = applied[1, 0] = EPS_XY
    diag = bridge.mech_step(0, applied, 1.0)
    ti.sync()
    assert diag["converged"]
    return bridge._sim_data.strain.to_numpy(), bridge._sim_data.stress.to_numpy()


@pytest.mark.parametrize(
    ("dims", "spacing", "scheme"),
    [
        ((8, 8, 8), 1.0, "standard"),
        ((9, 9, 9), 1.0, "standard"),
        ((6, 8, 10), [0.25, 0.25, 0.89], "rotated"),
    ],
)
def test_homogeneous_medium_gives_uniform_hooke_response(dims, spacing, scheme):
    """Two phases with identical stiffness: no fluctuation and ``sigma_xy = 2 G eps_xy``."""
    cfg = _config(
        f"homogeneous_{scheme}_{dims[0]}",
        dims,
        spacing,
        scheme,
        inclusion={"K": 0.833, "G": SHEAR},
        microstructure={
            "nphases": 2,
            "volume_fraction": 0.2,
            "r_min": 1.0,
            "r_max": 2.0,
            "seed": 0,
        },
        outdir="/tmp/nw_homog_test",
    )
    strain, stress = _solve(cfg)
    assert strain[..., 0, 1].std() < 1e-9
    assert strain[..., 0, 1].mean() == pytest.approx(EPS_XY, abs=1e-12)
    assert stress[..., 0, 1].std() < 1e-9
    assert stress[..., 0, 1].mean() == pytest.approx(2.0 * SHEAR * EPS_XY, abs=1e-9)


@pytest.mark.parametrize("scheme", ["standard", "rotated", "fd", "central"])
def test_mean_stress_is_independent_of_voxel_size(scheme):
    """``get_q`` carries the physical ``2 pi w / (N dx)``, so every scheme is dx-invariant."""
    sig = {}
    for spacing in (1.0, 4.0):
        cfg = _config(
            f"dxinv_{scheme}_{spacing}",
            (11, 11, 11),
            spacing,
            scheme,
            inclusion={"K": 8.33, "G": 3.86},
            microstructure={
                "nphases": 2,
                "volume_fraction": 0.15,
                "r_min": 1.0,
                "r_max": 2.0,
                "seed": 1,
            },
            outdir="/tmp/nw_dxinv",
            maxiter=600,
        )
        sig[spacing] = float(_solve(cfg)[1][..., 0, 1].mean())
    assert abs(sig[1.0] - sig[4.0]) / max(abs(sig[1.0]), 1e-30) < 1e-9
