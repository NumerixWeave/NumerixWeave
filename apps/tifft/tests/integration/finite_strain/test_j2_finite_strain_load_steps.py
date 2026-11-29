"""Incremental finite-strain J2 driver: a multiplicative pure-shear ramp through UnifiedSimManager.

Each increment converges with MINRES (the plastic consistent tangent is
symmetric indefinite, so CG stalls), ``barF`` telescopes as
``diag(1+λ, 1/(1+λ), 1)``, and plastic strain accumulates through the per-step
history rollover.
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np
import taichi as ti

# ---------------------------------------------------------------------------
# FFT integration seam (UnifiedSimManager, J2 + MINRES).
# ---------------------------------------------------------------------------
_FFT_DIMS = [3, 3, 3]


def _j2_fft_config(out_dir: Path, n_steps: int, fxx_end: float) -> dict[str, Any]:
    """Two-phase J2FiniteStrain, finite_strain, multiplicative pure-shear ramp, MINRES."""
    f_fields = ["F_xx", "F_xy", "F_xz", "F_yx", "F_yy", "F_yz", "F_zx", "F_zy", "F_zz"]
    diag = {"F_yy": 1.0, "F_zz": 1.0}
    comps: list[dict[str, Any]] = []
    for f in f_fields:
        if f == "F_xx":
            comps.append(
                {
                    "field": "F_xx",
                    "value": {
                        "type": "ramp",
                        "start": 1.0,
                        "end": fxx_end,
                        "t_start": 0.0,
                        "t_end": 1.0,
                    },
                }
            )
        else:
            comps.append({"field": f, "value": float(diag.get(f, 0.0))})
    return {
        "version": "1.0",
        "name": "incremental_j2_minres",
        "grid": {
            "dims": _FFT_DIMS,
            "spacing": 1.0 / _FFT_DIMS[0],
            "dim": 3,
            "periodic": True,
        },
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "finite_strain",
                "analysis_type": "quasi_static",
            },
            "damage": {"enabled": False, "model": "none", "coupling": "staggered"},
        },
        "materials": [
            {
                "id": 0,
                "phase": "matrix",
                "type": "J2FiniteStrain",
                "Plastic": {"K": 0.833, "mu": 0.386, "H": 0.1, "tauy0": 0.01},
            },
            {
                "id": 1,
                "phase": "inclusion",
                "type": "J2FiniteStrain",
                "Plastic": {"K": 0.833, "mu": 0.386, "H": 0.1, "tauy0": 0.02},
            },
        ],
        "microstructure": {
            "type": "random_spheres",
            "params": {
                "nphases": 2,
                "volume_fraction": 0.25,
                "r_min": 1.0,
                "r_max": 1.0,
                "seed": 7,
            },
        },
        "loading": {
            "control": "deformation_gradient",
            "schedule": "multiplicative_pure_shear",
            "components": comps,
        },
        "solver": {
            "time": {"total": 1.0, "n_steps": n_steps, "dt": 1.0 / n_steps},
            "fft": {
                "backend": "pytorch",
                "scheme": "standard",
                "laplacian_scheme": "standard",
            },
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "minres",
                "preconditioner": "none",
                "rtol": 1e-6,
                "atol": 1e-8,
                "maxiter": 300,
            },
        },
        "output": {
            "directory": str(out_dir),
            "frequency": 1,
            "format": "npz",
            "fields": ["P", "F"],
        },
        "optimization": {"ti_type": "f64"},
        "debug": {"print_solver_diagnostics": False},
    }


def test_pure_shear_ramp_converges_each_increment_and_accumulates_plastic_strain(
    tmp_path,
) -> None:
    from tifft.Sim_managers.config.schema import SimConfig
    from tifft.Sim_managers.unified_manager import UnifiedSimManager

    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    ti.set_logging_level("critical")
    mgr = UnifiedSimManager(config=SimConfig(**_j2_fft_config(tmp_path, n_steps=3, fxx_end=1.06)))
    results = list(mgr.run())

    assert len(results) == 3
    for k, (r, lam) in enumerate(zip(results, (0.02, 0.04, 0.06), strict=True)):
        mech = r.diagnostics.get("mech", {})
        assert mech.get("converged") is True, f"step {k} did not converge: {mech}"
        assert 0 < int(mech.get("newton_iterations", -1)) <= 10, mech
        barF = np.asarray(r.diagnostics.get("barF"), dtype=float)
        np.testing.assert_allclose(barF[0, 0], 1.0 + lam, atol=1e-9)
        np.testing.assert_allclose(barF[1, 1], 1.0 / (1.0 + lam), atol=1e-9)
    # ep accumulates only if be_t/ep_t/F_t roll over between increments.
    assert float(mgr._bridge._sim_data.ep_t.to_numpy().mean()) > 1e-6
