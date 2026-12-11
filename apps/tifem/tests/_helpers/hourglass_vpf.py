"""Explicit TL Johnson-Cook + coupled phase-field configs for the VPF hourglass-control tests.

``jc_pf_config`` is a fem/12-like raw config (AISI 4340 Johnson-Cook, coupled spall + ASB
phase field, explicit forward-Euler damage) on an in-memory mesh; ``build_vpf_manager``
constructs (does not run) its ``UnifiedSimManager``; ``mean_lnJ`` is the per-element ln det
of the mean deformation gradient, the measure compared across integration rules.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from tifem.Elements.hex8_hourglass import hex8_mean_geometry

# AISI 4340, as in examples/fem/demos/12_expdyn_tl_jc_coupled_pff.
RHO = 7850.0
E_MOD = 210.0e9
NU = 0.30
MU = E_MOD / (2.0 * (1.0 + NU))
K_BULK = E_MOD / (3.0 * (1.0 - 2.0 * NU))


def jc_pf_config(
    tmp_path: Path,
    *,
    hourglass: bool,
    integration: str = "reduced",
    closure: str = "none",
    total_time: float = 1.0e-6,
    impact_speed: float | None = None,
    pf_viscosity: float = 1.0e-6,
) -> dict[str, Any]:
    """Raw explicit TL JC + coupled PF config; ``impact_speed`` adds the demo's braked-wall impact."""
    raw: dict[str, Any] = {
        "name": "vpf_hourglass",
        # the demo spall card (b = 5e-4) is above the PF-CZM onset-convexity limit for its l_ch
        "allow_pfczm_nonconvex_onset": True,
        "mesh": {
            "file": str(tmp_path / "mesh.inp"),
            "element_type": "hex8",
            "integration": integration,
            "hourglass_control": "deviatoric_fluctuation" if hourglass else "none",
        },
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "total_lagrangian",
                "analysis_type": "explicit_dynamic",
            },
            "damage": {
                "enabled": True,
                "model": "phase_field",
                "coupling": "staggered",
                "pf_type": "coupled",
                "solver_approach": "explicit",
                "pf_viscosity": pf_viscosity,
                "pf_viscosity_asb": pf_viscosity,
            },
        },
        "materials": [
            {
                "id": 0,
                "regions": [0],
                "type": "JohnsonCook",
                "Physical": {"rho": RHO, "cp": 450.0, "taylor_quinney": 0.9},
                "Elastic": {"E": E_MOD, "nu": NU},
                "Plastic": {
                    "A": 792.0e6,
                    "B": 510.0e6,
                    "n": 0.26,
                    "C": 0.014,
                    "m": 1.03,
                    "edot0": 1.0,
                    "T_ref": 293.0,
                    "T_melt": 1793.0,
                },
                "Thermal": {"thermal_expansion": 12.0e-6, "conductivity": 50.0},
                "PF_model": {
                    "pf_type": "coupled",
                    "deviatoric_spall_closure": closure,
                    "params": {
                        "asb": {
                            "model": "canonical",
                            "Gc": 1.0e3,
                            "ell": 5.0e-4,
                            "xi": 1.0,
                            "a1": 1.0,
                            "a2": 0.0,
                        },
                        "spall": {
                            "model": "zhang_spall_pfczm",
                            "Gf": 2.7e3,
                            "ft": 0.85e9,
                            "b": 5.0e-4,
                            "volumetric_tangent": "elastic_bulk",
                            "kappa": 1.0e-8,
                            "eta_d": 1.0e-6,
                        },
                    },
                },
            }
        ],
        "boundary_conditions": {},
        "solver": {
            "time": {"total": total_time, "dt": "auto", "cfl_factor": 0.6},
            "mechanical": {"type": "explicit_central_diff"},
        },
        "output": {"directory": str(tmp_path / "out"), "frequency": 1_000_000_000, "fields": []},
        "optimization": {"ti_type": "f64"},
    }
    if impact_speed is not None:
        raw["boundary_conditions"] = {
            "initial_velocity": [{"region": "all", "components": ["z"], "value": -impact_speed}],
            "dirichlet": [
                {
                    "field": "velocity",
                    "region": "impact_face",
                    "components": ["z"],
                    "value": {
                        "type": "cosine_ramp",
                        "start": -impact_speed,
                        "end": 0.0,
                        "t_start": 0.0,
                        "t_end": 1.0e-7,
                    },
                }
            ],
        }
    return raw


def build_vpf_manager(monkeypatch: Any, mesh: Any, raw: dict[str, Any]) -> Any:
    """Construct (not run) a ``UnifiedSimManager`` on ``mesh`` with MeshFactory patched."""
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.factories.mesh_factory import MeshFactory
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    monkeypatch.setattr(MeshFactory, "create", staticmethod(lambda _config: mesh))
    return UnifiedSimManager(config=SimConfig(**raw))


def sim_reference_cells(sim: Any) -> np.ndarray:
    """Reference nodal coordinates per element (NELM, 8, 3) in the sim's element order."""
    return np.asarray(sim.position.to_numpy(), dtype=np.float64)[sim.ICON.to_numpy()]


def mean_lnJ(sim: Any, cells: np.ndarray | None = None) -> np.ndarray:
    """ln det of the element mean deformation gradient I + sum_a u_a (x) gbar_a, shape (NELM,)."""
    cells = sim_reference_cells(sim) if cells is None else cells
    gbar = hex8_mean_geometry(cells).mean_gradients
    U = np.asarray(sim.Displacement.to_numpy(), dtype=np.float64)[sim.ICON.to_numpy()]
    F = np.eye(3) + np.einsum("eai,eaj->eij", U, gbar)
    return np.log(np.linalg.det(F))
