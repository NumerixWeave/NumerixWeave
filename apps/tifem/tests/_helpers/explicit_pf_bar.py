"""Minimal explicit TL phase-field bar config, the one route that implements ``crack_normal``.

Validates as a ``SimConfig`` without reading the mesh file; used by the experimental-option
tests to select the experimental ``deviatoric_spall_closure: crack_normal`` value.
"""

from __future__ import annotations

from typing import Any


def config(closure: str = "none", opt_in: bool | None = None) -> dict[str, Any]:
    """Raw ``SimConfig`` dict; ``opt_in`` sets the top-level ``allow_experimental`` when given."""
    raw: dict[str, Any] = {
        "name": "experimental_opt_in",
        "mesh": {"file": "unused.inp", "element_type": "hex8", "dim": 3},
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "total_lagrangian",
                "analysis_type": "explicit_dynamic",
            },
            "damage": {
                "enabled": True,
                "model": "phase_field",
                "pf_type": "spall",
                "solver_approach": "damage_solver",
            },
        },
        "materials": [
            {
                "id": 0,
                "regions": [0],
                "type": "JohnsonCook",
                "Physical": {"rho": 7850.0, "cp": 450.0, "taylor_quinney": 0.9},
                "Elastic": {"E": 210.0e9, "nu": 0.30},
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
                "PF_model": {
                    "pf_type": "spall",
                    "params": {
                        "model": "canonical",
                        "Gc": 1.0,
                        "ell": 5.0e-4,
                        "xi": 1.0,
                        "a1": 1.0,
                        "a2": 0.0,
                    },
                    "deviatoric_spall_closure": closure,
                },
            }
        ],
        "boundary_conditions": {
            "dirichlet": [
                {"field": "velocity", "region": "zmin", "components": ["z"], "value": -150.0},
                {"field": "velocity", "region": "zmax", "components": ["z"], "value": 150.0},
            ]
        },
        "solver": {
            "time": {
                "total": 1.0e-3,
                "dt": 2.0e-9,
                "n_steps": 30,
                "integrator": {"type": "central_difference"},
            },
            "mechanical": {"type": "explicit_central_diff"},
            "damage": {
                "type": "staggered_iteration",
                "max_stagger": 1,
                "phi_solver": {"type": "fista", "rtol": 1.0e-8, "maxiter": 200},
            },
        },
        "output": {"directory": "unused", "mode": "step_count", "frequency": 1000},
        "optimization": {"ti_type": "f64"},
        # the canonical default a1 = 1 is below the AT1 onset floor m + a2 = 2
        "allow_pfczm_nonconvex_onset": True,
    }
    if opt_in is not None:
        raw["allow_experimental"] = opt_in
    return raw
