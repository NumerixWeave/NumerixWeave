"""The phase-field residual never assembles the mechanical nodal loads.

A traction is a nodal force vector; the scalar phase-field residual used to assemble it into a
scalar buffer, which fails to compile (a quasi-static phase-field run with a traction could not
take a step). The phase-field operators get the mechanical boundary context without its loads,
as the thermal operator does, and keep its constraints.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("fresh_taichi_cpu_runtime_per_test")

NZ = 3
TRACTION = 2.0e5  # nodal force on each top node [N]


def _write_bar(path):
    nodes = [(i, j, k) for k in range(NZ + 1) for j in range(2) for i in range(2)]
    idx = {n: m + 1 for m, n in enumerate(nodes)}
    lines = ["*NODE"] + [f"{idx[n]}, {n[0]}.0, {n[1]}.0, {n[2]}.0" for n in nodes]
    lines.append("*ELEMENT, TYPE=C3D8")
    for e in range(NZ):
        conn = [(0, 0, e), (1, 0, e), (1, 1, e), (0, 1, e)]
        conn += [(0, 0, e + 1), (1, 0, e + 1), (1, 1, e + 1), (0, 1, e + 1)]
        lines.append(f"{e + 1}, " + ", ".join(str(idx[c]) for c in conn))
    lines += ["*ELSET, ELSET=0", ", ".join(str(e + 1) for e in range(NZ))]
    for name, ids in {
        "z0": [idx[n] for n in nodes if n[2] == 0],
        "zN": [idx[n] for n in nodes if n[2] == NZ],
    }.items():
        lines += [f"*NSET, NSET={name}", ", ".join(map(str, sorted(ids)))]
    path.write_text("\n".join(lines) + "\n")
    return path


def test_quasi_static_phase_field_with_a_traction_runs(tmp_path):
    from tifem.Sim_managers.config.schema import SimConfig
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    raw = {
        "name": "pf_traction",
        # canonical default a1 = 1 is below the AT1 onset floor m + a2 = 2
        "allow_pfczm_nonconvex_onset": True,
        "mesh": {
            "file": str(_write_bar(tmp_path / "bar.inp")),
            "element_type": "hex8",
            "dim": 3,
            "scale_factor": 1e-3,
        },
        "physics": {
            "mechanics": {
                "enabled": True,
                "formulation": "total_lagrangian",
                "analysis_type": "quasi_static",
            },
            "damage": {
                "enabled": True,
                "model": "phase_field",
                "pf_type": "spall",
                "solver_approach": "history",
            },
        },
        "materials": [
            {
                "id": 0,
                "regions": [0],
                "type": "Elastic",
                "Elastic": {"E": 200e9, "nu": 0.3, "rho": 7850.0},
                "PF_model": {
                    "pf_type": "spall",
                    "params": {
                        "Gc": 2700.0,
                        "ell": 1.0e-3,
                        "xi": 1.0,
                        "a1": 1.0,
                        "a2": 0.0,
                        "kappa": 1e-8,
                    },
                },
            }
        ],
        "boundary_conditions": {
            "dirichlet": [
                {
                    "field": "displacement",
                    "region": "z0",
                    "components": ["x", "y", "z"],
                    "value": 0.0,
                }
            ],
            "loads": [{"type": "traction", "region": "zN", "value": [0.0, 0.0, TRACTION]}],
        },
        "solver": {
            "time": {"total": 2.0, "dt": 1.0},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "rtol": 1e-10,
            },
            "damage": {
                "type": "staggered_iteration",
                "max_stagger": 1,
                "phi_solver": {"type": "cg", "rtol": 1e-12, "maxiter": 500},
            },
        },
        "output": {"directory": str(tmp_path / "out"), "frequency": 1000, "fields": []},
        "optimization": {"ti_type": "f64"},
    }
    manager = UnifiedSimManager(config=SimConfig(**raw))
    operators = manager.components.fe_operators
    mechanical_context = operators["mechanical"].bc_context
    phase_context = operators["phase_field"].bc_context
    assert mechanical_context.loads
    assert not phase_context.loads and not phase_context.explicit_loads
    assert phase_context.constraints is mechanical_context.constraints

    manager.strategy.execute()

    sim = manager.strategy._get_sim()
    displacement = sim.Displacement.to_numpy()
    assert np.isfinite(displacement).all()
    # The traction pulls the top face up.
    assert displacement[-1, 2] > 0.0
    assert np.isfinite(sim.Phi.to_numpy()).all()
