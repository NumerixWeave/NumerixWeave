"""Three-element HEX8 column whose every node follows a prescribed axial ramp.

Lateral motion is held and every node's axial motion is prescribed, so no DOF is free: each
element's state depends only on its own card and the imposed motion. A grouped run of several
cards must therefore match, element by element, the one-card run of each element's owner.
Same construction as ``_prescribed_column`` in ``test_explicit_grouped_rate_form.py``.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import yaml

from _helpers.tiny_hex8_mesh import hex8_box

DT = 0.01
STRAIN = 0.004  # axial strain added per step (3 steps)
T0 = 293.15
OWNER_HISTORY = ("Stress", "Strain", "PEEQ", "El_Temp")


def prescribed_column(directory, cards, owners, formulation, analysis="explicit_dynamic"):
    """``UnifiedSimManager`` for ``cards`` (``{id: card}``) owning the elements as ``owners``."""
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    directory.mkdir(parents=True, exist_ok=True)
    mesh = hex8_box((1, 1, 3), (1.0, 1.0, 3.0), {})
    path = directory / "column.inp"
    lines = ["*NODE"]
    lines.extend(f"{node}, {x}, {y}, {z}" for node, (x, y, z) in enumerate(mesh.XYZnp, 1))
    lines.append("*ELEMENT, TYPE=C3D8")
    for eid, nodes in enumerate(mesh.get_connectivity_per_type()[0], 1):
        lines.append(", ".join(map(str, (eid, *(nodes + 1)))))
    for owner in dict.fromkeys(owners):
        members = (str(e) for e, actual in enumerate(owners, 1) if actual == owner)
        lines.extend((f"*ELSET, ELSET={owner}", ", ".join(members)))
    dirichlet = [{"field": "displacement", "region": "all", "components": ["x", "y"], "value": 0.0}]
    for level in range(4):
        ids = np.flatnonzero(mesh.XYZnp[:, 2] == level) + 1
        lines.extend((f"*NSET, NSET=z{level}", ", ".join(map(str, ids))))
        dirichlet.append(
            {
                "field": "displacement",
                "region": f"z{level}",
                "components": ["z"],
                "value": {
                    "type": "ramp",
                    "start": 0.0,
                    "end": 3.0 * STRAIN * level,
                    "t_start": 0.0,
                    "t_end": 3.0 * DT,
                },
            }
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if analysis == "explicit_dynamic":
        solver = {
            "time": {"total": 3 * DT, "dt": DT, "cfl_factor": 0.8},
            "mechanical": {"type": "explicit_central_diff"},
        }
    else:
        solver = {
            "time": {"total": 3 * DT, "dt": DT, "n_steps": 3},
            "mechanical": {
                "type": "newton_krylov",
                "linear_solver": "cg",
                "preconditioner": "diagonal",
                "rtol": 1.0e-11,
                "atol": 1.0e-14,
                "maxiter": 50,
            },
        }
    raw = {
        "name": "generated_prescribed_column",
        "mesh": {"file": str(path), "element_type": "hex8", "integration": "full"},
        "physics": {"mechanics": {"analysis_type": analysis, "formulation": formulation}},
        "materials": [
            {**deepcopy(card), "id": owner, "regions": [owner]} for owner, card in cards.items()
        ],
        "boundary_conditions": {"dirichlet": dirichlet, "loads": []},
        "solver": solver,
        "optimization": {"field_allocation": "global", "enable_permutation": False},
        "output": {"directory": str(directory / "out"), "format": "npz", "fields": []},
    }
    config_path = directory / "column.yaml"
    config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return UnifiedSimManager(config_path=config_path)


def owner_history(sim):
    """Run the three steps; return the per-element history fields in original element order."""
    strategy = sim.strategy
    strategy.initialize()
    for step in range(3):
        result = strategy._advance_execution_step(step)
        assert result.converged, (step, result)
        strategy._time = result.time
    history = {name: sim.fields.to_original_numpy(name) for name in OWNER_HISTORY}
    history["El_Temp"] = history["El_Temp"] - T0
    return history
