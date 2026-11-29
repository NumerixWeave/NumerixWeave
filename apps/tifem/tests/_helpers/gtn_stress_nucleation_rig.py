"""Uniaxial-strain HEX8 column for classical GTN stress nucleation through ``UnifiedSimManager``.

A 1 x 1 x 2 column (unit cube elements) has every lateral DOF held at zero and the axial
displacement of its top plane following a table of nominal strain against time; the
bottom plane is held. On the explicit route the middle plane is prescribed too, so the
kinematics are exact; on the quasi-static route it is free and Newton finds it. The card is
a rate-independent PowerLaw matrix with ``q2 = 0`` and no strain nucleation, so the porosity
increase is the stress-nucleated part alone (there is no plastic dilatation). Units are MPa,
mm and s.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import yaml

from tifem.Sim_managers.unified_manager import UnifiedSimManager

E, NU = 2.0e5, 0.3
SIGMA0, EPS0, HARD_N = 300.0, 0.2, 1.0
F0 = 0.01
RHO = 7800.0
STRESS_NUCLEATION = {"enabled": True, "f_N": 0.04, "s_N": 100.0, "sig_N": 1300.0}


def write_column(directory: Path) -> Path:
    """Write the 1 x 1 x 2 HEX8 column as an Abaqus input with plane node sets z0..z2."""
    xy = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    lines = ["*NODE"]
    for level in range(3):
        for corner, (x, y) in enumerate(xy):
            lines.append(f"{4 * level + corner + 1}, {x}, {y}, {float(level)}")
    lines.append("*ELEMENT, TYPE=C3D8")
    for element in range(2):
        nodes = [4 * element + c + 1 for c in range(4)] + [4 * element + c + 5 for c in range(4)]
        lines.append(", ".join(map(str, (element + 1, *nodes))))
    lines.extend(("*ELSET, ELSET=1", "1, 2"))
    lines.extend(("*NSET, NSET=all", ", ".join(str(n) for n in range(1, 13))))
    for level in range(3):
        lines.extend((f"*NSET, NSET=z{level}", ", ".join(str(4 * level + c + 1) for c in range(4))))
    path = directory / "column.inp"
    path.write_text("\n".join(lines) + "\n")
    return path


def build(
    directory: Path,
    *,
    analysis: str,
    strain_table: list[tuple[float, float]],
    dt: float,
    stress_nucleation: dict | None = STRESS_NUCLEATION,
    gtn: dict | None = None,
    restart: dict | None = None,
    cutback: bool = False,
    update_flag: str = "implicit",
    strain_rate: float | None = None,
    thermal: bool = False,
) -> UnifiedSimManager:
    """Build the column manager; ``strain_table`` is ``[(t, nominal axial strain), ...]``.

    On the explicit route ``strain_rate`` replaces the table by a constant prescribed
    velocity of the planes (nominal strain rate, 1/s); the explicit checkpoint refuses
    time-varying prescribed motion, so a restartable run uses this form. ``thermal`` couples
    the heat equation (``StaggeredMultiPhysicsStrategy``); the analysis may then also be
    ``implicit_dynamic``.
    """
    directory.mkdir(parents=True, exist_ok=True)
    mesh = write_column(directory)
    explicit = analysis == "explicit_dynamic"
    implicit_solver = {"type": "newton_raphson", "rtol": 1e-10, "atol": 1e-12, "maxiter": 50}
    dirichlet = [
        {"field": "displacement", "region": "all", "components": ["x", "y"], "value": 0.0},
        {"field": "displacement", "region": "z0", "components": ["z"], "value": 0.0},
    ]
    for level in (1, 2) if explicit else (2,):
        if strain_rate is not None:
            assert explicit
            dirichlet.append(
                {
                    "field": "velocity",
                    "region": f"z{level}",
                    "components": ["z"],
                    "value": level * strain_rate,
                }
            )
            continue
        dirichlet.append(
            {
                "field": "displacement",
                "region": f"z{level}",
                "components": ["z"],
                "value": {
                    "type": "tabular",
                    "table": [[t, level * strain] for t, strain in strain_table],
                },
            }
        )
    card_gtn = {
        "q1": 1.5,
        "q2": 0.0,
        "fc": 0.15,
        "ff": 0.25,
        "f_N": 0.0,
        "initial_void_fraction": F0,
        "update_flag": update_flag,
    }
    if stress_nucleation is not None:
        card_gtn["stress_nucleation"] = dict(stress_nucleation)
    card_gtn.update(gtn or {})
    total = strain_table[-1][0]
    n_steps = round(total / dt)
    solver = {"type": "explicit_central_diff"} if explicit else implicit_solver
    raw = {
        "name": "gtn_stress_nucleation_column",
        "mesh": {"file": str(mesh), "element_type": "hex8", "integration": "full"},
        "physics": {
            "mechanics": {"analysis_type": analysis, "formulation": "total_lagrangian"},
            "damage": {"enabled": True, "model": "gtn"},
        },
        "materials": [
            {
                "id": 1,
                "regions": [1],
                "type": "PowerLawModel",
                "Elastic": {"E": E, "nu": NU, "rho": RHO},
                "Plastic": {
                    "sigma0": SIGMA0,
                    "eps0": EPS0,
                    "n": HARD_N,
                    "edot0": 1.0,
                    "m": 0.0,
                    "k": 0.0,
                    "T_melt": 1793.0,
                },
                "Thermal": {"specific_heat": 4.6e8, "QT_factor": 0.0},
                "GTN": card_gtn,
            }
        ],
        "boundary_conditions": {"dirichlet": dirichlet},
        "solver": {
            "time": {
                "total": total,
                "dt": dt,
                **({} if explicit else {"n_steps": n_steps}),
                "cutback": {"enabled": cutback, "max_cuts": 2},
            },
            "mechanical": solver,
        },
        "optimization": {"field_allocation": "global", "ti_type": "f64"},
        "output": {
            "directory": str(directory / "out"),
            "format": "npz",
            "frequency": 1000000,
            "fields": ["stress", "peeq", "volfrc", "snumx"],
        },
    }
    if thermal:
        raw["physics"]["thermal"] = {"enabled": True}
        raw["materials"][0]["Thermal"]["conductivity"] = 50.0
        raw["solver"]["thermal"] = {}
    if restart is not None:
        raw["restart"] = restart
    path = directory / "column.yaml"
    path.write_text(yaml.safe_dump(raw))
    return UnifiedSimManager(config_path=path)


def step(manager: UnifiedSimManager):
    """Advance one accepted step outside ``run()``."""
    result = manager.strategy._advance()
    assert result.converged
    manager.strategy._time = result.time
    manager.strategy._step_count = result.step
    return result


def gaussian_integral(u_from: float, u_to: float, params: dict = STRESS_NUCLEATION) -> float:
    """Exact integral of the stress-nucleation rate B(u) du between two driver values."""
    f_n, s_n, sig_n = params["f_N"], params["s_N"], params["sig_N"]
    scale = s_n * math.sqrt(2.0)
    return 0.5 * f_n * (math.erf((u_to - sig_n) / scale) - math.erf((u_from - sig_n) / scale))


def gp_state(manager: UnifiedSimManager) -> dict[str, np.ndarray]:
    """Per-GP porosity, running maximum and driver ``sigma_bar + p`` in original element order."""
    fields = manager.fields
    return {
        name: fields.to_original_numpy(name).copy()
        for name in ("VolFrc", "SNUMX", "Hydro", "PEEQ", "Stress", "IsNuc")
    }
