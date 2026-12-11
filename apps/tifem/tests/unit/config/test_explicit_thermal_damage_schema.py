"""Explicit phase-field settings with the thermal PDE: what the stagger runs and what it refuses.

Explicit dynamics with ``physics.thermal.enabled`` runs through the thermo-mechanical stagger,
which steps the mechanics with the explicit phase-field strategy of the same run without the
thermal PDE: element erosion and the ``max_stagger`` iteration run there and are accepted. The
forward-Euler phase field (``solver_approach='explicit'``) is no stepper of the stagger and is
refused, with and without erosion, and so is ``solver.n_phi_skip > 1``, which the explicit
phase-field step does not honour.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import SimConfig

_BASE: dict[str, Any] = {
    "name": "explicit_thermal_damage",
    # the demo spall card (b = 5e-4) is above the PF-CZM onset-convexity limit for its l_ch
    "allow_pfczm_nonconvex_onset": True,
    "mesh": {"file": "unused.inp", "element_type": "hex8"},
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
            "solver_approach": "history",
            "pf_viscosity": 1.0e-8,
        },
        "thermal": {"enabled": True, "coupling": "staggered", "initial_temperature": 293.15},
    },
    "materials": [
        {
            "id": 0,
            "regions": [0],
            "type": "JohnsonCook",
            "Physical": {"rho": 7850.0, "cp": 450.0, "taylor_quinney": 0.9},
            "Elastic": {"E": 210.0e9, "nu": 0.3},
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
                "params": {"model": "zhang_spall_pfczm", "Gf": 2.7e3, "ft": 0.85e9, "b": 5e-4},
            },
            "Thermal": {"thermal_expansion": 0.0, "conductivity": 45.0},
        }
    ],
    "boundary_conditions": {"dirichlet": []},
    "solver": {
        "time": {"total": 1.0e-6, "dt": "auto"},
        "mechanical": {"type": "explicit_central_diff"},
        "thermal": {"type": "implicit", "linear_solver": "cg", "preconditioner": "diagonal"},
    },
    "output": {"directory": "unused", "frequency": 1000},
    "optimization": {"ti_type": "f64"},
}


def _raw(*, thermal: bool = True, solver_damage: dict | None = None, **damage: Any) -> dict:
    raw = copy.deepcopy(_BASE)
    raw["physics"]["damage"].update(damage)
    if not thermal:
        del raw["physics"]["thermal"]
        del raw["solver"]["thermal"]
        del raw["materials"][0]["Thermal"]
    if solver_damage is not None:
        raw["solver"]["damage"] = solver_damage
    return raw


_FORWARD_EULER = {"solver_approach": "explicit"}
_FORWARD_EULER_EROSION = {"solver_approach": "explicit", "erosion": {"enabled": True}}
_EROSION = {"solver_approach": "history", "erosion": {"enabled": True}}
_ITERATED = {
    "solver_approach": "damage_solver",
    "solver_damage": {"type": "staggered_iteration", "max_stagger": 10},
}
_FORWARD_EULER_REASON = (
    r"solver_approach='explicit' \(forward-Euler phase field\) is not supported with "
    r"physics.thermal.enabled on explicit dynamics: the thermo-mechanical stagger steps the "
    r"mechanics with the explicit phase-field strategy"
)


@pytest.mark.parametrize(
    "damage", [_FORWARD_EULER, _FORWARD_EULER_EROSION], ids=["forward_euler", "with_erosion"]
)
def test_forward_euler_phase_field_with_thermal_is_refused(damage):
    with pytest.raises(ValidationError, match=_FORWARD_EULER_REASON):
        SimConfig(**_raw(**damage))


def test_phase_field_skip_with_thermal_is_refused():
    raw = _raw(solver_approach="history")
    raw["solver"]["n_phi_skip"] = 2
    with pytest.raises(ValidationError, match=r"solver\.n_phi_skip=2 is not supported"):
        SimConfig(**raw)


@pytest.mark.parametrize(
    "damage", [_EROSION, _ITERATED, _FORWARD_EULER], ids=["erosion", "max_stagger", "forward_euler"]
)
def test_the_same_features_without_thermal_are_accepted(damage):
    damage = dict(damage)
    solver_damage = damage.pop("solver_damage", None)
    SimConfig(**_raw(thermal=False, solver_damage=solver_damage, **damage))


@pytest.mark.parametrize(
    ("damage", "solver_damage"),
    [
        ({"solver_approach": "history"}, None),
        (
            {"solver_approach": "damage_solver"},
            {"type": "staggered_iteration", "max_stagger": 1},
        ),
        ({"solver_approach": "history", "erosion": {"enabled": True}}, None),
        (
            {"solver_approach": "damage_solver"},
            {"type": "staggered_iteration", "max_stagger": 10},
        ),
    ],
    ids=["history", "single_pass_damage_solver", "erosion", "max_stagger"],
)
def test_explicit_phase_field_with_thermal_is_accepted(damage, solver_damage):
    SimConfig(**_raw(solver_damage=solver_damage, **damage))
