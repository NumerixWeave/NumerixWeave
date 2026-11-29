"""``solver.n_T_skip``: refused with the thermal PDE on every route, ignored without it.

Every thermal route advances the temperature by one mechanical dt only on every
``n_T_skip``-th step, so a skip loses the heat of the skipped steps.
"""

from __future__ import annotations

import copy
from typing import Any

import pytest
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import SimConfig

_THERMAL_CARD = {
    "thermal_expansion": 0.0,
    "specific_heat": 460.0,
    "QT_factor": 0.9,
    "conductivity": 45.0,
}

_BASE: dict[str, Any] = {
    "name": "thermal_skip",
    "mesh": {"file": "unused.inp", "element_type": "hex8"},
    "physics": {
        "mechanics": {
            "enabled": True,
            "formulation": "total_lagrangian",
            "analysis_type": "quasi_static",
        },
        "thermal": {"enabled": True, "coupling": "staggered", "initial_temperature": 293.15},
    },
    "materials": [
        {
            "id": 0,
            "regions": [0],
            "type": "PowerLawModel",
            "Elastic": {"E": 200.0e9, "nu": 0.3, "rho": 7850.0},
            "Plastic": {
                "sigma0": 50.0e6,
                "eps0": 1.0e-3,
                "n": 0.3,
                "edot0": 1.0,
                "m": 0.02,
                "k": 0.0,
                "T_ref": 293.0,
                "T_melt": 1793.0,
            },
            "Thermal": dict(_THERMAL_CARD),
        }
    ],
    "boundary_conditions": {"dirichlet": []},
    "solver": {
        "time": {"total": 1.0e-6, "dt": 1.0e-8},
        "mechanical": {"type": "newton_krylov"},
        "thermal": {"type": "implicit", "linear_solver": "cg", "preconditioner": "diagonal"},
    },
    "output": {"directory": "unused", "frequency": 1000},
    "optimization": {"ti_type": "f64"},
}

_ROUTES = {
    "quasi_static": {},
    "implicit_dynamic": {"analysis_type": "implicit_dynamic"},
    "explicit_dynamic": {"analysis_type": "explicit_dynamic"},
    "thermal_only": {"enabled": False},
}


def _raw(route: str, *, n_T_skip: int, thermal: bool = True) -> dict[str, Any]:
    raw = copy.deepcopy(_BASE)
    raw["physics"]["mechanics"].update(_ROUTES[route])
    if route == "explicit_dynamic":
        raw["solver"]["mechanical"] = {"type": "explicit_central_diff"}
    if route == "thermal_only":
        raw["physics"]["thermal"]["coupling"] = "sequential"
    if not thermal:
        del raw["physics"]["thermal"]
        del raw["solver"]["thermal"]
    raw["solver"]["n_T_skip"] = n_T_skip
    return raw


@pytest.mark.parametrize("route", sorted(_ROUTES))
def test_thermal_skip_is_refused_on_every_thermal_route(route):
    with pytest.raises(ValidationError, match=r"n_T_skip=3 is not supported.*heat .* lost"):
        SimConfig(**_raw(route, n_T_skip=3))


@pytest.mark.parametrize("route", sorted(_ROUTES))
def test_thermal_every_step_is_accepted(route):
    assert SimConfig(**_raw(route, n_T_skip=1)).solver.n_T_skip == 1


@pytest.mark.parametrize("route", ["quasi_static", "implicit_dynamic", "explicit_dynamic"])
def test_skip_without_thermal_physics_is_not_refused(route):
    assert SimConfig(**_raw(route, n_T_skip=4, thermal=False)).solver.n_T_skip == 4
