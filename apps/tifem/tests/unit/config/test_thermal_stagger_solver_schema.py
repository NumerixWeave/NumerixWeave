"""Preconditioners that the schema admits with the quasi-static thermal stagger."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from tifem.Sim_managers.config.schema import SimConfig


def _deck(preconditioner: str, linear_solver: str = "cg", *, thermal: bool = True) -> dict:
    mechanical = {"linear_solver": linear_solver, "preconditioner": preconditioner}
    if preconditioner == "additive_schwarz":
        mechanical["additive_schwarz"] = {"mode": "weighted", "local_solver": "diagonal"}
    if preconditioner == "hp_multigrid":
        mechanical["hp_multigrid"] = {}
    raw = {
        "name": "stagger",
        "mesh": {"file": "bar.inp", "element_type": "hex8"},
        "physics": {
            "mechanics": {"analysis_type": "quasi_static", "formulation": "small_strain"},
        },
        "materials": [
            {
                "id": 0,
                "regions": [0],
                "type": "Elastic",
                "Elastic": {"E": 70.0e9, "nu": 0.3, "rho": 2700.0},
                "Thermal": {"specific_heat": 900.0, "conductivity": 100.0},
            }
        ],
        "boundary_conditions": {"dirichlet": []},
        "solver": {"time": {"total": 1.0, "dt": 0.1}, "mechanical": mechanical},
    }
    if thermal:
        raw["physics"]["thermal"] = {"enabled": True, "coupling": "staggered"}
        raw["solver"]["thermal"] = {"type": "implicit"}
    return raw


@pytest.mark.parametrize(
    ("linear_solver", "preconditioner"),
    [
        ("cg", "none"),
        ("cg", "diagonal"),
        ("cg", "block_jacobi"),
        ("cg", "hp_multigrid"),
        ("fgmres", "hp_multigrid"),
        ("gmres", "block_jacobi"),
        ("bicgstab", "block_jacobi"),
        ("minres", "diagonal"),
    ],
)
def test_preconditioners_of_the_stagger_validate(linear_solver, preconditioner):
    cfg = SimConfig.model_validate(_deck(preconditioner, linear_solver))
    assert cfg.solver.mechanical.preconditioner == preconditioner


def test_additive_schwarz_is_refused_at_its_field():
    with pytest.raises(ValidationError, match=r"solver\.mechanical\.preconditioner 'additive_sch"):
        SimConfig.model_validate(_deck("additive_schwarz"))
    SimConfig.model_validate(_deck("additive_schwarz", thermal=False))


@pytest.mark.parametrize("preconditioner", ["block_jacobi", "hp_multigrid"])
def test_minres_without_a_metric_is_refused(preconditioner):
    with pytest.raises(ValidationError, match="metric"):
        SimConfig.model_validate(_deck(preconditioner, "minres"))
