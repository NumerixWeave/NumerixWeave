"""Small-strain fast path: the mechanical sub-solver detects a constant tangent
and the operator factory hands the formulation to the mechanical operator."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from tifem.Sim_managers.config.schema import SimConfig


@pytest.fixture
def _minimal_config_dict():
    return {
        "name": "test_small_strain",
        "mesh": {"file": "mesh.inp", "element_type": "hex8"},
        "physics": {
            "mechanics": {
                "formulation": "small_strain",
                "analysis_type": "quasi_static",
            },
        },
        "materials": [
            {
                "id": 0,
                "regions": [1],
                "type": "Elastic",
                "Elastic": {"E": 210000.0, "nu": 0.3, "rho": 7850.0},
            }
        ],
        "boundary_conditions": {
            "dirichlet": [
                {
                    "field": "displacement",
                    "region": "bottom",
                    "components": ["x", "y", "z"],
                    "value": 0.0,
                }
            ]
        },
        "solver": {"time": {"total": 1.0, "dt": 0.1}},
    }


@pytest.fixture
def small_strain_elastic_config(_minimal_config_dict):
    return SimConfig.model_validate(_minimal_config_dict)


@pytest.fixture
def small_strain_plastic_config(_minimal_config_dict):
    _minimal_config_dict["materials"][0]["Plastic"] = {
        "A": 350.0,
        "B": 525.0,
        "n": 0.45,
    }
    # Plastic-work heating requires a resolved specific heat (Physical.cp).
    _minimal_config_dict["materials"][0]["Physical"] = {"cp": 460.0}
    return SimConfig.model_validate(_minimal_config_dict)


@pytest.fixture
def tl_elastic_config(_minimal_config_dict):
    _minimal_config_dict["physics"]["mechanics"]["formulation"] = "total_lagrangian"
    return SimConfig.model_validate(_minimal_config_dict)


def _mechanical_sub_solver(config):
    from tifem.Sim_managers.strategies.sub_solvers.mechanical import MechanicalSubSolver

    solver_set = MagicMock()
    solver_set.linear = MagicMock()
    solver_set.nonlinear = None
    sim = MagicMock()
    sim.Displacement.to_numpy.return_value = np.zeros((10, 3))
    sim.Force.to_numpy.return_value = np.zeros((10, 3))
    return MechanicalSubSolver(MagicMock(), solver_set, config, sim)


@pytest.mark.parametrize(
    ("config_fixture", "small_strain", "constant_tangent"),
    [
        ("small_strain_elastic_config", True, True),
        ("small_strain_plastic_config", True, False),
        ("tl_elastic_config", False, False),
    ],
)
def test_sub_solver_constant_tangent_detection(
    request, config_fixture, small_strain, constant_tangent
):
    sub = _mechanical_sub_solver(request.getfixturevalue(config_fixture))
    assert sub.is_small_strain is small_strain
    assert sub.constant_tangent is constant_tangent


@pytest.mark.parametrize(
    ("config_fixture", "formulation"),
    [
        ("small_strain_elastic_config", "small_strain"),
        ("tl_elastic_config", "total_lagrangian"),
    ],
)
@patch("tifem.Sim_managers.factories.operator_factory._import_integrator")
def test_operator_factory_passes_formulation(mock_import, request, config_fixture, formulation):
    from tifem.Sim_managers.factories.operator_factory import FEOperatorFactory

    mock_import.return_value = MagicMock(return_value=MagicMock())
    sim = MagicMock()
    sim.Nnodes = 100

    mech_op = FEOperatorFactory.create(request.getfixturevalue(config_fixture), sim)["mechanical"]

    assert mech_op.formulation == formulation
    assert mech_op.is_small_strain is (formulation == "small_strain")
