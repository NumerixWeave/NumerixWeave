"""ComponentFactory.build runs the element, material, solver, operator and BC factories into
a ComponentSet, wires a deferred diagonal preconditioner and wraps factory errors."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from tifem.bc_loads import BCContext
from tifem.Sim_managers.config.schema import (
    BCConfig,
    ElasticParams,
    MaterialConfig,
    MeshConfig,
    PhysicsConfig,
    SimConfig,
    SolverConfig,
    TimeConfig,
)
from tifem.Sim_managers.factories.component_factory import ComponentFactory, ComponentSet

_F = "tifem.Sim_managers.factories"


def _make_config(linear_solver: str = "cg") -> SimConfig:
    return SimConfig(
        name="test",
        mesh=MeshConfig(file="test.inp", element_type="hex8"),
        physics=PhysicsConfig(),
        materials=[
            MaterialConfig(
                id=0,
                regions=[1],
                type="Elastic",
                Elastic=ElasticParams(E=210000, nu=0.3, rho=7850),
            )
        ],
        boundary_conditions=BCConfig(),
        solver=SolverConfig(
            time=TimeConfig(total=1.0, dt=0.01),
            mechanical={"linear_solver": linear_solver},
        ),
    )


def _mock_sim():
    sim = MagicMock()
    sim.Nnodes = 100
    sim.NELM = 50
    sim.ndof_damage = None
    return sim


@pytest.fixture
def factories():
    """Patch every sub-factory ComponentFactory.build calls."""
    with (
        patch(f"{_F}.element_factory.ElementFactory.create") as element,
        patch(f"{_F}.material_factory.MaterialFactory.create") as material,
        patch(f"{_F}.solver_factory.SolverFactory.create") as solver,
        patch(f"{_F}.operator_factory.FEOperatorFactory.create") as operator,
        patch(f"{_F}.bc_factory.BCContextFactory.create") as bc,
    ):
        element.return_value = MagicMock(name="element")
        material.return_value = {0: MagicMock(name="mat0")}
        solver.return_value = MagicMock(name="solvers")
        operator.return_value = {"mechanical": MagicMock(name="mech_op")}
        bc.return_value = (BCContext(), [])
        yield SimpleNamespace(
            element=element, material=material, solver=solver, operator=operator, bc=bc
        )


def test_builds_all_components_and_passes_inputs_through(factories):
    tbc = MagicMock(name="ramp_bc")
    factories.bc.return_value = (BCContext(), [tbc])
    mesh = MagicMock(name="mesh")
    fields = MagicMock(name="fields")

    result = ComponentFactory.build(_make_config(), _mock_sim(), mesh=mesh, fields=fields)

    assert isinstance(result, ComponentSet)
    for factory in vars(factories).values():
        factory.assert_called_once()
    assert result.mesh is mesh
    assert result.fields is fields
    assert result.time_bcs == [tbc]


def _pending_diagonal_solvers(*, nonlinear, linear=None):
    solvers = MagicMock(name="solvers")
    solvers.preconditioner = "diagonal_pending"
    solvers.nonlinear = nonlinear
    if linear is not None:
        solvers.linear = linear
    solvers.layouts = {"mechanical": MagicMock(name="mech_layout")}
    return solvers


@patch("tisolvers.linear.DiagonalPreconditioner")
def test_wires_diagonal_preconditioner_into_nonlinear_solver(mock_diag, factories):
    solvers = _pending_diagonal_solvers(nonlinear=MagicMock(name="nonlinear"))
    factories.solver.return_value = solvers
    sim = _mock_sim()

    result = ComponentFactory.build(_make_config(), sim, mesh=MagicMock())

    mock_diag.assert_called_once_with(solvers.layouts["mechanical"], sim.GlobalDiag, eps=1.0e-10)
    assert result.solvers.preconditioner is mock_diag.return_value
    assert result.solvers.nonlinear.preconditioner is mock_diag.return_value


@patch("tisolvers.linear.DiagonalPreconditioner")
def test_diagonal_preconditioner_attaches_to_fgmres_fallback(mock_diag, factories):
    linear = MagicMock(name="fgmres")
    linear._precond = None
    factories.solver.return_value = _pending_diagonal_solvers(nonlinear=None, linear=linear)

    ComponentFactory.build(_make_config(linear_solver="fgmres"), _mock_sim(), mesh=MagicMock())

    linear.set_preconditioner.assert_called_once_with(mock_diag.return_value)


@pytest.mark.parametrize(
    "failing, match", [("element", "ElementFactory failed"), ("solver", "SolverFactory failed")]
)
def test_factory_errors_are_wrapped(factories, failing, match):
    getattr(factories, failing).side_effect = ValueError("bad")
    with pytest.raises(RuntimeError, match=match):
        ComponentFactory.build(_make_config(), _mock_sim(), mesh=MagicMock())
