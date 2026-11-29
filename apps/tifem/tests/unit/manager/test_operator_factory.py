"""FEOperatorFactory selects the integrator for the physics config and wraps it in the
mechanical / phase-field / thermal operator adapters, whose residual is R = f_int - f_ext."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import taichi as ti

from tifem.bc_loads import BCContext, NodalLoadScalar, NodalLoadVector
from tifem.FE_integrators.FE_integrator_Disp import MechanicalIntegrator
from tifem.FE_integrators.FE_integrator_Disp_PF import MechanicalPFIntegrator
from tifem.fe_operators.adapters import (
    MechanicalOperatorPartial,
    PhaseFieldOperatorPartial,
    ThermalOperatorPartial,
)
from tifem.Sim_managers.config.schema import (
    BCConfig,
    DamageConfig,
    DamageSolverConfig,
    ElasticParams,
    MaterialConfig,
    MechanicsConfig,
    MeshConfig,
    NeoHookeanParams,
    PhysicsConfig,
    SimConfig,
    SolverConfig,
    ThermalConfig,
    ThermalSolverConfig,
    TimeConfig,
)
from tifem.Sim_managers.factories.operator_factory import (
    FEOperatorFactory,
    _import_integrator,
    _select_integrator_class,
)


def _make_config(
    analysis_type="quasi_static",
    damage_model=None,
    thermal=False,
    mechanics_enabled=True,
) -> SimConfig:
    physics = PhysicsConfig(
        mechanics=MechanicsConfig(enabled=mechanics_enabled, analysis_type=analysis_type)
    )
    solver_kwargs: dict = {}
    if damage_model is not None:
        physics.damage = DamageConfig(enabled=True, model=damage_model)
        solver_kwargs["damage"] = DamageSolverConfig()
    if thermal:
        physics.thermal = ThermalConfig(enabled=True)
        solver_kwargs["thermal"] = ThermalSolverConfig()
    return SimConfig(
        name="test",
        mesh=MeshConfig(file="test.inp", element_type="hex8"),
        physics=physics,
        materials=[
            MaterialConfig(
                id=0,
                regions=[1],
                type="Elastic",
                Elastic=ElasticParams(E=210000, nu=0.3, rho=7850),
            )
        ],
        boundary_conditions=BCConfig(),
        solver=SolverConfig(time=TimeConfig(total=1.0, dt=0.01), **solver_kwargs),
    )


class TestIntegratorSelection:
    @pytest.mark.parametrize(
        "kwargs, expected",
        [
            ({}, "disp"),
            ({"analysis_type": "explicit_dynamic"}, "disp"),
            ({"analysis_type": "explicit_dynamic", "damage_model": "phase_field"}, "vpf"),
            ({"thermal": True, "mechanics_enabled": False}, "thermal"),
            ({"damage_model": "phase_field"}, "disp_pf"),
        ],
    )
    def test_select_integrator_class(self, kwargs, expected):
        assert _select_integrator_class(_make_config(**kwargs)) == expected

    @pytest.mark.parametrize(
        "damage_model, cls", [(None, MechanicalIntegrator), ("phase_field", MechanicalPFIntegrator)]
    )
    def test_damage_flag_routes_to_the_matching_integrator(self, damage_model, cls):
        """Regression (#351): non-damage configs no longer route to the PF integrator."""
        assert (
            _import_integrator(_select_integrator_class(_make_config(damage_model=damage_model)))
            is cls
        )

    def test_available_integrators(self):
        assert {"disp", "disp_pf", "vpf", "thermal"} <= set(
            FEOperatorFactory.available_integrators()
        )


class TestFEOperatorFactoryCreate:
    @patch("tifem.Sim_managers.factories.operator_factory._import_integrator")
    def test_mechanics_only(self, mock_import):
        sim = MagicMock()
        sim.Nnodes = 100
        result = FEOperatorFactory.create(_make_config(), sim)

        assert isinstance(result["mechanical"], MechanicalOperatorPartial)
        assert "phase_field" not in result

    @patch("tifem.Sim_managers.factories.operator_factory._import_integrator")
    def test_mechanics_with_pff(self, mock_import):
        sim = MagicMock()
        sim.Nnodes = 100
        result = FEOperatorFactory.create(_make_config(damage_model="phase_field"), sim)

        assert "mechanical" in result
        assert isinstance(result["phase_field"], PhaseFieldOperatorPartial)

    @pytest.mark.parametrize("analysis_type", ["quasi_static", "explicit_dynamic"])
    @patch("tifem.Sim_managers.factories.operator_factory._import_integrator")
    def test_hyperelastic_material_on_a_phase_field_route_is_refused(
        self, mock_import, analysis_type
    ):
        """A HyperElastic law has no StressModel / PF coupling: refuse it before the JIT (fem/03)."""
        config = _make_config(analysis_type=analysis_type, damage_model="phase_field")
        config.materials[0].HyperElastic = NeoHookeanParams(mu=80.77e9, kappa=175.0e9)
        with pytest.raises(NotImplementedError, match="HyperElastic"):
            FEOperatorFactory.create(config, MagicMock())
        mock_import.assert_not_called()


class TestAdapterIntegratorCalls:
    @pytest.mark.parametrize(
        "cls, nnodes", [(MechanicalOperatorPartial, 100), (PhaseFieldOperatorPartial, 50)]
    )
    def test_ndof(self, cls, nnodes):
        sim = MagicMock()
        sim.Nnodes = nnodes
        assert cls(sim, MagicMock()).ndof() == nnodes

    @pytest.mark.parametrize(
        "cls, method, args, target, stat",
        [
            (
                MechanicalOperatorPartial,
                "assemble_residual",
                (None, None, None),
                "Calc_Inner_Force",
                "n_residual_evals",
            ),
            (
                MechanicalOperatorPartial,
                "update_operator",
                (None,),
                "Calc_Element_Stiffness",
                "n_operator_updates",
            ),
            (PhaseFieldOperatorPartial, "assemble_residual", (None, None, None), "PF_R", None),
            (PhaseFieldOperatorPartial, "update_operator", (None,), "PF_K", None),
        ],
    )
    def test_operations_call_the_integrator(self, cls, method, args, target, stat):
        sim = MagicMock()
        sim.Nnodes = 10
        integrator = MagicMock()
        op = cls(sim, integrator)

        getattr(op, method)(*args)

        getattr(integrator, target).assert_called_once()
        if stat is not None:
            assert op.stats()[stat] == 1

    def test_compute_lumped_mass_repeats_scalar_nodal_mass_per_component(self):
        sim = MagicMock()
        sim.Nnodes = 2
        sim.Mass.to_numpy.return_value = np.array([2.0, 5.0], dtype=np.float64)
        sim.Displacement.n = 3
        integrator = MagicMock()

        mass = MechanicalOperatorPartial(sim, integrator).compute_lumped_mass()

        integrator.lumped_mass_matrix.assert_called_once_with()
        np.testing.assert_allclose(mass, [2.0, 2.0, 2.0, 5.0, 5.0, 5.0])


class _MechanicalSim:
    def __init__(self, n_nodes: int, dim: int = 3):
        self.Nnodes = n_nodes
        self.dim = dim
        self.Force = ti.Vector.field(dim, dtype=ti.f64, shape=(n_nodes,))
        self.Displacement = ti.Vector.field(dim, dtype=ti.f64, shape=(n_nodes,))


class _MechanicalIntegrator:
    """Sets every component of ``sim.Force`` to ``f_int``."""

    def __init__(self, sim, f_int: float):
        self.sim = sim
        self.f_int = f_int

    def Calc_Inner_Force(self):
        self.sim.Force.fill(self.f_int)


class _PFSim:
    def __init__(self, n_nodes: int):
        self.Nnodes = n_nodes
        self.Force_phi = ti.field(dtype=ti.f64, shape=(n_nodes,))
        self.Phi = ti.field(dtype=ti.f64, shape=(n_nodes,))


class _PFIntegrator:
    def __init__(self, sim, f_int: float):
        self.sim = sim
        self.f_int = f_int

    def PF_R(self):
        self.sim.Force_phi.fill(self.f_int)


class _ThermalSim:
    def __init__(self, n_nodes: int, temperature: float):
        self.Nnodes = n_nodes
        self.Temperature = ti.field(dtype=ti.f64, shape=(n_nodes,))
        self.Residual_T = ti.field(dtype=ti.f64, shape=(n_nodes,))
        self.Temperature.fill(temperature)


class _ThermalIntegrator:
    """Residual_T = T - 300."""

    def __init__(self, sim):
        self.sim = sim

    def assemble_residual(self):
        self.sim.Residual_T.from_numpy(self.sim.Temperature.to_numpy() - 300.0)


def _scalar_load(node: int, value: float) -> NodalLoadScalar:
    idx = ti.Vector.field(1, ti.i32, shape=(1,))
    vals = ti.field(ti.f64, shape=(1,))
    idx[0] = [node]
    vals[0] = value
    return NodalLoadScalar(idx, vals)


def _vector_load(node: int, value: list[float]) -> NodalLoadVector:
    idx = ti.Vector.field(1, ti.i32, shape=(1,))
    vals = ti.Vector.field(len(value), ti.f64, shape=(1,))
    idx[0] = [node]
    vals[0] = value
    return NodalLoadVector(idx, vals)


@pytest.mark.kernel
class TestExternalForceSubtraction:
    def test_mechanical_residual_subtracts_every_load_on_each_call(self):
        n_nodes = 6
        sim = _MechanicalSim(n_nodes)
        op = MechanicalOperatorPartial(sim, _MechanicalIntegrator(sim, f_int=10.0))
        op.bc_context = BCContext(
            loads=[_vector_load(0, [2.0, 0.0, 0.0]), _vector_load(3, [0.0, 4.0, 1.0])]
        )
        expected = np.full((n_nodes, 3), 10.0)
        expected[0] = [8.0, 10.0, 10.0]
        expected[3] = [10.0, 6.0, 9.0]

        out_r = ti.Vector.field(3, dtype=ti.f64, shape=(n_nodes,))
        for _ in range(2):
            op.assemble_residual(sim.Displacement, sim, out_r)
            np.testing.assert_allclose(out_r.to_numpy(), expected)

    def test_mechanical_residual_without_bc_context_is_internal_force(self):
        sim = _MechanicalSim(4)
        op = MechanicalOperatorPartial(sim, _MechanicalIntegrator(sim, f_int=3.0))
        out_r = ti.Vector.field(3, dtype=ti.f64, shape=(4,))
        op.assemble_residual(sim.Displacement, sim, out_r)
        np.testing.assert_allclose(out_r.to_numpy(), 3.0)

    @pytest.mark.parametrize("with_load", [True, False])
    def test_phase_field_residual(self, with_load):
        n_nodes = 5
        sim = _PFSim(n_nodes)
        op = PhaseFieldOperatorPartial(sim, _PFIntegrator(sim, f_int=2.0))
        expected = np.full(n_nodes, 2.0)
        if with_load:
            op.bc_context = BCContext(loads=[_scalar_load(1, 7.0)])
            expected[1] = -5.0

        out_r = ti.field(dtype=ti.f64, shape=(n_nodes,))
        op.assemble_residual(sim.Phi, sim, out_r)
        np.testing.assert_allclose(out_r.to_numpy(), expected)

    def test_thermal_residual_subtracts_load(self):
        n_nodes = 5
        sim = _ThermalSim(n_nodes, temperature=305.0)
        op = ThermalOperatorPartial(sim, _ThermalIntegrator(sim))
        op.bc_context = BCContext(loads=[_scalar_load(0, 3.0)])

        out_r = ti.field(dtype=ti.f64, shape=(n_nodes,))
        op.assemble_residual(sim.Temperature, sim, out_r)

        expected = np.full(n_nodes, 5.0)
        expected[0] = 2.0
        np.testing.assert_allclose(out_r.to_numpy(), expected)
