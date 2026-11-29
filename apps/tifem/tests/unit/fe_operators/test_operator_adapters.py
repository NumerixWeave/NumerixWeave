"""FE operator adapters forward to their integrators in (input, output) order,
enforce the canonical-field contract, and cache the small-strain tangent."""

from unittest.mock import MagicMock

import numpy as np
import pytest
import taichi as ti

from tifem.fe_operators.adapters import (
    MechanicalOperatorPartial,
    PhaseFieldOperatorPartial,
    ThermalOperatorMatrixFree,
    ThermalOperatorPartial,
    create_thermal_operator,
)


class MockSimulation:
    def __init__(self, n_nodes: int):
        self.Nnodes = n_nodes
        self.Temperature = ti.field(dtype=ti.f64, shape=(n_nodes,))
        self.Residual_T = ti.field(dtype=ti.f64, shape=(n_nodes,))

        self.Temperature.fill(300.0)
        self.Residual_T.fill(0.0)


class MockThermalIntegrator:
    def __init__(self, sim):
        self.sim = sim
        self.assemble_residual_called = False
        self.assemble_conductivity_called = False
        self.apply_K_called = False
        self.apply_K_mf_called = False
        self.apply_precond_called = False

    def assemble_residual(self):
        self.assemble_residual_called = True

        # Simple mock: R = T - 300 (deviation from reference)
        @ti.kernel
        def compute():
            for i in range(self.sim.Nnodes):
                self.sim.Residual_T[i] = self.sim.Temperature[i] - 300.0

        compute()

    def assemble_conductivity_matrix(self):
        self.assemble_conductivity_called = True

    def assemble_global_diag(self):
        self.assemble_global_diag_called = True

    def apply_K_thermal(self, x: ti.template(), Ax: ti.template()):
        self.apply_K_called = True

        # Simple mock: Ax = 2 * x (diagonal K with value 2)
        @ti.kernel
        def apply():
            for i in range(self.sim.Nnodes):
                Ax[i] = 2.0 * x[i]

        apply()

    def apply_K_thermal_mf(self, x: ti.template(), Ax: ti.template()):
        self.apply_K_mf_called = True

        # Distinct scale to verify matrix-free path
        @ti.kernel
        def apply():
            for i in range(self.sim.Nnodes):
                Ax[i] = 3.0 * x[i]

        apply()

    def apply_preconditioner(self, r: ti.template(), z: ti.template()):
        self.apply_precond_called = True

        # Simple mock: z = 0.5 * r (inverse of K)
        @ti.kernel
        def apply():
            for i in range(self.sim.Nnodes):
                z[i] = 0.5 * r[i]

        apply()


@pytest.mark.taichi
class TestThermalOperatorPartial:
    @pytest.fixture
    def setup(self):
        sim = MockSimulation(n_nodes=10)
        integrator = MockThermalIntegrator(sim)
        op = ThermalOperatorPartial(sim, integrator)
        return sim, integrator, op

    def test_assemble_residual_calls_integrator(self, setup):
        sim, integrator, op = setup

        x = sim.Temperature
        out_r = ti.field(dtype=ti.f64, shape=(10,))

        # Call operator
        op.assemble_residual(x, state=sim, out_r=out_r)

        # Check integrator was called
        assert integrator.assemble_residual_called

        # Check result was copied to output
        r_np = out_r.to_numpy()
        assert np.allclose(r_np, 0.0)  # T - 300 = 300 - 300 = 0

    def test_apply_A_uses_integrator_matvec(self, setup):
        sim, integrator, op = setup

        v = ti.field(dtype=ti.f64, shape=(10,))
        out_y = ti.field(dtype=ti.f64, shape=(10,))
        v.fill(3.0)

        # Call operator
        op.apply_A(v, state=sim, out_y=out_y)

        # Check integrator was called
        assert integrator.apply_K_called

        # Check result: y = 2 * v = 2 * 3 = 6
        y_np = out_y.to_numpy()
        assert np.allclose(y_np, 6.0)

    def test_update_operator_assembles_matrix(self, setup):
        sim, integrator, op = setup

        # Call update
        op.update_operator(state=sim)

        # Check integrator was called
        assert integrator.assemble_conductivity_called

    def test_apply_precond_uses_integrator(self, setup):
        sim, integrator, op = setup

        r = ti.field(dtype=ti.f64, shape=(10,))
        out_z = ti.field(dtype=ti.f64, shape=(10,))
        r.fill(4.0)

        # Call preconditioner
        op.apply_precond(r, state=sim, out_z=out_z)

        # Check integrator was called
        assert integrator.apply_precond_called

        # Check result: z = 0.5 * r = 0.5 * 4 = 2
        z_np = out_z.to_numpy()
        assert np.allclose(z_np, 2.0)


@pytest.mark.taichi
class TestThermalOperatorMatrixFree:
    @pytest.fixture
    def setup(self):
        sim = MockSimulation(n_nodes=10)
        integrator = MockThermalIntegrator(sim)
        op = ThermalOperatorMatrixFree(sim, integrator)
        return sim, integrator, op

    def test_apply_A_works(self, setup):
        sim, integrator, op = setup

        v = ti.field(dtype=ti.f64, shape=(10,))
        out_y = ti.field(dtype=ti.f64, shape=(10,))
        v.fill(3.0)

        op.apply_A(v, state=sim, out_y=out_y)

        y_np = out_y.to_numpy()
        assert np.allclose(y_np, 9.0)
        assert integrator.apply_K_mf_called

    def test_update_operator_skips_matrix_assembly(self, setup):
        sim, integrator, op = setup

        # Call update
        op.update_operator(state=sim)

        # Current implementation: skips assembly
        # Future: would update GP state only
        # Stats should still increment
        assert not integrator.assemble_conductivity_called
        stats = op.stats()
        assert stats["n_operator_updates"] == 1

    def test_apply_precond_identity(self, setup):
        _, _, op = setup

        r = ti.field(dtype=ti.f64, shape=(10,))
        out_z = ti.field(dtype=ti.f64, shape=(10,))
        r.fill(5.0)

        op.apply_precond(r, state=None, out_z=out_z)

        # Should be identity: z = r
        z_np = out_z.to_numpy()
        assert np.allclose(z_np, 5.0)


@pytest.mark.taichi
@pytest.mark.parametrize(
    ("mode", "cls"),
    [
        ("partial", ThermalOperatorPartial),
        ("mf", ThermalOperatorMatrixFree),
        (None, ThermalOperatorPartial),
    ],
)
def test_create_thermal_operator_selects_adapter(mode, cls):
    sim = MockSimulation(n_nodes=10)
    kwargs = {} if mode is None else {"mode": mode}
    op = create_thermal_operator(sim, MockThermalIntegrator(sim), **kwargs)
    assert type(op) is cls
    assert op.ndof() == 10


@pytest.mark.taichi
def test_create_thermal_operator_rejects_unknown_mode():
    sim = MockSimulation(n_nodes=10)
    with pytest.raises(ValueError, match="Unknown mode"):
        create_thermal_operator(sim, MockThermalIntegrator(sim), mode="invalid")


@pytest.mark.taichi
@pytest.mark.parametrize("cls", [ThermalOperatorPartial, ThermalOperatorMatrixFree])
def test_thermal_residual_requires_sim_temperature(cls):
    sim = MockSimulation(n_nodes=10)
    op = cls(sim, MockThermalIntegrator(sim))
    out_r = ti.field(dtype=ti.f64, shape=(10,))

    op.assemble_residual(sim.Temperature, state=sim, out_r=out_r)
    assert np.allclose(out_r.to_numpy(), 0.0)

    x = ti.field(dtype=ti.f64, shape=(10,))
    x.fill(310.0)
    with pytest.raises(ValueError, match=r"sim\.Temperature"):
        op.assemble_residual(x, state=sim, out_r=out_r)
    assert np.allclose(sim.Temperature.to_numpy(), 300.0)


@pytest.mark.parametrize(
    ("cls", "method", "target"),
    [
        (MechanicalOperatorPartial, "apply_A", "Mat_Vec_Ku"),
        (MechanicalOperatorPartial, "apply_precond", "Precon_Ku"),
        (PhaseFieldOperatorPartial, "apply_A", "Mat_Vec_KPhi"),
        (PhaseFieldOperatorPartial, "apply_precond", "Precon_KPhi"),
    ],
)
def test_partial_adapters_forward_input_then_output(cls, method, target):
    sim = MagicMock()
    sim.Nnodes = 50
    integrator = MagicMock()
    op = cls(sim, integrator)
    vec_in, vec_out = MagicMock(name="in"), MagicMock(name="out")

    getattr(op, method)(vec_in, None, vec_out)

    getattr(integrator, target).assert_called_once_with(vec_in, vec_out)


def test_thermal_matrix_free_falls_back_to_assembled_matvec():
    sim = MagicMock()
    sim.Nnodes = 100
    integrator = MagicMock()
    del integrator.apply_K_thermal_mf
    op = ThermalOperatorMatrixFree(sim, integrator)
    v, out_y = MagicMock(name="v"), MagicMock(name="out_y")

    op.apply_A(v, None, out_y)

    integrator.apply_K_thermal.assert_called_once_with(v, out_y)


@pytest.mark.parametrize(
    ("formulation", "policy", "expected_assemblies"),
    [
        ("small_strain", None, 1),
        ("total_lagrangian", None, 2),
        ("small_strain", {"force": True}, 2),
    ],
)
def test_mechanical_tangent_reassembly_by_formulation(formulation, policy, expected_assemblies):
    sim = MagicMock()
    sim.Nnodes = 100
    integrator = MagicMock()
    op = MechanicalOperatorPartial(sim, integrator, formulation=formulation)

    op.update_operator(state=None)
    op.update_operator(state=None, policy=policy)

    assert op.is_small_strain is (formulation == "small_strain")
    assert integrator.Calc_Element_Stiffness.call_count == expected_assemblies
