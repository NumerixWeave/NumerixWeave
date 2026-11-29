"""ThermalIntegrator: K/M assembly against a reference, residual clearing, MCV Newmark kernels."""

from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti

from tifem.Elements.Element_class_TL import Element
from tifem.FE_integrators.FE_integrator_Thermal import ThermalIntegrator
from tifem.Ref_elements.HEX8 import Hexahedron8R


@ti.data_oriented
class MockConstitThermal:
    def __init__(self):
        pass

    @ti.func
    def get_conductivity(self, mat_id, T):
        return 10.0  # Constant conductivity

    @ti.func
    def get_heat_capacity(self, mat_id, T):
        return 1000.0  # Constant heat capacity


@ti.data_oriented
class ReferenceThermalIntegrator:
    def __init__(self, Sim):
        self.Sim = Sim
        self.NELM = Sim.NELM
        self.nverts = Sim.nverts
        self.nGP = Sim.element.nGP
        self.BLOCK_DIM = 256

    @ti.kernel
    def assemble_conductivity_matrix(self):
        # Reset matrix
        self.Sim.K_thermal_ref.fill(0.0)

        ti.loop_config(block_dim=self.BLOCK_DIM)
        for element in range(self.NELM):
            Nodes_xyz = self.Sim.get_el_pos(element)
            T_vec = self.Sim.map_scalar_node_to_elem(element, self.Sim.Temperature)

            for GPi in ti.static(range(self.nGP)):
                mat_id = self.Sim.material[element, GPi]
                T_gp = self.Sim.element.val_at_GP(GPi, T_vec)

                k = self.Sim.Constit_Thermal.get_conductivity(mat_id, T_gp)

                # Shape function gradients
                J, dN_dxyz = self.Sim.element.Jacobian_mat(GPi, Nodes_xyz)
                Jdet = J.determinant()
                wgt = k * Jdet * self.Sim.element.GPs[GPi][3]

                # Conductivity matrix: K_e = ∫ ∇N^T · k · ∇N dV
                for i, j in ti.ndrange(self.nverts, self.nverts):
                    # ∇N_i · ∇N_j
                    grad_dot = 0.0
                    for d in ti.static(range(3)):
                        grad_dot += dN_dxyz[i, d] * dN_dxyz[j, d]
                    self.Sim.K_thermal_ref[element, i, j] += grad_dot * wgt

    @ti.kernel
    def assemble_capacity_matrix(self):
        self.Sim.M_thermal_ref.fill(0.0)

        ti.loop_config(block_dim=self.BLOCK_DIM)
        for element in range(self.NELM):
            self.Sim.get_el_pos(element)
            T_vec = self.Sim.map_scalar_node_to_elem(element, self.Sim.Temperature)

            for GPi in ti.static(range(self.nGP)):
                mat_id = self.Sim.material[element, GPi]
                vol = self.Sim.Vol0[element, GPi]
                T_gp = self.Sim.element.val_at_GP(GPi, T_vec)

                rho_Cp = self.Sim.Constit_Thermal.get_heat_capacity(mat_id, T_gp)

                # Shape functions at GP
                SF = self.Sim.element.SF(
                    self.Sim.element.GPs[GPi][0],
                    self.Sim.element.GPs[GPi][1],
                    self.Sim.element.GPs[GPi][2],
                )

                # Gauss weight
                wgt = rho_Cp * vol * self.Sim.element.GPs[GPi][3]

                # Consistent capacity matrix: M_e = integral N^T * rho_Cp * N dV
                for i, j in ti.ndrange(self.nverts, self.nverts):
                    self.Sim.M_thermal_ref[element, i, j] += SF[i] * SF[j] * wgt


@ti.data_oriented
class MockSim:
    def __init__(self, NELM, Nnodes, element, constit):
        self.NELM = NELM
        self.Nnodes = Nnodes
        self.element = element
        self.Constit_Thermal = constit
        self.nverts = element.nverts
        self.default_fp = ti.f64

        # Fields
        self.ICON = ti.field(ti.i32, shape=(NELM, self.nverts))
        self.position = ti.Vector.field(3, dtype=ti.f64, shape=(Nnodes))
        self.Temperature = ti.field(ti.f64, shape=(Nnodes))
        self.Residual_T = ti.field(ti.f64, shape=(Nnodes))
        self.Heat_Source = ti.field(ti.f64, shape=(NELM, element.nGP))
        self.material = ti.field(ti.i8, shape=(NELM, element.nGP))
        self.Vol0 = ti.field(ti.f64, shape=(NELM, element.nGP))
        self.K_thermal = ti.field(ti.f64, shape=(NELM, self.nverts, self.nverts))
        self.M_thermal = ti.field(ti.f64, shape=(NELM, self.nverts, self.nverts))
        self.Thermal_PreC = ti.field(ti.f64, shape=(NELM, self.nverts))
        self.Lumped_Capacity = ti.field(ti.f64, shape=(Nnodes))

        # Ref fields for testing
        self.K_thermal_ref = ti.field(ti.f64, shape=(NELM, self.nverts, self.nverts))
        self.M_thermal_ref = ti.field(ti.f64, shape=(NELM, self.nverts, self.nverts))

    @ti.func
    def get_el_pos(self, element):
        # Gather node positions for element
        # Manual gathering to avoid inheritance complexity
        # Element.Jacobian_mat expects [nverts, 3] matrix
        pos = ti.Matrix.zero(ti.f64, self.nverts, 3)
        for i in ti.static(range(self.nverts)):
            node_idx = self.ICON[element, i]
            pos[i, 0] = self.position[node_idx][0]
            pos[i, 1] = self.position[node_idx][1]
            pos[i, 2] = self.position[node_idx][2]
        return pos

    @ti.func
    def map_scalar_node_to_elem(self, element, field):
        return ti.Vector([field[self.ICON[element, i]] for i in range(self.nverts)])

    @ti.kernel
    def fill_Vol0(self):
        for elm in range(self.NELM):
            Nodes_xyz = self.get_el_pos(elm)
            for GPi in ti.static(range(self.element.nGP)):
                J, _ = self.element.Jacobian_mat(GPi, Nodes_xyz)
                self.Vol0[elm, GPi] = J.determinant()


_UNIT_CUBE = np.array(
    [
        [0, 0, 0],
        [1, 0, 0],
        [1, 1, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 0, 1],
        [1, 1, 1],
        [0, 1, 1],
    ],
    dtype=np.float64,
)


@pytest.fixture
def hex8_sim():
    """One HEX8 unit-cube element with constant k = 10, rho*Cp = 1000."""
    element = Element(Hexahedron8R(reducedI=False, ti_type=ti.f64))
    sim = MockSim(1, 8, element, MockConstitThermal())
    sim.position.from_numpy(_UNIT_CUBE)
    sim.ICON.from_numpy(np.arange(8, dtype=np.int32).reshape(1, 8))
    sim.Temperature.fill(300.0)
    sim.material.fill(0)
    sim.Heat_Source.fill(0.0)
    sim.fill_Vol0()
    return sim


def test_conductivity_and_capacity_match_reference_assembly(hex8_sim):
    sim = hex8_sim
    ref = ReferenceThermalIntegrator(sim)
    ref.assemble_conductivity_matrix()
    ref.assemble_capacity_matrix()
    integrator = ThermalIntegrator(sim)
    integrator.assemble_conductivity_matrix()
    integrator.assemble_capacity_matrix()

    np.testing.assert_allclose(sim.K_thermal.to_numpy(), sim.K_thermal_ref.to_numpy(), atol=1e-12)
    np.testing.assert_allclose(sim.M_thermal.to_numpy(), sim.M_thermal_ref.to_numpy(), atol=1e-12)


def test_assemble_residual_overwrites_stale_values(hex8_sim):
    sim = hex8_sim
    integrator = ThermalIntegrator(sim)
    integrator.assemble_residual()
    first = sim.Residual_T.to_numpy().copy()
    assert np.any(first != 0.0)

    sim.Residual_T.fill(100.0)
    integrator.assemble_residual()

    np.testing.assert_allclose(sim.Residual_T.to_numpy(), first, atol=1e-10)


def _make_mcv_integrator(nelm: int, nnodes: int, nverts: int, icon: np.ndarray):
    sim = SimpleNamespace()
    sim.NELM = nelm
    sim.Nnodes = nnodes
    sim.nverts = nverts
    sim.default_fp = ti.f64
    sim.element = SimpleNamespace(nGP=8)  # only nGP is read at __init__

    sim.ICON = ti.field(ti.i32, shape=(nelm, nverts))
    sim.ICON.from_numpy(icon.astype(np.int32))

    for name in ("M_thermal", "M_tau_thermal", "K_thermal"):
        setattr(sim, name, ti.field(ti.f64, shape=(nelm, nverts, nverts)))
    for name in (
        "Temperature",
        "Temperature_dot",
        "Temperature_ddot",
        "Temperature_pred",
        "Temperature_dot_pred",
        "Thermal_mcv_tmp",
    ):
        setattr(sim, name, ti.field(ti.f64, shape=(nnodes,)))

    return ThermalIntegrator(sim), sim


class TestMCVKernels:
    def test_predictor_arithmetic(self):
        integ, sim = _make_mcv_integrator(1, 3, 2, np.array([[0, 1]]))
        T = np.array([300.0, 310.0, 290.0])
        Td = np.array([1.0, -2.0, 0.5])
        Tdd = np.array([4.0, 1.0, -3.0])
        sim.Temperature.from_numpy(T)
        sim.Temperature_dot.from_numpy(Td)
        sim.Temperature_ddot.from_numpy(Tdd)
        dt, beta, gamma = 1e-3, 0.25, 0.5

        integ.mcv_predict(dt, beta, gamma)

        T_pred = T + dt * Td + 0.5 * (1 - 2 * beta) * dt * dt * Tdd
        Td_pred = Td + (1 - gamma) * dt * Tdd
        np.testing.assert_allclose(sim.Temperature_pred.to_numpy(), T_pred, rtol=1e-12)
        np.testing.assert_allclose(sim.Temperature_dot_pred.to_numpy(), Td_pred, rtol=1e-12)
        # Predictor must not mutate the step-n state.
        np.testing.assert_allclose(sim.Temperature.to_numpy(), T, rtol=1e-12)

    def test_corrector_arithmetic(self):
        integ, sim = _make_mcv_integrator(1, 3, 2, np.array([[0, 1]]))
        T_pred = np.array([300.1, 309.9, 290.2])
        Td_pred = np.array([0.9, -2.0, 0.4])
        Tdd_np1 = np.array([5.0, -1.0, 2.0])  # the "solved" acceleration
        sim.Temperature_pred.from_numpy(T_pred)
        sim.Temperature_dot_pred.from_numpy(Td_pred)
        sim.Temperature_ddot.from_numpy(Tdd_np1)
        dt, beta, gamma = 2e-3, 0.30, 0.55

        integ.mcv_correct(dt, beta, gamma)

        np.testing.assert_allclose(
            sim.Temperature.to_numpy(), T_pred + beta * dt * dt * Tdd_np1, rtol=1e-12
        )
        np.testing.assert_allclose(
            sim.Temperature_dot.to_numpy(), Td_pred + gamma * dt * Tdd_np1, rtol=1e-12
        )

    def test_axpy(self):
        integ, sim = _make_mcv_integrator(1, 4, 2, np.array([[0, 1]]))
        y = np.array([1.0, 2.0, 3.0, 4.0])
        x = np.array([10.0, 20.0, 30.0, 40.0])
        sim.Thermal_mcv_tmp.from_numpy(x)
        sim.Temperature.from_numpy(y)  # reuse Temperature as the y target
        integ.mcv_axpy(sim.Temperature, sim.Thermal_mcv_tmp, -1.0)
        np.testing.assert_allclose(sim.Temperature.to_numpy(), y - x, rtol=1e-12)

    def test_effective_operator_assembles_newmark_combination(self):
        """A·x == (M_τ + γ·dt·M_c + β·dt²·K)·x for a single 2-node element."""
        integ, sim = _make_mcv_integrator(1, 2, 2, np.array([[0, 1]]))
        Mtau = np.array([[2.0, 0.5], [0.5, 3.0]])
        Mc = np.array([[4.0, 1.0], [1.0, 5.0]])
        K = np.array([[10.0, -2.0], [-2.0, 8.0]])
        sim.M_tau_thermal.from_numpy(Mtau.reshape(1, 2, 2))
        sim.M_thermal.from_numpy(Mc.reshape(1, 2, 2))
        sim.K_thermal.from_numpy(K.reshape(1, 2, 2))
        x = np.array([1.5, -0.5])
        sim.Temperature.from_numpy(x)  # input vector (any nodal field works)
        dt, beta, gamma = 1e-3, 0.25, 0.5

        integ.apply_effective_stiffness_mcv(sim.Temperature, sim.Thermal_mcv_tmp, dt, beta, gamma)

        A = Mtau + gamma * dt * Mc + beta * dt * dt * K
        np.testing.assert_allclose(sim.Thermal_mcv_tmp.to_numpy(), A @ x, rtol=1e-12)

    def test_effective_operator_is_symmetric_spd(self):
        """The MCV operator must be SPD (CG requirement): x·A·x > 0, A = Aᵀ."""
        integ, sim = _make_mcv_integrator(1, 2, 2, np.array([[0, 1]]))
        Mtau = np.array([[1.0, 0.0], [0.0, 1.0]])
        Mc = np.array([[2.0, 0.3], [0.3, 2.0]])
        K = np.array([[5.0, -1.0], [-1.0, 5.0]])
        sim.M_tau_thermal.from_numpy(Mtau.reshape(1, 2, 2))
        sim.M_thermal.from_numpy(Mc.reshape(1, 2, 2))
        sim.K_thermal.from_numpy(K.reshape(1, 2, 2))
        dt, beta, gamma = 1e-3, 0.25, 0.5
        cols = []
        for e in (np.array([1.0, 0.0]), np.array([0.0, 1.0])):
            sim.Temperature.from_numpy(e)
            integ.apply_effective_stiffness_mcv(
                sim.Temperature, sim.Thermal_mcv_tmp, dt, beta, gamma
            )
            cols.append(sim.Thermal_mcv_tmp.to_numpy().copy())
        A = np.column_stack(cols)
        np.testing.assert_allclose(A, A.T, rtol=1e-12)
        assert np.all(np.linalg.eigvalsh(A) > 0.0)
