"""Mechanical-integrator lumped mass: per-material density without a StressModel, |det J| volume,
and the HEX20 full-rule (27-point) Jacobian."""

from __future__ import annotations

import numpy as np
import pytest
import taichi as ti

from tifem.Elements.Element_class_TL import Element
from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
    MechanicalIntegrator as PlasticMechanicalIntegrator,
)
from tifem.FE_integrators.FE_integrator_Disp_VPF import MechanicalVPFIntegrator
from tifem.Ref_elements.HEX8 import Hexahedron8R
from tifem.Ref_elements.HEX20 import Hex20

# Distinct densities so a lookup collapsed to material 0 shows up as a wrong mass.
RHO_A = 7850.0
RHO_B = 2700.0
EDGE = 1.0  # unit cube per element


@ti.data_oriented
class _LawWithoutStressModel:
    """Finite-strain-brick-shaped law: no ``StressModel`` attribute."""


@ti.data_oriented
class _MassOnlySim:
    """The narrowest sim surface ``lumped_mass_matrix`` actually touches."""

    def __init__(self, *, element, n_elem: int, n_nodes: int, constit):
        self.dim = 3
        self.default_fp = ti.f64
        self.NELM = n_elem
        self.nverts = element.nverts
        self.Nnodes = n_nodes
        self.element = element
        self.Constit = constit
        self.Force = None
        self.Force_phi = None

        self.ICON = ti.field(ti.i32, shape=(n_elem, self.nverts))
        self.position = ti.Vector.field(3, dtype=ti.f64, shape=n_nodes)
        self.Mass = ti.field(ti.f64, shape=n_nodes)

    @ti.func
    def get_el_pos(self, element):
        pos = ti.Matrix.zero(ti.f64, self.nverts, 3)
        for i in ti.static(range(self.nverts)):
            node = self.ICON[element, i]
            for k in ti.static(range(3)):
                pos[i, k] = self.position[node][k]
        return pos


def _two_cube_mesh():
    """Two unit cubes stacked along x, sharing the 4 nodes at x = 1."""
    nodes = []
    for ix in (0.0, 1.0, 2.0):
        for y, z in ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)):
            nodes.append([ix, y, z])
    nodes = np.asarray(nodes, dtype=np.float64)  # 12 nodes, 4 per x-plane
    icon = np.array(
        [
            [0, 4, 5, 1, 3, 7, 6, 2],
            [4, 8, 9, 5, 7, 11, 10, 6],
        ],
        dtype=np.int32,
    )
    return nodes, icon


def _build_sim(*, with_rho_by_mat: bool, constit):
    element = Element(Hexahedron8R(reducedI=False, ti_type=ti.f64))
    nodes, icon = _two_cube_mesh()
    sim = _MassOnlySim(
        element=element, n_elem=icon.shape[0], n_nodes=nodes.shape[0], constit=constit
    )
    sim.position.from_numpy(nodes)
    sim.ICON.from_numpy(icon)
    if with_rho_by_mat:
        rho_by_mat = ti.field(ti.f64, shape=2)
        rho_by_mat.from_numpy(np.array([RHO_A, RHO_B], dtype=np.float64))
        mat_id_ti = ti.field(ti.i32, shape=icon.shape[0])
        mat_id_ti.from_numpy(np.array([0, 1], dtype=np.int32))
        sim.rho_by_mat = rho_by_mat
        sim.mat_id_ti = mat_id_ti
    return sim


def test_vpf_lumped_mass_compiles_with_rho_by_mat_and_no_stress_model():
    sim = _build_sim(with_rho_by_mat=True, constit=_LawWithoutStressModel())
    integ = MechanicalVPFIntegrator(sim)
    assert integ.has_rho_by_mat is True

    sim.Mass.fill(0.0)
    integ.lumped_mass_matrix()  # must not raise
    mass = sim.Mass.to_numpy().reshape(-1)

    # HRZ lumping on a unit cube with 8 equal shape-function weights puts
    # rho*V/8 on each of its own nodes; the shared face carries both.
    m_a = RHO_A * EDGE**3 / 8.0
    m_b = RHO_B * EDGE**3 / 8.0
    expected = np.empty_like(mass)
    expected[0:4] = m_a  # x = 0 plane, element 0 only
    expected[4:8] = m_a + m_b  # x = 1 plane, shared
    expected[8:12] = m_b  # x = 2 plane, element 1 only
    np.testing.assert_allclose(mass, expected, rtol=1e-12, atol=0.0)
    assert mass[0] != pytest.approx(mass[11]), (
        "a per-element lookup collapsed to mat_id_ti[0] would make both ends equal"
    )


def test_vpf_lumped_mass_still_reads_the_single_material_density():

    @ti.data_oriented
    class _Elastic:
        def __init__(self, rho):
            self.rho = rho

    @ti.data_oriented
    class _StressModel:
        def __init__(self, rho):
            self.elastic = _Elastic(rho)

    @ti.data_oriented
    class _LawWithStressModel:
        def __init__(self, rho):
            self.StressModel = _StressModel(rho)

    sim = _build_sim(with_rho_by_mat=False, constit=_LawWithStressModel(RHO_A))
    integ = MechanicalVPFIntegrator(sim)
    assert integ.has_rho_by_mat is False

    sim.Mass.fill(0.0)
    integ.lumped_mass_matrix()
    mass = sim.Mass.to_numpy().reshape(-1)

    m_a = RHO_A * EDGE**3 / 8.0
    expected = np.array([m_a] * 4 + [2.0 * m_a] * 4 + [m_a] * 4)
    np.testing.assert_allclose(mass, expected, rtol=1e-12, atol=0.0)


def _plastic_mass_only_integrator(sim):
    """Build only the attributes the plastic mass kernel consumes."""
    integrator = PlasticMechanicalIntegrator.__new__(PlasticMechanicalIntegrator)
    integrator.Sim = sim
    integrator.nverts = sim.nverts
    # Same full-set lookup as MechanicalIntegrator.__init__ (HEX20: the 27-point rule).
    integrator.nGP_full = getattr(sim.element, "nGP_full", sim.element.nGP)
    integrator.GPs_Full = getattr(sim.element, "GPs_Full", sim.element.GPs)
    integrator.has_rho_by_mat = True
    integrator._constit = sim.Constit
    integrator._grouped = False
    integrator._group_nelm = sim.NELM
    integrator._group_elem = None
    return integrator


def test_plastic_lumped_mass_uses_positive_reference_volume_for_reversed_connectivity():
    sim = _build_sim(with_rho_by_mat=True, constit=_LawWithoutStressModel())
    # Swap xi-minus/xi-plus vertices: reversed connectivity, negative det(J).
    icon = sim.ICON.to_numpy()
    sim.ICON.from_numpy(icon[:, [1, 0, 3, 2, 5, 4, 7, 6]])
    integrator = _plastic_mass_only_integrator(sim)

    sim.Mass.fill(0.0)
    integrator.lumped_mass_matrix()
    mass = sim.Mass.to_numpy().reshape(-1)

    # A signed det(J) would give negative nodal mass here.
    assert np.all(mass > 0.0)
    np.testing.assert_allclose(mass.sum(), RHO_A + RHO_B, rtol=1e-12, atol=0.0)


# HEX20 node order (tifem.Ref_elements.HEX20): 8 corners, then the midpoints of these edges.
_HEX20_EDGES = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)
_HEX_CORNERS = np.array(
    [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
    dtype=np.float64,
)
# One brick (edges 1 x 0.5 x 0.25, V = 0.125) and one distorted element (corner 6 pulled out).
_BRICK_EDGES = np.array([1.0, 0.5, 0.25])


def _hex20_nodes(corners):
    mids = [0.5 * (corners[i] + corners[j]) for i, j in _HEX20_EDGES]
    return np.vstack([corners, np.asarray(mids)])


def _single_element_sim(element, nodes, *, with_rho_by_mat=True, constit=None):
    sim = _MassOnlySim(
        element=element,
        n_elem=1,
        n_nodes=nodes.shape[0],
        constit=_LawWithoutStressModel() if constit is None else constit,
    )
    sim.position.from_numpy(nodes)
    sim.ICON.from_numpy(np.arange(nodes.shape[0], dtype=np.int32)[None, :])
    if with_rho_by_mat:
        rho_by_mat = ti.field(ti.f64, shape=1)
        rho_by_mat.from_numpy(np.array([RHO_A], dtype=np.float64))
        mat_id_ti = ti.field(ti.i32, shape=1)
        mat_id_ti.from_numpy(np.array([0], dtype=np.int32))
        sim.rho_by_mat = rho_by_mat
        sim.mat_id_ti = mat_id_ti
    return sim


def _plastic_and_vpf_mass(make_element, nodes):
    """Lumped mass of the plastic and the VPF integrator on the same one-element mesh."""
    masses = []
    for build in (_plastic_mass_only_integrator, MechanicalVPFIntegrator):
        sim = _single_element_sim(make_element(), nodes)
        integrator = build(sim)
        sim.Mass.fill(0.0)
        integrator.lumped_mass_matrix()
        masses.append(sim.Mass.to_numpy().reshape(-1))
    return masses


@pytest.mark.parametrize("shape", ["brick", "distorted"])
def test_plastic_hex20_lumped_mass_uses_the_27_point_jacobian(shape):
    """HEX20 plastic lumped mass is finite, positive, sums to rho V and equals the VPF one.

    The plastic kernel used to read the 8-entry ``Jacobian_mat`` table at all 27 full-rule
    points (out of bounds), which sent the damage-off HEX20 route to NaN.
    """
    corners = _HEX_CORNERS * _BRICK_EDGES
    if shape == "distorted":
        corners = corners.copy()
        corners[6] += np.array([0.3, 0.2, 0.1])
        corners[0] += np.array([-0.1, 0.05, 0.0])
    nodes = _hex20_nodes(corners)
    m_plastic, m_vpf = _plastic_and_vpf_mass(lambda: Element(Hex20(ti_type=ti.f64)), nodes)

    assert np.all(np.isfinite(m_plastic))
    assert np.all(m_plastic > 0.0)
    # Straight-edged HEX20 = trilinear map; its exact volume from the 8 corners.
    from tifem.Sim_managers.strategies.explicit_dynamic import _hex_volume

    volume = float(_hex_volume(corners[None, :, :])[0])
    if shape == "brick":
        assert volume == pytest.approx(float(np.prod(_BRICK_EDGES)), rel=1e-12)
    np.testing.assert_allclose(m_plastic.sum(), RHO_A * volume, rtol=1e-12)
    np.testing.assert_allclose(m_plastic, m_vpf, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("reduced", [True, False])
def test_plastic_hex8_lumped_mass_is_unchanged(reduced):
    """HEX8 (1-point and 2x2x2 rules): rho V / 8 per node on a brick, identical to the VPF lump."""
    nodes = _HEX_CORNERS * _BRICK_EDGES
    m_plastic, m_vpf = _plastic_and_vpf_mass(
        lambda: Element(Hexahedron8R(reducedI=reduced, ti_type=ti.f64)), nodes
    )
    expected = np.full(8, RHO_A * float(np.prod(_BRICK_EDGES)) / 8.0)
    np.testing.assert_allclose(m_plastic, expected, rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(m_plastic, m_vpf, rtol=1e-12, atol=0.0)
