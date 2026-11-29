"""Small-strain vs total-Lagrangian routes of the elastic (SVK), implicit plastic and explicit VPF integrators.

Each test drives the real integrator kernels over one Tet4 element through a minimal
mock Sim and compares against closed-form or element-kernel references.
"""

import gc
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti

from tifem.Sim_managers.time_step import SimTimeStep

NVERTS = 4
NDOF = NVERTS * 3
TET4_COORDS = np.array(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)
E_MOD = 210.0
NU = 0.3
SIGMA_Y = 0.5
DT = 1.0
VOIGT_METRIC = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])


@pytest.fixture(scope="module", autouse=True)
def _init_taichi():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, unrolling_limit=0)
    yield
    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)


# --------------------------------------------------------------------------- helpers


def _voigt_to_full(v):
    return np.array([[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]])


def _full_to_voigt(m):
    return np.array([m[0, 0], m[1, 1], m[2, 2], m[0, 1], m[0, 2], m[1, 2]])


def _C_voigt(is_eng=2.0):
    """ElasticIsotropic.get_Lmat reference (Lame + shear = is_eng * mu)."""
    lam = NU * E_MOD / ((NU + 1.0) * (1.0 - 2.0 * NU))
    mu = E_MOD / (2.0 * (1.0 + NU))
    L = lam + 2.0 * mu
    s = is_eng * mu
    return np.array(
        [
            [L, lam, lam, 0, 0, 0],
            [lam, L, lam, 0, 0, 0],
            [lam, lam, L, 0, 0, 0],
            [0, 0, 0, s, 0, 0],
            [0, 0, 0, 0, s, 0],
            [0, 0, 0, 0, 0, s],
        ]
    )


def _rotation_about_z(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rotation_general(a, b, g):
    cy, sy = np.cos(b), np.sin(b)
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    cx, sx = np.cos(a), np.sin(a)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    return _rotation_about_z(g) @ Ry @ Rx


def _green_lagrange_voigt(F):
    return _full_to_voigt(0.5 * (F.T @ F - np.eye(3)))


def _element_B(sim):
    """Linear B at GP0 from the real element kernel."""
    out = np.zeros((6, NDOF))

    @ti.kernel
    def _k(
        Nodes: ti.types.ndarray(dtype=ti.f64, ndim=2),
        o: ti.types.ndarray(dtype=ti.f64, ndim=2),
    ):
        xyz = ti.Matrix.zero(ti.f64, NVERTS, 3)
        for i, j in ti.static(ti.ndrange(NVERTS, 3)):
            xyz[i, j] = Nodes[i, j]
        B = sim.element.get_B(0, xyz)
        for i, j in ti.static(ti.ndrange(6, NDOF)):
            o[i, j] = B[i, j]

    _k(np.ascontiguousarray(TET4_COORDS), out)
    return out


def _element_BNL(sim, U):
    """Nonlinear B at GP0 from the real element kernel for displacement U."""
    out = np.zeros((6, NDOF))

    @ti.kernel
    def _k(
        Nodes: ti.types.ndarray(dtype=ti.f64, ndim=2),
        Uin: ti.types.ndarray(dtype=ti.f64, ndim=2),
        o: ti.types.ndarray(dtype=ti.f64, ndim=2),
    ):
        xyz = ti.Matrix.zero(ti.f64, NVERTS, 3)
        Um = ti.Matrix.zero(ti.f64, NVERTS, 3)
        for i, j in ti.static(ti.ndrange(NVERTS, 3)):
            xyz[i, j] = Nodes[i, j]
            Um[i, j] = Uin[i, j]
        BNL = sim.element.get_BNL(0, xyz, Um)
        for i, j in ti.static(ti.ndrange(6, NDOF)):
            o[i, j] = BNL[i, j]

    _k(np.ascontiguousarray(TET4_COORDS), np.ascontiguousarray(U), out)
    return out


def _gp_weight(sim):
    out = np.zeros(1)

    @ti.kernel
    def _k(o: ti.types.ndarray(dtype=ti.f64, ndim=1)):
        o[0] = sim.element.GPs[0][3]

    _k(out)
    return out[0]


def _gp_volume(sim):
    return sim.Vol0.to_numpy()[0, 0] * _gp_weight(sim)


def _make_cpp_constit(material_id):
    """Real ticonstit CPP viscoplastic model (PowerLawSimp, no EOS, negligible self-heating)."""
    from ticonstit import EVP_Uni
    from ticonstit.Stress_models import SM_factory
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic
    from ticonstit.Stress_models.PlasticityModels import PowerLawSimp
    from ticonstit.Stress_models.ThermalIsotropic import ThermalIsotropic

    material = {
        "id": material_id,
        "type": "PowerLawSimp",
        "Elastic": {"E": E_MOD, "nu": NU, "rho": 1.0},
        "Thermal": {
            "thermal_expansion": 0.0,
            "specific_heat": 1.0e9,
            "QT_factor": 0.0,
            "k": 1.0,
        },
        "Plastic": {"sigma0": SIGMA_Y, "K": 5.0, "n": 1.0, "p0": 1e-4},
    }
    sm = SM_factory.StressModel(
        material,
        ElasticIsotropic,
        ThermalIsotropic,
        PowerLawSimp,
        PF_model=None,
        EOS=None,
        ti_type=ti.f64,
    )
    return EVP_Uni.constitutive_model(
        sm,
        is_eng=2,
        Stress_Update_Flag="Closest_Point_Projection",
        Use_Is=False,
        do_rate=1,
        ti_type=ti.f64,
    )


def _elastic_constit():
    from ticonstit.Stress_models.ElasticIsotropic import ElasticIsotropic

    elastic = ElasticIsotropic({"E": E_MOD, "nu": NU, "rho": 1.0}, ti_type=ti.f64)

    @ti.data_oriented
    class Constit:
        def __init__(self):
            self.is_eng = 2.0
            self.float_ti = ti.f64
            self.StressModel = SimpleNamespace(elastic=elastic)

        @ti.func
        def _voigt_metric(self):
            G = ti.Matrix.zero(ti.f64, 6, 6)
            for i in ti.static(range(3)):
                G[i, i] = 1.0
            for i in ti.static(range(3, 6)):
                G[i, i] = 2.0
            return G

    return Constit()


def _mock_sim(constit, *, plastic_fields, implicit_archives, phi):
    """Single-Tet4 Sim stand-in with the fields and gather helpers the integrators touch."""
    from tifem.Elements.Element_class_TL import Element
    from tifem.Ref_elements.Tet4 import Tet4

    @ti.data_oriented
    class MockSim(SimTimeStep):
        def __init__(self):
            self.dim = 3
            self.NELM = 1
            self.Nnodes = NVERTS
            self.nverts = NVERTS
            self.default_fp = ti.f64
            self.dt = DT
            self.debug = SimpleNamespace(assemble_full_K=False)
            self.ref_element = Tet4()
            self.element = Element(self.ref_element)
            nGP = self.element.nGP
            gp = (self.NELM, nGP)

            self.ICON = ti.field(ti.i32, shape=(self.NELM, self.nverts))
            self.Ktangent = ti.field(ti.f64, shape=(self.NELM, NDOF, NDOF))
            self.GlobalDiag = ti.Vector.field(3, ti.f64, shape=(self.Nnodes,))
            self.Vol0 = ti.field(ti.f64, shape=gp)
            self.Stress = ti.Vector.field(6, ti.f64, shape=gp)
            self.Strain = ti.Vector.field(6, ti.f64, shape=gp)
            self.Force = ti.Vector.field(3, ti.f64, shape=(self.Nnodes,))
            self.Displacement = ti.Vector.field(3, ti.f64, shape=(self.Nnodes,))
            self.Nodes_xyz_global = ti.Vector.field(3, ti.f64, shape=(self.Nnodes,))
            if plastic_fields:
                self.Stress0 = ti.Vector.field(6, ti.f64, shape=gp)
                self.Stress_eff = ti.Vector.field(6, ti.f64, shape=gp)
                self.Stress_eff0 = ti.Vector.field(6, ti.f64, shape=gp)
                self.Strain0 = ti.Vector.field(6, ti.f64, shape=gp)
                self.PEEQ = ti.field(ti.f64, shape=gp)
                self.EPrate = ti.field(ti.f64, shape=gp)
                self.El_Temp = ti.field(ti.f64, shape=gp)
                self.Displacement0 = ti.Vector.field(3, ti.f64, shape=(self.Nnodes,))
                self.El_Temp.fill(293.0)
            if implicit_archives:
                self.PEEQ0 = ti.field(ti.f64, shape=gp)
                self.EPrate0 = ti.field(ti.f64, shape=gp)
                self.El_Temp0 = ti.field(ti.f64, shape=gp)
                self.El_Temp0.fill(293.0)
            if phi:
                self.Phi = ti.field(ti.f64, shape=(self.Nnodes,))
                self.Phi.fill(0.0)

            self.Nodes_xyz_global.from_numpy(TET4_COORDS)
            self.ICON.from_numpy(np.arange(self.Nnodes, dtype=np.int32).reshape(1, NVERTS))
            self.Constit = constit
            self._fill_vol0()

        @ti.func
        def get_el_pos(self, element):
            return ti.Matrix.rows(
                [self.Nodes_xyz_global[self.ICON[element, i]] for i in range(NVERTS)]
            )

        @ti.func
        def getU(self, element):
            return ti.Matrix.rows([self.Displacement[self.ICON[element, i]] for i in range(NVERTS)])

        @ti.func
        def getU0(self, element):
            return ti.Matrix.rows(
                [self.Displacement0[self.ICON[element, i]] for i in range(NVERTS)]
            )

        @ti.func
        def map_scalar_node_to_elem(self, element, field):
            # A length-nverts VECTOR, as Sim_manager_base gathers it (#909, L496).
            return ti.Vector([field[self.ICON[element, i]] for i in range(NVERTS)])

        @ti.kernel
        def _fill_vol0(self):
            for elm in range(self.NELM):
                xyz = self.get_el_pos(elm)
                for GPi in range(self.element.nGP):
                    J, _dN = self.element.Jacobian_mat(GPi, xyz)
                    self.Vol0[elm, GPi] = J.determinant()

        def set_displacement(self, U):
            self.Displacement.from_numpy(np.ascontiguousarray(U, dtype=np.float64))

        def set_displacement0(self, U):
            self.Displacement0.from_numpy(np.ascontiguousarray(U, dtype=np.float64))

        def set_stress0(self, sig_voigt):
            arr = np.zeros((self.NELM, self.element.nGP, 6), dtype=np.float64)
            arr[:, :, :] = np.asarray(sig_voigt, dtype=np.float64)
            self.Stress0.from_numpy(arr)
            if hasattr(self, "Stress_eff0"):
                self.Stress_eff0.from_numpy(arr)  # intact history: effective = stored

        def inner_force(self, integrator):
            self.Force.fill(0.0)
            integrator.Calc_Inner_Force()
            return self.Force.to_numpy().reshape(-1)

    return MockSim()


def _with_route(integrator, formulation, geometric_stiffness):
    integrator._formulation = formulation
    integrator._geometric_stiffness = geometric_stiffness
    return integrator


def _elastic(formulation, geometric_stiffness):
    from tifem.FE_integrators.FE_integrator_Disp_Elastic import MechanicalIntegrator

    sim = _mock_sim(_elastic_constit(), plastic_fields=False, implicit_archives=False, phi=False)
    return sim, _with_route(MechanicalIntegrator(sim), formulation, geometric_stiffness)


def _plastic(formulation, geometric_stiffness):
    from tifem.FE_integrators.FE_integrator_Disp_Plastic import MechanicalIntegrator

    sim = _mock_sim(
        _make_cpp_constit("tl_implicit_plastic_mat"),
        plastic_fields=True,
        implicit_archives=True,
        phi=False,
    )
    return sim, _with_route(MechanicalIntegrator(sim), formulation, geometric_stiffness)


def _vpf(formulation):
    """Explicit VPF integrator; its path keeps no PEEQ0/EPrate0/El_Temp0 archives."""
    from tifem.FE_integrators.FE_integrator_Disp_VPF import MechanicalVPFIntegrator

    sim = _mock_sim(
        _make_cpp_constit("tl_explicit_vpf_mat"),
        plastic_fields=True,
        implicit_archives=False,
        phi=True,
    )
    return sim, _with_route(MechanicalVPFIntegrator(sim), formulation, False)


def _trace_get_G_calls(sim):
    """Wrap ``sim.element.get_G`` so every kernel compile that traces it appends to the returned list.

    ``ti.static`` runs at compile time, so the list length counts compiled ``get_G`` call sites, not
    runtime evaluations. Must be installed before the integrator's first kernel launch.
    """
    calls = []
    original = sim.element.get_G

    @ti.func
    def traced_get_G(GPi, Nodes_xyz):
        ti.static(calls.append(1))
        return original(GPi, Nodes_xyz)

    sim.element.get_G = traced_get_G
    return calls


def _start_plastic_step(sim, U0, U2, sig0):
    sim.set_displacement0(U0)
    sim.set_displacement(U2)
    sim.set_stress0(sig0)
    if hasattr(sim, "PEEQ0"):
        sim.PEEQ0.fill(0.0)
    sim.PEEQ.fill(0.0)


def _small_strain_reference(sim, U):
    """(eps, sigma, f_int, K) of the linear elastic small-strain element."""
    B = _element_B(sim)
    eps = B @ U.reshape(-1)
    C = _C_voigt()
    sigma = C @ eps
    w = _gp_volume(sim)
    return eps, sigma, B.T @ (VOIGT_METRIC @ sigma) * w, B.T @ (VOIGT_METRIC @ C) @ B * w


def _uniaxial_stretch(lam):
    return TET4_COORDS @ np.diag([lam, 1.0, 1.0]).T - TET4_COORDS


def _fd_tangent(residual, u0, eps):
    K_fd = np.zeros((NDOF, NDOF))
    for j in range(NDOF):
        du = np.zeros(NDOF)
        du[j] = eps
        K_fd[:, j] = (residual(u0 + du) - residual(u0 - du)) / (2.0 * eps)
    return K_fd


# --------------------------------------------------------------------------- elastic SVK


class TestElasticSvkRoute:
    """FE_integrator_Disp_Elastic: Green-Lagrange strain, PK2 = C:E, Cauchy stored in Sim.Stress."""

    def test_rigid_rotation_is_stress_free_only_on_tl_path(self):
        R = _rotation_about_z(0.4)
        U = (TET4_COORDS @ R.T) - TET4_COORDS

        sim, it = _elastic("total_lagrangian", geometric_stiffness=True)
        sim.set_displacement(U)
        f_int = sim.inner_force(it)
        assert np.linalg.norm(f_int) < 1e-9
        assert np.linalg.norm(sim.Stress.to_numpy()) < 1e-9
        assert np.linalg.norm(sim.Strain.to_numpy()) < 1e-10

        sim_ss, it_ss = _elastic("small_strain", geometric_stiffness=False)
        sim_ss.set_displacement(U)
        assert np.linalg.norm(sim_ss.inner_force(it_ss)) > 1e-3

    def test_stored_cauchy_strain_and_force_match_closed_form_svk(self):
        F = np.array([[1.1, 0.05, 0.0], [0.0, 0.95, 0.02], [0.03, 0.0, 1.02]])
        U = TET4_COORDS @ F.T - TET4_COORDS

        sim, it = _elastic("total_lagrangian", geometric_stiffness=True)
        sim.set_displacement(U)
        f_int = sim.inner_force(it)

        E_voigt = _green_lagrange_voigt(F)
        S_voigt = _C_voigt() @ E_voigt
        sigma = (F @ _voigt_to_full(S_voigt) @ F.T) / np.linalg.det(F)
        stored_sigma = sim.Stress.to_numpy()[0, 0]
        np.testing.assert_allclose(stored_sigma, _full_to_voigt(sigma), rtol=1e-10)
        np.testing.assert_allclose(sim.Strain.to_numpy()[0, 0], E_voigt, rtol=1e-10)
        assert not np.allclose(stored_sigma, S_voigt)

        BB = _element_B(sim) + _element_BNL(sim, U)
        f_ref = BB.T @ (VOIGT_METRIC @ S_voigt) * _gp_volume(sim)
        np.testing.assert_allclose(f_int, f_ref, rtol=1e-10)

    def test_tangent_matches_finite_difference(self):
        U0 = 0.02 * np.random.default_rng(11).standard_normal((NVERTS, 3))
        sim, it = _elastic("total_lagrangian", geometric_stiffness=True)

        def residual(Uflat):
            sim.set_displacement(Uflat.reshape(NVERTS, 3))
            return sim.inner_force(it)

        sim.set_displacement(U0)
        it.Calc_Element_Stiffness()
        K = sim.Ktangent.to_numpy()[0]
        np.testing.assert_allclose(
            K, _fd_tangent(residual, U0.reshape(-1), 1e-6), rtol=1e-5, atol=1e-6
        )

    def test_geometric_stiffness_toggle_adds_symmetric_k_geo(self):
        U = _uniaxial_stretch(1.3)

        def tangent(geom):
            sim, it = _elastic("total_lagrangian", geometric_stiffness=geom)
            sim.set_displacement(U)
            it.Calc_Element_Stiffness()
            return sim.Ktangent.to_numpy()[0]

        K_on, K_off = tangent(True), tangent(False)
        K_geo = K_on - K_off
        assert np.linalg.norm(K_geo) > 1e-6
        np.testing.assert_allclose(K_geo, K_geo.T, atol=1e-10)
        np.testing.assert_allclose(K_off, K_off.T, atol=1e-8)

    def test_geometric_stiffness_off_never_compiles_get_G(self):
        """Disabling geometric stiffness leaves get_G out of the TL tangent kernel; enabling it keeps get_G in."""
        U = _uniaxial_stretch(1.3)

        def traced_calls(geom):
            sim, it = _elastic("total_lagrangian", geometric_stiffness=geom)
            calls = _trace_get_G_calls(sim)
            sim.set_displacement(U)
            it.Calc_Element_Stiffness()
            return len(calls)

        assert traced_calls(False) == 0
        assert traced_calls(True) > 0

    def test_small_strain_path_matches_linear_elastic_reference(self):
        U = 0.01 * np.random.default_rng(3).standard_normal((NVERTS, 3))
        sim, it = _elastic("small_strain", geometric_stiffness=False)
        sim.set_displacement(U)
        f_int = sim.inner_force(it)
        it.Calc_Element_Stiffness()

        eps, sigma, f_ref, K_ref = _small_strain_reference(sim, U)
        np.testing.assert_allclose(sim.Strain.to_numpy()[0, 0], eps, rtol=1e-12)
        np.testing.assert_allclose(sim.Stress.to_numpy()[0, 0], sigma, rtol=1e-12)
        np.testing.assert_allclose(f_int, f_ref, rtol=1e-12)
        np.testing.assert_allclose(sim.Ktangent.to_numpy()[0], K_ref, rtol=1e-12)

        sim.set_displacement(2.0 * U)
        np.testing.assert_allclose(sim.inner_force(it), 2.0 * f_int, rtol=1e-12)


# --------------------------------------------------------------------------- implicit plastic


class TestImplicitPlasticCorotationalRoute:
    """FE_integrator_Disp_Plastic: Hughes-Winget mid-frame return map, end-frame Cauchy, TL assembly."""

    def test_superposed_rotation_leaves_peeq_and_unrotated_stress_invariant(self):
        U0 = np.zeros((NVERTS, 3))
        U2 = _uniaxial_stretch(1.05)
        sig0 = np.array([0.30, -0.10, 0.05, 0.04, -0.02, 0.01])

        sim, it = _plastic("total_lagrangian", geometric_stiffness=False)
        _start_plastic_step(sim, U0, U2, sig0)
        sim.inner_force(it)
        peeq_ref = sim.PEEQ.to_numpy()[0, 0]
        sig_end_ref = sim.Stress.to_numpy()[0, 0]
        assert peeq_ref > 0.0

        # Superpose x -> R x on the whole motion: u_rot = (R - I) X + R u.
        R = _rotation_general(0.3, -0.4, 0.5)
        RmI_X = (TET4_COORDS @ R.T) - TET4_COORDS
        simr, itr = _plastic("total_lagrangian", geometric_stiffness=False)
        _start_plastic_step(
            simr,
            RmI_X + U0 @ R.T,
            RmI_X + U2 @ R.T,
            _full_to_voigt(R @ _voigt_to_full(sig0) @ R.T),
        )
        simr.inner_force(itr)

        np.testing.assert_allclose(simr.PEEQ.to_numpy()[0, 0], peeq_ref, rtol=1e-7, atol=1e-9)
        sig_back = _full_to_voigt(R.T @ _voigt_to_full(simr.Stress.to_numpy()[0, 0]) @ R)
        np.testing.assert_allclose(sig_back, sig_end_ref, rtol=1e-6, atol=1e-8)

    def test_tangent_matches_finite_difference_without_carried_stress(self):
        """K = K_mat + K_geo (continuum Cep, no spin term) equals the FD tangent on an elastic step."""
        sim, it = _plastic("total_lagrangian", geometric_stiffness=True)
        sim.set_displacement0(np.zeros((NVERTS, 3)))
        sim.set_stress0(np.zeros(6))
        sim.PEEQ0.fill(0.0)
        sim.PEEQ.fill(0.0)

        def residual(Uflat):
            sim.set_displacement(Uflat.reshape(NVERTS, 3))
            return sim.inner_force(it)

        U = (1e-7 * np.random.default_rng(7).standard_normal((NVERTS, 3))).reshape(-1)
        residual(U)
        it.Calc_Element_Stiffness()
        K = sim.Ktangent.to_numpy()[0].copy()
        K_fd = _fd_tangent(residual, U, 1e-8)
        assert sim.PEEQ.to_numpy()[0, 0] == 0.0
        np.testing.assert_allclose(K, K_fd, rtol=1e-5, atol=1e-5)

    def test_stress_terms_toggle_adds_geometric_and_pullback_contributions(self):
        """The toggle controls initial stress and PK2 pull-back terms; see lesson L20261110-xj72."""
        U0 = np.zeros((NVERTS, 3))
        F = np.diag([1.04, 1.0, 1.0])
        U2 = TET4_COORDS @ (F - np.eye(3)).T
        sig0 = np.array([0.20, 0.0, 0.0, 0.0, 0.0, 0.0])

        def tangent(geom):
            sim, it = _plastic("total_lagrangian", geometric_stiffness=geom)
            _start_plastic_step(sim, U0, U2, sig0)
            sim.inner_force(it)
            it.Calc_Element_Stiffness()
            return sim, sim.Ktangent.to_numpy()[0]

        sim, K_on = tangent(True)
        _, K_off = tangent(False)
        Finv = np.linalg.inv(F)
        S = np.linalg.det(F) * Finv @ _voigt_to_full(sim.Stress.to_numpy()[0, 0]) @ Finv.T
        Cinv = Finv @ Finv.T
        gradients = np.array(
            [[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        )
        K_geo = np.kron(gradients @ S @ gradients.T, np.eye(3)) * _gp_volume(sim)
        C_pullback = np.empty((6, 6))
        for b in range(6):
            dE = _voigt_to_full(np.eye(6)[b])
            dS = -(Cinv @ dE @ S + S @ dE @ Cinv)
            dS += 0.5 * (S * np.sum(Cinv * dE) + Cinv * np.sum(S * dE))
            C_pullback[:, b] = _full_to_voigt(dS)
        BB = _element_B(sim) + _element_BNL(sim, U2)
        K_pullback = BB.T @ VOIGT_METRIC @ C_pullback @ BB * _gp_volume(sim)
        assert np.linalg.norm(K_geo) > 1e-6
        assert np.linalg.norm(K_pullback) > 1e-6
        np.testing.assert_allclose(K_on - K_off, K_geo + K_pullback, atol=1e-10)
        np.testing.assert_allclose(K_geo, K_geo.T, atol=1e-12)
        np.testing.assert_allclose(K_pullback, K_pullback.T, atol=1e-12)

    def test_geometric_stiffness_off_never_compiles_get_G(self):
        """Disabling geometric stiffness leaves get_G and the PK2 read out of the TL contraction kernel."""
        U0 = np.zeros((NVERTS, 3))
        U2 = _uniaxial_stretch(1.04)
        sig0 = np.array([0.20, 0.0, 0.0, 0.0, 0.0, 0.0])

        def traced_calls(geom):
            sim, it = _plastic("total_lagrangian", geometric_stiffness=geom)
            calls = _trace_get_G_calls(sim)
            _start_plastic_step(sim, U0, U2, sig0)
            sim.inner_force(it)
            it.Calc_Element_Stiffness()
            return len(calls)

        assert traced_calls(False) == 0
        assert traced_calls(True) > 0

    def test_small_strain_path_below_yield_matches_linear_elastic_reference(self):
        U = 1e-4 * np.random.default_rng(3).standard_normal((NVERTS, 3))
        sim, it = _plastic("small_strain", geometric_stiffness=False)
        _start_plastic_step(sim, np.zeros((NVERTS, 3)), U, np.zeros(6))
        sim.Strain0.fill(0.0)
        f_int = sim.inner_force(it)
        it.Calc_Element_Stiffness()
        assert sim.PEEQ.to_numpy()[0, 0] == 0.0

        eps, _sigma, f_ref, K_ref = _small_strain_reference(sim, U)
        np.testing.assert_allclose(sim.Strain.to_numpy()[0, 0], eps, rtol=1e-10, atol=1e-14)
        np.testing.assert_allclose(f_int, f_ref, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(sim.Ktangent.to_numpy()[0], K_ref, rtol=1e-9, atol=1e-10)

        sim.set_displacement(0.5 * U)
        np.testing.assert_allclose(sim.inner_force(it), 0.5 * f_int, rtol=1e-9, atol=1e-12)

    def test_rigid_rotation_rotates_archived_stress_without_plastic_flow(self):
        # Small theta keeps the Hughes-Winget O(theta^3) error far below the O(theta) signal.
        R = _rotation_about_z(0.05)
        sig0 = np.array([0.10, -0.05, 0.02, 0.03, 0.0, 0.0])
        sim, it = _plastic("total_lagrangian", geometric_stiffness=False)
        _start_plastic_step(sim, np.zeros((NVERTS, 3)), TET4_COORDS @ R.T - TET4_COORDS, sig0)
        sim.inner_force(it)

        sig_end = sim.Stress.to_numpy()[0, 0]
        np.testing.assert_allclose(sim.PEEQ.to_numpy()[0, 0], 0.0, atol=1e-12)
        expected = _full_to_voigt(R @ _voigt_to_full(sig0) @ R.T)
        np.testing.assert_allclose(sig_end, expected, rtol=1e-5, atol=1e-5)
        assert not np.allclose(sig_end, sig0, atol=1e-3)

    def test_exact_tangent_matches_fd_derivative_along_a_coaxial_stretch(self):
        """A coaxial elastic increment suppresses spin terms but retains a midpoint remainder.

        The small increment keeps that remainder below the directional-derivative tolerance.
        """
        sim, it = _plastic("total_lagrangian", geometric_stiffness=True)
        it._tl_tangent_symmetric = False
        U2, d = _coaxial_prestressed_step(sim)
        K = _tangent_after_residual(sim, it, U2)
        dr = _fd_directional(lambda U: _residual_at(sim, it, U), U2, d, 1e-6)
        assert sim.PEEQ.to_numpy()[0, 0] == 0.0
        Kd = K @ d.reshape(-1)
        assert np.linalg.norm(dr - Kd) / np.linalg.norm(Kd) < 1e-6

    def test_symmetric_tangent_is_symmetric_part_of_exact_tangent(self):
        """The shipped (CG-safe) tangent is sym(K_exact); only S (x) C^-1 is unsymmetric."""

        def tangent(symmetric):
            sim, it = _plastic("total_lagrangian", geometric_stiffness=True)
            it._tl_tangent_symmetric = symmetric
            U2, _d = _coaxial_prestressed_step(sim)
            return _tangent_after_residual(sim, it, U2)

        K_sym, K_exact = tangent(True), tangent(False)
        scale = np.max(np.abs(K_exact))
        np.testing.assert_allclose(K_sym, K_sym.T, rtol=0.0, atol=1e-12 * scale)
        np.testing.assert_allclose(K_sym, 0.5 * (K_exact + K_exact.T), rtol=0.0, atol=1e-12 * scale)
        assert np.max(np.abs(K_exact - K_exact.T)) > 1e-6 * scale

    @pytest.mark.parametrize("symmetric", [True, False])
    def test_k_local_route_matches_split_kernel_tangent(self, symmetric):
        """``get_E_tangent``'s K_local TL branch assembles the same tangent as the split kernels."""
        sim, it = _plastic("total_lagrangian", geometric_stiffness=True)
        it._tl_tangent_symmetric = symmetric
        U2, _d = _coaxial_prestressed_step(sim)
        K_split = _tangent_after_residual(sim, it, U2)
        sim.Ktangent.fill(0.0)
        it._calc_element_stiffness_kernel(True)
        K_local = sim.Ktangent.to_numpy()[0].copy()
        np.testing.assert_allclose(K_local, K_split, rtol=0.0, atol=1e-12 * np.max(np.abs(K_split)))


def _coaxial_prestressed_step(sim):
    """Elastic step stretch(1e-3) -> stretch(2e-3) from a coaxial archived stress; returns (U2, d)."""
    U0 = TET4_COORDS @ np.diag([1.0e-3, -2.0e-4, 3.0e-4]).T
    U2 = TET4_COORDS @ np.diag([2.0e-3, -5.0e-4, 6.0e-4]).T
    _start_plastic_step(sim, U0, U2, np.array([0.21, 0.04, 0.07, 0.0, 0.0, 0.0]))
    d = TET4_COORDS @ np.diag([1.0, -0.3, 0.5]).T
    return U2, d


def _residual_at(sim, it, U):
    sim.set_displacement(U)
    return sim.inner_force(it)


def _tangent_after_residual(sim, it, U):
    """Newton-Krylov order: residual at U (refreshes Sim.Stress), then the tangent."""
    _residual_at(sim, it, U)
    it.Calc_Element_Stiffness()
    return sim.Ktangent.to_numpy()[0].copy()


def _fd_directional(residual, U, d, h):
    return (residual(U + h * d) - residual(U - h * d)) / (2.0 * h)


# --------------------------------------------------------------------------- explicit VPF


class TestExplicitVpfCorotationalRoute:
    """FE_integrator_Disp_VPF.Calc_Inner_Force: corotational TL force, no assembled tangent."""

    def test_tl_force_equals_pk2_push_back_of_stored_cauchy_and_leaves_tangent_untouched(self):
        F = np.diag([1.05, 1.0, 1.0])
        U2 = TET4_COORDS @ F.T - TET4_COORDS
        sim, it = _vpf("total_lagrangian")
        sim.Ktangent.fill(0.0)
        _start_plastic_step(sim, np.zeros((NVERTS, 3)), U2, np.zeros(6))
        f_int = sim.inner_force(it)

        F_inv = np.linalg.inv(F)
        sigma_end = _voigt_to_full(sim.Stress.to_numpy()[0, 0])
        S_voigt = _full_to_voigt(np.linalg.det(F) * (F_inv @ sigma_end @ F_inv.T))
        BB = _element_B(sim) + _element_BNL(sim, U2)
        f_ref = BB.T @ (VOIGT_METRIC @ S_voigt) * _gp_volume(sim)
        np.testing.assert_allclose(f_int, f_ref, rtol=1e-7, atol=1e-10)
        assert np.all(sim.Ktangent.to_numpy() == 0.0)

    def test_small_strain_path_feeds_strain_rate_and_matches_elastic_reference(self):
        # dt != 1: the elastic predictor scales its rate input by dt, so the route must pass deps/dt.
        U = 1e-4 * np.random.default_rng(11).standard_normal((NVERTS, 3))
        sim, it = _vpf("small_strain")
        sim.dt = 1.0e-7
        _start_plastic_step(sim, np.zeros((NVERTS, 3)), U, np.zeros(6))
        sim.Strain0.fill(0.0)
        f_int = sim.inner_force(it)
        assert sim.PEEQ.to_numpy()[0, 0] == 0.0

        eps, sigma, f_ref, _K = _small_strain_reference(sim, U)
        np.testing.assert_allclose(sim.Stress.to_numpy()[0, 0], sigma, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(sim.Strain.to_numpy()[0, 0], eps, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(f_int, f_ref, rtol=1e-9, atol=1e-12)

    def test_rigid_rotation_rotates_archived_stress_without_plastic_flow(self):
        R = _rotation_about_z(0.05)
        sig0 = np.array([0.10, -0.05, 0.02, 0.03, 0.0, 0.0])
        sim, it = _vpf("total_lagrangian")
        _start_plastic_step(sim, np.zeros((NVERTS, 3)), TET4_COORDS @ R.T - TET4_COORDS, sig0)
        sim.inner_force(it)

        sig_end = sim.Stress.to_numpy()[0, 0]
        np.testing.assert_allclose(sim.PEEQ.to_numpy()[0, 0], 0.0, atol=1e-12)
        expected = _full_to_voigt(R @ _voigt_to_full(sig0) @ R.T)
        np.testing.assert_allclose(sig_end, expected, rtol=1e-5, atol=1e-5)
        assert not np.allclose(sig_end, sig0, atol=1e-3)
