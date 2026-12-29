"""PK1 tangent path of the oriented finite-strain history route (``tl_tangent='exact'``).

The real ``MechanicalIntegrator`` runs one Tet4 element through a minimal mock Sim with a
closed-form, history-shaped law that is neither objective nor isotropic: S = lambda tr(eps) I +
2 mu eps + beta eps_00 e1 (x) e1 with eps = sym(F - I) in the material frame, P = F S. Its dS/dE
does not exist as a minor-symmetric 6x6, so only grad(N)^T (dP/dF) grad(N) is the consistent
tangent. The law compiles in seconds, unlike the Hencky-Hill law of the integration suite.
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
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64
)
# dN/dX of the reference Tet4 above (constant).
TET4_DN = np.array([[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
LAM, MU, BETA = 70.0, 45.0, 30.0
_SYM = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def _dS_table():
    """D_mjkl = dS_mj/dF_kl of the mock law (constant), as nested tuples for ``ti.static``."""
    eye = np.eye(3)
    D = LAM * np.einsum("mj,kl->mjkl", eye, eye) + MU * (
        np.einsum("mk,jl->mjkl", eye, eye) + np.einsum("ml,jk->mjkl", eye, eye)
    )
    D[0, 0, 0, 0] += BETA
    return D


_D = _dS_table()
_D_TABLE = tuple(tuple(tuple(tuple(float(x) for x in r3) for r3 in r2) for r2 in r1) for r1 in _D)
# Pattern-2 6x6 of D (shear columns x2): the PK2 path's read-off for this law.
_C6_TABLE = [
    [float(_D[p, q, k, l]) * (2.0 if k != l else 1.0) for (k, l) in _SYM] for (p, q) in _SYM
]


@pytest.fixture(scope="module", autouse=True)
def _init_taichi():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, unrolling_limit=0)
    yield
    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)


def _rotation():
    """A proper rotation mixing all three axes."""
    a, b, g = 0.5, -0.4, 0.6
    cx, sx, cy, sy, cz, sz = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(g), np.sin(g)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return Rz @ Ry @ Rx


# --------------------------------------------------------------------------- numpy law


def _law_np(F_mat):
    """Material-frame (P, A = dP/dF) of the mock law."""
    eye = np.eye(3)
    eps = 0.5 * (F_mat - eye + (F_mat - eye).T)
    S = LAM * np.trace(eps) * eye + 2.0 * MU * eps
    S[0, 0] += BETA * eps[0, 0]
    A = np.einsum("ik,lj->ijkl", eye, S) + np.einsum("im,mjkl->ijkl", F_mat, _D)
    return F_mat @ S, A


def _global_A(F, R):
    _P, A_mat = _law_np(R.T @ F @ R)
    return np.einsum("im,jn,ko,lp,mnop->ijkl", R, R, R, R, A_mat)


def _global_P(F, R):
    P_mat, _A = _law_np(R.T @ F @ R)
    return R @ P_mat @ R.T


# --------------------------------------------------------------------------- Taichi mock law


@ti.data_oriented
class _MockHistoryLaw:
    """History-shaped mock law: ``eval_pk1`` / ``eval_pk2`` with (F, F_t, be_t, ep_t) and pass-through history."""

    requires_history = True

    @ti.func
    def _response(self, F):
        eye = ti.Matrix.identity(ti.f64, 3)
        eps = 0.5 * (F - eye + (F - eye).transpose())
        S = LAM * eps.trace() * eye + 2.0 * MU * eps
        S[0, 0] += BETA * eps[0, 0]
        return S

    @ti.func
    def eval_pk1(self, F, F_t, be_t, ep_t):
        S = self._response(F)
        A = ti.Vector.zero(ti.f64, 81)
        for i, j, k, l in ti.static(ti.ndrange(3, 3, 3, 3)):
            v = 0.0
            if ti.static(i == k):
                v += S[l, j]
            for m in ti.static(range(3)):
                v += F[i, m] * ti.static(_D_TABLE[m][j][k][l])
            A[i * 27 + j * 9 + k * 3 + l] = v
        return F @ S, A, be_t, ep_t

    @ti.func
    def eval_pk2(self, F, F_t, be_t, ep_t):
        return self._response(F), ti.Matrix(_C6_TABLE, ti.f64), be_t, ep_t


@ti.data_oriented
class _MockTransactionalHistoryLaw(_MockHistoryLaw):
    """Adds the diagnostics and certificate entries that make the integrator stage a transaction."""

    @ti.func
    def eval_pk2_stress_diagnostics(self, F, F_t, be_t, ep_t, with_trial):
        one, zero = ti.cast(1, ti.i32), ti.cast(0, ti.i32)
        return self._response(F), be_t, ep_t, one, zero, ti.Vector.zero(ti.f64, 13)

    @ti.func
    def eval_pk2_diagnostics(self, F, F_t, be_t, ep_t, with_trial):
        one, zero = ti.cast(1, ti.i32), ti.cast(0, ti.i32)
        trial = ti.Vector.zero(ti.f64, 13)
        return self._response(F), ti.Matrix(_C6_TABLE, ti.f64), be_t, ep_t, one, zero, trial

    @ti.func
    def eval_pk1_diagnostics(self, F, F_t, be_t, ep_t, with_trial):
        one, zero = ti.cast(1, ti.i32), ti.cast(0, ti.i32)
        _P, A, be, ep = self.eval_pk1(F, F_t, be_t, ep_t)
        return self._response(F), A, be, ep, one, zero, ti.Vector.zero(ti.f64, 13)

    @ti.func
    def certify_returned_pk2_stress(self, F, F_t, be_t, ep_t, trial, S, be, ep):
        one, zero = ti.cast(1, ti.i32), ti.cast(0, ti.i32)
        return one, zero, zero, ti.Vector.zero(ti.f64, 8)


def _mock_sim(constit, R):
    """Single-Tet4 Sim stand-in carrying the GP history and orientation fields of the route."""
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
            self.dt = 1.0
            self.debug = SimpleNamespace(assemble_full_K=False)
            self.element = Element(Tet4())
            gp = (self.NELM, self.element.nGP)
            self.ICON = ti.field(ti.i32, shape=(self.NELM, NVERTS))
            self.Ktangent = ti.field(ti.f64, shape=(self.NELM, NDOF, NDOF))
            self.GlobalDiag = ti.Vector.field(3, ti.f64, shape=(NVERTS,))
            self.Vol0 = ti.field(ti.f64, shape=gp)
            self.Stress = ti.Vector.field(6, ti.f64, shape=gp)
            self.Strain = ti.Vector.field(6, ti.f64, shape=gp)
            self.Force = ti.Vector.field(3, ti.f64, shape=(NVERTS,))
            self.Displacement = ti.Vector.field(3, ti.f64, shape=(NVERTS,))
            self.Displacement0 = ti.Vector.field(3, ti.f64, shape=(NVERTS,))
            self.Nodes_xyz_global = ti.Vector.field(3, ti.f64, shape=(NVERTS,))
            self.be_t = ti.Vector.field(6, ti.f64, shape=gp)
            self.be_t0 = ti.Vector.field(6, ti.f64, shape=gp)
            self.ep_t = ti.field(ti.f64, shape=gp)
            self.ep_t0 = ti.field(ti.f64, shape=gp)
            self.R_palette = ti.Matrix.field(3, 3, ti.f64, shape=(2,))
            self.orient_id = ti.field(ti.i32, shape=(1,))
            self.R_palette.from_numpy(np.stack([np.eye(3), R]))
            self.orient_id[0] = 1
            self.Nodes_xyz_global.from_numpy(TET4_COORDS)
            self.ICON.from_numpy(np.arange(NVERTS, dtype=np.int32).reshape(1, NVERTS))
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

        @ti.kernel
        def _fill_vol0(self):
            for elm in range(self.NELM):
                xyz = self.get_el_pos(elm)
                for GPi in range(self.element.nGP):
                    J, _dN = self.element.Jacobian_mat(GPi, xyz)
                    self.Vol0[elm, GPi] = J.determinant()

        @ti.kernel
        def gp_volume(self) -> ti.f64:
            return self.Vol0[0, 0] * self.element.GPs[0][3]

    return MockSim()


def _integrator(constit, *, symmetric, geometric_stiffness=True):
    from tifem.FE_integrators.FE_integrator_Disp_Elastic import MechanicalIntegrator

    sim = _mock_sim(constit, _rotation())
    integ = MechanicalIntegrator(sim)
    integ._formulation = "total_lagrangian"
    integ._geometric_stiffness = geometric_stiffness
    integ._oriented_eval_pk1_hist = True
    integ._tl_tangent_symmetric = symmetric
    return sim, integ


def _fint(sim, integ, U):
    sim.Displacement.from_numpy(np.ascontiguousarray(U))
    sim.Force.fill(0.0)
    integ.Calc_Inner_Force()
    return sim.Force.to_numpy().reshape(-1)


def _tangent(sim, integ, U):
    sim.Displacement.from_numpy(np.ascontiguousarray(U))
    integ.Calc_Element_Stiffness()
    return sim.Ktangent.to_numpy()[0]


# A finite, non-symmetric displacement gradient (F well away from I and from rotations).
_GRAD_U = np.array([[0.06, 0.035, -0.02], [-0.015, -0.04, 0.025], [0.03, 0.01, 0.05]])
_U = TET4_COORDS @ _GRAD_U.T


@pytest.mark.parametrize(
    "law_cls",
    [_MockTransactionalHistoryLaw, _MockHistoryLaw],
    ids=["transactional", "store_kernel"],
)
def test_pk1_path_is_the_exact_linearisation_of_the_internal_force(law_cls):
    """K = grad(N)^T A grad(N) vol0 to round-off, equals the central FD of Fint, and is unsymmetric."""
    sim, integ = _integrator(law_cls(), symmetric=False)
    assert integ._oriented_hist_transactional is (law_cls is _MockTransactionalHistoryLaw)
    R = _rotation()
    F = np.eye(3) + _GRAD_U
    vol0 = sim.gp_volume()

    f = _fint(sim, integ, _U)
    f_ref = (TET4_DN @ _global_P(F, R).T).reshape(-1) * vol0
    np.testing.assert_allclose(f, f_ref, rtol=1e-12, atol=1e-12)

    K = _tangent(sim, integ, _U)
    assert integ._tl_hist_C6 is None and integ._tl_hist_A is not None
    K_ref = np.einsum("aj,ijkl,bl->aibk", TET4_DN, _global_A(F, R), TET4_DN).reshape(NDOF, NDOF)
    np.testing.assert_allclose(K, K_ref * vol0, rtol=1e-12, atol=1e-10)

    h = 1.0e-6
    K_fd = np.zeros((NDOF, NDOF))
    for col in range(NDOF):
        dU = np.zeros(NDOF)
        dU[col] = h
        dU = dU.reshape(NVERTS, 3)
        K_fd[:, col] = (_fint(sim, integ, _U + dU) - _fint(sim, integ, _U - dU)) / (2.0 * h)
    gap = np.max(np.abs(K - K_fd)) / np.max(np.abs(K))
    assert gap < 1e-8, f"PK1 tangent vs FD of Fint: {gap:.3e}"
    assert np.max(np.abs(K - K.T)) / np.max(np.abs(K)) > 1e-3


def test_symmetric_and_no_geometric_stiffness_keep_the_pk2_path():
    """``_tl_tangent_symmetric=True``, or False without K_geo, assembles the PK2 path (C6 cache, no A)."""
    sim, integ = _integrator(_MockTransactionalHistoryLaw(), symmetric=True)
    K_sym = _tangent(sim, integ, _U)
    assert integ._tl_hist_A is None and integ._tl_hist_C6 is not None
    F = np.eye(3) + _GRAD_U
    K_ref = np.einsum("aj,ijkl,bl->aibk", TET4_DN, _global_A(F, _rotation()), TET4_DN)
    K_ref = K_ref.reshape(NDOF, NDOF) * sim.gp_volume()
    # The law is not objective, so the PK2 read-off cannot be the exact tangent.
    assert np.max(np.abs(K_sym - K_ref)) / np.max(np.abs(K_ref)) > 1e-3

    _sim, integ_nogeo = _integrator(
        _MockTransactionalHistoryLaw(), symmetric=False, geometric_stiffness=False
    )
    assert integ_nogeo._hist_pk1_tangent() is False
    integ_nogeo._setup_hist_scratch()
    assert integ_nogeo._tl_hist_A is None and integ_nogeo._tl_hist_C6 is not None
