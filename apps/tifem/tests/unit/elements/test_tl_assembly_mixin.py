"""TLAssemblerMixin internal force, material/geometric/PK1 tangents and the ti.static geometric-stiffness gate."""

import gc

import numpy as np
import pytest
import taichi as ti

from tifem.FE_integrators._tl_assembly import TLAssemblerMixin

# Tet4-sized operators (12 dof): the mixin is element-independent and this keeps compiles cheap.
NVERTS = 4
NDOF = NVERTS * 3  # 12


def _voigt_metric():
    """Voigt double-contraction metric M = diag(1,1,1,2,2,2) (shear slots stored once)."""
    return np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])


@pytest.fixture(scope="module", autouse=True)
def _init_taichi():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, unrolling_limit=0)
    yield
    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)


nd1 = ti.types.ndarray(dtype=ti.f64, ndim=1)
nd2 = ti.types.ndarray(dtype=ti.f64, ndim=2)

# Inputs arrive as ndarray kernel args (no SNode budget) and are loaded into local matrices.


@ti.data_oriented
class _ThrowawayTLIntegrator(TLAssemblerMixin):
    """Integrator stand-in carrying the _formulation / _geometric_stiffness route flags."""

    def __init__(self, formulation="total_lagrangian", geometric_stiffness=True):
        self._formulation = formulation
        self._geometric_stiffness = geometric_stiffness

    # --- python-side drivers: stage numpy inputs, launch kernel, return numpy.
    def run_internal_force(self, S_voigt, B, BNL, vol0):
        out = np.zeros(NDOF)
        self._k_internal_force(
            np.ascontiguousarray(S_voigt),
            np.ascontiguousarray(B),
            np.ascontiguousarray(BNL),
            float(vol0),
            out,
        )
        return out

    def run_material_tangent(self, C_mat, B, BNL, vol0):
        out = np.zeros((NDOF, NDOF))
        self._k_material_tangent(
            np.ascontiguousarray(C_mat),
            np.ascontiguousarray(B),
            np.ascontiguousarray(BNL),
            float(vol0),
            out,
        )
        return out

    def run_geometric_tangent(self, S_pk2, G, vol0):
        out = np.zeros((NDOF, NDOF))
        self._k_geometric_tangent(
            np.ascontiguousarray(S_pk2),
            np.ascontiguousarray(G),
            float(vol0),
            out,
        )
        return out

    def run_total_tangent(self, C_mat, B, BNL, S_pk2, G, vol0):
        out = np.zeros((NDOF, NDOF))
        self._k_total_tangent(
            np.ascontiguousarray(C_mat),
            np.ascontiguousarray(B),
            np.ascontiguousarray(BNL),
            np.ascontiguousarray(S_pk2),
            np.ascontiguousarray(G),
            float(vol0),
            out,
        )
        return out

    # --- Taichi kernels: load ndarrays -> matrices, call mixin helper, store.
    @ti.kernel
    def _k_internal_force(self, S_voigt: nd1, B: nd2, BNL: nd2, vol0: ti.f64, out: nd1):
        Sv = ti.Vector.zero(ti.f64, 6)
        for i in ti.static(range(6)):
            Sv[i] = S_voigt[i]
        Bm = ti.Matrix.zero(ti.f64, 6, NDOF)
        Bnl = ti.Matrix.zero(ti.f64, 6, NDOF)
        for i, j in ti.static(ti.ndrange(6, NDOF)):
            Bm[i, j] = B[i, j]
            Bnl[i, j] = BNL[i, j]
        f = self._tl_internal_force(Sv, Bm, Bnl, vol0)
        for i in range(NDOF):
            out[i] = f[i]

    @ti.kernel
    def _k_material_tangent(self, C_mat: nd2, B: nd2, BNL: nd2, vol0: ti.f64, out: nd2):
        Cm = ti.Matrix.zero(ti.f64, 6, 6)
        for i, j in ti.static(ti.ndrange(6, 6)):
            Cm[i, j] = C_mat[i, j]
        Bm = ti.Matrix.zero(ti.f64, 6, NDOF)
        Bnl = ti.Matrix.zero(ti.f64, 6, NDOF)
        for i, j in ti.static(ti.ndrange(6, NDOF)):
            Bm[i, j] = B[i, j]
            Bnl[i, j] = BNL[i, j]
        K = self._tl_material_tangent(Cm, Bm, Bnl, vol0)
        for i, j in ti.ndrange(NDOF, NDOF):
            out[i, j] = K[i, j]

    @ti.kernel
    def _k_geometric_tangent(self, S_pk2: nd2, G: nd2, vol0: ti.f64, out: nd2):
        Sm = ti.Matrix.zero(ti.f64, 3, 3)
        for i, j in ti.static(ti.ndrange(3, 3)):
            Sm[i, j] = S_pk2[i, j]
        Gm = ti.Matrix.zero(ti.f64, 9, NDOF)
        for i, j in ti.static(ti.ndrange(9, NDOF)):
            Gm[i, j] = G[i, j]
        K = self._tl_geometric_tangent(Sm, Gm, vol0)
        for i, j in ti.ndrange(NDOF, NDOF):
            out[i, j] = K[i, j]

    @ti.kernel
    def _k_total_tangent(
        self,
        C_mat: nd2,
        B: nd2,
        BNL: nd2,
        S_pk2: nd2,
        G: nd2,
        vol0: ti.f64,
        out: nd2,
    ):
        """_tl_total_tangent owns the geometric-stiffness gate."""
        Cm = ti.Matrix.zero(ti.f64, 6, 6)
        for i, j in ti.static(ti.ndrange(6, 6)):
            Cm[i, j] = C_mat[i, j]
        Bm = ti.Matrix.zero(ti.f64, 6, NDOF)
        Bnl = ti.Matrix.zero(ti.f64, 6, NDOF)
        for i, j in ti.static(ti.ndrange(6, NDOF)):
            Bm[i, j] = B[i, j]
            Bnl[i, j] = BNL[i, j]
        Sm = ti.Matrix.zero(ti.f64, 3, 3)
        for i, j in ti.static(ti.ndrange(3, 3)):
            Sm[i, j] = S_pk2[i, j]
        Gm = ti.Matrix.zero(ti.f64, 9, NDOF)
        for i, j in ti.static(ti.ndrange(9, NDOF)):
            Gm[i, j] = G[i, j]
        K = self._tl_total_tangent(Cm, Bm, Bnl, Sm, Gm, vol0)
        for i, j in ti.ndrange(NDOF, NDOF):
            out[i, j] = K[i, j]


@ti.data_oriented
class _KtangentSim:
    """Sim stand-in owning only the one-element ``Ktangent`` the accumulating helpers write."""

    def __init__(self):
        self.Ktangent = ti.field(ti.f64, shape=(1, NDOF, NDOF))


@ti.data_oriented
class _ThrowawayPK1Integrator(TLAssemblerMixin):
    """Integrator stand-in for ``_tl_accumulate_pk1``, which accumulates into ``Sim.Ktangent``."""

    def __init__(self):
        self.Sim = _KtangentSim()

    def run_pk1_tangent(self, A, dN_dX, vol0):
        self.Sim.Ktangent.fill(0.0)
        self._k_pk1_tangent(
            np.ascontiguousarray(np.asarray(A).reshape(81)),
            np.ascontiguousarray(dN_dX),
            float(vol0),
        )
        return self.Sim.Ktangent.to_numpy()[0]

    @ti.kernel
    def _k_pk1_tangent(self, A: nd1, dN_dX: nd2, vol0: ti.f64):
        Av = ti.Vector.zero(ti.f64, 81)
        for i in ti.static(range(81)):
            Av[i] = A[i]
        dN = ti.Matrix.zero(ti.f64, NVERTS, 3)
        for a, j in ti.static(ti.ndrange(NVERTS, 3)):
            dN[a, j] = dN_dX[a, j]
        K = ti.Matrix.zero(ti.f64, NDOF, NDOF)
        self._tl_accumulate_pk1(K, Av, dN, vol0)
        self._store_tangent(0, K)


# ---------------------------------------------------------------------------
# numpy reference data builders (deterministic, reproducible).


def _ref_B(seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((6, NDOF))


def _ref_BNL(seed=1):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((6, NDOF))


def _ref_C(seed=2):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((6, 6))
    return A @ A.T  # symmetric positive (constitutive tensor)


def _ref_S_voigt(seed=3):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(6)


def _ref_S_pk2(seed=4):
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((3, 3))
    return 0.5 * (A + A.T)  # symmetric PK2


def _ref_G(seed=5):
    """Synthetic [9, NDOF] geometric-gradient operator matching get_G layout."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((9, NDOF))


def _s_hat(S):
    """9x9 block-diagonal expansion diag(S, S, S) of a 3x3 stress."""
    Z = np.zeros((9, 9))
    for blk in range(3):
        Z[3 * blk : 3 * blk + 3, 3 * blk : 3 * blk + 3] = S
    return Z


# ---------------------------------------------------------------------------


class TestTlAssemblyMixin:
    def test_tl_internal_force_basic_matrix_vector_product(self):
        B, BNL, S, vol0 = _ref_B(), _ref_BNL(), _ref_S_voigt(), 1.37
        it = _ThrowawayTLIntegrator()
        out = it.run_internal_force(S, B, BNL, vol0)
        # Voigt metric M = diag(1,1,1,2,2,2) folded onto S_voigt (storage
        # correction): f = (B+BNL)^T (M S) vol0.
        ref = (B + BNL).T @ (_voigt_metric() @ S) * vol0
        np.testing.assert_allclose(np.asarray(out), ref, rtol=1e-10)

    def test_tl_material_tangent_equals_reference_formula(self):
        B, BNL, C, vol0 = _ref_B(), _ref_BNL(), _ref_C(), 0.91
        it = _ThrowawayTLIntegrator()
        out = it.run_material_tangent(C, B, BNL, vol0)
        BB = B + BNL
        # Metric folded once on the left of C (mirrors get_E_tangent's
        # GC_el = _voigt_metric() @ C_el): K = (B+BNL)^T (M C) (B+BNL) vol0.
        ref = BB.T @ (_voigt_metric() @ C) @ BB * vol0
        np.testing.assert_allclose(np.asarray(out), ref, rtol=1e-10)

    def test_tl_geometric_tangent_equals_reference_formula(self):
        S, G, vol0 = _ref_S_pk2(), _ref_G(), 1.23
        it = _ThrowawayTLIntegrator()
        out = it.run_geometric_tangent(S, G, vol0)
        ref = G.T @ _s_hat(S) @ G * vol0
        np.testing.assert_allclose(np.asarray(out), ref, rtol=1e-10)

    def test_geometric_stiffness_flag_gated_in_total_tangent(self):
        B, BNL, C, S, G = _ref_B(), _ref_BNL(), _ref_C(), _ref_S_pk2(), _ref_G()
        BB = B + BNL
        # Material tangent folds the Voigt metric once on the left of C;
        # geometric tangent (3x3 tensor space) carries no metric.
        Kmat_ref = BB.T @ (_voigt_metric() @ C) @ BB
        Kgeo_ref = G.T @ _s_hat(S) @ G

        # gating ON: total = material + geometric
        on = _ThrowawayTLIntegrator(geometric_stiffness=True)
        K_on = np.asarray(on.run_total_tangent(C, B, BNL, S, G, 1.0))
        np.testing.assert_allclose(K_on, Kmat_ref + Kgeo_ref, rtol=1e-10)

        # gating OFF: geometric term compiled out -> total == material only
        off = _ThrowawayTLIntegrator(geometric_stiffness=False)
        K_off = np.asarray(off.run_total_tangent(C, B, BNL, S, G, 1.0))
        np.testing.assert_allclose(K_off, Kmat_ref, rtol=1e-10)
        # and the two routes must differ (geometric term is non-trivial)
        assert not np.allclose(K_on, K_off)

    def test_tl_assembly_mixin_route_agnostic(self):
        B, BNL, C, vol0 = _ref_B(), _ref_BNL(), _ref_C(), 1.0
        svk = _ThrowawayTLIntegrator(formulation="svk")
        coro = _ThrowawayTLIntegrator(formulation="corotational")
        K_svk = np.asarray(svk.run_material_tangent(C, B, BNL, vol0))
        K_coro = np.asarray(coro.run_material_tangent(C, B, BNL, vol0))
        np.testing.assert_allclose(K_svk, K_coro, rtol=1e-12)

    def test_tl_accumulate_pk1_equals_einsum_for_an_unsymmetric_tangent(self):
        """K[3a+i, 3b+k] = sum_jl dN_aj A_ijkl dN_bl vol0 for a random A with no symmetry at all."""
        rng = np.random.default_rng(6)
        A = rng.standard_normal((3, 3, 3, 3))
        dN = rng.standard_normal((NVERTS, 3))
        vol0 = 0.77
        out = _ThrowawayPK1Integrator().run_pk1_tangent(A, dN, vol0)
        ref = np.einsum("aj,ijkl,bl->aibk", dN, A, dN).reshape(NDOF, NDOF) * vol0
        np.testing.assert_allclose(out, ref, rtol=1e-12, atol=1e-13)
        # A_ijkl and A_klij differ, so this also pins which index pair belongs to which node.
        swapped = np.einsum("aj,klij,bl->aibk", dN, A, dN).reshape(NDOF, NDOF) * vol0
        assert not np.allclose(out, swapped)

    def test_tl_accumulate_pk1_initial_stress_part_equals_geometric_tangent(self):
        """A_ijkl = delta_ik S_jl assembles exactly K_geo = G^T diag(S, S, S) G vol0 (get_G layout)."""
        rng = np.random.default_rng(7)
        dN = rng.standard_normal((NVERTS, 3))
        S = _ref_S_pk2()
        vol0 = 1.3
        A = np.einsum("ik,jl->ijkl", np.eye(3), S)
        out = _ThrowawayPK1Integrator().run_pk1_tangent(A, dN, vol0)
        # get_G_from_grad: row 3c + j, column 3n + c holds dN_n/dX_j.
        G = np.zeros((9, NDOF))
        for n in range(NVERTS):
            for c in range(3):
                G[3 * c : 3 * c + 3, 3 * n + c] = dN[n]
        np.testing.assert_allclose(out, G.T @ _s_hat(S) @ G * vol0, rtol=1e-12, atol=1e-13)
