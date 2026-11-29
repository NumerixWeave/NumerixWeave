"""Oriented finite-strain TL route with per-element orientation (orthotropic elastic, HGO).

A single HEX8 element matches the SymPy oracle for oriented laws, the identity palette is a no-op,
and a shear-coupled rotation shows no 2x shear double count in the Voigt convention.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import taichi as ti

from tifem.Sim_managers.time_step import SimTimeStep

pytestmark = pytest.mark.slow

# Taichi is initialised per test by this directory's conftest.

# The symbolic oracle lives in the ticonstit test helpers (no installed package).
_ORACLE_DIR = Path(__file__).resolve().parents[5] / "libs" / "ticonstit" / "tests" / "_helpers"
if str(_ORACLE_DIR) not in sys.path:
    sys.path.insert(0, str(_ORACLE_DIR))


# ---------------------------------------------------------------------------
# Rotation helpers
# ---------------------------------------------------------------------------
def _R_z(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _R_shear_coupled() -> np.ndarray:
    """A general proper rotation that mixes all three axes — so a wrong Voigt
    (shear-column) convention shows up as a finite normal/shear coupling error.
    Composed Rz(0.6)·Ry(-0.4)·Rx(0.5) (extrinsic), validated proper below.
    """
    from aniso_sym_ref import R_from_euler_xyz, is_rotation

    R = R_from_euler_xyz(0.5, -0.4, 0.6)
    assert is_rotation(R)
    return R


# Standard HEX8 bi-unit-cube node ordering (matches Hexahedron8R.verts).
_X8 = np.array(
    [
        [-1.0, -1.0, -1.0],
        [1.0, -1.0, -1.0],
        [1.0, 1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
        [1.0, -1.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 1.0, 1.0],
    ],
    dtype=float,
)

# A non-trivial, non-symmetric uniform deformation gradient (homogeneous, so the
# single reduced GP sees the whole field; well away from F=I and from any HGO
# I4=1 kink).  det > 0.
_F_SAMPLE = np.array(
    [
        [1.08, 0.05, 0.02],
        [0.01, 0.97, 0.04],
        [0.03, 0.0, 1.05],
    ],
    dtype=float,
)


# ---------------------------------------------------------------------------
# Single-HEX8-element FE harness driving the real integrator
# ---------------------------------------------------------------------------
class _ElementHarness:
    """Builds one HEX8 element + a minimal ``@ti.data_oriented`` Sim stub and
    runs the real ``MechanicalIntegrator`` TL kernels, exposing the assembled
    residual (``Sim.Force``) and element tangent (``Sim.Ktangent``).

    Also exposes the per-GP ``(B, BNL, G, vol0)`` so an independent numpy
    reference can assemble against the EXACT same kinematic operators.
    """

    def __init__(self, constit, *, oriented, R_palette, orient_id_val, F=None):
        from tifem.Elements import Element
        from tifem.FE_integrators.FE_integrator_Disp_Elastic import (
            MechanicalIntegrator,
        )
        from tifem.Ref_elements import Hexahedron8R

        self.ref = Hexahedron8R(reducedI=True, ti_type=ti.f64)
        self.element = Element(self.ref)
        self.nGP = self.ref.nGP
        self.nverts = 8
        self.dim = 3
        self.ndof = self.nverts * self.dim
        self.X = _X8.copy()
        F = _F_SAMPLE if F is None else np.asarray(F, dtype=float)
        # Homogeneous displacement field u = (F - I) X.
        self.U = ((F - np.eye(3)) @ self.X.T).T

        sim = _SimStub(self.element, self.ref, self.X, self.U, R_palette, orient_id_val)
        self.sim = sim

        integ = MechanicalIntegrator(sim)
        integ._formulation = "total_lagrangian"
        integ._geometric_stiffness = True
        integ._oriented_eval_pk2 = bool(oriented)
        sim.Constit = constit
        self.integ = integ

    def assemble(self):
        """Run the integrator residual + tangent kernels; return (Fint, K)."""
        self.sim.Force.fill(0.0)
        self.integ.Calc_Inner_Force()
        Fint = self.sim.Force.to_numpy()  # (nverts, 3)

        # get_E_tangent writes into Sim.Ktangent (mirror=True production path).
        self.integ.Calc_Element_Stiffness()
        K = self.sim.Ktangent.to_numpy()[0]  # (ndof, ndof)
        return Fint, K

    def kinematics(self):
        """Return per-GP (B, BNL, G, F, vol0) as numpy (one entry per GP)."""
        return self.sim.read_kinematics()


@ti.data_oriented
class _SimStub(SimTimeStep):
    def __init__(self, element, ref, X, U, R_palette, orient_id_val):
        nverts = 8
        dim = 3
        ndof = nverts * dim
        self.element = element
        self.dim = dim
        self.default_fp = ti.f64
        self.NELM = 1
        self.nverts = nverts
        self.Nnodes = nverts
        self.dt = 1.0

        self.ICON = ti.field(ti.i32, shape=(1, nverts))
        self.Xpos = ti.Vector.field(3, ti.f64, shape=(nverts,))
        self.Udisp = ti.Vector.field(3, ti.f64, shape=(nverts,))
        self.Vol0 = ti.field(ti.f64, shape=(1, ref.nGP))
        self.Force = ti.Vector.field(3, ti.f64, shape=(nverts,))
        self.Ktangent = ti.field(ti.f64, shape=(1, ndof, ndof))
        self.GlobalDiag = ti.Vector.field(3, ti.f64, shape=(nverts,))
        self.Stress = ti.Vector.field(6, ti.f64, shape=(1, ref.nGP))
        self.Strain = ti.Vector.field(6, ti.f64, shape=(1, ref.nGP))
        self.debug = type("dbg", (), {"assemble_full_K": False})()

        # Orientation palette + per-element orient_id.
        n_orient = len(R_palette)
        mat33 = ti.types.matrix(3, 3, ti.f64)
        self.R_palette = ti.field(mat33, shape=(n_orient,))
        for i in range(n_orient):
            self.R_palette[i] = ti.Matrix(np.asarray(R_palette[i]).tolist())
        self.orient_id = ti.field(ti.i32, shape=(1,))
        self.orient_id[0] = int(orient_id_val)

        for v in range(nverts):
            self.ICON[0, v] = v
            self.Xpos[v] = ti.Vector(X[v].tolist())
            self.Udisp[v] = ti.Vector(U[v].tolist())
        self.Vol0.fill(1.0)

        self._ndof = ndof
        self._nGP = ref.nGP

    @ti.func
    def get_el_pos(self, e):
        P = self.element.N3vec(0.0)
        for v in ti.static(range(8)):
            for c in ti.static(range(3)):
                P[v, c] = self.Xpos[self.ICON[e, v]][c]
        return P

    @ti.func
    def getU(self, e):
        Um = self.element.N3vec(0.0)
        for v in ti.static(range(8)):
            for c in ti.static(range(3)):
                Um[v, c] = self.Udisp[self.ICON[e, v]][c]
        return Um

    def read_kinematics(self):
        """Pull per-GP B [6,ndof], BNL [6,ndof], G [9,ndof], F [3,3], vol0."""
        nGP = self._nGP
        ndof = self._ndof
        B = ti.field(ti.f64, shape=(nGP, 6, ndof))
        BNL = ti.field(ti.f64, shape=(nGP, 6, ndof))
        G = ti.field(ti.f64, shape=(nGP, 9, ndof))
        Fout = ti.field(ti.f64, shape=(nGP, 3, 3))
        vol0 = ti.field(ti.f64, shape=(nGP,))

        @ti.kernel
        def _fill():
            Nodes = self.get_el_pos(0)
            dU = self.getU(0)
            for GPi in range(nGP):
                b = self.element.get_B(GPi, Nodes)
                bnl = self.element.get_BNL(GPi, Nodes, dU)
                g = self.element.get_G(GPi, Nodes)
                _Jd, _dN, F, _dF = self.element.get_DefGrad(GPi, Nodes, dU)
                for r in ti.static(range(6)):
                    for cc in range(ndof):
                        B[GPi, r, cc] = b[r, cc]
                        BNL[GPi, r, cc] = bnl[r, cc]
                for r in ti.static(range(9)):
                    for cc in range(ndof):
                        G[GPi, r, cc] = g[r, cc]
                for a in ti.static(range(3)):
                    for c2 in ti.static(range(3)):
                        Fout[GPi, a, c2] = F[a, c2]
                vol0[GPi] = self.Vol0[0, GPi] * self.element.GPs[GPi][3]

        _fill()
        out = []
        for gp in range(nGP):
            out.append(
                {
                    "B": B.to_numpy()[gp],
                    "BNL": BNL.to_numpy()[gp],
                    "G": G.to_numpy()[gp],
                    "F": Fout.to_numpy()[gp],
                    "vol0": float(vol0.to_numpy()[gp]),
                }
            )
        return out


# ---------------------------------------------------------------------------
# Independent numpy reference assembly (oracle in the loop)
# ---------------------------------------------------------------------------
_VOIGT_M = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])  # Voigt double-contraction metric


def _voigt_from_sym(S):
    return np.array([S[0, 0], S[1, 1], S[2, 2], S[0, 1], S[0, 2], S[1, 2]], dtype=float)


def _pattern2_from_C4(C4):
    """3×3×3×3 ∂S/∂E -> Pattern-2 6×6 (shear columns ×2)."""
    idx = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    C6 = np.zeros((6, 6), dtype=float)
    for a, (i, j) in enumerate(idx):
        for b, (k, ll) in enumerate(idx):
            C6[a, b] = C4[i, j, k, ll] * (2.0 if k != ll else 1.0)
    return C6


def _reference_assemble(kin, oracle_eval):
    """Assemble (Fint, K) from per-GP kinematics using ``oracle_eval(F) ->
    (S_global 3×3, C6_global_pattern2 6×6)`` — the GLOBAL-frame oracle response.

    Mirrors TLAssemblerMixin exactly: f = Σ (B+BNL)ᵀ (M S_v) vol0 ;
    K = Σ (B+BNL)ᵀ (M C6)(B+BNL) vol0 + Gᵀ Ŝ G vol0 (geometric).
    """
    ndof = kin[0]["B"].shape[1]
    Fint = np.zeros(ndof)
    K = np.zeros((ndof, ndof))
    for gp in kin:
        B = gp["B"]
        BNL = gp["BNL"]
        G = gp["G"]
        vol0 = gp["vol0"]
        BB = B + BNL
        S, C6 = oracle_eval(gp["F"])
        S_v = _voigt_from_sym(S)
        Fint += BB.T @ (_VOIGT_M @ S_v) * vol0
        K += BB.T @ (_VOIGT_M @ C6) @ BB * vol0
        # Geometric (initial-stress) term: Gᵀ Ŝ G, Ŝ = diag(S,S,S), no metric.
        S_hat = np.zeros((9, 9))
        for blk in range(3):
            S_hat[3 * blk : 3 * blk + 3, 3 * blk : 3 * blk + 3] = S
        K += G.T @ S_hat @ G * vol0
    return Fint, K


def _fint_flat_to_nodal(Fint_flat, nverts=8, dim=3):
    return Fint_flat.reshape(nverts, dim)


# ---------------------------------------------------------------------------
# Material builders (MATERIAL-FRAME laws — orientation lives only in R_palette)
# ---------------------------------------------------------------------------
_C_ORTHO = [
    [200.0, 120.0, 110.0, 0.0, 0.0, 0.0],
    [120.0, 220.0, 115.0, 0.0, 0.0, 0.0],
    [110.0, 115.0, 240.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 70.0, 0.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 85.0, 0.0],
    [0.0, 0.0, 0.0, 0.0, 0.0, 95.0],
]


def _make_ortho_law():
    from ticonstit.Stress_models.ElasticAnisotropic import ElasticAnisotropic

    return ElasticAnisotropic({"C_voigt": _C_ORTHO, "R": np.eye(3).tolist()})


def _make_hgo_law():
    from ticonstit.HyperElastic import HyperElasticHGO

    return HyperElasticHGO(
        mu=80.0,
        kappa=200.0,
        fibers=[{"a0": [1.0, 0.0, 0.0], "k1": 120.0, "k2": 8.0}],
        stress_measure="pk2",
    )


def _make_neohookean_law():
    from ticonstit.HyperElastic import HyperElasticNeoHookean

    return HyperElasticNeoHookean(mu=80.0, kappa=200.0, stress_measure="pk2")


class TestOrientedElasticTLRoute:
    """Direct finite-strain TL route with per-element orientation (elastic + HGO)."""

    # ------------------------------------------------------------------
    # Oriented orthotropic-elastic single element vs oracle
    # ------------------------------------------------------------------
    def test_oriented_orthotropic_elastic_single_element_vs_oracle(self):
        """Single oriented orthotropic-elastic element FE assembly (stress + tangent) matches the oracle (SymOrientedMaterial aniso_elastic) at sampled (F,R) to the f64 reference tolerance."""
        from aniso_sym_ref import SymOrientedMaterial

        R = _R_z(0.6)
        harness = _ElementHarness(
            _make_ortho_law(),
            oriented=True,
            R_palette=[np.eye(3), R],
            orient_id_val=1,
        )
        Fint, K = harness.assemble()
        kin = harness.kinematics()

        # Oracle: oriented orthotropic-elastic.  Its eval_pk2 returns the GLOBAL
        # response (S, C4 = ∂S/∂E global) for a given Green-Lagrange strain E.
        orc = SymOrientedMaterial("aniso_elastic", {"C_voigt": _C_ORTHO}, R=R)

        def oracle_eval(F):
            E = 0.5 * (F.T @ F - np.eye(3))
            S, C4 = orc.eval_pk2(E)
            return S, _pattern2_from_C4(C4)

        Fint_ref, K_ref = _reference_assemble(kin, oracle_eval)
        Fint_ref = _fint_flat_to_nodal(Fint_ref)

        np.testing.assert_allclose(Fint, Fint_ref, rtol=1e-10, atol=1e-9)
        np.testing.assert_allclose(K, K_ref, rtol=1e-10, atol=1e-8)

    # ------------------------------------------------------------------
    # Oriented HGO fibre single element vs oracle
    # ------------------------------------------------------------------
    def test_oriented_hgo_fibre_single_element_vs_oracle(self):
        """Single oriented HGO fibre element matches the oracle (tension-only HGO) at sampled (F,R) — stress, tangent, and the tension-only fibre activation."""
        from aniso_sym_ref import SymOrientedMaterial

        R = _R_z(0.5)
        # Fibre along X in the material frame; production tension-only bracket.
        harness = _ElementHarness(
            _make_hgo_law(),
            oriented=True,
            R_palette=[np.eye(3), R],
            orient_id_val=1,
        )
        Fint, K = harness.assemble()
        kin = harness.kinematics()

        # Oracle: tension-only HGO, single fibre a0=[1,0,0] (material frame),
        # oriented by R.  The oracle exposes only PK1; convert P->S and ∂P/∂F ->
        # ∂S/∂E for the PK2 boundary the integrator uses.
        orc = SymOrientedMaterial(
            "hgo",
            {"mu": 80.0, "kappa": 200.0, "a0": [1.0, 0.0, 0.0], "k1": 120.0, "k2": 8.0},
            R=R,
            tension_only=True,
        )

        def oracle_eval(F):
            S, C4 = _pk2_from_pk1_oracle(orc, F)
            return S, _pattern2_from_C4(C4)

        Fint_ref, K_ref = _reference_assemble(kin, oracle_eval)
        Fint_ref = _fint_flat_to_nodal(Fint_ref)

        np.testing.assert_allclose(Fint, Fint_ref, rtol=1e-10, atol=1e-9)
        np.testing.assert_allclose(K, K_ref, rtol=1e-10, atol=1e-8)

    # ------------------------------------------------------------------
    # Isotropic (Neo-Hookean) no-op through the oriented route
    # ------------------------------------------------------------------
    def test_isotropic_no_op_through_oriented_route(self):
        """Isotropic (Neo-Hookean) material is bit-for-bit unaffected by the oriented route when no orientation is configured (orient_id==0, R=I): the identity palette reproduces the unrotated response to f64 round-off."""
        # Route ON, identity palette (no orientation configured).
        h_on = _ElementHarness(
            _make_neohookean_law(),
            oriented=True,
            R_palette=[np.eye(3)],
            orient_id_val=0,
        )
        Fint_on, K_on = h_on.assemble()

        # Route OFF would use the SVK constant-C path which needs a
        # StressModel.elastic — Neo-Hookean has none.  Instead compare the
        # oriented route (R=I) to an independent numpy reference using the
        # UNoriented (material-frame) Neo-Hookean response: a true no-op means
        # the assembled result equals the unrotated response exactly.
        from aniso_sym_ref import SymOrientedMaterial

        kin = h_on.kinematics()
        orc = SymOrientedMaterial("neo_hookean", {"mu": 80.0, "kappa": 200.0})

        def oracle_eval(F):
            S, C4 = _pk2_from_pk1_oracle(orc, F)
            return S, _pattern2_from_C4(C4)

        Fint_ref, K_ref = _reference_assemble(kin, oracle_eval)
        Fint_ref = _fint_flat_to_nodal(Fint_ref)

        # Byte-level: the R=I rotate-in/out must not perturb the response beyond
        # f64 round-off of identity matmuls (machine epsilon).
        np.testing.assert_allclose(Fint_on, Fint_ref, rtol=1e-10, atol=1e-9)
        np.testing.assert_allclose(K_on, K_ref, rtol=1e-10, atol=1e-8)

    def test_identity_palette_matches_unoriented_constit_exactly(self):
        """The oriented route with the identity palette (R=I, the single rotation source contributing nothing) yields the SAME (Fint, K) as directly calling the material-frame ``eval_pk2`` with NO rotation — i.e. the rotate-in/out collapses to a true no-op (single rotation source, no spurious rotation)."""
        law = _make_ortho_law()
        h = _ElementHarness(law, oriented=True, R_palette=[np.eye(3)], orient_id_val=0)
        Fint, K = h.assemble()
        kin = h.kinematics()

        # Reference: the material-frame law evaluated WITHOUT any rotation.
        ortho_np = np.array(_C_ORTHO, dtype=float)
        C4_mat = _voigt6_to_tensor4_pattern1(ortho_np)

        def oracle_eval(F):
            E = 0.5 * (F.T @ F - np.eye(3))
            S = np.einsum("ijkl,kl->ij", C4_mat, E)
            return S, _pattern2_from_C4(C4_mat)

        Fint_ref, K_ref = _reference_assemble(kin, oracle_eval)
        Fint_ref = _fint_flat_to_nodal(Fint_ref)
        np.testing.assert_allclose(Fint, Fint_ref, rtol=1e-12, atol=1e-10)
        np.testing.assert_allclose(K, K_ref, rtol=1e-12, atol=1e-9)

    # ------------------------------------------------------------------
    # Shear-coupled R — Voigt convention correct (no 2× double-count)
    # ------------------------------------------------------------------
    def test_shear_coupled_r_voigt_convention_no_double_count(self):
        """With a shear-coupled R (mixes normal/shear), the oriented FE assembly matches the oracle — proving the Pattern-2 tangent is reconciled to the TLAssemblerMixin's internal Voigt metric WITHOUT a 2× shear double-count."""
        from aniso_sym_ref import SymOrientedMaterial

        R = _R_shear_coupled()
        harness = _ElementHarness(
            _make_ortho_law(),
            oriented=True,
            R_palette=[np.eye(3), R],
            orient_id_val=1,
        )
        Fint, K = harness.assemble()
        kin = harness.kinematics()

        orc = SymOrientedMaterial("aniso_elastic", {"C_voigt": _C_ORTHO}, R=R)

        def oracle_eval(F):
            E = 0.5 * (F.T @ F - np.eye(3))
            S, C4 = orc.eval_pk2(E)
            return S, _pattern2_from_C4(C4)

        Fint_ref, K_ref = _reference_assemble(kin, oracle_eval)
        Fint_ref = _fint_flat_to_nodal(Fint_ref)

        np.testing.assert_allclose(Fint, Fint_ref, rtol=1e-10, atol=1e-9)
        np.testing.assert_allclose(K, K_ref, rtol=1e-10, atol=1e-8)

    def test_shear_coupled_r_hgo_voigt_convention(self):
        """The Voigt/shear reconciliation also holds for the HGO law under a shear-coupled R — the tension-only fibre tangent (an A⊗A rank-1 term) rotates correctly with no 2× shear artifact."""
        from aniso_sym_ref import SymOrientedMaterial

        R = _R_shear_coupled()
        harness = _ElementHarness(
            _make_hgo_law(),
            oriented=True,
            R_palette=[np.eye(3), R],
            orient_id_val=1,
        )
        Fint, K = harness.assemble()
        kin = harness.kinematics()

        orc = SymOrientedMaterial(
            "hgo",
            {"mu": 80.0, "kappa": 200.0, "a0": [1.0, 0.0, 0.0], "k1": 120.0, "k2": 8.0},
            R=R,
            tension_only=True,
        )

        def oracle_eval(F):
            S, C4 = _pk2_from_pk1_oracle(orc, F)
            return S, _pattern2_from_C4(C4)

        Fint_ref, K_ref = _reference_assemble(kin, oracle_eval)
        Fint_ref = _fint_flat_to_nodal(Fint_ref)

        np.testing.assert_allclose(Fint, Fint_ref, rtol=1e-10, atol=1e-9)
        np.testing.assert_allclose(K, K_ref, rtol=1e-10, atol=1e-8)


# ---------------------------------------------------------------------------
# Oracle helpers (PK1 -> PK2 conversion + Pattern-1 lift)
# ---------------------------------------------------------------------------
def _voigt6_to_tensor4_pattern1(C6):
    """Pattern-1 (tensorial, no shear scaling) 6×6 -> minor-symmetric 3×3×3×3."""
    idx = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    T = np.zeros((3, 3, 3, 3), dtype=float)
    for a, (i, j) in enumerate(idx):
        for b, (k, ll) in enumerate(idx):
            v = C6[a, b]
            for p, q in ((i, j), (j, i)):
                for r, s in ((k, ll), (ll, k)):
                    T[p, q, r, s] = v
    return T


def _pk2_from_pk1_oracle(orc, F):
    """Convert the oracle's PK1 response ``(P, A4 = ∂P_ij/∂F_kl)`` at ``F`` into
    the PK2 measure ``(S, C4 = ∂S/∂E)`` the integrator's eval_pk2 boundary uses.

    EXACT (no finite differencing).  With ``P = F S``,
    ``∂P_ij/∂F_kl = δ_ik S_jl + F_im ∂S_mj/∂F_kl`` and
    ``∂S_mj/∂F_kl = ∂S_mj/∂E_pq · ∂E_pq/∂F_kl`` with
    ``∂E_pq/∂F_kl = ½(δ_lp F_kq + δ_lq F_kp)``.  Substituting and using the
    minor symmetry of ``∂S/∂E`` in ``(pq)`` gives the clean two-leg push-forward

        G_ijkl ≡ A4_ijkl − δ_ik S_jl = Σ_{m,q} F_im (∂S/∂E)_{mjlq} F_kq

    i.e. ``G = F · (∂S/∂E) · Fᵀ`` on the first/third legs (``i↔m``, ``k↔q``),
    so ``(∂S/∂E)_{mjlq} = Σ_{i,k} F⁻¹_mi G_ijkl F⁻¹_qk`` — an exact algebraic
    inversion of the oracle's analytic tangent (verified against a tight central
    difference at ~5e-7, the FD noise floor).  Minor-symmetrised before return.
    """
    F = np.asarray(F, dtype=float)
    P, A4 = orc.eval_pk1(F)
    Finv = np.linalg.inv(F)
    S = Finv @ P
    eye3 = np.eye(3)
    # G_ijkl = A4_ijkl - δ_ik S_jl  (strip the geometric/initial-stress leg).
    G = A4 - np.einsum("ik,jl->ijkl", eye3, S)
    # (∂S/∂E)_{mjlq} = F⁻¹_mi G_ijkl F⁻¹_qk
    D = np.einsum("mi,ijkl,qk->mjlq", Finv, G, Finv)
    # Minor-symmetrise to a clean ∂S_ij/∂E_kl (layout ijkl).
    C4 = 0.25 * (D + D.transpose(1, 0, 2, 3) + D.transpose(0, 1, 3, 2) + D.transpose(1, 0, 3, 2))
    return S, C4
