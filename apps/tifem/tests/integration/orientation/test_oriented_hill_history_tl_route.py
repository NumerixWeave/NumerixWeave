"""Oriented finite-strain Hill plasticity with material-frame GP history on the TL route.

A single element under a multi-step load matches the ``HillReferenceHencky`` oracle (stress,
tangent, ``be_t``/``ep_t``), isotropic coefficients reduce to J2, and the history fields are
allocated, initialised to b-bar = I and archived only on the finite-strain-plastic route.
The PK2 (symmetric) tangent is checked against the symmetrised PK2 pull-back of the oracle;
the PK1 (``tl_tangent='exact'``) tangent against grad(N)^T (dP/dF) grad(N) and against a
central difference of the assembled internal force.
"""

from __future__ import annotations

import platform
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

_IS_ARM64 = platform.machine().lower() in ("arm64", "aarch64")


# ---------------------------------------------------------------------------
# Rotation helpers
# ---------------------------------------------------------------------------
def _R_z(theta: float) -> np.ndarray:
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)


def _R_shear_coupled() -> np.ndarray:
    """A general proper rotation mixing all three axes — so a wrong Voigt
    (shear-column) convention or a double-applied R shows up as a finite
    normal/shear coupling error."""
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

# A MULTI-STEP homogeneous deformation history (each F is uniform, so the single
# reduced GP sees the whole field).  Built to drive the material WELL into the
# plastic regime (large off-diagonal shear + axial stretch), while keeping the
# principal stretches comfortably separated (away from the sym_eig degeneracy
# band).  det(F) > 0 at every step.  Step 0 = elastic (small), later steps plastic.
_F_STEPS = [
    np.array([[1.010, 0.004, 0.0], [0.002, 0.996, 0.003], [0.0, 0.001, 1.005]], dtype=float),
    np.array(
        [[1.045, 0.030, 0.010], [0.012, 0.975, 0.020], [0.015, 0.004, 1.030]],
        dtype=float,
    ),
    np.array(
        [[1.090, 0.060, 0.025], [0.022, 0.955, 0.038], [0.030, 0.010, 1.060]],
        dtype=float,
    ),
    np.array(
        [[1.140, 0.095, 0.040], [0.035, 0.930, 0.058], [0.048, 0.018, 1.095]],
        dtype=float,
    ),
]


# ---------------------------------------------------------------------------
# Single-HEX8-element FE harness driving the real integrator (history seam)
# ---------------------------------------------------------------------------
class _HistElementHarness:
    """Builds one HEX8 element + a minimal ``@ti.data_oriented`` Sim stub with the
    GP history fields (be_t / be_t0 / ep_t / ep_t0) and a getU0, then runs
    the real ``MechanicalIntegrator`` oriented finite-strain HISTORY route across
    a multi-step deformation history.

    Per step:  set U_t (previous) and U (current) from (F_t, F), zero Force, run
    ``Calc_Inner_Force`` (commits be_t / ep_t), run ``Calc_Element_Stiffness``
    (pure tangent — reads be_t0/ep_t0, no history write), then ARCHIVE
    be_t -> be_t0 / ep_t -> ep_t0 (the step-acceptance cadence), advancing F_t.

    Exposes the per-GP (B, BNL, G, F, F_t, vol0) so an independent numpy
    reference can assemble against the EXACT same kinematic operators.
    """

    def __init__(self, constit, *, R_palette, orient_id_val, tl_tangent_symmetric=True):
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

        sim = _HistSimStub(self.element, self.ref, self.X, R_palette, orient_id_val)
        self.sim = sim
        sim.Constit = constit

        integ = MechanicalIntegrator(sim)
        integ._formulation = "total_lagrangian"
        integ._geometric_stiffness = True
        integ._oriented_eval_pk1_hist = True
        # Pre-JIT tangent variant (physics.mechanics.tl_tangent): False = PK1 path.
        integ._tl_tangent_symmetric = tl_tangent_symmetric
        self.integ = integ

    def _set_disp(self, F, F_t):
        U = ((F - np.eye(3)) @ self.X.T).T
        U_t = ((F_t - np.eye(3)) @ self.X.T).T
        for v in range(self.nverts):
            self.sim.Udisp[v] = ti.Vector(U[v].tolist())
            self.sim.Udisp0[v] = ti.Vector(U_t[v].tolist())

    def step(self, F, F_t, fd_h=None):
        """Run one accepted step at (F, F_t); return (Fint nodal, K, be_t, ep_t).

        With ``fd_h`` the central difference of the internal force (step ``fd_h`` per nodal dof)
        is formed before the archive and returned as a fifth item.
        """
        self._set_disp(F, F_t)
        self.sim.Force.fill(0.0)
        self.integ.Calc_Inner_Force()
        Fint = self.sim.Force.to_numpy()  # (nverts, 3)
        self.integ.Calc_Element_Stiffness()
        K = self.sim.Ktangent.to_numpy()[0]  # (ndof, ndof)
        K_fd = None
        if fd_h is not None:
            K_fd = self._fd_tangent(F, F_t, fd_h)
        be_t = self.sim.be_t.to_numpy()[0].copy()  # (nGP, 6)
        ep_t = self.sim.ep_t.to_numpy()[0].copy()  # (nGP,)
        # Archive at step acceptance (the get_old_state_pairs cadence).
        self.sim.be_t0.from_numpy(self.sim.be_t.to_numpy())
        self.sim.ep_t0.from_numpy(self.sim.ep_t.to_numpy())
        if fd_h is not None:
            return Fint, K, be_t, ep_t, K_fd
        return Fint, K, be_t, ep_t

    def _fint_at(self, U):
        """Internal force (flat, ndof) at nodal displacement ``U`` (nverts, 3); stages from be_t0 / ep_t0."""
        self.sim.Udisp.from_numpy(np.ascontiguousarray(U))
        self.sim.Force.fill(0.0)
        self.integ.Calc_Inner_Force()
        return self.sim.Force.to_numpy().reshape(-1).copy()

    def _fd_tangent(self, F, F_t, h):
        """Central difference dFint/dU at (F, F_t), then the unperturbed history is re-committed.

        Every residual pass starts from the archived ``be_t0`` / ``ep_t0``, so the perturbed
        passes do not accumulate history; the closing pass restores ``be_t`` / ``ep_t`` and
        ``Force`` at the base state before ``step`` archives them.
        """
        U = ((F - np.eye(3)) @ self.X.T).T
        K_fd = np.zeros((self.ndof, self.ndof))
        for col in range(self.ndof):
            dU = np.zeros(self.ndof)
            dU[col] = h
            dU = dU.reshape(self.nverts, self.dim)
            K_fd[:, col] = (self._fint_at(U + dU) - self._fint_at(U - dU)) / (2.0 * h)
        self._set_disp(F, F_t)
        self._fint_at(U)
        return K_fd

    def kinematics(self, F, F_t):
        """Return per-GP (B, BNL, G, F, F_t, vol0) at the given (F, F_t)."""
        self._set_disp(F, F_t)
        return self.sim.read_kinematics()


@ti.data_oriented
class _HistSimStub(SimTimeStep):
    def __init__(self, element, ref, X, R_palette, orient_id_val):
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
        self.Udisp0 = ti.Vector.field(3, ti.f64, shape=(nverts,))
        self.Vol0 = ti.field(ti.f64, shape=(1, ref.nGP))
        self.Force = ti.Vector.field(3, ti.f64, shape=(nverts,))
        self.Ktangent = ti.field(ti.f64, shape=(1, ndof, ndof))
        self.GlobalDiag = ti.Vector.field(3, ti.f64, shape=(nverts,))
        self.Stress = ti.Vector.field(6, ti.f64, shape=(1, ref.nGP))
        self.Strain = ti.Vector.field(6, ti.f64, shape=(1, ref.nGP))
        # GP history (material frame): be_t (sym-6, b-bar=I init) + ep_t,
        # plus the old-state archives.  Mirrors the allocator-owned field set.
        self.be_t = ti.Vector.field(6, ti.f64, shape=(1, ref.nGP))
        self.be_t0 = ti.Vector.field(6, ti.f64, shape=(1, ref.nGP))
        self.ep_t = ti.field(ti.f64, shape=(1, ref.nGP))
        self.ep_t0 = ti.field(ti.f64, shape=(1, ref.nGP))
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
            self.Udisp[v] = ti.Vector([0.0, 0.0, 0.0])
            self.Udisp0[v] = ti.Vector([0.0, 0.0, 0.0])
        self.Vol0.fill(1.0)
        # be_t / be_t0 init to b-bar = I (Voigt [1,1,1,0,0,0]); ep init 0.
        self._init_bbar()

        self._ndof = ndof
        self._nGP = ref.nGP

    @ti.kernel
    def _init_bbar(self):
        for e, g in ti.ndrange(self.NELM, self.element.nGP):
            self.be_t[e, g] = ti.Vector([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
            self.be_t0[e, g] = ti.Vector([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
            self.ep_t[e, g] = 0.0
            self.ep_t0[e, g] = 0.0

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

    @ti.func
    def getU0(self, e):
        Um = self.element.N3vec(0.0)
        for v in ti.static(range(8)):
            for c in ti.static(range(3)):
                Um[v, c] = self.Udisp0[self.ICON[e, v]][c]
        return Um

    def read_kinematics(self):
        """Pull per-GP B [6,ndof], BNL [6,ndof], G [9,ndof], F [3,3], F_t [3,3], vol0."""
        nGP = self._nGP
        ndof = self._ndof
        B = ti.field(ti.f64, shape=(nGP, 6, ndof))
        BNL = ti.field(ti.f64, shape=(nGP, 6, ndof))
        G = ti.field(ti.f64, shape=(nGP, 9, ndof))
        Fout = ti.field(ti.f64, shape=(nGP, 3, 3))
        Ftout = ti.field(ti.f64, shape=(nGP, 3, 3))
        vol0 = ti.field(ti.f64, shape=(nGP,))

        @ti.kernel
        def _fill():
            Nodes = self.get_el_pos(0)
            dU = self.getU(0)
            dU0 = self.getU0(0)
            for GPi in range(nGP):
                b = self.element.get_B(GPi, Nodes)
                bnl = self.element.get_BNL(GPi, Nodes, dU)
                g = self.element.get_G(GPi, Nodes)
                _Jd, _dN, F, _dF = self.element.get_DefGrad(GPi, Nodes, dU)
                _Jt, _dNt, F_t, _dFt = self.element.get_DefGrad(GPi, Nodes, dU0)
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
                        Ftout[GPi, a, c2] = F_t[a, c2]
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
                    "F_t": Ftout.to_numpy()[gp],
                    "vol0": float(vol0.to_numpy()[gp]),
                }
            )
        return out


# ---------------------------------------------------------------------------
# Independent numpy reference assembly (oracle in the loop)
# ---------------------------------------------------------------------------
_VOIGT_M = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])  # Voigt double-contraction metric
_SYM = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def _voigt_from_sym(S):
    return np.array([S[0, 0], S[1, 1], S[2, 2], S[0, 1], S[0, 2], S[1, 2]], dtype=float)


def _be_to_voigt(be):
    return _voigt_from_sym(np.asarray(be, dtype=float))


def _pattern2_from_C4(C4):
    """3×3×3×3 ∂S/∂E -> Pattern-2 6×6 (shear columns ×2)."""
    C6 = np.zeros((6, 6), dtype=float)
    for a, (i, j) in enumerate(_SYM):
        for b, (k, ll) in enumerate(_SYM):
            C6[a, b] = C4[i, j, k, ll] * (2.0 if k != ll else 1.0)
    return C6


def _pk2_from_pk1(P, A4, F):
    """Convert oracle PK1 ``(P, A4 = ∂P_ij/∂F_kl)`` at ``F`` into PK2
    ``(S, C4 = ∂S/∂E)`` — the measure the integrator's eval_pk2 boundary uses.

    EXACT (no finite differencing).  With ``P = F S`` and the chain rule
    (identical algebra to the stateless route's ``_pk2_from_pk1_oracle`` helper):

        G_ijkl ≡ A4_ijkl − δ_ik S_jl = Σ_{m,q} F_im (∂S/∂E)_{mjlq} F_kq
        (∂S/∂E)_{mjlq} = Σ_{i,k} F⁻¹_mi G_ijkl F⁻¹_qk        (minor-symmetrised)
    """
    F = np.asarray(F, dtype=float)
    Finv = np.linalg.inv(F)
    S = Finv @ P
    eye3 = np.eye(3)
    G = A4 - np.einsum("ik,jl->ijkl", eye3, S)
    D = np.einsum("mi,ijkl,qk->mjlq", Finv, G, Finv)
    C4 = 0.25 * (D + D.transpose(1, 0, 2, 3) + D.transpose(0, 1, 3, 2) + D.transpose(1, 0, 3, 2))
    return S, C4


def _reference_assemble(kin, oracle_eval):
    """Assemble (Fint, K) from per-GP kinematics using ``oracle_eval(gp_idx, gp)
    -> (S_global 3×3, C6_global_pattern2 6×6)``.

    Mirrors TLAssemblerMixin exactly: f = Σ (B+BNL)ᵀ (M S_v) vol0 ;
    K = Σ (B+BNL)ᵀ (M C6)(B+BNL) vol0 + Gᵀ Ŝ G vol0 (geometric).  The GP index is
    passed explicitly (NOT looked up via ``list.index``, which would compare dicts
    of numpy arrays and raise on ambiguous truth value).
    """
    ndof = kin[0]["B"].shape[1]
    Fint = np.zeros(ndof)
    K = np.zeros((ndof, ndof))
    for gp_idx, gp in enumerate(kin):
        B = gp["B"]
        BNL = gp["BNL"]
        G = gp["G"]
        vol0 = gp["vol0"]
        BB = B + BNL
        S, C6 = oracle_eval(gp_idx, gp)
        S_v = _voigt_from_sym(S)
        Fint += BB.T @ (_VOIGT_M @ S_v) * vol0
        K += BB.T @ (_VOIGT_M @ C6) @ BB * vol0
        S_hat = np.zeros((9, 9))
        for blk in range(3):
            S_hat[3 * blk : 3 * blk + 3, 3 * blk : 3 * blk + 3] = S
        K += G.T @ S_hat @ G * vol0
    return Fint, K


def _fint_flat_to_nodal(Fint_flat, nverts=8, dim=3):
    return Fint_flat.reshape(nverts, dim)


def _dN_dX_from_G(G):
    """Reference gradients (nverts, 3) read back from ``get_G`` (row 3c + j, column 3n + c = dN_n/dX_j)."""
    return G[0:3, 0::3].T.copy()


def _reference_assemble_pk1(kin, pk1_states):
    """Assemble (Fint nodal, K) from the oracle's PK1 response, the exact TL linearisation.

    f[3a + i] = sum_gp sum_j P_ij dN_a/dX_j vol0 and
    K[3a + i, 3b + k] = sum_gp sum_{j,l} dN_a/dX_j (dP_ij/dF_kl) dN_b/dX_l vol0, with
    ``pk1_states[gp] = (P, A4)`` in the global frame. No PK2 conversion and no symmetrisation.
    """
    ndof = kin[0]["G"].shape[1]
    Fint = np.zeros(ndof)
    K = np.zeros((ndof, ndof))
    for gp, (P, A4) in zip(kin, pk1_states, strict=True):
        dN = _dN_dX_from_G(gp["G"])
        Fint += (dN @ P.T).reshape(-1) * gp["vol0"]
        K += np.einsum("aj,ijkl,bl->aibk", dN, A4, dN).reshape(ndof, ndof) * gp["vol0"]
    return _fint_flat_to_nodal(Fint), K


# ---------------------------------------------------------------------------
# Material / oracle builders (MATERIAL-FRAME law; orientation in R_palette only)
# ---------------------------------------------------------------------------
# Genuinely anisotropic Hill coefficients (NOT the J2 limit) — the decisive
# anisotropic check.  All positive (schema constraint).
_HILL_COEFFS = (0.55, 0.62, 0.48, 1.40, 1.65, 1.35)
_J2_COEFFS = (0.5, 0.5, 0.5, 1.5, 1.5, 1.5)
_K, _MU, _H, _TAUY0 = 120.0, 80.0, 25.0, 8.0


def _make_hill_law(coeffs):
    from ticonstit.LogStrainHill import LogStrainHill

    # R=None: MATERIAL frame.  Orientation is applied ONLY by the integrator
    # (single rotation source) — no R baked into the metric.  stress_measure irrelevant: the
    # integrator calls eval_pk2 explicitly.
    return LogStrainHill(
        K=_K, mu=_MU, H=_H, tauy0=_TAUY0, coeffs=coeffs, R=None, stress_measure="pk2"
    )


def _make_j2_law():
    from ticonstit.LogStrainJ2 import LogStrainJ2

    return LogStrainJ2(K=_K, mu=_MU, H=_H, tauy0=_TAUY0, stress_measure="pk2")


def _principal_stretch_gap(F):
    """Min relative gap between principal stretches of F (U = sqrt(FᵀF))."""
    C = F.T @ F
    w = np.sort(np.sqrt(np.clip(np.linalg.eigvalsh(C), 1e-30, None)))
    gaps = np.diff(w) / max(w[-1], 1e-30)
    return float(np.min(gaps))


def _staged_tol(F):
    """Staged (rtol, atol) for the assembled (Fint, K): tighten away from the
    ``ti.sym_eig`` eigenvector cliff, relax near coalescing principal stretches
    on arm64.

    The Hencky-substrate R4 tangent is eigenvector-heavy (``dlog_spd``), so its
    accuracy degrades smoothly as the principal stretches coalesce — the
    documented arm64 cliff (~5–6 % relative gap floor at near-degeneracy,
    tightening as the gap opens).  Off arm64 (Linux / CUDA) the path is tight
    everywhere.  The graduated schedule keeps the moderate-gap steps meaningful
    while not flagging the known platform floor as a regression.
    """
    gap = _principal_stretch_gap(F)
    if not _IS_ARM64:
        return 1e-9, 1e-7
    # Measured arm64 floors (HEX8, f64): tangent rel-error ~1.3-1.5 % at gap≈0.07,
    # growing toward ~5-6 % near coalescence.  Bands are
    # set comfortably above the measured floor so the known platform limitation is
    # not flagged as a regression, while staying tight enough to catch a real
    # transcription error (which would be O(1), not O(1 %)).
    if gap < 0.02:
        return 1.0e-1, 2e-2  # near-degenerate: the worst of the cliff
    if gap < 0.05:
        return 5e-2, 5e-3
    if gap < 0.12:
        return 3e-2, 3e-3
    return 1e-2, 1e-3  # well-separated stretches: tightest the arm64 cliff allows


def _fd_step_and_tol(F):
    """(h, rtol) for the central difference of the internal force against the PK1 tangent.

    The FD truncation is O(h^2) and the round-off ~1e-12 |P| / h (the local return stops at a
    1e-12 relative residual), both well under 1e-5 of max|K| at h = 1e-6; numpy on the oracle
    measures 1.2-2.7e-9. The PK2 tangent misses it by 1.6-3.4e-3, so 1e-5 separates the two. On
    arm64 the ``ti.sym_eig`` floor of the residual forbids a small h, so the band follows the
    staged tangent tolerance.
    """
    if not _IS_ARM64:
        return 1e-6, 1e-5
    return 1e-4, max(1e-5, _staged_tol(F)[0])


def _staged_be_tol(F):
    """Staged (rtol, atol) for the elastic b-bar ``be`` history comparison.

    ``be = spd_exp(lnbe)`` is reconstructed from the eigenvectors of ``be_s``, so
    it inherits the SAME ``ti.sym_eig`` arm64 eigenvector cliff as the tangent —
    an ABSOLUTE floor of a few ×1e-6 on the (small) shear components at the
    near-isotropic early steps, easing as the stretches separate.  Tight off
    arm64.
    """
    gap = _principal_stretch_gap(F)
    if not _IS_ARM64:
        return 1e-9, 1e-9
    # Measured arm64 be floors (HEX8, f64): a few ×1e-6 ABS on the small shear
    # components near-degenerate, and ~1e-5 REL even at well-separated stretches
    # (the reconstruction spd_exp(lnbe) is eigenvector-heavy throughout).  Tight
    # off arm64; relaxed-but-meaningful on arm64.
    if gap < 0.02:
        return 1e-3, 5e-6
    if gap < 0.10:
        return 1e-4, 5e-6
    return 5e-5, 1e-6


def _staged_ep_tol(F):
    """Staged (rtol, atol) for the accumulated plastic strain ``ep`` vs the oracle.

    Although ``ep`` is eigenvalue-derived, the converged plastic multiplier ``Δγ``
    is solved from the trial Kirchhoff stress ``τ_s = Cbar:lnbe_s``, and ``lnbe_s``
    (the trial Hencky strain) carries the ``ti.sym_eig`` arm64 eigenvector cliff
    on its off-diagonal (shear) entries — so the Hill metric contraction
    ``σ_eq = sqrt(τ:P:τ)`` that drives the yield/return inherits a small
    (~few ×1e-6 relative) arm64 floor near coalescing stretches.  Tight off arm64;
    relaxed but still meaningful (~1e-5 rel) on arm64.
    """
    gap = _principal_stretch_gap(F)
    if not _IS_ARM64:
        return 1e-9, 1e-10
    # Measured arm64 ep floors (HEX8, f64): ~2-3 ×1e-5 relative near-degenerate
    # (incl. the rotated-vs-unrotated trial-state difference), easing as the
    # stretches separate.  Still 3-4 orders tighter than a real return-map error.
    if gap < 0.10:
        return 5e-5, 5e-7
    return 5e-6, 5e-8


# ===========================================================================
class TestOrientedHillHistoryTLRoute:
    """Oriented finite-strain Hill plasticity route (history seam, baked-metric oracle)."""

    # ------------------------------------------------------------------
    # Oriented finite-strain Hill single element, MULTI-STEP, vs oracle
    # ------------------------------------------------------------------
    def test_oriented_finite_strain_hill_single_element_multi_step_vs_oracle(self):
        """A single oriented finite-strain Hill element under a MULTI-STEP load history matches the oracle (HillReferenceHencky) at sampled (F, R) through the FE assembly to the f64 reference tolerance (staged on arm64 near stretch-degeneracy)."""
        from aniso_sym_ref import HillReferenceHencky

        R = _R_z(0.6)
        harness = _HistElementHarness(
            _make_hill_law(_HILL_COEFFS),
            R_palette=[np.eye(3), R],
            orient_id_val=1,
        )
        # baked-metric oracle: R baked into the Hill metric, works in the GLOBAL frame.
        orc = HillReferenceHencky(_K, _MU, _H, _TAUY0, _HILL_COEFFS, R=R)

        # Independent reference history (GLOBAL-frame be / ep, one per GP).
        n_gp = harness.nGP
        be_ref = [np.eye(3) for _ in range(n_gp)]
        ep_ref = [0.0 for _ in range(n_gp)]

        F_t = np.eye(3)
        for step_idx, F in enumerate(_F_STEPS):
            kin = harness.kinematics(F, F_t)
            Fint, K, be_t_mat, ep_t = harness.step(F, F_t)

            # Reference: run the baked-metric oracle per GP, threading global-frame history.
            gp_states = []  # (S, C6, be_new_global, ep_new) per GP
            for gp_i, gp in enumerate(kin):
                P, dPdF, be_new_g, ep_new = orc.constitutive(
                    gp["F"], gp["F_t"], be_ref[gp_i], ep_ref[gp_i]
                )
                S, C4 = _pk2_from_pk1(P, dPdF, gp["F"])
                gp_states.append((S, _pattern2_from_C4(C4), be_new_g, ep_new))

            def oracle_eval(gp_idx, gp, _states=gp_states):
                return _states[gp_idx][0], _states[gp_idx][1]

            Fint_ref, K_ref = _reference_assemble(kin, oracle_eval)
            Fint_ref = _fint_flat_to_nodal(Fint_ref)

            rtol, atol = _staged_tol(F)
            np.testing.assert_allclose(
                Fint,
                Fint_ref,
                rtol=rtol,
                atol=atol,
                err_msg=f"residual mismatch at step {step_idx}",
            )
            np.testing.assert_allclose(
                K,
                K_ref,
                rtol=rtol,
                atol=10 * atol,
                err_msg=f"tangent mismatch at step {step_idx}",
            )

            # History check: integrator stores be_t in the MATERIAL frame; the
            # baked-metric oracle keeps be in the GLOBAL frame -> be_mat = Rᵀ be_global R.
            be_rtol, be_atol = _staged_be_tol(F)
            ep_rtol, ep_atol = _staged_ep_tol(F)
            for gp_i in range(n_gp):
                be_new_g = gp_states[gp_i][2]
                ep_new = gp_states[gp_i][3]
                be_mat_ref = R.T @ be_new_g @ R
                np.testing.assert_allclose(
                    be_t_mat[gp_i],
                    _be_to_voigt(be_mat_ref),
                    rtol=be_rtol,
                    atol=be_atol,
                    err_msg=f"be_t (material frame) mismatch step {step_idx} gp {gp_i}",
                )
                np.testing.assert_allclose(
                    ep_t[gp_i],
                    ep_new,
                    rtol=ep_rtol,
                    atol=ep_atol,
                    err_msg=f"ep_t mismatch step {step_idx} gp {gp_i}",
                )
                be_ref[gp_i] = be_new_g
                ep_ref[gp_i] = ep_new

            F_t = F

        # Sanity: the history MUST have gone plastic by the last step (otherwise
        # the test degenerates to an elastic check and proves nothing about Hill
        # plasticity).
        assert max(ep_ref) > 1e-4, "load history never yielded — strengthen _F_STEPS"

    # ------------------------------------------------------------------
    # Single rotation source — known-R element matches the baked-metric oracle,
    # with a SHEAR-COUPLED R (the decisive Voigt + double-rotate check)
    # ------------------------------------------------------------------
    def test_single_rotation_source_shear_coupled_r_vs_oracle(self):
        """With a SHEAR-COUPLED R, the oriented finite-strain Hill FE assembly matches the baked-metric oracle (R baked into the metric, metric otherwise UNROTATED in the integrator's law)."""
        from aniso_sym_ref import HillReferenceHencky

        R = _R_shear_coupled()
        harness = _HistElementHarness(
            _make_hill_law(_HILL_COEFFS),
            R_palette=[np.eye(3), R],
            orient_id_val=1,
        )
        orc = HillReferenceHencky(_K, _MU, _H, _TAUY0, _HILL_COEFFS, R=R)

        n_gp = harness.nGP
        be_ref = [np.eye(3) for _ in range(n_gp)]
        ep_ref = [0.0 for _ in range(n_gp)]
        F_t = np.eye(3)
        last_ep = 0.0
        for F in _F_STEPS:
            kin = harness.kinematics(F, F_t)
            Fint, K, _be, _ep = harness.step(F, F_t)
            gp_states = []
            for gp_i, gp in enumerate(kin):
                P, dPdF, be_new_g, ep_new = orc.constitutive(
                    gp["F"], gp["F_t"], be_ref[gp_i], ep_ref[gp_i]
                )
                S, C4 = _pk2_from_pk1(P, dPdF, gp["F"])
                gp_states.append((S, _pattern2_from_C4(C4)))
                be_ref[gp_i] = be_new_g
                ep_ref[gp_i] = ep_new
                last_ep = max(last_ep, ep_new)

            def oracle_eval(gp_idx, gp, _states=gp_states):
                return _states[gp_idx]

            Fint_ref, K_ref = _reference_assemble(kin, oracle_eval)
            Fint_ref = _fint_flat_to_nodal(Fint_ref)
            rtol, atol = _staged_tol(F)
            np.testing.assert_allclose(Fint, Fint_ref, rtol=rtol, atol=atol)
            np.testing.assert_allclose(K, K_ref, rtol=rtol, atol=10 * atol)
            F_t = F
        assert last_ep > 1e-4, "shear-coupled history never yielded"

    # ------------------------------------------------------------------
    # PK1 (tl_tangent='exact') path: exact tangent vs the oracle's dP/dF and
    # vs a central difference of the assembled internal force
    # ------------------------------------------------------------------
    def test_exact_pk1_tangent_vs_oracle_and_internal_force_fd(self):
        """With ``_tl_tangent_symmetric=False`` the oriented history route assembles grad(N)^T (dP/dF) grad(N) vol0: it matches the oracle's PK1 tangent to the f64 reference tolerance and the central difference of the assembled internal force, for the multi-step Rz(0.6) and the shear-coupled Euler(0.5, -0.4, 0.6) scenarios, and is unsymmetric once plastic.

        One integrator serves both scenarios (the palette holds both rotations; ``orient_id``
        and the history are reset between them), so the file compiles one extra integrator.
        """
        from aniso_sym_ref import HillReferenceHencky

        scenarios = (("Rz(0.6)", 1, _R_z(0.6)), ("Euler(0.5,-0.4,0.6)", 2, _R_shear_coupled()))
        harness = _HistElementHarness(
            _make_hill_law(_HILL_COEFFS),
            R_palette=[np.eye(3)] + [R for _name, _oid, R in scenarios],
            orient_id_val=1,
            tl_tangent_symmetric=False,
        )
        n_gp = harness.nGP
        for name, orient_id, R in scenarios:
            harness.sim.orient_id[0] = orient_id
            harness.sim._init_bbar()
            orc = HillReferenceHencky(_K, _MU, _H, _TAUY0, _HILL_COEFFS, R=R)
            be_ref = [np.eye(3) for _ in range(n_gp)]
            ep_ref = [0.0 for _ in range(n_gp)]
            F_t = np.eye(3)
            for step_idx, F in enumerate(_F_STEPS):
                kin = harness.kinematics(F, F_t)
                fd_h, fd_rtol = _fd_step_and_tol(F)
                Fint, K, _be, _ep, K_fd = harness.step(F, F_t, fd_h=fd_h)

                pk1_states = []
                yielded = False
                for gp_i, gp in enumerate(kin):
                    P, dPdF, be_new_g, ep_new = orc.constitutive(
                        gp["F"], gp["F_t"], be_ref[gp_i], ep_ref[gp_i]
                    )
                    pk1_states.append((P, dPdF))
                    yielded = yielded or ep_new > ep_ref[gp_i]
                    be_ref[gp_i] = be_new_g
                    ep_ref[gp_i] = ep_new
                Fint_ref, K_ref = _reference_assemble_pk1(kin, pk1_states)

                where = f"{name} step {step_idx}"
                rtol, atol = _staged_tol(F)
                np.testing.assert_allclose(
                    Fint, Fint_ref, rtol=rtol, atol=atol, err_msg=f"residual mismatch, {where}"
                )
                np.testing.assert_allclose(
                    K, K_ref, rtol=rtol, atol=10 * atol, err_msg=f"PK1 tangent vs oracle, {where}"
                )
                fd_gap = np.max(np.abs(K - K_fd)) / np.max(np.abs(K))
                assert fd_gap < fd_rtol, (
                    f"PK1 tangent vs central FD of the internal force, {where}: "
                    f"{fd_gap:.3e} >= {fd_rtol:.0e}"
                )
                if yielded:
                    # The exact tangent of the non-objective Hill-Hencky law is unsymmetric
                    # (numpy: 2.5e-3 to 5.6e-3 of max|K| on these steps).
                    asym = np.max(np.abs(K - K.T)) / np.max(np.abs(K))
                    assert asym > 1e-3, f"PK1 tangent unexpectedly symmetric, {where}: {asym:.2e}"
                F_t = F
            assert max(ep_ref) > 1e-4, f"{name} history never yielded"

    # ------------------------------------------------------------------
    # Hill -> finite-strain J2 reduction (isotropic coeffs); oriented &
    # unoriented agree
    # ------------------------------------------------------------------
    def test_hill_reduces_to_finite_strain_j2_isotropic_coefficients(self):
        """A LogStrainHill with the ISOTROPIC (J2) Hill coefficients produces the same FE response (Fint, K, ep_t) as LogStrainJ2, AND that the oriented and unoriented Hill runs agree for isotropic coeffs (an isotropic yield surface is orientation-invariant)."""
        R = _R_z(0.7)

        # (a) Oriented Hill (J2 coeffs) vs UNORIENTED Hill (J2 coeffs):
        # an isotropic metric is invariant under rotation, so the response must
        # match regardless of R.
        h_oriented = _HistElementHarness(
            _make_hill_law(_J2_COEFFS), R_palette=[np.eye(3), R], orient_id_val=1
        )
        h_unoriented = _HistElementHarness(
            _make_hill_law(_J2_COEFFS), R_palette=[np.eye(3)], orient_id_val=0
        )
        # (b) Unoriented Hill (J2 coeffs) vs the genuine LogStrainJ2.
        h_j2 = _HistElementHarness(_make_j2_law(), R_palette=[np.eye(3)], orient_id_val=0)

        F_t = np.eye(3)
        last_ep = 0.0
        for F in _F_STEPS:
            Fo, Ko, _beo, epo = h_oriented.step(F, F_t)
            Fu, Ku, beu, epu = h_unoriented.step(F, F_t)
            Fj, Kj, bej, epj = h_j2.step(F, F_t)
            last_ep = max(last_ep, float(np.max(epj)))

            # Tolerances: the unoriented-Hill-vs-J2 pair runs the SAME F through
            # two code paths (LogStrainHill iso metric vs LogStrainJ2), so the
            # sym_eig path is identical and they agree near machine precision.  The
            # oriented-vs-unoriented pair rotates F by R before sym_eig, so the
            # arm64 eigenvector cliff can manifest slightly differently between the
            # rotated and unrotated trial states near coalescing stretches —
            # hence the staged tolerance there.
            _be_rtol, _be_atol = _staged_be_tol(F)
            ep_rtol, ep_atol = _staged_ep_tol(F)
            tan_rtol, tan_atol = _staged_tol(F)

            # Oriented Hill (iso) == unoriented Hill (iso): orientation no-op for
            # an isotropic metric.
            np.testing.assert_allclose(Fo, Fu, rtol=tan_rtol, atol=10 * tan_atol)
            np.testing.assert_allclose(Ko, Ku, rtol=tan_rtol, atol=100 * tan_atol)
            np.testing.assert_allclose(epo, epu, rtol=ep_rtol, atol=ep_atol)

            # Unoriented Hill (iso) == LogStrainJ2: the J2-limit reduction (same
            # F, same sym_eig path -> tight on every platform).
            np.testing.assert_allclose(Fu, Fj, rtol=1e-9, atol=1e-8)
            np.testing.assert_allclose(Ku, Kj, rtol=1e-9, atol=1e-7)
            np.testing.assert_allclose(epu, epj, rtol=1e-9, atol=1e-10)
            np.testing.assert_allclose(beu, bej, rtol=1e-9, atol=1e-9)
            F_t = F
        assert last_ep > 1e-4, "J2-reduction history never yielded"

    # ------------------------------------------------------------------
    # be_t history init = b-bar = I, material-frame update, archival, leak
    # ------------------------------------------------------------------
    def test_be_t_history_init_update_and_old_state_archival(self):
        """be_t initialises to b-bar = I (Voigt [1,1,1,0,0,0]), updates in the MATERIAL frame across steps, the old-state archive (be_t0/ep_t0) tracks the converged state at acceptance, and there is no cross-element leakage (a 2-element harness with DIFFERENT orient_id per element keeps independent material-frame histories)."""
        from aniso_sym_ref import HillReferenceHencky

        # --- init = b-bar = I, ep = 0 (before any step) ---
        harness = _HistElementHarness(
            _make_hill_law(_HILL_COEFFS), R_palette=[np.eye(3)], orient_id_val=0
        )
        be0 = harness.sim.be_t.to_numpy()[0]
        ep0 = harness.sim.ep_t.to_numpy()[0]
        for gp in range(harness.nGP):
            np.testing.assert_allclose(be0[gp], np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]), atol=0.0)
        np.testing.assert_allclose(ep0, np.zeros(harness.nGP), atol=0.0)
        # be_t0 archive also starts at b-bar = I.
        be0_arch = harness.sim.be_t0.to_numpy()[0]
        for gp in range(harness.nGP):
            np.testing.assert_allclose(
                be0_arch[gp], np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]), atol=0.0
            )

        # --- material-frame update + archival cadence (unoriented => mat==global) ---
        orc = HillReferenceHencky(_K, _MU, _H, _TAUY0, _HILL_COEFFS, R=None)
        be_ref = [np.eye(3) for _ in range(harness.nGP)]
        ep_ref = [0.0 for _ in range(harness.nGP)]
        F_t = np.eye(3)
        for F in _F_STEPS:
            kin = harness.kinematics(F, F_t)
            _Fint, _Kt, be_t, ep_t = harness.step(F, F_t)
            # Staged tolerance: the be (eigenvector-reconstructed via spd_exp) AND
            # the converged ep (Δγ driven by the eigenvector-laden trial Hencky
            # strain) both sit behind the ti.sym_eig arm64 eigenvector cliff,
            # WORST near the near-isotropic early steps (coalescing principal
            # stretches).  Tight off arm64.
            be_rtol, be_atol = _staged_be_tol(F)
            ep_rtol, ep_atol = _staged_ep_tol(F)
            for gp_i in range(harness.nGP):
                _P, _dP, be_new, ep_new = orc.constitutive(
                    kin[gp_i]["F"], kin[gp_i]["F_t"], be_ref[gp_i], ep_ref[gp_i]
                )
                np.testing.assert_allclose(
                    be_t[gp_i], _be_to_voigt(be_new), rtol=be_rtol, atol=be_atol
                )
                np.testing.assert_allclose(ep_t[gp_i], ep_new, rtol=ep_rtol, atol=ep_atol)
                be_ref[gp_i] = be_new
                ep_ref[gp_i] = ep_new
            # After harness.step archives, be_t0 == be_t (acceptance cadence).
            be_arch = harness.sim.be_t0.to_numpy()[0]
            np.testing.assert_allclose(be_arch, be_t, rtol=0.0, atol=0.0)
            F_t = F

        # --- no cross-element leak: 2 elements, DIFFERENT orient_id, independent
        # material-frame histories must NOT contaminate each other ---
        self._check_no_element_leak()

    def _check_no_element_leak(self):
        """Two-element harness: element 0 oriented (R), element 1 identity.  The
        material-frame be_t for the two elements must equal the independent
        single-element material-frame results (no shared/overwritten state)."""
        from aniso_sym_ref import HillReferenceHencky

        R = _R_z(0.5)
        sim = _TwoElemHistStub(R)
        from tifem.FE_integrators.FE_integrator_Disp_Elastic import (
            MechanicalIntegrator,
        )

        integ = MechanicalIntegrator(sim)
        integ._formulation = "total_lagrangian"
        integ._geometric_stiffness = True
        integ._oriented_eval_pk1_hist = True
        sim.Constit = _make_hill_law(_HILL_COEFFS)

        F = _F_STEPS[2]  # a solidly-plastic step
        sim.set_uniform_F(F, np.eye(3))
        sim.Force.fill(0.0)
        integ.Calc_Inner_Force()
        be = sim.be_t.to_numpy()  # (2, nGP, 6)
        ep = sim.ep_t.to_numpy()  # (2, nGP)

        # Element 0 (orient_id=1 -> R): the integrator rotates F into the material
        # frame, runs the UNROTATED material-frame metric, and stores the
        # material-frame be.  The baked-metric oracle (R baked into the metric) gives the
        # GLOBAL response for the same global F; pulling its be back to the
        # material frame (Rᵀ be_global R) is the expected stored value.
        orc_R = HillReferenceHencky(_K, _MU, _H, _TAUY0, _HILL_COEFFS, R=R)
        _P, _dP, be_g0, ep0 = orc_R.constitutive(F, np.eye(3), np.eye(3), 0.0)
        be_mat0 = R.T @ be_g0 @ R
        # Element 1 (orient_id=0 -> I): R=I, so the integrator runs the material
        # metric on the global F directly => compare against the R=None oracle
        # (material frame == global frame).  Using the baked-metric (R=R) oracle here would
        # compare against a DIFFERENTLY-rotated anisotropic metric — wrong.
        orc_I = HillReferenceHencky(_K, _MU, _H, _TAUY0, _HILL_COEFFS, R=None)
        _P, _dP, be_g1, ep1 = orc_I.constitutive(F, np.eye(3), np.eye(3), 0.0)

        be_rtol, be_atol = _staged_be_tol(F)
        ep_rtol, ep_atol = _staged_ep_tol(F)
        for gp in range(sim.element.nGP):
            np.testing.assert_allclose(be[0, gp], _be_to_voigt(be_mat0), rtol=be_rtol, atol=be_atol)
            np.testing.assert_allclose(be[1, gp], _be_to_voigt(be_g1), rtol=be_rtol, atol=be_atol)
            np.testing.assert_allclose(ep[0, gp], ep0, rtol=ep_rtol, atol=ep_atol)
            np.testing.assert_allclose(ep[1, gp], ep1, rtol=ep_rtol, atol=ep_atol)
        # The two elements have DIFFERENT orientations (R vs I) applied to the
        # SAME anisotropic Hill metric under the SAME global F, so their stored
        # material-frame be MUST differ — proving the per-element orient_id gather
        # drives independent histories with no cross-element leak.
        assert not np.allclose(be[0, 0], be[1, 0]), (
            "element 0 and 1 share the same material-frame be_t — orientation "
            "is not being applied per-element (possible state leak)"
        )

    # ------------------------------------------------------------------
    # Allocator-path test for the finite-strain plasticity GP fields
    # ------------------------------------------------------------------
    def test_allocator_path_finite_strain_plasticity_fields(self):
        """The be_t/ep_t/be_t0/ep_t0 GP fields are provisioned by FieldAllocator on the finite-strain-plastic route WITHOUT raising 'Unknown field', initialise be_t/be_t0 to b-bar = I and ep_t/ep_t0 to 0, and are ABSENT (byte-identical field set) when the finite-strain-plastic gate is off."""
        from tifem.Sim_managers.allocation.field_registry import (
            compute_required_fields,
            get_old_state_pairs,
        )

        _FS_FIELDS = {"be_t", "ep_t", "be_t0", "ep_t0"}

        # --- registry gate: present iff has_finite_strain_plasticity=True ---
        class _Mech:
            enabled = True
            analysis_type = "quasi_static"

        class _Phys:
            mechanics = _Mech()
            damage = None
            thermal = None

        phys = _Phys()
        req_off = compute_required_fields(phys, has_finite_strain_plasticity=False)
        req_on = compute_required_fields(phys, has_finite_strain_plasticity=True)
        assert _FS_FIELDS.isdisjoint(req_off), (
            "finite-strain plasticity fields leaked into the default field set"
        )
        assert _FS_FIELDS.issubset(req_on), "be_t/ep_t set not provisioned when gated on"

        # Old-state pairs include the archives only when gated on.
        class _Cfg:
            physics = phys

        pairs_off = dict(get_old_state_pairs(phys, has_finite_strain_plasticity=False))
        pairs_on = dict(get_old_state_pairs(phys, has_finite_strain_plasticity=True))
        assert "be_t" not in pairs_off and "ep_t" not in pairs_off
        assert pairs_on.get("be_t") == "be_t0"
        assert pairs_on.get("ep_t") == "ep_t0"

        # --- allocator path: FieldAllocator.allocate must NOT raise and must
        # b-bar-init be_t / be_t0 ---
        from tifem.Sim_managers.allocation.field_allocator import (
            _create_bare_field,
            _init_bbar_identity,
        )
        from tifem.Sim_managers.allocation.field_registry import FieldShape

        # Exercise the exact allocator helper that builds + inits be_t (a GP
        # VOIGT6 field), shaped like the global GP path (NELM x nGP).
        nelm, ngp = 3, 8
        be = ti.Vector.field(6, ti.f64, shape=(nelm, ngp))
        be.fill(0.0)
        _init_bbar_identity(be)
        be_np = be.to_numpy()
        for e in range(nelm):
            for g in range(ngp):
                np.testing.assert_allclose(
                    be_np[e, g],
                    np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]),
                    atol=0.0,
                )
        # A bare VOIGT6 field is creatable through the allocator's factory
        # (no Unknown-field ValueError for the new GP descriptors).
        _bare = _create_bare_field(FieldShape.VOIGT6, ti.f64)
        assert _bare is not None


# ---------------------------------------------------------------------------
# Two-element stub for the no-leak check (independent orient_id per element)
# ---------------------------------------------------------------------------
@ti.data_oriented
class _TwoElemHistStub(SimTimeStep):
    def __init__(self, R):
        from tifem.Elements import Element
        from tifem.Ref_elements import Hexahedron8R

        ref = Hexahedron8R(reducedI=True, ti_type=ti.f64)
        self.element = Element(ref)
        nverts = 8
        dim = 3
        ndof = nverts * dim
        self.dim = dim
        self.default_fp = ti.f64
        self.NELM = 2
        self.nverts = nverts
        self.Nnodes = 2 * nverts  # disjoint node sets (no shared nodes)
        self.dt = 1.0
        self._nGP = ref.nGP

        self.ICON = ti.field(ti.i32, shape=(2, nverts))
        self.Xpos = ti.Vector.field(3, ti.f64, shape=(2 * nverts,))
        self.Udisp = ti.Vector.field(3, ti.f64, shape=(2 * nverts,))
        self.Udisp0 = ti.Vector.field(3, ti.f64, shape=(2 * nverts,))
        self.Vol0 = ti.field(ti.f64, shape=(2, ref.nGP))
        self.Force = ti.Vector.field(3, ti.f64, shape=(2 * nverts,))
        self.Ktangent = ti.field(ti.f64, shape=(2, ndof, ndof))
        self.GlobalDiag = ti.Vector.field(3, ti.f64, shape=(2 * nverts,))
        self.Stress = ti.Vector.field(6, ti.f64, shape=(2, ref.nGP))
        self.Strain = ti.Vector.field(6, ti.f64, shape=(2, ref.nGP))
        self.be_t = ti.Vector.field(6, ti.f64, shape=(2, ref.nGP))
        self.be_t0 = ti.Vector.field(6, ti.f64, shape=(2, ref.nGP))
        self.ep_t = ti.field(ti.f64, shape=(2, ref.nGP))
        self.ep_t0 = ti.field(ti.f64, shape=(2, ref.nGP))
        self.debug = type("dbg", (), {"assemble_full_K": False})()

        mat33 = ti.types.matrix(3, 3, ti.f64)
        self.R_palette = ti.field(mat33, shape=(2,))
        self.R_palette[0] = ti.Matrix(np.eye(3).tolist())
        self.R_palette[1] = ti.Matrix(np.asarray(R).tolist())
        self.orient_id = ti.field(ti.i32, shape=(2,))
        self.orient_id[0] = 1  # element 0 -> R
        self.orient_id[1] = 0  # element 1 -> identity

        for e in range(2):
            for v in range(nverts):
                gid = e * nverts + v
                self.ICON[e, v] = gid
                self.Xpos[gid] = ti.Vector(_X8[v].tolist())
        self.Vol0.fill(1.0)
        self._init_bbar()

    @ti.kernel
    def _init_bbar(self):
        for e, g in ti.ndrange(self.NELM, self.element.nGP):
            self.be_t[e, g] = ti.Vector([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
            self.be_t0[e, g] = ti.Vector([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
            self.ep_t[e, g] = 0.0
            self.ep_t0[e, g] = 0.0

    def set_uniform_F(self, F, F_t):
        U = ((F - np.eye(3)) @ _X8.T).T
        U_t = ((F_t - np.eye(3)) @ _X8.T).T
        for e in range(2):
            for v in range(self.nverts):
                gid = e * self.nverts + v
                self.Udisp[gid] = ti.Vector(U[v].tolist())
                self.Udisp0[gid] = ti.Vector(U_t[v].tolist())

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

    @ti.func
    def getU0(self, e):
        Um = self.element.N3vec(0.0)
        for v in ti.static(range(8)):
            for c in ti.static(range(3)):
                Um[v, c] = self.Udisp0[self.ICON[e, v]][c]
        return Um
