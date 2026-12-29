"""Total-Lagrangian assembly of registered finite-strain behaviours (``log_strain_associative``).

The TL residual and tangent come from the behaviour state seam over the reference volume,
match the J2 / Hill48 / Yld2004 oracles, commit archived history, and fail loud on invalid
updates. Harnesses are module-scoped: the brick costs tens of minutes to compile cold.
"""

import gc
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import taichi as ti

from ticonstit.utils.math_utils import R4
from ticonstit.utils.tensor_spectral import _idx
from tifem.Sim_managers.time_step import SimTimeStep

pytestmark = pytest.mark.slow

_REPO = Path(__file__).resolve().parents[5]


@pytest.fixture(scope="module", autouse=True)
def _init_taichi():
    """One f64 CPU runtime per module, in the accepted CFG lane.

    TI_CFG_OPTIMIZATION=0 is the accepted CFG lane for finite-strain R4 tangents
    (see lesson L126). Taichi reads it at ``ti.init``, so
    it is set BEFORE the init and restored afterwards.
    """
    prev = os.environ.get("TI_CFG_OPTIMIZATION")
    os.environ["TI_CFG_OPTIMIZATION"] = "0"
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN)
    yield
    if prev is None:
        os.environ.pop("TI_CFG_OPTIMIZATION", None)
    else:
        os.environ["TI_CFG_OPTIMIZATION"] = prev
    gc.collect()
    ti.reset()
    ti.init(default_fp=ti.f64, arch=ti.cpu)


_RTOL = 1.0e-10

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

_SYM = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
_VOIGT_M = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])

# A two-step homogeneous deformation history driving the material into the
# plastic regime while keeping the principal stretches well separated (away from
# the documented ``sym_eig`` degeneracy band) and det F > 0 throughout.
_F1 = np.array([[1.045, 0.030, 0.010], [0.012, 0.975, 0.020], [0.015, 0.004, 1.030]], dtype=float)
_F2 = np.array([[1.090, 0.060, 0.025], [0.022, 0.955, 0.038], [0.030, 0.010, 1.060]], dtype=float)

_K, _MU = 120.0, 80.0
# Strongly anisotropic Hill48 card (NOT near the J2 limit
# (0.5, 0.5, 0.5, 1.5, 1.5, 1.5)). Measured PK1 margin vs the J2 criterion at
# the (_F2, _F1) step: 3.06% — clear of the 0.79% anisotropy-collapse margin,
# whereas a mildly anisotropic card (0.55, 0.62, 0.48, 1.40, 1.65, 1.35) lands
# at 0.54% and would not separate the two responses.
_HILL_COEFFS = (0.30, 0.90, 0.60, 3.0, 1.0, 2.0)

# A complete registered ``plasticity`` hardening card.
#
# ``k = 0.0`` makes ``PowerLawModel.get_Q`` a compile-time ``return 1.0``, so
# this card is structurally BLIND to the temperature threaded into the state
# bundle. That is exactly why temperature threading is certified separately, on
# a block that echoes the temperature it received
# (``test_isothermal_temperature_is_threaded_into_the_behaviour_state``), rather
# than being assumed from these tests passing.
_PLASTIC_CARD = {
    "type": "PowerLawModel",
    "sigma0": 8.0,
    "eps0": 1.0e-3,
    "n": 0.1,
    "edot0": 1.0,
    "m": 0.0,
    "k": 0.0,
    "T_melt": 1800.0,
}

# The absolute temperature the production route resolves for a sim carrying no
# thermal block: ``ThermalConfig.initial_temperature``'s own default (room
# temperature). Mirrored here so every oracle evaluates the behaviour at the
# SAME temperature the integrator hands it — a 0.0 K oracle would agree only by
# accident of ``k == 0`` above.
_ROUTE_T = 293.15

# A genuinely ANISOTROPIC Yld2004-18p card: the AA2090-T3 source coefficients of
# the supplied UMAT oracle, in the reference source order
# (c12, c13, c21, c23, c31, c32, c44, c55, c66) for the primed group followed by
# the double-primed group — the same 18 numbers
# ``libs/ticonstit/tests/oracles/yld2004_reference.py`` transcribes, inlined here
# rather than imported (a tifem test must not reach into another package's test
# tree). Deliberately NOT the isotropic-recovery all-ones set: this card is what
# makes the end-to-end Yld case below a real anisotropic tangent rather than a
# J2 look-alike, and it is also what the default-CFG canary refuses to arm.
_YLD2004_CARD = {
    "model": "yld2004_18p",
    "exponent": 8.0,
    "coefficients": (
        -0.069888,
        0.936408,
        0.079143,
        1.003060,
        0.524741,
        1.363180,
        0.954322,
        1.069060,
        1.023770,
        0.981171,
        0.476741,
        0.575316,
        0.866827,
        1.145010,
        -0.079294,
        1.404620,
        1.147100,
        1.051660,
    ),
}


# ---------------------------------------------------------------------------
# Numpy helpers (independent of the Taichi assembly)
# ---------------------------------------------------------------------------
def _voigt_from_sym(S):
    return np.array([S[0, 0], S[1, 1], S[2, 2], S[0, 1], S[0, 2], S[1, 2]], dtype=float)


def _sym_from_voigt(v):
    T = np.zeros((3, 3))
    for a, (i, j) in enumerate(_SYM):
        T[i, j] = v[a]
        T[j, i] = v[a]
    return T


def _pattern2_from_C4(C4):
    """3×3×3×3 ∂S/∂E -> Pattern-2 6×6 (shear columns ×2)."""
    C6 = np.zeros((6, 6))
    for a, (i, j) in enumerate(_SYM):
        for b, (k, ll) in enumerate(_SYM):
            C6[a, b] = C4[i, j, k, ll] * (2.0 if k != ll else 1.0)
    return C6


def _pk2_and_material_tangent(P, A4, F):
    """``(P, ∂P/∂F)`` at ``F`` -> ``(S, ∂S/∂E)`` — EXACT, no finite differencing.

    Independent numpy transcription of the SAME two algebraic identities the
    production route uses, written from the definitions rather than copied from
    the integrator:

        S      = F⁻¹ P
        G_ijkl = ∂P_ij/∂F_kl − δ_ik S_lj                      (strip initial stress)
        C_MjlQ = Σ_{i,k} F⁻¹_Mi G_ijkl F⁻¹_Qk                 (∂S/∂E)
    """
    F = np.asarray(F, dtype=float)
    Finv = np.linalg.inv(F)
    S = Finv @ P
    G = A4 - np.einsum("ik,lj->ijkl", np.eye(3), S)
    C4 = np.einsum("Mi,ijkl,Qk->MjlQ", Finv, G, Finv)
    return S, C4


def _reference_assemble(kin, oracle_eval, *, use_pk2=True, use_vol0=True):
    """Assemble ``(Fint, K)`` from per-GP kinematics, mirroring TLAssemblerMixin.

    ``oracle_eval(elem_idx, gp_idx, gp) -> (S 3×3 global, C6 Pattern-2 global)``.
    ``use_pk2`` / ``use_vol0`` are the seeded-mutation switches used by the
    wrong-measure detectability test (Cauchy in place of PK2; current-config
    volume in place of the reference volume).
    """
    ndof = kin[0][0]["B"].shape[1]
    nnodes = max(int(n) for el in kin for gp in el for n in gp["nodes"]) + 1
    Fint = np.zeros((nnodes, 3))
    Kel = []
    for e, el_kin in enumerate(kin):
        Ke = np.zeros((ndof, ndof))
        fe = np.zeros(ndof)
        for gp_idx, gp in enumerate(el_kin):
            B, BNL, G = gp["B"], gp["BNL"], gp["G"]
            F = gp["F"]
            vol = gp["vol0"] if use_vol0 else gp["vol0"] * np.linalg.det(F)
            BB = B + BNL
            S, C6 = oracle_eval(e, gp_idx, gp)
            if not use_pk2:
                S = (F @ S @ F.T) / np.linalg.det(F)  # deliberately wrong measure
            S_v = _voigt_from_sym(S)
            fe += BB.T @ (_VOIGT_M @ S_v) * vol
            Ke += BB.T @ (_VOIGT_M @ C6) @ BB * vol
            S_hat = np.zeros((9, 9))
            for blk in range(3):
                S_hat[3 * blk : 3 * blk + 3, 3 * blk : 3 * blk + 3] = S
            Ke += G.T @ S_hat @ G * vol
        Kel.append(Ke)
        for v, node in enumerate(el_kin[0]["nodes"]):
            Fint[int(node)] += fe[3 * v : 3 * v + 3]
    return Fint, Kel


# Worst-error bookkeeping: every numeric gate records its measured value here
# (printed at module teardown) rather than only the tolerance that bounded it.
_WORST: dict[str, float] = {}


def _record(metric, value):
    """Record ``value`` under ``metric`` (keeping the max) and return it."""
    value = float(value)
    _WORST[metric] = max(_WORST.get(metric, 0.0), value)
    return value


@pytest.fixture(scope="module", autouse=True)
def _report_worst_errors():
    yield
    if _WORST:
        print("\n[tl-finite-strain] worst measured error by metric:")
        for name in sorted(_WORST):
            print(f"  {name:<56s} {_WORST[name]:.3e}")


def _rel_err(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    scale = max(np.abs(b).max(), 1e-300)
    return float(np.abs(a - b).max() / scale)


# ---------------------------------------------------------------------------
# Constitutive blocks (built through the SHIPPING table bridge)
# ---------------------------------------------------------------------------
def _hyperelastic_block(criterion=None, *, K=_K, mu=_MU, local_tol=1e-14):
    """Build the registered behaviour brick via ``build_material`` (the hyperelastic table bridge).

    ``local_tol`` is the brick's own return-map ``rel_tol``/``abs_tol``. It is a
    CARD property, not a test tolerance: no oracle comparison is scored against
    it (the oracle drives the same block and sees the same converged state).
    """
    from ticonstit.Mat_Obj_builder import build_material

    he = {
        "model": "log_strain_associative",
        "K": K,
        "mu": mu,
        "Plastic": dict(_PLASTIC_CARD),
        "max_iter": 60,
        "line_search_steps": 30,
        "rel_tol": local_tol,
        "abs_tol": local_tol,
    }
    if criterion is not None:
        he["Criterion"] = criterion
    return build_material({"id": 1, "HyperElastic": he}, family="hyperelastic")


_BLOCK_CACHE: dict[str, object] = {}


def _block(name):
    if name not in _BLOCK_CACHE:
        if name == "j2":
            _BLOCK_CACHE[name] = _hyperelastic_block({"model": "j2"})
        elif name == "hill":
            _BLOCK_CACHE[name] = _hyperelastic_block(
                {"model": "hill48", **dict(zip(("F", "G", "H", "L", "M", "N"), _HILL_COEFFS))}
            )
        elif name == "yld2004":
            # ``local_tol=1e-12`` is a property of the AA2090 Yld card, NOT a
            # widened test tolerance. Yld2004's production derivative backend
            # is ``analytic_grad_numeric_hess``. On the (F2, F1) load path
            # (CPU f64, TI_CFG_OPTIMIZATION=0) 1e-14 stalls the line search;
            # 1e-12 converges with plastic ep ~ 9e-3. J2 and Hill48 keep the
            # 1e-14 default. A failed local return is certified by
            # ``test_constitutive_failure_propagates_out_of_the_tl_assembly``.
            _BLOCK_CACHE[name] = _hyperelastic_block(dict(_YLD2004_CARD), local_tol=1e-12)
        else:  # pragma: no cover - guarded by callers
            raise KeyError(name)
    return _BLOCK_CACHE[name]


# ---------------------------------------------------------------------------
# Host-side behaviour oracle — a DIRECT call of the same registered behaviour
# ---------------------------------------------------------------------------
@ti.data_oriented
class _BehaviourProbe:
    """Single-point driver for ``block.eval_pk1_state_diagnostics``.

    Deliberately NOT the integrator: it owns its own kernel and its own fields,
    so "the TL assembly's stress came from the registered behaviour" is checked
    against an evaluation that shares nothing with the FE assembly except the
    block object itself.
    """

    def __init__(self, block):
        self.block = block
        self.F = ti.Matrix.field(3, 3, ti.f64, shape=())
        self.F_t = ti.Matrix.field(3, 3, ti.f64, shape=())
        self.be_t = ti.Matrix.field(3, 3, ti.f64, shape=())
        self.ep_t = ti.field(ti.f64, shape=())
        # The ABSOLUTE temperature handed to the behaviour. A FIELD, not a
        # literal: the production route threads the resolved isothermal
        # temperature (default 293.15 K, never 0 K — see
        # ``_resolve_isothermal_temperature``), and an oracle pinned at a
        # different temperature would silently disagree with it for any
        # thermally sensitive hardening card.
        self.T = ti.field(ti.f64, shape=())
        self.P = ti.Matrix.field(3, 3, ti.f64, shape=())
        self.A4 = ti.field(ti.f64, shape=(81,))
        self.be_new = ti.Matrix.field(3, 3, ti.f64, shape=())
        self.ep_new = ti.field(ti.f64, shape=())
        self.converged = ti.field(ti.i32, shape=())

    @ti.kernel
    def _run(self):
        # One offloaded task: a top-level call of the block entry would split its inner loops
        # into separate tasks with misaligned tensor temporaries on CUDA (#934, L497).
        for _ in range(1):
            state = self.block.state_type(
                F=self.F[None],
                F_t=self.F_t[None],
                be_t=self.be_t[None],
                ep_t=self.ep_t[None],
                dt=1.0,
                temperature=self.T[None],
                yield_scale=1.0,
            )
            P, dPdF, be, ep, _tau, _dg, _it, conv, _pl = self.block.eval_pk1_state_diagnostics(
                state, 0.0
            )
            self.P[None] = P
            self.be_new[None] = be
            self.ep_new[None] = ep
            self.converged[None] = conv
            for i in range(81):
                self.A4[i] = dPdF[i]

    def __call__(self, F, F_t, be_t, ep_t, temperature=_ROUTE_T):
        self.F[None] = ti.Matrix(np.asarray(F, dtype=float).tolist())
        self.F_t[None] = ti.Matrix(np.asarray(F_t, dtype=float).tolist())
        self.be_t[None] = ti.Matrix(np.asarray(be_t, dtype=float).tolist())
        self.ep_t[None] = float(ep_t)
        self.T[None] = float(temperature)
        self._run()
        return {
            "P": self.P.to_numpy(),
            "A4": self.A4.to_numpy().reshape(3, 3, 3, 3),
            "be": self.be_new.to_numpy(),
            "ep": float(self.ep_new.to_numpy()),
            "converged": int(self.converged.to_numpy()),
        }


_PROBE_CACHE: dict[int, _BehaviourProbe] = {}


def _probe(block):
    key = id(block)
    if key not in _PROBE_CACHE:
        _PROBE_CACHE[key] = _BehaviourProbe(block)
    return _PROBE_CACHE[key]


def _oracle_response(block, R, F, F_t, be0_mat, ep0, temperature=_ROUTE_T):
    """Global-frame ``(S, C6, be_new, ep_new, converged)`` for one GP.

    Applies the SAME single-rotation-source contract the integrator does, but on
    the host in numpy: rotate ``F``/``F_t`` into the material frame, call the
    behaviour, then rotate ``(S, ∂S/∂E)`` back out (the tangent as a true
    4-tensor).  The material-frame history is threaded un-rotated.
    """
    R = np.asarray(R, dtype=float)
    F_mat = R.T @ F @ R
    F_t_mat = R.T @ F_t @ R
    out = _probe(block)(F_mat, F_t_mat, be0_mat, ep0, temperature)
    S_mat, C4_mat = _pk2_and_material_tangent(out["P"], out["A4"], F_mat)
    S = R @ S_mat @ R.T
    C4 = np.einsum("iI,jJ,kK,lL,IJKL->ijkl", R, R, R, R, C4_mat)
    return S, _pattern2_from_C4(C4), out["be"], out["ep"], out["converged"]


# ---------------------------------------------------------------------------
# FE harness — real integrator over a configurable HEX8 mesh
# ---------------------------------------------------------------------------
@ti.data_oriented
class _SimStub(SimTimeStep):
    """Minimal ``@ti.data_oriented`` sim carrying the field set both TL routes need."""

    def __init__(self, element, ref, ICON, Xpos, R_palette, orient_ids, *, evp=False):
        nverts, dim = 8, 3
        nelm = ICON.shape[0]
        nnodes = Xpos.shape[0]
        ndof = nverts * dim
        self.element = element
        self.dim = dim
        self.default_fp = ti.f64
        self.NELM = nelm
        self.nverts = nverts
        self.Nnodes = nnodes
        self.dt = 1.0

        self.ICON = ti.field(ti.i32, shape=(nelm, nverts))
        self.Xpos = ti.Vector.field(3, ti.f64, shape=(nnodes,))
        self.Udisp = ti.Vector.field(3, ti.f64, shape=(nnodes,))
        self.Udisp0 = ti.Vector.field(3, ti.f64, shape=(nnodes,))
        self.Vol0 = ti.field(ti.f64, shape=(nelm, ref.nGP))
        self.Force = ti.Vector.field(3, ti.f64, shape=(nnodes,))
        self.Ktangent = ti.field(ti.f64, shape=(nelm, ndof, ndof))
        self.GlobalDiag = ti.Vector.field(3, ti.f64, shape=(nnodes,))
        self.Stress = ti.Vector.field(6, ti.f64, shape=(nelm, ref.nGP))
        self.Strain = ti.Vector.field(6, ti.f64, shape=(nelm, ref.nGP))
        self.be_t = ti.Vector.field(6, ti.f64, shape=(nelm, ref.nGP))
        self.be_t0 = ti.Vector.field(6, ti.f64, shape=(nelm, ref.nGP))
        self.ep_t = ti.field(ti.f64, shape=(nelm, ref.nGP))
        self.ep_t0 = ti.field(ti.f64, shape=(nelm, ref.nGP))
        self.debug = type("dbg", (), {"assemble_full_K": False})()
        if evp:
            # Rate-form CPP route fields (legacy corotational TL regression).
            self.Stress0 = ti.Vector.field(6, ti.f64, shape=(nelm, ref.nGP))
            self.Strain0 = ti.Vector.field(6, ti.f64, shape=(nelm, ref.nGP))
            self.PEEQ = ti.field(ti.f64, shape=(nelm, ref.nGP))
            self.PEEQ0 = ti.field(ti.f64, shape=(nelm, ref.nGP))
            self.EPrate = ti.field(ti.f64, shape=(nelm, ref.nGP))
            self.EPrate0 = ti.field(ti.f64, shape=(nelm, ref.nGP))
            self.El_Temp = ti.field(ti.f64, shape=(nelm, ref.nGP))
            self.El_Temp0 = ti.field(ti.f64, shape=(nelm, ref.nGP))

        mat33 = ti.types.matrix(3, 3, ti.f64)
        self.R_palette = ti.field(mat33, shape=(len(R_palette),))
        for i, R in enumerate(R_palette):
            self.R_palette[i] = ti.Matrix(np.asarray(R, dtype=float).tolist())
        self.orient_id = ti.field(ti.i32, shape=(nelm,))
        for e in range(nelm):
            self.orient_id[e] = int(orient_ids[e])
            for v in range(nverts):
                self.ICON[e, v] = int(ICON[e, v])
        for n in range(nnodes):
            self.Xpos[n] = ti.Vector(Xpos[n].tolist())
            self.Udisp[n] = ti.Vector([0.0, 0.0, 0.0])
            self.Udisp0[n] = ti.Vector([0.0, 0.0, 0.0])
        self.Vol0.fill(1.0)
        self._icon = ICON
        self._nGP = ref.nGP
        self._ndof = ndof
        self._init_history()

    @ti.kernel
    def _init_history(self):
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
        U = self.element.N3vec(0.0)
        for v in ti.static(range(8)):
            for c in ti.static(range(3)):
                U[v, c] = self.Udisp[self.ICON[e, v]][c]
        return U

    @ti.func
    def getU0(self, e):
        U = self.element.N3vec(0.0)
        for v in ti.static(range(8)):
            for c in ti.static(range(3)):
                U[v, c] = self.Udisp0[self.ICON[e, v]][c]
        return U

    def read_kinematics(self):
        """Per-element, per-GP ``(B, BNL, G, F, F_t, vol0, nodes)`` — numpy."""
        nelm, nGP, ndof = self.NELM, self._nGP, self._ndof
        B = ti.field(ti.f64, shape=(nelm, nGP, 6, ndof))
        BNL = ti.field(ti.f64, shape=(nelm, nGP, 6, ndof))
        G = ti.field(ti.f64, shape=(nelm, nGP, 9, ndof))
        Fo = ti.field(ti.f64, shape=(nelm, nGP, 3, 3))
        Fto = ti.field(ti.f64, shape=(nelm, nGP, 3, 3))
        vol0 = ti.field(ti.f64, shape=(nelm, nGP))

        @ti.kernel
        def _fill():
            for e in range(nelm):
                Nodes = self.get_el_pos(e)
                dU = self.getU(e)
                dU0 = self.getU0(e)
                for GPi in range(nGP):
                    b = self.element.get_B(GPi, Nodes)
                    bnl = self.element.get_BNL(GPi, Nodes, dU)
                    g = self.element.get_G(GPi, Nodes)
                    _J, _dN, Fm, _d = self.element.get_DefGrad(GPi, Nodes, dU)
                    _J2, _dN2, Ftm, _d2 = self.element.get_DefGrad(GPi, Nodes, dU0)
                    for r in ti.static(range(6)):
                        for c in range(ndof):
                            B[e, GPi, r, c] = b[r, c]
                            BNL[e, GPi, r, c] = bnl[r, c]
                    for r in ti.static(range(9)):
                        for c in range(ndof):
                            G[e, GPi, r, c] = g[r, c]
                    for a in ti.static(range(3)):
                        for c2 in ti.static(range(3)):
                            Fo[e, GPi, a, c2] = Fm[a, c2]
                            Fto[e, GPi, a, c2] = Ftm[a, c2]
                    vol0[e, GPi] = self.Vol0[e, GPi] * self.element.GPs[GPi][3]

        _fill()
        Bn, BNLn, Gn = B.to_numpy(), BNL.to_numpy(), G.to_numpy()
        Fn, Ftn, vn = Fo.to_numpy(), Fto.to_numpy(), vol0.to_numpy()
        out = []
        for e in range(nelm):
            gps = []
            for gp in range(nGP):
                gps.append(
                    {
                        "B": Bn[e, gp],
                        "BNL": BNLn[e, gp],
                        "G": Gn[e, gp],
                        "F": Fn[e, gp],
                        "F_t": Ftn[e, gp],
                        "vol0": float(vn[e, gp]),
                        "nodes": self._icon[e],
                    }
                )
            out.append(gps)
        return out


def _make_mesh(nelm):
    """Return ``(ICON, Xpos)`` for ``nelm`` HEX8 bricks stacked along +x, sharing a face."""
    if nelm == 1:
        return np.arange(8).reshape(1, 8), _X8.copy()
    # Two bricks sharing the x = +1 face: 12 nodes.
    lo = _X8.copy()
    hi = _X8.copy()
    hi[:, 0] += 2.0
    # nodes 1,2,5,6 of element 0 coincide with nodes 0,3,4,7 of element 1
    coincide = {1: 0, 2: 3, 5: 4, 6: 7}
    Xpos = [row.copy() for row in lo]
    remap = {}
    for v in range(8):
        if v in coincide.values():
            src = next(k for k, val in coincide.items() if val == v)
            remap[v] = src
        else:
            Xpos.append(hi[v].copy())
            remap[v] = len(Xpos) - 1
    ICON = np.zeros((2, 8), dtype=int)
    ICON[0] = np.arange(8)
    ICON[1] = np.array([remap[v] for v in range(8)])
    return ICON, np.asarray(Xpos, dtype=float)


class _Harness:
    """Drives the real ``FE_integrator_Disp_Plastic`` TL routes on a small mesh."""

    def __init__(
        self,
        constit,
        *,
        nelm=1,
        R_palette=(np.eye(3),),
        orient_ids=(0,),
        finite_strain=True,
        evp=False,
        group_elems=None,
        integrator_cls=None,
        temperature=None,
    ):
        from tifem.Elements import Element
        from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
            FiniteStrainMechanicalIntegrator,
            MechanicalIntegrator,
        )
        from tifem.Ref_elements import Hexahedron8R

        self.ref = Hexahedron8R(reducedI=True, ti_type=ti.f64)
        self.element = Element(self.ref)
        ICON, Xpos = _make_mesh(nelm)
        # Broadcast a short orient_id tuple over the mesh (identity orientation
        # for every element the caller did not name).
        oids = tuple(orient_ids) + (0,) * max(0, nelm - len(orient_ids))
        self.sim = _SimStub(self.element, self.ref, ICON, Xpos, R_palette, oids, evp=evp)
        self.sim.Constit = constit
        self.X = Xpos
        self.ICON = ICON
        cls = integrator_cls or (
            FiniteStrainMechanicalIntegrator if finite_strain else MechanicalIntegrator
        )
        integ = cls(self.sim)
        integ._formulation = "total_lagrangian"
        integ._geometric_stiffness = True
        if group_elems is not None:
            integ.set_constitutive_group(constit, group_elems)
        if finite_strain:
            integ.enable_finite_strain_state_route(temperature=temperature)
        self.integ = integ

    def reset(self):
        """Restore the pristine ``be = I`` / ``ep = 0`` archive and zero the buffers.

        Harnesses are module-scoped (compile cost), so every test starts from a
        known state and no test can depend on another's residue.
        """
        bbar = np.tile([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], (self.sim.NELM, self.sim._nGP, 1))
        self.sim.be_t.from_numpy(bbar)
        self.sim.be_t0.from_numpy(bbar)
        self.sim.ep_t.fill(0.0)
        self.sim.ep_t0.fill(0.0)
        self.sim.Force.fill(0.0)
        self.sim.GlobalDiag.fill(0.0)
        return self

    def set_F(self, F, F_t):
        X = self.X
        for n in range(X.shape[0]):
            self.sim.Udisp[n] = ti.Vector(((np.asarray(F) - np.eye(3)) @ X[n]).tolist())
            self.sim.Udisp0[n] = ti.Vector(((np.asarray(F_t) - np.eye(3)) @ X[n]).tolist())

    def force(self):
        self.sim.Force.fill(0.0)
        self.integ.Calc_Inner_Force()
        return self.sim.Force.to_numpy()

    def stiffness(self):
        self.integ.Calc_Element_Stiffness()
        return self.sim.Ktangent.to_numpy()

    def archive(self):
        self.sim.be_t0.from_numpy(self.sim.be_t.to_numpy())
        self.sim.ep_t0.from_numpy(self.sim.ep_t.to_numpy())


_HARNESS_CACHE: dict[str, _Harness] = {}


def _harness(key, **kwargs):
    if key not in _HARNESS_CACHE:
        _HARNESS_CACHE[key] = _Harness(**kwargs)
    return _HARNESS_CACHE[key]


def _oracle_assembly(harness, block, F, F_t, *, orient=None, blocks=None, perturb=None, **kw):
    """Assemble ``(Fint, [Ke])`` from the host-side behaviour probe.

    ``perturb`` optionally maps the per-GP ``F`` handed to the BEHAVIOUR (never
    the assembly kinematics), which is how the Yld case measures the criterion's
    own sensitivity to a last-bit input change.
    """
    kin = harness.sim.read_kinematics()
    be0 = harness.sim.be_t0.to_numpy()
    ep0 = harness.sim.ep_t0.to_numpy()
    Rs = harness.sim.R_palette.to_numpy()
    oids = harness.sim.orient_id.to_numpy()

    def _eval(e, gp, gp_kin):
        R = Rs[int(oids[e])] if orient is None else orient
        blk = block if blocks is None else blocks[e]
        F_gp = gp_kin["F"] if perturb is None else perturb(gp_kin["F"])
        S, C6, _b, _p, _c = _oracle_response(
            blk, R, F_gp, gp_kin["F_t"], _sym_from_voigt(be0[e, gp]), ep0[e, gp]
        )
        return S, C6

    return _reference_assemble(kin, _eval, **kw)


# ===========================================================================
class TestTLFiniteStrainBehaviourRoute:
    """Total-Lagrangian assembly of registered finite-strain behaviours."""

    # ------------------------------------------------------------------ #
    # Success path — registered behaviour through TL assembly
    # ------------------------------------------------------------------ #
    def test_tl_residual_and_tangent_come_from_registered_finite_strain_behaviour(self):
        """The TL ``Fint``/``K`` of the group-scoped mechanical integrator are produced by the REGISTERED finite-strain behaviour bound as the group's concrete block (``eval_pk2``-state seam), not by any app-local stress update."""
        blk = _block("j2")
        h = _harness("grouped_single", constit=blk, nelm=1, group_elems=[0]).reset()
        assert h.integ._grouped is True
        h.set_F(_F2, _F1)
        Fint = h.force()
        K = h.stiffness()[0]
        ref_F, ref_K = _oracle_assembly(h, blk, _F2, _F1)
        assert _record("behaviour-oracle Fint (rel)", _rel_err(Fint, ref_F)) < _RTOL
        assert _record("behaviour-oracle K (rel)", _rel_err(K, ref_K[0])) < _RTOL
        # Non-triviality: a plastic, genuinely stressed state.
        assert np.abs(ref_F).max() > 1.0
        assert float(h.sim.ep_t.to_numpy()[0, 0]) > 0.0

    def test_tl_uses_pk2_measure_and_writes_green_lagrange_strain(self):
        """The TL assembly contracts a PK2 stress against ``B + BNL`` over the REFERENCE volume ``Vol0`` and writes physical Green-Lagrange strain, i.e. the correct PK measure is used end-to-end (no Cauchy/PK1 mix-up)."""
        blk = _block("j2")
        h = _harness("grouped_single", constit=blk, nelm=1, group_elems=[0]).reset()
        h.set_F(_F2, _F1)
        Fint = h.force()
        ref_F, _ = _oracle_assembly(h, blk, _F2, _F1, use_pk2=True, use_vol0=True)
        assert _record("PK2/Vol0 Fint (rel)", _rel_err(Fint, ref_F)) < _RTOL
        # Physical Green-Lagrange strain in Sim.Strain (TL output convention).
        kin = h.sim.read_kinematics()
        E = 0.5 * (kin[0][0]["F"].T @ kin[0][0]["F"] - np.eye(3))
        assert (
            _record(
                "Sim.Strain vs 0.5(FtF-I) (rel)",
                _rel_err(h.sim.Strain.to_numpy()[0, 0], _voigt_from_sym(E)),
            )
            < _RTOL
        )
        # Cauchy stress in Sim.Stress (the other half of the TL output convention).
        S, _C6, _b, _p, _c = _oracle_response(
            blk,
            np.eye(3),
            kin[0][0]["F"],
            kin[0][0]["F_t"],
            np.eye(3),
            0.0,
        )
        F = kin[0][0]["F"]
        sigma = (F @ S @ F.T) / np.linalg.det(F)
        assert (
            _record(
                "Sim.Stress vs Cauchy (rel)",
                _rel_err(h.sim.Stress.to_numpy()[0, 0], _voigt_from_sym(sigma)),
            )
            < _RTOL
        )

    def test_converged_finite_strain_history_persists_and_archives_across_steps(self):
        """The TL route reads the ARCHIVED history (``be_t0``/``ep_t0``) for both the residual and tangent passes and commits the converged history exactly once per accepted step (no in-Newton history drift)."""
        blk = _block("j2")
        h = _harness("hist_two_step", constit=blk, nelm=1).reset()
        # Host-side sequential integration of the SAME behaviour.
        be_ref, ep_ref = np.eye(3), 0.0
        worst = 0.0
        for F, F_t in ((_F1, np.eye(3)), (_F2, _F1)):
            h.set_F(F, F_t)
            h.force()
            be_dev = _sym_from_voigt(h.sim.be_t.to_numpy()[0, 0])
            ep_dev = float(h.sim.ep_t.to_numpy()[0, 0])
            # Tangent pass must be PURE — no history write AND no refresh of the
            # Sim.Stress / Sim.Strain OUTPUT fields, which are just as much
            # "state the force pass committed" as be_t/ep_t (a caller that dumps
            # output between the residual and tangent passes must see the same
            # numbers either way).
            stress_dev = h.sim.Stress.to_numpy().copy()
            strain_dev = h.sim.Strain.to_numpy().copy()
            h.stiffness()
            assert np.array_equal(_sym_from_voigt(h.sim.be_t.to_numpy()[0, 0]), be_dev), (
                "tangent pass mutated be_t"
            )
            assert float(h.sim.ep_t.to_numpy()[0, 0]) == ep_dev, "tangent pass mutated ep_t"
            assert np.array_equal(h.sim.Stress.to_numpy(), stress_dev), (
                "tangent pass mutated Sim.Stress"
            )
            assert np.array_equal(h.sim.Strain.to_numpy(), strain_dev), (
                "tangent pass mutated Sim.Strain"
            )
            kin = h.sim.read_kinematics()
            _S, _C6, be_new, ep_new, conv = _oracle_response(
                blk, np.eye(3), kin[0][0]["F"], kin[0][0]["F_t"], be_ref, ep_ref
            )
            assert conv == 1
            worst = max(worst, _rel_err(be_dev, be_new), abs(ep_dev - ep_new))
            be_ref, ep_ref = be_new, ep_new
            h.archive()
        assert _record("two-step history (be, ep) (rel)", worst) < _RTOL, f"history drift {worst}"
        assert ep_ref > 0.0

    def test_tl_consistent_tangent_matches_finite_difference_jvp(self):
        """The assembled TL consistent tangent is the true derivative of the TL residual (tangent ACTION consumed from the behaviour, not re-derived in tifem)."""
        blk = _block("j2")
        h = _harness("hist_two_step", constit=blk, nelm=1).reset()
        h.set_F(_F2, _F1)
        h.force()
        K = h.stiffness()[0]
        base_U = h.sim.Udisp.to_numpy().copy()
        rng = np.random.default_rng(20260729)
        v = rng.normal(size=base_U.shape)
        v /= np.linalg.norm(v)
        Kv = (K @ v.reshape(-1)).reshape(base_U.shape)
        eps = 1e-6
        fd = []
        for sgn in (+1.0, -1.0):
            h.sim.Udisp.from_numpy(base_U + sgn * eps * v)
            fd.append(h.force().copy())
        h.sim.Udisp.from_numpy(base_U)
        jvp = (fd[0] - fd[1]) / (2.0 * eps)
        err = _record("K.v vs central-FD JVP (rel)", _rel_err(Kv, jvp))
        assert err < 1e-5, f"K·v vs central-FD JVP relative error {err:.3e}"
        assert np.abs(jvp).max() > 1.0

    # ------------------------------------------------------------------ #
    # Grouping contracts
    # ------------------------------------------------------------------ #
    def test_single_group_grouped_tl_path_is_exact_passthrough(self):
        """A one-group ``GroupedMechanicalOperator`` over the whole mesh gives the ungrouped TL assembly to round-off (the group partition is a no-op)."""
        blk = _block("j2")
        grouped = _harness("grouped_single", constit=blk, nelm=1, group_elems=[0])
        ungrouped = _harness("hist_two_step", constit=blk, nelm=1)
        # Both start from the pristine archive of their own sim; reset to be sure.
        for h in (grouped, ungrouped):
            h.reset()
            h.set_F(_F2, _F1)
            h.integ.Calc_Inner_Force()
            h.integ.Calc_Element_Stiffness()
        assert grouped.integ._grouped is True and ungrouped.integ._grouped is False
        # Not equality: these are two compiled kernels, and the compiler may contract their
        # multiply-adds differently. A missing or doubled contribution is an error of order one.
        for name in ("Force", "Ktangent", "GlobalDiag", "be_t"):
            whole = getattr(ungrouped.sim, name).to_numpy()
            assert np.abs(whole).max() > 0.0, name
            err = _rel_err(getattr(grouped.sim, name).to_numpy(), whole)
            assert _record(f"1-group vs ungrouped {name} (rel)", err) < 1.0e-12, name

    def test_multi_group_tl_accumulation_honors_shared_buffer_contract(self):
        """Two TL groups ACCUMULATE into the shared ``sim.Force``/``out_y``/ ``GlobalDiag`` while the composite performs the SINGLE up-front zero — no sub-operator re-zeroes and wipes its sibling's contribution."""
        composite, whole = _two_group_setup()
        composite.assemble_residual(None, None, None)
        composite.update_operator(None)
        f_grouped = composite.sim.Force.to_numpy().copy()
        d_grouped = composite.sim.GlobalDiag.to_numpy().copy()
        # Idempotence: a second fan must reproduce, not accumulate.
        composite.assemble_residual(None, None, None)
        composite.update_operator(None)
        assert np.array_equal(composite.sim.Force.to_numpy(), f_grouped)
        assert np.array_equal(composite.sim.GlobalDiag.to_numpy(), d_grouped)
        # Same physics as one ungrouped integrator over both elements.
        whole.sim.Force.fill(0.0)
        whole.integ.Calc_Inner_Force()
        whole.integ.Calc_Element_Stiffness()
        assert (
            _record(
                "2-group vs ungrouped Force (rel)",
                _rel_err(f_grouped, whole.sim.Force.to_numpy()),
            )
            < _RTOL
        )
        assert (
            _record(
                "2-group vs ungrouped GlobalDiag (rel)",
                _rel_err(d_grouped, whole.sim.GlobalDiag.to_numpy()),
            )
            < _RTOL
        )
        assert np.abs(f_grouped).max() > 1.0

    def test_apply_precond_runs_over_shared_assembled_global_diag(self):
        """The grouped TL composite's ``apply_precond`` inverts the GLOBALLY assembled ``sim.GlobalDiag`` (summed across every group), not a group-local diagonal, so shared-node DOFs are preconditioned correctly."""
        composite, _whole = _two_group_setup()
        composite.assemble_residual(None, None, None)
        composite.update_operator(None)
        diag = composite.sim.GlobalDiag.to_numpy()
        nnodes = composite.sim.Nnodes
        r = ti.Vector.field(3, ti.f64, shape=(nnodes,))
        z = ti.Vector.field(3, ti.f64, shape=(nnodes,))
        rng = np.random.default_rng(7)
        r_np = rng.normal(size=(nnodes, 3))
        r.from_numpy(r_np)
        composite.apply_precond(r, None, z)
        expected = r_np / np.where(np.abs(diag) < 1e-10, 1e-10, diag)
        # Nodes shared by BOTH groups are the decisive ones.
        shared = _shared_nodes(composite.sim)
        assert len(shared) >= 4
        assert (
            _record(
                "apply_precond at shared nodes (rel)",
                _rel_err(z.to_numpy()[shared], expected[shared]),
            )
            < _RTOL
        )

    def test_disjoint_element_gather_with_independent_constit_param_and_orient_ids(self):
        """The ``ti.static(self._grouped)`` gather assembles ONLY each group's disjoint global elements, with ``constit_param_id`` independent of ``orient_id`` (a shared parameter row under two distinct orientations, and vice versa)."""
        composite, _whole = _two_group_setup(orient_mix=True)
        sim = composite.sim
        composite.assemble_residual(None, None, None)
        # Per-element PK2 vs the (block, orientation) pairing oracle.
        kin = sim.read_kinematics()
        Rs = sim.R_palette.to_numpy()
        oids = sim.orient_id.to_numpy()
        blocks = composite._blocks
        worst = 0.0
        for e in range(sim.NELM):
            S_ref, _C6, _b, _p, _c = _oracle_response(
                blocks[e],
                Rs[int(oids[e])],
                kin[e][0]["F"],
                kin[e][0]["F_t"],
                np.eye(3),
                0.0,
            )
            F = kin[e][0]["F"]
            sigma = (F @ S_ref @ F.T) / np.linalg.det(F)
            worst = max(worst, _rel_err(sim.Stress.to_numpy()[e, 0], _voigt_from_sym(sigma)))
        assert _record("per-element (block, R) pairing (rel)", worst) < _RTOL, (
            f"per-element (block, R) pairing mismatch {worst}"
        )
        # The two orientations really differ, so the pairing is observable.
        assert not np.allclose(Rs[int(oids[0])], Rs[int(oids[1])])
        # No element assembled twice: each group owns a disjoint element set and
        # their union is the whole mesh exactly once.
        owned = np.concatenate(
            [op.integrator._group_elem.to_numpy() for op in composite.group_operators]
        )
        assert sorted(owned.tolist()) == list(range(sim.NELM))

    # ------------------------------------------------------------------ #
    # Ownership boundary (INV-IMP-4)
    # ------------------------------------------------------------------ #
    def test_no_application_level_constitutive_integration_in_tl_route(self):
        """The new TL finite-strain route adds NO return map, yield function, or consistent-tangent derivation to tifem — every constitutive evaluation is a delegation to the registered ticonstit behaviour (INV-IMP-4)."""
        poison = _PoisonBlock()
        h = _Harness(poison, nelm=1)
        h.set_F(_F2, _F1)
        Fint = h.force()
        K = h.stiffness()[0]
        kin = h.sim.read_kinematics()
        # The poisoned behaviour returns a FIXED (P, ∂P/∂F) regardless of input, so
        # the whole TL response is determined by it alone.
        P = poison.P_np()
        A4 = poison.A4_np()
        S_ref, C4_ref = _pk2_and_material_tangent(P, A4, kin[0][0]["F"])
        C6_ref = _pattern2_from_C4(C4_ref)
        ref_F, ref_K = _reference_assemble(kin, lambda e, g, gp: (S_ref, C6_ref))
        assert _record("patched-behaviour Fint (rel)", _rel_err(Fint, ref_F)) < _RTOL
        assert _record("patched-behaviour K (rel)", _rel_err(K, ref_K[0])) < _RTOL
        # And the poisoned answer is nothing like the real material's.
        real = _harness("grouped_single", constit=_block("j2"), nelm=1, group_elems=[0])
        real.set_F(_F2, _F1)
        assert _rel_err(Fint, real.force()) > 1e-3

    # ------------------------------------------------------------------ #
    # Wrong-result / failure detectability
    # ------------------------------------------------------------------ #
    def test_anisotropic_tl_path_does_not_silently_collapse_to_j2(self):
        """The anisotropic (Yld/Hill) finite-strain TL path is genuinely anisotropic end-to-end — an isotropic EVP block silently returned for every criterion would be caught, not masked."""
        j2 = _harness("hist_two_step", constit=_block("j2"), nelm=1)
        hill = _harness("hill", constit=_block("hill"), nelm=1)
        out = []
        for h in (j2, hill):
            h.reset()
            h.set_F(_F2, _F1)
            h.integ.Calc_Inner_Force()
            out.append(h.sim.Force.to_numpy().copy())
        margin = np.abs(out[1] - out[0]).max() / max(np.abs(out[0]).max(), 1e-300)
        _record("Hill-vs-J2 anisotropy margin (larger is better)", margin)
        assert margin >= 0.0079, f"anisotropic TL response collapsed to J2 ({margin:.4%})"

    def test_yld2004_tl_residual_and_tangent_match_the_behaviour_oracle(self):
        """The route's HEADLINE deliverable — an anisotropic ``yld2004_18p`` residual AND tangent assembled through tifem — is correct end-to-end in the lane the CFG guard ACCEPTS (``TI_CFG_OPTIMIZATION=0``)."""
        blk = _block("yld2004")
        h = _harness("yld2004", constit=blk, nelm=1, group_elems=[0]).reset()
        h.set_F(_F2, _F1)
        Fint = h.force()
        K = h.stiffness()[0]
        ref_F, ref_K = _oracle_assembly(h, blk, _F2, _F1)
        assert _record("yld2004 behaviour-oracle Fint (rel)", _rel_err(Fint, ref_F)) < _RTOL
        assert _record("yld2004 behaviour-oracle K (rel)", _rel_err(K, ref_K[0])) < _RTOL
        # Fixed f64 gate still catches WRONG STRUCTURE: a halved shear block
        # (the classic raw-tensorial Voigt factor-2 slip) is orders outside it.
        be0 = _sym_from_voigt(h.sim.be_t0.to_numpy()[0, 0])
        ep0 = float(h.sim.ep_t0.to_numpy()[0, 0])
        shear_half = np.diag([1.0, 1.0, 1.0, 0.5, 0.5, 0.5])

        def _halved_shear(e, gp, gp_kin):
            S, C6, _b, _p, _c = _oracle_response(
                blk, np.eye(3), gp_kin["F"], gp_kin["F_t"], be0, ep0
            )
            return S, C6 @ shear_half

        bad_K = _reference_assemble(h.sim.read_kinematics(), _halved_shear)[1][0]
        assert _rel_err(bad_K, ref_K[0]) > 1e-3, "halved-shear tangent not detectable"
        assert _rel_err(K, bad_K) > 1e-3, "assembled K matches a halved-shear tangent"
        # Non-triviality: a real, plastic, stressed state (a zero/elastic step
        # would make the oracle agreement vacuous).
        assert np.abs(ref_F).max() > 1.0
        assert float(h.sim.ep_t.to_numpy()[0, 0]) > 0.0
        assert np.isfinite(K).all() and np.abs(K).max() > 1.0
        # And the anisotropic criterion is genuinely live: a collapse to J2 (or a
        # near-zero tangent of the CFG-miscompile kind) would not clear the 0.79% margin.
        j2 = _harness("hist_two_step", constit=_block("j2"), nelm=1).reset()
        j2.set_F(_F2, _F1)
        f_j2 = j2.force()
        margin = np.abs(Fint - f_j2).max() / max(np.abs(f_j2).max(), 1e-300)
        _record("Yld2004-vs-J2 anisotropy margin (larger is better)", margin)
        assert margin >= 0.0079, f"yld2004 TL response collapsed to J2 ({margin:.4%})"

        # --- same kernel, NON-IDENTITY orientation ---------------------------
        # ``R_palette`` is runtime data, so flipping it re-runs the SAME compiled
        # Yld kernel through the rotate-in / rotate-out path with a real R. Only
        # the RESIDUAL is cross-gated here: the identity-frame case already
        # pins the tangent algebra at the fixed f64 gate above.
        h.reset()
        h.sim.R_palette[0] = ti.Matrix(_R_z(0.37).tolist())
        try:
            h.set_F(_F2, _F1)
            rot_F = h.force()
            rot_ref, _ = _oracle_assembly(h, blk, _F2, _F1)
            assert (
                _record("yld2004 rotated-orientation Fint (rel)", _rel_err(rot_F, rot_ref)) < _RTOL
            )
            # The rotation genuinely changed the answer (an ignored orientation
            # would reproduce the identity-frame residual exactly).
            assert _rel_err(rot_F, Fint) > 1e-3
        finally:
            h.sim.R_palette[0] = ti.Matrix(np.eye(3).tolist())
            h.reset()

    def test_wrong_pk_measure_or_reference_volume_is_detectable(self):
        """A deliberately wrong TL assembly (Cauchy in place of PK2, or the current-config volume in place of ``Vol0``) is caught by the focused oracle rather than passing within tolerance."""
        blk = _block("j2")
        h = _harness("grouped_single", constit=blk, nelm=1, group_elems=[0]).reset()
        h.set_F(_F2, _F1)
        Fint = h.force()
        good, _ = _oracle_assembly(h, blk, _F2, _F1)
        assert _record("unmutated oracle Fint (rel)", _rel_err(Fint, good)) < _RTOL
        cauchy, _ = _oracle_assembly(h, blk, _F2, _F1, use_pk2=False)
        curvol, _ = _oracle_assembly(h, blk, _F2, _F1, use_vol0=False)
        assert _rel_err(Fint, cauchy) > 1e-3, "Cauchy-for-PK2 mutation not detected"
        assert _rel_err(Fint, curvol) > 1e-3, "current-volume mutation not detected"

    def test_constitutive_failure_propagates_out_of_the_tl_assembly(self):
        """A non-converged / invalid finite-strain behaviour update is PROPAGATED by the TL assembly (fail-loud), never silently absorbed into a plausible-looking stress."""
        blk = _block("j2")
        h = _harness("hist_two_step", constit=blk, nelm=1).reset()
        # Establish a real plastic history first, then archive it.
        h.set_F(_F1, np.eye(3))
        h.force()
        h.archive()
        be_archived = h.sim.be_t0.to_numpy().copy()
        ep_archived = h.sim.ep_t0.to_numpy().copy()
        assert not np.allclose(be_archived[0, 0], [1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
        # Now an INVERTED element (det F < 0) — kinematically inadmissible.
        F_bad = np.diag([-1.0, 1.0, 1.0]) @ _F2
        assert np.linalg.det(F_bad) < 0.0
        with pytest.raises(RuntimeError, match="constitutive update FAILED"):
            h.set_F(F_bad, _F1)
            h.force()
        # Nothing committed: the live history equals its own archive.
        assert np.array_equal(h.sim.be_t.to_numpy(), be_archived)
        assert np.array_equal(h.sim.ep_t.to_numpy(), ep_archived)
        # And the tangent pass refuses too.
        with pytest.raises(RuntimeError, match="constitutive update FAILED"):
            h.stiffness()
        # Restore a usable state for any later shared use of this harness.
        h.set_F(_F1, np.eye(3))

    def test_near_singular_deformation_gradient_commits_nothing_to_any_field(self):
        """A kinematically inadmissible (near-singular) ``F`` leaves EVERY observable field untouched and finite — the tifem-side ``F⁻¹`` of the PK1→PK2 pull-back is taken only behind the behaviour's own admissibility verdict."""
        blk = _block("j2")
        h = _harness("hist_two_step", constit=blk, nelm=1).reset()
        # A real, committed step first, so "unchanged" is a non-trivial claim.
        h.set_F(_F1, np.eye(3))
        h.force()
        h.archive()
        stress_before = h.sim.Stress.to_numpy().copy()
        strain_before = h.sim.Strain.to_numpy().copy()
        be_before = h.sim.be_t.to_numpy().copy()
        ep_before = h.sim.ep_t.to_numpy().copy()
        assert np.abs(stress_before).max() > 0.0
        # Total collapse along x: the nodal displacement is exactly -X_x, so the
        # assembled F has a hard zero column and det F == 0.
        F_sing = np.diag([0.0, 1.0, 1.0])
        with pytest.raises(RuntimeError, match="constitutive update FAILED"):
            h.set_F(F_sing, _F1)
            h.force()
        assert np.array_equal(h.sim.Stress.to_numpy(), stress_before), (
            "Sim.Stress was written for a rejected Gauss point"
        )
        assert np.array_equal(h.sim.Strain.to_numpy(), strain_before), (
            "Sim.Strain was written for a rejected Gauss point"
        )
        assert np.array_equal(h.sim.be_t.to_numpy(), be_before)
        assert np.array_equal(h.sim.ep_t.to_numpy(), ep_before)
        assert np.isfinite(h.sim.Stress.to_numpy()).all()
        assert np.isfinite(h.sim.Strain.to_numpy()).all()
        # The tangent pass refuses identically, and leaves the cached PK2 scratch
        # finite (it is what _tl_contract_kernel would have consumed).
        with pytest.raises(RuntimeError, match="constitutive update FAILED"):
            h.stiffness()
        assert np.isfinite(h.integ._tl_Spk2.to_numpy()).all()
        assert np.isfinite(h.integ._tl_Cmat.to_numpy()).all()
        # Restore a usable state for any later shared use of this harness.
        h.set_F(_F1, np.eye(3))

    def test_isothermal_temperature_is_threaded_into_the_behaviour_state(self):
        """The ABSOLUTE temperature the TL route hands the behaviour's state bundle is the resolved isothermal temperature, not a hardcoded 0 K."""
        echo = _TemperatureEchoBlock()
        cold = _Harness(echo, nelm=1)
        hot = _Harness(echo, nelm=1, temperature=1000.0)
        # Default resolution: the schema's own room temperature, never 0 K.
        assert cold.integ._fs_temperature == _ROUTE_T
        assert hot.integ._fs_temperature == 1000.0
        for h in (cold, hot):
            h.set_F(_F2, _F1)
        f_cold = cold.force()
        f_hot = hot.force()
        # The echo behaviour returns P = T·I, so S = F⁻¹P and the whole assembly
        # is EXACTLY linear in the threaded temperature.
        assert (
            _record(
                "threaded temperature linearity (rel)",
                _rel_err(f_hot, (1000.0 / _ROUTE_T) * f_cold),
            )
            < _RTOL
        )
        # And against an independent numpy assembly of S = T·F⁻¹ (no dependence
        # on the production route at all).
        kin = cold.sim.read_kinematics()
        for h, T in ((cold, _ROUTE_T), (hot, 1000.0)):
            S_ref = T * np.linalg.inv(kin[0][0]["F"])
            ref_F, _ref_K = _reference_assemble(
                kin, lambda e, g, gp, _S=S_ref: (_S, np.zeros((6, 6)))
            )
            assert (
                _record(
                    "threaded temperature vs numpy oracle (rel)",
                    _rel_err(h.sim.Force.to_numpy(), ref_F),
                )
                < _RTOL
            )
        assert np.abs(f_cold).max() > 1.0
        # Host-side resolution from a config: value honoured when thermal physics
        # is OFF, refused when it is ON (the state seam returns no updated
        # temperature, so this route cannot close a thermo-mechanical loop).
        integ = cold.integ
        try:
            integ.Sim.config = _cfg(thermal=_Ns(enabled=False, initial_temperature=350.0))
            assert integ._resolve_isothermal_temperature() == 350.0
            integ.Sim.config = _cfg(thermal=_Ns(enabled=True, initial_temperature=350.0))
            with pytest.raises(NotImplementedError, match="ISOTHERMAL"):
                integ._resolve_isothermal_temperature()
        finally:
            del integ.Sim.config

    def test_route_refuses_default_cfg_optimization_for_a_yld_criterion(self):
        """The finite-strain TL route cannot be armed under the Taichi optimizer configuration in which the fused anisotropic ``dP/dF`` is silently wrong — enforced from SOURCE, for a yld criterion reached through the tifem route, and proven in a DEFAULT-CFG subprocess."""
        ok_default = _run_cfg_canary("1")
        assert ok_default["cfg"][0] is True, f"child was not on default CFG: {ok_default}"
        assert ok_default["armed"] is False, "route armed under default CFG optimization"
        assert "cfg_optimization" in ok_default["error"]
        assert ok_default["error_type"] == "RuntimeError"
        # Positive control: same block, same construction, only the CFG setting
        # differs — so the refusal above is attributable to it alone.
        ok_off = _run_cfg_canary("0")
        assert ok_off["cfg"][0] is False
        assert ok_off["armed"] is True, f"route refused with CFG off: {ok_off}"

    def test_route_refuses_a_non_f64_sim_and_a_degenerate_stub_still_fails_loud(self):
        """The two remaining host-side envelope guards — the route refuses a non-f64 sim (uncertified, see below), and the constitutive-failure counter exists even on a degenerate zero-element integrator so the failure path raises ``RuntimeError`` rather than ``AttributeError``."""
        h = _Harness(_TemperatureEchoBlock(), nelm=1)
        integ = h.integ
        try:
            integ.float_ti = ti.f32
            with pytest.raises(RuntimeError, match=r"ti\.f64 only"):
                integ.enable_finite_strain_state_route()
        finally:
            integ.float_ti = ti.f64
        # Degenerate stub: NELM == 0 / no element, so the (NELM, nGP) TL scratch
        # is correctly skipped — but the failure counter must still be there,
        # because _run_fs_store writes it unconditionally.
        from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
            FiniteStrainMechanicalIntegrator,
        )

        stub = FiniteStrainMechanicalIntegrator(_DegenerateSim())
        assert not hasattr(stub, "_tl_Cmat")
        assert int(stub._tl_fs_status[None]) == 0

    # ------------------------------------------------------------------ #
    # Regression of existing operator selection
    # ------------------------------------------------------------------ #
    def test_operator_factory_regression_existing_tl_and_grouped_selection(self):
        """``FEOperatorFactory.create`` keeps returning the historical operator for every existing config (small-strain, TL EVP, PF, GTN, explicit-dynamic) and only the new finite-strain TL config reaches the new route."""
        from tifem.FE_integrators.FE_integrator_Disp_Elastic import (
            MechanicalIntegrator as ElasticIntegrator,
        )
        from tifem.FE_integrators.FE_integrator_Disp_GTN import (
            MechanicalIntegrator as GTNIntegrator,
        )
        from tifem.FE_integrators.FE_integrator_Disp_PF_Plastic import (
            MechanicalPFIntegrator as PFPlasticIntegrator,
        )
        from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
            FiniteStrainMechanicalIntegrator as FiniteStrainIntegrator,
        )
        from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
            MechanicalIntegrator as PlasticIntegrator,
        )
        from tifem.FE_integrators.FE_integrator_Vpf import ViscoplasticPFIntegrator
        from tifem.Sim_managers.factories import operator_factory as OF

        cases = {
            "small_strain_evp": (_cfg(plastic=True), "disp", PlasticIntegrator),
            "tl_evp": (
                _cfg(plastic=True, formulation="total_lagrangian"),
                "disp",
                PlasticIntegrator,
            ),
            "elastic": (_cfg(), "disp", ElasticIntegrator),
            "pf_plastic": (_cfg(plastic=True, pf=True), "disp_pf", PFPlasticIntegrator),
            "gtn": (_cfg(plastic=True, gtn=True), "disp_gtn", GTNIntegrator),
            "explicit_vpf": (
                _cfg(plastic=True, pf=True, analysis="explicit_dynamic"),
                "vpf",
                ViscoplasticPFIntegrator,
            ),
            "finite_strain_j2_hist": (
                _cfg(he_model="log_strain_j2", formulation="total_lagrangian"),
                "disp",
                ElasticIntegrator,
            ),
        }
        for name, (cfg, key, cls) in cases.items():
            assert OF._select_integrator_class(cfg) == key, name
            assert OF._import_integrator(key, cfg) is cls, name
        # The ONLY config that reaches the new route.
        fs_cfg = _cfg(he_model="log_strain_associative", formulation="total_lagrangian")
        assert OF._select_integrator_class(fs_cfg) == "disp"
        assert OF._import_integrator("disp", fs_cfg) is FiniteStrainIntegrator
        assert issubclass(FiniteStrainIntegrator, PlasticIntegrator)
        # ...and the LIMIT of that routing. The ``fs_state`` gate keys off
        # ``hasattr(integrator_cls, "enable_finite_strain_state_route")``, which
        # ONLY the "disp"-key class carries. A ``log_strain_associative`` material
        # combined with phase-field / GTN / explicit-dynamic+PF selects a
        # different key and gets no finite-strain diagnostic. Pinned so that
        # closing or widening the route cannot happen silently.
        for key, cfg_extra in (
            ("disp_pf", {"pf": True}),
            ("disp_gtn", {"gtn": True}),
            ("vpf", {"pf": True, "analysis": "explicit_dynamic"}),
        ):
            cfg_other = _cfg(
                he_model="log_strain_associative",
                formulation="total_lagrangian",
                **cfg_extra,
            )
            assert OF._select_integrator_class(cfg_other) == key
            other_cls = OF._import_integrator(key, cfg_other)
            assert not hasattr(other_cls, "enable_finite_strain_state_route"), (
                f"{key} now carries the arming seam; update the fs_state comment "
                "in operator_factory.create and this assertion"
            )
        # Seam discrimination: the brick must NOT be routed to the oriented-history
        # four-tuple seam (whose ``eval_pk2`` returns a 6×6, not an R4).
        blk = _block("j2")
        assert OF._constit_has_finite_strain_state(blk) is True
        assert OF._constit_has_finite_strain_history(blk) is False
        from ticonstit.LogStrainJ2 import LogStrainJ2

        j2law = LogStrainJ2(K=_K, mu=_MU, H=25.0, tauy0=8.0, stress_measure="pk2")
        assert OF._constit_has_finite_strain_history(j2law) is True
        assert OF._constit_has_finite_strain_state(j2law) is False
        # Grouped auto-selection fires for the finite-strain TL config only.
        from tifem.fe_operators.adapters import MechanicalOperatorPartial

        sim_fs = _harness("grouped_single", constit=blk, nelm=1, group_elems=[0]).sim
        ops = OF.FEOperatorFactory.create(fs_cfg, _GroupedSimView(sim_fs, blk))
        assert isinstance(ops["mechanical"], OF.GroupedMechanicalOperator)
        ops_legacy = OF.FEOperatorFactory.create(
            _cfg(plastic=True, formulation="total_lagrangian"),
            _GroupedSimView(sim_fs, blk, constit=_evp_constit()),
        )
        assert isinstance(ops_legacy["mechanical"], MechanicalOperatorPartial)
        # ---- dynamics accepted (mass fan-out landed); remaining refusals stay ----
        # (a) Dynamic analysis: grouped registered finite-strain operators expose
        #     GroupedMechanicalOperator.compute_lumped_mass, so the factory
        #     selects the grouped operator for explicit/implicit dynamics.
        for analysis in ("explicit_dynamic", "implicit_dynamic"):
            ops_dyn = OF.FEOperatorFactory.create(
                _cfg(
                    he_model="log_strain_associative",
                    formulation="total_lagrangian",
                    analysis=analysis,
                ),
                _GroupedSimView(sim_fs, blk),
            )
            assert isinstance(ops_dyn["mechanical"], OF.GroupedMechanicalOperator)
            assert callable(ops_dyn["mechanical"].compute_lumped_mass)
        # (b) Thermo-mechanical coupling: the state seam returns no updated
        #     temperature, so the route is isothermal by construction.
        with pytest.raises(NotImplementedError, match="ISOTHERMAL"):
            OF.FEOperatorFactory.create(
                _cfg(
                    he_model="log_strain_associative",
                    formulation="total_lagrangian",
                    thermal=_Ns(enabled=True, initial_temperature=800.0),
                ),
                _GroupedSimView(sim_fs, blk),
            )
        # (c) Element dump: collected through operator.integrator (absent on the
        #     composite) and refreshed through the COROTATIONAL _tl_store_cmat
        #     kernel, which drives an interface the brick does not implement — so
        #     it is refused on BOTH the grouped and the ungrouped fs branch.
        for sim_view in (
            _GroupedSimView(sim_fs, blk),
            _GroupedSimView(sim_fs, blk, groups=()),
        ):
            with pytest.raises(NotImplementedError, match="element_dump"):
                OF.FEOperatorFactory.create(
                    _cfg(
                        he_model="log_strain_associative",
                        formulation="total_lagrangian",
                        element_dump=_Ns(enabled=True, tangent_kind="algorithmic"),
                    ),
                    sim_view,
                )
        # A disabled thermal block is still honoured as the isothermal temperature.
        assert (
            OF._isothermal_route_temperature(
                _cfg(thermal=_Ns(enabled=False, initial_temperature=350.0))
            )
            == 350.0
        )
        assert OF._isothermal_route_temperature(_cfg()) is None


# ---------------------------------------------------------------------------
# Support: poisoned behaviour, temperature echo, EVP material, config stubs
# ---------------------------------------------------------------------------
@ti.data_oriented
class _PoisonBlock:
    """A stand-in exposing the finite-strain state seam that returns a FIXED response.

    Satisfies the exact duck-type the integrator consumes (``state_type``,
    ``eval_pk1_state_diagnostics``, ``_pk2_from_pk1``, ``criterion``,
    ``criterion_params``, ``float_ti``) and computes NO constitutive physics — so if the TL route
    contained any local stress update, the assembled residual/tangent would NOT
    equal the assembly of this fixed response.
    """

    requires_history = True
    float_ti = ti.f64

    _P = np.array([[3.0, 0.7, -0.4], [0.5, -2.0, 0.9], [-0.3, 0.2, 1.5]])

    def __init__(self):
        self.criterion = None
        # Scalar criterion row the route reads; its value is never used here.
        self.criterion_params = ti.field(ti.f64, shape=())
        m3 = ti.types.matrix(3, 3, ti.f64)
        self.state_type = ti.types.struct(
            F=m3,
            F_t=m3,
            be_t=m3,
            ep_t=ti.f64,
            dt=ti.f64,
            temperature=ti.f64,
            yield_scale=ti.f64,
        )
        rng = np.random.default_rng(11)
        self._A4 = rng.normal(scale=5.0, size=(3, 3, 3, 3))
        self._P_list = self._P.tolist()
        self._A4_list = self._A4.reshape(-1).tolist()

    def P_np(self):
        return self._P.copy()

    def A4_np(self):
        return self._A4.copy()

    @ti.func
    def eval_pk1_state_diagnostics(self, state: ti.template(), params):
        # Compile-time constants built from host lists — no arithmetic at all.
        P = ti.Matrix(ti.static(self._P_list), ti.f64)
        A = R4(ti.static(self._A4_list))
        return P, A, state.be_t, state.ep_t, P, 0.0, 1, 1, 0

    @ti.func
    def _pk2_from_pk1(self, P, dPdF, Finv):
        S = Finv @ P
        dSdF = R4(0.0)
        for i, j, k, l in ti.ndrange(3, 3, 3, 3):
            s = 0.0
            for m in ti.static(range(3)):
                s += Finv[i, m] * dPdF[_idx(m, j, k, l)]
            dSdF[_idx(i, j, k, l)] = s - Finv[i, k] * S[l, j]
        return S, dSdF


@ti.data_oriented
class _TemperatureEchoBlock:
    """State-seam stand-in whose PK1 IS the temperature it was handed.

    ``P = T·I`` and ``∂P/∂F = 0``, so the assembled TL residual is exactly
    ``T``-proportional and any temperature the route threads is directly
    observable in nodal forces. Computes no constitutive physics whatsoever, so
    it cannot hide a wrong temperature behind a return map.
    """

    requires_history = True
    float_ti = ti.f64

    def __init__(self):
        self.criterion = None
        # Scalar criterion row the route reads; its value is never used here.
        self.criterion_params = ti.field(ti.f64, shape=())
        m3 = ti.types.matrix(3, 3, ti.f64)
        self.state_type = ti.types.struct(
            F=m3,
            F_t=m3,
            be_t=m3,
            ep_t=ti.f64,
            dt=ti.f64,
            temperature=ti.f64,
            yield_scale=ti.f64,
        )

    @ti.func
    def eval_pk1_state_diagnostics(self, state: ti.template(), params):
        P = ti.Matrix.identity(ti.f64, 3) * state.temperature
        A = R4(0.0)
        return P, A, state.be_t, state.ep_t, P, 0.0, 1, 1, 0

    @ti.func
    def _pk2_from_pk1(self, P, dPdF, Finv):
        S = Finv @ P
        dSdF = R4(0.0)
        return S, dSdF


class _DegenerateSim:
    """Zero-element sim stub: enough for construction, nothing to assemble."""

    dim = 3
    default_fp = ti.f64
    NELM = 0
    nverts = 8
    element = None


# --- default-CFG canary child -------------------------------------------------
# Executed in a SUBPROCESS because the Taichi optimizer configuration is frozen
# at ``ti.init`` and this module deliberately initialises with
# ``TI_CFG_OPTIMIZATION=0``. The child re-imports THIS module, initialises
# Taichi itself (``ti.init`` honours the inherited environment), builds a log_strain_associative +
# yld2004_18p material through the shipping table bridge, and tries to arm the
# tifem finite-strain TL route on it. No kernel of that route is ever compiled:
# the host-side guard decides before any JIT.
_CFG_CANARY = """
import importlib.util, json, sys

spec = importlib.util.spec_from_file_location("tl_fs_cfg_canary", {test_file!r})
mod = importlib.util.module_from_spec(spec)
sys.modules["tl_fs_cfg_canary"] = mod
spec.loader.exec_module(mod)

import taichi as ti
from taichi.lang import impl

ti.init(arch=ti.cpu, default_fp=ti.f64, log_level=ti.WARN)

cfg = impl.current_cfg()
out = {{
    "cfg": [bool(cfg.cfg_optimization), bool(cfg.advanced_optimization), int(cfg.opt_level)],
    "armed": False,
    "error": "",
    "error_type": "",
}}
try:
    mod._Harness(mod._block("yld2004"), nelm=1)
    out["armed"] = True
except Exception as exc:
    out["error"] = str(exc)
    out["error_type"] = type(exc).__name__
print("TL_FS_CANARY " + json.dumps(out))
"""


def _run_cfg_canary(ti_cfg_optimization):
    """Run the arming canary in a child process with an explicit CFG setting."""
    env = dict(os.environ)
    # The child must see Taichi's own defaults for the other optimizer knobs: the fast
    # cluster lane exports TI_ADVANCED_OPTIMIZATION=0, under which cfg=1 is a SAFE lane
    # (_require_safe_cfg_optimization refuses only cfg=1 AND adv=1 AND opt_level>=1).
    for knob in ("TI_ADVANCED_OPTIMIZATION", "TI_OPT_LEVEL"):
        env.pop(knob, None)
    env["TI_CFG_OPTIMIZATION"] = ti_cfg_optimization
    proc = subprocess.run(
        [sys.executable, "-c", _CFG_CANARY.format(test_file=str(Path(__file__).resolve()))],
        capture_output=True,
        text=True,
        cwd=_REPO,
        env=env,
        check=False,
    )
    marker = [ln for ln in proc.stdout.splitlines() if ln.startswith("TL_FS_CANARY ")]
    if not marker:
        pytest.fail(
            "CFG canary child produced no result "
            f"(rc={proc.returncode})\nstdout:\n{proc.stdout[-2000:]}\n"
            f"stderr:\n{proc.stderr[-2000:]}"
        )
    return json.loads(marker[-1][len("TL_FS_CANARY ") :])


_EVP_CACHE: list = []


def _evp_constit():
    """A shipping isotropic EVP (rate-form CPP) material for the legacy TL route."""
    if not _EVP_CACHE:
        from ticonstit.Mat_Obj_builder import build_material

        _EVP_CACHE.append(
            build_material(
                {
                    "id": 1,
                    "type": "VoceHardening",
                    "Elastic": {"model": "isotropic", "E": 210.0, "nu": 0.3, "rho": 7.8},
                    "Plastic": {
                        "sigma0": 8.0,
                        "Q_inf": 4.0,
                        "b": 10.0,
                        "m": 0.0,
                        "edot0": 1.0,
                        "alpha": 0.0,
                        "T_ref": 293.0,
                    },
                    "Thermal": {
                        "thermal_expansion": 0.0,
                        "specific_heat": 460.0,
                        "QT_factor": 0.0,
                    },
                }
            )
        )
    return _EVP_CACHE[0]


def _R_z(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


_TWO_GROUP: dict[str, tuple] = {}


def _two_group_setup(*, orient_mix=False):
    """Build a 2-element mesh with a 2-group composite + an ungrouped twin.

    ``orient_mix=False``: both elements share the identity orientation and the
    SAME block, so the composite must reproduce the ungrouped assembly exactly.
    ``orient_mix=True``: element 0 keeps the identity orientation and element 1
    carries a genuine rotation, with a DISTINCT block per group — the
    ``constit_param_id`` ⟂ ``orient_id`` pairing probe.
    """
    key = "mix" if orient_mix else "same"
    if key in _TWO_GROUP:
        composite, whole = _TWO_GROUP[key]
        _reset_two_group(composite, whole)
        return composite, whole

    from tifem.Elements import Element
    from tifem.FE_integrators.FE_integrator_Disp_Plastic import (
        FiniteStrainMechanicalIntegrator,
    )
    from tifem.Ref_elements import Hexahedron8R
    from tifem.Sim_managers.factories.operator_factory import (
        GroupedMechanicalOperator,
        _GroupMechanicalSubOperator,
    )

    if orient_mix:
        R_palette = (np.eye(3), _R_z(0.6))
        oids = (0, 1)
        blocks = [_block("j2"), _block("hill")]
    else:
        R_palette = (np.eye(3),)
        oids = (0, 0)
        blocks = [_block("j2"), _block("j2")]

    ref = Hexahedron8R(reducedI=True, ti_type=ti.f64)
    element = Element(ref)
    ICON, Xpos = _make_mesh(2)
    sim = _SimStub(element, ref, ICON, Xpos, R_palette, oids)
    sim.Constit = blocks[0]
    sub_ops = []
    for e, blk in enumerate(blocks):
        integ = FiniteStrainMechanicalIntegrator(sim)
        integ._formulation = "total_lagrangian"
        integ._geometric_stiffness = True
        integ.set_constitutive_group(blk, [e])
        integ.enable_finite_strain_state_route()
        sub_ops.append(_GroupMechanicalSubOperator(sim, integ))
    composite = GroupedMechanicalOperator(sub_ops, sim=sim)
    composite.sim = sim
    composite._blocks = blocks
    composite.X = Xpos

    whole = None
    if not orient_mix:
        whole = _Harness(blocks[0], nelm=2)
    _TWO_GROUP[key] = (composite, whole)
    _reset_two_group(composite, whole)
    return composite, whole


def _reset_two_group(composite, whole):
    """Set the same homogeneous two-step deformation on both meshes and reset history."""
    for sim, X in (
        (composite.sim, composite.X),
        *([(whole.sim, whole.X)] if whole is not None else []),
    ):
        for n in range(X.shape[0]):
            sim.Udisp[n] = ti.Vector(((_F2 - np.eye(3)) @ X[n]).tolist())
            sim.Udisp0[n] = ti.Vector(((_F1 - np.eye(3)) @ X[n]).tolist())
        sim.be_t0.from_numpy(np.tile([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], (sim.NELM, sim._nGP, 1)))
        sim.ep_t0.fill(0.0)
        sim.Force.fill(0.0)
        sim.GlobalDiag.fill(0.0)


def _shared_nodes(sim):
    icon = sim._icon
    counts = {}
    for e in range(icon.shape[0]):
        for v in icon[e]:
            counts[int(v)] = counts.get(int(v), 0) + 1
    return [n for n, c in counts.items() if c > 1]


class _Ns(types.SimpleNamespace):
    pass


def _cfg(
    *,
    plastic=False,
    pf=False,
    gtn=False,
    he_model=None,
    formulation="small_strain",
    analysis="quasi_static",
    thermal=None,
    element_dump=None,
):
    """A duck-typed SimConfig stub carrying only what the factory predicates read."""
    mat = _Ns(id=1, Plastic=_Ns(type="JohnsonCook") if plastic else None, HyperElastic=None)
    if he_model is not None:
        mat = _Ns(id=1, Plastic=None, HyperElastic=_Ns(model=he_model))
    damage = None
    if pf:
        damage = _Ns(
            enabled=True,
            model="phase_field",
            pf_type="spall",
            solver_approach="history",
            initial_damage=None,
            pf_coupling="decoupled",
        )
    if gtn:
        damage = _Ns(enabled=True, model="gtn", gp_failure_fraction=0.45, ramp_window=50)
    return _Ns(
        materials=[mat],
        # The route selector reads mesh.element_type first to pick mesh-selected elements.
        mesh=_Ns(
            element_type="hex8", integration="full", hourglass_control="none", volumetric="standard"
        ),
        physics=_Ns(
            mechanics=_Ns(
                enabled=True,
                formulation=formulation,
                analysis_type=analysis,
                geometric_stiffness=True,
                tl_tangent="symmetric",
                eigenstrains=[],
            ),
            damage=damage,
            thermal=thermal,
        ),
        output=_Ns(element_dump=element_dump),
    )


class _GroupedSimView:
    """Thin view exposing the attributes ``FEOperatorFactory.create`` reads.

    Wraps a live ``_SimStub`` so the factory can construct real integrators
    against real fields, while ``_constitutive_groups`` is supplied explicitly.
    """

    def __init__(self, sim, block, constit=None, groups=None):
        self._sim = sim
        self.Constit = constit if constit is not None else block
        self._constitutive_groups = (
            [
                _Ns(
                    constitutive=self.Constit,
                    element_ids=np.arange(sim.NELM),
                    param_rows=({"id": 1},),
                    signature=None,
                )
            ]
            if groups is None
            else list(groups)
        )

    def __getattr__(self, name):
        return getattr(self._sim, name)


def _write_grouped_registered_fixture(tmp_path, *, reverse):
    import yaml

    connectivity, coordinates = _make_mesh(2)
    mesh_path = tmp_path / "registered_owners.inp"
    lines = ["*HEADING", "two registered finite-strain owners", "*NODE"]
    lines.extend(f"{node}, {x}, {y}, {z}" for node, (x, y, z) in enumerate(coordinates, 1))
    lines.append("*ELEMENT, TYPE=C3D8")
    for element, nodes in enumerate(connectivity, 1):
        lines.append(", ".join(map(str, (element, *(nodes + 1)))))
    lines.extend(("*ELSET, ELSET=7", "1", "*ELSET, ELSET=101", "2"))
    for node in range(1, len(coordinates) + 1):
        lines.extend((f"*NSET, NSET=node_{node}", str(node)))
    mesh_path.write_text("\n".join(lines) + "\n")

    u1 = coordinates @ (_F1 - np.eye(3)).T
    u2 = coordinates @ (_F2 - np.eye(3)).T
    bad = u2.copy()
    right_nodes = np.setdiff1d(connectivity[1], connectivity[0])
    interface_x = coordinates[np.intersect1d(*connectivity), 0].max()
    bad[right_nodes, 0] -= 2.0 * (coordinates[right_nodes, 0] - interface_x)
    bcs = [
        {
            "field": "displacement",
            "region": f"node_{node + 1}",
            "components": [component],
            "value": {
                "type": "tabular",
                "table": [
                    [0.0, 0.0],
                    [0.1, float(u1[node, c])],
                    [0.2, float(u2[node, c])],
                    [0.3, float(bad[node, c])],
                ],
            },
        }
        for node in range(len(coordinates))
        for c, component in enumerate("xyz")
    ]
    materials = [
        {
            "id": material_id,
            "regions": [material_id],
            "type": "HyperElastic",
            "Elastic": {
                "E": 9 * _K * _MU / (3 * _K + _MU),
                "nu": (3 * _K - 2 * _MU) / (2 * (3 * _K + _MU)),
                "rho": 7800.0,
            },
            "HyperElastic": {
                "model": "log_strain_associative",
                "K": _K,
                "mu": _MU,
                "Plastic": {**_PLASTIC_CARD, "sigma0": sigma0},
                "Criterion": {"model": "j2"},
                "max_iter": 60,
                "line_search_steps": 30,
                "rel_tol": 1e-14,
                "abs_tol": 1e-14,
            },
        }
        for material_id, sigma0 in ((7, 8.0), (101, 13.0))
    ]
    if reverse:
        materials.reverse()
    raw = {
        "name": "grouped_registered_state",
        "mesh": {"file": str(mesh_path), "element_type": "hex8", "integration": "full"},
        "physics": {
            "mechanics": {"analysis_type": "quasi_static", "formulation": "total_lagrangian"}
        },
        "materials": materials,
        "boundary_conditions": {"dirichlet": bcs},
        "solver": {
            "time": {
                "total": 0.3,
                "dt": 0.1,
                "cutback": {"enabled": True, "max_cuts": 1, "dt_min": 0.1},
            },
            "mechanical": {"type": "newton_krylov", "load_predictor": "none"},
        },
        "output": {"directory": str(tmp_path / "out"), "fields": [], "format": "npz"},
        "restart": {"checkpoint_frequency": 0},
    }
    config_path = tmp_path / "registered_owners.yaml"
    config_path.write_text(yaml.safe_dump(raw))
    return config_path, right_nodes


@pytest.mark.parametrize("option", ["predictor", "orientation", "solver"])
def test_grouped_registered_rows_refuse_outside_supported_route(tmp_path, option):
    import yaml

    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    config, _ = _write_grouped_registered_fixture(tmp_path, reverse=False)
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    if option == "predictor":
        raw["solver"]["mechanical"]["load_predictor"] = "tangent"
        expected = "load_predictor='none'"
    elif option == "solver":
        raw["solver"]["mechanical"]["type"] = "newton_raphson"
        expected = "solver.mechanical.type='newton_krylov'"
    else:
        raw["materials"][1]["orientation"] = {
            "palette": [{"input_form": "axis_angle", "axis": [0, 0, 1], "angle": 0.25}],
            "assignments": [{"orient_id": 0, "regions": [101]}],
        }
        expected = "identity orientation"
    config.write_text(yaml.safe_dump(raw))
    with pytest.raises(RuntimeError, match=expected):
        UnifiedSimManager(config_path=config)


def test_grouped_registered_rows_follow_their_owners_and_rollback(
    tmp_path, monkeypatch, record_property
):
    from taichi.lang.field import ScalarField

    from tifem.Sim_managers.factories import operator_factory
    from tifem.Sim_managers.strategies.base import CutbackBudgetExhausted, _StateSnapshot
    from tifem.Sim_managers.unified_manager import UnifiedSimManager

    config, right_nodes = _write_grouped_registered_fixture(tmp_path, reverse=True)
    manager = UnifiedSimManager(config_path=config)
    strategy = manager.strategy
    strategy.initialize()
    op = manager.components.fe_operators["mechanical"]
    assert isinstance(op, operator_factory.GroupedMechanicalOperator)
    assert [material.id for material in manager.config.materials] == [101, 7]
    (signature_group,) = manager._constitutive_groups
    assert {row["id"] for row in signature_group.param_rows} == {7, 101}
    integrators = {
        int(sub.integrator._group_elem_host[0]): sub.integrator for sub in op.group_operators
    }
    assert len(integrators) == 2
    assert integrators[0]._constit is manager._materials[7]
    assert integrators[1]._constit is manager._materials[101]
    assert integrators[0]._tl_Cmat is integrators[1]._tl_Cmat
    assert integrators[0]._tl_Spk2 is integrators[1]._tl_Spk2
    assert manager.element.nGP == 8
    np.testing.assert_array_equal(manager.orient_id.to_numpy(), 0)
    np.testing.assert_array_equal(manager.R_palette.to_numpy()[0], np.eye(3))
    mask = op.bc_context.get_constraints("displacement").mask
    np.testing.assert_array_equal(mask.to_numpy(), 1)

    material_ids = [manager.config.materials[int(i)].id for i in manager.domain_manager.mat_id_orig]
    assert material_ids == [7, 101]

    flags = tuple(op.trial_state_fields().values())
    assert len(flags) == 2
    assert {id(flag) for flag in flags} == {
        id(integrator._tl_fs_status) for integrator in integrators.values()
    }
    observed_status_reads = []
    observed_status_writes = []
    scalar_read, scalar_write = ScalarField.__getitem__, ScalarField.__setitem__
    status_accumulator = manager.components.solvers.nonlinear.dot_acc

    def track_read(field, key):
        if any(field is flag for flag in flags):
            pytest.fail("A finite-strain group accessed its own failure field on the host")
        if field is status_accumulator:
            observed_status_reads.append(field)
        return scalar_read(field, key)

    def track_write(field, key, value):
        if any(field is flag for flag in flags):
            observed_status_writes.append(field)
        return scalar_write(field, key, value)

    monkeypatch.setattr(ScalarField, "__getitem__", track_read)
    monkeypatch.setattr(ScalarField, "__setitem__", track_write)
    histories = {material_id: (np.eye(3), 0.0) for material_id in material_ids}
    F_prev = np.eye(3)
    for time, F in ((0.1, _F1), (0.2, _F2)):
        result = strategy._advance()
        assert result.converged and result.time == pytest.approx(time)
        assert result.metadata["cutback"]["cuts"] == 0
        strategy._time = result.time
        strains = manager.Strain.to_numpy()
        stresses = manager.Stress.to_numpy()
        be = manager.be_t.to_numpy()
        ep = manager.ep_t.to_numpy()
        np.testing.assert_array_equal(be, manager.be_t0.to_numpy())
        np.testing.assert_array_equal(ep, manager.ep_t0.to_numpy())
        strain_oracle = _voigt_from_sym(0.5 * (F.T @ F - np.eye(3)))
        for element, material_id in enumerate(material_ids):
            history = histories[material_id]
            oracle = _probe(manager._materials[material_id])(F, F_prev, *history)
            assert oracle["converged"] == 1
            expected_stress = _voigt_from_sym(oracle["P"] @ F.T / np.linalg.det(F))
            np.testing.assert_allclose(
                strains[element],
                np.broadcast_to(strain_oracle, strains[element].shape),
                rtol=_RTOL,
                atol=1e-12,
            )
            np.testing.assert_allclose(
                stresses[element],
                np.broadcast_to(expected_stress, stresses[element].shape),
                rtol=_RTOL,
                atol=1e-10,
            )
            np.testing.assert_allclose(
                be[element],
                np.broadcast_to(_voigt_from_sym(oracle["be"]), be[element].shape),
                rtol=_RTOL,
                atol=1e-12,
            )
            np.testing.assert_allclose(ep[element], oracle["ep"], rtol=_RTOL, atol=1e-12)
            histories[material_id] = oracle["be"], oracle["ep"]
        assert np.linalg.norm(stresses[0] - stresses[1]) > 1.0
        F_prev = F

    state_fields = ("Displacement", "Stress", "Strain", "be_t", "be_t0", "ep_t", "ep_t0")
    accepted = {name: getattr(manager, name).to_numpy() for name in state_fields}
    old_tangent = manager.Ktangent.to_numpy()
    assert np.isfinite(old_tangent).all() and np.linalg.norm(old_tangent[1]) > 1.0
    force_before_projection = []
    assemble_residual = op.assemble_residual

    def observe_force(*args):
        assemble_residual(*args)
        force_before_projection.append(manager.Force.to_numpy())

    restored = []
    restore = _StateSnapshot.restore

    def inspect_failed_trial(snapshot):
        assert scalar_read(integrators[0]._tl_fs_status, None) == 0
        assert scalar_read(integrators[1]._tl_fs_status, None) > 0
        np.testing.assert_array_equal(manager.Ktangent.to_numpy()[1], old_tangent[1])
        np.testing.assert_array_equal(integrators[1]._tl_Cmat.to_numpy()[1], 0.0)
        np.testing.assert_array_equal(integrators[1]._tl_Spk2.to_numpy()[1], 0.0)
        restore(snapshot)
        restored.append(True)

    with monkeypatch.context() as failure:
        failure.setattr(op, "assemble_residual", observe_force)
        failure.setattr(_StateSnapshot, "restore", inspect_failed_trial)
        with pytest.raises(CutbackBudgetExhausted, match="return map failed in material group"):
            strategy._advance()
    assert restored == [True]
    assert strategy._time == pytest.approx(0.2)
    assert len(force_before_projection) == 1
    np.testing.assert_array_equal(force_before_projection[0][right_nodes], 0.0)
    assert np.linalg.norm(force_before_projection[0]) > 1.0
    for name, previous in accepted.items():
        np.testing.assert_array_equal(getattr(manager, name).to_numpy(), previous)
    assert len(observed_status_reads) == 3
    assert observed_status_writes == []
    assert all(scalar_read(flag, None) == 0 for flag in flags)
    record_property("checked_norm_reads", len(observed_status_reads))
    record_property("group_status_host_writes", len(observed_status_writes))
