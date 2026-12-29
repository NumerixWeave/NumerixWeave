"""Programmatic DCB/MMB cohesive rig: bulk HEX8 integrator, body builder, QS strategy.

No ``from __future__ import annotations``: it stringifies the ``ti.template()``
kernel annotations Taichi parses.
"""

import tempfile

import numpy as np
import taichi as ti

from ticonstit.Cohesive import CohesiveLaw
from tifem.bc_loads.constraints import DirichletNodesVector
from tifem.Elements.CohesiveInterface import CohesiveInterface
from tifem.fe_operators.adapters import MechanicalOperatorPartial
from tifem.Ref_elements.face_elements import FaceQuad4
from tifem.Sim_managers.strategies.quasi_static import QuasiStaticStrategy
from tifem.Sim_managers.time_step import SimTimeStep


# ==============================================================================
# Material parameters (the proven cohesive-phase probe set — a VALID bilinear
# triangle: delta_nf = 2 G_Ic / sigma_n > delta_n0 = sigma_n / K_n requires
# K_n > sigma_n^2 / (2 G_Ic) ~ 1.6e13, so the stiff K_n = 1e14 penalty keeps the
# triangle valid.  Softening K_n would invert the triangle and zero the traction
# — the bilinear-triangle trap.  Conditioning is instead handled by matching the
# bulk modulus to the penalty scale and by the cohesive-diagonal preconditioner).
# ==============================================================================
def cohesive_params() -> dict[str, float]:
    return {
        "sigma_n": 30.0e6,  # Pa  (mode-I strength)
        "sigma_s": 60.0e6,  # Pa  (mode-II strength)
        "G_Ic": 280.0,  # J/m^2 (mode-I toughness)
        "G_IIc": 800.0,  # J/m^2 (mode-II toughness)
        "K_n": 1.0e14,  # Pa/m (normal penalty)
        "K_s": 1.0e14,  # Pa/m (shear penalty)
        "bk_eta": 1.45,  # Benzeggagh-Kenane exponent
        "eta_visc": 0.0,  # rate-independent
    }


# Bulk modulus chosen comparable to the cohesive penalty so the assembled tangent
# stays solvable (conditioning lever, handoff note).  nu = 0 makes the two DCB
# arms behave like independent Euler-Bernoulli beams, the cleanest LEFM comparison.
BULK_E = 1.0e13  # Pa (Young)
_BULK_NU = 0.0


def _bulk_lame(E: float, nu: float) -> tuple[float, float]:
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    return lam, mu


def _voigt_C(E: float, nu: float) -> np.ndarray:
    """Isotropic linear-elastic 6x6 Voigt stiffness (engineering shear gamma)."""
    lam, mu = _bulk_lame(E, nu)
    C = np.zeros((6, 6), dtype=np.float64)
    C[:3, :3] = lam
    for i in range(3):
        C[i, i] += 2.0 * mu
    for i in range(3, 6):
        C[i, i] = mu  # engineering-shear B -> shear modulus mu (not 2 mu)
    return C


def _hex8_dN(xi: float, eta: float, zeta: float) -> np.ndarray:
    """HEX8 shape-function derivatives d N_a / d(xi,eta,zeta) -> (8,3), VTK order."""
    s = np.array(
        [
            [-1, -1, -1],
            [+1, -1, -1],
            [+1, +1, -1],
            [-1, +1, -1],
            [-1, -1, +1],
            [+1, -1, +1],
            [+1, +1, +1],
            [-1, +1, +1],
        ],
        dtype=np.float64,
    )
    dN = np.zeros((8, 3), dtype=np.float64)
    for a in range(8):
        sx, sy, sz = s[a]
        dN[a, 0] = 0.125 * sx * (1 + sy * eta) * (1 + sz * zeta)
        dN[a, 1] = 0.125 * (1 + sx * xi) * sy * (1 + sz * zeta)
        dN[a, 2] = 0.125 * (1 + sx * xi) * (1 + sy * eta) * sz
    return dN


# 2x2x2 Gauss points (full integration — gives the DCB arms a real bending
# stiffness; a 1-point rule leaves the bending mode an hourglass zero-energy mode,
# so a slender DCB arm would have NO bending stiffness and carry no load).
_GW = 1.0 / np.sqrt(3.0)
_GAUSS8 = np.array(
    [[sx * _GW, sy * _GW, sz * _GW] for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)],
    dtype=np.float64,
)
_DN_GAUSS8 = np.stack([_hex8_dN(*gp) for gp in _GAUSS8], axis=0)  # (8gp, 8node, 3)


# ==============================================================================
# Taichi scope (f64 CPU; reset between tests because cohesive history is stateful)


# ==============================================================================
# Genuine bulk integrator (real Taichi kernels, production preconditioner contract)
# ==============================================================================
@ti.data_oriented
class LinearElasticHex8Integrator:
    """Full-Gauss small-strain linear-elastic HEX8 integrator.

    Exposes exactly the four methods ``MechanicalOperatorPartial`` calls on its
    integrator (``Calc_Inner_Force``, ``Calc_Element_Stiffness``, ``Mat_Vec_Ku``,
    ``Precon_Ku``).  Crucially it follows the **production preconditioner
    contract**: ``Calc_Element_Stiffness`` ZEROS and scatters the bulk diagonal
    into ``sim.GlobalDiag`` (a ``ti.Vector.field(3)``), and ``Precon_Ku`` reads
    ``sim.GlobalDiag`` — exactly like ``FE_integrator_Disp_Elastic``.  The P5-1
    operator wiring then scatters the cohesive tangent diagonal into the same
    ``sim.GlobalDiag`` so the diagonal preconditioner covers the interface
    penalty.  Full 2x2x2 Gauss integration gives the DCB arms a real bending
    stiffness.
    """

    def __init__(self, sim) -> None:
        self.sim = sim
        self.NELM = int(sim.NELM)
        self.Ktangent = ti.field(dtype=ti.f64, shape=(self.NELM, 24, 24))
        self.C = ti.field(dtype=ti.f64, shape=(6, 6))
        self.C.from_numpy(_voigt_C(BULK_E, _BULK_NU))
        self.DN = ti.field(dtype=ti.f64, shape=(8, 8, 3))
        self.DN.from_numpy(_DN_GAUSS8)

    @ti.func
    def _Cmat(self):
        C = ti.Matrix.zero(ti.f64, 6, 6)
        for i in ti.static(range(6)):
            for j in ti.static(range(6)):
                C[i, j] = self.C[i, j]
        return C

    @ti.func
    def _B_and_vol(self, e, gp):
        Xe = ti.Matrix.zero(ti.f64, 8, 3)
        for a in ti.static(range(8)):
            node = self.sim.ICON[e, a]
            for c in ti.static(range(3)):
                Xe[a, c] = self.sim.position[node][c]
        J = ti.Matrix.zero(ti.f64, 3, 3)
        for i in ti.static(range(3)):
            for j in ti.static(range(3)):
                s = 0.0
                for a in ti.static(range(8)):
                    s += self.DN[gp, a, i] * Xe[a, j]
                J[i, j] = s
        detJ = J.determinant()
        Jinv = J.inverse()
        dNx = ti.Matrix.zero(ti.f64, 8, 3)
        for a in ti.static(range(8)):
            for j in ti.static(range(3)):
                s = 0.0
                for i in ti.static(range(3)):
                    s += self.DN[gp, a, i] * Jinv[j, i]
                dNx[a, j] = s
        B = ti.Matrix.zero(ti.f64, 6, 24)
        for a in ti.static(range(8)):
            bx = dNx[a, 0]
            by = dNx[a, 1]
            bz = dNx[a, 2]
            col = a * 3
            B[0, col + 0] = bx
            B[1, col + 1] = by
            B[2, col + 2] = bz
            B[3, col + 0] = by
            B[3, col + 1] = bx
            B[4, col + 1] = bz
            B[4, col + 2] = by
            B[5, col + 0] = bz
            B[5, col + 2] = bx
        # 2x2x2 Gauss weight is 1 per point.
        return B, ti.abs(detJ)

    @ti.kernel
    def Calc_Inner_Force(self):
        for e in range(self.NELM):
            ue = ti.Vector.zero(ti.f64, 24)
            for a in ti.static(range(8)):
                node = self.sim.ICON[e, a]
                for c in ti.static(range(3)):
                    ue[a * 3 + c] = self.sim.Displacement[node][c]
            fe = ti.Vector.zero(ti.f64, 24)
            for gp in range(8):
                B, dV = self._B_and_vol(e, gp)
                sigma = self._Cmat() @ (B @ ue)
                fe += B.transpose() @ sigma * dV
            for a in ti.static(range(8)):
                node = self.sim.ICON[e, a]
                for c in ti.static(range(3)):
                    ti.atomic_add(self.sim.Force[node][c], fe[a * 3 + c])

    @ti.kernel
    def Calc_Element_Stiffness(self):
        # Production contract: ZERO then scatter the bulk diagonal into
        # sim.GlobalDiag (the operator's P5-1 wiring adds the cohesive diagonal
        # on top of this afterwards).
        self.sim.GlobalDiag.fill(0.0)
        for e in range(self.NELM):
            for i in range(24):
                for j in range(24):
                    self.Ktangent[e, i, j] = 0.0
            for gp in range(8):
                B, dV = self._B_and_vol(e, gp)
                CB = self._Cmat() @ B
                for i in range(24):
                    for j in range(24):
                        s = 0.0
                        for k in ti.static(range(6)):
                            s += B[k, i] * CB[k, j]
                        self.Ktangent[e, i, j] += s * dV
            for a in ti.static(range(8)):
                node = self.sim.ICON[e, a]
                for c in ti.static(range(3)):
                    ti.atomic_add(
                        self.sim.GlobalDiag[node][c],
                        self.Ktangent[e, a * 3 + c, a * 3 + c],
                    )

    @ti.kernel
    def Mat_Vec_Ku(self, x: ti.template(), Ax: ti.template()):
        Ax.fill(0.0)
        for e in range(self.NELM):
            for vi in range(24):
                node_i = self.sim.ICON[e, vi // 3]
                comp_i = vi % 3
                acc = 0.0
                for vj in range(24):
                    node_j = self.sim.ICON[e, vj // 3]
                    comp_j = vj % 3
                    acc += self.Ktangent[e, vi, vj] * x[node_j][comp_j]
                ti.atomic_add(Ax[node_i][comp_i], acc)

    @ti.kernel
    def Precon_Ku(self, r: ti.template(), z: ti.template()):
        # Reads sim.GlobalDiag (bulk + cohesive diagonal) — the production
        # diagonal preconditioner path.
        for node in range(self.sim.Nnodes):
            for c in ti.static(range(3)):
                z[node][c] = r[node][c] / ti.max(self.sim.GlobalDiag[node][c], 1e-10)


# ==============================================================================
# Minimal sim namespace (exactly the fields the operator + bulk + strategy touch)
# ==============================================================================
class _Sim(SimTimeStep):
    """Lightweight sim exposing the fields the real operator / strategy read.

    ``position`` (reference), ``Displacement``, ``Force``, ``ICON`` (bulk
    connectivity), ``Mass`` (lumped, explicit corrector), ``GlobalDiag`` (the
    production diagonal-preconditioner store), ``dU`` (Newton increment), and
    ``dt`` (quasi-static rate-independent contract).  Mirrors the
    ``UnifiedSimManager`` attribute surface ``MechanicalOperatorPartial`` /
    ``QuasiStaticStrategy`` consume.
    """

    def __init__(self, X: np.ndarray, icon: np.ndarray) -> None:
        self.Nnodes = int(X.shape[0])
        self.NELM = int(icon.shape[0])
        self.dim = 3
        self.nverts = 8
        self.default_fp = ti.f64
        self.dt = 1.0
        self.position = ti.Vector.field(3, dtype=ti.f64, shape=self.Nnodes)
        self.Displacement = ti.Vector.field(3, dtype=ti.f64, shape=self.Nnodes)
        self.Force = ti.Vector.field(3, dtype=ti.f64, shape=self.Nnodes)
        self.Mass = ti.field(dtype=ti.f64, shape=self.Nnodes)
        self.GlobalDiag = ti.Vector.field(3, dtype=ti.f64, shape=self.Nnodes)
        self.dU = ti.Vector.field(3, dtype=ti.f64, shape=self.Nnodes)
        self.ICON = ti.field(dtype=ti.i32, shape=(self.NELM, 8))
        self.position.from_numpy(X.astype(np.float64))
        self.Displacement.fill(0.0)
        self.Force.fill(0.0)
        self.Mass.fill(0.0)
        self.GlobalDiag.fill(0.0)
        self.dU.fill(0.0)
        self.ICON.from_numpy(icon.astype(np.int32))
        self.cohesive_element = None


# ==============================================================================
# DCB body builder (slender double-cantilever beam, programmatic)
# ==============================================================================
def build_dcb(
    *,
    nx: int,
    nz: int,
    na: int,
    nb: int,
    L: float,
    width: float,
    h: float,
    a0: float,
):
    """Build a DCB: two arms bonded by a cohesive patch over the bonded region.

    Geometry (x = length, y = width, z = height; interface plane at z = 0)::

        z = +h   top-arm top face
        ...      top arm: nz HEX8 layers in 0 <= z <= h
        z = 0    top-arm bottom face == cohesive TOP face nodes
                 ---- cohesive interface (over the BONDED region x in [a0, L]) ----
        z = 0    bottom-arm top face == cohesive BOTTOM face nodes (DISTINCT layer)
        ...      bottom arm: nz HEX8 layers in -h <= z <= 0
        z = -h   bottom-arm bottom face

    The pre-crack region ``x in [0, a0]`` (``na`` elements) is unbonded (the top and
    bottom arms have distinct, free interface nodes there).  The bonded region
    ``x in [a0, L]`` (``nb`` elements) carries one cohesive Q4 element per bulk face.
    The far end ``x = L`` is the built-in clamp; the crack-mouth end ``x = 0`` is
    where the opening is applied (top arm +, bottom arm -).
    """
    nlen = na + nb
    dx = L / nlen
    dy = width / nx
    dz = h / nz

    def grid(z: float, start: int):
        ids = np.zeros((nx + 1, nlen + 1), dtype=np.int64)
        coords = []
        nid = start
        for j in range(nx + 1):
            for i in range(nlen + 1):
                ids[j, i] = nid
                coords.append([i * dx, j * dy, z])
                nid += 1
        return ids, np.asarray(coords, dtype=np.float64)

    coords_all: list[np.ndarray] = []
    start = 0
    b_layers: list[np.ndarray] = []  # bottom arm: z = -h .. 0 (top face = cohesive bottom)
    for k in range(nz + 1):
        ids, c = grid(-h + k * dz, start)
        b_layers.append(ids)
        coords_all.append(c)
        start += c.shape[0]
    t_layers: list[np.ndarray] = []  # top arm: z = 0 .. h (bottom face = cohesive top)
    for k in range(nz + 1):
        ids, c = grid(0.0 + k * dz, start)
        t_layers.append(ids)
        coords_all.append(c)
        start += c.shape[0]
    X = np.concatenate(coords_all, axis=0)

    def hex_cells(bot_ids, top_ids):
        cells = []
        for j in range(nx):
            for i in range(nlen):
                cells.append(
                    [
                        bot_ids[j, i],
                        bot_ids[j, i + 1],
                        bot_ids[j + 1, i + 1],
                        bot_ids[j + 1, i],
                        top_ids[j, i],
                        top_ids[j, i + 1],
                        top_ids[j + 1, i + 1],
                        top_ids[j + 1, i],
                    ]
                )
        return np.asarray(cells, dtype=np.int64)

    icon_parts = []
    for k in range(nz):
        icon_parts.append(hex_cells(b_layers[k], b_layers[k + 1]))
    for k in range(nz):
        icon_parts.append(hex_cells(t_layers[k], t_layers[k + 1]))
    icon = np.concatenate(icon_parts, axis=0)

    # Cohesive Q4 connectivity over the BONDED region only (i in [na, nlen)).
    coh_bot = b_layers[nz]  # bottom-arm top face (z = 0)
    coh_top = t_layers[0]  # top-arm bottom face (z = 0, distinct nodes)
    coh_conn = []
    for j in range(nx):
        for i in range(na, nlen):
            bot = [
                coh_bot[j, i],
                coh_bot[j, i + 1],
                coh_bot[j + 1, i + 1],
                coh_bot[j + 1, i],
            ]
            top = [
                coh_top[j, i],
                coh_top[j, i + 1],
                coh_top[j + 1, i + 1],
                coh_top[j + 1, i],
            ]
            coh_conn.append(bot + top)
    coh_conn = np.asarray(coh_conn, dtype=np.int32)

    top_arm = np.zeros(X.shape[0], dtype=bool)
    for ids in t_layers:
        top_arm[ids.ravel()] = True
    bottom_arm = np.zeros(X.shape[0], dtype=bool)
    for ids in b_layers:
        bottom_arm[ids.ravel()] = True

    return {
        "X": X,
        "icon": icon,
        "coh_conn": coh_conn,
        "top_arm": top_arm,
        "bottom_arm": bottom_arm,
        "L": L,
        "width": width,
        "h": h,
        "a0": a0,
        "dx": dx,
    }


def make_dcb_body(geom: dict, *, with_cohesive: bool = True, params: dict | None = None) -> dict:
    """Assemble the sim + real cohesive element + real operator for a DCB geom.

    ``params`` replaces ``cohesive_params()`` for the bilinear law.
    """
    sim = _Sim(geom["X"], geom["icon"])
    coh = None
    if with_cohesive:
        face = FaceQuad4(rule="newton_cotes")
        law = CohesiveLaw(params=params or cohesive_params(), law_kind="bilinear")
        coh = CohesiveInterface(n_elements=geom["coh_conn"].shape[0], face=face, law=law)
        coh.set_connectivity(geom["coh_conn"])
        sim.cohesive_element = coh
    op = MechanicalOperatorPartial(
        sim, LinearElasticHex8Integrator(sim), formulation="small_strain"
    )
    body = dict(geom)
    body.update({"sim": sim, "cohesive": coh, "op": op})
    return body


# ==============================================================================
# Analytic LEFM (mode-I DCB beam theory) — derived + documented


# ==============================================================================
# Production-path quasi-static driver (real QuasiStaticStrategy._newton_solve)
# ==============================================================================
class _Solvers:
    """Minimal ``components.solvers`` namespace carrying ``linear`` / ``nonlinear``."""

    def __init__(self, linear, nonlinear) -> None:
        self.linear = linear
        self.nonlinear = nonlinear


class _BCContext:
    """Minimal ``components.bc_context`` exposing ``constraints``."""

    def __init__(self, constraints) -> None:
        self.constraints = constraints


class _Components:
    """Minimal ``components`` bundle ``QuasiStaticStrategy`` consumes."""

    def __init__(self, op, solvers, bc_context) -> None:
        self.fe_operators = {"mechanical": op}
        self.solvers = solvers
        self.bc_context = bc_context
        self.time_bcs: list = []
        self.materials: dict = {}


class _SolverCfg:
    pass


class _TimeCfg:
    n_steps = None
    dt = 1.0
    total = 1.0


class _MechCfg:
    maxiter = 60  # ~41 Newton iters needed on the softening loading branch
    rtol = 1.0e-7  # ~1e-7 floor: stiff penalty + soft bulk => cond ~9e15, f64 floor ~1e-8
    atol = 1.0e-10
    nk_krylov_maxiter = 8000


class _OutputCfg:
    """Minimal ``OutputConfig`` the strategy base ``OutputManager`` reads.

    Output is disabled (frequency huge); the directory is a throwaway temp dir so
    the strategy can construct without writing anything during the Newton solve.
    """

    def __init__(self, directory: str) -> None:
        self.directory = directory
        self.frequency = 10**9  # effectively never dump
        self.fields: list = []
        self.format = "npz"
        self.mode = "step_count"
        self.time_interval = None
        self.element_dump = None


class _Config:
    """Minimal ``SimConfig`` view ``QuasiStaticStrategy`` reads."""

    def __init__(self, out_dir: str) -> None:
        self.output = _OutputCfg(out_dir)

        class _Solver:
            time = _TimeCfg()
            mechanical = _MechCfg()
            damage = None

        self.solver = _Solver()
        self.physics = None


def make_constraints(sim) -> DirichletNodesVector:
    """Real ``DirichletNodesVector`` constraint policy over vector DOFs."""
    mask = ti.Vector.field(3, dtype=ti.i32, shape=sim.Nnodes)
    xD = ti.Vector.field(3, dtype=ti.f64, shape=sim.Nnodes)
    mask.fill(0)
    xD.fill(0.0)
    return DirichletNodesVector(mask, xD)


def set_dirichlet(constraints: DirichletNodesVector, U_bc: np.ndarray) -> None:
    """Pin every (node, component) whose ``U_bc`` is finite (NaN = free)."""
    mask = np.zeros((U_bc.shape[0], 3), dtype=np.int32)
    vals = np.zeros((U_bc.shape[0], 3), dtype=np.float64)
    finite = np.isfinite(U_bc)
    mask[finite] = 1
    vals[finite] = U_bc[finite]
    constraints.mask.from_numpy(mask)
    constraints.xD.from_numpy(vals)


def make_quasistatic_strategy(body: dict, constraints) -> QuasiStaticStrategy:
    """Build the REAL ``QuasiStaticStrategy`` + REAL tisolvers Newton-Krylov stack.

    The Newton-Krylov solver carries the production ``DiagonalPreconditioner`` over
    ``sim.GlobalDiag`` (which the P5-1 operator wiring fills with bulk + cohesive
    diagonal), and a real CG inner linear solver.  ``initialize()`` pulls the
    operator/sim exactly as in production.
    """
    from tisolvers.linear import CGPCGSolver, DiagonalPreconditioner
    from tisolvers.nonlinear import NewtonKrylov, NonlinLayout
    from tisolvers.utils.layout import Layout

    sim = body["sim"]

    # Build the QS operator with ``small_strain`` (the production formulation).
    #
    # P1-1 fixed the production stale-tangent gap that previously forced a
    # ``total_lagrangian`` workaround here.  Background: the production
    # ``QuasiStaticStrategy._newton_solve`` re-assembles the tangent every Newton
    # iteration via ``self._mech_op.update_operator(state=None)`` — WITHOUT
    # ``policy={"force": True}``.  ``MechanicalOperatorPartial.update_operator``
    # had a ``small_strain`` fast-path that SKIPPED reassembly after the first
    # call.  That skip is correct for a purely linear-elastic bulk, but the
    # **cohesive tangent is state-dependent** (it depends on the current opening
    # and damage at each Gauss point), so the JVP ran against a FROZEN iteration-0
    # cohesive tangent while the residual evolved and Newton stalled.  P1-1 made
    # ``update_operator`` bypass the fast-path skip whenever a cohesive element is
    # wired (``self._cohesive is not None``), so the production no-force
    # ``assemble_tangent`` re-assembles the live cohesive tangent every Newton
    # iteration — and ``small_strain`` (the real formulation) now converges
    # through the real NewtonKrylov + CG path with no workaround.  Bulk-only
    # small-strain operators keep the fast-path skip (no extra reassembly).
    op = MechanicalOperatorPartial(
        sim, LinearElasticHex8Integrator(sim), formulation="small_strain"
    )
    body["op"] = op

    # Assemble the operator ONCE so sim.GlobalDiag is populated for the
    # preconditioner that the Newton-Krylov solver binds at construction.
    op.update_operator(state=sim, policy={"force": True})

    # Mirror solver_factory: finalise each solver's FieldsBuilder immediately
    # after creation (Taichi allows only one un-finalised builder at a time),
    # and use SEPARATE layouts for the linear and the nonlinear solver — exactly
    # like the production ``SolverFactory`` (a shared layout object would re-enter
    # the same builder).
    def _finalize(solver):
        if hasattr(solver, "finalize"):
            solver.finalize()
        inner = getattr(solver, "linear_solver", None)
        if inner is not None and hasattr(inner, "finalize"):
            inner.finalize()
        return solver

    lin_layout = Layout(ndim=1, dims=(sim.Nnodes,), kind="vector", vec_dim=3)
    precond = DiagonalPreconditioner(lin_layout, sim.GlobalDiag, eps=1e-10)
    linear = _finalize(CGPCGSolver(layout=lin_layout))

    nonlin_layout = NonlinLayout(ndim=1, dims=(sim.Nnodes,), kind="vector", vec_dim=3)
    nonlinear = _finalize(
        NewtonKrylov(
            nonlin_layout,
            method="cg",
            linear_solver=linear,
            # The loading-branch DCB tangent is SPD (the free-block operator has
            # no negative-curvature direction below full failure — verified: the
            # production diagonal-preconditioned CG drives the residual to the
            # f64 conditioning floor with no pAp<=0), so a full Newton step with
            # an ACCURATE inner solve is exact.  Two configuration facts matter:
            #   * eta_constant must be TIGHT (1e-8, an absolute inner target of
            #     1e-8*||F||).  At the loose 1e-3 the inner CG returns a crude
            #     correction and the full Newton step on the (mildly) softening
            #     cohesive tangent overshoots and the residual GROWS — the symptom
            #     the e2e/plan-tests caught.
            #   * line_search is ON.  It used to diverge here because the residual
            #     was non-idempotent: the cohesive element committed its
            #     irreversible history (max_delta/damage) on EVERY force
            #     evaluation, so a backtracking trial permanently advanced the
            #     history and ||F|| was re-evaluated against a moving state
            #     (issue #445).  With the transactional-history fix the residual
            #     reads the committed history and stages the update as trial-only
            #     (``commit=False`` in the operator; committed on the accepted
            #     step via ``commit_step``), so the line search now re-evaluates a
            #     CONSISTENT ||F|| and converges — the hazard the issue flagged is
            #     exercised here on-by-default rather than only with line search
            #     disabled.
            line_search=True,
            eta_choice="constant",
            eta_constant=1.0e-8,
            krylov_maxiter=8000,
            preconditioner=precond,
        )
    )

    components = _Components(
        op,
        _Solvers(linear, nonlinear),
        _BCContext(constraints),
    )
    out_dir = tempfile.mkdtemp(prefix="p51_dcb_qs_")
    strat = QuasiStaticStrategy(_Config(out_dir), components)
    strat.initialize()
    return strat


# ==============================================================================
# Independent non-triviality check (rtol=1e-10) — catches a sign / DOF-map bug
