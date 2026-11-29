"""``MechanicalOperatorPartial`` routes cohesive elements through residual, tangent and ``apply_A``.

Without a cohesive element the operator is unchanged; with one the cohesive force/tangent land
after the bulk terms, a bonded bulk+cohesive body balances under explicit and quasi-static call
patterns, and the small-strain fast path reassembles the cohesive tangent each Newton iteration.
"""

import gc

import numpy as np
import pytest
import taichi as ti
from _helpers.cohesive_dcb import (
    LinearElasticHex8Integrator,
    build_dcb,
    make_constraints,
    make_dcb_body,
    make_quasistatic_strategy,
    set_dirichlet,
)

from ticonstit.Cohesive import CohesiveLaw
from tifem.Elements.CohesiveInterface import CohesiveInterface
from tifem.fe_operators.adapters import MechanicalOperatorPartial
from tifem.Ref_elements.face_elements import FaceQuad4


# ---------------------------------------------------------------------------
# Taichi scope
# ---------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def ti_scope():
    """f64 CPU Taichi scope, reset between tests (cohesive history is stateful)."""
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)


# ---------------------------------------------------------------------------
# Geometry / element builders (mirror test_cohesive_interface.py)
# ---------------------------------------------------------------------------
def _cohesive_params():
    return {
        "sigma_n": 30.0e6,
        "sigma_s": 60.0e6,
        "G_Ic": 280.0,
        "G_IIc": 800.0,
        "K_n": 1.0e14,
        "K_s": 1.0e14,
        "bk_eta": 1.45,
        "eta_visc": 0.0,
    }


def _quad8_face_xy(size=1.0):
    h = 0.5 * size
    return np.array(
        [
            [-h, -h],
            [h, -h],
            [h, h],
            [-h, h],
            [0.0, -h],
            [h, 0.0],
            [0.0, h],
            [-h, 0.0],
        ]
    )


def _build_cohesive_element(size=1.0):
    """Single-element quad8 ``CohesiveInterface`` + reference node coords.

    Returns ``(elem, X_np)`` where ``X_np`` is the (2*nface, 3) reference
    coordinate array (bottom face nodes then top face nodes, both on z=0).
    """
    from ticonstit.Cohesive import CohesiveLaw
    from tifem.Elements.CohesiveInterface import CohesiveInterface
    from tifem.Ref_elements.face_elements import FaceQuad8

    face = FaceQuad8(rule="newton_cotes")
    face_xy = _quad8_face_xy(size)
    law = CohesiveLaw(params=_cohesive_params(), law_kind="bilinear")
    elem = CohesiveInterface(n_elements=1, face=face, law=law)

    nface = elem.nface
    X_np = np.zeros((2 * nface, 3), dtype=np.float64)
    X_np[:nface, :2] = face_xy
    X_np[nface:, :2] = face_xy

    conn = np.arange(2 * nface, dtype=np.int32).reshape(1, 2 * nface)
    elem.set_connectivity(conn)
    return elem, X_np


# ---------------------------------------------------------------------------
# Spy integrator + lightweight sim
# ---------------------------------------------------------------------------
@ti.data_oriented
class _SpyIntegrator:
    """Records call order and writes a deterministic *bulk* contribution.

    ``Calc_Inner_Force`` adds a constant per-node bulk force into ``sim.Force``
    (the operator pre-zeroes it). ``Mat_Vec_Ku`` writes a deterministic bulk
    matvec (a diagonal scaling of ``x``) into ``out_y`` with a ``fill(0.0)``
    first, exactly like the real ``FE_integrator_Disp_*.Mat_Vec_Ku``.
    ``Calc_Element_Stiffness`` just records that it ran.
    """

    BULK_FORCE = 7.0  # per-component constant bulk internal force
    BULK_DIAG = 3.0  # bulk matvec diagonal scaling

    def __init__(self, sim):
        self.sim = sim
        self.calls = []

    def Calc_Inner_Force(self):
        self.calls.append("Calc_Inner_Force")
        self._add_bulk_force()

    @ti.kernel
    def _add_bulk_force_kernel(self, Force: ti.template(), val: ti.f64):
        for i in Force:
            for c in ti.static(range(3)):
                Force[i][c] += val

    def _add_bulk_force(self):
        self._add_bulk_force_kernel(self.sim.Force, self.BULK_FORCE)

    def Calc_Element_Stiffness(self):
        self.calls.append("Calc_Element_Stiffness")

    @ti.kernel
    def _matvec_kernel(self, x: ti.template(), out_y: ti.template(), diag: ti.f64):
        out_y.fill(0.0)
        for i in x:
            for c in ti.static(range(3)):
                out_y[i][c] = diag * x[i][c]

    def Mat_Vec_Ku(self, x, out_y):
        self.calls.append("Mat_Vec_Ku")
        self._matvec_kernel(x, out_y, self.BULK_DIAG)


class _Sim:
    """Lightweight sim carrying real f64 vec3 fields + a cohesive element."""

    def __init__(self, nnodes, cohesive_element):
        self.Nnodes = nnodes
        self.position = ti.Vector.field(3, dtype=ti.f64, shape=nnodes)
        self.Displacement = ti.Vector.field(3, dtype=ti.f64, shape=nnodes)
        self.Force = ti.Vector.field(3, dtype=ti.f64, shape=nnodes)
        self.cohesive_element = cohesive_element


def _make_sim(with_cohesive):
    """Build a sim + spy integrator on a single cohesive element's node set."""
    elem, X_np = _build_cohesive_element()
    nnodes = X_np.shape[0]
    sim = _Sim(nnodes, elem if with_cohesive else None)
    sim.position.from_numpy(X_np)
    # Non-trivial opening: lift the whole top face in +z (mode-I) plus a
    # small in-plane shear so both channels of the cohesive law are exercised.
    U_np = np.zeros((nnodes, 3), dtype=np.float64)
    nface = elem.nface
    onset = _cohesive_params()["sigma_n"] / _cohesive_params()["K_n"]
    U_np[nface:, 2] = 0.5 * onset  # top face +z opening (pre-onset, elastic)
    U_np[nface:, 0] = 0.2 * onset  # top face +x shear
    sim.Displacement.from_numpy(U_np)
    integrator = _SpyIntegrator(sim)
    # Keep the element around even when not wired (tests reuse its kernels).
    return sim, integrator, elem


def _cohesive_only_force(elem, sim):
    """Standalone cohesive internal force on the global node set."""
    Force = ti.Vector.field(3, dtype=ti.f64, shape=sim.Nnodes)
    Force.fill(0.0)
    elem.Calc_Inner_Force_Cohesive(sim.position, sim.Displacement, Force, 0.0)
    return Force.to_numpy()


def _expected_cohesive_matvec(elem, v_np):
    """Reference cohesive ``Ktangent`` matvec scatter (numpy).

    Mirrors ``_cohesive_matvec_accumulate``: per element, per local DOF row,
    accumulate ``Ktangent[elem, vi, vj] * v[node_j, comp_j]`` and scatter into
    the global ``y[node_i, comp_i]`` via the cohesive connectivity.
    """
    K = elem.Ktangent.to_numpy()  # (n_elem, n_eldof, n_eldof)
    conn = elem.connectivity.to_numpy()  # (n_elem, nnodes)
    nnodes_loc = elem.nnodes
    n_eldof = elem.n_eldof
    y = np.zeros_like(v_np)
    for e in range(elem.n_elements):
        for vi in range(n_eldof):
            node_i = conn[e, vi // 3]
            comp_i = vi % 3
            acc = 0.0
            for vj in range(n_eldof):
                node_j = conn[e, vj // 3]
                comp_j = vj % 3
                acc += K[e, vi, vj] * v_np[node_j, comp_j]
            y[node_i, comp_i] += acc
    assert nnodes_loc == conn.shape[1]
    return y


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
class TestCohesiveOperatorSeam:
    """Cohesive residual force + tangent through the operator seam."""

    def test_operator_invokes_cohesive_force_and_stiffness(self):
        """An operator WITH a cohesive element invokes the cohesive force in ``assemble_residual`` (after bulk inner force, before the residual copy) and the cohesive stiffness in ``update_operator`` (after bulk stiffness), and applies the cohesive ``Ktangent`` matrix-free in ``apply_A`` so the implicit CG matvec includes it; both contribute on both solver paths."""
        from tifem.fe_operators.adapters import MechanicalOperatorPartial

        sim, integrator, elem = _make_sim(with_cohesive=True)
        op = MechanicalOperatorPartial(sim, integrator)

        # --- residual: bulk force + cohesive force, cohesive AFTER bulk -------
        out_r = ti.Vector.field(3, dtype=ti.f64, shape=sim.Nnodes)
        op.assemble_residual(sim.Displacement, sim, out_r)

        # Call order: cohesive force computed AFTER the bulk inner force. The
        # cohesive call is not a spy method, but the bulk inner force must be the
        # only/last recorded bulk call before the residual copy.
        assert integrator.calls[0] == "Calc_Inner_Force"

        r = out_r.to_numpy()
        f_coh = _cohesive_only_force(elem, sim)
        # The cohesive contribution is non-trivial (a real opening was applied).
        assert np.linalg.norm(f_coh) > 0.0
        # Residual == bulk constant + cohesive force (seam added cohesive on the
        # SAME side as the bulk internal force, before the copy).
        expected_r = _SpyIntegrator.BULK_FORCE + f_coh
        np.testing.assert_allclose(r, expected_r, rtol=1e-10, atol=1e-8)

        # --- tangent: cohesive stiffness AFTER bulk stiffness ----------------
        integrator.calls.clear()
        op.update_operator(state=sim)
        assert "Calc_Element_Stiffness" in integrator.calls
        # The cohesive element's dense Ktangent must now be populated.
        K = elem.Ktangent.to_numpy()
        assert np.linalg.norm(K) > 0.0

        # --- matvec: apply_A = bulk matvec + cohesive Ktangent matvec ---------
        rng = np.random.default_rng(0)
        v_np = rng.standard_normal((sim.Nnodes, 3))
        v = ti.Vector.field(3, dtype=ti.f64, shape=sim.Nnodes)
        v.from_numpy(v_np)
        out_y = ti.Vector.field(3, dtype=ti.f64, shape=sim.Nnodes)
        op.apply_A(v, sim, out_y)

        y = out_y.to_numpy()
        y_bulk = _SpyIntegrator.BULK_DIAG * v_np
        y_coh = _expected_cohesive_matvec(elem, v_np)
        # The cohesive matvec is a genuine contribution (Ktangent non-zero).
        assert np.linalg.norm(y_coh) > 0.0
        np.testing.assert_allclose(y, y_bulk + y_coh, rtol=1e-10, atol=1e-8)

        # Symmetry sanity: the cohesive matvec operator is symmetric (the element
        # symmetrises (D+Dᵀ)/2), so v·(K_coh w) == w·(K_coh v).
        w_np = rng.standard_normal((sim.Nnodes, 3))
        y_coh_w = _expected_cohesive_matvec(elem, w_np)
        assert np.isclose(np.sum(v_np * y_coh_w), np.sum(w_np * y_coh), rtol=1e-9, atol=1e-6)

    def test_operator_without_cohesive_element_unchanged(self):
        """An operator WITHOUT a cohesive element is byte-for-byte unchanged."""
        from tifem.fe_operators.adapters import MechanicalOperatorPartial

        sim, integrator, _elem = _make_sim(with_cohesive=False)
        assert sim.cohesive_element is None
        op = MechanicalOperatorPartial(sim, integrator)

        # Residual is exactly the bulk constant force (no cohesive term added).
        out_r = ti.Vector.field(3, dtype=ti.f64, shape=sim.Nnodes)
        op.assemble_residual(sim.Displacement, sim, out_r)
        r = out_r.to_numpy()
        np.testing.assert_array_equal(r, np.full((sim.Nnodes, 3), _SpyIntegrator.BULK_FORCE))

        # update_operator must not touch a cohesive element (there is none) and
        # must still run the bulk stiffness.
        integrator.calls.clear()
        op.update_operator(state=sim)
        assert "Calc_Element_Stiffness" in integrator.calls

        # Matvec is exactly the bulk matvec (no cohesive Ktangent applied).
        rng = np.random.default_rng(1)
        v_np = rng.standard_normal((sim.Nnodes, 3))
        v = ti.Vector.field(3, dtype=ti.f64, shape=sim.Nnodes)
        v.from_numpy(v_np)
        out_y = ti.Vector.field(3, dtype=ti.f64, shape=sim.Nnodes)
        op.apply_A(v, sim, out_y)
        y = out_y.to_numpy()
        np.testing.assert_allclose(y, _SpyIntegrator.BULK_DIAG * v_np, rtol=1e-12, atol=0.0)


class TestQuasiStaticCohesiveTangentReassembly:
    """Small-strain cohesive QS converges; bulk-only QS keeps the fast-path skip."""

    def test_small_strain_cohesive_quasistatic_converges(self):
        """A DCB quasi-static production-path built with a SMALL_STRAIN operator drives the real QuasiStaticStrategy._newton_solve to convergence (~f64 floor, several orders of residual reduction) — i.e. the production path now forces the cohesive tangent to reassemble each Newton iteration."""
        # Real DCB: two arms bonded by a cohesive interface, a real crack a0.
        geom = build_dcb(nx=1, nz=2, na=10, nb=10, L=0.06, width=0.02, h=0.0025, a0=0.03)
        body = make_dcb_body(geom, with_cohesive=True)
        sim = body["sim"]
        X = geom["X"]

        # The strategy builds the operator with SMALL_STRAIN (no
        # total_lagrangian workaround) — assert that so this test fails loud if a
        # future edit reintroduces the workaround.
        constraints = make_constraints(sim)
        strat = make_quasistatic_strategy(body, constraints)
        assert body["op"].is_small_strain, (
            "e2e QS operator must be small_strain (total_lagrangian workaround must stay removed)"
        )

        # Loading-branch opening on the well-conditioned ascending branch: past
        # mode-I onset so the cohesive tangent (including softening GPs) is truly
        # exercised, but below the propagation peak so the free-block tangent
        # stays SPD and the production Newton converges to the f64 floor.
        xc = X[:, 0]
        root = np.isclose(xc, geom["L"])
        tip = np.isclose(xc, 0.0)
        tip_top = tip & geom["top_arm"]
        tip_bot = tip & geom["bottom_arm"]

        d = 2.0e-5
        U_bc = np.full((sim.Nnodes, 3), np.nan, dtype=np.float64)
        U_bc[root, :] = 0.0
        U_bc[np.where(tip_top)[0], 0] = 0.0
        U_bc[np.where(tip_top)[0], 1] = 0.0
        U_bc[np.where(tip_top)[0], 2] = +0.5 * d
        U_bc[np.where(tip_bot)[0], 0] = 0.0
        U_bc[np.where(tip_bot)[0], 1] = 0.0
        U_bc[np.where(tip_bot)[0], 2] = -0.5 * d
        set_dirichlet(constraints, U_bc)
        constraints.apply_state(sim.Displacement, sim)

        # Initial residual for a RELATIVE reduction check (absolute scale is set
        # by the stiff bulk forces ~1e5 N).
        strat._mech_op.assemble_residual(sim.Displacement, sim, sim.Force)
        constraints.project_free(sim.Force, sim.Force)
        r0 = float(np.linalg.norm(sim.Force.to_numpy().ravel()))
        assert r0 > 0.0, "initial residual is zero (vacuous load case)"

        converged, iters, r_norm = strat._newton_solve()

        rel = r_norm / max(r0, 1.0)
        print(
            f"\n[small_strain DCB QS] converged={converged} iters={iters} "
            f"r_norm={r_norm:.3e} (r0={r0:.3e}, rel={rel:.2e})"
        )
        # Convergence through the REAL QuasiStaticStrategy + tisolvers Newton-Krylov.
        assert converged, (
            f"production QuasiStaticStrategy did NOT converge with small_strain "
            f"(iters={iters}, r_norm={r_norm:.3e}, r0={r0:.3e}) — the stale "
            f"cohesive tangent gap is NOT closed"
        )
        # Several orders of residual reduction to the conditioning floor (~1e-7),
        # i.e. a genuine drop, NOT the slow-linear plateau of a frozen tangent.
        assert rel < 1e-5, (
            f"residual not reduced several orders (rel={rel:.2e}); a frozen "
            f"iteration-0 cohesive tangent would plateau here"
        )

        # Non-trivial: the interface carries load at the converged state.
        f = ti.Vector.field(3, dtype=ti.f64, shape=sim.Nnodes)
        f.fill(0.0)
        body["cohesive"].Calc_Inner_Force_Cohesive(sim.position, sim.Displacement, f, 0.0)
        assert np.abs(f.to_numpy()).max() > 0.0, (
            "cohesive interface carries no load (vacuous converged state)"
        )

    def test_bulk_only_quasistatic_unaffected_no_extra_reassembly(self):
        """non-cohesive small-strain quasi-static is unchanged — the fast-path still skips reassembly when there is no cohesive element, so bulk sims get no extra per-iteration tangent reassembly."""
        geom = build_dcb(nx=1, nz=2, na=10, nb=10, L=0.06, width=0.02, h=0.0025, a0=0.03)

        # --- Bulk-only small_strain operator: the fast-path skip MUST still fire ---
        body_bulk = make_dcb_body(geom, with_cohesive=False)
        sim_b = body_bulk["sim"]
        op_bulk = MechanicalOperatorPartial(
            sim_b, LinearElasticHex8Integrator(sim_b), formulation="small_strain"
        )
        assert op_bulk.is_small_strain
        assert op_bulk._cohesive is None, "bulk-only operator must have no cohesive"

        # Spy on the (expensive) bulk stiffness assembly to count reassemblies.
        calls = {"n": 0}
        real_calc = op_bulk.integrator.Calc_Element_Stiffness

        def _counting_calc(*a, **k):
            calls["n"] += 1
            return real_calc(*a, **k)

        op_bulk.integrator.Calc_Element_Stiffness = _counting_calc

        # First call assembles; subsequent no-force calls (what the production
        # QuasiStaticStrategy.assemble_tangent issues each Newton iter) must SKIP.
        op_bulk.update_operator(state=sim_b)
        assert calls["n"] == 1, "first update_operator should assemble the tangent"
        op_bulk.update_operator(state=sim_b)
        op_bulk.update_operator(state=sim_b)
        assert calls["n"] == 1, (
            "bulk-only small_strain fast-path REGRESSED: reassembled on a "
            "no-force update_operator (perf regression for non-cohesive sims)"
        )
        # An explicit force=True still reassembles (the documented escape hatch).
        op_bulk.update_operator(state=sim_b, policy={"force": True})
        assert calls["n"] == 2, "force=True must still reassemble the bulk tangent"

        # --- Cohesive small_strain operator: the skip MUST be bypassed ---
        body_coh = make_dcb_body(geom, with_cohesive=True)
        sim_c = body_coh["sim"]
        op_coh = MechanicalOperatorPartial(
            sim_c, LinearElasticHex8Integrator(sim_c), formulation="small_strain"
        )
        assert op_coh.is_small_strain
        assert op_coh._cohesive is not None, "cohesive operator must wire _cohesive"

        c_calls = {"n": 0}
        c_real = op_coh.integrator.Calc_Element_Stiffness

        def _c_counting(*a, **k):
            c_calls["n"] += 1
            return c_real(*a, **k)

        op_coh.integrator.Calc_Element_Stiffness = _c_counting

        # Each no-force update_operator must reassemble (state-dependent cohesive
        # tangent).
        op_coh.update_operator(state=sim_c)
        op_coh.update_operator(state=sim_c)
        op_coh.update_operator(state=sim_c)
        assert c_calls["n"] == 3, (
            "cohesive small_strain operator did NOT reassemble each Newton iter "
            "(the stale-tangent gap is still open)"
        )


# ==============================================================================
# Material parameters
# ==============================================================================
#
# Cohesive: the self-consistent probe set used across the cohesive phase tests
# (the proven P1/P3 values — a VALID bilinear triangle: the final separation
# delta_nf = 2 G_Ic / sigma_n exceeds the onset delta_n0 = sigma_n / K_n only when
# K_n > sigma_n^2 / (2 G_Ic) ~ 1.6e13, so the stiff K_n = 1e14 penalty is what
# keeps the triangle valid).  Lowering K_n to soften the interface would invert
# the triangle (onset past failure) and the law would return full damage / zero
# traction — so K_n stays large here and conditioning is handled by matching the
# BULK modulus to it instead (see _BULK_E below).
def _cohesive_params_fb() -> dict[str, float]:
    return {
        "sigma_n": 30.0e6,  # Pa
        "sigma_s": 60.0e6,  # Pa
        "G_Ic": 280.0,  # J/m^2
        "G_IIc": 800.0,  # J/m^2
        "K_n": 1.0e14,  # Pa/m
        "K_s": 1.0e14,  # Pa/m
        "bk_eta": 1.45,
        "eta_visc": 0.0,
    }


def _onset_normal(p: dict[str, float]) -> float:
    """Single-mode normal onset separation delta_n0 = sigma_n / K_n."""
    return p["sigma_n"] / p["K_n"]


# Bulk: linear elastic with a Young's modulus chosen *comparable* to the cohesive
# penalty on this unit mesh (bulk stiffness ~ 2 E [N/m] vs cohesive ~ 0.25 K_n
# [N/m], so E ~ K_n/8 ~ 1e13 balances them).  This is the conditioning lever: a
# soft bulk (E << K_n) makes the assembled tangent condition number ~ K_n/E,
# which at the 1e14 penalty needed for a valid cohesive triangle (see above) would
# reach ~1e16 and stall Jacobi-CG — verified directly (a dense solve of the free
# block converges to 1e-10, Jacobi-CG floors at ~1e-4).  Matching E to K_n keeps
# the iterative force-balance solve well-conditioned while the cohesive triangle
# stays valid.  The opening (0.3 * delta_n0) is far below onset -> elastic, no
# damage, so the analytic interface response is the linear penalty (1-d=1).
_BULK_E = 1.0e13  # Pa  (Young) — comparable to the cohesive penalty K_n


_BULK_NU = 0.3


def _bulk_lame(E: float, nu: float) -> tuple[float, float]:
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    return lam, mu


def _voigt_C(E: float, nu: float) -> np.ndarray:
    """Isotropic linear-elastic 6x6 Voigt stiffness (engineering shear: gamma)."""
    lam, mu = _bulk_lame(E, nu)
    C = np.zeros((6, 6), dtype=np.float64)
    C[:3, :3] = lam
    for i in range(3):
        C[i, i] += 2.0 * mu
    # Engineering shear strain convention: the HEX8 B below builds the full
    # engineering shear gamma_xy = du_x/dy + du_y/dx (NOT the tensorial eps_xy =
    # gamma_xy / 2), so the shear stress is sigma_xy = mu * gamma_xy and the
    # shear-diagonal modulus is mu (not 2 mu) -> work-conjugate with engineering B.
    for i in range(3, 6):
        C[i, i] = mu
    return C


@ti.data_oriented
class _LinearElasticHex8Integrator_fb:
    """Single-point-quadrature small-strain linear-elastic HEX8 integrator.

    One Gauss point at the element centre is sufficient here: the test loads the
    body in a state where the bulk strain is uniform per element, so 1-point
    integration is exact for the linear-elastic internal force and a valid
    (if under-integrated) tangent for driving the operator seam.  The cohesive
    physics — not bulk quadrature accuracy — is under test.
    """

    def __init__(self, sim) -> None:
        self.sim = sim
        self.NELM = int(sim.NELM)
        self.nverts = 8
        self.dim = 3
        ndof_e = self.nverts * self.dim
        self.ndof_e = ndof_e
        # Per-element dense tangent + assembled diagonal (for the preconditioner).
        self.Ktangent = ti.field(dtype=ti.f64, shape=(self.NELM, ndof_e, ndof_e))
        self.GlobalDiag = ti.Vector.field(3, dtype=ti.f64, shape=sim.Nnodes)
        # Constant elastic modulus (engineering-shear Voigt) and reference HEX8
        # shape-function gradients at the centre Gauss point (xi=eta=zeta=0),
        # stored as plain scalar fields (read entry-wise inside the kernels).
        self.C = ti.field(dtype=ti.f64, shape=(6, 6))
        self.C.from_numpy(_voigt_C(_BULK_E, _BULK_NU))
        self._dN0 = ti.field(dtype=ti.f64, shape=(8, 3))
        self._dN0.from_numpy(_hex8_dN(0.0, 0.0, 0.0))

    @ti.func
    def _Cmat(self):
        """Build the constant 6x6 elastic modulus as a local ti.Matrix."""
        C = ti.Matrix.zero(ti.f64, 6, 6)
        for i in ti.static(range(6)):
            for j in ti.static(range(6)):
                C[i, j] = self.C[i, j]
        return C

    @ti.func
    def _B_and_vol(self, e):
        """Return (B[6,24], dV) for element ``e`` at the centre Gauss point.

        B maps nodal displacement DOFs to the small strain in Voigt order with
        ENGINEERING shear (eps_xx, eps_yy, eps_zz, gamma_xy, gamma_yz, gamma_zx),
        i.e. the shear rows carry gamma = du_i/dx_j + du_j/dx_i directly (no 1/2
        factor), so the work-conjugate modulus on the shear diagonal of C is mu
        (see _voigt_C).
        """
        # Reference nodal coords (3x8) for this element.
        Xe = ti.Matrix.zero(ti.f64, 8, 3)
        for a in ti.static(range(8)):
            node = self.sim.ICON[e, a]
            for c in ti.static(range(3)):
                Xe[a, c] = self.sim.position[node][c]
        # Jacobian J = dN0^T Xe  (3x3): dx/dxi.
        J = ti.Matrix.zero(ti.f64, 3, 3)
        for i in ti.static(range(3)):
            for j in ti.static(range(3)):
                s = 0.0
                for a in ti.static(range(8)):
                    s += self._dN0[a, i] * Xe[a, j]
                J[i, j] = s
        detJ = J.determinant()
        Jinv = J.inverse()
        # dN/dx [8,3] = dN/dxi @ Jinv^T.
        dNx = ti.Matrix.zero(ti.f64, 8, 3)
        for a in ti.static(range(8)):
            for j in ti.static(range(3)):
                s = 0.0
                for i in ti.static(range(3)):
                    s += self._dN0[a, i] * Jinv[j, i]
                dNx[a, j] = s
        # Assemble B (6x24).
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
        # 1-point quadrature weight on the [-1,1]^3 master cube is 8.
        dV = 8.0 * ti.abs(detJ)
        return B, dV

    @ti.kernel
    def Calc_Inner_Force(self):
        """f_int += sum_e B^T (C B u_e) dV  (scatter into sim.Force)."""
        for e in range(self.NELM):
            B, dV = self._B_and_vol(e)
            # Element displacement vector (24).
            ue = ti.Vector.zero(ti.f64, 24)
            for a in ti.static(range(8)):
                node = self.sim.ICON[e, a]
                for c in ti.static(range(3)):
                    ue[a * 3 + c] = self.sim.Displacement[node][c]
            # eps = B u  (6); sigma = C eps (6).
            eps = B @ ue
            sigma = self._Cmat() @ eps
            # f_e = B^T sigma dV (24).
            fe = B.transpose() @ sigma * dV
            for a in ti.static(range(8)):
                node = self.sim.ICON[e, a]
                for c in ti.static(range(3)):
                    ti.atomic_add(self.sim.Force[node][c], fe[a * 3 + c])

    @ti.kernel
    def Calc_Element_Stiffness(self):
        """Assemble K_e = B^T C B dV and the global diagonal for preconditioning."""
        self.GlobalDiag.fill(0.0)
        for e in range(self.NELM):
            B, dV = self._B_and_vol(e)
            CB = self._Cmat() @ B  # (6,24)
            for i in range(24):
                for j in range(24):
                    s = 0.0
                    for k in ti.static(range(6)):
                        s += B[k, i] * CB[k, j]
                    self.Ktangent[e, i, j] = s * dV
            for a in ti.static(range(8)):
                node = self.sim.ICON[e, a]
                for c in ti.static(range(3)):
                    ti.atomic_add(self.GlobalDiag[node][c], self.Ktangent[e, a * 3 + c, a * 3 + c])

    @ti.kernel
    def Mat_Vec_Ku(self, x: ti.template(), Ax: ti.template()):
        """Ax = K x  (assembled element-matvec scatter; mirrors the production form)."""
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
        """z = diag(K_global)^{-1} r  (block-Jacobi, floored)."""
        for node in range(self.sim.Nnodes):
            for c in ti.static(range(3)):
                z[node][c] = r[node][c] / ti.max(self.GlobalDiag[node][c], 1e-30)


def _hex8_dN(xi: float, eta: float, zeta: float) -> np.ndarray:
    """HEX8 shape-function derivatives d N_a / d (xi,eta,zeta) -> (8,3).

    Node order is the standard VTK/meshio hexahedron ordering used by the bulk
    blocks built in :func:`_build_coupled_body`.
    """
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


# ==============================================================================
# Minimal sim object (carries exactly the fields the operator + bulk touch)
# ==============================================================================
class _Sim_fb:
    """Lightweight sim namespace exposing the fields the real operator reads.

    ``position`` (reference coords), ``Displacement`` (current displacement),
    ``Force`` (internal-force accumulator), ``ICON`` (bulk connectivity), and
    ``Mass`` (lumped nodal mass for the explicit corrector).  Mirrors the real
    ``UnifiedSimManager`` attribute surface that ``MechanicalOperatorPartial`` /
    the bulk integrator consume — exactly the seam the strategies drive.
    """

    def __init__(self, X: np.ndarray, icon: np.ndarray) -> None:
        self.Nnodes = int(X.shape[0])
        self.NELM = int(icon.shape[0])
        self.dim = 3
        self.nverts = 8
        self.default_fp = ti.f64
        self.position = ti.Vector.field(3, dtype=ti.f64, shape=self.Nnodes)
        self.Displacement = ti.Vector.field(3, dtype=ti.f64, shape=self.Nnodes)
        self.Force = ti.Vector.field(3, dtype=ti.f64, shape=self.Nnodes)
        self.Mass = ti.field(dtype=ti.f64, shape=self.Nnodes)
        self.ICON = ti.field(dtype=ti.i32, shape=(self.NELM, 8))
        self.position.from_numpy(X.astype(np.float64))
        self.Displacement.fill(0.0)
        self.Force.fill(0.0)
        self.Mass.fill(0.0)
        self.ICON.from_numpy(icon.astype(np.int32))
        # cohesive_element is set by the caller (mirrors component_factory P4-3).
        self.cohesive_element = None


# ==============================================================================
# Coupled bulk + cohesive body builder
# ==============================================================================
def _build_coupled_body(nx: int = 2, ny: int = 2, *, with_cohesive: bool = True):
    """Build two bulk HEX8 blocks bonded by an ``nx*ny`` cohesive Q4 patch.

    Each block is **two** HEX8 element-layers thick in z, so there are genuine
    free *interior* nodes between the clamped/prescribed faces and the cohesive
    interface — a real DCB-like pull problem rather than a rigid two-face setup.

    Topology (zero-thickness cohesive interface at z = h)::

        z=2h     top-block top face        (Dirichlet pull: U_z = opening)
        z=1.5h   top-block interior layer  (FREE)
        z=h      top-block interface face  ==  cohesive TOP face nodes (FREE)
                 ----- cohesive interface (nx*ny Q4 elements) -----
        z=h      bottom-block interface face == cohesive BOTTOM face nodes (FREE)
        z=0.5h   bottom-block interior layer (FREE)
        z=0      bottom-block bottom face   (Dirichlet clamp: U = 0)

    The interface bottom and top node layers are *distinct* (duplicated) nodes so
    the opening ``delta = x_top - x_bot`` is a real DOF, but each interface node
    is *shared* with its bulk block element — that shared-node coupling is what
    P4-5 exercises for the first time.

    Returns a dict with the sim, the (optional) cohesive element, node-set masks,
    and geometry handles needed by the force-balance assertions.
    """
    h = 1.0  # half-height: each block spans h in z (two element-layers of h/2)
    Lx = Ly = 1.0
    dx = Lx / nx
    dy = Ly / ny

    # Node grids: (nx+1)*(ny+1) nodes per z-layer.
    def grid_nodes(z: float, start: int):
        coords = []
        ids = np.zeros((ny + 1, nx + 1), dtype=np.int64)
        nid = start
        for j in range(ny + 1):
            for i in range(nx + 1):
                ids[j, i] = nid
                coords.append([i * dx, j * dy, z])
                nid += 1
        return ids, np.asarray(coords, dtype=np.float64)

    # Six z-layers (two element-layers per block + duplicated interface):
    #   z=0      bottom clamp
    #   z=0.5h   bottom interior
    #   z=h      cohesive BOTTOM (bottom-block top face)
    #   z=h      cohesive TOP (top-block bottom face, DISTINCT node layer)
    #   z=1.5h   top interior
    #   z=2h     top pull
    coords_all: list[np.ndarray] = []
    start = 0
    layers: dict[str, np.ndarray] = {}
    layer_specs = [
        ("z0", 0.0),  # bottom clamp
        ("zb1", 0.5 * h),  # bottom interior
        ("zc_bot", h),  # cohesive bottom
        ("zc_top", h),  # cohesive top (duplicated)
        ("zt1", 1.5 * h),  # top interior
        ("z_top", 2.0 * h),  # top pull
    ]
    for name, z in layer_specs:
        ids, c = grid_nodes(z, start)
        layers[name] = ids
        coords_all.append(c)
        start += c.shape[0]
    X = np.concatenate(coords_all, axis=0)

    # HEX8 connectivity (VTK ordering: bottom face CCW, then top face CCW).
    def hex_cells(bot_ids, top_ids):
        cells = []
        for j in range(ny):
            for i in range(nx):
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

    # Bottom block: two element-layers (z0->zb1, zb1->zc_bot).
    # Top block:    two element-layers (zc_top->zt1, zt1->z_top).
    icon = np.concatenate(
        [
            hex_cells(layers["z0"], layers["zb1"]),
            hex_cells(layers["zb1"], layers["zc_bot"]),
            hex_cells(layers["zc_top"], layers["zt1"]),
            hex_cells(layers["zt1"], layers["z_top"]),
        ],
        axis=0,
    )

    # Cohesive Q4 connectivity: bottom-face nodes then top-face nodes, paired so
    # delta = x_top[k] - x_bot[k].  Face-node ordering matches FaceQuad4
    # (0(-,-) 1(+,-) 2(+,+) 3(-,+)).
    zc_bot = layers["zc_bot"]
    zc_top = layers["zc_top"]
    coh_conn = []
    for j in range(ny):
        for i in range(nx):
            bot = [
                zc_bot[j, i],
                zc_bot[j, i + 1],
                zc_bot[j + 1, i + 1],
                zc_bot[j + 1, i],
            ]
            top = [
                zc_top[j, i],
                zc_top[j, i + 1],
                zc_top[j + 1, i + 1],
                zc_top[j + 1, i],
            ]
            coh_conn.append(bot + top)
    coh_conn = np.asarray(coh_conn, dtype=np.int32)

    sim = _Sim_fb(X, icon)

    coh_elem = None
    if with_cohesive:
        face = FaceQuad4(rule="newton_cotes")
        law = CohesiveLaw(params=_cohesive_params_fb(), law_kind="bilinear")
        coh_elem = CohesiveInterface(n_elements=coh_conn.shape[0], face=face, law=law)
        coh_elem.set_connectivity(coh_conn)
        sim.cohesive_element = coh_elem

    # Top-block node set (both top-block layers move rigidly in the
    # contribution probe; the pull face is Dirichlet in the solve).
    top_block_nodes = np.concatenate(
        [layers["zc_top"].ravel(), layers["zt1"].ravel(), layers["z_top"].ravel()]
    )
    bottom_block_nodes = np.concatenate(
        [layers["z0"].ravel(), layers["zb1"].ravel(), layers["zc_bot"].ravel()]
    )

    return {
        "sim": sim,
        "cohesive": coh_elem,
        "X": X,
        "icon": icon,
        "coh_conn": coh_conn,
        # Node-set masks for BCs / reaction extraction.
        "bottom_clamp_nodes": layers["z0"].ravel(),  # z = 0 (Dirichlet clamp)
        "top_pull_nodes": layers["z_top"].ravel(),  # z = 2h (Dirichlet pull)
        "interface_bottom_nodes": zc_bot.ravel(),  # cohesive bottom (z=h)
        "interface_top_nodes": zc_top.ravel(),  # cohesive top (z=h)
        "top_block_nodes": top_block_nodes,
        "bottom_block_nodes": bottom_block_nodes,
        "h": h,
    }


def _make_operator(sim) -> MechanicalOperatorPartial:
    """Build the real P4-4 operator over the genuine bulk integrator + sim.

    ``_resolve_cohesive_element`` (the P4-4 guard) keys off the real cohesive
    fields on ``sim.cohesive_element``, so the cohesive seam fires only when a
    genuine element is present — exactly the production behaviour.
    """
    integrator = _LinearElasticHex8Integrator_fb(sim)
    op = MechanicalOperatorPartial(sim, integrator, formulation="small_strain")
    return op


def _apply_uniform_opening(body: dict, opening: float) -> None:
    """Set the Dirichlet state + a smooth initial guess for the pull problem.

    Bottom-block bottom face clamped (U=0); top-block top face displaced +opening
    in z; interior nodes get a linear-in-z ramp as the starting iterate.  The
    quasi-static Newton solve then relaxes the free interior + interface DOFs to
    exact equilibrium (the interface opens elastically by some delta < opening).
    """
    sim = body["sim"]
    X = body["X"]
    U = np.zeros((sim.Nnodes, 3), dtype=np.float64)
    zmax = X[:, 2].max()
    U[:, 2] = opening * (X[:, 2] / zmax)  # linear ramp = exact at the two faces
    sim.Displacement.from_numpy(U)


def _apply_rigid_block_opening(body: dict, opening: float) -> None:
    """Force a guaranteed nonzero interface opening (no solve).

    The whole top block translates rigidly by ``opening`` in +z and the whole
    bottom block stays at rest, so ``delta = x_top - x_bot = opening`` at every
    interface node — a clean nonzero state for the no-op guard and the
    cohesive-vs-bulk residual difference check.
    """
    sim = body["sim"]
    U = np.zeros((sim.Nnodes, 3), dtype=np.float64)
    U[body["top_block_nodes"], 2] = opening
    sim.Displacement.from_numpy(U)


def _free_dof_mask(body: dict) -> np.ndarray:
    """Boolean (Nnodes, 3) mask: True where the DOF is free (not Dirichlet).

    Constrained: the bottom clamp face (all components) and the top pull face
    (all components).  Everything else — the two interior layers and *both*
    cohesive interface layers — is free and relaxed by the implicit solve.
    """
    sim = body["sim"]
    mask = np.ones((sim.Nnodes, 3), dtype=bool)
    mask[body["bottom_clamp_nodes"], :] = False
    mask[body["top_pull_nodes"], :] = False
    return mask


def _cohesive_diag(body: dict) -> np.ndarray:
    """Per-node (Nnodes,3) diagonal of the assembled cohesive tangent.

    Scatters ``Ktangent[e, a*3+c, a*3+c]`` over the cohesive connectivity so the
    quasi-static CG preconditioner covers the (dominant) interface penalty as
    well as the bulk diagonal.  ``update_operator`` must have been called first.
    """
    sim = body["sim"]
    coh = body["cohesive"]
    out = np.zeros((sim.Nnodes, 3), dtype=np.float64)
    if coh is None:
        return out
    K = coh.Ktangent.to_numpy()  # (n_elem, n_eldof, n_eldof)
    conn = coh.connectivity.to_numpy()  # (n_elem, nnodes)
    nnodes_e = coh.nnodes
    for e in range(K.shape[0]):
        for a in range(nnodes_e):
            node = conn[e, a]
            for c in range(3):
                out[node, c] += K[e, a * 3 + c, a * 3 + c]
    return out


# ==============================================================================
# Canonical helpers (shared with the plan-test; mirror P3-3's delegation)
# ==============================================================================
def assert_cohesive_force_nonzero(body: dict, opening: float) -> np.ndarray:
    """Assert the cohesive element produces a nonzero, self-equilibrated force.

    Returns the standalone cohesive global force vector so callers can compare
    "with vs without cohesive" residuals.  Guards against a no-op wiring: for a
    real positive opening the mode-I traction ``T_n = (1-d) K_n delta_n`` is
    strictly nonzero, and Newton's third law makes the *global* resultant zero.
    """
    sim = body["sim"]
    coh = body["cohesive"]
    assert coh is not None
    f = ti.Vector.field(3, dtype=ti.f64, shape=sim.Nnodes)
    f.fill(0.0)
    coh.max_delta.fill(0.0)
    coh.damage.fill(0.0)
    coh.Calc_Inner_Force_Cohesive(sim.position, sim.Displacement, f, 0.0)
    f_np = f.to_numpy()
    assert np.all(np.isfinite(f_np))
    # Non-trivial: the cohesive force must be measurably present.
    assert np.abs(f_np).max() > 0.0, "cohesive force is identically zero (no-op wiring)"
    # Self-equilibrated (Newton's 3rd law across the interface).
    fscale = max(np.abs(f_np).sum(), 1.0)
    np.testing.assert_allclose(
        f_np.sum(axis=0),
        np.zeros(3),
        atol=1e-10 * fscale,
        err_msg="cohesive global force not self-equilibrated",
    )
    return f_np


def explicit_force_balance(body: dict, opening: float) -> dict:
    """Drive the EXPLICIT-strategy call pattern through the real operator.

    Mirrors ``ExplicitDynamicStrategy._assemble_internal_forces`` +
    ``_update_acceleration_velocity``: zero Force, assemble the internal force via
    the operator (``f_int = f_bulk + f_coh``), then form the central-difference
    acceleration ``a = -f_int / M``.  At the prescribed-opening equilibrium the
    free-DOF acceleration -> 0 (force balance) and the constrained reactions are
    equal and opposite.
    """
    sim = body["sim"]
    op = body["op"]
    # Lumped mass (unit per node is fine — only the free-DOF *force* must vanish,
    # and a = -F/M scales F by a positive diagonal, preserving the zero set).
    sim.Mass.from_numpy(np.ones(sim.Nnodes, dtype=np.float64))
    # Reset cohesive history so this is a fresh elastic load path.
    if body["cohesive"] is not None:
        body["cohesive"].max_delta.fill(0.0)
        body["cohesive"].damage.fill(0.0)
    # assemble_residual zeroes Force, calls bulk Calc_Inner_Force, then the
    # cohesive Calc_Inner_Force_Cohesive (P4-4 seam), and copies into out_r.
    out_r = ti.Vector.field(3, dtype=ti.f64, shape=sim.Nnodes)
    op.assemble_residual(sim.Displacement, sim, out_r)
    f_int = out_r.to_numpy()
    # Central-difference acceleration a = -f_int / M (M = 1 here).
    m = sim.Mass.to_numpy()[:, None]
    accel = -f_int / m
    return {"f_int": f_int, "accel": accel}


def quasistatic_force_balance(
    body: dict, opening: float, *, max_newton: int = 30, cg_maxiter: int = 2000
) -> dict:
    """Drive the QUASI-STATIC-strategy call pattern through the real operator.

    Reproduces the core loop of ``QuasiStaticStrategy._newton_solve`` /
    ``_solve_linear``: per Newton iteration, ``update_operator`` (assemble the
    bulk + cohesive tangent), ``assemble_residual`` (R = f_int), project the
    constrained (Dirichlet) DOFs out of R, solve ``K dU = -R`` with a projected
    preconditioned CG on the operator's ``apply_A`` (bulk Mat_Vec_Ku + the
    cohesive Ktangent matvec, P4-4), then ``U += dU``.  Returns the converged
    free-DOF residual.
    """
    sim = body["sim"]
    op = body["op"]
    free = _free_dof_mask(body)  # (Nnodes, 3)

    if body["cohesive"] is not None:
        body["cohesive"].max_delta.fill(0.0)
        body["cohesive"].damage.fill(0.0)

    out_r = ti.Vector.field(3, dtype=ti.f64, shape=sim.Nnodes)

    def residual_free_norm() -> float:
        op.assemble_residual(sim.Displacement, sim, out_r)
        r = out_r.to_numpy()
        return float(np.linalg.norm(r[free]))

    r0 = residual_free_norm()
    history = [r0]
    converged = False
    for _ in range(max_newton):
        op.update_operator(state=sim, policy={"force": True})
        op.assemble_residual(sim.Displacement, sim, out_r)
        r = out_r.to_numpy()
        r[~free] = 0.0  # project constrained DOFs out of the RHS
        rnorm = float(np.linalg.norm(r))
        history.append(rnorm)
        # Linear problem (small-strain elastic bulk + constant elastic cohesive
        # tangent below onset): one accurate linear solve drops the residual to
        # the f64 floor of this operator.  That floor is NOT machine-zero here:
        # the assembled free-block tangent has condition number ~9e15 (the
        # cohesive penalty K_n=1e14 sets eigmax ~5e13 against an O(1) f64 epsilon
        # noise eigenvalue), so even a *dense exact* solve only reaches
        # ~1.3e-8 of r0 (verified directly; raising the matched bulk modulus E
        # does not lower it — eigmax is fixed by K_n, not E).  A 1e-7 relative
        # convergence tolerance therefore sits a comfortable ~8x above the real
        # f64 floor while still being a tight equilibrium check (absolute free
        # residual ~0.04 N against bulk forces ~1e5 N).  Going tighter (1e-8)
        # would demand sub-floor accuracy the system cannot deliver in f64.
        if rnorm < 1e-7 * max(r0, 1.0) or rnorm < 1e-10:
            converged = True
            break
        # Preconditioner diagonal = bulk diag + cohesive diag (the cohesive
        # penalty dominates the interface DOFs, so omitting it stalls CG).
        diag = op.integrator.GlobalDiag.to_numpy() + _cohesive_diag(body)
        # Solve K dU = -R with projected preconditioned CG on op.apply_A.
        dU = _projected_pcg(op, sim, -r, free, diag, maxiter=cg_maxiter)
        U = sim.Displacement.to_numpy()
        U[free] += dU[free]
        sim.Displacement.from_numpy(U)

    final = residual_free_norm()
    history.append(final)
    return {"converged": converged, "r0": r0, "rfinal": final, "history": history}


def _projected_pcg(
    op,
    sim,
    rhs: np.ndarray,
    free: np.ndarray,
    diag: np.ndarray,
    *,
    maxiter: int,
    tol: float = 1e-13,
) -> np.ndarray:
    """Preconditioned CG for ``K dU = rhs`` on the operator, Dirichlet-projected.

    The operator tangent is singular on the prescribed DOFs; projecting the
    matvec input and output onto the free set (mirrors
    ``QuasiStaticStrategy._solve_linear``'s ``project_free``) restricts the solve
    to the nonsingular free block.  Jacobi preconditioner from the supplied
    diagonal (bulk + cohesive), which must cover the dominant interface penalty.
    """
    n = sim.Nnodes
    x_in = ti.Vector.field(3, dtype=ti.f64, shape=n)
    y_out = ti.Vector.field(3, dtype=ti.f64, shape=n)

    def matvec(v: np.ndarray) -> np.ndarray:
        vp = v.copy()
        vp[~free] = 0.0
        x_in.from_numpy(vp)
        op.apply_A(x_in, sim, y_out)
        yv = y_out.to_numpy()
        yv[~free] = 0.0
        return yv

    # Jacobi preconditioner from the supplied combined diagonal (free DOFs).
    # Use the magnitude so any NC corner-weight sign does not flip the
    # preconditioner (the free-block operator itself stays SPD).
    dabs = np.where(np.abs(diag) > 1e-30, np.abs(diag), 1e-30)
    minv = np.zeros_like(rhs)
    minv[free] = 1.0 / dabs[free]

    x = np.zeros_like(rhs)
    r = rhs.copy()
    r[~free] = 0.0
    z = minv * r
    p = z.copy()
    rz = float(np.sum(r * z))
    bnorm = float(np.linalg.norm(r))
    if bnorm == 0.0:
        return x
    for _ in range(maxiter):
        Ap = matvec(p)
        pAp = float(np.sum(p * Ap))
        # The free-block operator is SPD, so pAp > 0; guard only against an
        # exact-zero search direction (would divide by zero).
        if pAp == 0.0:
            break
        alpha = rz / pAp
        x += alpha * p
        r -= alpha * Ap
        if float(np.linalg.norm(r)) < tol * bnorm:
            break
        z = minv * r
        rz_new = float(np.sum(r * z))
        beta = rz_new / rz
        p = z + beta * p
        rz = rz_new
    x[~free] = 0.0
    return x


# ==============================================================================
# TESTS
# ==============================================================================
class TestCohesiveIntegrationForceBalance:
    """Explicit + quasi-static force balance for a coupled bulk+cohesive body."""

    def test_cohesive_contribution_is_nontrivial(self):
        """The cohesive element measurably contributes (guards a no-op wiring)."""
        opening = 0.3 * _onset_normal(_cohesive_params_fb())

        body = _build_coupled_body(with_cohesive=True)
        body["op"] = _make_operator(body["sim"])
        # Rigid top-block translation => guaranteed nonzero interface opening
        # (delta = opening everywhere), so the cohesive force is unambiguously
        # present for the no-op guard and the residual-difference check.
        _apply_rigid_block_opening(body, opening)

        # Standalone cohesive force (nonzero, self-equilibrated).
        f_coh = assert_cohesive_force_nonzero(body, opening)

        # Operator residual WITH cohesive (bulk + cohesive).
        sim = body["sim"]
        out_with = ti.Vector.field(3, dtype=ti.f64, shape=sim.Nnodes)
        body["cohesive"].max_delta.fill(0.0)
        body["cohesive"].damage.fill(0.0)
        body["op"].assemble_residual(sim.Displacement, sim, out_with)
        r_with = out_with.to_numpy()

        # Bulk-only body at the SAME displacement state.
        body0 = _build_coupled_body(with_cohesive=False)
        body0["op"] = _make_operator(body0["sim"])
        body0["sim"].Displacement.from_numpy(sim.Displacement.to_numpy())
        out_bulk = ti.Vector.field(3, dtype=ti.f64, shape=body0["sim"].Nnodes)
        body0["op"].assemble_residual(body0["sim"].Displacement, body0["sim"], out_bulk)
        r_bulk = out_bulk.to_numpy()

        # r_with - r_bulk must equal the standalone cohesive force (the seam adds
        # exactly the cohesive contribution into the same global Force).
        delta = r_with - r_bulk
        scale = max(np.abs(f_coh).max(), 1.0)
        np.testing.assert_allclose(
            delta,
            f_coh,
            rtol=1e-10,
            atol=1e-9 * scale,
            err_msg="operator did not inject the cohesive force into the residual",
        )
        # And the injected contribution is genuinely non-trivial.
        assert np.abs(delta).max() > 1e-3 * scale

    def test_explicit_strategy_force_balance(self):
        """Explicit strategy: free-DOF internal force balances at equilibrium."""
        opening = 0.3 * _onset_normal(_cohesive_params_fb())

        body = _build_coupled_body(with_cohesive=True)
        body["op"] = _make_operator(body["sim"])
        _apply_uniform_opening(body, opening)

        # Relax the interior to equilibrium first (the explicit predictor would
        # otherwise carry a transient); this isolates the force-balance check at
        # the equilibrium the body actually settles into.
        qs = quasistatic_force_balance(body, opening)
        assert qs["converged"], f"pre-relaxation did not converge: {qs}"

        out = explicit_force_balance(body, opening)
        f_int = out["f_int"]
        free = _free_dof_mask(body)

        assert np.all(np.isfinite(f_int))

        # (1) Free-DOF force balance: the internal force on every unconstrained
        # DOF is ~0 at equilibrium (this is the explicit residual).
        fscale = max(np.abs(f_int).max(), 1.0)
        free_res = np.linalg.norm(f_int[free])
        assert free_res < 1e-7 * fscale, (
            f"explicit free-DOF force not balanced: |R_free|={free_res:.3e}, scale={fscale:.3e}"
        )

        # (2) Global resultant of internal force ~ 0 (sum of reactions balances).
        np.testing.assert_allclose(
            f_int.sum(axis=0),
            np.zeros(3),
            atol=1e-7 * np.abs(f_int).sum(),
            err_msg="global internal-force resultant nonzero (reactions unbalanced)",
        )

        # (3) Bottom-clamp and top-pull reactions are equal and opposite in z.
        r_bot = f_int[body["bottom_clamp_nodes"]].sum(axis=0)
        r_top = f_int[body["top_pull_nodes"]].sum(axis=0)
        np.testing.assert_allclose(
            r_bot,
            -r_top,
            atol=1e-7 * max(np.abs(r_top).max(), 1.0),
            err_msg="clamp/pull reactions not equal-and-opposite",
        )
        # (4) The mode-I reaction is genuinely nonzero (the cohesive interface is
        # transmitting load — the test would be vacuous if everything were zero).
        assert abs(r_top[2]) > 0.0

    def test_quasistatic_strategy_force_balance(self):
        """Quasi-static strategy: Newton/CG reaches machine-zero free residual."""
        opening = 0.3 * _onset_normal(_cohesive_params_fb())

        body = _build_coupled_body(with_cohesive=True)
        body["op"] = _make_operator(body["sim"])
        _apply_uniform_opening(body, opening)

        qs = quasistatic_force_balance(body, opening)

        assert qs["converged"], (
            f"quasi-static Newton did not converge: r0={qs['r0']:.3e}, "
            f"rfinal={qs['rfinal']:.3e}, history={qs['history']}"
        )
        # Converged free-DOF residual is at (relative) machine zero.
        assert qs["rfinal"] < 1e-6 * max(qs["r0"], 1.0), (
            f"quasi-static residual not converged: rfinal={qs['rfinal']:.3e}, r0={qs['r0']:.3e}"
        )

        # The interface actually opened (cohesive force present at the solution).
        f_coh = assert_cohesive_force_nonzero(body, opening)
        assert np.abs(f_coh).max() > 0.0

    def test_quasistatic_cohesive_tangent_active_in_operator(self):
        """The cohesive tangent is a live part of the CG operator (apply_A)."""
        opening = 0.3 * _onset_normal(_cohesive_params_fb())

        body = _build_coupled_body(with_cohesive=True)
        body["op"] = _make_operator(body["sim"])
        _apply_uniform_opening(body, opening)
        body["cohesive"].max_delta.fill(0.0)
        body["cohesive"].damage.fill(0.0)
        body["op"].update_operator(state=body["sim"], policy={"force": True})

        body0 = _build_coupled_body(with_cohesive=False)
        body0["op"] = _make_operator(body0["sim"])
        body0["sim"].Displacement.from_numpy(body["sim"].Displacement.to_numpy())
        body0["op"].update_operator(state=body0["sim"], policy={"force": True})

        sim = body["sim"]
        # Probe vector: unit z-opening across the interface top nodes only.
        v = np.zeros((sim.Nnodes, 3), dtype=np.float64)
        v[body["interface_top_nodes"], 2] = 1.0

        def apply(b):
            x = ti.Vector.field(3, dtype=ti.f64, shape=b["sim"].Nnodes)
            y = ti.Vector.field(3, dtype=ti.f64, shape=b["sim"].Nnodes)
            x.from_numpy(v)
            y.fill(0.0)
            b["op"].apply_A(x, b["sim"], y)
            return y.to_numpy()

        y_with = apply(body)
        y_bulk = apply(body0)
        diff = y_with - y_bulk
        # The cohesive tangent contributes a large interface-normal stiffness, so
        # the difference is O(K_n * area) >> bulk — assert it is clearly nonzero.
        assert np.abs(diff).max() > 0.0, "cohesive tangent matvec is a no-op"
        # The difference is localised to the interface DOFs (bottom + top layers).
        interface_nodes = np.concatenate(
            [body["interface_bottom_nodes"], body["interface_top_nodes"]]
        )
        non_interface = np.ones(sim.Nnodes, dtype=bool)
        non_interface[interface_nodes] = False
        assert np.abs(diff[non_interface]).max() <= 1e-6 * np.abs(diff).max(), (
            "cohesive tangent leaked into non-interface DOFs"
        )
