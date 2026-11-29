"""``CohesiveInterface`` (FaceQuad8 / FaceQuad4): objectivity, quadrature, tangent and balance.

Rigid rotation rotates the nodal forces, nodal Newton-Cotes integration cures the Q8
Gauss traction overshoot, the tangent matches finite differences and forces self-equilibrate.
"""

import gc

import numpy as np
import pytest
import taichi as ti

# ==============================================================================
# Material parameters (re-uses the self-consistent P1-1 / P1-3 probe set so the
# bilinear traction-separation triangle is valid: delta_mf > delta_m0).
# ==============================================================================


def _cohesive_params():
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


def _onset_normal(p):
    """Single-mode normal onset separation delta_n0 = sigma_n / K_n."""
    return p["sigma_n"] / p["K_n"]


# ==============================================================================
# Fixtures / Taichi scope
# ==============================================================================


@pytest.fixture(autouse=True)
def ti_scope():
    """f64 CPU Taichi scope, reset between tests (history fields are stateful)."""
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    yield
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)


# ==============================================================================
# Geometry builders
# ==============================================================================
#
# A single cohesive element bonds a *bottom* face and a *top* face.  The two
# faces share the same in-plane (xi, eta) -> (x, y) layout; the opening is the
# top-minus-bottom displacement.  Reference faces are coincident (zero-thickness
# interface), exactly as the 2-D CohesiveElements tests build them.


def _quad4_face_xy(size=1.0):
    """Reference (x, y) corner coordinates for a ``size`` x ``size`` Q4 face.

    Node order matches ``FaceQuad4``: 0(-,-) 1(+,-) 2(+,+) 3(-,+).
    """
    h = 0.5 * size
    return np.array(
        [
            [-h, -h],
            [h, -h],
            [h, h],
            [-h, h],
        ]
    )


def _quad8_face_xy(size=1.0):
    """Reference (x, y) coordinates for a ``size`` x ``size`` Q8 serendipity face.

    Node order matches ``FaceQuad8``: corners 0-3, then mid-edges
    4(0-1), 5(1-2), 6(2-3), 7(3-0).
    """
    h = 0.5 * size
    return np.array(
        [
            [-h, -h],  # 0 corner
            [h, -h],  # 1 corner
            [h, h],  # 2 corner
            [-h, h],  # 3 corner
            [0.0, -h],  # 4 mid 0-1
            [h, 0.0],  # 5 mid 1-2
            [0.0, h],  # 6 mid 2-3
            [-h, 0.0],  # 7 mid 3-0
        ]
    )


def _build_element(face_kind="quad8", rule="newton_cotes", size=1.0):
    """Construct a single-element ``CohesiveInterface`` + its reference geometry.

    Returns ``(elem, X_np, face_xy)`` where ``X_np`` is the (2*nface, 3)
    reference node coordinate array (bottom face nodes then top face nodes, both
    on the z=0 plane), and ``face_xy`` is the (nface, 2) in-plane layout.
    """
    from ticonstit.Cohesive import CohesiveLaw
    from tifem.Elements.CohesiveInterface import CohesiveInterface
    from tifem.Ref_elements.face_elements import FaceQuad4, FaceQuad8

    if face_kind == "quad8":
        face = FaceQuad8(rule=rule)
        face_xy = _quad8_face_xy(size)
    elif face_kind == "quad4":
        face = FaceQuad4(rule=rule)
        face_xy = _quad4_face_xy(size)
    else:
        raise ValueError(f"unknown face_kind {face_kind!r}")

    law = CohesiveLaw(params=_cohesive_params(), law_kind="bilinear")
    elem = CohesiveInterface(n_elements=1, face=face, law=law)

    nface = elem.nface
    # Reference geometry: bottom and top faces coincident on z = 0.
    X_np = np.zeros((2 * nface, 3), dtype=np.float64)
    X_np[:nface, :2] = face_xy
    X_np[nface:, :2] = face_xy

    # Connectivity: bottom face nodes 0..nface-1, top face nodes nface..2nface-1.
    conn = np.arange(2 * nface, dtype=np.int32).reshape(1, 2 * nface)
    elem.set_connectivity(conn)
    return elem, X_np, face_xy


def _to_fields(X_np, U_np):
    """Build (X, U, Force) vec3 ti.fields sized for the node set."""
    nnodes = X_np.shape[0]
    X = ti.Vector.field(3, dtype=ti.f64, shape=nnodes)
    U = ti.Vector.field(3, dtype=ti.f64, shape=nnodes)
    Force = ti.Vector.field(3, dtype=ti.f64, shape=nnodes)
    X.from_numpy(X_np)
    U.from_numpy(U_np)
    Force.fill(0.0)
    return X, U, Force


def _internal_force(elem, X_np, U_np):
    """Assemble the global internal force vector for the given (X, U)."""
    X, U, Force = _to_fields(X_np, U_np)
    elem.Calc_Inner_Force_Cohesive(X, U, Force, dt=0.0)
    return Force.to_numpy()


def _reset_history(elem):
    """Zero the element's irreversible history (fresh load path)."""
    elem.max_delta.fill(0.0)
    elem.damage.fill(0.0)


# ==============================================================================
# Test 1 -- 3-D objectivity under rigid rotation (TCR-501 ported to 3-D)
# ==============================================================================


def _rotation_matrix():
    """An arbitrary proper rotation (det = +1), composed of three axis turns."""
    a, b, c = 0.37, -0.81, 1.23  # rad, arbitrary
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    Rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    Q = Rz @ Ry @ Rx
    return Q


@pytest.mark.parametrize("face_kind", ["quad8", "quad4"])
def test_objectivity_under_rigid_rotation(face_kind):
    """Internal force is frame-invariant: rotate geometry + opening by Q and the force on each node rotates by the same Q (3-D port of."""
    p = _cohesive_params()
    dn0 = _onset_normal(p)

    elem, X_np, _ = _build_element(face_kind=face_kind, rule="newton_cotes")
    nface = elem.nface

    # Arbitrary mixed opening: uniform normal + uniform in-plane shear of the
    # top face relative to the bottom (elastic, below onset).
    open_n = 0.3 * dn0  # normal (z)
    open_s = 0.2 * dn0  # shear (x)
    U_np = np.zeros((2 * nface, 3), dtype=np.float64)
    U_np[nface:, 2] = open_n  # top face opens in +z
    U_np[nface:, 0] = open_s  # top face slides in +x

    _reset_history(elem)
    f_ref = _internal_force(elem, X_np, U_np)

    # Rigid rotation of BOTH geometry and displacement field by Q.
    Q = _rotation_matrix()
    X_rot = X_np @ Q.T
    U_rot = U_np @ Q.T

    _reset_history(elem)
    f_rot = _internal_force(elem, X_rot, U_rot)

    # Frame invariance: f_rot[node] == Q @ f_ref[node] for every node.
    f_ref_rot = f_ref @ Q.T
    assert np.all(np.isfinite(f_rot))
    # Tight f64 tolerance: a rigid rotation must hold to roundoff.
    scale = max(np.abs(f_ref).max(), 1.0)
    np.testing.assert_allclose(
        f_rot,
        f_ref_rot,
        rtol=1e-9,
        atol=1e-9 * scale,
        err_msg=f"objectivity violated for face_kind={face_kind}",
    )


# ==============================================================================
# Test 2 -- Newton-Cotes vs Gauss traction oscillation (Q8)
# ==============================================================================


def test_newton_cotes_vs_gauss_traction_oscillation():
    """Q8 serendipity traction oscillation: 3x3 Gauss overshoots the nodal opening bounds at its interior points; closed Newton-Cotes (nodal) does not."""
    from tifem.Ref_elements.face_elements import FaceQuad8

    # Nodal opening field, bounded in [delta_lo, delta_hi], with corner/mid-side
    # contrast (the high-frequency pattern the serendipity basis overshoots).
    delta_lo, delta_hi = 0.0, 1.0
    nodal_open = np.array(
        [delta_lo] * 4 + [delta_hi] * 4, dtype=np.float64
    )  # corners 0-3 closed, mid-sides 4-7 open

    def gp_recovered_openings(rule):
        face = FaceQuad8(rule=rule)
        vals = []
        for xi, eta in face.GP_coords:
            N = np.asarray(face.ShapeFunction(xi, eta))
            vals.append(float(N @ nodal_open))
        return np.array(vals)

    rec_gauss = gp_recovered_openings("gauss")
    rec_nc = gp_recovered_openings("newton_cotes")

    span = delta_hi - delta_lo

    # --- Gauss OSCILLATES: at least one interior GP overshoots the nodal range.
    assert rec_gauss.max() > delta_hi + 0.1 * span, (
        f"expected Gauss to overshoot the nodal opening range "
        f"[{delta_lo}, {delta_hi}]; got max={rec_gauss.max()}"
    )

    # --- Newton-Cotes is NON-oscillatory: every GP opening stays in bounds. ---
    tol = 1e-12 * max(abs(delta_hi), 1.0)
    assert rec_nc.min() >= delta_lo - tol and rec_nc.max() <= delta_hi + tol, (
        f"expected NC GP openings inside [{delta_lo}, {delta_hi}] "
        f"(no overshoot); got min={rec_nc.min()}, max={rec_nc.max()}"
    )

    # Quantitative: Gauss has a strictly larger recovered-opening spread (the
    # oscillation), NC the smaller (lumped) spread.
    nc_ptp = np.ptp(rec_nc)
    gauss_ptp = np.ptp(rec_gauss)
    assert gauss_ptp > nc_ptp, (
        f"NC recovered-opening spread should be smaller than Gauss; "
        f"nc_ptp={nc_ptp}, gauss_ptp={gauss_ptp}"
    )

    # Cross-check at the element level: under a *uniform* opening both rules give
    # the identical consistent nodal force (they integrate int N_a exactly), so
    # the distinction above is genuinely the non-uniform oscillation, not a
    # difference in total integrated force.
    p = _cohesive_params()
    open_n = 0.3 * _onset_normal(p)

    def uniform_nodal_force(rule):
        elem, X_np, _ = _build_element(face_kind="quad8", rule=rule)
        nf = elem.nface
        U_np = np.zeros((2 * nf, 3), dtype=np.float64)
        U_np[nf:, 2] = open_n
        _reset_history(elem)
        return _internal_force(elem, X_np, U_np)[nf : 2 * nf, 2]

    np.testing.assert_allclose(
        uniform_nodal_force("gauss"),
        uniform_nodal_force("newton_cotes"),
        rtol=1e-9,
        err_msg="uniform-opening nodal forces should match across rules",
    )


# ==============================================================================
# Test 3 -- element tangent vs central finite difference (both providers)
# ==============================================================================


def _assert_tangent_matches_fd(face_kind, rule="newton_cotes"):
    """Compare ``Calc_Element_Stiffness_Cohesive`` to central FD of the internal
    force w.r.t. nodal displacements, for one face provider.

    Regime choice (documented):
    ``Ktangent`` is the consistent tangent of the internal force,
    ``K = sum_gp s_ab N_a N_b * (R^T D_local R) detJ w`` evaluated at the base
    state.  With a *flat* reference midsurface (z = 0) and a top-minus-bottom
    opening the midsurface stays flat, so ``detJ``/``R`` are constant to first
    order in any DOF perturbation and the geometric-stiffness contribution to
    ``df/du`` is numerically negligible — the FD therefore measures the same
    material tangent the element assembles (verified: the match reaches ~1e-7,
    i.e. it is FD-roundoff-limited, not geometry-limited).

    Two regime choices keep the comparison clean:

      * **Mixed opening with a nonzero shear component** (normal +z *and* a
        small in-plane +x shear), elastic (mixed magnitude below onset).  The
        nonzero shear is deliberate: the element's shear-shear modulus uses the
        secant ``Ts_sec = T_s / delta_s`` and the unit shear direction
        ``m = (delta_s1, delta_s2)/delta_s``.  At *exactly* ``delta_s = 0`` both
        degenerate (``T_s = 0``, ``m = 0``) and the in-plane shear stiffness
        drops out of ``Ktangent`` while the true ``df/du`` (excited by a
        transverse FD perturbation) is ``(1-d)K_s``.  A small finite shear makes
        ``Ts_sec = (1-d)K_s`` (the exact elastic tangent) and ``m`` well-defined,
        so the assembled modulus matches the FD.  (At zero shear the element's
        secant-form shear stiffness is only correct in the delta_s -> 0+ limit,
        not at the exact degenerate point — see the P3-2 finding in the report.)
      * **Elastic regime** (mixed opening below onset): the law tangent is the
        exact secant ``(1-d)K`` with zero off-diagonals and is symmetric, so the
        element's ``(D + D^T)/2`` symmetrisation is an identity and the
        consistent tangent is exact.
    """
    p = _cohesive_params()
    dn0 = _onset_normal(p)

    elem, X_np, _ = _build_element(face_kind=face_kind, rule=rule)
    nface = elem.nface
    nnodes = 2 * nface
    ndof = 3 * nnodes

    # Base state: uniform mixed opening (normal +z and a small +x shear),
    # elastic (mixed magnitude below onset).  The nonzero shear keeps the
    # in-plane shear frame and the secant shear modulus Ts_sec = (1-d)K_s
    # well-defined (see docstring).
    U_base = np.zeros((nnodes, 3), dtype=np.float64)
    U_base[nface:, 2] = 0.3 * dn0  # normal opening
    U_base[nface:, 0] = 0.15 * dn0  # in-plane shear opening

    # --- Analytic element tangent at the base state. ---
    X, U, _ = _to_fields(X_np, U_base)
    _reset_history(elem)
    elem.Calc_Element_Stiffness_Cohesive(X, U, 0.0)
    K_analytic = elem.Ktangent.to_numpy()[0]  # (ndof, ndof)

    # --- Central FD of the internal force w.r.t. every nodal DOF. ---
    # K_fd[:, j] = d f / d u_j ; f is the global internal force flattened.
    # The separations here are O(1e-7); the entries of K are O(K_n * area ~
    # 1e14), so f ~ 1e7 and central-FD roundoff scales like eps*|f|/(2h).  An
    # h-sweep at this state shows h=1e-11 (relative step ~1e-4) sits at the
    # roundoff/truncation sweet spot, matching the analytic tangent to ~1e-7;
    # smaller h (1e-12, 1e-13) inflates roundoff to 3e-5, 2e-4 respectively.
    h = 1.0e-11
    K_fd = np.zeros((ndof, ndof), dtype=np.float64)
    for j in range(ndof):
        node, comp = divmod(j, 3)

        U_p = U_base.copy()
        U_p[node, comp] += h
        _reset_history(elem)
        f_p = _internal_force(elem, X_np, U_p).reshape(-1)

        U_m = U_base.copy()
        U_m[node, comp] -= h
        _reset_history(elem)
        f_m = _internal_force(elem, X_np, U_m).reshape(-1)

        K_fd[:, j] = (f_p - f_m) / (2.0 * h)

    # Tolerance scaled to the tangent magnitude (entries ~ K_n * area ~ 1e14).
    scale = max(np.abs(K_analytic).max(), 1.0)
    np.testing.assert_allclose(
        K_analytic,
        K_fd,
        rtol=1e-6,
        atol=1e-6 * scale,
        err_msg=f"element tangent != FD(internal force) for {face_kind}",
    )


@pytest.mark.parametrize("face_kind", ["quad8", "quad4"])
def test_element_tangent_vs_finite_difference(face_kind):
    """Element tangent matches central FD of internal force (FaceQuad8 & Quad4)."""
    _assert_tangent_matches_fd(face_kind)


# ==============================================================================
# Test 3b -- zero-shear (pure mode-I) tangent regression (issue #424)
# ==============================================================================


@pytest.mark.parametrize("face_kind", ["quad8", "quad4"])
def test_element_tangent_inplane_shear_at_zero_shear(face_kind):
    """The in-plane shear tangent must NOT collapse at exactly ``delta_s = 0``."""
    p = _cohesive_params()
    dn0 = _onset_normal(p)
    assert p["K_n"] == p["K_s"]  # the diagonal-equality check relies on this

    elem, X_np, _ = _build_element(face_kind=face_kind, rule="newton_cotes")
    nface = elem.nface
    nnodes = 2 * nface

    # Pure normal opening -> delta_s == 0 at every GP; elastic (below onset).
    U_base = np.zeros((nnodes, 3), dtype=np.float64)
    U_base[nface:, 2] = 0.3 * dn0

    X, U, _ = _to_fields(X_np, U_base)
    _reset_history(elem)
    elem.Calc_Element_Stiffness_Cohesive(X, U, 0.0)
    K = elem.Ktangent.to_numpy()[0]

    diag = np.diag(K)
    kx = diag[0::3]  # in-plane shear (s1 ~ x)
    ky = diag[1::3]  # in-plane shear (s2 ~ y)
    kz = diag[2::3]  # normal (n ~ z)

    # Normal stiffness is present (the Newton-Cotes weight makes corner-node
    # diagonals negative, so test magnitude, not sign).
    assert np.abs(kz).max() > 0.0
    # #424: the in-plane shear diagonal must NOT have collapsed relative to the
    # normal channel (pre-fix |kx| ~ 0 while |kz| ~ K_n).
    assert np.abs(kx).max() > 0.5 * np.abs(kz).max(), (
        f"in-plane shear tangent collapsed at delta_s=0 for {face_kind} "
        f"(issue #424): max|kx|={np.abs(kx).max():.3e}, max|kz|={np.abs(kz).max():.3e}"
    )
    np.testing.assert_allclose(
        kx,
        kz,
        rtol=1e-9,
        err_msg=f"x-shear != normal diagonal at zero shear ({face_kind})",
    )
    np.testing.assert_allclose(
        ky,
        kz,
        rtol=1e-9,
        err_msg=f"y-shear != normal diagonal at zero shear ({face_kind})",
    )


# ==============================================================================
# Test 4 -- single-element force balance (self-equilibrium)
# ==============================================================================


@pytest.mark.parametrize("face_kind", ["quad8", "quad4"])
def test_single_element_force_balance(face_kind):
    """For an arbitrary opening the internal forces sum to zero (Newton's 3rd law across the interface): the bottom face force is the exact negative of the top face force at every face node, so the global sum vanishes."""
    p = _cohesive_params()
    dn0 = _onset_normal(p)

    elem, X_np, _ = _build_element(face_kind=face_kind, rule="newton_cotes")
    nface = elem.nface

    # Arbitrary mixed opening (normal + two-component shear, non-uniform).
    rng = np.random.default_rng(7)
    U_np = np.zeros((2 * nface, 3), dtype=np.float64)
    U_np[nface:, :] = (rng.random((nface, 3)) - 0.5) * (0.5 * dn0)
    # Bias toward opening so we get a real traction.
    U_np[nface:, 2] += 0.3 * dn0

    _reset_history(elem)
    f = _internal_force(elem, X_np, U_np)

    assert np.all(np.isfinite(f))

    total = f.sum(axis=0)  # global resultant
    fscale = max(np.abs(f).sum(), 1.0)
    np.testing.assert_allclose(
        total,
        np.zeros(3),
        atol=1e-10 * fscale,
        err_msg=f"internal force not self-equilibrated for {face_kind}",
    )

    # Stronger: per-face-node bottom force == -top force (action-reaction).
    f_bot = f[:nface]
    f_top = f[nface : 2 * nface]
    np.testing.assert_allclose(
        f_bot,
        -f_top,
        atol=1e-10 * fscale,
        err_msg="per-node action-reaction violated",
    )


def test_default_face_is_newton_cotes_quad8():
    from ticonstit.Cohesive import CohesiveLaw
    from tifem.Elements.CohesiveInterface import CohesiveInterface
    from tifem.Elements.protocols import CohesiveElementProtocol

    elem = CohesiveInterface(n_elements=1, law=CohesiveLaw(params=_cohesive_params()))
    assert isinstance(elem, CohesiveElementProtocol)
    assert elem.nface == 8
    assert elem.face.rule == "newton_cotes"


@pytest.mark.parametrize("rule", ["newton_cotes", "gauss"])
@pytest.mark.parametrize("face_kind", ["quad8", "quad4"])
def test_kernels_give_finite_force_and_symmetric_tangent(face_kind, rule):
    elem, X_np, _ = _build_element(face_kind=face_kind, rule=rule)
    assert elem.ndof == 3
    assert elem.nnodes == 2 * elem.nface
    assert elem.nGP == elem.face.nGP
    U_np = np.zeros_like(X_np)
    U_np[elem.nface :, 2] = 0.3 * _onset_normal(_cohesive_params())
    X, U, Force = _to_fields(X_np, U_np)
    elem.Calc_Inner_Force_Cohesive(X, U, Force, dt=0.0)
    elem.Calc_Element_Stiffness_Cohesive(X, U, 0.0)
    assert np.all(np.isfinite(Force.to_numpy()))
    K = elem.Ktangent.to_numpy()[0]
    assert np.all(np.isfinite(K))
    np.testing.assert_allclose(K, K.T, atol=1e-6, rtol=1e-8)
