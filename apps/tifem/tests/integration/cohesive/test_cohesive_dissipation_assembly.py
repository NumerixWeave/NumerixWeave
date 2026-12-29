"""Assembled incremental dissipation of ``CohesiveInterface`` and its provider.

``M = sum_gp w J m`` from the committed history at the current displacement, and ``dM/du``
with the area term, the moving local frame and the jump. Checked by central differences of
the assembled ``M`` along directions that open the interface, stretch its area, rotate its
frame and a random one, on a curved two-element patch whose points all load on the softening
branch (mixed mode, partly damaged); by invariance under a rigid rotation; on a driven DOF
(``dM/dlambda`` folded from the gradient, the gradient projected); and with regional
parameters.
"""

import gc

import numpy as np
import pytest
import taichi as ti

PARAMS = {
    "sigma_n": 30.0e6,
    "sigma_s": 60.0e6,
    "G_Ic": 280.0,
    "G_IIc": 800.0,
    "K_n": 1.0e14,
    "K_s": 4.0e13,
    "bk_eta": 1.45,
}
N_NODES = 16


@pytest.fixture(autouse=True)
def ti_scope():
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64)
    yield
    gc.collect()
    ti.reset()


def _geometry():
    """Two quad4 faces side by side, slightly curved (z depends on x, y) and of unequal size."""
    sq = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    right = np.array([[1.0, 0.0], [2.3, 0.1], [2.2, 1.2], [1.0, 1.0]])
    pts = []
    for face in (sq, right):
        xyz = np.c_[face, 0.05 * face[:, 0] ** 2 - 0.03 * face[:, 1]]
        pts += [xyz, xyz]  # bottom, top: coincident in the reference
    X = np.concatenate(pts) * 1.0e-3  # mm-sized faces
    conn = np.array([[0, 1, 2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13, 14, 15]], dtype=np.int32)
    return X, conn


def _base_displacement(X):
    """Both faces moved and rotated a little (frame and area away from the reference) and the
    top faces opened on the softening branch in mixed mode."""
    rng = np.random.default_rng(5)
    U = 2.0e-5 * rng.standard_normal(X.shape)
    for e in range(2):
        bot, top = slice(8 * e, 8 * e + 4), slice(8 * e + 4, 8 * e + 8)
        U[top] = U[bot] + np.array([3.0e-6, -2.0e-6, 6.0e-6]) + 4.0e-7 * rng.standard_normal((4, 3))
    return U


def _build(point_params=None, damage=None, eta_visc=0.0):
    from ticonstit.Cohesive import CohesiveLaw
    from tifem.Elements.CohesiveInterface import CohesiveInterface
    from tifem.Ref_elements.face_elements import FaceQuad4
    from tifem.Sim_managers.strategies._dissipation_control import InterfaceDissipation

    X_np, conn = _geometry()
    law = CohesiveLaw(params={**PARAMS, "eta_visc": eta_visc}, law_kind="bk")
    coh = CohesiveInterface(2, face=FaceQuad4(rule="gauss"), law=law, point_params=point_params)
    coh.set_connectivity(conn)
    if damage is not None:
        coh.damage.from_numpy(np.asarray(damage, dtype=np.float64))
    X = ti.Vector.field(3, ti.f64, shape=N_NODES)
    U = ti.Vector.field(3, ti.f64, shape=N_NODES)
    X.from_numpy(X_np)
    U.from_numpy(_base_displacement(X_np))
    return coh, X, U, law, InterfaceDissipation


def _state(coh, X, U):
    """Per point: loading (trial damage above committed), not saturated, not at onset."""
    d_new = coh.damage_new
    f = ti.Vector.field(3, ti.f64, shape=N_NODES)
    f.fill(0.0)
    coh.Calc_Inner_Force_Cohesive(X, U, f, commit=False)
    return coh.damage.to_numpy(), d_new.to_numpy()


DAMAGE = np.array([[0.0, 0.3, 0.0, 0.5], [0.2, 0.0, 0.0, 0.1]])


def _fd_check(coh, X, U, prov, v, rel=1e-6):
    M0, grad, _ = prov()
    m0 = float(M0[None])
    g = grad.to_numpy().copy()
    u0 = U.to_numpy().copy()
    h = 1.0e-9 / np.abs(v).max()
    vals = []
    for s in (1.0, -1.0):
        U.from_numpy(u0 + s * h * v)
        vals.append(prov.value())
    U.from_numpy(u0)
    fd = (vals[0] - vals[1]) / (2 * h)
    an = float(np.sum(g * v))
    assert m0 > 0.0
    assert an == pytest.approx(fd, rel=rel, abs=1e-9 * np.abs(g).sum() * np.abs(v).max())
    return an, fd


def _directions(X_np):
    rng = np.random.default_rng(9)
    opening = np.zeros_like(X_np)
    for e in range(2):
        opening[8 * e + 4 : 8 * e + 8] = rng.standard_normal(3)
    stretch = np.zeros_like(X_np)
    stretch[:, :2] = X_np[:, :2] * np.array([1.0, -0.4])  # both faces together: area change
    stretch += 1e-3 * opening
    axis = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
    rotation = np.cross(axis, X_np)  # an infinitesimal rotation of every node: frame turns
    rotation += 1e-3 * opening
    return {
        "opening": opening,
        "area": stretch,
        "frame": rotation,
        "random": rng.standard_normal(X_np.shape),
    }


@pytest.mark.parametrize("direction", ["opening", "area", "frame", "random"])
def test_gradient_matches_central_differences_of_the_assembled_measure(direction):
    coh, X, U, _, Prov = _build(damage=DAMAGE)
    d0, d1 = _state(coh, X, U)
    assert (d1 > d0 + 1e-3).all() and (d1 < 0.999).all()  # every point on the smooth branch
    prov = Prov(coh, X, U)
    _fd_check(coh, X, U, prov, _directions(X.to_numpy())[direction])


def test_frame_and_area_terms_are_needed():
    """The jump term alone misses the area and frame terms: along the stretch and rotation
    directions the full gradient matches the differences, the jump-only part does not."""
    coh, X, U, _, Prov = _build(damage=DAMAGE)
    prov = Prov(coh, X, U)
    dirs = _directions(X.to_numpy())
    for name in ("area", "frame"):
        _, fd = _fd_check(coh, X, U, prov, dirs[name])
        jump_only = float(np.sum(_jump_only_gradient(coh, X, U) * dirs[name]))
        assert abs(jump_only - fd) > 1e-3 * abs(fd)


def _jump_only_gradient(coh, X, U):
    """``sum w J R^T g_l`` scattered with +-N: the gradient without area and frame terms,
    from differences of M in the local opening alone (host, test only)."""
    U_np = U.to_numpy()
    conn = coh.connectivity.to_numpy()
    out = np.zeros_like(U_np)
    # Move each top node against its bottom partner (pure jump at fixed midsurface).
    from tifem.Sim_managers.strategies._dissipation_control import InterfaceDissipation

    p = InterfaceDissipation(coh, X, U)
    h = 1e-10
    for e in range(conn.shape[0]):
        for k in range(4):
            nb, nt = conn[e, k], conn[e, 4 + k]
            for c in range(3):
                vals = []
                for s in (1.0, -1.0):
                    u = U_np.copy()
                    u[nt, c] += 0.5 * s * h
                    u[nb, c] -= 0.5 * s * h
                    U.from_numpy(u)
                    vals.append(p.value())
                d = (vals[0] - vals[1]) / (2 * h)
                out[nt, c] += 0.5 * d
                out[nb, c] -= 0.5 * d
    U.from_numpy(U_np)
    return out


def test_measure_is_invariant_under_a_rigid_rotation_and_its_gradient_rotates():
    coh, X, U, _, Prov = _build(damage=DAMAGE)
    prov = Prov(coh, X, U)
    M0, g0, _ = prov()
    m0, g0 = float(M0[None]), g0.to_numpy().copy()
    X_np, U_np = X.to_numpy(), U.to_numpy()
    th = 0.7
    c, s = np.cos(th), np.sin(th)
    Q = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(0.4), -np.sin(0.4)], [0.0, np.sin(0.4), np.cos(0.4)]]
    )
    X.from_numpy(X_np @ Q.T)
    U.from_numpy(U_np @ Q.T)
    M1, g1, _ = prov()
    assert float(M1[None]) == pytest.approx(m0, rel=1e-11)
    np.testing.assert_allclose(g1.to_numpy(), g0 @ Q.T, rtol=0, atol=1e-8 * np.abs(g0).max())


def test_driven_dof_folds_into_dm_dlambda_and_is_projected_out():
    from tifem.bc_loads.constraints import DirichletNodesVector

    coh, X, U, _, Prov = _build(damage=DAMAGE)
    mask = ti.Vector.field(3, ti.i8, shape=N_NODES)
    xD = ti.Vector.field(3, ti.f64, shape=N_NODES)
    u_ref = ti.Vector.field(3, ti.f64, shape=N_NODES)
    m = np.zeros((N_NODES, 3), np.int8)
    m[5, 2] = 1  # driven: a top-face node, normal component
    m[13, 0] = 1  # driven, tangential
    m[0, 1] = 1  # fixed (constant), on a bottom face
    mask.from_numpy(m)
    ur = np.zeros((N_NODES, 3))
    ur[5, 2], ur[13, 0] = 2.0e-6, -1.0e-6
    u_ref.from_numpy(ur)
    cons = DirichletNodesVector(mask, xD)
    full = Prov(coh, X, U)
    prov = Prov(coh, X, U, constraints=cons, u_ref=u_ref)
    _, g_full, _ = full()
    g_full = g_full.to_numpy().copy()
    _, g, M_lam = prov()
    M_lam = float(M_lam[None])
    assert M_lam == pytest.approx(float(np.sum(g_full * ur)), rel=1e-14)
    gp = g.to_numpy()
    assert (gp[m != 0] == 0.0).all()
    np.testing.assert_array_equal(gp[m == 0], g_full[m == 0])
    # dM/dlambda at fixed free DOFs: move the driven DOFs by lambda u_ref.
    u0 = U.to_numpy().copy()
    h = 1e-3
    vals = []
    for s in (1.0, -1.0):
        U.from_numpy(u0 + s * h * ur)
        vals.append(full.value())
    U.from_numpy(u0)
    assert M_lam == pytest.approx((vals[0] - vals[1]) / (2 * h), rel=1e-6)
    assert abs(M_lam) > 0.0


def test_regional_parameters_own_values_are_bitwise_and_scaled_region_differs():
    from ticonstit.Cohesive import CohesiveLaw

    law = CohesiveLaw(params=PARAMS, law_kind="bk")
    own = np.stack([law.point_params(), law.point_params()])
    coh, X, U, _, Prov = _build(damage=DAMAGE)
    M_a, g_a, _ = Prov(coh, X, U)()
    m_a, g_a = float(M_a[None]), g_a.to_numpy().copy()
    coh_r, X_r, U_r, _, _ = _build(point_params=own, damage=DAMAGE)
    M_b, g_b, _ = Prov(coh_r, X_r, U_r)()
    assert float(M_b[None]) == m_a
    np.testing.assert_array_equal(g_b.to_numpy(), g_a)
    f = 0.999
    weak = own.copy()
    names = list(law.POINT_PARAMS)
    for p in ("sigma_n", "sigma_s", "G_Ic", "G_IIc"):
        weak[0, names.index(p)] *= f
    coh_w, X_w, U_w, _, _ = _build(point_params=weak, damage=DAMAGE)
    prov_w = Prov(coh_w, X_w, U_w)
    assert prov_w.value() != m_a
    _fd_check(coh_w, X_w, U_w, prov_w, _directions(X_w.to_numpy())["random"])


@pytest.mark.parametrize("regional", [False, True])
def test_viscous_dissipation_uses_attempt_time(regional):
    from ticonstit.Cohesive import CohesiveLaw

    point = np.array([PARAMS[name] for name in CohesiveLaw.POINT_PARAMS])
    rows = np.stack([point, point]) if regional else None
    coh, X, U, _, provider = _build(point_params=rows, damage=DAMAGE, eta_visc=1e-3)
    prov = provider(coh, X, U)
    assert prov.value() == 0.0
    # Commit the opening at U as the step start; dt = 0 keeps the damage.
    coh.commit_history(X, U, dt=0.0)
    np.testing.assert_array_equal(coh.damage.to_numpy(), DAMAGE)
    prov.dt = 1e-3
    _fd_check(coh, X, U, prov, _directions(X.to_numpy())["random"])
    first = prov.value()
    start = ti.Vector.field(3, ti.f64, shape=U.shape)
    start.copy_from(U)
    assert coh.held_dissipation(X, start, prov.dt) == pytest.approx(first)
    U.from_numpy(U.to_numpy() * 0.8)
    assert prov.value() < first
    assert coh.held_dissipation(X, start, prov.dt) == pytest.approx(first)
    U.copy_from(start)
    prov.dt = 3e-3
    # At the committed opening M(w) = w sum A Y h: w goes from 1/2 to 3/4.
    assert prov.value() == pytest.approx(1.5 * first, rel=1e-12)
    np.testing.assert_array_equal(coh.damage.to_numpy(), DAMAGE)


@pytest.mark.parametrize(
    ("row_params", "names", "refused"),
    [
        ({"bk_eta": 0.25}, {"soft_patch": [1]}, "soft_patch"),  # unbounded shear slope
        ({"bk_eta": 0.5}, {"soft_patch": [1]}, "soft_patch"),  # cusp at pure mode I
        ({"bk_eta": 0.25, "G_IIc": 280.0}, {"soft_patch": [1]}, None),  # equal toughnesses
        ({"G_IIc": 1600.0}, {"soft_patch": [1]}, None),  # bk_eta 1.45 of the card
        ({"bk_eta": 0.25}, None, "element 1"),  # no region names: the rows are named
    ],
    ids=["eta_0.25", "eta_0.5", "equal_toughness", "other_toughness", "unnamed"],
)
def test_resolved_regional_rows_are_admitted_like_a_global_card(row_params, names, refused):
    """The dissipation-specific admission runs on the resolved per-element parameters: a
    global card that passes (bk_eta 1.45) does not admit a row with bk_eta <= 0.5 and
    unequal toughnesses, and the refusal names the region that set it."""
    from ticonstit.Cohesive import CohesiveLaw

    law = CohesiveLaw(params=PARAMS, law_kind="bk")
    table = np.stack([law.point_params(), law.point_params(**row_params)])
    coh, X, U, _, Prov = _build(point_params=table, damage=DAMAGE)
    if names is not None:
        coh.region_param_rows = {k: np.asarray(v) for k, v in names.items()}
    if refused is None:
        assert np.isfinite(Prov(coh, X, U).value())
        return
    with pytest.raises(NotImplementedError, match=refused) as info:
        Prov(coh, X, U)
    assert "bk_eta" in str(info.value)


def _quad8_build():
    """One curved quad8 face pair (corners, then mid-sides), the other face kind the manager
    builds; triangle faces exist in ``face_elements`` but no deck reaches them."""
    from ticonstit.Cohesive import CohesiveLaw
    from tifem.Elements.CohesiveInterface import CohesiveInterface
    from tifem.Ref_elements.face_elements import FaceQuad8
    from tifem.Sim_managers.strategies._dissipation_control import InterfaceDissipation

    corners = np.array([[0.0, 0.0], [1.3, 0.1], [1.2, 1.2], [0.0, 1.0]])
    mids = 0.5 * (corners + np.roll(corners, -1, axis=0)) + np.array(
        [[0.0, -0.05], [0.04, 0.0], [0.0, 0.06], [-0.03, 0.0]]
    )
    face = np.vstack([corners, mids])
    xyz = np.c_[face, 0.05 * face[:, 0] ** 2 - 0.03 * face[:, 1] + 0.02 * face[:, 0] * face[:, 1]]
    X_np = np.concatenate([xyz, xyz]) * 1.0e-3
    rng = np.random.default_rng(5)
    U_np = 2.0e-5 * rng.standard_normal(X_np.shape)
    U_np[8:] = U_np[:8] + np.array([3.0e-6, -2.0e-6, 6.0e-6]) + 4.0e-7 * rng.standard_normal((8, 3))
    law = CohesiveLaw(params=PARAMS, law_kind="bk")
    coh = CohesiveInterface(1, face=FaceQuad8(rule="gauss"), law=law)
    coh.set_connectivity(np.arange(16, dtype=np.int32)[None, :])
    coh.damage.from_numpy(np.linspace(0.0, 0.4, coh.nGP)[None, :])
    X = ti.Vector.field(3, ti.f64, shape=N_NODES)
    U = ti.Vector.field(3, ti.f64, shape=N_NODES)
    X.from_numpy(X_np)
    U.from_numpy(U_np)
    return coh, X, U, InterfaceDissipation


@pytest.mark.parametrize("direction", ["opening", "area", "frame", "random"])
def test_gradient_matches_central_differences_on_a_quad8_face(direction):
    coh, X, U, Prov = _quad8_build()
    d0, d1 = _state(coh, X, U)
    assert (d1 > d0 + 1e-3).all() and (d1 < 0.999).all()
    X_np = X.to_numpy()
    rng = np.random.default_rng(11)
    opening = np.zeros_like(X_np)
    opening[8:] = rng.standard_normal(3)
    axis = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])
    stretch = np.zeros_like(X_np)
    stretch[:, :2] = X_np[:, :2] * np.array([1.0, -0.4])
    v = {
        "opening": opening,
        "area": stretch + 1e-3 * opening,
        "frame": np.cross(axis, X_np) + 1e-3 * opening,
        "random": rng.standard_normal(X_np.shape),
    }[direction]
    _fd_check(coh, X, U, Prov(coh, X, U), v)
