"""Roller contact kernels and ``RollerContact``: gap, force, tangent, load derivative.

The tangent and the load derivative are checked against finite differences of the residual
contribution ``R_c = -f_ext``, the first-touch band one-sidedly, and the Jacobi diagonal,
the stale-reaction guard and the explicit contact frequency on hand-built cases.
"""

import numpy as np
import pytest
import taichi as ti

from tifem.bc_loads.roller import (
    RollerContact,
    gap_tolerance_fraction,
    roller_force,
    roller_gap,
    roller_tangent,
)

R = 3.0
K = 2.5e4
G_TOL = gap_tolerance_fraction(ti.f64) * R

_AXES = {
    "x": np.array([1.0, 0.0, 0.0]),
    "y": np.array([0.0, 1.0, 0.0]),
    "z": np.array([0.0, 0.0, 1.0]),
    "skew": np.array([1.0, -2.0, 0.5]) / np.linalg.norm([1.0, -2.0, 0.5]),
}


@ti.kernel
def _eval(
    x: ti.types.vector(3, ti.f64),
    c: ti.types.vector(3, ti.f64),
    e: ti.types.vector(3, ti.f64),
    radius: ti.f64,
    k: ti.f64,
    g_tol: ti.f64,
    out_g: ti.template(),
    out_n: ti.template(),
    out_f: ti.template(),
    out_K: ti.template(),
):
    g, n, rho = roller_gap(x, c, e, radius)
    out_g[None] = g
    out_n[None] = n
    out_f[None] = roller_force(k, g, n)
    out_K[None] = roller_tangent(k, g, n, rho, e, g_tol)


class _Probe:
    def __init__(self):
        self.g = ti.field(ti.f64, shape=())
        self.n = ti.Vector.field(3, ti.f64, shape=())
        self.f = ti.Vector.field(3, ti.f64, shape=())
        self.K = ti.Matrix.field(3, 3, ti.f64, shape=())

    def __call__(self, x, c, e, radius=R, k=K, g_tol=G_TOL):
        _eval(
            ti.Vector(list(map(float, x))),
            ti.Vector(list(map(float, c))),
            ti.Vector(list(map(float, e))),
            radius,
            k,
            g_tol,
            self.g,
            self.n,
            self.f,
            self.K,
        )
        return (
            float(self.g[None]),
            self.n.to_numpy(),
            self.f.to_numpy(),
            self.K.to_numpy(),
        )

    def residual(self, x, c, e):
        return -self(x, c, e)[2]


@pytest.fixture
def probe():
    return _Probe()


def _perpendicular(e):
    t = np.cross(e, [0.3, 0.7, 0.1])
    return t / np.linalg.norm(t)


def _node(c, e, n_hat, p, s=0.4):
    """Point at depth ``p`` below the surface along ``n_hat``, shifted ``s`` along the axis."""
    return c + (R - p) * n_hat + s * e


@pytest.mark.parametrize("axis", list(_AXES))
def test_gap_normal_and_force(probe, axis):
    e = _AXES[axis]
    c = np.array([0.2, -1.0, 4.0])
    n_hat = _perpendicular(e)
    p = 0.05 * R
    g, n, f, _ = probe(_node(c, e, n_hat, p), c, e)
    np.testing.assert_allclose(g, -p, rtol=1e-12)
    np.testing.assert_allclose(n, n_hat, rtol=0, atol=1e-12)
    np.testing.assert_allclose(f, K * p * n_hat, rtol=1e-12, atol=1e-12 * K * p)

    g_out, _, f_out, K_out = probe(_node(c, e, n_hat, -0.05 * R), c, e)
    assert g_out > 0.0
    assert np.all(f_out == 0.0)
    assert np.all(K_out == 0.0)


@pytest.mark.parametrize("axis", list(_AXES))
@pytest.mark.parametrize("depth", [1e-3, 0.05, 0.2])
def test_tangent_matches_central_differences(probe, axis, depth):
    e = _AXES[axis]
    c = np.array([1.0, 0.5, -2.0])
    x = _node(c, e, _perpendicular(e), depth * R)
    K_c = probe(x, c, e)[3]
    h = 1e-6 * R
    K_fd = np.zeros((3, 3))
    for j in range(3):
        dx = np.zeros(3)
        dx[j] = h
        K_fd[:, j] = (probe.residual(x + dx, c, e) - probe.residual(x - dx, c, e)) / (2 * h)
    assert np.linalg.norm(K_fd - K_c) <= 1e-6 * np.linalg.norm(K_c)


@pytest.mark.parametrize("axis", list(_AXES))
def test_tangent_symmetry_and_spectrum(probe, axis):
    e = _AXES[axis]
    c = np.zeros(3)
    p = 0.1 * R
    K_c = probe(_node(c, e, _perpendicular(e), p), c, e)[3]
    np.testing.assert_allclose(K_c, K_c.T, rtol=0, atol=1e-12 * K)
    rho = R - p
    expected = np.sort([K, -K * p / rho, 0.0])
    np.testing.assert_allclose(np.linalg.eigvalsh(K_c), expected, rtol=0, atol=1e-12 * K)


@pytest.mark.parametrize("gap", [0.0, 0.5])
def test_first_touch_is_one_sided(probe, gap):
    """At and just outside first touch the tangent is ``k n n^T`` toward the roller only."""
    e = _AXES["skew"]
    c = np.array([0.0, 1.0, 2.0])
    n_hat = _perpendicular(e)
    x = c + (R + gap * G_TOL) * n_hat
    _, _, _, K_c = probe(x, c, e)
    np.testing.assert_allclose(K_c, K * np.outer(n_hat, n_hat), rtol=1e-12, atol=1e-12 * K)

    # Along n the penetration is linear in the step, so a large step has no truncation
    # error; it keeps the start offset (up to g_tol / 2) below the tolerance.
    h = 1e-2 * R
    r0 = probe.residual(x, c, e)
    into = (probe.residual(x - h * n_hat, c, e) - r0) / h
    np.testing.assert_allclose(into, K_c @ (-n_hat), rtol=1e-6, atol=1e-6 * K)
    away = (probe.residual(x + h * n_hat, c, e) - r0) / h
    # Zero up to the round-off of the start point's gap (|g| ~ eps R at g = 0).
    np.testing.assert_allclose(away, 0.0, rtol=0, atol=1e-12 * K)


def test_tangent_is_zero_outside_the_band(probe):
    e = _AXES["y"]
    c = np.zeros(3)
    n_hat = _perpendicular(e)
    K_c = probe(c + (R + 2.0 * G_TOL) * n_hat, c, e)[3]
    assert np.all(K_c == 0.0)


def _rollers(points, travels, *, axis=(0.0, 1.0, 0.0), centres=None, k=K, candidates=None):
    """A ``RollerContact`` over ``points`` with one roller per travel (``None`` = fixed)."""
    points = np.asarray(points, dtype=np.float64)
    n = points.shape[0]
    position = ti.Vector.field(3, ti.f64, shape=n)
    position.from_numpy(points)
    displacement = ti.Vector.field(3, ti.f64, shape=n)
    n_r = len(travels)
    centres = np.zeros((n_r, 3)) if centres is None else np.asarray(centres, dtype=np.float64)
    if candidates is None:
        candidates = [(i, r) for r in range(n_r) for i in range(n)]
    nodes = np.array([i for i, _ in candidates])
    owner = np.array([r for _, r in candidates])
    stiffness = np.broadcast_to(np.asarray(k, dtype=np.float64), nodes.shape).copy()
    rollers = RollerContact(
        position=position,
        displacement=displacement,
        names=[f"r{r}" for r in range(n_r)],
        axis=np.tile(axis, (n_r, 1)),
        radius=np.full(n_r, R),
        center0=centres,
        travel=np.array([np.zeros(3) if d is None else d for d in travels]),
        cand_node=nodes,
        cand_roller=owner,
        cand_k=stiffness,
        amplitudes=[None] * n_r,
    )
    return rollers, position, displacement


def _fext(rollers, n):
    out = ti.Vector.field(3, ti.f64, shape=n)
    rollers.assemble_fext(None, out, add=False)
    return out.to_numpy()


def _set_lam(rollers, value):
    lam = ti.field(ti.f64, shape=())
    lam[None] = value
    rollers.set_amplitude_from(lam)


def test_load_derivative_matches_central_difference():
    """``dR_c/dlam = -K_c d`` for a driven roller pressed into a node."""
    n_hat = np.array([0.6, 0.0, -0.8])
    point = R * n_hat + np.array([0.0, 0.3, 0.0])
    d = np.array([0.2, 0.1, -1.0])
    rollers, *_ = _rollers([point], [d])
    lam0 = 0.02 * R  # the node sits at depth about 0.016 R
    h = 1e-6 * R / np.linalg.norm(d)

    def residual(lam):
        _set_lam(rollers, lam)
        return -_fext(rollers, 1)

    fd = (residual(lam0 + h) - residual(lam0 - h)) / (2 * h)
    _set_lam(rollers, lam0)
    rollers.update_tangent(None)
    out = ti.Vector.field(3, ti.f64, shape=1)
    rollers.add_dR_dlam(out)
    np.testing.assert_allclose(out.to_numpy(), fd, rtol=1e-6, atol=1e-9 * K)


def test_load_derivative_at_first_touch_is_the_forward_difference():
    n_hat = np.array([0.0, 0.0, -1.0])
    point = R * n_hat
    d = np.array([0.0, 0.0, -1.0])  # moves the axis toward the node
    rollers, *_ = _rollers([point], [d])
    h = 1e-6 * R

    _set_lam(rollers, 0.0)
    r0 = -_fext(rollers, 1)
    rollers.update_tangent(None)
    out = ti.Vector.field(3, ti.f64, shape=1)
    rollers.add_dR_dlam(out)
    _set_lam(rollers, h)
    forward = (-_fext(rollers, 1) - r0) / h
    np.testing.assert_allclose(out.to_numpy(), forward, rtol=1e-6, atol=1e-9 * K)


def test_fixed_roller_has_no_load_derivative():
    rollers, *_ = _rollers([[0.0, 0.0, -0.99 * R]], [None])
    rollers.update_tangent(None)
    out = ti.Vector.field(3, ti.f64, shape=1)
    rollers.add_dR_dlam(out)
    assert np.all(out.to_numpy() == 0.0)


def test_jacobi_diagonal_terms_and_lift_off():
    """``-K_ext``'s diagonal adds ``k n_c^2`` on the tangent set only, once per refresh."""
    n_hat = np.array([0.6, 0.0, -0.8])
    points = [0.99 * R * n_hat, [0.0, 0.0, 5.0 * R]]  # touching, far away
    rollers, _, displacement = _rollers(points, [None])
    rollers.update_tangent(None)
    diag = ti.Vector.field(3, ti.f64, shape=2)
    rollers.add_Kext_diagonal(diag, -1.0)
    expected = np.zeros((2, 3))
    expected[0] = K * n_hat**2
    np.testing.assert_allclose(diag.to_numpy(), expected, rtol=0, atol=1e-12 * K)

    # A second refresh replaces the stored terms; it does not accumulate them.
    rollers.update_tangent(None)
    diag.fill(0.0)
    rollers.add_Kext_diagonal(diag, -1.0)
    np.testing.assert_allclose(diag.to_numpy(), expected, rtol=0, atol=1e-12 * K)

    # Lift-off: the node moves outside the band, the terms vanish.
    displacement.from_numpy(np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 0.0]]))
    rollers.update_tangent(None)
    diag.fill(0.0)
    rollers.add_Kext_diagonal(diag, -1.0)
    assert np.all(diag.to_numpy() == 0.0)

    v = ti.Vector.field(3, ti.f64, shape=2)
    v.from_numpy(np.ones((2, 3)))
    y = ti.Vector.field(3, ti.f64, shape=2)
    rollers.apply_Kext(v, None, y)
    assert np.all(y.to_numpy() == 0.0)


def test_apply_Kext_is_minus_the_stored_tangent(probe):
    n_hat = np.array([0.0, 0.6, -0.8])
    e = np.array([1.0, 0.0, 0.0])
    point = 0.95 * R * n_hat
    rollers, *_ = _rollers([point], [None], axis=tuple(e))
    rollers.update_tangent(None)
    K_c = probe(point, np.zeros(3), e)[3]
    v = ti.Vector.field(3, ti.f64, shape=1)
    v.from_numpy(np.array([[0.3, -1.2, 0.7]]))
    y = ti.Vector.field(3, ti.f64, shape=1)
    rollers.apply_Kext(v, None, y)
    np.testing.assert_allclose(y.to_numpy()[0], -K_c @ v.to_numpy()[0], rtol=1e-12)


def test_load_sign_of_a_descending_nose():
    """A nose pressed down onto a node pushes it down: ``P_r = F_r . d / |d| > 0``."""
    d = np.array([0.0, 0.0, -2.0])
    rollers, *_ = _rollers([[0.0, 0.0, -R]], [d], centres=[[0.0, 0.0, 0.0]])
    _set_lam(rollers, 0.01)
    f = _fext(rollers, 1)
    F = rollers.reactions()
    np.testing.assert_allclose(F[0], f[0], rtol=1e-12)
    assert F[0][2] < 0.0
    load = rollers.loads()[0]
    assert load > 0.0
    np.testing.assert_allclose(load, -F[0][2], rtol=1e-12)
    np.testing.assert_allclose(rollers.actuator_load(), load, rtol=1e-12)


def test_reactions_are_blocked_until_assembled():
    rollers, *_ = _rollers([[0.0, 0.0, -0.99 * R]], [None])
    with pytest.raises(RuntimeError, match="stale"):
        rollers.reactions()
    _fext(rollers, 1)
    rollers.reactions()
    rollers.mark_stale()
    with pytest.raises(RuntimeError, match="stale"):
        rollers.reactions()


def test_axis_hit_raises_in_the_force_assembly_under_time_stepping():
    """A time step cannot pass with an axis node carrying no force: the force assembly raises
    before any tangent refresh."""
    rollers, *_ = _rollers([[0.0, 0.5, 0.0], [0.0, 0.0, -0.99 * R]], [None])
    with pytest.raises(RuntimeError, match="roller axis"):
        _fext(rollers, 2)
    with pytest.raises(RuntimeError, match="roller axis"):
        rollers.update_tangent(None)


def test_a_failed_assembly_leaves_the_reactions_stale():
    """After the axis-hit error the reactions miss the axis node's force: a caller that
    catches the error must not read them, even if they were fresh before."""
    rollers, _, displacement = _rollers([[0.0, 0.0, -0.99 * R], [0.0, 0.5, 0.0]], [None])
    displacement.from_numpy(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -0.99 * R]]))
    _fext(rollers, 2)
    rollers.reactions()
    displacement.from_numpy(np.zeros((2, 3)))
    with pytest.raises(RuntimeError, match="roller axis"):
        _fext(rollers, 2)
    with pytest.raises(RuntimeError, match="stale"):
        rollers.reactions()
    with pytest.raises(RuntimeError, match="stale"):
        rollers.history_summary()


def test_history_summary_matches_the_separate_reads():
    """The packed summary gives the reactions, active nodes, penetration and centres the
    separate reads give, and refuses stale reactions."""
    d = np.array([0.0, 0.0, -2.0])
    points = [[0.0, 0.0, -R], [0.4, 0.0, -R], [0.0, 0.0, R + 1.0]]
    rollers, *_ = _rollers(points, [d, None], centres=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.5]])
    with pytest.raises(RuntimeError, match="stale"):
        rollers.history_summary()
    _set_lam(rollers, 0.01)
    _fext(rollers, 3)
    summary = rollers.history_summary()
    np.testing.assert_array_equal(summary["reactions"], rollers.reactions())
    diag = rollers.diagnostics()
    np.testing.assert_array_equal(summary["n_active"], diag["n_active"])
    np.testing.assert_array_equal(summary["max_penetration"], diag["max_penetration"])
    np.testing.assert_allclose(summary["centres"], rollers.centres(), rtol=0, atol=1e-15)
    np.testing.assert_allclose(summary["centres"][0], [0.0, 0.0, -0.02], rtol=1e-12)
    assert summary["n_active"][0] >= 1


def test_axis_hit_is_counted_without_raising_under_path_following():
    rollers, *_ = _rollers([[0.0, 0.5, 0.0], [0.0, 0.0, -0.99 * R]], [None])
    rollers.raise_on_axis_hit = False
    f = _fext(rollers, 2)
    assert rollers.axis_hit_count() == 1
    assert rollers.diagnostics()["axis_hits"].tolist() == [1]
    # The axis node gets no force; the other one does.
    assert np.all(f[0] == 0.0)
    assert f[1][2] < 0.0
    rollers.update_tangent(None)
    # The count follows the last force assembly.
    rollers.displacement.from_numpy(np.array([[0.0, 0.0, -R], [0.0, 0.0, 0.0]]))
    _fext(rollers, 2)
    assert rollers.axis_hit_count() == 0


def test_contact_frequency_sums_rollers_per_node():
    """``max_i sum_r k_i,r / m_i`` with two rollers listing the same node."""
    points = [[0.0, 0.0, -R], [1.0, 0.0, -R]]
    rollers, *_ = _rollers(
        points,
        [None, None],
        candidates=[(0, 0), (0, 1), (1, 0)],
        k=np.array([2.0e4, 3.0e4, 4.0e4]),
    )
    mass = np.array([2.0, 5.0])
    expected = max((2.0e4 + 3.0e4) / 2.0, 4.0e4 / 5.0)
    assert rollers.contact_frequency_sq(mass) == pytest.approx(expected, rel=1e-12)
    assert rollers.contact_frequency_sq(np.repeat(mass, 3)) == pytest.approx(expected, rel=1e-12)
