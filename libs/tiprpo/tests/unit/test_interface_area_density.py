"""``interface_area_density`` / ``plane_box_cut``: area of a planar cut through a non-cubic boxel.

Oblique cases are checked against an independent oracle (plane–box edge
clipping plus a dense-grid volume check of the solved offset); axis-aligned
and symmetric cases use closed forms.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from tiprpo.pre.damage_seeding.relaxation import GridSpec
from tiprpo.pre.microstructure.interface_area import interface_area_density, plane_box_cut

H_ANISO = (0.025390625, 0.025390625, 0.088984375)  # anisotropic (xyz), z ~ 3.5x in-plane


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v)


def _polygon_area(n_abs: np.ndarray, h: np.ndarray, d: float) -> float:
    """Exact cut area by clipping the plane ``n.x = d`` against the 12 box edges."""
    corners = np.array(list(itertools.product(*[(0.0, hi) for hi in h])))
    pts = []
    for a, b in itertools.combinations(range(8), 2):
        if np.sum(corners[a] != corners[b]) != 1:
            continue  # not an edge
        fa, fb = n_abs @ corners[a] - d, n_abs @ corners[b] - d
        if fa == 0.0:
            pts.append(corners[a])
        if fb == 0.0:
            pts.append(corners[b])
        if fa * fb < 0.0:
            t = fa / (fa - fb)
            pts.append(corners[a] + t * (corners[b] - corners[a]))
    if len(pts) < 3:
        return 0.0
    pts = np.unique(np.round(np.array(pts), 14), axis=0)
    if len(pts) < 3:
        return 0.0
    centroid = pts.mean(axis=0)
    # in-plane basis
    e1 = _unit(pts[0] - centroid)
    e2 = np.cross(n_abs, e1)
    ang = np.arctan2((pts - centroid) @ e2, (pts - centroid) @ e1)
    pts = pts[np.argsort(ang)]
    area = 0.0
    for i in range(len(pts)):
        p, q = pts[i] - centroid, pts[(i + 1) % len(pts)] - centroid
        area += 0.5 * np.linalg.norm(np.cross(p, q))
    return float(area)


def _grid_fraction(n_abs: np.ndarray, h: np.ndarray, d: float, n: int = 160) -> float:
    axes = [(np.arange(n) + 0.5) / n * hi for hi in h]
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    return float(np.mean(n_abs[0] * X + n_abs[1] * Y + n_abs[2] * Z <= d))


class TestAxisAlignedAndSymmetricClosedForms:
    """Closed-form cases on the anisotropic spacing."""

    @pytest.mark.parametrize("axis", [0, 1, 2])
    def test_axis_normal_cuts_the_perpendicular_face(self, axis) -> None:
        """An axis-aligned cut has the face area for any fraction, so eta = 1/h_axis."""
        for sign in (1.0, -1.0):
            n = np.zeros(3)
            n[axis] = sign
            for c in (0.1, 0.9):
                eta = interface_area_density(c, n, H_ANISO)
                assert eta[0] == pytest.approx(1.0 / H_ANISO[axis], rel=1e-14)

    def test_in_plane_diagonal_through_the_center_is_the_z_extruded_segment(self) -> None:
        """n = (1,1,0)/sqrt2 at c = 1/2 on hx = hy: a sqrt2*hx by hz rectangle."""
        hx, hy, hz = H_ANISO
        eta = interface_area_density(0.5, [1.0, 1.0, 0.0], H_ANISO)
        assert eta[0] == pytest.approx(math.sqrt(2.0) * hx * hz / (hx * hy * hz), rel=1e-12)
        # and a non-square in-plane box: segment from (0, (hx+hy)/2) to (hx, (hy-hx)/2)
        h2 = (0.02, 0.05, 0.09)
        eta = interface_area_density(0.5, [1.0, 1.0, 0.0], h2)
        seg = math.hypot(h2[0], h2[0])
        assert eta[0] == pytest.approx(seg * h2[2] / (h2[0] * h2[1] * h2[2]), rel=1e-12)

    def test_body_diagonal_of_a_cube_is_the_regular_hexagon(self) -> None:
        """n = (1,1,1)/sqrt3 at c = 1/2: hexagon of area 3*sqrt3/4 * h^2."""
        h = 0.03
        eta = interface_area_density(0.5, [1.0, 1.0, 1.0], h)
        assert eta[0] == pytest.approx(3.0 * math.sqrt(3.0) / 4.0 * h * h / h**3, rel=1e-12)


class TestObliqueAnisotropicAgainstIndependentClipping:
    """Random oblique cuts on (hx, hy, hz) != cubic vs the polygon-clip oracle."""

    @pytest.mark.parametrize("seed", [1, 2, 3])
    def test_area_matches_polygon_clip_and_offset_realizes_fraction(self, seed) -> None:
        rng = np.random.default_rng(seed)
        h = np.array(H_ANISO) if seed % 2 else rng.uniform(0.01, 0.1, size=3)
        n = rng.normal(size=3)
        c = float(rng.uniform(0.05, 0.95))
        area, d = plane_box_cut(c, n, h)
        n_abs = np.abs(_unit(n))
        ref = _polygon_area(n_abs, h, float(d[0]))
        assert area[0] == pytest.approx(ref, rel=1e-10)
        assert _grid_fraction(n_abs, h, float(d[0])) == pytest.approx(c, abs=5e-3)
        eta = interface_area_density(c, n, h)
        assert eta[0] == pytest.approx(ref / np.prod(h), rel=1e-10)

    def test_the_cubic_spacing_shortcut_is_wrong_on_the_poc_spacing(self) -> None:
        """Treating the 3.5x-tall boxel as cubic is off by tens of percent on an oblique cut."""
        n = [1.0, 1.0, 1.0]
        true = interface_area_density(0.5, n, H_ANISO)[0]
        cubic_inplane = interface_area_density(0.5, n, H_ANISO[0])[0]
        cubic_z = interface_area_density(0.5, n, H_ANISO[2])[0]
        assert abs(true - cubic_inplane) / true > 0.15
        assert abs(true - cubic_z) / true > 0.15


class TestInvariances:
    """Spacing/normal bookkeeping invariances."""

    def test_cubic_gridspec_scalar_and_triple_are_bit_identical(self) -> None:
        rng = np.random.default_rng(7)
        n = rng.normal(size=(20, 3))
        c = rng.uniform(0.01, 0.99, size=20)
        h = 0.0125
        a = interface_area_density(c, n, GridSpec(shape=(4, 4, 4), spacing=h))
        b = interface_area_density(c, n, GridSpec(shape=(4, 4, 4), spacing=(h, h, h)))
        d = interface_area_density(c, n, (h, h, h))
        e = interface_area_density(c, n, h)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(a, d)
        np.testing.assert_array_equal(a, e)

    def test_axis_swap_equivariance(self) -> None:
        """Permuting the normal and the spacing together leaves eta unchanged."""
        rng = np.random.default_rng(11)
        n = rng.normal(size=(12, 3))
        c = rng.uniform(0.02, 0.98, size=12)
        h = np.array([0.02, 0.05, 0.09])
        base = interface_area_density(c, n, h)
        for perm in itertools.permutations(range(3)):
            perm = list(perm)
            np.testing.assert_allclose(
                interface_area_density(c, n[:, perm], h[perm]), base, rtol=1e-11
            )

    def test_sign_of_normal_and_c_versus_one_minus_c_do_not_matter(self) -> None:
        rng = np.random.default_rng(13)
        n = rng.normal(size=(12, 3))
        c = rng.uniform(0.02, 0.98, size=12)
        base = interface_area_density(c, n, H_ANISO)
        np.testing.assert_allclose(interface_area_density(c, -n, H_ANISO), base, rtol=1e-11)
        np.testing.assert_allclose(interface_area_density(1.0 - c, n, H_ANISO), base, rtol=1e-9)

    def test_batch_equals_per_boxel_loop(self) -> None:
        rng = np.random.default_rng(17)
        n = rng.normal(size=(9, 3))
        c = rng.uniform(0.02, 0.98, size=9)
        batch = interface_area_density(c, n, H_ANISO)
        for k in range(9):
            assert batch[k] == interface_area_density(c[k], n[k], H_ANISO)[0]


class TestNearAxisNormals:
    """Normals with tiny off-axis residues, where the vertex sum is ill-conditioned."""

    @pytest.mark.parametrize("e", [1e-12, 1e-8, 1e-6, 1e-4])
    def test_two_residual_components(self, e) -> None:
        c = 0.2
        h = np.array(H_ANISO)
        n = np.array([1.0, e, e])
        area, d = plane_box_cut(c, n, h)
        eta = interface_area_density(c, n, h)[0]
        assert np.isfinite(eta) and eta > 0.0
        # never more than the residue itself away from the exact face area
        assert eta == pytest.approx(1.0 / h[0], rel=max(4.0 * e, 1e-9))
        # and, where the full formula is used, it matches the clip oracle
        ref = _polygon_area(np.abs(_unit(n)), h, float(d[0]))
        assert area[0] == pytest.approx(ref, rel=1e-6)

    @pytest.mark.parametrize("e", [1e-11, 1e-5])
    def test_one_residual_component(self, e) -> None:
        h = np.array(H_ANISO)
        eta = interface_area_density(0.5, [1.0, e, 0.0], h)[0]
        assert eta == pytest.approx(1.0 / h[0], rel=max(4.0 * e, 1e-9))

    def test_the_fence_sits_where_the_reduced_formula_is_accurate(self) -> None:
        """Below the passive threshold the exact reduced formula must be selected."""
        from tiprpo.pre.microstructure import interface_area

        h = np.array(H_ANISO)
        e = 0.5 * interface_area._PASSIVE_TOL
        # passive: the reduced (exact) formula is selected; the only residue
        # is the unitization of n_x (1 - e^2), far below the 1e-8 the full
        # formula would leave at this e
        a = interface_area_density(0.5, [1.0, e, e], h)[0]
        b = interface_area_density(0.5, [1.0, 0.0, 0.0], h)[0]
        assert b == pytest.approx(1.0 / h[0], rel=1e-14)
        assert a == pytest.approx(b, rel=4.0 * e * e)
        assert a != pytest.approx(b, rel=1e-16) or e == 0.0  # not a tautology


class TestDegenerateCuts:
    """Near-corner cuts, exact endpoints, bad inputs."""

    def test_tiny_fractions_are_small_positive_and_never_negative(self) -> None:
        n = np.array([[0.3, 0.2, 0.93]] * 6)
        c = np.array([1e-15, 1e-12, 1e-8, 1.0 - 1e-8, 1.0 - 1e-12, 1.0 - 1e-15])
        eta = interface_area_density(c, n, H_ANISO)
        assert np.all(np.isfinite(eta))
        assert np.all(eta >= 0.0)
        assert np.all(eta[:3] < 1e-3 / H_ANISO[2])
        # the cut shrinks monotonically toward the corner
        assert eta[0] <= eta[1] <= eta[2]
        assert eta[5] <= eta[4] <= eta[3]

    def test_no_interface_at_the_exact_endpoints(self) -> None:
        eta = interface_area_density([0.0, 1.0], [[0.3, 0.2, 0.93]] * 2, H_ANISO)
        np.testing.assert_array_equal(eta, [0.0, 0.0])

    def test_bad_inputs_raise(self) -> None:
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            interface_area_density(1.5, [0.0, 0.0, 1.0], H_ANISO)
        with pytest.raises(ValueError, match="non-zero"):
            interface_area_density(0.5, [0.0, 0.0, 0.0], H_ANISO)
        with pytest.raises(ValueError, match="spacing"):
            interface_area_density(0.5, [0.0, 0.0, 1.0], (0.1, -0.1, 0.1))
        with pytest.raises(ValueError, match="shape"):
            interface_area_density([0.5, 0.5], [0.0, 0.0, 1.0], H_ANISO)
        assert interface_area_density(np.empty(0), np.empty((0, 3)), H_ANISO).shape == (0,)
