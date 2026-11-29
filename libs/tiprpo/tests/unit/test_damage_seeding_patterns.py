"""Pore patterns (sphere / ellipsoid / superellipsoid): SDFs, damage profiles, gradients, AT2 seeding.

Pores damage a solid body rather than a surface. Their SDFs are plain
absolute-Euclidean (no periodic wrapping), like the crack patterns.
"""

from __future__ import annotations

import numpy as np
import pytest

from tiprpo.pre.damage_seeding import (
    DamagePatterns3D,
    PF_PatternSeeder,
    PFAT2SeederFFT,
)
from tiprpo.pre.damage_seeding.patterns import (
    _sphere_sdf,
    _superellipsoid_sdf,
)

# Concrete-like constants with a lowered ``ft``: it only enters AT2 through the
# floor Y0 = ft^2 / (2 E0), and a higher floor would clamp the seed's far tail.
_ELL0 = 0.5e-3
_GF = 100.0
_FT = 3.0e5
_E0 = 30.0e9

_CENTER = np.array([1.0, 2.0, 3.0])
_SEMI_AXES = np.array([2.0, 1.0, 0.5])


def _finite_difference_grad(func, points: np.ndarray, h: float) -> np.ndarray:
    """Central-difference gradient of a scalar field over (N,3) points."""
    points = np.asarray(points, dtype=float)
    grad = np.zeros_like(points)
    for axis in range(3):
        step = np.zeros(3)
        step[axis] = h
        grad[:, axis] = (func(points + step) - func(points - step)) / (2.0 * h)
    return grad


class TestPorePatternGeometry:
    def test_sphere_sdf_is_exact_at_hand_computed_points(self) -> None:
        """The spherical pore uses the exact SDF |p - c| - r."""
        radius = 2.0
        points = np.array(
            [
                _CENTER,  # centre           -> -r
                _CENTER + np.array([0.5, 0.0, 0.0]),  # inside          -> -1.5
                _CENTER + np.array([2.0, 0.0, 0.0]),  # on the surface  ->  0
                _CENTER + np.array([0.0, -5.0, 0.0]),  # outside        ->  3
                _CENTER + np.array([3.0, 4.0, 0.0]),  # outside (3-4-5) ->  3
            ]
        )
        expected = np.array([-2.0, -1.5, 0.0, 3.0, 3.0])

        np.testing.assert_allclose(
            _sphere_sdf(points, center=_CENTER, radius=radius), expected, rtol=0.0, atol=1e-14
        )

    def test_superellipsoid_pseudo_distance_is_exact_on_axis_and_on_surface(self) -> None:
        """The F/|grad F| pseudo-distance's documented exactness envelope."""
        a = _SEMI_AXES
        points = np.array(
            [
                _CENTER + np.array([5.0, 0.0, 0.0]),  # +x axis, outside -> 5 - 2 = 3
                _CENTER + np.array([-5.0, 0.0, 0.0]),  # -x axis, outside -> 3
                _CENTER + np.array([0.0, 3.0, 0.0]),  # +y axis, outside -> 3 - 1 = 2
                _CENTER + np.array([0.0, 0.0, 1.5]),  # +z axis, outside -> 1.5 - 0.5 = 1
                _CENTER + np.array([1.0, 0.0, 0.0]),  # +x axis, inside  -> 1 - 2 = -1
                _CENTER + np.array([2.0, 0.0, 0.0]),  # on the surface   -> 0
                _CENTER,  # the centre       -> -min(a) = -0.5
            ]
        )
        expected = np.array([3.0, 3.0, 2.0, 1.0, -1.0, 0.0, -0.5])

        for exponent in (2.0, 3.0, 4.0, 8.0, 20.0):
            np.testing.assert_allclose(
                _superellipsoid_sdf(points, center=_CENTER, semi_axes=a, exponent=exponent),
                expected,
                rtol=0.0,
                atol=1e-12,
                err_msg=f"exponent={exponent}",
            )

    def test_superellipsoid_pseudo_distance_reduces_to_the_exact_sphere_sdf(self) -> None:
        """Equal semi-axes with n = 2 make the pseudo-distance exact everywhere."""
        rng = np.random.default_rng(20250818)
        points = _CENTER + rng.normal(size=(256, 3)) * 2.0
        radius = 1.3

        exact = _sphere_sdf(points, center=_CENTER, radius=radius)
        pseudo = _superellipsoid_sdf(points, center=_CENTER, semi_axes=[radius] * 3, exponent=2.0)

        np.testing.assert_allclose(pseudo, exact, rtol=0.0, atol=1e-12)

    def test_superellipsoid_zero_level_set_is_exact_for_arbitrary_surface_points(self) -> None:
        """The pore boundary is placed with zero error for any exponent."""
        rng = np.random.default_rng(7)
        direction = rng.normal(size=(128, 3))
        for exponent in (2.0, 3.0, 5.0):
            t = np.abs(direction) / _SEMI_AXES[None, :]
            scale = np.sum(t**exponent, axis=1) ** (1.0 / exponent)
            on_surface = _CENTER + direction / scale[:, None]

            values = _superellipsoid_sdf(
                on_surface, center=_CENTER, semi_axes=_SEMI_AXES, exponent=exponent
            )
            np.testing.assert_allclose(values, 0.0, atol=1e-12, err_msg=f"n={exponent}")

    def test_pore_damage_is_saturated_inside_and_decays_monotonically_outside(self) -> None:
        """Pores damage their whole body, unlike the crack patterns' surfaces."""
        ell0 = 0.3
        radial = np.linspace(0.0, 8.0, 200)
        for profile in ("gaussian", "exp", "tanh"):
            patterns = {
                "sphere": DamagePatterns3D.sphere_shaped_pore(
                    center=_CENTER, radius=1.0, ell0=ell0, profile=profile, surface_eps=0.0
                ),
                "ellipsoid": DamagePatterns3D.ellipsoid_pore(
                    center=_CENTER,
                    semi_axes=[1.0, 1.0, 1.0],
                    ell0=ell0,
                    profile=profile,
                    surface_eps=0.0,
                ),
                "superellipsoid": DamagePatterns3D.superellipsoid_pore(
                    center=_CENTER,
                    semi_axes=[1.0, 1.0, 1.0],
                    exponent=4.0,
                    ell0=ell0,
                    profile=profile,
                    surface_eps=0.0,
                ),
            }
            ray = _CENTER + np.stack([radial, np.zeros_like(radial), np.zeros_like(radial)], axis=1)
            for name, pattern in patterns.items():
                d = pattern.eval(ray)
                inside = radial < 1.0
                np.testing.assert_allclose(
                    d[inside], d[0], atol=1e-14, err_msg=f"{name}/{profile} interior"
                )
                assert np.all(np.diff(d) <= 1e-14), f"{name}/{profile} not monotone"
                assert d[-1] < 1e-6, f"{name}/{profile} tail did not decay"

    def test_sphere_analytic_gradient_matches_finite_differences_everywhere(self) -> None:
        """The sphere pattern's analytic grad is exact for what eval computes."""
        ell0 = 0.3
        rng = np.random.default_rng(11)
        points = _CENTER + rng.normal(size=(96, 3)) * 1.5

        for profile in ("gaussian", "exp", "tanh"):
            pattern = DamagePatterns3D.sphere_shaped_pore(
                center=_CENTER, radius=1.0, ell0=ell0, profile=profile
            )
            analytic = pattern.grad(points)
            numeric = _finite_difference_grad(pattern.eval, points, h=1e-6)
            np.testing.assert_allclose(analytic, numeric, rtol=1e-5, atol=1e-7)

    def test_superellipsoid_analytic_gradient_matches_finite_differences_off_axis(
        self,
    ) -> None:
        """Off-axis the analytic grad must be the Jacobian of eval, curvature term included."""
        ell0 = 0.1
        rng = np.random.default_rng(802)
        # Tail annulus: away from the centre (singular ∇F) and not buried
        # in the saturated interior.
        raw = rng.normal(size=(300, 3))
        raw /= np.linalg.norm(raw, axis=1, keepdims=True)
        radii = rng.uniform(0.25, 0.7, size=(300, 1))
        points = _CENTER + raw * radii

        for exponent in (2.0, 4.0):
            pattern = DamagePatterns3D.superellipsoid_pore(
                center=_CENTER,
                semi_axes=_SEMI_AXES,
                exponent=exponent,
                ell0=ell0,
                profile="exp",
            )
            analytic = pattern.grad(points)
            numeric = _finite_difference_grad(pattern.eval, points, h=1e-6)
            np.testing.assert_allclose(
                analytic,
                numeric,
                rtol=1e-5,
                atol=1e-7,
                err_msg=f"n={exponent}",
            )

    def test_ellipsoid_is_the_exponent_two_superellipsoid(self) -> None:
        """``ellipsoid_pore`` is exactly ``superellipsoid_pore`` at n = 2."""
        ell0 = 0.4
        rng = np.random.default_rng(3)
        points = _CENTER + rng.normal(size=(64, 3)) * 2.0

        ellipsoid = DamagePatterns3D.ellipsoid_pore(center=_CENTER, semi_axes=_SEMI_AXES, ell0=ell0)
        superellipsoid = DamagePatterns3D.superellipsoid_pore(
            center=_CENTER, semi_axes=_SEMI_AXES, exponent=2.0, ell0=ell0
        )

        assert ellipsoid.name == "ellipsoid_pore"
        assert superellipsoid.name == "superellipsoid_pore"
        np.testing.assert_array_equal(ellipsoid.eval(points), superellipsoid.eval(points))
        np.testing.assert_array_equal(ellipsoid.grad(points), superellipsoid.grad(points))

    def test_fd_grad_flag_swaps_in_the_finite_difference_fallback(self) -> None:
        """``fd_grad=True`` swaps in the finite-difference gradient."""
        pattern = DamagePatterns3D.sphere_shaped_pore(
            center=_CENTER, radius=1.0, ell0=0.3, fd_grad=True, fd_eps=1e-5
        )
        points = _CENTER + np.array([[1.5, 0.0, 0.0], [0.0, 2.0, 0.0]])
        analytic = DamagePatterns3D.sphere_shaped_pore(center=_CENTER, radius=1.0, ell0=0.3).grad(
            points
        )

        np.testing.assert_allclose(pattern.grad(points), analytic, rtol=1e-5, atol=1e-8)

    def test_pore_factories_reject_degenerate_geometry(self) -> None:
        """Bad radii / semi-axes / exponents fail loudly at construction."""
        with pytest.raises(ValueError, match="radius must be > 0"):
            DamagePatterns3D.sphere_shaped_pore(center=_CENTER, radius=0.0, ell0=1.0)
        with pytest.raises(ValueError, match="ell0 must be > 0"):
            DamagePatterns3D.sphere_shaped_pore(center=_CENTER, radius=1.0, ell0=0.0)
        with pytest.raises(ValueError, match="semi_axes must be finite and > 0"):
            DamagePatterns3D.ellipsoid_pore(center=_CENTER, semi_axes=[1.0, 0.0, 1.0], ell0=1.0)
        with pytest.raises(ValueError, match=r"exponent must satisfy 2 <= n <= 20"):
            DamagePatterns3D.superellipsoid_pore(
                center=_CENTER, semi_axes=[1.0, 1.0, 1.0], exponent=1.5, ell0=1.0
            )
        with pytest.raises(ValueError, match=r"exponent must satisfy 2 <= n <= 20"):
            DamagePatterns3D.superellipsoid_pore(
                center=_CENTER, semi_axes=[1.0, 1.0, 1.0], exponent=25.0, ell0=1.0
            )
        with pytest.raises(ValueError, match="surface_eps must be >= 0"):
            DamagePatterns3D.sphere_shaped_pore(
                center=_CENTER, radius=1.0, ell0=1.0, surface_eps=-0.1
            )

    def test_pore_evals_are_clean_under_the_seeders_strict_float_error_state(self) -> None:
        """No divide/invalid/overflow escapes at the pore centre or far field."""
        ell0 = 0.3
        extreme = np.array(
            [
                _CENTER,  # the singular centre
                _CENTER + np.array([1e8, 0.0, 0.0]),
                _CENTER + np.array([0.0, -1e8, 1e8]),
                _CENTER + np.array([1e-14, 0.0, 0.0]),
            ]
        )
        patterns = [
            DamagePatterns3D.sphere_shaped_pore(center=_CENTER, radius=1.0, ell0=ell0),
            DamagePatterns3D.ellipsoid_pore(center=_CENTER, semi_axes=_SEMI_AXES, ell0=ell0),
            DamagePatterns3D.superellipsoid_pore(
                center=_CENTER, semi_axes=_SEMI_AXES, exponent=6.0, ell0=ell0
            ),
        ]

        old = np.seterr(over="raise", invalid="raise", divide="raise", under="warn")
        try:
            for pattern in patterns:
                d = pattern.eval(extreme)
                g = pattern.grad(extreme)
                assert np.all(np.isfinite(d)), pattern.name
                assert np.all(np.isfinite(g)), pattern.name
                # Saturated at the centre (the default surface_eps softening
                # leaves d just below 1) and fully decayed in the far field.
                assert d[0] > 0.99, pattern.name
                np.testing.assert_allclose(d[1:3], 0.0, atol=1e-300)
        finally:
            np.seterr(**old)


class TestPorePatternEquilibrium:
    """Pore seeds through the ``PFAT2SeederFFT`` history inversion.

    ``profile='exp'`` is AT2's optimal 1-D profile, so the inverted history stays
    positive in the tail; it decays slowly, so the grid gives ~14*ell0 of
    clearance before the 5*ell0 edge band.
    """

    _GRID = (128, 128, 128)
    _SPACING = _ELL0 / 3.0

    def _seeder(self) -> PF_PatternSeeder:
        return PF_PatternSeeder(PFAT2SeederFFT(ell0=_ELL0, Gf=_GF, ft=_FT, E0=_E0))

    def _query(self) -> tuple[np.ndarray, np.ndarray]:
        centre = np.array(self._GRID, dtype=float) * self._SPACING * 0.5
        probes = np.array([centre, centre + np.array([2.5 * _ELL0, 0.0, 0.0])], dtype=float)
        return centre, probes

    def _common(self, centre: np.ndarray, probes: np.ndarray) -> dict:
        return {
            "d0": 0.99,
            "xyz": centre,
            "Npoints": probes,
            "center": centre,
            "ell0": _ELL0,
            "profile": "exp",
            "surface_eps": None,
            "fd_grad": False,
            "grid_size": self._GRID,
            "spacing": self._SPACING,
            "residual_tol": 1e-4,
            "use_laplacian_history": True,
        }

    @staticmethod
    def _assert_admissible(run, *, residual_tol: float) -> None:
        result = run.result
        assert result.ok, result.message
        assert "Edge check" not in result.message or "Edge check OK" in result.message
        assert result.seed_p99_residual_raw < residual_tol, result.message
        assert result.seed_p99_residual_clamped < residual_tol, result.message
        assert result.seed_frac_need_clamp <= 1e-3, result.message
        assert np.all(np.isfinite(result.d_points))
        assert np.all(result.H_seed_floor_points >= 0.0)
        # The pore body is fully damaged; the probe 2.5*ell0 outside is not.
        assert result.d_points[0] > 0.9
        assert result.d_points[0] > result.d_points[1]

    def test_sphere_pore_seeds_an_admissible_at2_equilibrium(self) -> None:
        """``run_sphere`` produces an equilibrium-consistent seed."""
        centre, probes = self._query()
        run = self._seeder().run_sphere(radius=1.5 * _ELL0, **self._common(centre, probes))

        assert run.pattern_name == "sphere_shaped_pore"
        self._assert_admissible(run, residual_tol=1e-4)

    def test_superellipsoid_pore_seeds_an_admissible_at2_equilibrium(self) -> None:
        """``run_superellipsoid`` (exponent 3) produces an equilibrium-consistent seed."""
        centre, probes = self._query()
        run = self._seeder().run_superellipsoid(
            semi_axes=np.array([1.2, 1.0, 0.9]) * 1.25 * _ELL0,
            exponent=3.0,
            **self._common(centre, probes),
        )

        assert run.pattern_name == "superellipsoid_pore"
        self._assert_admissible(run, residual_tol=1e-4)


@pytest.mark.parametrize(
    ("helper", "factory", "geometry"),
    [
        ("run_sphere", "sphere_shaped_pore", {"radius": 0.5}),
        ("run_ellipsoid", "ellipsoid_pore", {"semi_axes": [0.5, 0.4, 0.3]}),
        (
            "run_superellipsoid",
            "superellipsoid_pore",
            {"semi_axes": [0.5, 0.4, 0.3], "exponent": 3.0},
        ),
    ],
)
@pytest.mark.parametrize(("surface_eps", "fd_grad"), [(None, False), (0.1, True)])
def test_real_pore_helpers_forward_application_options(
    monkeypatch, helper, factory, geometry, surface_eps, fd_grad
):
    """Exercise the real helper, pattern factory, callable workflow and inversion."""
    original = getattr(DamagePatterns3D, factory)
    received = []

    def capture_factory(**kwargs):
        received.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(DamagePatterns3D, factory, staticmethod(capture_factory))
    seeder = PF_PatternSeeder(PFAT2SeederFFT(ell0=0.5, Gf=_GF, ft=_FT, E0=_E0))
    run = getattr(seeder, helper)(
        d0=0.99,
        xyz=np.zeros(3),
        Npoints=np.zeros((1, 3)),
        center=np.zeros(3),
        ell0=0.5,
        profile="exp",
        surface_eps=surface_eps,
        fd_grad=fd_grad,
        grid_size=(8, 8, 8),
        spacing=0.25,
        residual_tol=1e-4,
        use_laplacian_history=True,
        **geometry,
    )
    assert len(received) == 1
    assert received[0]["surface_eps"] == surface_eps
    assert received[0]["fd_grad"] is fd_grad
    assert np.all(np.isfinite(run.result.d_points))
