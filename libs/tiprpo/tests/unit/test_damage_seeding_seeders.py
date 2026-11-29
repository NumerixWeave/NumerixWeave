"""``PFCZMSeederFFT`` / ``PFAT1SeederFFT`` / ``PFAT2SeederFFT``: the public ``run``, laws, Taylor seeds, per-voxel ``ell``.

The per-voxel ``ell`` path must judge a seed in the same norm the solver
equilibrates it in, so ``ell`` enters both residual terms and the ``Y0`` floor.
"""

from __future__ import annotations

from math import pi

import numpy as np
import pytest

from tiprpo.pre.damage_seeding import DamagePatterns3D, PF_PatternSeeder
from tiprpo.pre.damage_seeding.contracts import czm_params
from tiprpo.pre.damage_seeding.pf_at import PFAT1SeederFFT, PFAT2SeederFFT
from tiprpo.pre.damage_seeding.pf_czm import PFCZMSeederFFT

ELL0 = 0.065
ELL_Z = 0.178
GF = 1.7
C_ALPHA = 8.0 / 3.0
E0_REF = 410000.0


def _at1(ell: float = ELL0, *, enforce_Y0: bool = False) -> PFAT1SeederFFT:
    y0 = GF / (C_ALPHA * ell)
    ft = float(np.sqrt(2.0 * E0_REF * y0))
    return PFAT1SeederFFT(ell0=ell, Gf=GF, ft=ft, E0=E0_REF, enforce_Y0=enforce_Y0)


def _fields(shape=(4, 5, 6), seed: int = 3):
    rng = np.random.default_rng(seed)
    d = rng.uniform(0.05, 0.9, size=shape)
    lap = rng.normal(scale=10.0, size=shape)
    H = rng.uniform(0.0, 5.0, size=shape)
    return d, lap, H


def _band_and_ell(n: int = 129):
    """A z-normal band whose ``ell`` field varies across the rim."""
    h = ELL_Z / 16.0
    z = (np.arange(n) - (n - 1) / 2.0) * h
    t = 1.0 - np.abs(z) / (2.0 * ELL_Z)
    d = np.where(t > 0.0, t * t, 0.0).reshape(1, 1, n)
    lap = np.gradient(np.gradient(d, h, axis=2), h, axis=2)
    ell = np.where(np.abs(z) < 1.6 * ELL_Z, ELL_Z, ELL0).reshape(1, 1, n)
    ell = np.convolve(ell.ravel(), np.ones(9) / 9.0, mode="same").reshape(1, 1, n)
    cross = np.gradient(ell, h, axis=2) * np.gradient(d, h, axis=2)
    return d, lap, ell, cross


def _gaussian_seed(xyz: np.ndarray, width2: float):
    """Unit-peak Gaussian shape; the seeder scales it by ``d0``."""
    return lambda points: np.exp(-np.sum((points - xyz) ** 2, axis=1) / width2)


class TestPublicRun:
    def test_h_inversion_seeds_an_exact_equilibrium(self) -> None:
        """Without relaxation the inverted history makes the residual vanish to round-off."""
        seeder = PFCZMSeederFFT(ell0=0.3, Gf=1.2, ft=1.0, E0=100.0, default_spacing=0.2)
        xyz = np.array([0.1, -0.2, 0.05])
        result = seeder.run(
            d0=0.7,
            xyz=xyz,
            d=None,
            Npoints=np.array([xyz, [0.2, -0.2, 0.05], [-0.15, 0.1, -0.05]]),
            grid_size=(8, 8, 8),
            d_func=_gaussian_seed(xyz, 0.08),
            spacing=0.2,
            residual_tol=1e-6,
        )

        assert result.residual_inf_grid < 1e-12
        assert result.residual_inf_points < 1e-12
        assert result.seed_p99_residual_clamped < 1e-12
        assert result.frac_H_negative_raw_grid == 0.0
        assert result.seed_frac_need_clamp == 0.0
        np.testing.assert_allclose(result.H_seed_floor_points, result.H_points, rtol=1e-10)
        # An 8^3 grid is too small for the seed to decay before the faces.
        assert not result.ok
        assert result.message.startswith("Edge check failed:")

    def test_relaxed_run_plots_only_on_request(self, monkeypatch: pytest.MonkeyPatch) -> None:
        seeder = PFCZMSeederFFT(
            ell0=0.1, Gf=1.2, ft=1.0, E0=100.0, default_spacing=0.1, relax_d=True
        )
        diagnostics: list[dict[str, object]] = []
        monkeypatch.setattr(
            seeder, "plot_damage_slices_pre_post", lambda **kwargs: diagnostics.append(kwargs)
        )
        xyz = np.zeros(3)
        run_kwargs = {
            "d0": 0.8,
            "xyz": xyz,
            "d": None,
            "Npoints": np.array([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0]]),
            "grid_size": (16, 16, 16),
            "d_func": lambda points: np.exp(
                -np.minimum(np.sum((points - xyz) ** 2, axis=1) / 0.002, 100.0)
            ),
            "spacing": 0.1,
            "relax_outer": 1,
            "relax_inner": 1,
            "relax_tol": 0.0,
        }
        seeder.run(**run_kwargs)
        assert diagnostics == []

        result = seeder.run(**run_kwargs, plot_relaxation=True)

        assert len(diagnostics) == 1
        assert np.all(np.isfinite(result.d_points))
        assert result.message.startswith("Seeding OK:")

    def test_run_drives_the_engine_and_refreshes_history_each_outer_pass(self, monkeypatch):
        class CountingSeeder(PFCZMSeederFFT):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                self.history_calls = 0

            def _compute_history(self, **kwargs):
                self.history_calls += 1
                return super()._compute_history(**kwargs)

        ell0 = 0.5
        seeder = CountingSeeder(
            ell0=ell0, Gf=2.0, ft=1.0, E0=10.0, relax_d=True, edge_band_factor=2.0
        )
        for legacy in ("_relax_d_with_fft_seed_limited", "_relax_d_with_fft_windowed"):
            monkeypatch.setattr(
                seeder, legacy, lambda *a, **k: pytest.fail("run must call the engine directly")
            )
        monkeypatch.setattr(seeder, "plot_damage_slices_pre_post", lambda **kwargs: None)

        result = seeder.run(
            d0=0.9,
            xyz=np.zeros(3),
            d=None,
            Npoints=np.array([[0.0, 0.0, 0.0]]),
            grid_size=(24, 24, 24),
            spacing=0.25,
            d_func=lambda points: np.exp(-np.sum(points * points, axis=1) / ell0**2),
            relax_outer=2,
            relax_inner=1,
            relax_tol=0.0,
            edge_taper_factor=1.0,
        )

        assert seeder.history_calls == 4
        assert result.d_points.shape == (1,)
        assert np.isfinite(result.d_points).all()

    def test_run_accepts_anisotropic_spacing(self, monkeypatch):
        monkeypatch.setattr(PFCZMSeederFFT, "plot_damage_slices_pre_post", lambda self, **kw: None)
        ell0 = 0.5
        seeder = PFCZMSeederFFT(ell0=ell0, Gf=2.0, ft=1.0, E0=10.0, relax_d=True)

        result = seeder.run(
            d0=0.9,
            xyz=np.zeros(3),
            d=None,
            Npoints=np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.02]]),
            grid_size=(24, 24, 12),
            spacing=(0.0254, 0.0254, 0.0890),
            d_func=lambda points: np.exp(-np.sum(points * points, axis=1) / ell0**2),
            relax_outer=2,
            relax_inner=5,
            relax_tol=1e-6,
            edge_taper_factor=1.0,
        )

        assert result.d_points.shape == (2,)
        for field in (result.d_points, result.H_points, result.grad_d_points, result.lap_d_points):
            assert np.isfinite(field).all()

    def test_make_grid_extent_uses_per_axis_spacing(self):
        seeder = PFCZMSeederFFT(ell0=0.5, Gf=2.0, ft=1.0, E0=10.0)
        hx, hy, hz = 0.1, 0.2, 0.7
        nx, ny, nz = 9, 11, 13

        grid, _origin = seeder._make_grid(xyz=np.zeros(3), grid_size=(nx, ny, nz), h=(hx, hy, hz))

        np.testing.assert_allclose(grid[-1, 0, 0, 0] - grid[0, 0, 0, 0], (nx - 1) * hx, rtol=1e-12)
        np.testing.assert_allclose(grid[0, -1, 0, 1] - grid[0, 0, 0, 1], (ny - 1) * hy, rtol=1e-12)
        np.testing.assert_allclose(grid[0, 0, -1, 2] - grid[0, 0, 0, 2], (nz - 1) * hz, rtol=1e-12)

    def test_edge_check_band_uses_per_axis_spacing(self):
        """A voxel 5 cells from the z face is outside the 2-cell z band, not a shared 10-cell one."""
        seeder = PFCZMSeederFFT(ell0=1.0, Gf=2.0, ft=1.0, E0=10.0, edge_band_factor=1.0)
        shape = (30, 30, 30)
        d_grid = np.zeros(shape)
        d_grid[15, 15, 5] = 1.0

        ok, msg = seeder._check_edges(d_grid, shape, (0.1, 0.1, 0.5))

        assert ok, msg


class TestLaws:
    def test_canonical_law_reproduces_the_built_in_czm_seeder(self) -> None:
        common = {"ell0": 0.3, "Gf": 1.2, "ft": 1.0, "E0": 100.0, "default_spacing": 0.2}
        built_in = PFCZMSeederFFT(**common)
        canonical = PFCZMSeederFFT(**common, law=czm_params(Gf=1.2, ell0=0.3, ft=1.0, E0=100.0))
        d = np.array([0.0, 0.1, 0.5, 0.9], dtype=np.float64)
        np.testing.assert_allclose(built_in.alpha_prime(d), canonical.alpha_prime(d), rtol=1e-10)
        np.testing.assert_allclose(built_in.omega_prime(d), canonical.omega_prime(d), rtol=1e-10)

        xyz = np.zeros(3)
        run_kwargs = {
            "d0": 0.7,
            "xyz": xyz,
            "d": None,
            "Npoints": np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]),
            "grid_size": (8, 8, 8),
            "spacing": 0.2,
            "d_func": _gaussian_seed(xyz, 0.08),
        }
        a = built_in.run(**run_kwargs)
        b = canonical.run(**run_kwargs)
        for field in ("d_points", "H_points", "grad_d_points", "lap_d_points"):
            np.testing.assert_allclose(getattr(a, field), getattr(b, field), rtol=1e-10, atol=1e-12)

    def test_canonical_law_must_match_the_constructor_parameters(self) -> None:
        mismatched = czm_params(Gf=1.2, ell0=0.3, ft=2.0, E0=100.0)
        with pytest.raises(ValueError, match="must match the constructor"):
            PFCZMSeederFFT(ell0=0.3, Gf=1.2, ft=1.0, E0=100.0, law=mismatched)

    def test_closure_keywords_are_deprecated_but_honoured(self) -> None:
        with pytest.warns(DeprecationWarning, match="omega_prime=.*alpha_prime=.*deprecated"):
            seeder = PFCZMSeederFFT(
                ell0=0.3,
                Gf=1.2,
                ft=1.0,
                E0=100.0,
                omega_prime=lambda d: -np.ones_like(d),
                alpha_prime=lambda d: np.zeros_like(d),
            )
        np.testing.assert_allclose(seeder.omega_prime(np.array([0.25])), [-1.0])
        np.testing.assert_allclose(seeder.alpha_prime(np.array([0.25])), [0.0])

    def test_at_seeders_and_custom_laws_supply_alpha_prime(self) -> None:
        at1 = PFAT1SeederFFT(ell0=0.3, Gf=1.2, ft=1.0, E0=100.0)
        at2 = PFAT2SeederFFT(ell0=0.3, Gf=1.2, ft=1.0, E0=100.0)
        np.testing.assert_allclose(at1.alpha_prime(np.array([0.25])), [1.0])
        np.testing.assert_allclose(at2.alpha_prime(np.array([0.25])), [0.5])

        class CustomLaw:
            c_alpha = pi

            @staticmethod
            def dalpha(d: np.ndarray) -> np.ndarray:
                return np.zeros_like(d)

            @staticmethod
            def domega(d: np.ndarray) -> np.ndarray:
                return -np.ones_like(d)

        custom = PFCZMSeederFFT(ell0=0.3, Gf=1.2, ft=1.0, E0=100.0, law=CustomLaw())
        np.testing.assert_allclose(custom.alpha_prime(np.array([0.25])), [0.0])
        np.testing.assert_allclose(custom.omega_prime(np.array([0.25])), [-1.0])


@pytest.fixture
def at2_seeder():
    return PFAT2SeederFFT(ell0=0.5, Gf=100.0, ft=3e5, E0=3e10)


class TestTaylorSeed:
    """``method='taylor'`` is admitted on the dimensionless variation across the sampled grid."""

    @pytest.mark.parametrize("family", ["sphere_shaped_pore", "ellipsoid_pore"])
    @pytest.mark.parametrize("fd_grad", [False, True])
    def test_run_rejects_a_stationary_pore_centre(self, at2_seeder, family, fd_grad):
        geometry = (
            {"radius": 1.0} if family == "sphere_shaped_pore" else {"semi_axes": [1.0, 0.8, 0.6]}
        )
        pattern = getattr(DamagePatterns3D, family)(
            center=np.zeros(3), ell0=0.5, fd_grad=fd_grad, **geometry
        )
        with pytest.raises(ValueError, match=r"degenerate gradient.*method='callable'"):
            at2_seeder.run(
                d0=1.0,
                xyz=np.zeros(3),
                d=None,
                Npoints=np.zeros((1, 3)),
                grid_size=(8, 8, 8),
                method="taylor",
                grad_func=(lambda xyz: pattern.grad(xyz.reshape(1, 3)))
                if fd_grad
                else pattern.grad,
            )

    @pytest.mark.parametrize("length_scale", [1e-200, 1e200])
    def test_expansion_is_invariant_under_length_units(self, at2_seeder, length_scale):
        grid, _ = at2_seeder._make_grid(xyz=np.zeros(3), grid_size=(4, 4, 4), h=length_scale)
        gradient = np.array([0.1, -0.05, 0.02]) / length_scale
        actual = at2_seeder.gen_dspread(
            grid=grid, d0=0.5, xyz=np.zeros(3), method="taylor", grad_func=lambda _: gradient
        )
        expected = 0.5 + (grid / length_scale) @ np.array([0.1, -0.05, 0.02])
        np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-15)
        assert np.ptp(actual) > 0.1

    @pytest.mark.parametrize("gradient", [[0.0, 0.0, 0.0], [1e-300, 0.0, 0.0]])
    def test_rejects_unresolved_grid_variation(self, at2_seeder, gradient):
        grid, _ = at2_seeder._make_grid(xyz=np.zeros(3), grid_size=(4, 4, 4), h=1.0)
        with pytest.raises(ValueError, match="degenerate gradient"):
            at2_seeder.gen_dspread(
                grid=grid, d0=0.5, xyz=np.zeros(3), method="taylor", grad_func=lambda _: gradient
            )

    @pytest.mark.parametrize(
        "gradient", [[np.nan, 0.0, 0.0], [1.0, 2.0], None], ids=["nan", "two-components", "none"]
    )
    def test_rejects_invalid_gradient(self, at2_seeder, gradient):
        grid, _ = at2_seeder._make_grid(xyz=np.zeros(3), grid_size=(4, 4, 4), h=1.0)
        with pytest.raises(ValueError, match="three finite gradient components"):
            at2_seeder.gen_dspread(
                grid=grid, d0=0.5, xyz=np.zeros(3), method="taylor", grad_func=lambda _: gradient
            )

    def test_rejects_overflowing_projection(self, at2_seeder):
        grid, _ = at2_seeder._make_grid(xyz=np.zeros(3), grid_size=(4, 4, 4), h=1e200)
        with pytest.raises(ValueError, match="non-finite damage increments"):
            at2_seeder.gen_dspread(
                grid=grid,
                d0=0.5,
                xyz=np.zeros(3),
                method="taylor",
                grad_func=lambda _: [1e200, 0.0, 0.0],
            )

    def test_callable_seed_stays_nonuniform_at_a_stationary_centre(self, at2_seeder):
        pattern = DamagePatterns3D.sphere_shaped_pore(center=np.zeros(3), radius=0.5, ell0=0.5)
        grid, _ = at2_seeder._make_grid(xyz=np.zeros(3), grid_size=(8, 8, 8), h=0.5)
        actual = at2_seeder.gen_dspread(
            grid=grid,
            d0=1.0,
            xyz=np.zeros(3),
            method="callable",
            d_func=pattern.eval,
            grad_func=pattern.grad,
        )
        expected = np.clip(pattern.eval(grid.reshape(-1, 3)), 0.0, 1.0 - at2_seeder.d_clip_eps)
        np.testing.assert_array_equal(actual.ravel(), expected)
        assert np.ptp(actual) > 0.5


_AMP_ELL0 = 0.5
_AMP_CENTRE = np.array([0.3, -0.2, 0.1])
_AMP_R = 2.0
_X = np.array([1.0, 0.0, 0.0])
_Z = np.array([0.0, 0.0, 1.0])

# (pattern factory, point where the unit-peak shape is maximal)
_AMPLITUDE_PATTERNS = {
    "penny": (
        lambda profile: DamagePatterns3D.penny_shaped_crack(
            center=_AMP_CENTRE, normal=_Z, radius=_AMP_R, ell0=_AMP_ELL0, profile=profile
        ),
        _AMP_CENTRE,
    ),
    "cylinder_conic": (
        lambda profile: DamagePatterns3D.cylindrical_crack_with_conic_faces(
            center=_AMP_CENTRE,
            axis=_Z,
            radius=_AMP_R,
            length=4.0,
            cone_length=1.0,
            ell0=_AMP_ELL0,
            profile=profile,
        ),
        _AMP_CENTRE + _AMP_R * _X,
    ),
    "curved_band": (
        lambda profile: DamagePatterns3D.curved_band_ring(
            center=_AMP_CENTRE,
            normal=_Z,
            radius=_AMP_R,
            tx=1.0,
            ty=1.0,
            tz=1.0,
            ell0=_AMP_ELL0,
            profile=profile,
            use_anisotropic_metric=False,
        ),
        _AMP_CENTRE + _AMP_R * _X,
    ),
    "sphere": (
        lambda profile: DamagePatterns3D.sphere_shaped_pore(
            center=_AMP_CENTRE, radius=_AMP_R, ell0=_AMP_ELL0, profile=profile
        ),
        _AMP_CENTRE,
    ),
    "ellipsoid": (
        lambda profile: DamagePatterns3D.ellipsoid_pore(
            center=_AMP_CENTRE, semi_axes=np.array([2.0, 1.5, 1.0]), ell0=_AMP_ELL0, profile=profile
        ),
        _AMP_CENTRE,
    ),
    "superellipsoid": (
        lambda profile: DamagePatterns3D.superellipsoid_pore(
            center=_AMP_CENTRE,
            semi_axes=np.array([2.0, 1.5, 1.0]),
            exponent=4.0,
            ell0=_AMP_ELL0,
            profile=profile,
        ),
        _AMP_CENTRE,
    ),
}


class TestPatternAmplitude:
    """Every pattern seeds a peak of ``d0`` (``d0`` was ignored on the callable path).

    The FFT grid is centred on the shape's maximum with an odd size, so the maximum is a
    grid node and the sampled value is the grid value there (no interpolation).
    """

    @pytest.mark.parametrize("d0", [0.1, 0.5, 1.0])
    @pytest.mark.parametrize("name", sorted(_AMPLITUDE_PATTERNS))
    def test_seeded_peak_is_d0(self, name, d0, at2_seeder):
        make, peak_xyz = _AMPLITUDE_PATTERNS[name]
        pattern = make("gaussian")
        run = PF_PatternSeeder(at2_seeder).run_pattern(
            d0=d0,
            xyz=peak_xyz,
            Npoints=peak_xyz.reshape(1, 3),
            pattern=pattern,
            grid_size=(33, 33, 33),
            spacing=_AMP_ELL0 / 3.0,
        )
        cap = 1.0 - at2_seeder.d_clip_eps
        shape_peak = float(pattern.eval(peak_xyz.reshape(1, 3))[0])
        # The shapes' surface smoothing (0.2 ell0) leaves their maximum 1 - O(1e-5).
        assert shape_peak == pytest.approx(1.0, abs=5e-5)
        assert run.result.d_points[0] == pytest.approx(min(d0 * shape_peak, cap), rel=1e-12)
        assert run.result.d_points[0] == pytest.approx(min(d0, cap), rel=5e-5)
        assert np.all(np.isfinite(run.result.H_points))

    @pytest.mark.parametrize("profile", ["gaussian", "exp", "tanh"])
    def test_every_profile_peaks_at_d0(self, profile, at2_seeder):
        make, peak_xyz = _AMPLITUDE_PATTERNS["penny"]
        grid, _ = at2_seeder._make_grid(xyz=peak_xyz, grid_size=(9, 9, 9), h=_AMP_ELL0 / 3.0)
        d = at2_seeder.gen_dspread(
            grid=grid, d0=0.4, xyz=peak_xyz, method="callable", d_func=make(profile).eval
        )
        # exp and tanh have a kink at the surface that the 0.2 ell0 smoothing rounds off.
        assert d.max() == pytest.approx(0.4, rel=5e-3)
        assert d[4, 4, 4] == d.max()

    @pytest.mark.parametrize("d0", [-0.1, 1.5, float("nan")])
    def test_callable_rejects_d0_outside_unit_interval(self, d0, at2_seeder):
        grid, _ = at2_seeder._make_grid(xyz=np.zeros(3), grid_size=(4, 4, 4), h=0.5)
        with pytest.raises(ValueError, match="0 <= d0 <= 1"):
            at2_seeder.gen_dspread(
                grid=grid, d0=d0, xyz=np.zeros(3), method="callable", d_func=lambda p: p[:, 0]
            )


class TestPerVoxelEll:
    def test_scalar_path_is_unchanged(self):
        """Float multiply is not associative; the scalar grouping must stay verbatim."""
        d, lap, H = _fields()
        seeder = _at1()
        expected = (
            (2.0 * ELL0 / C_ALPHA) * GF * lap
            - np.asarray(seeder.omega_prime(d)) * H
            - (GF / (C_ALPHA * ELL0)) * np.asarray(seeder.alpha_prime(d))
        )
        assert np.array_equal(seeder._residual_grid(d_grid=d, lap_grid=lap, H_grid=H), expected)

    def test_constant_ell_grid_is_bit_identical_to_the_scalar(self):
        d, lap, H = _fields()
        seeder = _at1()
        constant = np.full(d.shape, ELL0)
        assert np.array_equal(
            seeder._residual_grid(d_grid=d, lap_grid=lap, H_grid=H),
            seeder._residual_grid(d_grid=d, lap_grid=lap, H_grid=H, ell_grid=constant),
        )

        h_raw_s, h_s = seeder._compute_history(d_grid=d, lap_grid=lap, use_laplacian_history=True)
        h_raw_g, h_g = seeder._compute_history(
            d_grid=d, lap_grid=lap, use_laplacian_history=True, ell_grid=constant
        )
        assert np.array_equal(h_raw_s, h_raw_g)
        assert np.array_equal(h_s, h_g)

    def test_ell_enters_both_residual_terms_voxel_by_voxel(self):
        """Per-voxel ``ell_z`` equals an ``ell_z`` seeder; a gradient-only weighting does not."""
        d, lap, H = _fields()
        wide = _at1(ELL_Z)._residual_grid(d_grid=d, lap_grid=lap, H_grid=H)
        thin = _at1(ELL0)._residual_grid(d_grid=d, lap_grid=lap, H_grid=H)

        uniform = _at1()._residual_grid(
            d_grid=d, lap_grid=lap, H_grid=H, ell_grid=np.full(d.shape, ELL_Z)
        )
        assert np.allclose(uniform, wide, rtol=0.0, atol=1e-15)

        ell_grid = np.full(d.shape, ELL0)
        ell_grid[:2] = ELL_Z
        mixed = _at1()._residual_grid(d_grid=d, lap_grid=lap, H_grid=H, ell_grid=ell_grid)
        assert np.allclose(mixed[:2], wide[:2], atol=1e-15)
        assert np.allclose(mixed[2:], thin[2:], atol=1e-15)

        gradient_only = (
            (2.0 * ELL_Z / C_ALPHA) * GF * lap
            - np.asarray(_at1().omega_prime(d)) * H
            - (GF / (C_ALPHA * ELL0)) * np.asarray(_at1().alpha_prime(d))
        )
        assert not np.allclose(gradient_only, wide)

    def test_history_inversion_uses_the_field_in_both_terms(self):
        d, lap, _ = _fields()
        raw_per_voxel, _ = _at1(ELL0)._compute_history(
            d_grid=d, lap_grid=lap, use_laplacian_history=True, ell_grid=np.full(d.shape, ELL_Z)
        )
        raw_native, _ = _at1(ELL_Z)._compute_history(
            d_grid=d, lap_grid=lap, use_laplacian_history=True
        )
        assert np.allclose(raw_per_voxel, raw_native, rtol=0.0, atol=1e-12)

    def test_a_z_widened_profile_is_equilibrated_only_in_the_matching_metric(self):
        """The AT1 optimal profile of half-width ``2*ell_z`` needs no history under ``ell_z``.

        Under the isotropic ``ell0`` metric the same seed demands
        ``(Gf/c_alpha) (1/ell0 - ell0/ell_z**2) / -omega'(d)`` of history.
        """
        n = 401
        h = ELL_Z / 50.0
        z = (np.arange(n) - (n - 1) / 2.0) * h
        half_width = 2.0 * ELL_Z
        t = 1.0 - np.abs(z) / half_width
        d = np.where(t > 0.0, t * t, 0.0).reshape(1, 1, n)
        lap = np.gradient(np.gradient(d, h, axis=2), h, axis=2)
        interior = ((np.abs(z) > 0.25 * half_width) & (np.abs(z) < 0.75 * half_width)).reshape(
            1, 1, n
        )

        matched, _ = _at1(ELL0)._compute_history(
            d_grid=d, lap_grid=lap, use_laplacian_history=True, ell_grid=np.full(d.shape, ELL_Z)
        )
        mismatched, _ = _at1(ELL0)._compute_history(
            d_grid=d, lap_grid=lap, use_laplacian_history=True
        )

        assert np.max(np.abs(matched[interior])) < 1.0e-9
        expected = (GF / C_ALPHA) * (1.0 / ELL0 - ELL0 / (ELL_Z * ELL_Z))
        predicted = expected / np.maximum(-np.asarray(_at1().omega_prime(d)), 1e-30)
        assert np.allclose(mismatched[interior], predicted[interior], rtol=1e-3)
        assert np.max(np.abs(mismatched[interior])) > 1.0

    def test_divergence_cross_term_enters_residual_and_history(self):
        """``div(ell grad d) = ell lap d + grad ell . grad d``: the cross term is not negligible."""
        d, lap, ell, cross = _band_and_ell()
        H = np.zeros_like(d)
        seeder = _at1()

        without = seeder._residual_grid(d_grid=d, lap_grid=lap, H_grid=H, ell_grid=ell)
        with_cross = seeder._residual_grid(
            d_grid=d, lap_grid=lap, H_grid=H, ell_grid=ell, grad_ell_dot_grad_d=cross
        )
        assert not np.allclose(without, with_cross)
        assert np.allclose(with_cross - without, (2.0 / C_ALPHA) * GF * cross, atol=1e-12)

        raw_without, _ = seeder._compute_history(
            d_grid=d, lap_grid=lap, use_laplacian_history=True, ell_grid=ell
        )
        raw_with, _ = seeder._compute_history(
            d_grid=d,
            lap_grid=lap,
            use_laplacian_history=True,
            ell_grid=ell,
            grad_ell_dot_grad_d=cross,
        )
        assert not np.allclose(raw_without, raw_with)

    def test_y0_floor_is_per_voxel(self):
        """The solver's local threshold is ``Y0 * ell0 / ell``; a scalar floor over-drives."""
        seeder = _at1()
        assert seeder.y0_field(None) == pytest.approx(seeder.Y0)

        floor = seeder.y0_field(np.full((2, 2, 4), ELL_Z))
        assert np.allclose(floor, seeder.Y0 * (ELL0 / ELL_Z))
        assert float(np.max(floor)) < seeder.Y0

        d, lap, ell, _ = _band_and_ell()
        enforcing = _at1(enforce_Y0=True)
        _, H = enforcing._compute_history(
            d_grid=d, lap_grid=lap, use_laplacian_history=True, ell_grid=ell
        )
        assert float(H.ravel()[(ell > 0.9 * ELL_Z).ravel()].min()) < enforcing.Y0

    def test_residual_points_accepts_a_per_voxel_ell(self):
        d, lap, H = _fields(shape=(40,))
        seeder = _at1()
        scalar = seeder._residual_points(d_pts=d, lap_pts=lap, H_pts=H)
        same = seeder._residual_points(
            d_pts=d, lap_pts=lap, H_pts=H, ell_pts=np.full(d.shape, ELL0)
        )
        assert np.array_equal(scalar, same)

        wide = seeder._residual_points(
            d_pts=d, lap_pts=lap, H_pts=H, ell_pts=np.full(d.shape, ELL_Z)
        )
        native = _at1(ELL_Z)._residual_points(d_pts=d, lap_pts=lap, H_pts=H)
        assert np.allclose(wide, native, atol=1e-15)

    @pytest.mark.parametrize("bad_shape", [(1, 8, 9), (9,), (2, 2, 2)])
    def test_broadcastable_but_wrong_ell_shapes_are_refused(self, bad_shape):
        """A ``(1, 8, 9)`` field would silently tile one plane across a ``(7, 8, 9)`` seed."""
        d, lap, H = _fields(shape=(7, 8, 9))
        with pytest.raises(ValueError, match="broadcasting is refused"):
            _at1()._residual_grid(d_grid=d, lap_grid=lap, H_grid=H, ell_grid=np.ones(bad_shape))

    @pytest.mark.parametrize("bad", [0.0, np.nan])
    def test_non_positive_or_non_finite_ell_is_refused(self, bad):
        d, lap, H = _fields(shape=(4, 4, 4))
        ell = np.full((4, 4, 4), ELL0)
        ell[0, 0, 0] = bad
        with pytest.raises(ValueError, match="finite and strictly positive"):
            _at1()._residual_grid(d_grid=d, lap_grid=lap, H_grid=H, ell_grid=ell)
