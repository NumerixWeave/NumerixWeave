"""``ExplicitSpectralRelaxation`` and ``GridSpec``: equilibria, seed-cap/window constraints, spacing handling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tiprpo.pre.damage_seeding import relaxation as relaxation_module
from tiprpo.pre.damage_seeding.patterns import DamagePatterns3D
from tiprpo.pre.damage_seeding.relaxation import (
    ConstrainedRelaxationSolver,
    ExplicitSpectralRelaxation,
    GridSpec,
    PFLawCallables,
    RelaxationEngine,
    RelaxOptions,
)


def _manufactured_law() -> PFLawCallables:
    """Return a law for which ``H = -C * lap(d)`` is an exact equilibrium."""
    return PFLawCallables(
        ell0=1.0,
        Gf=2.0,
        c_alpha=np.pi,
        omega_prime=lambda d: -np.ones_like(d),
        alpha_prime=lambda d: np.zeros_like(d),
    )


def _czm_law(
    *, ell0: float = 1.0, Gf: float = 2.0, ft: float = 1.0, E0: float = 10.0
) -> PFLawCallables:
    """Build PFCZMSeederFFT's default CZM callables for golden-field coverage."""
    lch = E0 * Gf / (ft * ft)
    a1 = (4.0 / np.pi) * (lch / ell0)

    def omega_prime(d: np.ndarray) -> np.ndarray:
        denominator = (1.0 - d) ** 2 + a1 * d * (1.0 - d / 2.0)
        return -a1 * (1.0 - d) / np.power(denominator, 2.0)

    return PFLawCallables(
        ell0=ell0,
        Gf=Gf,
        c_alpha=np.pi,
        omega_prime=omega_prime,
        alpha_prime=lambda d: 2.0 - 2.0 * d,
    )


PARITY_GOLDEN = Path(__file__).resolve().parents[1] / "_golden" / "explicit_relaxation_parity.npz"


def compute_relaxation_parity_fields() -> dict[str, np.ndarray]:
    """Penny/curved seed-limited and windowed fields (windowed ones times the edge taper).

    Shared with ``_capture_explicit_relaxation_golden.py`` so the golden and the
    test compute the same thing.
    """
    shape = (12, 12, 12)
    spacing = 0.25
    ell0 = 0.5
    Gf = 2.0
    ft = 1.0
    E0 = 10.0
    axis = np.arange(shape[0], dtype=float) * spacing
    X, Y, Z = np.meshgrid(axis, axis, axis, indexing="ij")
    points = np.column_stack((X.ravel(), Y.ravel(), Z.ravel()))
    center = np.full(3, shape[0] * spacing / 2.0)
    patterns = (
        (
            "penny",
            DamagePatterns3D.penny_shaped_crack(
                center=center,
                normal=np.array([0.0, 0.0, 1.0]),
                radius=0.75,
                ell0=ell0,
                profile="gaussian",
            ),
        ),
        (
            "curved",
            DamagePatterns3D.curved_band_ring(
                center=center,
                normal=np.array([0.0, 0.0, 1.0]),
                radius=0.75,
                tx=0.5,
                ty=20.0,
                tz=0.5,
                ell0=ell0,
                profile="gaussian",
            ),
        ),
    )
    law = _czm_law(ell0=ell0, Gf=Gf, ft=ft, E0=E0)
    engine = ExplicitSpectralRelaxation()
    common = {
        "max_iterations": 4,
        "tolerance": 0.0,
        "step": 0.1,
        "d_active": 0.05,
        "edge_taper_factor": 1.0,
    }
    taper = relaxation_module._make_edge_window(
        shape,
        band_cells=int(np.ceil((common["edge_taper_factor"] * ell0) / spacing)),
    )

    fields: dict[str, np.ndarray] = {}
    for name, pattern in patterns:
        d_seed = pattern.eval(points).reshape(shape)
        H = np.where(d_seed >= 0.05, 0.2 + 0.05 * d_seed, 0.0)

        seed_limited = engine.solve(
            d_seed,
            d_seed=d_seed,
            H=H,
            grid=GridSpec(shape=shape, spacing=spacing),
            law=law,
            options=RelaxOptions(
                constraint_mode="seed_limited",
                keep_core=True,
                core_threshold=0.9,
                **common,
            ),
        )
        fields[f"{name}_seed_limited"] = seed_limited.d

        windowed = engine.solve(
            d_seed,
            d_seed=d_seed,
            H=H,
            grid=GridSpec(shape=shape, spacing=spacing),
            law=law,
            options=RelaxOptions(constraint_mode="windowed", **common),
        )
        fields[f"{name}_windowed"] = windowed.d * taper

    return fields


def _spectral_laplacian(
    field: np.ndarray, spacing: float | tuple[float, float, float]
) -> np.ndarray:
    """Reference spectral Laplacian; each axis's wavevector uses its own spacing."""
    hx, hy, hz = relaxation_module._normalize_spacing(spacing)
    axes_h = (hx, hy, hz)
    axes = [2.0 * np.pi * np.fft.fftfreq(size, d=h) for size, h in zip(field.shape, axes_h)]
    KX, KY, KZ = np.meshgrid(*axes, indexing="ij")
    return np.fft.ifftn(-(KX * KX + KY * KY + KZ * KZ) * np.fft.fftn(field)).real


class TestExplicitSpectralRelaxation:
    def test_one_d_czm_optimal_profile_reaches_expected_residual(self):
        """A standalone 1-D CZM-profile field has its manufactured residual."""
        shape = (16, 4, 4)
        spacing = 0.25
        x = (np.arange(shape[0], dtype=float) - shape[0] / 2.0) * spacing
        profile = np.clip(1.0 - np.abs(x) / 2.0, 0.0, None) ** 2
        d0 = np.broadcast_to(profile[:, None, None], shape).copy()
        law = _manufactured_law()
        C = (2.0 * law.ell0 / law.c_alpha) * law.Gf
        H = -C * _spectral_laplacian(d0, spacing)

        result = ExplicitSpectralRelaxation().solve(
            d0,
            d_seed=d0,
            H=H,
            grid=GridSpec(shape=shape, spacing=spacing),
            law=law,
            options=RelaxOptions(max_iterations=3, tolerance=1e-10, edge_taper_factor=1.0),
        )

        assert result.converged
        assert result.iterations == 1
        assert result.residual_history[-1] <= 1e-10
        np.testing.assert_allclose(result.d, d0, rtol=1e-10, atol=1e-12)

    def test_manufactured_equilibrium_reaches_expected_residual_on_anisotropic_grid(self):
        """On a 1:1:3.5 grid the equilibrium holds only if every axis keeps its own spacing."""
        shape = (16, 16, 6)
        hx, hy, hz = 0.1, 0.1, 0.35
        x = (np.arange(shape[0], dtype=float) - shape[0] / 2.0) * hx
        y = (np.arange(shape[1], dtype=float) - shape[1] / 2.0) * hy
        z = (np.arange(shape[2], dtype=float) - shape[2] / 2.0) * hz
        profile_x = np.clip(1.0 - np.abs(x) / 2.0, 0.0, None) ** 2
        profile_y = np.clip(1.0 - np.abs(y) / 2.0, 0.0, None) ** 2
        profile_z = np.clip(1.0 - np.abs(z) / 2.0, 0.0, None) ** 2
        d0 = profile_x[:, None, None] * profile_y[None, :, None] * profile_z[None, None, :]
        law = _manufactured_law()
        C = (2.0 * law.ell0 / law.c_alpha) * law.Gf
        H = -C * _spectral_laplacian(d0, (hx, hy, hz))

        result = ExplicitSpectralRelaxation().solve(
            d0,
            d_seed=d0,
            H=H,
            grid=GridSpec(shape=shape, spacing=(hx, hy, hz)),
            law=law,
            options=RelaxOptions(max_iterations=3, tolerance=1e-9, edge_taper_factor=1.0),
        )

        assert result.converged
        assert result.iterations == 1
        assert result.residual_history[-1] <= 1e-9
        np.testing.assert_allclose(result.d, d0, rtol=1e-9, atol=1e-11)

    def test_solve_cubic_regression_scalar_vs_triplet_bit_identical(self):
        """A scalar spacing and its ``(h, h, h)`` triplet give bit-identical solves."""
        shape = (8, 8, 8)
        h = 0.4
        coordinates = np.indices(shape, dtype=float)
        radius_squared = sum((coordinates[axis] - 3.5) ** 2 for axis in range(3))
        d_seed = np.exp(-radius_squared / 5.0)
        H = np.where(d_seed >= 0.15, 0.2 + 0.05 * d_seed, 0.0)
        law = _czm_law()
        options = RelaxOptions(
            max_iterations=4,
            tolerance=0.0,
            step=0.1,
            d_active=0.05,
            edge_taper_factor=1.0,
            keep_core=True,
            core_threshold=0.9,
        )

        result_scalar = ExplicitSpectralRelaxation().solve(
            d_seed,
            d_seed=d_seed,
            H=H,
            grid=GridSpec(shape=shape, spacing=h),
            law=law,
            options=options,
        )
        result_triplet = ExplicitSpectralRelaxation().solve(
            d_seed,
            d_seed=d_seed,
            H=H,
            grid=GridSpec(shape=shape, spacing=(h, h, h)),
            law=law,
            options=options,
        )

        np.testing.assert_array_equal(result_scalar.d, result_triplet.d)
        assert result_scalar.residual_history == result_triplet.residual_history

    def test_seed_cap_core_preservation_and_window_constraints(self):
        """Seed-limited keeps the cap and the core; windowed keeps quiet edges; outer passes count."""
        shape = (8, 8, 8)
        spacing = 0.5
        coordinates = np.indices(shape, dtype=float)
        radius_squared = sum((coordinates[axis] - 3.5) ** 2 for axis in range(3))
        d_seed = np.exp(-radius_squared / 5.0)
        H = np.where(d_seed >= 0.15, 0.2 + 0.05 * d_seed, 0.0)
        law = _czm_law()

        result = ExplicitSpectralRelaxation().solve(
            d_seed,
            d_seed=d_seed,
            H=H,
            grid=GridSpec(shape=shape, spacing=spacing),
            law=law,
            options=RelaxOptions(
                max_iterations=4,
                tolerance=0.0,
                step=0.1,
                d_active=0.05,
                edge_taper_factor=1.0,
                keep_core=True,
                core_threshold=0.9,
            ),
        )

        assert result.converged is False
        assert result.iterations == 4
        assert np.all(result.d <= d_seed + 1e-14)
        assert np.all(result.d[0] == 0.0)
        core = d_seed >= 0.9 * d_seed.max()
        np.testing.assert_allclose(result.d[core], d_seed[core], rtol=1e-10, atol=1e-12)
        assert result.constraint_stats["seed_cap_fraction"] > 0.0

        windowed = ExplicitSpectralRelaxation().solve(
            d_seed,
            d_seed=d_seed,
            H=H,
            grid=GridSpec(shape=shape, spacing=spacing),
            law=law,
            options=RelaxOptions(
                constraint_mode="windowed",
                max_iterations=4,
                tolerance=0.0,
                step=0.1,
                d_active=0.05,
                edge_taper_factor=1.0,
            ),
        )

        assert windowed.converged is False
        assert np.all(windowed.d[0] == 0.0)
        assert not np.allclose(windowed.d, result.d)

        outer_passes = ExplicitSpectralRelaxation().solve(
            d_seed,
            d_seed=d_seed,
            H=H,
            grid=GridSpec(shape=shape, spacing=spacing),
            law=law,
            options=RelaxOptions(
                max_iterations=1,
                tolerance=0.0,
                step=0.1,
                d_active=0.05,
                edge_taper_factor=1.0,
                outer_iterations=2,
                history_updater=lambda d: H,
            ),
        )
        assert outer_passes.iterations == 2
        assert len(outer_passes.residual_history) == 2

    def test_penny_crack_and_curved_band_relaxation_parity(self):
        """Penny and curved-band relaxation fields match the committed golden (rtol=1e-10)."""
        assert PARITY_GOLDEN.is_file(), (
            f"golden baseline missing: {PARITY_GOLDEN}; "
            "regenerate with _capture_explicit_relaxation_golden.py"
        )
        fields = compute_relaxation_parity_fields()
        with np.load(PARITY_GOLDEN) as golden:
            for key in (
                "penny_seed_limited",
                "penny_windowed",
                "curved_seed_limited",
                "curved_windowed",
            ):
                np.testing.assert_allclose(
                    fields[key],
                    golden[key],
                    rtol=1e-10,
                    atol=1e-12,
                    err_msg=f"parity drift in {key}",
                )

    def test_windowed_relaxation_applies_the_taper_once_at_termination(self, monkeypatch):
        monkeypatch.setattr(
            relaxation_module,
            "_make_edge_window",
            lambda shape, *, band_cells: np.full(shape, 0.5),
        )
        shape = (2, 2, 2)
        result = ExplicitSpectralRelaxation().solve(
            np.full(shape, 0.8),
            d_seed=np.ones(shape),
            H=np.ones(shape),
            grid=GridSpec(shape=shape, spacing=1.0),
            law=PFLawCallables(
                ell0=1.0,
                Gf=1.0,
                c_alpha=1.0,
                omega_prime=lambda damage: -np.ones_like(damage),
                alpha_prime=lambda damage: np.zeros_like(damage),
            ),
            options=RelaxOptions(
                constraint_mode="windowed",
                max_iterations=1,
                tolerance=0.0,
                edge_taper_factor=1.0,
            ),
        )

        assert result.converged is False
        np.testing.assert_allclose(result.d, 0.4)

    def test_spectral_invariants_are_built_once_per_solve(self, monkeypatch):
        """Outer history passes reuse one set of wave numbers and one edge taper."""
        calls = {"wave_numbers": 0, "window": 0}
        wave_number_squared = ExplicitSpectralRelaxation._wave_number_squared
        make_edge_window = relaxation_module._make_edge_window

        def count_wave_numbers(grid):
            calls["wave_numbers"] += 1
            return wave_number_squared(grid)

        def count_window(shape, *, band_cells):
            calls["window"] += 1
            return make_edge_window(shape, band_cells=band_cells)

        monkeypatch.setattr(
            ExplicitSpectralRelaxation,
            "_wave_number_squared",
            staticmethod(count_wave_numbers),
        )
        monkeypatch.setattr(relaxation_module, "_make_edge_window", count_window)
        shape = (2, 2, 2)
        ExplicitSpectralRelaxation().solve(
            np.zeros(shape),
            d_seed=np.ones(shape),
            H=np.ones(shape),
            grid=GridSpec(shape=shape, spacing=1.0),
            law=PFLawCallables(
                ell0=1.0,
                Gf=1.0,
                c_alpha=1.0,
                omega_prime=lambda damage: -np.ones_like(damage),
                alpha_prime=lambda damage: np.zeros_like(damage),
            ),
            options=RelaxOptions(
                max_iterations=1,
                tolerance=0.0,
                outer_iterations=3,
                edge_taper_factor=1.0,
            ),
        )

        assert calls == {"wave_numbers": 1, "window": 1}

    def test_constrained_solver_facade(self):
        """The explicit engine exposes the constrained-solver surface; operator and rhs are fixed."""

        def apply_A(output, state) -> None:
            output[...] = state

        explicit = ExplicitSpectralRelaxation()
        d_seed = np.full((2, 2, 2), 0.8, dtype=np.float64)
        solver = explicit.as_constrained_solver(
            d_seed=d_seed,
            H=np.zeros_like(d_seed),
            grid=GridSpec(shape=d_seed.shape, spacing=1.0),
            law=PFLawCallables(
                ell0=1.0,
                Gf=1.0,
                c_alpha=1.0,
                omega_prime=lambda damage: -2.0 * (1.0 - damage),
                alpha_prime=lambda damage: np.ones_like(damage),
            ),
            options=RelaxOptions(max_iterations=1, tolerance=float("inf"), edge_taper_factor=1.0),
        )
        coordinates = np.full_like(d_seed, 0.5)

        assert isinstance(explicit, RelaxationEngine)
        assert isinstance(solver, ConstrainedRelaxationSolver)
        with pytest.raises(NotImplementedError, match="intrinsic spectral operator"):
            solver.set_operator(apply_A)
        with pytest.raises(NotImplementedError, match="right-hand side is unsupported"):
            solver.set_rhs(np.zeros_like(d_seed))
        diagnostics = solver.solve(coordinates, np.full_like(d_seed, 0.25), ub_scalar=1.0)
        assert diagnostics["converged"]
        np.testing.assert_allclose(coordinates, 0.5)


class TestGridSpec:
    """``spacing`` keeps its scalar-or-triplet shape; ``spacing_xyz`` is always a triplet."""

    @pytest.mark.parametrize("spacing", [0.3, np.array(0.3)], ids=["float", "0d-array"])
    def test_scalar_spacing_reads_back_as_a_float_and_broadcasts(self, spacing):
        grid = GridSpec(shape=(4, 4, 4), spacing=spacing)

        assert grid.spacing == 0.3
        assert isinstance(grid.spacing, float)
        assert grid.spacing_xyz == (0.3, 0.3, 0.3)

    @pytest.mark.parametrize(
        "spacing", [(0.1, 0.2, 0.3), np.array([0.1, 0.2, 0.3])], ids=["tuple", "array"]
    )
    def test_triplet_spacing_normalizes_to_a_hashable_tuple(self, spacing):
        grid = GridSpec(shape=(4, 4, 4), spacing=spacing)

        assert grid.spacing == (0.1, 0.2, 0.3)
        assert isinstance(grid.spacing, tuple)
        assert grid.spacing_xyz == (0.1, 0.2, 0.3)
        assert isinstance(hash(grid), int)

    @pytest.mark.parametrize(
        ("spacing", "match"),
        [
            (0.0, "spacing must be > 0"),
            ((0.1, 0.2), "length-3"),
            ((0.1, -0.2, 0.3), "every axis"),
            ((0.1, float("nan"), 0.3), "finite"),
        ],
        ids=["zero", "wrong-length", "negative-axis", "nan"],
    )
    def test_invalid_spacing_is_rejected_at_construction(self, spacing, match):
        with pytest.raises(ValueError, match=match):
            GridSpec(shape=(4, 4, 4), spacing=spacing)

    def test_wave_number_squared_uniform_rescale_invariance(self):
        """``k**2 * h**2`` depends only on the grid indices, not on the absolute spacing."""
        shape = (6, 5, 7)
        reference = None
        for h in (0.1, 1.0, 3.7):
            grid = GridSpec(shape=shape, spacing=h)
            k2 = ExplicitSpectralRelaxation._wave_number_squared(grid)
            dimensionless = k2 * h * h
            if reference is None:
                reference = dimensionless
            else:
                np.testing.assert_allclose(dimensionless, reference, rtol=1e-10, atol=1e-12)
