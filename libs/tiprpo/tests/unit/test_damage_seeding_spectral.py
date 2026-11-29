"""Damage-seeding grid helpers: FFT gradient/Laplacian, trilinear interpolation, edge taper, seed-quality metrics.

Every helper takes a scalar ``h`` or a per-axis ``(hx, hy, hz)``; a scalar and
its triplet must give bit-identical results.
"""

from __future__ import annotations

import numpy as np
import pytest

from tiprpo.pre.damage_seeding.quality import _evaluate_seed_quality
from tiprpo.pre.damage_seeding.spectral import (
    _fft_grad_and_lap,
    _make_edge_window,
    _trilinear_interpolate,
)


class TestFftGradAndLap:
    def test_spectral_operators_match_analytic_sine_laplacian(self):
        shape = (16, 12, 10)
        spacing = 0.25
        lengths = np.asarray(shape, dtype=float) * spacing
        x = np.arange(shape[0])[:, None, None] * spacing
        y = np.arange(shape[1])[None, :, None] * spacing
        z = np.arange(shape[2])[None, None, :] * spacing
        kx = 2.0 * np.pi / lengths[0]
        ky = 2.0 * np.pi / lengths[1]
        kz = 2.0 * np.pi / lengths[2]
        field = np.sin(kx * x) + 0.25 * np.cos(2.0 * ky * y) - 0.4 * np.sin(3.0 * kz * z)

        grad, lap = _fft_grad_and_lap(field, spacing)
        expected_grad = np.stack(
            (
                kx * np.cos(kx * x) + np.zeros_like(field),
                -0.5 * ky * np.sin(2.0 * ky * y) + np.zeros_like(field),
                -1.2 * kz * np.cos(3.0 * kz * z) + np.zeros_like(field),
            ),
            axis=-1,
        )
        expected_lap = (
            -(kx**2) * np.sin(kx * x)
            - ky**2 * np.cos(2.0 * ky * y)
            + 3.6 * kz**2 * np.sin(3.0 * kz * z)
        )

        np.testing.assert_allclose(grad, expected_grad, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(lap, expected_lap, rtol=1e-12, atol=1e-12)

    def test_spectral_operators_cubic_regression_scalar_vs_triplet_bit_identical(self):
        rng = np.random.default_rng(1234)
        shape = (10, 8, 6)
        field = rng.standard_normal(shape)
        h = 0.37

        grad_scalar, lap_scalar = _fft_grad_and_lap(field, h)
        grad_triplet, lap_triplet = _fft_grad_and_lap(field, (h, h, h))

        np.testing.assert_array_equal(grad_scalar, grad_triplet)
        np.testing.assert_array_equal(lap_scalar, lap_triplet)

    def test_spectral_operators_match_analytic_plane_wave_on_anisotropic_grid(self):
        """On a 1:1:3.5 grid each axis's wavevector must use its own spacing.

        see lesson L229
        """
        shape = (14, 10, 8)
        hx, hy, hz = 0.0254, 0.0254, 0.0890
        Lx, Ly, Lz = shape[0] * hx, shape[1] * hy, shape[2] * hz
        x = np.arange(shape[0])[:, None, None] * hx
        y = np.arange(shape[1])[None, :, None] * hy
        z = np.arange(shape[2])[None, None, :] * hz
        kx = 2.0 * np.pi * 2 / Lx
        ky = 2.0 * np.pi * 3 / Ly
        kz = 2.0 * np.pi * 1 / Lz
        field = np.sin(kx * x) + 0.5 * np.cos(ky * y) - 0.3 * np.sin(kz * z)

        grad, lap = _fft_grad_and_lap(field, (hx, hy, hz))

        expected_grad = np.stack(
            (
                kx * np.cos(kx * x) + np.zeros_like(field),
                -0.5 * ky * np.sin(ky * y) + np.zeros_like(field),
                -0.3 * kz * np.cos(kz * z) + np.zeros_like(field),
            ),
            axis=-1,
        )
        expected_lap = (
            -(kx**2) * np.sin(kx * x) - 0.5 * ky**2 * np.cos(ky * y) + 0.3 * kz**2 * np.sin(kz * z)
        )

        np.testing.assert_allclose(grad, expected_grad, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(lap, expected_lap, rtol=1e-11, atol=1e-11)

    def test_spectral_operators_axis_swap_equivariance(self):
        """Permuting axes and spacing together permutes the gradient and Laplacian."""
        rng = np.random.default_rng(99)
        shape = (8, 6, 10)
        field = rng.standard_normal(shape)
        hx, hy, hz = 0.3, 0.55, 0.11

        grad, lap = _fft_grad_and_lap(field, (hx, hy, hz))

        # Swap the x- and z-axes (grid axes 0 and 2).
        swap_axes = (2, 1, 0)
        field_swapped = np.transpose(field, swap_axes)
        grad_swapped, lap_swapped = _fft_grad_and_lap(field_swapped, (hz, hy, hx))

        np.testing.assert_allclose(
            lap_swapped, np.transpose(lap, swap_axes), rtol=1e-10, atol=1e-12
        )
        # The gradient's vector component axis (last axis) must permute the
        # same way as the spatial axes: new-x (old z) component of
        # grad_swapped equals the permuted old-z component of grad, etc.
        for new_component, old_component in enumerate(swap_axes):
            np.testing.assert_allclose(
                grad_swapped[..., new_component],
                np.transpose(grad[..., old_component], swap_axes),
                rtol=1e-10,
                atol=1e-12,
            )


class TestTrilinearInterpolate:
    def test_recovers_a_linear_field_exactly_on_an_anisotropic_grid(self):
        """A per-axis spacing mix-up would show as an O(1) error at generic points."""
        shape = (5, 6, 7)
        hx, hy, hz = 0.4, 0.9, 0.15
        origin = np.array([1.0, -2.0, 0.5])
        X, Y, Z = np.meshgrid(
            origin[0] + np.arange(shape[0]) * hx,
            origin[1] + np.arange(shape[1]) * hy,
            origin[2] + np.arange(shape[2]) * hz,
            indexing="ij",
        )
        a, b, c, d0 = 2.0, -1.5, 0.7, 3.0
        rng = np.random.default_rng(3)
        points = np.column_stack(
            [
                origin[0] + rng.uniform(0, (shape[0] - 1) * hx, 25),
                origin[1] + rng.uniform(0, (shape[1] - 1) * hy, 25),
                origin[2] + rng.uniform(0, (shape[2] - 1) * hz, 25),
            ]
        )

        interpolated = _trilinear_interpolate(
            grid_values=a * X + b * Y + c * Z + d0, origin=origin, h=(hx, hy, hz), points=points
        )

        np.testing.assert_allclose(
            interpolated, points @ np.array([a, b, c]) + d0, rtol=1e-10, atol=1e-10
        )

    def test_scalar_and_triplet_spacing_are_bit_identical(self):
        rng = np.random.default_rng(11)
        grid_values = rng.standard_normal((6, 5, 4))
        points = rng.uniform(0, 1.0, size=(10, 3))
        kwargs = {"grid_values": grid_values, "origin": np.zeros(3), "points": points}

        np.testing.assert_array_equal(
            _trilinear_interpolate(h=0.2, **kwargs),
            _trilinear_interpolate(h=(0.2, 0.2, 0.2), **kwargs),
        )


def _ramp(band: int) -> np.ndarray:
    return 0.5 * (1 - np.cos(np.linspace(0, np.pi, band)))


class TestMakeEdgeWindow:
    def test_scalar_and_triplet_band_are_bit_identical(self):
        np.testing.assert_array_equal(
            _make_edge_window((14, 12, 10), band_cells=3),
            _make_edge_window((14, 12, 10), band_cells=(3, 3, 3)),
        )

    def test_each_axis_tapers_over_its_own_band(self):
        window = _make_edge_window((30, 30, 30), band_cells=(3, 3, 12))
        mid = 15
        assert window[10, mid, mid] == pytest.approx(1.0, abs=1e-12)
        assert window[mid, 10, mid] == pytest.approx(1.0, abs=1e-12)
        assert window[mid, mid, 10] < 0.999

    def test_band_within_half_axis_is_a_plain_cosine_ramp(self):
        n, band = 10, 3
        taper = np.ones(n)
        taper[:band] = _ramp(band)
        taper[-band:] = _ramp(band)[::-1]

        window = _make_edge_window((n, n, n), band_cells=band)

        np.testing.assert_array_equal(
            window, taper[:, None, None] * taper[None, :, None] * taper[None, None, :]
        )

    @pytest.mark.parametrize("band", [8, 15], ids=["overlap", "longer-than-axis"])
    def test_oversized_band_is_clamped_to_half_the_axis(self, band):
        """Unclamped ramps would overlap (or fail to broadcast); clamped, they meet at mid-axis."""
        n = 10
        window = _make_edge_window((n, n, n), band_cells=band)
        profile = window[:, 5, 5]

        assert np.all(np.isfinite(window))
        assert np.all((window >= 0.0) & (window <= 1.0))
        expected = np.concatenate([_ramp(n // 2), _ramp(n // 2)[::-1]])
        np.testing.assert_allclose(profile, expected, rtol=1e-14, atol=1e-14)
        assert profile[0] == profile[-1] == 0.0


class TestSeedQuality:
    def test_metrics_on_synthetic_fields(self):
        d_grid = np.array([[[0.0, 0.8], [0.2, 0.9]], [[0.0, 0.0], [0.0, 0.0]]])
        H_raw = np.array([[[0.0, -2.0], [0.0, -1.0]], [[0.0, 0.0], [0.0, 0.0]]])
        H_clamped = np.maximum(H_raw, 0.0)
        raw_residual = np.array([[[3.0, 5.0], [0.0, 7.0]], [[0.0, 0.0], [0.0, 0.0]]])
        clamped_residual = np.array([[[1.0, 2.0], [0.0, 4.0]], [[0.0, 0.0], [0.0, 0.0]]])

        quality = _evaluate_seed_quality(
            d_grid=d_grid,
            H_raw_grid=H_raw,
            H_grid=H_clamped,
            res_raw_grid=raw_residual,
            res_clamped_grid=clamped_residual,
            d_active=0.5,
            residual_tol=1.0,
            H_floor=0.0,
        )

        assert quality["ok"] is False
        assert quality["frac_need_clamp"] == 0.25
        assert quality["p99_raw"] == np.quantile(np.array([5.0, 7.0]), 0.99)
        assert quality["p99_cl"] == np.quantile(np.array([2.0, 4.0]), 0.99)
        assert quality["inf_cl"] == 4.0

    def test_points_outside_the_grid_take_the_boundary_value(self):
        """No extrapolation: a demo-15 ring node beyond a too-small seed grid read d = 11.7."""
        shape = (4, 4, 4)
        h = 0.5
        origin = np.zeros(3)
        X, _, _ = np.meshgrid(*(np.arange(n) * h for n in shape), indexing="ij")
        grid = X.copy()  # 0 at x = 0, 1.5 at the far face
        points = np.array([[-2.0, 0.7, 0.7], [5.0, 0.7, 0.7], [0.75, 0.7, 0.7]])

        values = _trilinear_interpolate(grid_values=grid, origin=origin, h=h, points=points)

        np.testing.assert_allclose(values, [0.0, 1.5, 0.75], rtol=0.0, atol=1e-15)
        assert values.min() >= grid.min() and values.max() <= grid.max()
