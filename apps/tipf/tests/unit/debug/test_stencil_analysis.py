"""Stencil analysis: convergence order, modified wavenumbers and isotropy of FD operators."""

from __future__ import annotations

import numpy as np
import pytest

from tipf.debug.numerical_derivative_validator import (
    validate_iso_divergence,
    validate_stencil_order,
)
from tipf.debug.stencil_fourier import (
    analyze_stencil_fourier,
    analyze_stencil_isotropy,
    fibonacci_sphere,
)
from tipf.stencils import laplacian_numpy

# Inline test stencils — pure numpy, periodic BC via np.roll.


def _compact_laplacian(f: np.ndarray, dx: float) -> np.ndarray:
    return laplacian_numpy(f, scheme="compact", dx=dx, periodic=True)


def _central5_laplacian(f: np.ndarray, dx: float) -> np.ndarray:
    """4th-order 5-point-per-axis Laplacian (O(h^4))."""
    out = np.zeros_like(f)
    for axis in (0, 1):
        out += (
            -np.roll(f, -2, axis=axis)
            + 16.0 * np.roll(f, -1, axis=axis)
            - 30.0 * f
            + 16.0 * np.roll(f, 1, axis=axis)
            - np.roll(f, 2, axis=axis)
        )
    return out / (12.0 * dx**2)


def _forward_difference_laplacian(f: np.ndarray, dx: float) -> np.ndarray:
    """Forward difference in x (O(h)), central in y — a deliberately broken stencil."""
    lap_x = (np.roll(f, -2, axis=0) - 2.0 * np.roll(f, -1, axis=0) + f) / dx**2
    lap_y = (np.roll(f, -1, axis=1) - 2.0 * f + np.roll(f, 1, axis=1)) / dx**2
    return lap_x + lap_y


def _central3_first_deriv(f: np.ndarray, dx: float) -> np.ndarray:
    """Central-difference first-derivative: ``(f[i+1] - f[i-1]) / (2 dx)``."""
    return (np.roll(f, -1, axis=0) - np.roll(f, 1, axis=0)) / (2.0 * dx)


def _laplacian_5pt(f: np.ndarray, dx: float) -> np.ndarray:
    """2-D 5-point Laplacian on a periodic grid."""
    out = (
        np.roll(f, -1, axis=0)
        + np.roll(f, 1, axis=0)
        + np.roll(f, -1, axis=1)
        + np.roll(f, 1, axis=1)
        - 4.0 * f
    )
    return out / (dx * dx)


def _laplacian_pk_9pt(f: np.ndarray, dx: float) -> np.ndarray:
    """Patra-Karttunen 9-point isotropic Laplacian (2-D, periodic BC)."""
    w_axis = 2.0 / 3.0
    w_diag = 1.0 / 6.0
    w_self = -10.0 / 3.0
    axis = (
        np.roll(f, -1, axis=0)
        + np.roll(f, 1, axis=0)
        + np.roll(f, -1, axis=1)
        + np.roll(f, 1, axis=1)
    )
    diag = (
        np.roll(np.roll(f, -1, axis=0), -1, axis=1)
        + np.roll(np.roll(f, -1, axis=0), 1, axis=1)
        + np.roll(np.roll(f, 1, axis=0), -1, axis=1)
        + np.roll(np.roll(f, 1, axis=0), 1, axis=1)
    )
    return (w_axis * axis + w_diag * diag + w_self * f) / (dx * dx)


def _laplacian_7pt_3d(f: np.ndarray, dx: float) -> np.ndarray:
    """3-D 7-point Laplacian on a periodic grid."""
    out = -6.0 * f
    for axis in range(3):
        out = out + np.roll(f, -1, axis=axis) + np.roll(f, 1, axis=axis)
    return out / (dx * dx)


def _make_synthetic_isotropic_op(dims: int):
    """Synthetic perfectly isotropic Laplacian acting on plane-wave inputs.

    Recovers ``k`` from the plane-wave's symmetric trig identity and
    returns ``-|k|² · f`` — angle-invariant by construction so
    ``anisotropy_index < 1e-10`` for non-grid wavevectors.
    """

    def op(f: np.ndarray, dx: float) -> np.ndarray:
        interior = tuple(slice(1, n - 1) for n in f.shape)
        interior_f = f[interior]
        flat_idx = int(np.argmax(np.abs(interior_f)))
        j0_interior = np.unravel_index(flat_idx, interior_f.shape)
        j0 = tuple(int(j) + 1 for j in j0_interior)
        f0 = float(f[j0])
        if f0 == 0.0:
            return np.zeros_like(f)
        k_sq = 0.0
        for d in range(f.ndim):
            j1 = list(j0)
            j1[d] += 1
            j2 = list(j0)
            j2[d] -= 1
            cos_kd_dx = (f[tuple(j1)] + f[tuple(j2)]) / (2.0 * f0)
            cos_kd_dx = float(np.clip(cos_kd_dx, -1.0, 1.0))
            kd_dx = float(np.arccos(cos_kd_dx))
            kd = kd_dx / dx
            k_sq += kd * kd
        return -k_sq * f

    _ = dims  # signature parity; dims inferred from f.shape
    return op


class TestValidateStencilOrder:
    @pytest.mark.unit
    @pytest.mark.parametrize(
        ("stencil", "order"), [(_compact_laplacian, 2), (_central5_laplacian, 4)]
    )
    def test_recovers_design_order_on_gaussian(self, stencil, order):
        report = validate_stencil_order(
            stencil,
            derivative_order=2,
            expected_accuracy_order=order,
            grid_resolutions=(32, 64, 128, 256),
        )
        assert len(report.errors) == 4
        assert all(np.isfinite(e) and e > 0 for e in report.errors)
        assert report.errors[-1] < report.errors[0]
        assert report.fitted_slope >= order - 0.1
        assert report.passed
        assert report.expected_order == order

    @pytest.mark.unit
    def test_broken_stencil_fails_with_first_order_slope(self):
        report = validate_stencil_order(
            _forward_difference_laplacian,
            derivative_order=2,
            expected_accuracy_order=2,
            grid_resolutions=(32, 64, 128, 256),
        )
        assert report.passed is False
        assert report.fitted_slope < 1.5

    @pytest.mark.unit
    def test_iso_divergence_recovers_order_two(self):
        report = validate_iso_divergence(grid_resolutions=(32, 64, 128))
        assert len(report.errors) == 3
        assert report.errors[-1] < report.errors[0]
        assert report.fitted_slope >= 2.0 - 0.1
        assert report.passed


class TestModifiedWavenumber:
    @pytest.mark.unit
    def test_central3_modified_wavenumber_matches_textbook(self):
        """``S~ = i sin(k dx) / dx``, Taylor ``c_2 = -1/6``, order rounds to 2."""
        dx = 0.1
        rep = analyze_stencil_fourier(
            _central3_first_deriv,
            derivative_order=1,
            n_k=64,
            n_grid=256,
            dx=dx,
            taylor_truncation_order=8,
            scheme_name="central3",
        )
        expected = 1j * np.sin(rep.k_values * dx) / dx
        np.testing.assert_allclose(rep.S_tilde, expected, atol=1e-12, rtol=1e-12)
        assert np.isclose(rep.taylor_coeffs[0].real, 1.0, rtol=1e-6)
        assert np.isclose(rep.taylor_coeffs[2].real, -1.0 / 6.0, rtol=1e-6)
        assert round(rep.estimated_order_of_accuracy) == 2


class TestIsotropySyntheticOp:
    """Perfectly isotropic synthetic op → anisotropy_index < 1e-10."""

    @pytest.mark.unit
    def test_synthetic_isotropic_op_anisotropy_index_below_1e_10(self):
        op = _make_synthetic_isotropic_op(dims=2)
        rep = analyze_stencil_isotropy(
            op,
            derivative_order=2,
            dims=2,
            n_k_radial=8,
            n_k_angular=24,
            n_grid=64,
            dx=1.0,
        )
        assert rep.anisotropy_index.max() < 1e-10, (
            f"max anisotropy = {rep.anisotropy_index.max():g}; "
            "synthetic isotropic op must score < 1e-10"
        )


class TestIsotropyFivePtCardinal:
    """5-pt Laplacian — cardinal-axis bias signature."""

    @pytest.mark.unit
    def test_5pt_laplacian_monotonic_cardinal_worst_axis(self):
        rep = analyze_stencil_isotropy(
            _laplacian_5pt,
            derivative_order=2,
            dims=2,
            n_k_radial=16,
            n_k_angular=48,
            n_grid=64,
            dx=1.0,
        )
        assert rep.anisotropy_index[1] < 1e-2
        diffs = np.diff(rep.anisotropy_index[1:])
        assert np.all(diffs > -1e-6), f"anisotropy_index not monotone: diffs={diffs}"
        assert rep.anisotropy_index[-1] > rep.anisotropy_index[1]

        worst = rep.worst_anisotropy_direction[-1]
        assert max(abs(worst[0]), abs(worst[1])) > 0.99
        assert min(abs(worst[0]), abs(worst[1])) < 0.15

    @pytest.mark.unit
    def test_2d_5pt_laplacian_m4_angular_harmonic(self):
        """5-pt Laplacian — m=4 cardinal flattening dominates the angular FFT."""
        rep = analyze_stencil_isotropy(
            _laplacian_5pt,
            derivative_order=2,
            dims=2,
            n_k_radial=16,
            n_k_angular=64,
            n_grid=64,
            dx=1.0,
        )
        worst_shell = int(np.argmax(rep.anisotropy_index))
        mags = np.abs(rep.S_tilde_polar[worst_shell])
        amps = np.abs(np.fft.fft(mags))
        n = len(mags)
        non_dc = amps[1 : n // 2]
        argmax_m = 1 + int(np.argmax(non_dc))
        assert argmax_m == 4, (
            f"argmax angular harmonic = m={argmax_m}; 5-pt must show m=4 cardinal bias "
            f"(spectrum head: {amps[:8].tolist()})"
        )
        runner_up = float(max(amps[m] for m in range(1, n // 2) if m != 4))
        assert amps[4] >= 10.0 * runner_up


class TestIsotropyPatraKarttunen:
    """PK 9-pt >= 10x lower peak anisotropy than 5-pt over |k| <= k_Nyq/2."""

    @pytest.mark.unit
    def test_patra_karttunen_at_least_10x_lower_than_5pt(self):
        kw = {
            "derivative_order": 2,
            "dims": 2,
            "n_k_radial": 16,
            "n_k_angular": 48,
            "n_grid": 64,
            "dx": 1.0,
        }
        rep_5pt = analyze_stencil_isotropy(_laplacian_5pt, **kw)
        rep_pk = analyze_stencil_isotropy(_laplacian_pk_9pt, **kw)
        # Restrict to the design-relevant regime |k| <= k_Nyq/2.
        k_max = float(rep_5pt.k_radial_values.max())
        cutoff = k_max / 2.0
        mask = rep_5pt.k_radial_values <= cutoff
        peak_5pt = float(rep_5pt.anisotropy_index[mask].max())
        peak_pk = float(rep_pk.anisotropy_index[mask].max())
        ratio = peak_5pt / max(peak_pk, 1e-300)
        assert ratio >= 10.0, (
            f"PK 9-pt peak {peak_pk:g} should be >=10x lower than 5-pt {peak_5pt:g}; "
            f"got ratio = {ratio:g}"
        )


class TestIsotropy3DCubic:
    """3-D 7-pt Laplacian — cubic-symmetry harmonic signature."""

    @pytest.mark.unit
    def test_3d_7pt_laplacian_cubic_symmetry(self):
        rep = analyze_stencil_isotropy(
            _laplacian_7pt_3d,
            derivative_order=2,
            dims=3,
            n_k_radial=8,
            n_k_angular=256,
            n_grid=32,
            dx=1.0,
        )
        # Sanity: worst direction aligned with axis or body diagonal.
        worst = rep.worst_anisotropy_direction[-1]
        axis_align = float(np.max(np.abs(worst)))
        body_diag = abs(worst @ np.array([1.0, 1.0, 1.0])) / np.sqrt(3.0)
        assert max(axis_align, body_diag) > 0.85, (
            f"worst direction {worst} aligns with neither axes nor body diagonals"
        )
        assert rep.anisotropy_index[1] < 1e-2
        assert rep.anisotropy_index[-1] > 1e-3

        # Harmonic signature.
        worst_shell = int(np.argmax(rep.anisotropy_index))
        mags = np.abs(rep.S_tilde_polar[worst_shell])
        u = rep.directions
        K4 = u[:, 0] ** 4 + u[:, 1] ** 4 + u[:, 2] ** 4 - 3.0 / 5.0
        Y20 = 0.5 * (3.0 * u[:, 2] ** 2 - 1.0)

        def _corr(a: np.ndarray, b: np.ndarray) -> float:
            a0 = a - a.mean()
            b0 = b - b.mean()
            denom = float(np.sqrt((a0 * a0).sum() * (b0 * b0).sum()))
            return float((a0 * b0).sum() / denom) if denom > 0.0 else 0.0

        c_K4 = abs(_corr(mags, K4))
        c_Y20 = abs(_corr(mags, Y20))
        assert c_K4 > 0.9, f"|corr(|S|, K_4)| = {c_K4:.4f} should exceed 0.9"
        assert c_K4 > 10.0 * c_Y20, (
            f"|corr(|S|, K_4)| {c_K4:.4f} should dominate |corr(|S|, Y_2,0)| {c_Y20:.4f}"
        )


class TestFibonacciLattice:
    @pytest.mark.unit
    def test_fibonacci_lattice_angular_density_uniform(self):
        """Nearest-neighbor great-circle distance has std/mean < 5%."""
        n = 1024
        pts = fibonacci_sphere(n)
        norms = np.linalg.norm(pts, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-12)
        cosines = pts @ pts.T
        np.fill_diagonal(cosines, -2.0)
        max_cos = cosines.max(axis=1)
        max_cos = np.clip(max_cos, -1.0, 1.0)
        nn_dist = np.arccos(max_cos)
        rel_std = nn_dist.std() / nn_dist.mean()
        assert rel_std < 0.05
