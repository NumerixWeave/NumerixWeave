r"""Anisotropic (per-axis) phase-field regularization (``ticonstit.PFF.aniso_ell``):
a flat AT1 crack costs exactly Gc for every orientation under the adopted
functional, the naive per-axis gradient weighting does not, and the
gradient-based ``ell(x)`` closure falls back to ``ell_ref`` in virgin material.
Grid spacings are a woven-composite voxel grid (in-plane 0.0254, through-thickness 0.089)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from _helpers.energy_oracles import surface_energy_per_area

from ticonstit.PFF.aniso_ell import (
    DEFAULT_GRAD_EPS_REL,
    DEFAULT_SMOOTH_RADIUS,
    at1_half_width,
    at1_profile,
    ell_axes_are_isotropic,
    ell_field_from_gradient,
    ell_of_direction,
    ell_ratio_field,
    naive_gradient_length,
    normalize_ell_axes,
)

# --- voxel grid + AT1 constants ---------------------------------------------
DX = DY = 0.02539062
DZ = 0.08898438
ELL0 = 0.065
ELL_Z = 0.178
ELL_AXES = (ELL0, ELL0, ELL_Z)
C_ALPHA = 8.0 / 3.0  # AT1
GC = 1.7  # arbitrary positive; every assertion is a ratio to it

RATIO_Z = ELL_Z / ELL0  # 2.7384615...


# ---------------------------------------------------------------------------
# Quadrature of the 1-D AT1 profile energy, independent of the module under
# test: it evaluates the raw density, so it can catch an error in the master
# identity itself rather than re-deriving it.
# ---------------------------------------------------------------------------
def _at1_surface_energy(ell_local: float, ell_gradient: float, *, n: int = 400_001) -> float:
    """Integrate ``A*d + b*d'^2`` over the AT1 optimal profile for these lengths."""
    A = GC / (C_ALPHA * ell_local)
    b = GC * ell_gradient / C_ALPHA
    half_width = 2.0 * math.sqrt(ell_local * ell_gradient)
    s = np.linspace(-half_width, half_width, n)
    d = at1_profile(s, half_width)
    dprime = np.gradient(d, s, edge_order=2)
    return float(np.trapezoid(A * d + b * dprime**2, s))


# ---------------------------------------------------------------------------
# Orientation energy
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("axis", "normal"),
    [("x", (1.0, 0.0, 0.0)), ("y", (0.0, 1.0, 0.0)), ("z", (0.0, 0.0, 1.0))],
)
def test_orientation_energy_is_gc_on_every_axis(axis, normal):
    """A flat crack normal to x, y or z costs exactly Gc (same ell_hat(n) in both slots)."""
    ell_n = float(ell_of_direction(ELL_AXES, normal))
    expected_ell = {"x": ELL0, "y": ELL0, "z": ELL_Z}[axis]
    assert ell_n == pytest.approx(expected_ell, rel=1e-14)

    # Closed form (module under test) ...
    assert float(surface_energy_per_area(GC, ell_n, ell_n)) == pytest.approx(GC, rel=1e-14)
    # ... and by independent quadrature of the profile energy.
    assert _at1_surface_energy(ell_n, ell_n) == pytest.approx(GC, rel=2e-5)


def test_naive_weighting_inflates_through_thickness_toughness():
    """The rejected weightings inflate the through-thickness Gc by ell_z/ell0 or its root."""
    z = (0.0, 0.0, 1.0)
    x = (1.0, 0.0, 0.0)

    # variant "squared": correct band width, Gc_eff/Gc = ell_z/ell0 = 2.7385
    ell_b = float(naive_gradient_length(ELL_AXES, ELL0, z, variant="squared"))
    ratio = float(surface_energy_per_area(GC, ELL0, ell_b)) / GC
    assert ratio == pytest.approx(RATIO_Z, rel=1e-12)
    assert ratio == pytest.approx(2.7385, abs=1e-4)
    assert _at1_surface_energy(ELL0, ell_b) == pytest.approx(GC * RATIO_Z, rel=2e-5)

    # variant "linear": Gc_eff/Gc = sqrt(ell_z/ell0) = 1.6549
    ell_b_lin = float(naive_gradient_length(ELL_AXES, ELL0, z, variant="linear"))
    ratio_lin = float(surface_energy_per_area(GC, ELL0, ell_b_lin)) / GC
    assert ratio_lin == pytest.approx(math.sqrt(RATIO_Z), rel=1e-12)
    assert ratio_lin == pytest.approx(1.6549, abs=1e-4)

    # Both leave the in-plane directions untouched — which is why an
    # in-plane-only test would never catch the bug.
    for variant in ("squared", "linear"):
        ell_bx = float(naive_gradient_length(ELL_AXES, ELL0, x, variant=variant))
        assert float(surface_energy_per_area(GC, ELL0, ell_bx)) == pytest.approx(GC, rel=1e-12)


def _discrete_surface_energy(normal, cells_per_half_width: int) -> float:
    """1-D-in-3-D construction: integrated density per unit crack area."""
    ell_n = float(ell_of_direction(ELL_AXES, normal))
    half_width = float(at1_half_width(ell_n, ell_n))
    axis = int(np.argmax(normal))
    h = half_width / cells_per_half_width
    spacing = [DX, DY, DZ]
    spacing[axis] = h

    n_along = round(4.0 * half_width / h) | 1  # odd -> a cell at s = 0
    s_1d = (np.arange(n_along) - (n_along - 1) / 2.0) * h
    d = np.moveaxis(
        np.broadcast_to(at1_profile(s_1d, half_width).reshape(-1, 1, 1), (n_along, 3, 3)),
        0,
        axis,
    ).copy()

    grads = np.gradient(d, *spacing, edge_order=2)
    grad_sq = sum(g**2 for g in grads)
    density = (GC / C_ALPHA) * (d / ell_n + ell_n * grad_sq)

    cell_volume = spacing[0] * spacing[1] * spacing[2]
    cross_area = cell_volume / h
    return float(density.sum()) * cell_volume / (cross_area * 9.0)


def test_discrete_surface_energy_is_orientation_independent():
    """At matched cells per band, x- and z-normal discrete surface energies agree to round-off."""
    for cells in (12, 24):
        e_x = _discrete_surface_energy((1.0, 0.0, 0.0), cells)
        e_z = _discrete_surface_energy((0.0, 0.0, 1.0), cells)
        assert e_z == pytest.approx(e_x, rel=1e-12), f"cells={cells}"


def test_discrete_surface_energy_converges_to_gc():
    """The discrete energy approaches Gc from below at first order (the AT1 kink at s = 0)."""
    errors = []
    for cells in (12, 24, 48):
        e_s = _discrete_surface_energy((0.0, 0.0, 1.0), cells)
        errors.append(abs(e_s - GC) / GC)
    assert errors[0] > errors[1] > errors[2], errors
    # First order: the AT1 kink at s = 0 caps the rate, so the error halves
    # per refinement rather than quartering.
    assert errors[0] / errors[1] == pytest.approx(2.0, rel=0.1)
    assert errors[1] / errors[2] == pytest.approx(2.0, rel=0.1)
    assert errors[-1] < 0.02


# ---------------------------------------------------------------------------
# Profile width and the variational optimum
# ---------------------------------------------------------------------------
def test_profile_width_scales_with_the_per_axis_length():
    """Band half-width is ``2*ell_z`` through thickness and ``2*ell0`` in plane."""
    assert float(at1_half_width(ELL0, ELL0)) == pytest.approx(2.0 * ELL0, rel=1e-14)
    assert float(at1_half_width(ELL_Z, ELL_Z)) == pytest.approx(2.0 * ELL_Z, rel=1e-14)


def test_at1_profile_is_the_minimizer_of_the_adopted_functional():
    """The analytic half-width 2 sqrt(ell_a ell_b) is the energy minimizer."""
    ell = ELL_Z
    A = GC / (C_ALPHA * ell)
    b = GC * ell / C_ALPHA

    def energy(half_width: float) -> float:
        s = np.linspace(-half_width, half_width, 200_001)
        d = at1_profile(s, half_width)
        dprime = np.gradient(d, s, edge_order=2)
        return float(np.trapezoid(A * d + b * dprime**2, s))

    d_opt = float(at1_half_width(ell, ell))
    e_opt = energy(d_opt)
    assert energy(0.80 * d_opt) > e_opt
    assert energy(1.25 * d_opt) > e_opt
    # Stationarity: a 1% perturbation costs O(1e-4) relative, not O(1e-2).
    assert abs(energy(1.01 * d_opt) - e_opt) / e_opt < 1.0e-3


def test_euler_lagrange_residual_vanishes_inside_the_support():
    """``A - 2 b d'' = 0`` on the profile interior."""
    ell = ELL_Z
    A = GC / (C_ALPHA * ell)
    b = GC * ell / C_ALPHA
    half_width = float(at1_half_width(ell, ell))

    s = np.linspace(-0.7 * half_width, 0.7 * half_width, 20_001)
    d = at1_profile(s, half_width)
    dprime = np.gradient(d, s, edge_order=2)
    dpp = np.gradient(dprime, s, edge_order=2)

    interior = np.abs(s) > 0.05 * half_width  # skip the kink at s = 0
    residual = A - 2.0 * b * dpp[interior]
    assert np.max(np.abs(residual)) / A < 1.0e-6


# ---------------------------------------------------------------------------
# The closure: ell(x) from the lagged damage gradient
# ---------------------------------------------------------------------------
def test_ell_of_direction_is_even_and_ellipsoidal():
    for sign in (1.0, -1.0):
        assert float(ell_of_direction(ELL_AXES, (0.0, 0.0, sign))) == pytest.approx(ELL_Z)
    # 45 degrees in the x-z plane.
    oblique = float(ell_of_direction(ELL_AXES, (1.0, 0.0, 1.0)))
    assert oblique == pytest.approx(math.sqrt((ELL0**2 + ELL_Z**2) / 2.0), rel=1e-14)
    # Bracketed by the axis values, so the closure can never over-widen.
    assert ELL0 <= oblique <= ELL_Z
    # Unnormalized input is normalized internally.
    assert float(ell_of_direction(ELL_AXES, (0.0, 0.0, 7.5))) == pytest.approx(ELL_Z)


def test_closure_returns_ell_z_in_a_z_normal_band_and_ell_ref_outside():
    """A synthetic z-normal band: inside -> ell_z, virgin material -> ell_ref."""
    nz = 129
    z = (np.arange(nz) - (nz - 1) / 2.0) * (ELL_Z / 16.0)
    d_1d = at1_profile(z, 2.0 * ELL_Z)
    d = np.broadcast_to(d_1d.reshape(1, 1, -1), (4, 4, nz)).copy()

    gx, gy, gz = np.gradient(d, DX, DY, ELL_Z / 16.0, edge_order=2)
    ell = ell_field_from_gradient(
        (gx, gy, gz), ell_axes=ELL_AXES, ell_ref=ELL0, eps_rel=DEFAULT_GRAD_EPS_REL
    )

    band = np.abs(z) < 1.5 * ELL_Z
    assert np.allclose(ell[:, :, band], ELL_Z, rtol=1e-12)
    # Including the band centre, where grad d passes through zero: the
    # structure-tensor smoothing must carry ell_z across the null.
    centre = nz // 2
    assert ell[0, 0, centre] == pytest.approx(ELL_Z, rel=1e-12)
    outside = np.abs(z) > 2.4 * ELL_Z
    assert np.allclose(ell[:, :, outside], ELL0, rtol=1e-12)

    r = ell_ratio_field((gx, gy, gz), ell_axes=ELL_AXES, ell_ref=ELL0, eps_rel=DEFAULT_GRAD_EPS_REL)
    assert np.allclose(r[:, :, band], RATIO_Z, rtol=1e-12)
    assert np.allclose(r[:, :, outside], 1.0, rtol=1e-12)


def test_pointwise_closure_nulls_at_the_band_centre_but_smoothing_does_not():
    """grad d vanishes at the band centre: unsmoothed closure falls back to ell_ref, smoothing keeps ell_z."""
    nz = 129
    z = (np.arange(nz) - (nz - 1) / 2.0) * (ELL_Z / 16.0)
    d_1d = at1_profile(z, 2.0 * ELL_Z)
    d = np.broadcast_to(d_1d.reshape(1, 1, -1), (4, 4, nz)).copy()
    grad = np.gradient(d, DX, DY, ELL_Z / 16.0, edge_order=2)
    centre = nz // 2

    pointwise = ell_field_from_gradient(grad, ell_axes=ELL_AXES, ell_ref=ELL0, smooth_radius=0)
    assert pointwise[0, 0, centre] == pytest.approx(ELL0, rel=1e-12)

    smoothed = ell_field_from_gradient(
        grad, ell_axes=ELL_AXES, ell_ref=ELL0, smooth_radius=DEFAULT_SMOOTH_RADIUS
    )
    assert smoothed[0, 0, centre] == pytest.approx(ELL_Z, rel=1e-12)


def test_closure_falls_back_to_ell_ref_on_a_zero_gradient_field():
    """Virgin material keeps the nucleation threshold at Gc/(c_alpha*ell0)."""
    zero = np.zeros((3, 3, 3))
    ell = ell_field_from_gradient((zero, zero, zero), ell_axes=ELL_AXES, ell_ref=ELL0)
    assert np.all(ell == ELL0)
    r = ell_ratio_field((zero, zero, zero), ell_axes=ELL_AXES, ell_ref=ELL0)
    assert np.all(r == 1.0)


def test_gc_exactness_survives_a_wrong_ell_field():
    """A stale or clipped ell(x) mis-sizes the band but keeps Gc exact."""
    for wrong_ell in (0.5 * ELL0, ELL0, ELL_Z, 10.0 * ELL_Z):
        assert float(surface_energy_per_area(GC, wrong_ell, wrong_ell)) == pytest.approx(
            GC, rel=1e-14
        )
        assert _at1_surface_energy(wrong_ell, wrong_ell) == pytest.approx(GC, rel=2e-5)


# ---------------------------------------------------------------------------
# Isotropic limit routes back to the scalar path
# ---------------------------------------------------------------------------
def test_all_equal_axes_normalize_to_none_so_the_scalar_path_is_untouched():
    assert normalize_ell_axes(None, ELL0) is None
    assert normalize_ell_axes((ELL0, ELL0, ELL0), ELL0) is None
    assert ell_axes_are_isotropic((ELL0, ELL0, ELL0), ELL0) is True
    assert ell_axes_are_isotropic(ELL_AXES, ELL0) is False
    assert normalize_ell_axes(ELL_AXES, ELL0) == ELL_AXES
    # An all-equal triplet that differs from ell_ref is NOT the scalar path.
    assert normalize_ell_axes((ELL_Z, ELL_Z, ELL_Z), ELL0) == (ELL_Z, ELL_Z, ELL_Z)


def test_isotropic_axes_give_a_unit_ratio_field_everywhere():
    rng = np.random.default_rng(20260901)
    g = [rng.normal(size=(5, 6, 7)) for _ in range(3)]
    r = ell_ratio_field(g, ell_axes=(ELL0, ELL0, ELL0), ell_ref=ELL0)
    # Exact, not approximate: isotropic axes short-circuit to a constant
    # field so the isotropic limit stays bit-identical.
    assert np.all(r == 1.0)


@pytest.mark.parametrize(
    "bad",
    [(0.0, ELL0, ELL_Z), (-1.0, ELL0, ELL_Z), (ELL0, math.nan, ELL_Z), (ELL0, ELL0)],
)
def test_normalize_ell_axes_is_fail_closed(bad):
    with pytest.raises(ValueError):
        normalize_ell_axes(bad, ELL0)


def test_surface_energy_is_bounded_below_by_gc_for_any_varying_ell():
    """E_s >= Gc for any positive ell(s) (pointwise AM-GM), with equality at the optimum."""
    half_width = 2.0 * ELL0
    s = np.linspace(-half_width, half_width, 200_001)
    d = at1_profile(s, half_width)
    dprime = np.gradient(d, s, edge_order=2)

    def energy(ell_profile):
        density = (GC / C_ALPHA) * (d / ell_profile + ell_profile * dprime**2)
        return float(np.trapezoid(density, s))

    profiles = {
        "constant-optimal": np.full_like(s, ELL0),
        "constant-mismatched": np.full_like(s, ELL_Z),
        "step": np.where(np.abs(s) < 0.5 * half_width, ELL_Z, ELL0),
        "ramp": ELL0 + (ELL_Z - ELL0) * (np.abs(s) / half_width),
        "sinusoid": ELL0 + 0.5 * (ELL_Z - ELL0) * (1.0 + np.sin(12.0 * s / half_width)),
    }
    for name, ell_profile in profiles.items():
        e_s = energy(ell_profile)
        assert e_s >= GC * (1.0 - 2e-5), f"{name} fell below Gc: {e_s / GC}"

    assert energy(profiles["constant-optimal"]) == pytest.approx(GC, rel=2e-5)
    for name in ("constant-mismatched", "step", "ramp", "sinusoid"):
        assert energy(profiles[name]) > GC
