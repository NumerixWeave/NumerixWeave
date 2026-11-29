"""Pure residual and seed-quality helpers for PF-CZM damage seeding."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

Array = np.ndarray


@dataclass
class PFCZMSeedingResult:
    d_points: Array
    H_points: Array
    grad_d_points: Array
    lap_d_points: Array
    residual_inf_grid: float
    residual_inf_points: float
    residual_inf_grid_raw: float
    residual_inf_points_raw: float
    residual_inf_grid_clamped: float
    residual_inf_points_clamped: float
    frac_H_negative_raw_grid: float
    frac_H_negative_raw_points: float
    frac_H_at_floor_grid: float
    frac_H_at_floor_points: float
    H_seed_floor_points: Array
    seed_frac_need_clamp: float
    seed_p99_residual_raw: float
    seed_p99_residual_clamped: float
    seed_inf_residual_clamped_support: float
    ok: bool
    message: str


def _validate_ell(ell0: float | Array, reference: Array) -> float | Array:
    """Return ``ell0``; an array must match ``reference.shape`` exactly (no broadcasting)."""
    if np.isscalar(ell0) or (isinstance(ell0, np.ndarray) and ell0.ndim == 0):
        return float(ell0)
    ell = np.asarray(ell0, dtype=float)
    if ell.shape != reference.shape:
        raise ValueError(
            f"per-voxel ell must match the damage grid shape {reference.shape}; "
            f"got {ell.shape} (broadcasting is refused on purpose)"
        )
    if not np.all(np.isfinite(ell)) or float(ell.min()) <= 0.0:
        raise ValueError("per-voxel ell must be finite and strictly positive")
    return ell


def _residual_grid(
    *,
    d_grid: Array,
    lap_grid: Array,
    H_grid: Array,
    ell0: float | Array,
    Gf: float,
    c_alpha: float,
    omega_prime: Callable[[Array], Array],
    alpha_prime: Callable[[Array], Array],
    grad_ell_dot_grad_d: Array | None = None,
) -> Array:
    """Evaluate the PF-CZM residual on a local grid (scalar or per-voxel ``ell0``).

    ``ell0`` enters both the gradient and the local term: a flat crack's surface
    energy is ``Gc*sqrt(ell_gradient/ell_local)``, so using it in both keeps the
    effective ``Gc`` orientation independent.
    """
    d = np.asarray(d_grid, dtype=float)
    ell = _validate_ell(ell0, d)
    op = np.asarray(omega_prime(d), dtype=float)
    ap = np.asarray(alpha_prime(d), dtype=float)
    # div(ell grad d) = ell*lap(d) + grad(ell).grad(d); caller supplies the cross term.
    # see lesson L231 (dropping it misjudges the band rim)
    # Grouping kept so the scalar path is bit-identical (float * is not associative).
    res = (2.0 * ell / c_alpha) * Gf * lap_grid - op * H_grid - (Gf / (c_alpha * ell)) * ap
    if grad_ell_dot_grad_d is not None:
        res = res + (2.0 / c_alpha) * Gf * np.asarray(grad_ell_dot_grad_d, dtype=float)
    return res


def _residual_points(
    *,
    d_points: Array,
    lap_points: Array,
    H_points: Array,
    ell0: float | Array,
    Gf: float,
    c_alpha: float,
    omega_prime: Callable[[Array], Array],
    alpha_prime: Callable[[Array], Array],
    grad_ell_dot_grad_d: Array | None = None,
) -> Array:
    """Evaluate the PF-CZM residual at query points sampled from the grid's fields."""
    return _residual_grid(
        d_grid=d_points,
        lap_grid=lap_points,
        H_grid=H_points,
        ell0=ell0,
        Gf=Gf,
        c_alpha=c_alpha,
        omega_prime=omega_prime,
        alpha_prime=alpha_prime,
        grad_ell_dot_grad_d=grad_ell_dot_grad_d,
    )


def _evaluate_seed_quality(
    *,
    d_grid: Array,
    H_raw_grid: Array,
    H_grid: Array,
    res_raw_grid: Array,
    res_clamped_grid: Array,
    d_active: float,
    residual_tol: float,
    H_floor: float,
) -> dict[str, bool | float | str]:
    """Summarize residual quality inside the seeded support."""
    epsH = 1e-12
    mask_seed = d_grid >= d_active
    if not np.any(mask_seed):
        return {
            "ok": False,
            "message": "Seed support empty: no cells with d >= d_active. Lower d_active or check d generation.",
            "frac_need_clamp": 0.0,
            "p99_raw": np.inf,
            "p99_cl": np.inf,
            "inf_cl": np.inf,
        }

    mask_need_clamp = (H_raw_grid < H_floor - epsH) & mask_seed
    frac_need_clamp = float(np.mean(mask_need_clamp))
    r_raw = np.abs(res_raw_grid)[mask_seed]
    r_clamped = np.abs(res_clamped_grid)[mask_seed]
    p99_raw = float(np.quantile(r_raw, 0.99))
    p99_clamped = float(np.quantile(r_clamped, 0.99))
    inf_clamped = float(np.max(r_clamped))
    ok = (
        p99_raw <= 10.0 * residual_tol
        and p99_clamped <= 10.0 * residual_tol
        and frac_need_clamp <= 1e-3
    )
    return {
        "ok": ok,
        "message": (
            f"Seed stats on support(d>=d_active): p99(raw)={p99_raw:.3e}, "
            f"p99(clamped)={p99_clamped:.3e}, inf(clamped)={inf_clamped:.3e}, "
            f"frac_need_clamp={frac_need_clamp:.3e}."
        ),
        "frac_need_clamp": frac_need_clamp,
        "p99_raw": p99_raw,
        "p99_cl": p99_clamped,
        "inf_cl": inf_clamped,
    }
