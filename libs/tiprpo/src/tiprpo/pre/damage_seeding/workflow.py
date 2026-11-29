"""Public PF-CZM seeding workflow, kept separate from the seeder facade."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal, Protocol

import numpy as np

from .quality import PFCZMSeedingResult
from .relaxation import ExplicitSpectralRelaxation, GridSpec, PFLawCallables, RelaxOptions
from .spectral import _coerce_spacing

Array = np.ndarray
Spacing = float | tuple[float, float, float]


class PFCZMVisualizationDelegate:
    """Keep the seeder's optional diagnostic methods lazy and compatible."""

    def visualize_damage_pre_post(
        self,
        *,
        d_pre: np.ndarray,
        d_post: np.ndarray,
        origin: np.ndarray,
        h: Spacing,
        ds: int = 2,
        iso_min: float = 0.2,
        iso_max: float = 0.98,
        surface_count: int = 3,
        opacity: float = 0.15,
        show_slices: bool = False,
        slice_axis: str = "z",
        slice_index: int | None = None,
        title: str = "Damage field: pre vs post relaxation",
    ) -> Any:
        """Delegate optional Plotly diagnostics to :mod:`.viz` lazily."""
        from .viz import visualize_damage_pre_post

        return visualize_damage_pre_post(
            d_pre=d_pre,
            d_post=d_post,
            origin=origin,
            h=h,
            ds=ds,
            iso_min=iso_min,
            iso_max=iso_max,
            surface_count=surface_count,
            opacity=opacity,
            show_slices=show_slices,
            slice_axis=slice_axis,
            slice_index=slice_index,
            title=title,
        )

    def plot_damage_slices_pre_post(
        self,
        *,
        d_pre: np.ndarray,
        d_post: np.ndarray,
        origin: np.ndarray,
        h: Spacing,
        axis: str = "z",
        index: int | None = None,
        ds: int = 1,
        show_diff: bool = True,
        show_contours: bool = False,
        contour_count: int = 12,
        zmin: float = 0.0,
        zmax: float = 1.0,
        diff_range: float | None = None,
        title: str = "Damage slices: pre vs post",
    ) -> Any:
        """Delegate optional Plotly slice diagnostics to :mod:`.viz` lazily."""
        from .viz import plot_damage_slices_pre_post

        return plot_damage_slices_pre_post(
            d_pre=d_pre,
            d_post=d_post,
            origin=origin,
            h=h,
            axis=axis,
            index=index,
            ds=ds,
            show_diff=show_diff,
            show_contours=show_contours,
            contour_count=contour_count,
            zmin=zmin,
            zmax=zmax,
            diff_range=diff_range,
            title=title,
        )


class PFCZMWorkflowSeeder(Protocol):
    """Seeder surface :func:`run_seed_workflow` calls (keeps subclass overrides live)."""

    ell0: float
    Gf: float
    c_alpha: float
    omega_prime: Callable[[Array], Array]
    alpha_prime: Callable[[Array], Array]
    d_clip_eps: float
    Y0: float
    relax_d: bool
    default_spacing: Spacing
    enforce_Y0: bool

    def _make_grid(
        self, *, xyz: Array, grid_size: tuple[int, int, int], h: Spacing
    ) -> tuple[Array, Array]: ...

    def gen_dspread(
        self,
        *,
        grid: Array,
        d0: float,
        xyz: Array,
        method: Literal["callable", "taylor"],
        d_func: Callable[[Array], Array] | None,
        grad_func: Callable[[Array], Array] | None,
    ) -> Array: ...

    def _check_edges(
        self, d_grid: Array, grid_size: tuple[int, int, int], h: Spacing
    ) -> tuple[bool, str]: ...

    def _fft_grad_and_lap(self, d_grid: Array, h: Spacing) -> tuple[Array, Array]: ...

    def _compute_history(
        self, *, d_grid: Array, lap_grid: Array, use_laplacian_history: bool
    ) -> tuple[Array, Array]: ...

    def _trilinear_interpolate(
        self, *, grid_values: Array, origin: Array, h: Spacing, points: Array
    ) -> Array: ...

    def _residual_grid(self, *, d_grid: Array, lap_grid: Array, H_grid: Array) -> Array: ...

    def _evaluate_seed_quality(
        self,
        *,
        d_grid: Array,
        H_raw_grid: Array,
        H_grid: Array,
        res_raw_grid: Array,
        res_clamped_grid: Array,
        d_active: float,
        residual_tol: float,
    ) -> dict[str, bool | float | str]: ...

    def plot_damage_slices_pre_post(self, **kwargs: Any) -> Any: ...


def run_seed_workflow(
    seeder: PFCZMWorkflowSeeder,
    *,
    d0: float,
    xyz: Array,
    d: Any | None,
    Npoints: Array,
    grid_size: tuple[int, int, int] = (64, 64, 64),
    method: Literal["callable", "taylor"] = "callable",
    d_func: Callable[[Array], Array] | None = None,
    grad_func: Callable[[Array], Array] | None = None,
    spacing: Spacing | None = None,
    residual_tol: float = 1e-6,
    use_laplacian_history: bool = True,
    relax_outer: int = 10,
    relax_inner: int = 40,
    d_active: float = 1e-3,
    relax_step: float = 0.125,
    relax_tol: float | None = None,
    enforce_Y0_during_seed: bool = False,
    edge_taper_factor: float = 3.0,
    plot_relaxation: bool = False,
) -> PFCZMSeedingResult:
    """Run the public PF-CZM seeding sequence through ``seeder`` (``d`` is ignored).

    see lesson L054 (Plotly diagnostics stay opt-in)
    see lesson L229 (``spacing`` may be ``(hx, hy, hz)``)
    """
    del d
    xyz = np.asarray(xyz, dtype=float).reshape(3)
    Npoints = np.asarray(Npoints, dtype=float)
    if relax_tol is None:
        relax_tol = residual_tol
    if Npoints.ndim != 2 or Npoints.shape[1] != 3:
        raise ValueError("Npoints must be an (N,3) array.")
    if not np.isfinite(d0):
        raise ValueError("d0 must be finite.")

    if spacing is None:
        spacing = seeder.default_spacing
    spacing = _coerce_spacing(spacing)

    grid, origin = seeder._make_grid(xyz=xyz, grid_size=grid_size, h=spacing)
    d_grid = seeder.gen_dspread(
        grid=grid,
        d0=d0,
        xyz=xyz,
        method=method,
        d_func=d_func,
        grad_func=grad_func,
    )

    edge_ok, edge_msg = seeder._check_edges(d_grid, grid_size, spacing)
    grad_grid, lap_grid = seeder._fft_grad_and_lap(d_grid, h=spacing)
    H_grid_raw, H_grid = seeder._compute_history(
        d_grid=d_grid,
        lap_grid=lap_grid,
        use_laplacian_history=use_laplacian_history,
    )

    if seeder.relax_d and edge_ok:
        d_pre = d_grid.copy()

        def refresh_history(d_current: Array) -> Array:
            _, lap = seeder._fft_grad_and_lap(d_current, h=spacing)
            H_raw, H_current = seeder._compute_history(
                d_grid=d_current,
                lap_grid=lap,
                use_laplacian_history=use_laplacian_history,
            )
            if not enforce_Y0_during_seed:
                H_current = np.maximum(H_raw, 0.0)
            else:
                H_current = np.maximum(np.maximum(H_raw, 0.0), seeder.Y0)
            return np.where(d_pre >= d_active, H_current, 0.0)

        relaxed = ExplicitSpectralRelaxation().solve(
            d_pre,
            d_seed=d_pre,
            H=H_grid,
            grid=GridSpec(shape=d_pre.shape, spacing=spacing),
            law=PFLawCallables(
                ell0=seeder.ell0,
                Gf=seeder.Gf,
                c_alpha=seeder.c_alpha,
                omega_prime=seeder.omega_prime,
                alpha_prime=seeder.alpha_prime,
                d_clip_eps=seeder.d_clip_eps,
                history_floor=seeder.Y0,
            ),
            options=RelaxOptions(
                constraint_mode="seed_limited",
                max_iterations=int(relax_inner),
                tolerance=float(relax_tol),
                step=float(relax_step),
                d_active=float(d_active),
                edge_taper_factor=float(edge_taper_factor),
                keep_core=True,
                core_threshold=0.9,
                outer_iterations=int(relax_outer),
                history_updater=refresh_history,
                apply_window_after_outer=True,
            ),
        )
        d_grid = relaxed.d
        grad_grid, lap_grid = seeder._fft_grad_and_lap(d_grid, h=spacing)
        if plot_relaxation:
            seeder.plot_damage_slices_pre_post(
                d_pre=d_pre,
                d_post=d_grid,
                origin=origin,
                h=spacing,
                axis="x",
                index=None,
                ds=2,
                show_diff=True,
                show_contours=True,
                contour_count=15,
                title=(
                    "Damage slice pre/post "
                    f"(iters={relaxed.iterations}, res={relaxed.residual_history[-1]:.2e})"
                ),
            )

    H_grid_raw, H_grid = seeder._compute_history(
        d_grid=d_grid,
        lap_grid=lap_grid,
        use_laplacian_history=use_laplacian_history,
    )
    H_seed_floor_grid = np.maximum(H_grid_raw, 0.0)
    H_seed_floor_grid = np.where(d_grid >= d_active, H_seed_floor_grid, 0.0)
    if enforce_Y0_during_seed:
        H_seed_floor_grid = np.maximum(H_seed_floor_grid, seeder.Y0)
    H_seed_floor_pts = seeder._trilinear_interpolate(
        grid_values=H_seed_floor_grid,
        origin=origin,
        h=spacing,
        points=Npoints,
    )
    res_grid_raw = seeder._residual_grid(d_grid=d_grid, lap_grid=lap_grid, H_grid=H_grid_raw)
    res_grid_clamped = seeder._residual_grid(d_grid=d_grid, lap_grid=lap_grid, H_grid=H_grid)
    quality = seeder._evaluate_seed_quality(
        d_grid=d_grid,
        H_raw_grid=H_grid_raw,
        H_grid=H_grid,
        res_raw_grid=res_grid_raw,
        res_clamped_grid=res_grid_clamped,
        d_active=d_active,
        residual_tol=residual_tol,
    )

    res_inf_grid_raw = float(np.max(np.abs(res_grid_raw)))
    res_inf_grid_clamped = float(np.max(np.abs(res_grid_clamped)))
    d_pts = seeder._trilinear_interpolate(
        grid_values=d_grid, origin=origin, h=spacing, points=Npoints
    )
    lap_pts = seeder._trilinear_interpolate(
        grid_values=lap_grid,
        origin=origin,
        h=spacing,
        points=Npoints,
    )
    grad_pts = np.zeros((Npoints.shape[0], 3), dtype=float)
    for i in range(3):
        grad_pts[:, i] = seeder._trilinear_interpolate(
            grid_values=grad_grid[..., i],
            origin=origin,
            h=spacing,
            points=Npoints,
        )
    H_pts_raw = seeder._trilinear_interpolate(
        grid_values=H_grid_raw,
        origin=origin,
        h=spacing,
        points=Npoints,
    )
    H_pts = seeder._trilinear_interpolate(
        grid_values=H_grid,
        origin=origin,
        h=spacing,
        points=Npoints,
    )
    res_pts_raw = seeder._trilinear_interpolate(
        grid_values=res_grid_raw,
        origin=origin,
        h=spacing,
        points=Npoints,
    )
    res_inf_pts_raw = float(np.max(np.abs(res_pts_raw)))
    res_pts_clamped = seeder._trilinear_interpolate(
        grid_values=res_grid_clamped,
        origin=origin,
        h=spacing,
        points=Npoints,
    )
    res_inf_pts_clamped = float(np.max(np.abs(res_pts_clamped)))

    frac_H_neg_raw_grid = float(np.mean(H_grid_raw < 0.0))
    frac_H_at_floor_grid = float(
        np.mean(H_grid <= (seeder.Y0 if seeder.enforce_Y0 else 0.0) + 1e-15)
    )
    frac_H_neg_raw_pts = float(np.mean(H_pts_raw < 0.0))
    frac_H_at_floor_pts = float(np.mean(H_pts <= (seeder.Y0 if seeder.enforce_Y0 else 0.0) + 1e-15))

    edge_ok, edge_msg = seeder._check_edges(d_grid, grid_size, spacing)
    ok = edge_ok and bool(quality["ok"])
    if ok:
        msg = "Seeding OK: edge condition satisfied. " + str(quality["message"])
    else:
        parts = []
        if not edge_ok:
            parts.append(edge_msg)
        parts.append(str(quality["message"]))
        parts.append(
            "Tip: clamped inf-residual can be dominated by a tiny active-set rim region. "
            "Use p99 metrics + frac_need_clamp for acceptance, and use H_seed_floor in FEM to prevent healing."
        )
        msg = " | ".join(parts)

    return PFCZMSeedingResult(
        d_points=d_pts,
        H_points=H_pts,
        H_seed_floor_points=H_seed_floor_pts,
        grad_d_points=grad_pts,
        lap_d_points=lap_pts,
        residual_inf_grid=res_inf_grid_clamped,
        residual_inf_points=res_inf_pts_clamped,
        residual_inf_grid_raw=res_inf_grid_raw,
        residual_inf_points_raw=res_inf_pts_raw,
        residual_inf_grid_clamped=res_inf_grid_clamped,
        residual_inf_points_clamped=res_inf_pts_clamped,
        frac_H_negative_raw_grid=frac_H_neg_raw_grid,
        frac_H_negative_raw_points=frac_H_neg_raw_pts,
        frac_H_at_floor_grid=frac_H_at_floor_grid,
        frac_H_at_floor_points=frac_H_at_floor_pts,
        seed_frac_need_clamp=float(quality["frac_need_clamp"]),
        seed_p99_residual_raw=float(quality["p99_raw"]),
        seed_p99_residual_clamped=float(quality["p99_cl"]),
        seed_inf_residual_clamped_support=float(quality["inf_cl"]),
        ok=ok,
        message=msg,
    )
