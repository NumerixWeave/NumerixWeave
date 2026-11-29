from __future__ import annotations

import warnings
from collections.abc import Callable
from math import pi
from typing import Any, Literal

import numpy as np

from .contracts import PFCanonicalParams, PFLawCallables, czm_params
from .quality import PFCZMSeedingResult as _PFCZMSeedingResult
from .quality import _evaluate_seed_quality as _evaluate_seed_quality_impl
from .quality import _residual_grid as _residual_grid_impl
from .quality import _residual_points as _residual_points_impl
from .quality import _validate_ell
from .relaxation import (
    ExplicitSpectralRelaxation,
    GridSpec,
    RelaxOptions,
)
from .relaxation import (
    PFLawCallables as RelaxationLaw,
)
from .spectral import _coerce_spacing as _coerce_spacing_impl
from .spectral import _fft_grad_and_lap as _fft_grad_and_lap_impl
from .spectral import _make_edge_window as _make_edge_window_impl
from .spectral import _make_xyz_mesh as _make_xyz_mesh_impl
from .spectral import _normalize_spacing as _normalize_spacing_impl
from .spectral import _trilinear_interpolate as _trilinear_interpolate_impl
from .workflow import PFCZMVisualizationDelegate, run_seed_workflow

Array = np.ndarray
Spacing = float | tuple[float, float, float]

__all__ = ["PFCZMSeederFFT"]
__all__.append("PFCZMSeedingResult")  # see lesson L055


def __getattr__(name: str) -> Any:
    """Resolve the relocated result type for one minor-version compatibility window."""
    if name == "PFCZMSeedingResult":
        warnings.warn(
            "tiprpo.pre.damage_seeding.pf_czm.PFCZMSeedingResult is deprecated; import "
            "tiprpo.pre.damage_seeding.quality.PFCZMSeedingResult instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return _PFCZMSeedingResult
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _make_xyz_mesh(origin, h, shape, ds):
    """Compatibility delegate for the former module-private helper."""
    return _make_xyz_mesh_impl(origin=origin, h=h, shape=shape, ds=ds)


class PFCZMSeederFFT(PFCZMVisualizationDelegate):
    """Local-grid PF-CZM damage seeder: FFT derivatives + Wu-style history initialization.

    Residual of ``div(q) + Q(d) = 0``:
    ``(2*ell/c_alpha)*Gf*lap(d) - omega'(d)*H - (Gf/(c_alpha*ell))*alpha'(d)``.
    """

    def __init__(
        self,
        *,
        ell0: float,
        Gf: float,
        ft: float,
        E0: float,
        c_alpha: float = pi,
        law: PFCanonicalParams | PFLawCallables | None = None,
        omega_prime: Callable[[Array], Array] | None = None,
        alpha_prime: Callable[[Array], Array] | None = None,
        d_clip_eps: float = 1e-6,
        relax_d: bool = False,
        edge_band_factor: float = 5.0,
        edge_tol: float = 1e-6,
        enforce_Y0: bool = True,
        H_cap: float | None = None,
        default_spacing: Spacing | None = None,
    ):
        if ell0 <= 0:
            raise ValueError("ell0 must be > 0.")
        if Gf <= 0:
            raise ValueError("Gf must be > 0.")
        if E0 <= 0:
            raise ValueError("E0 must be > 0.")
        if c_alpha <= 0:
            raise ValueError("c_alpha must be > 0.")

        self.ell0 = float(ell0)
        self.Gf = float(Gf)
        self.ft = float(ft)
        self.E0 = float(E0)
        if law is None:
            law = czm_params(
                Gf=self.Gf,
                ell0=self.ell0,
                ft=self.ft,
                E0=self.E0,
                c_alpha=float(c_alpha),
            )
        elif isinstance(law, PFCanonicalParams):  # see lesson L056
            expected = czm_params(
                Gf=self.Gf,
                ell0=self.ell0,
                ft=self.ft,
                E0=self.E0,
                c_alpha=float(c_alpha),
            )
            fields = ("Gc", "ell", "xi", "m", "a1", "a2", "a3", "c_alpha")
            if type(self) is PFCZMSeederFFT and any(
                not np.isclose(getattr(law, field), getattr(expected, field), rtol=1e-12, atol=0.0)
                for field in fields
            ):
                raise ValueError(
                    "PFCanonicalParams law must match the constructor's Gf, ell0, ft, E0, and c_alpha."
                )
            self.ell0 = law.ell0
            self.Gf = law.Gf
        elif not isinstance(law, PFLawCallables):
            raise TypeError(
                "law must be PFCanonicalParams or provide c_alpha, dalpha(), and domega()."
            )

        self.law = law
        self.c_alpha = float(law.c_alpha)
        if self.c_alpha <= 0:
            raise ValueError("law.c_alpha must be > 0 for damage seeding.")
        self.relax_d = bool(relax_d)

        if omega_prime is not None or alpha_prime is not None:
            warnings.warn(
                "omega_prime= and alpha_prime= are deprecated; pass law=PFCanonicalParams "
                "or a PFLawCallables implementation instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            self.omega_prime = omega_prime or law.domega
            self.alpha_prime = alpha_prime or law.dalpha
        else:
            self.omega_prime = law.domega
            self.alpha_prime = law.dalpha

        self.d_clip_eps = float(d_clip_eps)
        self.edge_band_factor = float(edge_band_factor)
        self.edge_tol = float(edge_tol)
        self.H_cap = None if H_cap is None else float(H_cap)

        # Scalar or (hx, hy, hz); see lesson L229 (per-axis spacing)
        if default_spacing is None:
            default_spacing = self.ell0 / 3.0
        self.default_spacing = _coerce_spacing_impl(default_spacing)

        self.enforce_Y0 = bool(enforce_Y0)
        self.Y0 = (self.ft * self.ft) / (2.0 * self.E0)

    def run(
        self,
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
        relax_tol: float | None = None,  # defaults to residual_tol
        enforce_Y0_during_seed: bool = False,
        edge_taper_factor: float = 3.0,
        plot_relaxation: bool = False,
    ) -> _PFCZMSeedingResult:
        """Seed ``d`` around ``xyz`` and sample it at ``Npoints`` (see :func:`run_seed_workflow`).

        see lesson L055
        """
        return run_seed_workflow(
            self,
            d0=d0,
            xyz=xyz,
            d=d,
            Npoints=Npoints,
            grid_size=grid_size,
            method=method,
            d_func=d_func,
            grad_func=grad_func,
            spacing=spacing,
            residual_tol=residual_tol,
            use_laplacian_history=use_laplacian_history,
            relax_outer=relax_outer,
            relax_inner=relax_inner,
            d_active=d_active,
            relax_step=relax_step,
            relax_tol=relax_tol,
            enforce_Y0_during_seed=enforce_Y0_during_seed,
            edge_taper_factor=edge_taper_factor,
            plot_relaxation=plot_relaxation,
        )

    def gen_dspread(
        self,
        *,
        grid: Array,
        d0: float,
        xyz: Array,
        method: Literal["callable", "taylor"] = "callable",
        d_func: Callable[[Array], Array] | None = None,
        grad_func: Callable[[Array], Array] | None = None,
    ) -> Array:
        """Generate ``d(x)`` on the local grid; ``d0`` is the seed's amplitude on both paths.

        ``callable``: ``d0 * d_func(x)``, where ``d_func((M, 3)) -> (M,)`` is a unit-peak shape
        (every :class:`DamagePattern` peaks at 1), so the seeded peak is ``d0``;
        ``taylor``: ``d0 + grad_func(xyz)·(x - xyz)``, i.e. ``d0`` at ``xyz``.
        see lesson L378 (stationary Taylor point is rejected)
        see lesson L20261108-rhj0 (callable path ignored d0)
        """
        nx, ny, nz, _ = grid.shape
        pts = grid.reshape(-1, 3)
        if not np.all(np.isfinite(pts)):
            raise ValueError("Grid contains non-finite values (origin/spacing bug).")

        if method == "callable":
            if d_func is None:
                raise ValueError("method='callable' requires d_func.")
            if not (np.isfinite(d0) and 0.0 <= float(d0) <= 1.0):
                raise ValueError(f"method='callable' requires 0 <= d0 <= 1, got {d0!r}.")

            old = np.seterr(over="raise", invalid="raise", divide="raise", under="warn")
            try:
                d_vals = np.asarray(d_func(pts), dtype=float).reshape(-1)
            except Exception as e:
                raise ValueError(f"d_func failed: {type(e).__name__}: {e}") from e
            finally:
                np.seterr(**old)
            if d_vals.shape[0] != pts.shape[0]:
                raise ValueError("d_func must return an array of shape (num_grid_points,).")
            # d0 scales the unit-peak shape (it was ignored here: a d0 = 0.1 pattern seeded ~1).
            d_vals = float(d0) * d_vals
        elif method == "taylor":
            if grad_func is None:
                raise ValueError("method='taylor' requires grad_func.")
            centre = np.asarray(xyz, dtype=float).reshape(3)
            if not np.all(np.isfinite(centre)) or not np.isfinite(d0):
                raise ValueError("method='taylor' requires finite xyz and d0.")
            try:
                g = np.asarray(grad_func(centre), dtype=float).reshape(3)
            except (TypeError, ValueError) as exc:
                raise ValueError("grad_func must return three finite gradient components.") from exc
            if not np.all(np.isfinite(g)):
                raise ValueError("grad_func must return three finite gradient components.")
            with np.errstate(over="ignore", invalid="ignore", under="ignore"):
                increment = (pts - centre) @ g
                variation = np.ptp(increment)
            if not np.all(np.isfinite(increment)) or not np.isfinite(variation):
                raise ValueError("method='taylor' produces non-finite damage increments.")
            # Test the dimensionless grid-scale variation, not |grad d| (unit-free, no underflow).
            if variation <= np.finfo(float).eps * max(1.0, abs(float(d0))):
                raise ValueError(
                    "method='taylor' has a degenerate gradient on this grid; "
                    "use method='callable' with d_func for a pore or stationary seed."
                )
            d_vals = d0 + increment
        else:
            raise ValueError(f"Unknown method: {method}")

        d_vals = np.clip(d_vals, 0.0, 1.0 - self.d_clip_eps)
        return d_vals.reshape(nx, ny, nz)

    def _make_grid(
        self, *, xyz: Array, grid_size: tuple[int, int, int], h: Spacing
    ) -> tuple[Array, Array]:
        nx, ny, nz = map(int, grid_size)
        if nx < 4 or ny < 4 or nz < 4:
            raise ValueError("grid_size must be at least (4,4,4).")

        # Centered on xyz: x_i = origin + i*h per axis.
        hx, hy, hz = _normalize_spacing_impl(h)
        origin = xyz - 0.5 * np.array([(nx - 1) * hx, (ny - 1) * hy, (nz - 1) * hz], dtype=float)

        xs = origin[0] + np.arange(nx) * hx
        ys = origin[1] + np.arange(ny) * hy
        zs = origin[2] + np.arange(nz) * hz

        X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
        grid = np.stack([X, Y, Z], axis=-1)  # (nx,ny,nz,3)
        return grid, origin

    def _check_edges(
        self, d_grid: Array, grid_size: tuple[int, int, int], h: Spacing
    ) -> tuple[bool, str]:
        nx, ny, nz = map(int, grid_size)
        hx, hy, hz = _normalize_spacing_impl(h)
        # Band width is physical, so voxels differ per axis; see lesson L229
        band_x = max(int(np.ceil((self.edge_band_factor * self.ell0) / hx)), 1)
        band_y = max(int(np.ceil((self.edge_band_factor * self.ell0) / hy)), 1)
        band_z = max(int(np.ceil((self.edge_band_factor * self.ell0) / hz)), 1)

        edge_mask = np.zeros((nx, ny, nz), dtype=bool)
        edge_mask[:band_x, :, :] = True
        edge_mask[-band_x:, :, :] = True
        edge_mask[:, :band_y, :] = True
        edge_mask[:, -band_y:, :] = True
        edge_mask[:, :, :band_z] = True
        edge_mask[:, :, -band_z:] = True

        max_edge = float(np.max(d_grid[edge_mask]))
        ok = max_edge <= self.edge_tol
        msg = (
            f"Edge check failed: max(d) in boundary band (~{self.edge_band_factor}*ell0) is {max_edge:.3e} "
            f"(tol {self.edge_tol:.3e}). Increase grid size or spacing refinement."
        )
        return ok, msg if not ok else "Edge check OK."

    def _fft_grad_and_lap(self, d_grid: Array, h: Spacing) -> tuple[Array, Array]:
        """Compatibility delegate for subclasses using the old private method."""
        return _fft_grad_and_lap_impl(d_grid=d_grid, h=h)

    def _compute_history(
        self,
        *,
        d_grid: Array,
        lap_grid: Array,
        use_laplacian_history: bool,
        ell_grid: Array | None = None,
        grad_ell_dot_grad_d: Array | None = None,
    ) -> tuple[Array, Array]:
        """Invert ``res = 0`` for the history a seed profile demands.

        A per-voxel ``ell_grid`` replaces ``ell0`` in both terms (orientation-independent ``Gc``).
        """
        d = d_grid
        op = np.asarray(self.omega_prime(d), dtype=float)
        ap = np.asarray(self.alpha_prime(d), dtype=float)

        denom = np.maximum(-op, 1e-30)

        ell = self.ell0 if ell_grid is None else _validate_ell(ell_grid, np.asarray(d))
        if use_laplacian_history:
            # div(ell grad d) = ell*lap + grad(ell).grad(d); see lesson L231
            # Grouping kept for scalar-path bit-identity; cross term added separately.
            numer = (self.Gf / self.c_alpha) * ((ap / ell) - 2.0 * ell * lap_grid)
            if grad_ell_dot_grad_d is not None:
                numer = numer - (self.Gf / self.c_alpha) * 2.0 * np.asarray(
                    grad_ell_dot_grad_d, dtype=float
                )
        else:
            numer = (self.Gf / (self.c_alpha * ell)) * ap

        H_raw = numer / denom

        H = np.maximum(H_raw, 0.0)
        if self.enforce_Y0:
            H = np.maximum(H, self.y0_field(ell_grid))

        if self.H_cap is not None:
            H_raw = np.minimum(H_raw, self.H_cap)
            H = np.minimum(H, self.H_cap)

        return H_raw, H

    def y0_field(self, ell_grid: Array | None = None):
        """Return the elastic threshold ``Y0``, or ``Y0 * ell0 / ell(x)`` per voxel.

        A scalar floor would over-drive voxels whose local ``ell`` lowers the threshold.
        """
        if ell_grid is None:
            return self.Y0
        ell = np.asarray(ell_grid, dtype=float)
        return self.Y0 * (self.ell0 / ell)

    def _residual_grid(
        self,
        *,
        d_grid: Array,
        lap_grid: Array,
        H_grid: Array,
        ell_grid: Array | None = None,
        grad_ell_dot_grad_d: Array | None = None,
    ) -> Array:
        """Delegate to :func:`quality._residual_grid` (optional per-voxel ``ell_grid``)."""
        return _residual_grid_impl(
            d_grid=d_grid,
            lap_grid=lap_grid,
            H_grid=H_grid,
            ell0=self.ell0 if ell_grid is None else np.asarray(ell_grid, dtype=float),
            Gf=self.Gf,
            c_alpha=self.c_alpha,
            omega_prime=self.omega_prime,
            alpha_prime=self.alpha_prime,
            grad_ell_dot_grad_d=grad_ell_dot_grad_d,
        )

    def _residual_points(
        self,
        *,
        d_pts: Array,
        lap_pts: Array,
        H_pts: Array,
        ell_pts: Array | None = None,
        grad_ell_dot_grad_d: Array | None = None,
    ) -> Array:
        """Delegate to :func:`quality._residual_points` (``ell_pts`` sampled at the points)."""
        return _residual_points_impl(
            d_points=d_pts,
            lap_points=lap_pts,
            H_points=H_pts,
            ell0=self.ell0 if ell_pts is None else np.asarray(ell_pts, dtype=float),
            Gf=self.Gf,
            c_alpha=self.c_alpha,
            omega_prime=self.omega_prime,
            alpha_prime=self.alpha_prime,
            grad_ell_dot_grad_d=grad_ell_dot_grad_d,
        )

    def _evaluate_seed_quality(
        self,
        *,
        d_grid: np.ndarray,
        H_raw_grid: np.ndarray,
        H_grid: np.ndarray,
        res_raw_grid: np.ndarray,
        res_clamped_grid: np.ndarray,
        d_active: float,
        residual_tol: float,
        ell_grid: Array | None = None,
    ) -> dict[str, bool | float | str]:
        """Delegate to :func:`quality._evaluate_seed_quality` (per-voxel floor via ``ell_grid``)."""
        return _evaluate_seed_quality_impl(
            d_grid=d_grid,
            H_raw_grid=H_raw_grid,
            H_grid=H_grid,
            res_raw_grid=res_raw_grid,
            res_clamped_grid=res_clamped_grid,
            d_active=d_active,
            residual_tol=residual_tol,
            H_floor=self.y0_field(ell_grid) if self.enforce_Y0 else 0.0,
        )

    def _trilinear_interpolate(
        self, *, grid_values: Array, origin: Array, h: Spacing, points: Array
    ) -> Array:
        """Compatibility delegate for the extracted interpolation helper."""
        return _trilinear_interpolate_impl(
            grid_values=grid_values, origin=origin, h=h, points=points
        )

    def _make_edge_window(self, shape, band_cells: int | tuple[int, int, int]):
        """Cosine-taper window: 1 inside, 0 at each face across ``band_cells`` voxels."""
        return _make_edge_window_impl(shape=shape, band_cells=band_cells)

    def _relax_d_with_fft_seed_limited(
        self,
        d_seed: np.ndarray,
        d_grid: np.ndarray,
        H_grid: np.ndarray,
        *,
        h: Spacing,
        max_iter: int = 40,
        tol: float = 1e-4,
        step: float = 0.15,
        d_active: float = 1e-3,
        edge_taper_factor: float = 5.0,  # taper thickness in units of ell0
        keep_core: bool = True,
        core_thresh: float = 0.9,  # keep d >= core_thresh*d_seed where seed is strong
    ):
        """Compatibility delegate for the seed-limited relaxation API."""
        result = ExplicitSpectralRelaxation().solve(
            d_grid,
            d_seed=d_seed,
            H=H_grid,
            grid=GridSpec(shape=d_grid.shape, spacing=h),
            law=RelaxationLaw(
                ell0=self.ell0,
                Gf=self.Gf,
                c_alpha=self.c_alpha,
                omega_prime=self.omega_prime,
                alpha_prime=self.alpha_prime,
                d_clip_eps=self.d_clip_eps,
                history_floor=self.Y0,
            ),
            options=RelaxOptions(
                constraint_mode="seed_limited",
                max_iterations=max_iter,
                tolerance=tol,
                step=step,
                d_active=d_active,
                edge_taper_factor=edge_taper_factor,
                keep_core=keep_core,
                core_threshold=core_thresh,
            ),
        )
        return result.d, result.residual_history[-1], result.iterations

    def _relax_d_with_fft_windowed(
        self,
        d_grid: np.ndarray,
        H_grid: np.ndarray,
        *,
        h: Spacing,
        max_iter: int = 40,
        tol: float = 1e-4,
        step: float = 0.2,
        d_active: float = 1e-3,
        edge_taper_factor: float = 5.0,  # taper thickness in units of ell0
        enforce_Y0_during_relax: bool = False,
    ):
        """Compatibility delegate for the windowed relaxation API."""
        result = ExplicitSpectralRelaxation().solve(
            d_grid,
            d_seed=d_grid,
            H=H_grid,
            grid=GridSpec(shape=d_grid.shape, spacing=h),
            law=RelaxationLaw(
                ell0=self.ell0,
                Gf=self.Gf,
                c_alpha=self.c_alpha,
                omega_prime=self.omega_prime,
                alpha_prime=self.alpha_prime,
                d_clip_eps=self.d_clip_eps,
                history_floor=self.Y0,
            ),
            options=RelaxOptions(
                constraint_mode="windowed",
                max_iterations=max_iter,
                tolerance=tol,
                step=step,
                d_active=d_active,
                edge_taper_factor=edge_taper_factor,
                enforce_history_floor=enforce_Y0_during_relax and self.enforce_Y0,
            ),
        )
        residual = result.residual_history[-1] if result.converged else float("inf")
        return result.d, residual, result.iterations
