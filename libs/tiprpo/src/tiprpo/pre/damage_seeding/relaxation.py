"""Equilibrium relaxation engines for phase-field damage seeds.

:class:`ExplicitSpectralRelaxation` (FFT, periodic) and :class:`ImplicitRelaxation`
(injected-solver driver) both relax ``d`` inside the box ``0 <= d <= d_seed``;
solvers see the scaled coordinate ``s = d / d_seed`` with scalar bounds ``[0, 1]``.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from .spectral import _coerce_spacing, _make_edge_window, _normalize_spacing

Array = np.ndarray
ConstraintMode = Literal["seed_limited", "windowed"]
HistoryUpdater = Callable[[Array], Array]
MatrixFreeOperator = Callable[[Any, Any], None]
Spacing = float | tuple[float, float, float]
_SCALAR_BOUNDS_TOLERANCE = 1e-14


@dataclass(frozen=True)
class GridSpec:
    """Cartesian grid for the relaxation; ``spacing`` is a scalar or ``(hx, hy, hz)``.

    ``.spacing`` keeps a scalar as a scalar; use :attr:`spacing_xyz` for the
    per-axis triplet. see lesson L229 (per-axis spacing
    must reach every wavenumber/Laplacian consumer).
    """

    shape: tuple[int, int, int]
    spacing: Spacing

    def __post_init__(self) -> None:
        """Coerce ``spacing`` to floats/tuples so the frozen dataclass stays hashable."""
        object.__setattr__(self, "spacing", _coerce_spacing(self.spacing))

    @property
    def spacing_xyz(self) -> tuple[float, float, float]:
        """Return the per-axis spacing as ``(hx, hy, hz)``, broadcasting a scalar."""
        return _normalize_spacing(self.spacing)


@dataclass(frozen=True)
class PFLawCallables:
    """Phase-field coefficients and derivatives required by the engine."""

    ell0: float
    Gf: float
    c_alpha: float
    omega_prime: Callable[[Array], Array]
    alpha_prime: Callable[[Array], Array]
    d_clip_eps: float = 1e-6
    history_floor: float = 0.0


@dataclass(frozen=True)
class RelaxOptions:
    """Projection and convergence options for explicit spectral relaxation."""

    constraint_mode: ConstraintMode = "seed_limited"
    max_iterations: int = 40
    tolerance: float = 1e-4
    step: float = 0.15
    d_active: float = 1e-3
    edge_taper_factor: float = 5.0
    keep_core: bool = True
    core_threshold: float = 0.9
    enforce_history_floor: bool = False
    outer_iterations: int = 1
    history_updater: HistoryUpdater | None = None
    apply_window_after_outer: bool = False


@dataclass
class RelaxationResult:
    """Equilibrated field and convergence diagnostics from a relaxation run.

    ``residual_history`` holds the final inner residual of each outer pass;
    see lesson L051
    """

    d: Array
    iterations: int
    residual_history: list[float]
    converged: bool
    constraint_stats: dict[str, float]


@runtime_checkable
class ConstrainedRelaxationSolver(Protocol):
    """Injected matrix-free constrained-damage solver (``tisolvers.damage`` shape, not imported).

    ``solve`` writes the solution in place into ``d`` and returns diagnostics;
    a solver returning the solution array instead is also accepted.
    """

    def set_operator(self, apply_A: MatrixFreeOperator) -> None: ...

    def set_rhs(self, rhs: Any) -> None: ...

    def solve(
        self,
        d: Any,
        d_old: Any,
        *,
        ub_scalar: float = 1.0,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Solve in place for ``d_old <= d <= ub_scalar``; return a diagnostics dict."""
        ...


@runtime_checkable
class RelaxationEngine(Protocol):
    """Seeder-facing NumPy relaxation boundary (explicit and implicit engines)."""

    def solve(
        self,
        d0: Array,
        *,
        d_seed: Array,
        H: Array,
        grid: GridSpec,
        law: PFLawCallables,
        options: RelaxOptions,
    ) -> RelaxationResult: ...


def _validate_scaling_inputs(
    values: Array, d_seed: Array, *, values_name: str
) -> tuple[Array, Array]:
    """Validate the arrays used by the ``d = d_seed * s`` substitution."""
    array = np.asarray(values, dtype=np.float64)
    seed = np.asarray(d_seed, dtype=np.float64)
    if array.shape != seed.shape:
        raise ValueError(f"{values_name} and d_seed must have the same shape.")
    if not np.all(np.isfinite(array)) or not np.all(np.isfinite(seed)):
        raise ValueError(f"{values_name} and d_seed must be finite.")
    if np.any(seed < 0.0):
        raise ValueError("d_seed must be non-negative.")
    return array, seed


def damage_to_solver_coordinates(d: Array, d_seed: Array) -> Array:
    """Map ``0 <= d <= d_seed`` to ``s = d / d_seed`` in ``[0, 1]`` (``s = 0`` if ``d_seed = 0``).

    see lesson L053
    """
    damage, seed = _validate_scaling_inputs(d, d_seed, values_name="d")
    if np.any(damage < -_SCALAR_BOUNDS_TOLERANCE) or np.any(
        damage > seed + _SCALAR_BOUNDS_TOLERANCE
    ):
        raise ValueError("d must satisfy the variable bounds 0 <= d <= d_seed.")
    scaled = np.zeros_like(damage)
    np.divide(damage, seed, out=scaled, where=seed > 0.0)
    return np.clip(scaled, 0.0, 1.0)


def damage_from_solver_coordinates(s: Array, d_seed: Array) -> Array:
    """Map scalar-bounded solver coordinates back through ``d = d_seed * s``.

    see lesson L053
    """
    scaled, seed = _validate_scaling_inputs(s, d_seed, values_name="s")
    if np.any(scaled < -_SCALAR_BOUNDS_TOLERANCE) or np.any(
        scaled > 1.0 + _SCALAR_BOUNDS_TOLERANCE
    ):
        raise ValueError("s must satisfy the scalar bounds 0 <= s <= 1.")
    return seed * np.clip(scaled, 0.0, 1.0)


class ExplicitSpectralRelaxation:
    """Projected FFT relaxation with seed-limited and windowed constraints."""

    def solve(
        self,
        d0: Array,
        *,
        d_seed: Array,
        H: Array,
        grid: GridSpec,
        law: PFLawCallables,
        options: RelaxOptions,
    ) -> RelaxationResult:
        """Relax ``d0`` while preserving the constraint mode in ``options``."""
        d = np.asarray(d0, dtype=float).copy()
        seed = np.asarray(d_seed, dtype=float)
        history = np.asarray(H, dtype=float).copy()
        self._validate_inputs(d=d, d_seed=seed, H=history, grid=grid, law=law, options=options)
        band_cells = tuple(
            int(np.ceil((options.edge_taper_factor * law.ell0) / h)) for h in grid.spacing_xyz
        )
        k2 = self._wave_number_squared(grid)
        window = _make_edge_window(grid.shape, band_cells=band_cells)

        residual_history: list[float] = []
        total_iterations = 0
        converged = False
        completed_outer = 0
        for _ in range(options.outer_iterations):
            completed_outer += 1
            if options.history_updater is not None:
                history = np.asarray(options.history_updater(d), dtype=float)
                if history.shape != d.shape:
                    raise ValueError("history_updater must return an array matching d0.")

            d, residuals, converged = self._solve_fixed_history(
                d=d,
                d_seed=seed,
                H=history,
                law=law,
                options=options,
                k2=k2,
                window=window,
            )
            residual_history.append(residuals[-1])
            total_iterations += len(residuals)
            if options.apply_window_after_outer:
                d *= window
            if converged:
                break

        return RelaxationResult(
            d=d,
            iterations=total_iterations,
            residual_history=residual_history,
            converged=converged,
            constraint_stats=self._constraint_stats(
                d=d,
                d_seed=seed,
                options=options,
                outer_iterations=completed_outer,
                window=window,
            ),
        )

    def as_constrained_solver(
        self,
        *,
        d_seed: Array,
        H: Array,
        grid: GridSpec,
        law: PFLawCallables,
        options: RelaxOptions,
    ) -> ExplicitSpectralRelaxationAdapter:
        """Return a :class:`ConstrainedRelaxationSolver`-shaped facade for this engine."""
        return ExplicitSpectralRelaxationAdapter(
            self,
            d_seed=d_seed,
            H=H,
            grid=grid,
            law=law,
            options=options,
        )

    @staticmethod
    def _validate_inputs(
        *,
        d: Array,
        d_seed: Array,
        H: Array,
        grid: GridSpec,
        law: PFLawCallables,
        options: RelaxOptions,
    ) -> None:
        if d.ndim != 3 or tuple(d.shape) != tuple(grid.shape):
            raise ValueError("d0 must be a 3D array matching grid.shape.")
        if d_seed.shape != d.shape or H.shape != d.shape:
            raise ValueError("d_seed and H must match d0.")
        if any(component <= 0.0 for component in grid.spacing_xyz):
            raise ValueError("grid.spacing must be > 0 on every axis.")
        if law.ell0 <= 0.0 or law.Gf <= 0.0 or law.c_alpha <= 0.0:
            raise ValueError("ell0, Gf, and c_alpha must be > 0.")
        if options.constraint_mode not in {"seed_limited", "windowed"}:
            raise ValueError("constraint_mode must be 'seed_limited' or 'windowed'.")
        if options.max_iterations < 1 or options.outer_iterations < 1:
            raise ValueError("max_iterations and outer_iterations must be >= 1.")
        if options.tolerance < 0.0 or options.step <= 0.0:
            raise ValueError("tolerance must be >= 0 and step must be > 0.")

    @staticmethod
    def _wave_number_squared(grid: GridSpec) -> Array:
        nx, ny, nz = grid.shape
        hx, hy, hz = grid.spacing_xyz
        kx = 2.0 * np.pi * np.fft.fftfreq(nx, d=hx)
        ky = 2.0 * np.pi * np.fft.fftfreq(ny, d=hy)
        kz = 2.0 * np.pi * np.fft.fftfreq(nz, d=hz)
        KX, KY, KZ = np.meshgrid(kx, ky, kz, indexing="ij")
        return KX * KX + KY * KY + KZ * KZ

    def _solve_fixed_history(
        self,
        *,
        d: Array,
        d_seed: Array,
        H: Array,
        law: PFLawCallables,
        options: RelaxOptions,
        k2: Array,
        window: Array,
    ) -> tuple[Array, list[float], bool]:
        """Perform one fixed-history projected relaxation pass.

        see lesson L053
        """
        C = (2.0 * law.ell0 / law.c_alpha) * law.Gf
        denom = C * k2
        denom[0, 0, 0] = 1.0
        d = d.copy()
        H = H.copy()

        if options.constraint_mode == "seed_limited":
            active_threshold = max(options.d_active, 1e-2 * float(np.max(d_seed)))
            active = d_seed >= active_threshold
            H = np.where(active, H, 0.0)
            core_mask = (
                d_seed >= options.core_threshold * float(np.max(d_seed))
                if options.keep_core
                else np.zeros_like(d_seed, dtype=bool)
            )
        else:
            core_mask = np.zeros_like(d_seed, dtype=bool)
            H = self._localized_windowed_history(d=d, H=H, options=options, law=law)

        residuals: list[float] = []
        for _ in range(options.max_iterations):
            lap = np.fft.ifftn(-k2 * np.fft.fftn(d)).real
            omega_prime = np.asarray(law.omega_prime(d), dtype=float)
            alpha_prime = np.asarray(law.alpha_prime(d), dtype=float)
            residual = C * lap - omega_prime * H - (law.Gf / (law.c_alpha * law.ell0)) * alpha_prime
            residual_inf = float(np.max(np.abs(residual * window)))
            residuals.append(residual_inf)
            if residual_inf <= options.tolerance:
                return d, residuals, True

            correction_hat = np.fft.fftn(residual * window) / denom
            correction_hat[0, 0, 0] = 0.0
            correction = np.fft.ifftn(correction_hat).real
            d = d + options.step * (window * correction)
            d = np.clip(d, 0.0, 1.0 - law.d_clip_eps)

            if options.constraint_mode == "seed_limited":
                d = np.minimum(d, d_seed)
                if options.keep_core:
                    d = np.where(core_mask, np.maximum(d, d_seed), d)
            d *= window

            if options.constraint_mode == "windowed":
                H = np.where(d >= options.d_active, H, 0.0)

        return d, residuals, False

    @staticmethod
    def _localized_windowed_history(
        *, d: Array, H: Array, options: RelaxOptions, law: PFLawCallables
    ) -> Array:
        """Restrict windowed relaxation driving force to its active damage set."""
        local_history = np.where(d >= options.d_active, H, 0.0)
        if options.enforce_history_floor:
            local_history = np.maximum(local_history, law.history_floor)
        return local_history

    @staticmethod
    def _constraint_stats(
        *,
        d: Array,
        d_seed: Array,
        options: RelaxOptions,
        outer_iterations: int,
        window: Array,
    ) -> dict[str, float]:
        return {
            "active_fraction": float(np.mean(d >= options.d_active)),
            "seed_cap_fraction": float(np.mean(d >= d_seed - 1e-14))
            if options.constraint_mode == "seed_limited"
            else 0.0,
            "core_fraction": float(
                np.mean(d_seed >= options.core_threshold * float(np.max(d_seed)))
            )
            if options.constraint_mode == "seed_limited" and options.keep_core
            else 0.0,
            "windowed_fraction": float(np.mean(window < 1.0)),
            "outer_iterations": float(outer_iterations),
        }


class ExplicitSpectralRelaxationAdapter:
    """Constrained-solver facade for :class:`ExplicitSpectralRelaxation` in ``s = d / d_seed``.

    The engine owns its spectral operator and history, so injected operators
    and right-hand sides are rejected rather than silently ignored.
    """

    def __init__(
        self,
        engine: ExplicitSpectralRelaxation,
        *,
        d_seed: Array,
        H: Array,
        grid: GridSpec,
        law: PFLawCallables,
        options: RelaxOptions,
    ) -> None:
        self._engine = engine
        self._d_seed = np.asarray(d_seed, dtype=np.float64).copy()
        self._H = np.asarray(H, dtype=np.float64).copy()
        self._grid = grid
        self._law = law
        self._options = options
        if self._d_seed.shape != tuple(grid.shape) or self._H.shape != self._d_seed.shape:
            raise ValueError("d_seed and H must match grid.shape.")

    def set_operator(self, apply_A: MatrixFreeOperator) -> None:
        """Reject an injected operator that the FFT baseline cannot consume."""
        del apply_A
        raise NotImplementedError(
            "ExplicitSpectralRelaxationAdapter uses the engine's intrinsic spectral operator; "
            "injecting a matrix-free operator is unsupported."
        )

    def set_rhs(self, rhs: Any) -> None:
        """Reject an injected RHS that the FFT baseline cannot consume."""
        del rhs
        raise NotImplementedError(
            "ExplicitSpectralRelaxationAdapter derives its history RHS internally; "
            "injecting a right-hand side is unsupported."
        )

    def solve(
        self,
        d: Any,
        d_old: Any,
        *,
        ub_scalar: float = 1.0,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Delegate a scalar-bounded coordinate field to the explicit engine."""
        if ub_scalar != 1.0:
            raise ValueError("ExplicitSpectralRelaxationAdapter requires ub_scalar=1.0.")
        if kwargs:
            names = ", ".join(sorted(kwargs))
            raise TypeError(f"Unsupported explicit-relaxation solver options: {names}.")
        if not isinstance(d, np.ndarray) or not isinstance(d_old, np.ndarray):
            raise TypeError("ExplicitSpectralRelaxationAdapter requires NumPy coordinate grids.")

        coordinates = np.asarray(d, dtype=np.float64)
        lower_coordinates = np.asarray(d_old, dtype=np.float64)
        damage = damage_from_solver_coordinates(coordinates, self._d_seed)
        damage_old = damage_from_solver_coordinates(lower_coordinates, self._d_seed)
        result = self._engine.solve(
            np.maximum(damage, damage_old),
            d_seed=self._d_seed,
            H=self._H,
            grid=self._grid,
            law=self._law,
            options=self._options,
        )
        constrained_damage = np.maximum(result.d, damage_old)
        np.copyto(d, damage_to_solver_coordinates(constrained_damage, self._d_seed))
        return {
            "converged": result.converged,
            "iterations": result.iterations,
            "residual_norm": result.residual_history[-1],
            "residual_history": result.residual_history,
            "constraint_stats": result.constraint_stats,
        }


# Implicit equilibrium path. ImplicitRelaxation is a driver, not a solver
# (INV-IMP-4 / INV-DG-1): it hands an injected solver the system in s = d / d_seed,
#   R(d) = C lap(d) - Q(d),  C = 2 ell0 Gf / c_alpha,
#   A_s = D(-C lap + diag(kappa))D,  b_s = D(kappa d* - Q(d*)),  D = diag(d_seed),
# with kappa = max(Q'(d*), 0); kappa cancels at the fixed point, so it only conditions.
# Periodic 7-point FD lap matches the FFT engine; a spectral action
# inside an injected Taichi solver is impractical.


def _fd_laplacian_periodic(u: Array, spacing: Spacing) -> Array:
    """Return the periodic 7-point FD Laplacian of ``u``, each axis over its own ``h**2``.

    see lesson L229 (cubic spacing keeps the single-division path)
    """
    field = np.asarray(u, dtype=np.float64)
    hx, hy, hz = _normalize_spacing(spacing)
    if hx == hy == hz:
        h2 = hx * hx
        neighbor_sum = (
            np.roll(field, 1, axis=0)
            + np.roll(field, -1, axis=0)
            + np.roll(field, 1, axis=1)
            + np.roll(field, -1, axis=1)
            + np.roll(field, 1, axis=2)
            + np.roll(field, -1, axis=2)
        )
        return (neighbor_sum - 6.0 * field) / h2

    lap_x = (np.roll(field, 1, axis=0) + np.roll(field, -1, axis=0) - 2.0 * field) / (hx * hx)
    lap_y = (np.roll(field, 1, axis=1) + np.roll(field, -1, axis=1) - 2.0 * field) / (hy * hy)
    lap_z = (np.roll(field, 1, axis=2) + np.roll(field, -1, axis=2) - 2.0 * field) / (hz * hz)
    return lap_x + lap_y + lap_z


def implicit_local_source(d: Array, H: Array, law: PFLawCallables) -> Array:
    """Return the local source ``Q(d) = omega'(d) H + (Gf/(c_alpha ell0)) alpha'(d)``."""
    damage = np.asarray(d, dtype=np.float64)
    history = np.asarray(H, dtype=np.float64)
    omega_prime = np.asarray(law.omega_prime(damage), dtype=np.float64)
    alpha_prime = np.asarray(law.alpha_prime(damage), dtype=np.float64)
    return omega_prime * history + (law.Gf / (law.c_alpha * law.ell0)) * alpha_prime


def _implicit_local_source_jacobian(
    d: Array, H: Array, law: PFLawCallables, *, eps: float = 1e-6
) -> Array:
    """Return ``kappa = max(Q'(d), 0)`` by central FD of the first-derivative callables.

    Only the forward state is capped at ``1 - d_clip_eps`` (a law may be singular
    at ``d = 1``); flooring the backward state at 0 would halve ``kappa`` on every
    ``d = 0`` voxel. FD error is harmless since ``kappa`` only conditions.
    """
    damage = np.asarray(d, dtype=np.float64)
    cap = 1.0 - law.d_clip_eps
    forward = implicit_local_source(np.minimum(damage + eps, cap), H, law)
    backward = implicit_local_source(damage - eps, H, law)
    return np.maximum((forward - backward) / (2.0 * eps), 0.0)


def scaled_fd_laplacian_operator(
    d_seed: Array, kappa: Array, *, C: float, spacing: Spacing
) -> MatrixFreeOperator:
    """Build ``apply_A(x, y)``: ``y = D(-C lap + diag(kappa))D x`` with ``D = diag(d_seed)``.

    Operates on NumPy grids; a Taichi solver bridges via ``contracts.NumpyGridAdapter``.
    """
    seed = np.asarray(d_seed, dtype=np.float64)
    kap = np.asarray(kappa, dtype=np.float64)
    scale = float(C)

    def apply_A(x: Any, y: Any) -> None:
        weighted = seed * np.asarray(x, dtype=np.float64)
        operator = -scale * _fd_laplacian_periodic(weighted, spacing) + kap * weighted
        y[...] = seed * operator

    return apply_A


class ImplicitRelaxation:
    """:class:`RelaxationEngine` that drives an injected :class:`ConstrainedRelaxationSolver`."""

    def __init__(self, solver: ConstrainedRelaxationSolver) -> None:
        for method in ("set_operator", "set_rhs", "solve"):
            if not callable(getattr(solver, method, None)):
                raise TypeError(
                    "ImplicitRelaxation requires a ConstrainedRelaxationSolver "
                    f"exposing set_operator/set_rhs/solve; missing {method!r}."
                )
        self._solver = solver

    def solve(
        self,
        d0: Array,
        *,
        d_seed: Array,
        H: Array,
        grid: GridSpec,
        law: PFLawCallables,
        options: RelaxOptions,
    ) -> RelaxationResult:
        """Relinearize up to ``options.outer_iterations`` times until ``|R| <= tolerance``.

        The gate checks only the equality residual on ``d_seed > 0``: a capped
        core (``s = 1``) leaves ``R = mu > 0`` and reports ``converged=False``
        with the correct capped seed. Full KKT complementarity is checked in
        ``tests/cross_package/test_tiprpo_tisolvers_seeding.py``.
        """
        damage0 = np.asarray(d0, dtype=np.float64).copy()
        seed = np.asarray(d_seed, dtype=np.float64)
        history = np.asarray(H, dtype=np.float64).copy()
        ExplicitSpectralRelaxation._validate_inputs(
            d=damage0, d_seed=seed, H=history, grid=grid, law=law, options=options
        )

        C = (2.0 * law.ell0 / law.c_alpha) * law.Gf
        h = grid.spacing_xyz
        tol = float(options.tolerance)
        max_relin = max(1, int(options.outer_iterations))

        s = damage_to_solver_coordinates(np.clip(damage0, 0.0, seed), seed)
        lower_bound = np.zeros_like(s)

        # Zero-seed voxels are fixed at d = 0 by the box; their residual is not gated.
        support = seed > 0.0
        has_support = bool(np.any(support))

        residual_history: list[float] = []
        total_iterations = 0
        inner_converged = True
        converged = False
        completed_relin = 0
        for _ in range(max_relin):
            completed_relin += 1
            d_star = seed * s
            kappa = _implicit_local_source_jacobian(d_star, history, law)
            rhs = seed * (kappa * d_star - implicit_local_source(d_star, history, law))

            self._solver.set_operator(scaled_fd_laplacian_operator(seed, kappa, C=C, spacing=h))
            self._solver.set_rhs(rhs)
            outcome = self._solver.solve(s, lower_bound, ub_scalar=1.0)

            # A non-None returned array wins over the in-place buffer.
            if isinstance(outcome, dict):
                info = outcome
            elif outcome is not None:
                s = np.asarray(outcome, dtype=np.float64)
                info = {}
            else:
                info = {}
            total_iterations += int(info.get("iterations", 0) or 0)
            inner_converged = bool(info.get("converged", True))
            s = np.clip(np.asarray(s, dtype=np.float64), 0.0, 1.0)

            d_current = seed * s
            residual = C * _fd_laplacian_periodic(d_current, h) - implicit_local_source(
                d_current, history, law
            )
            residual_inf = float(np.max(np.abs(residual[support]))) if has_support else 0.0
            residual_history.append(residual_inf)
            if residual_inf <= tol:
                converged = True
                break

        if not converged:
            warnings.warn(
                "ImplicitRelaxation reached the relinearization cap "
                f"(outer_iterations={max_relin}) with residual "
                f"{residual_history[-1]:.3e} > tolerance {tol:.3e}; returning the "
                "best-effort seed. Sharp CZM softening may need more "
                "relinearizations, a looser tolerance, or a stronger inner solver.",
                UserWarning,
                stacklevel=2,
            )

        d_final = damage_from_solver_coordinates(np.clip(s, 0.0, 1.0), seed)
        return RelaxationResult(
            d=d_final,
            iterations=total_iterations,
            residual_history=residual_history,
            converged=converged,
            constraint_stats=self._constraint_stats(
                s=np.clip(s, 0.0, 1.0),
                d_final=d_final,
                d_seed=seed,
                relinearizations=completed_relin,
                final_residual=residual_history[-1] if residual_history else 0.0,
                converged=converged,
                inner_converged=inner_converged,
            ),
        )

    @staticmethod
    def _constraint_stats(
        *,
        s: Array,
        d_final: Array,
        d_seed: Array,
        relinearizations: int,
        final_residual: float,
        converged: bool,
        inner_converged: bool,
    ) -> dict[str, float]:
        active = d_seed > 0.0
        return {
            "relinearizations": float(relinearizations),
            "final_residual": float(final_residual),
            "converged": 1.0 if converged else 0.0,
            "relinearization_capped": 0.0 if converged else 1.0,
            "inner_converged": 1.0 if inner_converged else 0.0,
            "s_min": float(np.min(s)) if s.size else 0.0,
            "s_max": float(np.max(s)) if s.size else 0.0,
            "d_max": float(np.max(d_final)) if d_final.size else 0.0,
            "seed_cap_fraction": float(np.mean(d_final[active] >= d_seed[active] - 1e-14))
            if np.any(active)
            else 0.0,
            # Nonzero => a capped-core (s = 1) active set, whose full
            # complementarity check lives in tests/cross_package.
            "upper_active_fraction": float(np.mean(s[active] >= 1.0 - 1e-9))
            if np.any(active)
            else 0.0,
        }
