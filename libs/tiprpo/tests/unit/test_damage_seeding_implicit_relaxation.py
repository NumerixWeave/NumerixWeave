"""``ImplicitRelaxation``: the scaled FD operator, box bounds, relinearization cap, and the pattern-seeder seam."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from tiprpo.pre.damage_seeding import PF_PatternSeeder, SeederFactory
from tiprpo.pre.damage_seeding.contracts import czm_params
from tiprpo.pre.damage_seeding.relaxation import (
    ExplicitSpectralRelaxation,
    GridSpec,
    ImplicitRelaxation,
    PFLawCallables,
    RelaxationResult,
    RelaxOptions,
    _fd_laplacian_periodic,
    _implicit_local_source_jacobian,
    scaled_fd_laplacian_operator,
)
from tiprpo.pre.damage_seeding.schema import DamageSeedingConfig


class _FistaBoxSolver:
    """NumPy FISTA solve of ``A s = b`` with ``lb <= s <= ub_scalar`` (tiprpo cannot import tisolvers)."""

    def __init__(self, max_iter: int = 5000, tol: float = 1e-13) -> None:
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self._apply_A = None
        self._rhs = None

    def set_operator(self, apply_A) -> None:
        self._apply_A = apply_A

    def set_rhs(self, rhs) -> None:
        self._rhs = np.asarray(rhs, dtype=float)

    def _lipschitz(self, shape: tuple[int, ...]) -> float:
        """Estimate the operator spectral radius by power iteration."""
        rng = np.random.default_rng(0)
        v = rng.standard_normal(shape)
        Av = np.empty_like(v)
        lam = 1.0
        for _ in range(100):
            self._apply_A(v, Av)
            norm = float(np.linalg.norm(Av))
            if norm == 0.0:
                return 1.0
            lam = norm / float(np.linalg.norm(v))
            v = Av / norm
        return max(lam, 1e-12)

    def solve(self, d, d_old, *, ub_scalar: float = 1.0, **kwargs) -> dict:
        x = np.asarray(d, dtype=float).copy()
        lb = np.asarray(d_old, dtype=float)
        lipschitz = self._lipschitz(x.shape)
        y = x.copy()
        t = 1.0
        Ay = np.empty_like(x)
        converged = False
        iteration = 0
        while iteration < self.max_iter:
            iteration += 1
            self._apply_A(y, Ay)
            gradient = Ay - self._rhs
            x_new = np.clip(y - gradient / lipschitz, lb, ub_scalar)
            t_new = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
            y = x_new + ((t - 1.0) / t_new) * (x_new - x)
            step = float(np.max(np.abs(x_new - x))) if x_new.size else 0.0
            x = x_new
            t = t_new
            if step < self.tol:
                converged = True
                break
        np.copyto(d, x)
        return {"converged": converged, "iterations": iteration}


class _ReturningBoxSolver(_FistaBoxSolver):
    """Same solve, but returns the solution instead of writing into ``d``."""

    def solve(self, d, d_old, *, ub_scalar: float = 1.0, **kwargs) -> np.ndarray:
        buffer = np.asarray(d, dtype=float).copy()  # never touch the caller's d
        super().solve(buffer, d_old, ub_scalar=ub_scalar, **kwargs)
        return buffer


def _at2_law(*, ell0: float = 1.0, Gf: float = 1.0, c_alpha: float = 2.0) -> PFLawCallables:
    """AT2 dissipation derivatives (omega'=-2(1-d), alpha'=2d) in the engine law shape."""
    return PFLawCallables(
        ell0=ell0,
        Gf=Gf,
        c_alpha=c_alpha,
        omega_prime=lambda d: -2.0 * (1.0 - np.asarray(d, dtype=float)),
        alpha_prime=lambda d: 2.0 * np.asarray(d, dtype=float),
        d_clip_eps=1e-6,
        history_floor=0.0,
    )


def _czm_law() -> tuple[PFLawCallables, object]:
    """Nonlinear PF-CZM law (from contracts.czm_params) in the engine law shape."""
    params = czm_params(Gf=100.0, ell0=0.5e-3, ft=3.0e6, E0=30.0e9)
    law = PFLawCallables(
        ell0=params.ell0,
        Gf=params.Gf,
        c_alpha=params.c_alpha,
        omega_prime=params.domega,
        alpha_prime=params.dalpha,
    )
    return law, params


def _dense_scaled_operator(d_seed: np.ndarray, kappa: np.ndarray, *, C: float, h: float):
    """Dense ``A = D(-C lap + diag(kappa))D`` (periodic 7-point) from an explicit neighbour loop."""
    n0, n1, n2 = d_seed.shape
    total = n0 * n1 * n2
    matrix = np.zeros((total, total), dtype=float)
    h2 = h * h

    def flat(i: int, j: int, k: int) -> int:
        return (i * n1 + j) * n2 + k

    for i in range(n0):
        for j in range(n1):
            for k in range(n2):
                p = flat(i, j, k)
                sp = d_seed[i, j, k]
                matrix[p, p] += sp * sp * (6.0 * C / h2 + kappa[i, j, k])
                for di, dj, dk in (
                    (1, 0, 0),
                    (-1, 0, 0),
                    (0, 1, 0),
                    (0, -1, 0),
                    (0, 0, 1),
                    (0, 0, -1),
                ):
                    ii = (i + di) % n0
                    jj = (j + dj) % n1
                    kk = (k + dk) % n2
                    matrix[p, flat(ii, jj, kk)] += -C / h2 * sp * d_seed[ii, jj, kk]
    return matrix


class TestImplicitRelaxation:
    def test_implicit_relaxation_operator_action_vs_dense_reference(self) -> None:
        """The matrix-free operator equals the dense assembly, which is symmetric."""
        rng = np.random.default_rng(20260712)
        n = 8
        C = 1.9
        h = 0.37
        d_seed = rng.uniform(0.1, 1.0, (n, n, n))
        kappa = rng.uniform(0.0, 3.0, (n, n, n))

        apply_A = scaled_fd_laplacian_operator(d_seed, kappa, C=C, spacing=h)
        dense = _dense_scaled_operator(d_seed, kappa, C=C, h=h)

        # Independent assembly is symmetric -> the change of variables is SPD-shaped.
        np.testing.assert_allclose(dense, dense.T, rtol=1e-12, atol=1e-12)

        for _ in range(5):
            x = rng.standard_normal((n, n, n))
            y = np.empty_like(x)
            apply_A(x, y)
            reference = (dense @ x.reshape(-1)).reshape(n, n, n)
            np.testing.assert_allclose(y, reference, rtol=1e-10, atol=1e-12)

    @pytest.mark.unit
    def test_local_source_jacobian_clips_perturbation_at_upper_bound(self) -> None:
        """The FD Jacobian never evaluates the law outside [0, 1 - d_clip_eps]."""
        law = PFLawCallables(
            ell0=1.0,
            Gf=1.0,
            c_alpha=2.0,
            omega_prime=lambda d: -np.sqrt(1.0 - np.asarray(d, dtype=float)),
            alpha_prime=lambda d: 2.0 * np.asarray(d, dtype=float),
            d_clip_eps=1e-6,
            history_floor=0.0,
        )
        d = np.array([0.0, 0.5, 1.0])
        H = np.ones_like(d)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            kappa = _implicit_local_source_jacobian(d, H, law)
        assert np.all(np.isfinite(kappa))
        assert np.all(kappa >= 0.0)

    @pytest.mark.unit
    def test_implicit_relaxation_scaled_bounds_remain_valid(self) -> None:
        """Scaled bounds on damage remain within [0, 1] throughout solve."""
        law = _at2_law()
        n = 8
        h = 1.0
        rng = np.random.default_rng(7)
        d_seed = rng.uniform(0.0, 1.0, (n, n, n))
        d_seed[d_seed < 0.25] = 0.0  # explicit zero-seed voxels (division-by-zero guard)
        # Localized positive history, small enough that the support equilibrium
        # stays strictly inside the box (upper cap inactive) and converges.
        axis = np.arange(n) - n / 2.0
        gx, gy, gz = np.meshgrid(axis, axis, axis, indexing="ij")
        H = 0.05 * np.exp(-(gx * gx + gy * gy + gz * gz) / (2.0 * 2.5**2))
        d0 = 0.5 * d_seed

        result = ImplicitRelaxation(_FistaBoxSolver()).solve(
            d0,
            d_seed=d_seed,
            H=H,
            grid=GridSpec((n, n, n), h),
            law=law,
            options=RelaxOptions(outer_iterations=1, tolerance=1e-6),
        )

        assert isinstance(result, RelaxationResult)
        assert np.all(np.isfinite(result.d))
        assert np.all(result.d >= -1e-12)
        assert np.all(result.d <= d_seed + 1e-12)
        assert np.all(result.d <= 1.0 + 1e-12)
        # Zero-seed voxels are physically pinned to d = 0.
        np.testing.assert_allclose(result.d[d_seed == 0.0], 0.0, atol=1e-12)

        stats = result.constraint_stats
        assert -1e-12 <= stats["s_min"] <= stats["s_max"] <= 1.0 + 1e-12
        assert stats["relinearizations"] >= 1.0
        assert result.iterations > 0
        assert len(result.residual_history) >= 1
        assert result.converged is True  # AT2 is affine -> one linearization is exact

    def test_implicit_relaxation_relinearization_cap_emits_warning(self) -> None:
        """Relinearization cap emits a warning instead of an unbounded loop."""
        law, params = _czm_law()
        n = 8
        h = params.ell0 / 3.0
        rng = np.random.default_rng(3)
        d_seed = rng.uniform(0.0, 1.0, (n, n, n))
        H = np.full((n, n, n), params.Gc / (params.c_alpha * params.ell0))
        d0 = 0.5 * d_seed
        cap = 3

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = ImplicitRelaxation(_FistaBoxSolver(max_iter=150)).solve(
                d0,
                d_seed=d_seed,
                H=H,
                grid=GridSpec((n, n, n), h),
                law=law,
                # Unreachable gate -> guaranteed to hit the cap deterministically.
                options=RelaxOptions(outer_iterations=cap, tolerance=1e-30),
            )

        user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        assert user_warnings, "relinearization cap must emit a UserWarning"
        assert "relinearization cap" in str(user_warnings[-1].message)
        assert result.converged is False
        assert result.constraint_stats["relinearization_capped"] == 1.0
        # Bounded work: exactly `cap` relinearizations recorded, no runaway loop.
        assert result.constraint_stats["relinearizations"] == float(cap)
        assert len(result.residual_history) == cap

    def test_pattern_seeder_routes_implicit_engine_through_driver(self) -> None:
        """A factory-built implicit seeder routes equilibration through ImplicitRelaxation."""
        pattern = {
            "type": "penny",
            "center": (0.0, 0.0, 0.0),
            "normal": (0.0, 0.0, 1.0),
            "radius": 3.0,
            "ell0": 1.0,
        }
        law_block = {"name": "at2", "Gf": 1.0, "ell0": 1.0, "ft": 3.0e6, "E0": 30.0e9}
        n = 16
        h = 1.0
        d_seed = np.ones((n, n, n))
        axis = np.arange(n) - n / 2.0
        gx, gy, gz = np.meshgrid(axis, axis, axis, indexing="ij")
        H = 0.15 * np.exp(-(gx * gx + gy * gy + gz * gz) / (2.0 * 3.0**2))
        d0 = np.zeros((n, n, n))

        # Implicit engine: routes through ImplicitRelaxation.
        implicit_solver = _FistaBoxSolver()
        implicit_config = DamageSeedingConfig(
            pattern=pattern, law=law_block, equilibrium={"method": "implicit"}
        )
        implicit_seeder = SeederFactory.create(implicit_config, solver=implicit_solver)
        assert implicit_seeder.engine is implicit_solver  # factory injection contract preserved
        implicit_result = implicit_seeder.run_equilibrium(
            d0,
            d_seed=d_seed,
            H=H,
            spacing=h,
            options=RelaxOptions(outer_iterations=1, tolerance=1e-8),
        )
        assert isinstance(implicit_result, RelaxationResult)
        # The injected solver was actually driven (operator + rhs were set).
        assert implicit_solver._apply_A is not None
        assert implicit_solver._rhs is not None
        assert implicit_result.converged is True
        assert np.all(implicit_result.d <= d_seed + 1e-12)

        # Explicit engine: same engine-neutral result type, no injected solver.
        explicit_config = DamageSeedingConfig(pattern=pattern, law=law_block)
        explicit_seeder = SeederFactory.create(explicit_config)
        assert isinstance(explicit_seeder.engine, ExplicitSpectralRelaxation)
        explicit_result = explicit_seeder.run_equilibrium(
            d0,
            d_seed=d_seed,
            H=H,
            spacing=h,
            options=RelaxOptions(
                constraint_mode="seed_limited",
                max_iterations=2000,
                tolerance=1e-8,
                step=0.2,
                edge_taper_factor=1.0,
                keep_core=False,
            ),
        )
        assert isinstance(explicit_result, RelaxationResult)

        # Implicit and explicit agree on the interior to 5e-3.
        border = 2
        interior = (slice(border, -border),) * 3
        max_abs_diff = float(
            np.max(np.abs(implicit_result.d[interior] - explicit_result.d[interior]))
        )
        assert max_abs_diff <= 5e-3

    def test_run_equilibrium_without_engine_raises(self) -> None:
        """Consuming the seam without an engine fails loudly, not silently."""
        from tiprpo.pre.damage_seeding import PFAT2SeederFFT

        seeder = PF_PatternSeeder(PFAT2SeederFFT(ell0=1.0, Gf=1.0, ft=3.0e6, E0=30.0e9))
        assert seeder.engine is None
        with pytest.raises(ValueError, match=r"no equilibrium engine"):
            seeder.run_equilibrium(
                np.zeros((8, 8, 8)),
                d_seed=np.ones((8, 8, 8)),
                H=np.zeros((8, 8, 8)),
                spacing=1.0,
            )

    def test_implicit_relaxation_rejects_non_solver(self) -> None:
        """ImplicitRelaxation rejects an object lacking the solver protocol."""
        with pytest.raises(TypeError, match=r"set_operator|ConstrainedRelaxationSolver"):
            ImplicitRelaxation(object())

    def test_implicit_relaxation_accepts_returning_style_solver(self) -> None:
        """A returning (non-mutating) solver's solution is captured, not stale."""
        law = _at2_law(ell0=1.0, Gf=1.0, c_alpha=2.0)
        n = 16
        h = 1.0
        axis = np.arange(n) - n / 2.0
        gx, gy, gz = np.meshgrid(axis, axis, axis, indexing="ij")
        H = 0.15 * np.exp(-(gx * gx + gy * gy + gz * gz) / (2.0 * 3.0**2))
        d_seed = np.ones((n, n, n))
        d0 = np.zeros((n, n, n))
        grid = GridSpec((n, n, n), h)
        options = RelaxOptions(outer_iterations=1, tolerance=1e-8)

        returning = ImplicitRelaxation(_ReturningBoxSolver()).solve(
            d0, d_seed=d_seed, H=H, grid=grid, law=law, options=options
        )
        in_place = ImplicitRelaxation(_FistaBoxSolver()).solve(
            d0, d_seed=d_seed, H=H, grid=grid, law=law, options=options
        )

        assert returning.converged is True
        # Non-trivial solution: a stale (uncaptured) iterate would be d == 0.
        assert float(np.max(returning.d)) > 1e-3
        np.testing.assert_allclose(returning.d, in_place.d, rtol=1e-6, atol=1e-8)

    def test_implicit_relaxation_active_upper_bound_caps_core(self) -> None:
        """An active upper bound (seed-cap core, s=1) safe-fails the equality gate."""
        law = _at2_law(ell0=1.0, Gf=1.0, c_alpha=2.0)
        n = 8
        h = 1.0
        cap = 0.6
        d_seed = np.full((n, n, n), cap)
        # Uniform, strong driving: interior equilibrium d* = 100/101 ~ 0.99 > cap.
        H = np.full((n, n, n), 50.0)
        d0 = 0.5 * d_seed

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = ImplicitRelaxation(_FistaBoxSolver(max_iter=2000)).solve(
                d0,
                d_seed=d_seed,
                H=H,
                grid=GridSpec((n, n, n), h),
                law=law,
                options=RelaxOptions(outer_iterations=5, tolerance=1e-6),
            )

        # Never over the cap; the core sits AT the cap.
        assert np.all(result.d <= d_seed + 1e-12)
        assert float(np.max(result.d)) >= cap - 1e-6
        # KKT-optimal capped core: equality residual is a nonzero multiplier, so
        # the equality gate safe-fails rather than reporting wrong damage.
        assert result.converged is False
        assert result.constraint_stats["relinearization_capped"] == 1.0
        user_warnings = [w for w in caught if issubclass(w.category, UserWarning)]
        assert user_warnings, "an active upper bound must surface a diagnostic warning"
        # The active upper-bound set is nonempty.
        assert result.constraint_stats["upper_active_fraction"] > 0.0
        assert result.constraint_stats["seed_cap_fraction"] > 0.0


class TestFdLaplacianPeriodic:
    """The implicit path's real-space 7-point Laplacian with per-axis spacing."""

    def test_scalar_and_triplet_spacing_are_bit_identical(self) -> None:
        field = np.random.default_rng(42).standard_normal((9, 7, 5))
        np.testing.assert_array_equal(
            _fd_laplacian_periodic(field, 0.3), _fd_laplacian_periodic(field, (0.3, 0.3, 0.3))
        )

    def test_anisotropic_matches_the_exact_discrete_cosine_eigenvalue(self) -> None:
        """``cos(k i h)`` has the exact eigenvalue ``2 (cos(k h) - 1) / h**2`` on each axis."""
        shape = (12, 10, 14)
        hx, hy, hz = 0.3, 0.5, 0.2
        kx = 2.0 * np.pi * 2 / (shape[0] * hx)
        ky = 2.0 * np.pi * 3 / (shape[1] * hy)
        kz = 2.0 * np.pi * 1 / (shape[2] * hz)
        x = np.arange(shape[0])[:, None, None] * hx
        y = np.arange(shape[1])[None, :, None] * hy
        z = np.arange(shape[2])[None, None, :] * hz
        field = np.cos(kx * x) + np.cos(ky * y) + np.cos(kz * z)

        lap = _fd_laplacian_periodic(field, (hx, hy, hz))

        expected = (
            2.0 * (np.cos(kx * hx) - 1.0) / hx**2 * np.cos(kx * x)
            + 2.0 * (np.cos(ky * hy) - 1.0) / hy**2 * np.cos(ky * y)
            + 2.0 * (np.cos(kz * hz) - 1.0) / hz**2 * np.cos(kz * z)
        )
        np.testing.assert_allclose(lap, expected, rtol=1e-10, atol=1e-11)

    def test_axis_swap_equivariance(self) -> None:
        field = np.random.default_rng(17).standard_normal((7, 9, 5))
        hx, hy, hz = 0.4, 0.15, 0.6

        lap = _fd_laplacian_periodic(field, (hx, hy, hz))
        lap_swapped = _fd_laplacian_periodic(np.transpose(field, (2, 1, 0)), (hz, hy, hx))

        np.testing.assert_allclose(
            lap_swapped, np.transpose(lap, (2, 1, 0)), rtol=1e-12, atol=1e-13
        )
