"""``IMEXIntegrator``: implicit stiff diffusion through tisolvers, explicit reaction.

Scheme ``(I + dt*M*C*(-lap_h)) phi^{n+1} = phi^n + dt*M*[R + A]``: exact mode decay,
super-CFL stability, small-dt convergence to forward Euler, and the operators it composes.
Each test re-initialises Taichi so it allocates into a fresh program.
"""

import gc

import numpy as np
import pytest
import taichi as ti


def _init():
    """Fresh f64 CPU Taichi program per test (reset-then-allocate is arm64-safe)."""
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64)


def _np_lap2d(a: np.ndarray, dx: float) -> np.ndarray:
    """Centered 5-point periodic Laplacian (dense reference)."""
    lap = -4.0 * a
    for axis in range(2):
        lap += np.roll(a, 1, axis) + np.roll(a, -1, axis)
    return lap / dx**2


def _np_lap2d_neumann(a: np.ndarray, dx: float) -> np.ndarray:
    padded = np.pad(a, 1, mode="edge")
    return (
        padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:] - 4.0 * a
    ) / dx**2


def _disc_eig_2d(m: int, dims: tuple[int, int], dx: float) -> float:
    """Eigenvalue of ``A = -∇²_h`` for the mode ``cos(2π m x / Nx)`` (const in y)."""
    nx = dims[0]
    return (4.0 / dx**2) * np.sin(np.pi * m / nx) ** 2


def _allen_cahn_energy(a: np.ndarray, dx: float, C: float, W: float) -> float:
    """Free energy ``F = Σ[ (C/2)|∇φ|² + W·¼(φ²-1)² ]·dV`` (periodic, dV = dx²)."""
    gx = (np.roll(a, -1, 0) - a) / dx
    gy = (np.roll(a, -1, 1) - a) / dx
    density = 0.5 * C * (gx**2 + gy**2) + W * 0.25 * (a**2 - 1.0) ** 2
    return float(np.sum(density) * dx**2)


class TestIMEXIntegrator:
    """Scheme correctness, super-CFL stability, and fail-loud guards."""

    def test_1d_splitting_vs_exponential_decay(self, bound_scalar_plan):
        """A single Fourier mode under pure implicit diffusion decays
        monotonically and matches the analytic ``exp(-D·λ·T)`` of that
        discrete mode to rtol=1e-5 at small dt."""
        _init()
        from tipf.integrators import IMEXIntegrator

        # A single Fourier mode along x (constant in y) reduces the 2-D operator to
        # the 1-D heat equation for that mode: pure implicit diffusion is backward
        # Euler in time, which -> exact exp(-D·λ·t) as dt -> 0.
        dims = (32, 4)
        dx = 1.0
        D = 1.0  # stiff diffusivity M·C (M=1)
        m = 4  # wavelengths across x
        lam = _disc_eig_2d(m, dims, dx)

        a = 1.0e-4  # per-step decay exponent dt·D·λ (small => BE ≈ exp)
        dt = a / (D * lam)
        n = round(0.05 / a)  # so D·λ·T ≈ 0.05 (observable ~5% decay)
        T = n * dt

        ii = np.arange(dims[0])[:, None]
        mode = np.cos(2.0 * np.pi * m * ii / dims[0]) * np.ones((1, dims[1]))
        mode = mode.astype(np.float64)

        integ = IMEXIntegrator(
            dims,
            dx,
            boundary_plan=bound_scalar_plan(dims)[0],
            stiff_coeff=D,
            solver="minres",
            rtol=1e-12,
            maxiter=500,
        )
        phi = ti.field(ti.f64, shape=dims)
        phi.from_numpy(mode.copy())

        prev_amp = 1.0
        for _ in range(n):
            integ.step(phi, None, dt)  # rhs None => pure implicit diffusion
            assert integ.last_result.converged
            amp = float(np.mean(phi.to_numpy() * mode) / np.mean(mode * mode))
            assert amp < prev_amp  # monotone DECAY (sign of the operator is right)
            prev_amp = amp

        amp = float(np.mean(phi.to_numpy() * mode) / np.mean(mode * mode))
        exact = float(np.exp(-D * lam * T))
        assert amp < 1.0  # decayed, did not grow
        assert abs(amp / exact - 1.0) < 1e-5  # matches analytic exponential decay

    def test_cfl_violation_stability_20x(self, bound_scalar_plan):
        """At dt = 20x the explicit diffusion CFL the IMEX run stays finite
        over 500 steps with non-increasing, bounded free energy and a small
        bounded Krylov cost per step, while explicit forward-Euler diverges."""
        _init()
        from tipf.integrators import IMEXIntegrator

        # 32x16 2-D grid in non-dimensional units (dx=1, stiff diffusivity D=1):
        # the CFL-beating conclusion scales with dx²/D, so the demonstration is
        # unit-invariant. Reaction is a mild explicit double well (kept
        # non-stiff so the reaction stays explicit-stable at 20x the diffusion
        # CFL — the IMEX design point). BC is the operator's periodic default;
        # the homogeneous-Neumann operator path is covered separately.
        dims = (32, 16)
        dx = 1.0
        D = 1.0
        W = 0.1  # well strength; dt·W = 0.5 < 1 keeps the explicit reaction stable
        ndim = 2

        cfl = dx**2 / (2 * ndim * D)  # explicit diffusion CFL
        dt = 20.0 * cfl  # 20x beyond the explicit limit

        xs = np.arange(dims[0])[:, None]
        ys = np.arange(dims[1])[None, :]
        rng = np.random.default_rng(0)
        # tanh interface + broadband noise + a checkerboard to excite the highest
        # (most unstable-for-explicit) grid mode.
        phi0 = np.tanh((xs - dims[0] / 2) / 2.0) * np.ones_like(ys)
        phi0 = phi0 + 0.15 * rng.standard_normal(dims)
        phi0 = phi0 + 0.05 * (((xs + ys) % 2) * 2 - 1)
        phi0 = phi0.astype(np.float64)

        integ = IMEXIntegrator(
            dims,
            dx,
            boundary_plan=bound_scalar_plan(dims)[0],
            stiff_coeff=D,
            solver="minres",
            rtol=1e-10,
            maxiter=500,
        )
        phi = ti.field(ti.f64, shape=dims)
        phi.from_numpy(phi0.copy())
        rate = ti.field(ti.f64, shape=dims)

        @ti.kernel
        def _fill_rate(state: ti.template(), out: ti.template(), w: ti.f64):
            for I in ti.grouped(state):
                p = state[I]
                out[I] = -w * (p * p * p - p)  # M·R = -W g'(φ), g=¼(φ²-1)², M=1

        def rhs(state):
            _fill_rate(state, rate, W)
            return rate

        e0 = _allen_cahn_energy(phi0, dx, D, W)
        energies = [e0]
        iters = []
        n_steps = 500
        for k in range(n_steps):
            integ.step(phi, rhs, dt)
            assert integ.last_result.converged, integ.last_result
            iters.append(integ.last_result.linear_iters)
            if (k + 1) % 50 == 0:
                arr = phi.to_numpy()
                assert np.all(np.isfinite(arr)), f"non-finite φ at step {k + 1}"
                e = _allen_cahn_energy(arr, dx, D, W)
                assert np.isfinite(e)
                # Bounded: energy never exceeds its initial value (gradient flow).
                assert e <= e0 * (1.0 + 1e-6) + 1e-12, f"energy grew at step {k + 1}: {e} > {e0}"
                energies.append(e)

        final = phi.to_numpy()
        assert np.all(np.isfinite(final))  # no NaN / Inf over 500 steps
        assert np.max(np.abs(final)) < 5.0  # φ stays bounded
        # Non-increasing within tolerance (semi-implicit gradient-flow energy law).
        for i in range(len(energies) - 1):
            assert energies[i + 1] <= energies[i] * (1.0 + 1e-6) + 1e-12
        assert energies[-1] < e0  # net relaxation actually happened

        # Cost model: the implicit substep costs only a small, bounded number of
        # Krylov iterations per step (iters ~ O(√(1 + dt·D·λ_max))), and never
        # hits the iteration cap.
        assert max(iters) < 500
        assert float(np.mean(iters)) < 50.0

        # Control: explicit forward-Euler diffusion at the SAME dt is genuinely
        # unstable (proves 20x CFL is beyond the explicit limit, not merely at it).
        pe = phi0.copy()
        blew_up = False
        for _ in range(30):
            pe = pe + dt * D * _np_lap2d(pe, dx)
            if not np.all(np.isfinite(pe)) or np.max(np.abs(pe)) > 1e6:
                blew_up = True
                break
        assert blew_up, "explicit forward-Euler should diverge at 20x the CFL"

    def test_converges_to_explicit_at_cfl(self, bound_scalar_plan):
        """At a matched dt deep below the explicit CFL, pure-diffusion IMEX
        matches explicit forward-Euler to rtol=1e-5."""
        _init()
        from tipf.integrators import IMEXIntegrator

        dims = (32, 16)
        dx = 1.0
        D = 1.0
        ndim = 2
        cfl = dx**2 / (2 * ndim * D)

        # Smooth, low-frequency field (no high-frequency content) so explicit
        # forward-Euler is accurate and stable at a matched small dt well below CFL.
        xs = np.arange(dims[0])[:, None] / dims[0]
        ys = np.arange(dims[1])[None, :] / dims[1]
        phi0 = np.sin(2 * np.pi * xs) * np.cos(2 * np.pi * ys) + 0.4 * np.cos(2 * np.pi * 2 * xs)
        phi0 = (phi0 - phi0.mean()).astype(np.float64)

        dt = 0.0008  # matched small dt (dt/CFL ≈ 3.2e-3, deep in the stable regime)
        n = 200

        integ = IMEXIntegrator(
            dims,
            dx,
            boundary_plan=bound_scalar_plan(dims)[0],
            stiff_coeff=D,
            solver="minres",
            rtol=1e-12,
            maxiter=500,
        )
        phi = ti.field(ti.f64, shape=dims)
        phi.from_numpy(phi0.copy())
        for _ in range(n):
            integ.step(phi, None, dt)  # pure diffusion isolates the scheme difference
            assert integ.last_result.converged
        imex = phi.to_numpy()

        # Explicit forward-Euler diffusion at the SAME dt.
        pe = phi0.copy()
        for _ in range(n):
            pe = pe + dt * D * _np_lap2d(pe, dx)

        rel = float(np.max(np.abs(imex - pe)) / np.max(np.abs(pe)))
        assert dt < cfl  # genuinely below the explicit CFL
        assert rel < 1e-5, f"IMEX did not converge to explicit at small dt: rel={rel}"

    def test_neumann_step_matches_dense_helmholtz_solve(self, bound_scalar_plan):
        _init()
        from tipf.integrators import IMEXIntegrator

        dims = (5, 4)
        dx, diffusivity, dt = 0.7, 0.35, 0.2
        phi0 = np.arange(np.prod(dims), dtype=np.float64).reshape(dims) ** 1.5
        phi0[:, -1] += 17.0  # opposite edges differ: periodic and Neumann discriminate

        bound, phi = bound_scalar_plan(dims, "neumann")
        phi.from_numpy(phi0.copy())
        integ = IMEXIntegrator(
            dims,
            dx,
            stiff_coeff=diffusivity,
            boundary_plan=bound,
            solver="minres",
            rtol=1.0e-12,
            atol=1.0e-14,
            maxiter=500,
        )
        integ.step(phi, None, dt)

        n = int(np.prod(dims))
        neg_lap = np.empty((n, n))
        for column in range(n):
            basis = np.zeros(dims)
            basis.flat[column] = 1.0
            neg_lap[:, column] = (-_np_lap2d_neumann(basis, dx)).ravel()
        expected = np.linalg.solve(np.eye(n) + dt * diffusivity * neg_lap, phi0.ravel())
        assert integ.last_result.converged
        assert integ.last_result.linear_iters > 0
        np.testing.assert_allclose(phi.to_numpy(), expected.reshape(dims), rtol=1e-9, atol=1e-9)

    def test_3d_imex_step_wiring_smoke(self, bound_scalar_plan):
        """The ``len(dims) == 3`` branch (3-D ``StencilLaplacianOperator``)
        drives ``IMEXIntegrator.step`` end-to-end: a few super-CFL steps on
        8x8x8 with a mild explicit reaction stay finite and record a genuine
        (>= 1-iter) linear solve."""
        _init()
        from tipf.integrators import IMEXIntegrator

        dims = (8, 8, 8)
        dx = 1.0
        D = 1.0
        W = 0.1
        ndim = 3
        cfl = dx**2 / (2 * ndim * D)
        dt = 20.0 * cfl  # also beyond the 3-D explicit CFL

        rng = np.random.default_rng(11)
        phi0 = (0.3 * rng.standard_normal(dims)).astype(np.float64)
        integ = IMEXIntegrator(
            dims,
            dx,
            boundary_plan=bound_scalar_plan(dims)[0],
            stiff_coeff=D,
            solver="minres",
            rtol=1e-10,
            maxiter=500,
        )
        phi = ti.field(ti.f64, shape=dims)
        phi.from_numpy(phi0.copy())
        rate = ti.field(ti.f64, shape=dims)

        @ti.kernel
        def _fill_rate(state: ti.template(), out: ti.template(), w: ti.f64):
            for I in ti.grouped(state):
                p = state[I]
                out[I] = -w * (p * p * p - p)

        def rhs(state):
            _fill_rate(state, rate, W)
            return rate

        for _ in range(5):
            integ.step(phi, rhs, dt)
            assert integ.last_result.converged
            assert integ.last_result.linear_iters >= 1  # a genuine 3-D solve happened

        arr = phi.to_numpy()
        assert np.all(np.isfinite(arr))  # no NaN / Inf on the 3-D path
        assert np.max(np.abs(arr)) < 5.0  # state stays bounded

    def test_operators_2d_and_helmholtz_vs_reference(self):
        """The 2-D scalar Laplacian (default ``A = -∇²_h``) and the composed
        SPD Helmholtz operator ``I + coeff·A`` match dense numpy references to
        f64 precision on a non-square grid."""
        _init()
        from tipf.integrators.operators import HelmholtzOperator, StencilLaplacianOperator2D

        dims = (16, 12)  # non-square to catch an axis mix-up
        dx = 0.3
        op = StencilLaplacianOperator2D(dims, dx)  # A = -∇²_h
        rng = np.random.default_rng(2)
        a = rng.standard_normal(dims)
        xf = ti.field(ti.f64, shape=dims)
        yf = ti.field(ti.f64, shape=dims)
        xf.from_numpy(a)

        op.apply_A(yf, xf)
        a_ref = -_np_lap2d(a, dx)
        assert np.max(np.abs(yf.to_numpy() - a_ref)) / np.max(np.abs(a_ref)) < 1e-12

        coeff = 0.7
        H = HelmholtzOperator(op)
        H.set_coeff(coeff)
        H.apply_A(yf, xf)
        h_ref = a + coeff * a_ref  # (I + coeff·A) x
        assert np.max(np.abs(yf.to_numpy() - h_ref)) / np.max(np.abs(h_ref)) < 1e-12

    def test_step_records_solve_diagnostics(self, bound_scalar_plan):
        _init()
        from tipf.integrators import IMEXIntegrator, IMEXStepResult

        dims = (16, 16)
        integ = IMEXIntegrator(
            dims,
            1.0,
            boundary_plan=bound_scalar_plan(dims)[0],
            stiff_coeff=1.0,
            solver="minres",
            rtol=1e-10,
        )
        assert integ.last_result is None  # nothing before the first step

        rng = np.random.default_rng(5)
        phi0 = rng.standard_normal(dims)
        phi = ti.field(ti.f64, shape=dims)
        phi.from_numpy(phi0)
        integ.step(phi, None, dt=3.0)

        res = integ.last_result
        assert isinstance(res, IMEXStepResult)
        assert res.converged and res.linear_status == 0
        assert res.linear_iters >= 1  # a genuine (non-trivial) Krylov solve
        assert res.linear_residual >= 0.0
        assert res.dt == 3.0
        # The residual is absolute; its denominator is ||b|| (here b = phi^n, no forcing).
        assert res.absolute_residual == res.linear_residual
        assert res.rhs_norm == pytest.approx(np.linalg.norm(phi0), rel=1e-12)
        assert res.relative_residual == pytest.approx(res.linear_residual / res.rhs_norm)
        assert res.relative_residual <= 1e-10

    def test_zero_rhs_has_no_relative_residual(self, bound_scalar_plan):
        _init()
        from tipf.integrators import IMEXIntegrator

        dims = (8, 8)
        integ = IMEXIntegrator(dims, 1.0, boundary_plan=bound_scalar_plan(dims)[0], stiff_coeff=1.0)
        phi = ti.field(ti.f64, shape=dims)
        integ.step(phi, None, dt=1.0)
        res = integ.last_result
        assert res.converged and res.linear_iters == 0
        assert res.linear_residual == 0.0 and res.rhs_norm == 0.0
        assert res.relative_residual is None

    def test_operator_reads_the_plans_compiled_map(self, bound_scalar_plan):
        """The Laplacian uses the boundary plan's map; no periodic map of its own is built."""
        _init()
        from tipf.grid.neighbor_map import NeighborMap2D
        from tipf.integrators import IMEXIntegrator

        dims = (8, 6)
        bound = bound_scalar_plan(dims)[0]
        built = []
        original = NeighborMap2D.__init__

        def recording_init(self, *args, **kwargs):
            built.append(args)
            original(self, *args, **kwargs)

        NeighborMap2D.__init__ = recording_init
        try:
            integ = IMEXIntegrator(dims, 1.0, boundary_plan=bound, stiff_coeff=1.0)
        finally:
            NeighborMap2D.__init__ = original
        assert integ._lap.neighbor_map is bound.neighbor_map("phis")
        assert built == []

    @pytest.mark.parametrize(
        ("solver", "solver_class"), [("gmres", "GMRESSolver"), ("fgmres", "FGMRESSolver")]
    )
    def test_alternative_krylov_backends_converge(self, bound_scalar_plan, solver, solver_class):
        _init()
        from tipf.integrators import IMEXIntegrator

        dims = (16, 16)
        integ = IMEXIntegrator(
            dims,
            1.0,
            boundary_plan=bound_scalar_plan(dims)[0],
            stiff_coeff=1.0,
            solver=solver,
            rtol=1e-10,
            maxiter=500,
        )
        assert integ.solver_kind == solver
        assert type(integ._solver).__name__ == solver_class
        phi = ti.field(ti.f64, shape=dims)
        phi.from_numpy(np.random.default_rng(9).standard_normal(dims))
        integ.step(phi, None, dt=5.0)
        assert integ.last_result.converged

    def test_integrator_input_guards(self, bound_scalar_plan):
        """Bad rank, solver name, stiff_coeff, boundary_plan, dt or field fail loud."""
        _init()
        from tipf.integrators import IMEXIntegrator

        with pytest.raises(ValueError):
            IMEXIntegrator(
                (8,), 1.0, boundary_plan=bound_scalar_plan((8, 8))[0], stiff_coeff=1.0
            )  # 1-D unsupported
        with pytest.raises(ValueError):
            IMEXIntegrator(
                (4, 4, 4, 4), 1.0, boundary_plan=bound_scalar_plan((8, 8))[0], stiff_coeff=1.0
            )  # 4-D unsupported
        with pytest.raises(ValueError):
            IMEXIntegrator(
                (8, 8),
                1.0,
                boundary_plan=bound_scalar_plan((8, 8))[0],
                stiff_coeff=1.0,
                solver="cg",
            )  # not wired
        with pytest.raises(ValueError):
            IMEXIntegrator(
                (8, 8), 1.0, boundary_plan=bound_scalar_plan((8, 8))[0], stiff_coeff=-1.0
            )  # negative diffusivity

        with pytest.raises(TypeError, match="requires boundary_plan"):
            IMEXIntegrator((8, 8), 1.0, boundary_plan=None, stiff_coeff=1.0)  # no plan
        with pytest.raises(TypeError):
            IMEXIntegrator((8, 8), 1.0, stiff_coeff=1.0, bc="periodic")  # string path removed

        integ = IMEXIntegrator(
            (8, 8), 1.0, boundary_plan=bound_scalar_plan((8, 8))[0], stiff_coeff=1.0
        )
        with pytest.raises(NotImplementedError):
            integ.apply_inline(0.0, 0.0, 0.1)  # the implicit substep is a global solve
        good = ti.field(ti.f64, shape=(8, 8))
        with pytest.raises(ValueError):
            integ.step(good, None, dt=0.0)  # dt must be > 0
        with pytest.raises(ValueError):
            integ.step(ti.field(ti.f64, shape=(8, 7)), None, dt=1.0)  # wrong shape
        with pytest.raises(ValueError):
            integ.step(ti.Vector.field(2, ti.f64, shape=(8, 8)), None, dt=1.0)  # non-scalar
        with pytest.raises(ValueError):
            integ.step(ti.field(ti.f32, shape=(8, 8)), None, dt=1.0)  # dtype mismatch

    def test_operator_2d_and_helmholtz_guards(self):
        """The 2-D operator rejects 3-D dims, wrong stencil width, aliased
        buffers, and dtype mismatch; the Helmholtz operator rejects a
        non-``A=-∇²`` (wrong sign) wrapped operator and a negative
        coefficient."""
        _init()
        from tipf.integrators.operators import HelmholtzOperator, StencilLaplacianOperator2D

        with pytest.raises(ValueError):
            StencilLaplacianOperator2D((8, 8, 8), 1.0)  # 3-D not wrapped here
        for bad in (1, 2, 4, 5):
            with pytest.raises(ValueError):
                StencilLaplacianOperator2D((8, 8), 1.0, stencil=bad)

        op = StencilLaplacianOperator2D((8, 8), 1.0)
        xf = ti.field(ti.f64, shape=(8, 8))
        with pytest.raises(ValueError):
            op.apply_A(xf, xf)  # aliased buffers
        f32 = ti.field(ti.f32, shape=(8, 8))
        with pytest.raises(ValueError):
            op.apply_A(ti.field(ti.f64, shape=(8, 8)), f32)  # dtype mismatch

        # Helmholtz demands an A = -∇² operator (sign = -1) for SPD-ness.
        plus_lap = StencilLaplacianOperator2D((8, 8), 1.0, sign=1.0)
        with pytest.raises(ValueError):
            HelmholtzOperator(plus_lap)
        H = HelmholtzOperator(op)
        with pytest.raises(ValueError):
            H.set_coeff(-1.0)  # coeff must be >= 0 for SPD
