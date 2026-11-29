"""Matrix-free stencil, Helmholtz and lifted-Dirichlet operators and the tisolvers field adapter.

3-D tests re-initialise Taichi (f64 CPU) because one case runs under f32 ``default_fp``.
The Laplacian constant nullspace is gauge-fixed to zero mean, as in the FFT reference.
"""

import gc
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import taichi as ti

RTOL = 1.0e-12
ATOL = 1.0e-12

# Test grid: 32^3, f64.
GRID_DIMS = (32, 32, 32)
DX = 0.25


def _init():
    """Fresh f64 CPU Taichi program per test (reset-then-allocate is arm64-safe)."""
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64)


# ---------------------------------------------------------------------------
# Numpy / FFT references for A = -∇²_h on a periodic grid
# ---------------------------------------------------------------------------


def _np_laplacian_periodic(a: np.ndarray, dx: float) -> np.ndarray:
    """Roll-based centered 7-point periodic Laplacian (the dense reference)."""
    lap = -6.0 * a
    for axis in range(a.ndim):
        lap += np.roll(a, 1, axis) + np.roll(a, -1, axis)
    return lap / dx**2


def _fft_symbol(dims: tuple[int, ...], dx: float) -> np.ndarray:
    """Fourier symbol μ(k) of ``A = -∇²_h`` (SPSD; μ(0) = 0)."""
    ks = [2.0 * np.pi * np.fft.fftfreq(n, d=1.0) for n in dims]
    grids = np.meshgrid(*ks, indexing="ij")
    mu = np.zeros(dims, dtype=np.float64)
    for kd in grids:
        mu += 2.0 - 2.0 * np.cos(kd)
    return mu / dx**2


def _fft_apply(a: np.ndarray, dims: tuple[int, ...], dx: float) -> np.ndarray:
    """Exact operator action ``A a`` via the FFT symbol."""
    mu = _fft_symbol(dims, dx)
    return np.real(np.fft.ifftn(mu * np.fft.fftn(a)))


def _fft_poisson_solve(b: np.ndarray, dims: tuple[int, ...], dx: float) -> np.ndarray:
    """Solve ``A x = b`` in Fourier space, gauge-fixed to zero mean (k=0 -> 0)."""
    mu = _fft_symbol(dims, dx)
    mu_safe = mu.copy()
    mu_safe.flat[0] = 1.0  # avoid 0/0 at the constant (nullspace) mode
    x = np.real(np.fft.ifftn(np.fft.fftn(b) / mu_safe))
    return x - x.mean()


def _manufactured(dims: tuple[int, ...]) -> np.ndarray:
    """Smooth, mean-0 field built from exact grid Fourier modes (well conditioned)."""
    ii = [np.arange(n) for n in dims]
    X, Y, Z = np.meshgrid(*ii, indexing="ij")
    nx, ny, nz = dims
    field = (
        np.sin(2 * np.pi * X / nx) * np.cos(2 * np.pi * Y / ny)
        + 0.5 * np.sin(4 * np.pi * Z / nz)
        + 0.3 * np.cos(2 * np.pi * (X + Z) / nx)
    )
    return field - field.mean()


def _rel_inf(got: np.ndarray, ref: np.ndarray) -> float:
    return float(np.max(np.abs(got - ref)) / max(np.max(np.abs(ref)), 1e-300))


class TestStencilLaplacian3DAndFieldAdapter:
    def test_operator_apply_a_vs_fft_reference(self):
        _init()
        from tipf.integrators.operators import StencilLaplacianOperator

        op = StencilLaplacianOperator(GRID_DIMS, DX)  # A = -∇²_h
        rng = np.random.default_rng(0)
        a = rng.standard_normal(GRID_DIMS)

        xf = ti.field(ti.f64, shape=GRID_DIMS)
        yf = ti.field(ti.f64, shape=GRID_DIMS)
        xf.from_numpy(a)
        op.apply_A(yf, xf)
        got = yf.to_numpy()

        # Dense (roll-based) reference — A = -Laplacian.
        dense_ref = -_np_laplacian_periodic(a, DX)
        assert _rel_inf(got, dense_ref) < 1e-10

        # FFT-symbol reference (debug/stencil_fourier.py convention: A a = ifft(μ·fft(a))).
        fft_ref = _fft_apply(a, GRID_DIMS, DX)
        assert _rel_inf(got, fft_ref) < 1e-10

    def test_adapter_round_trip_bit_exact(self):
        _init()
        from tipf.integrators.operators import FieldAdapter

        dims = (8, 12, 10)  # non-cubic to catch any axis mix-up
        adapter = FieldAdapter(dims)
        grid_in = adapter.alloc("grid_in")
        solver_buf = adapter.alloc("solver_buf")
        grid_out = adapter.alloc("grid_out")

        rng = np.random.default_rng(1)
        a = rng.standard_normal(dims)
        grid_in.from_numpy(a)

        adapter.to_solver(grid_in, solver_buf)
        adapter.from_solver(solver_buf, grid_out)

        # Bit-exact: a copy must not perturb a single f64 bit.
        assert np.array_equal(solver_buf.to_numpy(), a)
        assert np.array_equal(grid_out.to_numpy(), a)

    def test_minres_stencil_laplacian_poisson_1e10(self):
        """MINRES on the 32^3 Poisson system matches the FFT solution to 1e-10."""
        _init()
        from tipf.integrators.operators import StencilLaplacianOperator
        from tisolvers.linear import MINRESSolver

        op = StencilLaplacianOperator(GRID_DIMS, DX)  # SPSD A = -∇²_h

        # Manufactured RHS: b = A·x_exact is machine-consistent (mean 0).
        x_exact = _manufactured(GRID_DIMS)
        xf = ti.field(ti.f64, shape=GRID_DIMS)
        bf = ti.field(ti.f64, shape=GRID_DIMS)
        xf.from_numpy(x_exact)
        op.apply_A(bf, xf)
        b = bf.to_numpy()
        b -= b.mean()  # project onto range(A) ⟂ nullspace (gauge consistency)
        assert abs(b.mean()) < 1e-12
        bf.from_numpy(b)

        # FFT reference solution (same gauge: mean 0).
        x_fft = _fft_poisson_solve(b, GRID_DIMS, DX)

        solver = MINRESSolver(layout=op.layout(), dtype=ti.f64)
        solver.set_operator(op.apply_A)
        x_sol = ti.field(ti.f64, shape=GRID_DIMS)
        status, _iters, residual = solver.solve(bf, x_sol, rtol=1e-12, atol=1e-14, maxiter=4000)
        assert status == 0, f"MINRES did not converge (status={status}, res={residual})"

        xm = x_sol.to_numpy()
        xm -= xm.mean()  # gauge-fix the nullspace component

        # MINRES solution matches the FFT reference to rtol=1e-10.
        assert _rel_inf(xm, x_fft) < 1e-10
        # Sanity: it also recovers the manufactured solution.
        assert _rel_inf(xm, x_exact) < 1e-10

    def test_scalar_layout_matches_operator_layout(self):
        _init()
        from tipf.integrators.operators import StencilLaplacianOperator, scalar_layout

        lay = scalar_layout(GRID_DIMS)
        assert (lay.ndim, lay.dims, lay.kind) == (3, GRID_DIMS, "scalar")
        assert lay.total_dof() == 32 * 32 * 32
        assert StencilLaplacianOperator(GRID_DIMS, DX).layout().dims == GRID_DIMS

    def test_operator_rejects_non_3d_and_wrong_stencil(self):
        """2-D dims and every stencil width other than 3 are rejected at construction."""
        _init()
        from tipf.integrators.operators import StencilLaplacianOperator

        with pytest.raises(ValueError):
            StencilLaplacianOperator((16, 16), DX)  # 2-D not wrapped here
        # Every non-3 width (even AND odd) is rejected — not merely even widths.
        for bad in (1, 2, 4, 5, 7, 9):
            with pytest.raises(ValueError):
                StencilLaplacianOperator(GRID_DIMS, DX, stencil=bad)
        # The one supported width constructs fine.
        assert StencilLaplacianOperator(GRID_DIMS, DX, stencil=3).stencil == 3
        with pytest.raises(NotImplementedError, match=r"3-D.*Neumann"):
            StencilLaplacianOperator(GRID_DIMS, DX, bc="neumann")

    def test_apply_a_rejects_aliased_buffers(self):
        """In-place ``apply_A(x, x)`` would race; it raises ValueError (survives ``-O``)."""
        _init()
        from tipf.integrators.operators import StencilLaplacianOperator

        op = StencilLaplacianOperator((8, 8, 8), DX)
        xf = ti.field(ti.f64, shape=(8, 8, 8))
        with pytest.raises(ValueError):
            op.apply_A(xf, xf)  # y is x -> rejected before the kernel launches

    def test_apply_a_rejects_dtype_mismatch(self):
        _init()
        from tipf.integrators.operators import StencilLaplacianOperator

        dims = (8, 8, 8)
        op = StencilLaplacianOperator(dims, DX, dtype=ti.f64)
        f32a = ti.field(ti.f32, shape=dims)
        f32b = ti.field(ti.f32, shape=dims)
        f64 = ti.field(ti.f64, shape=dims)
        with pytest.raises(ValueError):
            op.apply_A(f32a, f32b)  # both f32
        with pytest.raises(ValueError):
            op.apply_A(f64, f32b)  # x is f32
        with pytest.raises(ValueError):
            op.apply_A(f32a, f64)  # y is f32

    def test_apply_a_computes_in_f64_under_f32_default_fp(self):
        """dx = 0.1 is not f32-exact: an f32-materialised coefficient would miss 1e-10 by ~3e-8."""
        gc.collect()
        ti.init(arch=ti.cpu, default_fp=ti.f32)
        from tipf.integrators.operators import StencilLaplacianOperator

        dims = (16, 16, 16)
        dx = 0.1  # non-f32-exact — the value that exposes the demotion trap
        op = StencilLaplacianOperator(dims, dx, dtype=ti.f64)
        rng = np.random.default_rng(3)
        a = rng.standard_normal(dims)
        xf = ti.field(ti.f64, shape=dims)
        yf = ti.field(ti.f64, shape=dims)
        xf.from_numpy(a)
        op.apply_A(yf, xf)
        ref = -_np_laplacian_periodic(a, dx)  # f64 numpy reference
        # f64 typed-arg compute: matches the f64 reference tightly despite f32 default_fp.
        assert _rel_inf(yf.to_numpy(), ref) < 1e-10

    def test_field_adapter_rejects_shape_scalar_and_dtype(self):
        _init()
        from tipf.integrators.operators import FieldAdapter

        dims = (8, 8, 8)
        adapter = FieldAdapter(dims)  # f64
        good = adapter.alloc("good")

        wrong_shape = ti.field(ti.f64, shape=(8, 8, 7))
        with pytest.raises(ValueError):
            adapter.to_solver(wrong_shape, good)
        with pytest.raises(ValueError):
            adapter.from_solver(good, wrong_shape)

        vector_field = ti.Vector.field(3, ti.f64, shape=dims)
        with pytest.raises(ValueError):
            adapter.to_solver(vector_field, good)

        # dtype mismatch: an f32 field against the f64 adapter -> silent cast if
        # unchecked -> must be rejected.
        f32_field = ti.field(ti.f32, shape=dims)
        with pytest.raises(ValueError):
            adapter.to_solver(f32_field, good)
        with pytest.raises(ValueError):
            adapter.from_solver(good, f32_field)


# ---------------------------------------------------------------------------
# 2-D boundary policies and the Helmholtz shift
# ---------------------------------------------------------------------------


def _laplacian_periodic_2d(a: np.ndarray, dx: float) -> np.ndarray:
    lap = -4.0 * a
    for axis in range(2):
        lap += np.roll(a, 1, axis) + np.roll(a, -1, axis)
    return lap / dx**2


def _laplacian_neumann_2d(a: np.ndarray, dx: float) -> np.ndarray:
    padded = np.pad(a, 1, mode="edge")
    return (
        padded[:-2, 1:-1] + padded[2:, 1:-1] + padded[1:-1, :-2] + padded[1:-1, 2:] - 4.0 * a
    ) / dx**2


def _apply(operator: Any, values: np.ndarray) -> np.ndarray:
    x = ti.field(ti.f64, shape=values.shape)
    y = ti.field(ti.f64, shape=values.shape)
    x.from_numpy(np.asarray(values, dtype=np.float64))
    operator.apply_A(y, x)
    return y.to_numpy()


def test_2d_default_bc_is_periodic_roll_reference(taichi_initialized: Any):
    from tipf.integrators.operators import StencilLaplacianOperator2D

    values = np.arange(20, dtype=np.float64).reshape(5, 4) ** 2 + np.arange(4)
    operator = StencilLaplacianOperator2D(values.shape, 0.75, sign=1.0)

    np.testing.assert_allclose(
        _apply(operator, values), _laplacian_periodic_2d(values, 0.75), rtol=RTOL, atol=ATOL
    )
    assert operator.bc == "periodic"


def test_2d_neumann_matches_clamp_reference(taichi_initialized: Any):
    from tipf.integrators.operators import StencilLaplacianOperator2D

    values = np.array(
        [[0.0, 2.0, 5.0, 11.0], [1.0, 3.0, 8.0, 13.0], [4.0, 9.0, 10.0, 17.0]],
        dtype=np.float64,
    )
    operator = StencilLaplacianOperator2D(values.shape, 0.4, sign=1.0, bc="NEUMANN")

    np.testing.assert_allclose(
        _apply(operator, values), _laplacian_neumann_2d(values, 0.4), rtol=RTOL, atol=ATOL
    )
    assert operator.bc == "neumann"


@pytest.mark.parametrize("bc", ["periodic", "neumann"])
def test_constant_field_is_in_nullspace(taichi_initialized: Any, bc: str):
    from tipf.integrators.operators import StencilLaplacianOperator2D

    values = np.full((6, 5), 3.25, dtype=np.float64)
    operator = StencilLaplacianOperator2D(values.shape, 0.3, bc=bc)
    np.testing.assert_allclose(_apply(operator, values), 0.0, rtol=RTOL, atol=ATOL)


def test_neumann_negative_laplacian_is_symmetric_and_spsd(taichi_initialized: Any):
    from tipf.integrators.operators import StencilLaplacianOperator2D

    rng = np.random.default_rng(669)
    x = rng.normal(size=(7, 5))
    y = rng.normal(size=(7, 5))
    operator = StencilLaplacianOperator2D(x.shape, 0.6, bc="neumann")
    ax = _apply(operator, x)
    ay = _apply(operator, y)

    np.testing.assert_allclose(np.vdot(x, ay), np.vdot(ax, y), rtol=RTOL, atol=ATOL)
    assert float(np.vdot(x, ax)) >= -ATOL


@pytest.mark.parametrize("bc", ["periodic", "neumann"])
def test_helmholtz_inherits_bc_and_matches_shifted_operator(taichi_initialized: Any, bc: str):
    from tipf.integrators.operators import HelmholtzOperator, StencilLaplacianOperator2D

    values = np.random.default_rng(42).normal(size=(5, 6))
    coeff = 0.125
    lap = StencilLaplacianOperator2D(values.shape, 0.8, bc=bc)
    helmholtz = HelmholtzOperator(lap, coeff=coeff)

    expected = values + coeff * _apply(lap, values)
    np.testing.assert_allclose(_apply(helmholtz, values), expected, rtol=RTOL, atol=ATOL)
    assert helmholtz.bc == bc


def test_helmholtz_rejects_negative_initial_coefficient(taichi_initialized: Any):
    from tipf.integrators.operators import HelmholtzOperator, StencilLaplacianOperator2D

    lap = StencilLaplacianOperator2D((4, 3), 1.0, bc="neumann")
    with pytest.raises(ValueError, match=r"coeff must be >= 0.*SPD"):
        HelmholtzOperator(lap, coeff=-1.0e-3)


@pytest.mark.parametrize("operator_name,dims", [("2d", (4, 3)), ("3d", (3, 3, 3))])
def test_invalid_bc_fails_before_field_allocation(
    taichi_initialized: Any, operator_name: str, dims: tuple[int, ...]
):
    from tipf.integrators.operators import StencilLaplacianOperator, StencilLaplacianOperator2D

    cls = StencilLaplacianOperator2D if operator_name == "2d" else StencilLaplacianOperator
    with pytest.raises(ValueError, match=r"periodic.*neumann"):
        cls(dims, 1.0, bc="dirichlet")


# ---------------------------------------------------------------------------
# Lifted Dirichlet operator (identity rows on prescribed voxels)
# ---------------------------------------------------------------------------


def _projector(mask) -> Callable[[Any, Any], None]:
    @ti.kernel
    def project(source: ti.template(), destination: ti.template()):
        for index in ti.grouped(source):
            destination[index] = source[index] * mask[index]

    return project


def _mixed_mask(dims: tuple[int, ...]) -> np.ndarray:
    mask = np.ones(dims, dtype=np.int32)
    mask[0, ...] = 0
    mask[..., -1] = 0
    if len(dims) == 3:
        mask[:, 0, :] = 0
    return mask


def _build_lifted(dims: tuple[int, ...]):
    from tipf.integrators.operators import (
        HelmholtzOperator,
        LiftedDirichletOperator,
        StencilLaplacianOperator,
        StencilLaplacianOperator2D,
    )

    laplacian_type = StencilLaplacianOperator2D if len(dims) == 2 else StencilLaplacianOperator
    base = HelmholtzOperator(laplacian_type(dims, 0.7, dtype=ti.f64), coeff=0.35)
    mask = ti.field(dtype=ti.int32, shape=dims)
    mask.from_numpy(_mixed_mask(dims))
    lifted = LiftedDirichletOperator(
        base,
        _projector(mask),
        lambda correction, destination: destination.copy_from(correction),
        object(),
    )
    return lifted, base


@pytest.mark.taichi
def test_lifted_operator_algebra(skip_if_no_taichi):
    """Boundary rows are identity and free rows equal the projected base action."""
    dims = (5, 4)
    lifted, base = _build_lifted(dims)
    values = np.arange(np.prod(dims), dtype=np.float64).reshape(dims) / 7.0 - 0.8
    mask = _mixed_mask(dims).astype(np.float64)

    actual = _apply(lifted, values)
    expected = mask * _apply(base, values * mask) + (1.0 - mask) * values

    np.testing.assert_allclose(actual, expected, rtol=2.0e-13, atol=2.0e-13)
    np.testing.assert_array_equal(actual[mask == 0.0], values[mask == 0.0])


@pytest.mark.taichi
@pytest.mark.parametrize("dims", [(5, 4), (4, 3, 5)])
def test_lifted_operator_preserves_symmetry(skip_if_no_taichi, dims):
    lifted, _ = _build_lifted(dims)
    rng = np.random.default_rng(14072026 + len(dims))
    x = rng.normal(size=dims)
    z = rng.normal(size=dims)

    np.testing.assert_allclose(
        np.vdot(x, _apply(lifted, z)), np.vdot(_apply(lifted, x), z), rtol=2.0e-12, atol=2.0e-12
    )


@pytest.mark.taichi
def test_lifted_operator_reuses_scratch_and_rejects_aliasing(skip_if_no_taichi):
    dims = (5, 4)
    lifted, _ = _build_lifted(dims)
    x_free = lifted._x_free
    base_output = lifted._base_output

    first = _apply(lifted, np.ones(dims, dtype=np.float64))
    second = _apply(lifted, np.full(dims, 2.0, dtype=np.float64))

    assert lifted._x_free is x_free
    assert lifted._base_output is base_output
    assert x_free is not base_output
    assert set(lifted.floating_fields().values()) == {x_free, base_output}
    assert all(field.dtype == ti.f64 for field in lifted.floating_fields().values())
    assert not np.array_equal(first, second)

    with pytest.raises(ValueError, match="distinct output/input"):
        lifted.apply_A(x_free, x_free)
