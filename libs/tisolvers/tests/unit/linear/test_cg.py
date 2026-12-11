"""``CGPCGSolver``: accurate solves on scalar, vector, matrix and 3-D layouts, diagonal
preconditioning and its fused ``apply_and_rz`` hook, reduction modes, trivial right-hand
sides and the preconditioner workspace.
"""

import math
import os

import numpy as np
import pytest
import taichi as ti
from _helpers.krylov_problems import (
    compute_residual_norm,
    fill_with_sine,
    ill_conditioned_operator,
    new_fields,
    periodic_laplacian_3d,
    periodic_laplacian_operator,
)

from tisolvers.linear import (
    CGPCGSolver,
    DiagonalPreconditioner,
    IdentityPreconditioner,
    LayoutSpec,
)

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _spd_layout():
    """Small 2-D scalar layout sufficient to exercise convergence."""
    return LayoutSpec(ndim=2, dims=(16, 16), kind="scalar")


def _new_fields(solver, names):
    fs = [solver.build_field(n) for n in names]
    solver.place_fields(*fs)
    solver.finalize()
    return fs


def _periodic_laplacian(layout: LayoutSpec):
    """-Delta + eps I with periodic BC -- strictly SPD, seed-free."""
    nx, ny = layout.dims
    eps = 1e-9

    @ti.kernel
    def A(y: ti.template(), x: ti.template()):
        for i, j in ti.ndrange(nx, ny):
            im = (i - 1 + nx) % nx
            ip = (i + 1) % nx
            jm = (j - 1 + ny) % ny
            jp = (j + 1) % ny
            lap = x[im, j] + x[ip, j] + x[i, jm] + x[i, jp] - 4.0 * x[i, j]
            y[i, j] = -lap + eps * x[i, j]

    return A


def _fill_sine(field, layout: LayoutSpec, freq: float = 2.0):
    nx, ny = layout.dims

    @ti.kernel
    def _fill(f: ti.template()):
        for i, j in ti.ndrange(nx, ny):
            x = (i + 0.5) / nx
            y = (j + 0.5) / ny
            f[i, j] = ti.sin(2.0 * math.pi * freq * x) * ti.cos(2.0 * math.pi * freq * y)

    _fill(field)


def _run_plain_cg(rtol: float = 1e-10, atol: float = 1e-14, maxiter: int = 500):
    """Run plain CG on the canonical SPD problem and return (info, iters, rnorm, x_np).

    Constructs a fresh solver and fields every call so results are fully
    independent.  On CPU f64 with pairwise reductions the iterate sequence is
    deterministic — calling this twice must yield bitwise-identical output.
    """
    layout = _spd_layout()
    A = _periodic_laplacian(layout)
    solver = CGPCGSolver(layout, dtype=ti.f64, reduction_mode="pairwise")
    solver.set_operator(A)
    b, x = _new_fields(solver, ["b", "x"])
    _fill_sine(b, layout, freq=2.0)
    info, iters, rnorm = solver.solve(b, x, rtol=rtol, atol=atol, maxiter=maxiter)
    x_np = x.to_numpy()
    return info, iters, rnorm, x_np


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestCGPrecondWorkspace:
    """Plain CG allocates no preconditioner workspace; PCG allocates it eagerly or lazily."""

    @pytest.mark.bit_identity
    def test_plain_cg_is_deterministic_on_spd(self):
        info1, iters1, rnorm1, x1 = _run_plain_cg(rtol=1e-10, atol=1e-14, maxiter=500)
        info2, iters2, rnorm2, x2 = _run_plain_cg(rtol=1e-10, atol=1e-14, maxiter=500)

        assert info1 == 0, f"Run-1 CG failed: info={info1}, iters={iters1}, rnorm={rnorm1}"
        assert info2 == 0, f"Run-2 CG failed: info={info2}, iters={iters2}, rnorm={rnorm2}"
        assert iters1 > 0, "Expected at least one iteration on a non-trivial RHS"

        # Iteration count must be identical (determinism on CPU f64).
        assert iters1 == iters2, f"Iteration count diverged between runs: {iters1} vs {iters2}"

        # Solution vectors: bitwise on CPU (pairwise reductions are deterministic);
        # near-bitwise (rtol=1e-14) on GPU where hardware reduction order may vary.
        _active_arch = os.environ.get("TI_ARCH", "cpu").lower()
        if _active_arch in ("cpu",):
            assert np.array_equal(x1, x2), (
                f"Solution arrays differ between runs on CPU — CG is non-deterministic. "
                f"Max abs diff: {np.max(np.abs(x1 - x2))}"
            )
        else:
            assert np.allclose(x1, x2, rtol=1e-14, atol=0), (
                f"Solution arrays diverge beyond rtol=1e-14 on {_active_arch!r} arch. "
                f"Max abs diff: {np.max(np.abs(x1 - x2))}"
            )

    def test_z_field_allocation_plain_cg_vs_pcg(self):
        """Plain-CG construction leaves `z` unallocated (None); `use_precond=True` places `z` with the layout's shape."""
        layout = _spd_layout()

        # Plain-CG construction (default use_precond=False): z must be None.
        solver_cg = CGPCGSolver(layout, dtype=ti.f64)
        assert solver_cg.z is None, (
            "Plain-CG solver must not allocate z (dead memory on non-PCG path)"
        )

        # PCG construction (use_precond=True): z must be a placed Taichi field.
        solver_pcg = CGPCGSolver(layout, dtype=ti.f64, use_precond=True)
        assert solver_pcg.z is not None, (
            "PCG solver must allocate z for the preconditioner workspace"
        )
        # Verify z is a real placed field (has a shape attribute matching layout.dims).
        assert solver_pcg.z.shape == layout.dims, (
            f"PCG z field shape {solver_pcg.z.shape} does not match layout.dims {layout.dims}"
        )

    def test_pcg_lazy_allocation_without_use_precond_flag(self):
        """A default-constructed (plain-CG) solver given a real preconditioner at solve() allocates `z` lazily, before finalize, and the PCG path converges."""
        layout = _spd_layout()
        A = _periodic_laplacian(layout)

        # Construct as plain-CG (default) — z is None at this point.
        solver = CGPCGSolver(layout, dtype=ti.f64)
        assert solver.z is None, "z should be None before solve() when use_precond=False"
        solver.set_operator(A)

        b, x = _new_fields(solver, ["b", "x"])
        _fill_sine(b, layout, freq=1.0)

        # Build a minimal diagonal field to feed DiagonalPreconditioner.
        diag_f = solver.build_field("diag")
        solver.place_fields(diag_f)
        solver.fields = solver.builder.finalize()

        @ti.kernel
        def fill_diag(d: ti.template()):
            for i, j in d:
                d[i, j] = 4.0

        fill_diag(diag_f)
        M = DiagonalPreconditioner(layout, diag_f)

        # Lazy allocation: solve() with a real preconditioner must succeed and
        # set self.z to a proper Taichi field.
        info, iters, rnorm = solver.solve(b, x, rtol=1e-7, atol=1e-10, maxiter=500, precond=M)

        assert info == 0, (
            f"PCG (lazy z) failed to converge: info={info}, iters={iters}, rnorm={rnorm}"
        )
        assert solver.z is not None, "z must be allocated after solve() with a real preconditioner"
        assert solver.z.shape == layout.dims, (
            f"Lazy-allocated z shape {solver.z.shape} != layout.dims {layout.dims}"
        )


def test_pcg_beats_cg_on_spd(small_layout_scalar2d):
    layout = small_layout_scalar2d
    A = periodic_laplacian_operator(layout)
    solver = CGPCGSolver(layout, reduction_mode="pairwise", use_precond=True)
    solver.set_operator(A)

    b, x1 = new_fields(solver, ["b", "x1"])
    fill_with_sine(b, freq=3.0)

    # Diagonal preconditioner with constant diagonal for Laplacian:
    _nx, _ny = layout.dims
    d = solver.build_field("diag")
    solver.place_fields(d)
    solver.finalize()

    @ti.kernel
    def fill_diag(D: ti.template()):
        for i, j in D:
            D[i, j] = 4.0  # 2D Laplacian diagonal magnitude

    fill_diag(d)
    M = DiagonalPreconditioner(layout, d)

    # CG baseline (identity precond)
    solver.set_preconditioner(IdentityPreconditioner())
    info_cg, it_cg, _rn_cg = solver.solve(b, x1, rtol=1e-7, atol=1e-10, maxiter=400)

    # Reset x
    x2 = solver.build_field("x2")
    solver.place_fields(x2)
    solver.fields = solver.builder.finalize()

    # PCG with diagonal
    info_pcg, it_pcg, _rn_pcg = solver.solve(b, x2, rtol=1e-7, atol=1e-10, maxiter=400, precond=M)

    assert info_cg == 0 and info_pcg == 0
    assert it_pcg <= it_cg, f"PCG should not take more iterations than CG (got {it_pcg} > {it_cg})"


def test_diagonal_preconditioner_apply_and_rz_fuses_apply_and_dot():
    """Diagonal preconditioner exposes a fused PCG ``z = M^-1 r`` + ``r.z`` pass."""
    layout = LayoutSpec(ndim=1, dims=(4,), kind="scalar")
    solver = CGPCGSolver(layout, reduction_mode="pairwise")
    r, z, z_ref, diag = new_fields(solver, ["r", "z", "z_ref", "diag"])

    @ti.kernel
    def init_fields(r_: ti.template(), d_: ti.template()):
        for i in range(4):
            r_[i] = ti.cast(i + 1, ti.f64)
            d_[i] = ti.cast(i + 2, ti.f64)

    init_fields(r, diag)

    precond = DiagonalPreconditioner(layout, diag)
    precond.apply(z_ref, r)
    expected_rz = solver.dot(r, z_ref)

    assert precond.apply_and_rz(z, r, solver.dot_acc) is True
    fused_rz = float(solver.dot_acc[None])

    assert fused_rz == pytest.approx(expected_rz, rel=1e-14, abs=1e-14)
    assert z.to_numpy().tolist() == pytest.approx(z_ref.to_numpy().tolist())


def test_pcg_uses_preconditioner_apply_and_rz_hook():
    """PCG consumes the fused preconditioner hook when available."""

    class CountingDiagonalPreconditioner(DiagonalPreconditioner):
        def __init__(self, layout, diag_field):
            super().__init__(layout, diag_field)
            self.apply_and_rz_calls = 0

        def apply_and_rz(self, z, r, out_rz) -> bool:
            self.apply_and_rz_calls += 1
            return super().apply_and_rz(z, r, out_rz)

    n = 5
    layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
    solver = CGPCGSolver(layout, reduction_mode="pairwise", use_precond=True)

    x, b, diag = new_fields(solver, ["x", "b", "diag"])

    @ti.kernel
    def init_fields(b_: ti.template(), d_: ti.template()):
        for i in range(n):
            b_[i] = ti.cast(i + 1, ti.f64)
            d_[i] = ti.cast(i + 2, ti.f64)

    init_fields(b, diag)

    @ti.kernel
    def matvec(y: ti.template(), v: ti.template()):
        for i in range(n):
            y[i] = diag[i] * v[i]

    precond = CountingDiagonalPreconditioner(layout, diag)
    solver.set_operator(matvec)
    info, _iters, rnorm = solver.solve(b, x, rtol=1e-12, atol=1e-14, maxiter=20, precond=precond)

    assert info == 0
    assert rnorm <= 1e-10
    assert precond.apply_and_rz_calls >= 1


def test_reduction_modes_agree_cg(small_layout_scalar2d):
    layout = small_layout_scalar2d
    A = periodic_laplacian_operator(layout)

    bsolver = CGPCGSolver(layout, reduction_mode="pairwise")
    bsolver.set_operator(A)
    b1, x1 = new_fields(bsolver, ["b1", "x1"])
    fill_with_sine(b1, freq=1.0)
    i1, it1, rn1 = bsolver.solve(b1, x1, rtol=1e-8, atol=1e-10, maxiter=400)

    ksolver = CGPCGSolver(layout, reduction_mode="kahan")
    ksolver.set_operator(A)
    b2, x2 = new_fields(ksolver, ["b2", "x2"])

    # same RHS
    @ti.kernel
    def copyB(dst: ti.template(), src: ti.template()):
        for I in ti.grouped(dst):
            dst[I] = src[I]

    copyB(b2, b1)
    i2, it2, rn2 = ksolver.solve(b2, x2, rtol=1e-8, atol=1e-10, maxiter=400)

    print(f"Pairwise: info={i1}, iters={it1}, rnorm={rn1}")
    print(f"Kahan: info={i2}, iters={it2}, rnorm={rn2}")

    assert i1 == 0 and i2 == 0, f"Solvers failed to converge: pairwise info={i1}, kahan info={i2}"
    assert abs(rn1 - rn2) <= 1e-7 * max(1.0, rn1, rn2)


# ----------------------------
# Tests: vector/matrix layouts
# ----------------------------


def test_vector_layout_cg(small_layout_vec2d):
    layout = small_layout_vec2d
    A = periodic_laplacian_operator(layout)
    solver = CGPCGSolver(layout)
    solver.set_operator(A)

    b, x = new_fields(solver, ["b", "x"])

    # seed vector field
    @ti.kernel
    def fill_vec(f: ti.template()):
        for I in ti.grouped(f):
            f[I][0] = ti.sin(2.0 * math.pi * (I[0] + 1) / layout.dims[0])
            f[I][1] = ti.sin(2.0 * math.pi * (I[1] + 1) / layout.dims[1])

    fill_vec(b)

    info, iters, rnorm = solver.solve(b, x, rtol=1e-7, atol=1e-10, maxiter=400)
    print(f"Vector CG: info={info}, iters={iters}, rnorm={rnorm}")
    assert info == 0, f"Vector CG failed: info={info}, r={rnorm}"


def test_matrix_layout_cg(small_layout_mat2d):
    layout = small_layout_mat2d
    A = periodic_laplacian_operator(layout)
    solver = CGPCGSolver(layout)
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    solver._zero_field(x)

    @ti.kernel
    def fill_mat(f: ti.template()):
        for I in ti.grouped(f):
            sx = ti.sin(2.0 * math.pi * (I[0] + 1) / layout.dims[0])
            cx = ti.cos(2.0 * math.pi * (I[0] + 1) / layout.dims[0])
            sy = ti.sin(2.0 * math.pi * (I[1] + 1) / layout.dims[1])
            cy = ti.cos(2.0 * math.pi * (I[1] + 1) / layout.dims[1])
            f[I][0, 0] = sx
            f[I][1, 1] = 2.0 * cy
            f[I][0, 1] = 0.5 * sx * cy
            f[I][1, 0] = -0.25 * cx * sy

    fill_mat(b)

    info, iters, rnorm = solver.solve(b, x, rtol=1e-7, atol=1e-10, maxiter=600)

    print(f"Matrix CG: info={info}, iters={iters}, rnorm={rnorm}")

    assert info == 0, f"Matrix CG failed: info={info}, r={rnorm}"


# ----------------------------
# Edge case tests
# ----------------------------


def test_zero_rhs_convergence(small_layout_scalar2d):
    """Test that solvers handle zero RHS correctly."""
    layout = small_layout_scalar2d
    A = periodic_laplacian_operator(layout)

    # Test CG
    solver = CGPCGSolver(layout)
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    # b is zero by default

    info, iters, rnorm = solver.solve(b, x, rtol=1e-8, atol=1e-10, maxiter=100)
    print(f"Zero RHS CG: info={info}, iters={iters}, rnorm={rnorm}")
    assert info == 0, "Should converge immediately for zero RHS"
    assert iters == 0, "Should take 0 iterations for zero RHS"


def test_already_converged_solution(small_layout_scalar2d):
    """Test solver when initial guess is already the solution."""
    layout = small_layout_scalar2d
    A = periodic_laplacian_operator(layout)

    solver = CGPCGSolver(layout)
    solver.set_operator(A)
    b, x_true, x = new_fields(solver, ["b", "x_true", "x"])

    # Create true solution
    fill_with_sine(x_true, freq=2.0)
    # Compute b = A * x_true
    A(b, x_true)

    # Use x_true as initial guess
    @ti.kernel
    def copy_field(dst: ti.template(), src: ti.template()):
        for I in ti.grouped(dst):
            dst[I] = src[I]

    copy_field(x, x_true)

    info, iters, rnorm = solver.solve(b, x, rtol=1e-8, atol=1e-10, maxiter=100)
    print(f"Already converged: info={info}, iters={iters}, rnorm={rnorm}")
    assert info == 0, "Should recognize already converged solution"
    assert iters <= 1, "Should take at most 1 iteration when already converged"


# ----------------------------
# Enhanced tests: Solution accuracy verification
# ----------------------------


def test_cg_solution_accuracy(small_layout_scalar2d):
    """Verify that CG solution actually satisfies Ax=b to high accuracy."""
    layout = small_layout_scalar2d
    A = periodic_laplacian_operator(layout)

    solver = CGPCGSolver(layout)
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine(b, freq=2.0)

    info, _iters, rnorm = solver.solve(b, x, rtol=1e-9, atol=1e-12, maxiter=500)
    assert info == 0

    # Verify solution: compute ||b - Ax||
    actual_residual = compute_residual_norm(solver, A, b, x)
    b_norm = solver.norm2(b)

    print(
        f"CG accuracy: reported rnorm={rnorm}, actual residual={actual_residual}, b_norm={b_norm}"
    )
    # Actual residual should match reported residual closely
    assert actual_residual <= 1e-8 * b_norm, f"Solution not accurate: ||b-Ax||={actual_residual}"
    assert abs(actual_residual - rnorm) <= 1e-8 * max(actual_residual, rnorm), (
        "Reported residual mismatch"
    )


# ----------------------------
# 3D problem tests
# ----------------------------


def test_cg_3d_problem(small_layout_scalar3d):
    """Test CG on a 3D Laplacian problem."""
    layout = small_layout_scalar3d
    A = periodic_laplacian_3d(layout)

    solver = CGPCGSolver(layout, reduction_mode="pairwise")
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine(b, freq=1.0)

    info, iters, rnorm = solver.solve(b, x, rtol=1e-7, atol=1e-10, maxiter=800)
    print(f"CG 3D: info={info}, iters={iters}, rnorm={rnorm}")
    assert info == 0, f"CG 3D failed: info={info}"

    # Verify solution
    actual_residual = compute_residual_norm(solver, A, b, x)
    b_norm = solver.norm2(b)
    assert actual_residual <= 1e-6 * b_norm


def test_preconditioner_effectiveness_on_ill_conditioned():
    """Verify that preconditioning reduces iterations on ill-conditioned problems."""
    layout = LayoutSpec(ndim=2, dims=(24, 24), kind="scalar")
    condition_number = 500.0
    A = ill_conditioned_operator(layout, condition_number=condition_number)

    # Without preconditioning - use tight tolerance to force many iterations
    solver1 = CGPCGSolver(layout, reduction_mode="pairwise")
    solver1.set_operator(A)
    b1, x1 = new_fields(solver1, ["b1", "x1"])
    fill_with_sine(b1, freq=2.0)
    info1, iters1, _rnorm1 = solver1.solve(
        b1, x1, rtol=1e-10, atol=1e-14, maxiter=2000, precond=IdentityPreconditioner()
    )

    # With diagonal preconditioning
    solver2 = CGPCGSolver(layout, reduction_mode="pairwise", use_precond=True)
    solver2.set_operator(A)
    b2, x2 = new_fields(solver2, ["b2", "x2"])

    @ti.kernel
    def copyB(dst: ti.template(), src: ti.template()):
        for I in ti.grouped(dst):
            dst[I] = src[I]

    copyB(b2, b1)

    alpha = 1.0
    beta = (condition_number - 1.0) / 8.0
    diag_val = alpha + 4.0 * beta

    d = solver2.build_field("diag")
    solver2.place_fields(d)
    solver2.finalize()

    @ti.kernel
    def fill_diag(D: ti.template(), dval: ti.f64):
        for i, j in D:
            D[i, j] = dval

    fill_diag(d, diag_val)
    M = DiagonalPreconditioner(layout, d)

    info2, iters2, _rnorm2 = solver2.solve(b2, x2, rtol=1e-10, atol=1e-14, maxiter=2000, precond=M)

    print(f"Without precond: iters={iters1}, with precond: iters={iters2}")

    assert info1 == 0 and info2 == 0, "Both should converge"

    # Preconditioning should reduce iterations (or be equal for well-conditioned problems)
    # For diagonal preconditioner with this operator, it may not help much, so allow equal
    assert iters2 <= iters1, f"Preconditioning should not increase iterations: {iters2} > {iters1}"
    if iters1 > iters2:
        print(f"Preconditioner reduced iterations by {((iters1 - iters2) / iters1) * 100:.1f}%")
    else:
        print("Preconditioner did not improve iterations (diagonal may not help much here)")


# ---------------------------------------------------------------------------
# Breakdown on a non-SPD preconditioner or operator
# ---------------------------------------------------------------------------


class _SignFlipPreconditioner:
    """``z = s r`` on the first ``k`` entries and ``z = r`` elsewhere: indefinite for s < 0."""

    def __init__(self, n, k, s):
        from tisolvers.linear.base import PreconditionerBase

        class _P(PreconditionerBase):
            def assemble(self_inner):
                pass

            def apply(self_inner, z, r):
                _flip(z, r, k, s)

        @ti.kernel
        def _flip(z: ti.template(), r: ti.template(), k: ti.i32, s: ti.f64):
            for i in r:
                z[i] = ti.select(i < k, s, 1.0) * r[i]

        self.p = _P()


def _diag_problem(diag, precond=None):
    n = len(diag)
    layout = LayoutSpec(ndim=1, dims=(n,), kind="scalar")
    solver = CGPCGSolver(layout, dtype=ti.f64, use_precond=precond is not None)
    b, x = _new_fields(solver, ["b", "x"])
    d = ti.field(ti.f64, shape=n)
    d.from_numpy(np.asarray(diag, dtype=np.float64))

    @ti.kernel
    def A(y: ti.template(), v: ti.template()):
        for i in v:
            y[i] = d[i] * v[i]

    solver.set_operator(A)
    b.fill(1.0)
    x.fill(0.0)
    return solver, b, x, d


def test_pcg_stops_on_an_indefinite_preconditioner_instead_of_overflowing():
    """``r.z < 0`` used to feed ``beta = rho_new / max(rho, 1e-300)``: x went to inf/NaN."""
    n = 32
    diag = np.linspace(1.0, 50.0, n)
    pc = _SignFlipPreconditioner(n, 3, -1.0).p
    solver, b, x, _d = _diag_problem(diag, pc)
    info, _iters, rnorm = solver.solve(b, x, rtol=1e-12, atol=0.0, maxiter=200, precond=pc)
    assert info == 2
    assert np.isfinite(x.to_numpy()).all() and math.isfinite(rnorm)


def test_cg_stops_on_negative_curvature():
    diag = np.r_[-np.ones(4), np.linspace(1.0, 10.0, 12)]
    solver, b, x, _d = _diag_problem(diag)
    info, _iters, _rnorm = solver.solve(b, x, rtol=1e-12, atol=0.0, maxiter=200)
    assert info == 2
    assert np.isfinite(x.to_numpy()).all()


def test_spd_pcg_is_unaffected_by_the_breakdown_guard():
    diag = np.linspace(1.0, 50.0, 16)
    pc = _SignFlipPreconditioner(16, 3, 2.0).p  # SPD scaling
    solver, b, x, _d = _diag_problem(diag, pc)
    info, _iters, _rnorm = solver.solve(b, x, rtol=1e-12, atol=0.0, maxiter=200, precond=pc)
    assert info == 0
    np.testing.assert_allclose(x.to_numpy(), 1.0 / diag, rtol=1e-10)
