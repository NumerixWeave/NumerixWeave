"""``MINRESSolver``: symmetric indefinite and SPD solves, diagonal preconditioning and its
metric, vector and 3-D layouts, reduction modes, and fused iterates equal to the unfused
ones.
"""

import math

import numpy as np
import taichi as ti
from _helpers.krylov_problems import (
    compute_residual_norm,
    fill_with_sine,
    new_fields,
    periodic_laplacian_operator,
    symmetric_indef_3d,
    symmetric_indef_operator,
)

from tisolvers.linear import (
    DiagonalPreconditioner,
    IdentityPreconditioner,
    LayoutSpec,
    MINRESSolver,
)

# ---------------------------------------------------------------------------
# Problem builders.
# ---------------------------------------------------------------------------


def _new_fields(solver, names):
    fs = [solver.build_field(n) for n in names]
    solver.place_fields(*fs)
    solver.finalize()
    return fs


def _fill_with_sine_2d(field, freq: float = 1.0) -> None:
    nx, ny = field.shape

    @ti.kernel
    def _fill(f: ti.template()):
        for i, j in ti.ndrange(nx, ny):
            x = (i + 0.5) / nx
            y = (j + 0.5) / ny
            f[i, j] = ti.sin(2 * math.pi * freq * x) * ti.cos(2 * math.pi * freq * y)

    _fill(field)


def _periodic_laplacian_spd_2d(layout: LayoutSpec):
    """SPD: A = -Δ + eps I — works for MINRES too (it doesn't require indefiniteness)."""
    assert layout.ndim == 2 and layout.kind == "scalar"
    nx, ny = layout.dims
    eps = 1e-9

    @ti.kernel
    def A(y: ti.template(), x: ti.template()):
        for I in ti.grouped(x):
            i, j = I[0], I[1]
            im = (i - 1 + nx) % nx
            ip = (i + 1) % nx
            jm = (j - 1 + ny) % ny
            jp = (j + 1) % ny
            lap = x[im, j] + x[ip, j] + x[i, jm] + x[i, jp] - 4.0 * x[i, j]
            y[I] = -lap + eps * x[I]

    return A


def _layout32() -> LayoutSpec:
    return LayoutSpec(ndim=2, dims=(32, 32), kind="scalar")


def _read_field_to_list(f) -> list[float]:
    return f.to_numpy().ravel().tolist()


# ---------------------------------------------------------------------------
# fused-vs-unfused agreement at rtol=1e-12
# ---------------------------------------------------------------------------


def test_fused_iterates_match_unfused():
    layout = _layout32()
    A = _periodic_laplacian_spd_2d(layout)

    # Fused path (default).
    solver_fused = MINRESSolver(layout, reduction_mode="pairwise")
    solver_fused.set_operator(A)
    b_f, x_f = _new_fields(solver_fused, ["b", "x"])
    _fill_with_sine_2d(b_f, freq=2.0)
    info_f, iters_f, rnorm_f = solver_fused.solve(
        b_f, x_f, rtol=1e-10, atol=1e-14, maxiter=500, precond=IdentityPreconditioner()
    )
    assert info_f == 0, f"fused MINRES failed: info={info_f} iters={iters_f} rnorm={rnorm_f}"

    # Unfused reference path.
    solver_unfused = MINRESSolver(layout, reduction_mode="pairwise")
    solver_unfused.set_operator(A)
    solver_unfused._fused = False  # private test seam
    b_u, x_u = _new_fields(solver_unfused, ["b", "x"])
    _fill_with_sine_2d(b_u, freq=2.0)
    info_u, iters_u, rnorm_u = solver_unfused.solve(
        b_u, x_u, rtol=1e-10, atol=1e-14, maxiter=500, precond=IdentityPreconditioner()
    )
    assert info_u == 0, f"unfused MINRES failed: info={info_u} iters={iters_u} rnorm={rnorm_u}"

    assert iters_f == iters_u, f"iteration counts diverged: fused={iters_f}, unfused={iters_u}"

    x_fused_vals = _read_field_to_list(x_f)
    x_unfused_vals = _read_field_to_list(x_u)
    assert len(x_fused_vals) == len(x_unfused_vals)
    max_abs = max(abs(a) for a in x_fused_vals) or 1.0
    for a, c in zip(x_fused_vals, x_unfused_vals, strict=True):
        assert abs(a - c) <= 1e-12 * max_abs + 1e-14, (
            f"fused vs unfused diverged: a={a}, c={c}, |a-c|={abs(a - c)}"
        )

    assert abs(rnorm_f - rnorm_u) <= 1e-12 * max(rnorm_f, 1.0) + 1e-14


# ----------------------------
# Tests: MINRES on symmetric indefinite
# ----------------------------


def test_minres_indefinite_converges(small_layout_scalar2d):
    layout = small_layout_scalar2d
    A = symmetric_indef_operator(layout, shift=6.0)

    solver = MINRESSolver(layout, reduction_mode="kahan")
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine(b, freq=2.0)

    # Identity preconditioner with metric available in IdentityPreconditioner
    info, iters, rnorm = solver.solve(
        b, x, rtol=1e-6, atol=1e-9, maxiter=800, precond=IdentityPreconditioner()
    )
    print(f"MINRES: info={info}, iters={iters}, rnorm={rnorm}")
    assert info == 0, f"MINRES failed on symmetric indefinite operator, info={info}, r={rnorm}"
    # Check residual with relaxed tolerance (MINRES on indefinite can be slower)
    b_norm = solver.norm2(b)
    assert rnorm <= 1e-6 * b_norm, f"Residual {rnorm} too large vs ||b||={b_norm}"


def test_minres_lucky_breakdown_takes_the_update():
    """An exactly zero ``beta_new`` (invariant Krylov subspace) still updates ``x``."""
    layout = _layout32()

    @ti.kernel
    def A(y: ti.template(), x: ti.template()):
        for I in ti.grouped(x):
            y[I] = 2.0 * x[I]

    solver = MINRESSolver(layout)
    solver.set_operator(A)
    b, x = _new_fields(solver, ["b", "x"])
    b.fill(1.0)

    info, iters, rnorm = solver.solve(
        b, x, rtol=1e-12, atol=1e-14, maxiter=10, precond=IdentityPreconditioner()
    )

    assert (info, iters) == (0, 1), f"info={info} iters={iters} rnorm={rnorm}"
    assert rnorm == 0.0
    assert all(v == 0.5 for v in _read_field_to_list(x))


# ----------------------------
# Additional comprehensive tests for MINRES
# ----------------------------


def test_minres_on_spd_problem(small_layout_scalar2d):
    """Test MINRES on an SPD problem (should also work, though CG is more efficient)."""
    layout = small_layout_scalar2d
    A = periodic_laplacian_operator(layout)

    solver = MINRESSolver(layout, reduction_mode="pairwise")
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine(b, freq=1.5)

    info, iters, rnorm = solver.solve(
        b, x, rtol=1e-5, atol=1e-8, maxiter=600, precond=IdentityPreconditioner()
    )
    print(f"MINRES on SPD: info={info}, iters={iters}, rnorm={rnorm}")
    assert info == 0, f"MINRES on SPD failed: info={info}"
    b_norm = solver.norm2(b)
    assert rnorm <= 1e-5 * b_norm, f"Residual {rnorm} too large vs ||b||={b_norm}"


def test_minres_reduction_modes(small_layout_scalar2d):
    """Test MINRES with different reduction modes."""
    layout = small_layout_scalar2d
    A = symmetric_indef_operator(layout, shift=5.0)

    # Pairwise
    solver1 = MINRESSolver(layout, reduction_mode="pairwise")
    solver1.set_operator(A)
    b1, x1 = new_fields(solver1, ["b1", "x1"])
    fill_with_sine(b1, freq=1.0)
    i1, _it1, rn1 = solver1.solve(
        b1, x1, rtol=1e-6, atol=1e-10, maxiter=800, precond=IdentityPreconditioner()
    )

    # Kahan
    solver2 = MINRESSolver(layout, reduction_mode="kahan")
    solver2.set_operator(A)
    b2, x2 = new_fields(solver2, ["b2", "x2"])

    @ti.kernel
    def copyB(dst: ti.template(), src: ti.template()):
        for I in ti.grouped(dst):
            dst[I] = src[I]

    copyB(b2, b1)
    i2, _it2, rn2 = solver2.solve(
        b2, x2, rtol=1e-6, atol=1e-10, maxiter=800, precond=IdentityPreconditioner()
    )

    assert i1 == 0 and i2 == 0, f"MINRES modes failed: pairwise={i1}, kahan={i2}"
    assert abs(rn1 - rn2) <= 1e-5 * max(1.0, rn1, rn2)


def test_minres_vector_layout(small_layout_vec2d):
    """Test MINRES on vector layout with symmetric operator."""
    layout = small_layout_vec2d
    A = periodic_laplacian_operator(layout)

    solver = MINRESSolver(layout, reduction_mode="pairwise")
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])

    @ti.kernel
    def fill_vec(f: ti.template()):
        for I in ti.grouped(f):
            f[I][0] = ti.cos(2.0 * math.pi * (I[0]) / layout.dims[0])
            f[I][1] = ti.sin(2.0 * math.pi * (I[1]) / layout.dims[1])

    fill_vec(b)
    bnorm = solver.norm2(b)
    info, iters, rnorm = solver.solve(
        b, x, rtol=1e-6, atol=1e-10, maxiter=60, precond=IdentityPreconditioner()
    )
    print(f"MINRES vector: info={info}, iters={iters}, rnorm={rnorm}, bnorm={bnorm}")
    info, iters, rnorm = solver.solve(
        b, x, rtol=1e-6, atol=1e-10, maxiter=120, precond=IdentityPreconditioner()
    )
    print(f"MINRES vector: info={info}, iters={iters}, rnorm={rnorm}, bnorm={bnorm}")
    info, iters, rnorm = solver.solve(
        b, x, rtol=1e-6, atol=1e-10, maxiter=240, precond=IdentityPreconditioner()
    )
    print(f"MINRES vector: info={info}, iters={iters}, rnorm={rnorm}, bnorm={bnorm}")
    info, iters, rnorm = solver.solve(
        b, x, rtol=1e-6, atol=1e-10, maxiter=480, precond=IdentityPreconditioner()
    )
    print(f"MINRES vector: info={info}, iters={iters}, rnorm={rnorm}, bnorm={bnorm}")
    info, iters, rnorm = solver.solve(
        b, x, rtol=1e-6, atol=1e-10, maxiter=600, precond=IdentityPreconditioner()
    )
    print(f"MINRES vector: info={info}, iters={iters}, rnorm={rnorm}, bnorm={bnorm}")
    assert info == 0, f"MINRES vector layout failed: info={info}"


def test_minres_solution_accuracy(small_layout_scalar2d):
    """Verify that MINRES solution actually satisfies Ax=b."""
    layout = small_layout_scalar2d
    A = symmetric_indef_operator(layout, shift=5.0)

    solver = MINRESSolver(layout, reduction_mode="kahan")
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine(b, freq=2.0)

    info, _iters, rnorm = solver.solve(
        b, x, rtol=1e-8, atol=1e-11, maxiter=800, precond=IdentityPreconditioner()
    )
    assert info == 0

    actual_residual = compute_residual_norm(solver, A, b, x)
    b_norm = solver.norm2(b)

    print(f"MINRES accuracy: reported rnorm={rnorm}, actual residual={actual_residual}")
    assert actual_residual <= 1e-7 * b_norm, f"Solution not accurate: ||b-Ax||={actual_residual}"


def test_minres_3d_problem(small_layout_scalar3d):
    """Test MINRES on a 3D symmetric indefinite problem."""
    layout = small_layout_scalar3d
    A = symmetric_indef_3d(layout, shift=10.0)

    solver = MINRESSolver(layout, reduction_mode="kahan")
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine(b, freq=1.0)

    info, iters, rnorm = solver.solve(
        b, x, rtol=1e-6, atol=1e-9, maxiter=1000, precond=IdentityPreconditioner()
    )
    print(f"MINRES 3D: info={info}, iters={iters}, rnorm={rnorm}")
    assert info == 0, f"MINRES 3D failed: info={info}"

    actual_residual = compute_residual_norm(solver, A, b, x)
    b_norm = solver.norm2(b)
    assert actual_residual <= 1e-5 * b_norm


# ----------------------------
# MINRES with a real SPD preconditioner
# ----------------------------


def test_minres_with_real_diagonal_preconditioner():
    """Test MINRES with an actual DiagonalPreconditioner (not Identity)."""
    layout = LayoutSpec(ndim=2, dims=(24, 24), kind="scalar")
    shift = 5.0
    A = symmetric_indef_operator(layout, shift=shift)

    solver = MINRESSolver(layout, reduction_mode="kahan")
    solver.set_operator(A)
    b, x, d = solver.build_and_place("b", "x", "diag")
    solver.finalize()
    fill_with_sine(b, freq=2.0)

    # Create actual diagonal preconditioner with positive values
    solver._zero_field(x)

    @ti.kernel
    def fill_diag(D: ti.template(), shift_val: ti.f64):
        for i, j in D:
            # Approximate diagonal of (-Laplacian - shift*I): |4 - shift| + eps for SPD
            D[i, j] = ti.abs(4.0 - shift_val) + 0.1

    fill_diag(d, shift)
    M = DiagonalPreconditioner(layout, d)

    info, iters, rnorm = solver.solve(b, x, rtol=1e-6, atol=1e-10, maxiter=800, precond=M)
    print(f"MINRES with diagonal precond: info={info}, iters={iters}, rnorm={rnorm}")
    assert info == 0, f"MINRES with DiagonalPreconditioner failed: info={info}"

    # Verify solution accuracy
    actual_residual = compute_residual_norm(solver, A, b, x)
    b_norm = solver.norm2(b)
    assert actual_residual <= 1e-5 * b_norm, f"Solution not accurate: ||b-Ax||={actual_residual}"


def test_minres_odd_grid():
    """Test MINRES on odd grid sizes for non-power-of-2 edge cases."""
    layout = LayoutSpec(ndim=2, dims=(11, 13), kind="scalar")
    shift = 3.0
    A = symmetric_indef_operator(layout, shift=shift)

    solver = MINRESSolver(layout, reduction_mode="kahan")
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine(b, freq=1.0)

    # With diagonal preconditioner
    d = solver.build_field("diag")
    solver.place_fields(d)
    solver.finalize()
    solver._zero_field(x)

    @ti.kernel
    def fill_diag(D: ti.template()):
        for i, j in D:
            D[i, j] = 2.0  # Simple positive diagonal

    fill_diag(d)
    M = DiagonalPreconditioner(layout, d)

    info, iters, rnorm = solver.solve(b, x, rtol=1e-6, atol=1e-10, maxiter=400, precond=M)
    print(f"MINRES odd grid: info={info}, iters={iters}, rnorm={rnorm}")
    assert info == 0, f"MINRES on odd grid failed: info={info}"

    actual_residual = compute_residual_norm(solver, A, b, x)
    b_norm = solver.norm2(b)
    assert actual_residual <= 1e-5 * b_norm


def test_minres_preconditioner_metric_correctness():
    """Verify M-inner product is computed correctly with DiagonalPreconditioner."""
    layout = LayoutSpec(ndim=2, dims=(16, 16), kind="scalar")

    # Create solver just to use its field infrastructure
    solver = MINRESSolver(layout, reduction_mode="pairwise")

    # Create test fields
    x, y = new_fields(solver, ["x", "y"])

    # Fill with simple values
    @ti.kernel
    def fill_fields(x_: ti.template(), y_: ti.template()):
        for i, j in x_:
            x_[i, j] = 1.0
            y_[i, j] = 2.0

    fill_fields(x, y)

    # Create diagonal preconditioner with known diagonal
    d = solver.build_field("diag")
    solver.place_fields(d)
    solver.finalize()

    @ti.kernel
    def fill_diag(D: ti.template()):
        for i, j in D:
            D[i, j] = 3.0  # M = 3*I

    fill_diag(d)
    M = DiagonalPreconditioner(layout, d)

    # Test apply_metric: should compute Mz = 3 * x
    mz = solver.build_field("mz")
    solver.place_fields(mz)
    solver.fields = solver.builder.finalize()

    M.apply_metric(mz, x)

    # Verify mz = 3 * x = 3 * 1 = 3 at each point
    @ti.kernel
    def verify_metric(mz_: ti.template()) -> ti.f64:
        max_err = 0.0
        for i, j in mz_:
            err = ti.abs(mz_[i, j] - 3.0)
            if err > max_err:
                max_err = err
        return max_err

    max_err = verify_metric(mz)
    assert max_err < 1e-12, f"apply_metric error: max_err={max_err}"

    # Test apply (inverse): should compute z = M^{-1} y = y/3
    z = solver.build_field("z")
    solver.place_fields(z)
    solver.fields = solver.builder.finalize()

    M.apply(z, y)

    @ti.kernel
    def verify_inverse(z_: ti.template()) -> ti.f64:
        max_err = 0.0
        for i, j in z_:
            expected = 2.0 / 3.0  # y/3 = 2/3
            err = ti.abs(z_[i, j] - expected)
            if err > max_err:
                max_err = err
        return max_err

    max_err = verify_inverse(z)
    assert max_err < 1e-12, f"apply (inverse) error: max_err={max_err}"

    print("MINRES preconditioner metric correctness verified")


def test_diagonal_metric_uses_the_same_clamped_diagonal_as_apply():
    """Entries of d below eps (zero, negative) are clamped in M as in M^-1, so M M^-1 = I."""
    layout = LayoutSpec(ndim=1, dims=(4,), kind="scalar")
    d = ti.field(ti.f64, shape=4)
    x = ti.field(ti.f64, shape=4)
    mz = ti.field(ti.f64, shape=4)
    z = ti.field(ti.f64, shape=4)
    d.from_numpy(np.array([2.0, 0.0, -3.0, 1e-20]))
    x.fill(1.0)
    eps = 1e-6
    M = DiagonalPreconditioner(layout, d, eps=eps)

    M.apply_metric(mz, x)
    assert list(mz.to_numpy()) == [2.0, eps, eps, eps]
    M.apply(z, mz)
    assert list(z.to_numpy()) == [1.0, 1.0, 1.0, 1.0]
