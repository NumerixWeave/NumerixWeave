"""``BiCGSTABSolver``: accurate nonsymmetric solves in 2-D and 3-D, preconditioning, reduction
modes, finite termination and graceful breakdown, and fused iterates equal to the unfused
ones.
"""

import math

import numpy as np
import pytest
import taichi as ti
from _helpers.krylov_problems import (
    advection_diffusion_3d,
    advection_diffusion_operator,
    compute_residual_norm,
    fill_with_sine,
    new_fields,
)

from tisolvers.linear import (
    BiCGSTABSolver,
    DiagonalPreconditioner,
    IdentityPreconditioner,
    LayoutSpec,
)

# ---------------------------------------------------------------------------
# Problem builders (copies of test_linear_solvers.py helpers, kept local so
# this file is self-contained for AutViam traceability).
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
    """Strictly SPD: A x = (-Δ + eps I) x with periodic BC."""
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
    solver_fused = BiCGSTABSolver(layout, reduction_mode="pairwise")
    solver_fused.set_operator(A)
    b_f, x_f = _new_fields(solver_fused, ["b", "x"])
    _fill_with_sine_2d(b_f, freq=2.0)

    info_f, iters_f, rnorm_f = solver_fused.solve(
        b_f, x_f, rtol=1e-10, atol=1e-14, maxiter=500, precond=IdentityPreconditioner()
    )
    assert info_f == 0, f"fused BiCGSTAB failed: info={info_f} iters={iters_f} rnorm={rnorm_f}"

    # Unfused reference path.
    solver_unfused = BiCGSTABSolver(layout, reduction_mode="pairwise")
    solver_unfused.set_operator(A)
    # ``_fused`` is a private test seam: the fused-dot path (True) or the split
    # path (False).
    solver_unfused._fused = False
    b_u, x_u = _new_fields(solver_unfused, ["b", "x"])
    _fill_with_sine_2d(b_u, freq=2.0)

    info_u, iters_u, rnorm_u = solver_unfused.solve(
        b_u, x_u, rtol=1e-10, atol=1e-14, maxiter=500, precond=IdentityPreconditioner()
    )
    assert info_u == 0, f"unfused BiCGSTAB failed: info={info_u} iters={iters_u} rnorm={rnorm_u}"

    # Same convergence path — iteration count must match exactly.
    assert iters_f == iters_u, f"iteration counts diverged: fused={iters_f}, unfused={iters_u}"

    # Iterate-by-iterate equality at rtol=1e-12 on ti.f64.
    x_fused_vals = _read_field_to_list(x_f)
    x_unfused_vals = _read_field_to_list(x_u)
    assert len(x_fused_vals) == len(x_unfused_vals)
    max_abs = max(abs(a) for a in x_fused_vals) or 1.0
    for a, c in zip(x_fused_vals, x_unfused_vals, strict=True):
        # Combined absolute + relative tolerance.
        assert abs(a - c) <= 1e-12 * max_abs + 1e-14, (
            f"fused vs unfused diverged: a={a}, c={c}, |a-c|={abs(a - c)}"
        )

    # Residual norms should also match to within rtol=1e-12.
    assert abs(rnorm_f - rnorm_u) <= 1e-12 * max(rnorm_f, 1.0) + 1e-14


# ----------------------------
# Additional comprehensive tests for BiCGSTAB
# ----------------------------


@pytest.mark.timeout(120)
def test_bicgstab_reduction_modes_agree(small_layout_scalar2d):
    """Test that pairwise and kahan reduction modes produce similar results for BiCGSTAB."""
    layout = small_layout_scalar2d
    A = advection_diffusion_operator(layout, kappa=0.3, adv=(1.2, 0.4))

    # Pairwise mode
    solver1 = BiCGSTABSolver(layout, reduction_mode="pairwise")
    solver1.set_operator(A)
    b1, x1 = new_fields(solver1, ["b1", "x1"])
    fill_with_sine(b1, freq=1.5)
    i1, it1, rn1 = solver1.solve(b1, x1, rtol=1e-7, atol=1e-10, maxiter=700)
    print(f"Pairwise mode: info={i1}, iters={it1}, rnorm={rn1}")

    # Kahan mode
    solver2 = BiCGSTABSolver(layout, reduction_mode="kahan")
    solver2.set_operator(A)
    b2, x2 = new_fields(solver2, ["b2", "x2"])

    @ti.kernel
    def copyB(dst: ti.template(), src: ti.template()):
        for I in ti.grouped(dst):
            dst[I] = src[I]

    copyB(b2, b1)
    i2, it2, rn2 = solver2.solve(b2, x2, rtol=1e-7, atol=1e-10, maxiter=700)
    print(f"Kahan mode: info={i2}, iters={it2}, rnorm={rn2}")

    assert i1 == 0 and i2 == 0, f"BiCGSTAB failed: pairwise info={i1}, kahan info={i2}"
    print(f"Reduction modes comparison: rn1={rn1}, rn2={rn2}, diff={abs(rn1 - rn2)}")
    assert abs(rn1 - rn2) <= 1e-6 * max(1.0, rn1, rn2), (
        f"Reduction modes should agree: rn1={rn1}, rn2={rn2}, diff={abs(rn1 - rn2)}"
    )


def test_bicgstab_with_preconditioning(small_layout_scalar2d):
    """Test BiCGSTAB with diagonal preconditioning."""
    layout = small_layout_scalar2d
    A = advection_diffusion_operator(layout, kappa=0.1, adv=(2.0, 1.0))

    solver = BiCGSTABSolver(layout, reduction_mode="pairwise")
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine(b, freq=2.0)

    # Create simple diagonal preconditioner (approximate inverse)
    d = solver.build_field("diag")
    solver.place_fields(d)
    solver.finalize()

    @ti.kernel
    def fill_diag(D: ti.template()):
        for i, j in D:
            D[i, j] = 0.5  # rough approximation

    fill_diag(d)
    M = DiagonalPreconditioner(layout, d)

    info, iters, rnorm = solver.solve(b, x, rtol=1e-6, atol=1e-10, maxiter=800, precond=M)
    print(f"BiCGSTAB with precond: info={info}, iters={iters}, rnorm={rnorm}")
    assert info == 0, f"Preconditioned BiCGSTAB failed: info={info}"
    assert rnorm <= 1e-6 * max(1.0, solver.norm2(b))


@pytest.mark.parametrize("fused", [True, False], ids=["fused", "unfused"])
def test_bicgstab_terminates_on_four_mode_invariant_subspace(small_layout_scalar2d, fused):
    """Signed BiCGSTAB recurrence terminates on a four-dimensional Krylov space."""
    layout = small_layout_scalar2d
    A = advection_diffusion_operator(layout, kappa=0.1, adv=(2.0, 1.5))

    solver = BiCGSTABSolver(layout)
    solver._fused = fused
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine(b, freq=4.0)

    info, iters, rnorm = solver.solve(b, x, rtol=1e-12, atol=1e-14, maxiter=5)
    print(f"Four-mode BiCGSTAB: info={info}, iters={iters}, rnorm={rnorm}")
    assert info == 0, f"expected convergence, got info={info} (rnorm={rnorm:.3e})"
    assert iters <= 4, f"expected termination in <= 4 iterations, took {iters}"


@pytest.mark.timeout(60)  # Extended timeout for 800 iterations
def test_bicgstab_solution_accuracy(small_layout_scalar2d):
    """Verify that BiCGSTAB solution actually satisfies Ax=b."""
    layout = small_layout_scalar2d
    A = advection_diffusion_operator(layout, kappa=0.3, adv=(1.0, 0.5))

    solver = BiCGSTABSolver(layout)
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine(b, freq=1.5)

    info, _iters, rnorm = solver.solve(b, x, rtol=1e-8, atol=1e-11, maxiter=800)
    assert info == 0

    actual_residual = compute_residual_norm(solver, A, b, x)
    b_norm = solver.norm2(b)

    print(f"BiCGSTAB accuracy: reported rnorm={rnorm}, actual residual={actual_residual}")
    assert actual_residual <= 1e-7 * b_norm, f"Solution not accurate: ||b-Ax||={actual_residual}"


def test_bicgstab_3d_problem(small_layout_scalar3d):
    """Test BiCGSTAB on a 3D nonsymmetric problem."""
    layout = small_layout_scalar3d
    A = advection_diffusion_3d(layout, kappa=0.3, adv=(1.0, 0.5, 0.3))

    solver = BiCGSTABSolver(layout, reduction_mode="pairwise")
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine(b, freq=1.0)

    info, iters, rnorm = solver.solve(b, x, rtol=1e-6, atol=1e-9, maxiter=1200)
    print(f"BiCGSTAB 3D: info={info}, iters={iters}, rnorm={rnorm}")
    assert info == 0, f"BiCGSTAB 3D failed: info={info}"

    actual_residual = compute_residual_norm(solver, A, b, x)
    b_norm = solver.norm2(b)
    assert actual_residual <= 1e-5 * b_norm


def test_bicgstab_breakdown_detection():
    """Test BiCGSTAB breakdown detection on a difficult problem."""
    layout = LayoutSpec(ndim=2, dims=(24, 24), kind="scalar")
    # Create a very difficult nonsymmetric problem
    A = advection_diffusion_operator(layout, kappa=0.01, adv=(5.0, 3.0))  # advection-dominated

    solver = BiCGSTABSolver(layout, reduction_mode="kahan")
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine(b, freq=4.0)

    info, iters, rnorm = solver.solve(b, x, rtol=1e-6, atol=1e-10, maxiter=1500)
    print(f"BiCGSTAB difficult problem: info={info}, iters={iters}, rnorm={rnorm}")
    # Should either converge or detect breakdown gracefully
    assert info in (0, 1, 2), f"BiCGSTAB should exit gracefully, got info={info}"

    # If converged, verify solution
    if info == 0:
        actual_residual = compute_residual_norm(solver, A, b, x)
        b_norm = solver.norm2(b)
        assert actual_residual <= 1e-5 * b_norm


@pytest.mark.unit
@pytest.mark.parametrize("fused", [False, True])
def test_bicgstab_negative_omega(fused):
    solver = BiCGSTABSolver(LayoutSpec.scalar(ndim=1, dims=(4,)), dtype=ti.f64)
    solver._fused = fused
    b, x = [solver.build_field(n) for n in ("b", "x")]
    solver.place_fields(b, x)
    solver.finalize()

    @ti.kernel
    def operator(y: ti.template(), v: ti.template()):
        for i in v:
            y[i] = -(i + 1) * v[i]

    solver.set_operator(operator)
    b.fill(1)
    x.fill(0)
    info, _, _ = solver.solve(b, x, rtol=1e-10, maxiter=20)
    assert info == 0
    np.testing.assert_allclose(x.to_numpy(), -1 / np.arange(1, 5), rtol=1e-9)
