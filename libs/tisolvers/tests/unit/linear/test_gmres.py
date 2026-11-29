"""GMRES (``GMRESSolver``, ``GMRESSolverFused``, ``GMRESSolverFusedV2``, ``GMRESSolverFast``):
accurate restarted solves, block-MGS Arnoldi, signed pivots, true-residual certification in
the caller's units and non-finite rejection.
"""

import gc
import math
import os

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
    DiagonalPreconditioner,
    GMRESSolver,
    GMRESSolverFused,
    GMRESSolverFusedV2,
    IdentityPreconditioner,
    LayoutSpec,
)
from tisolvers.linear.base import LinearSolverBase, PreconditionerBase
from tisolvers.linear.gmres_fast import GMRESSolverFast
from tisolvers.utils.layout import Layout

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}

# ---------------------------------------------------------------------------
# Problem builders for the three reference problems
# ---------------------------------------------------------------------------


def _new_fields(solver, names):
    fs = [solver.build_field(n) for n in names]
    solver.place_fields(*fs)
    solver.finalize()
    return fs


def _read_field_to_list(f) -> list[float]:
    return f.to_numpy().ravel().tolist()


# Reference problem 1: 64x64 SPD periodic Laplacian (scalar).
def _periodic_laplacian_spd_2d(layout: LayoutSpec):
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


def _fill_with_sine_2d(field, freq: float = 1.0) -> None:
    nx, ny = field.shape

    @ti.kernel
    def _fill(f: ti.template()):
        for i, j in ti.ndrange(nx, ny):
            x = (i + 0.5) / nx
            y = (j + 0.5) / ny
            f[i, j] = ti.sin(2 * math.pi * freq * x) * ti.cos(2 * math.pi * freq * y)

    _fill(field)


# Reference problem 2: 256 nonsymmetric tridiagonal (1D).
def _nonsym_tridiag_1d(layout: LayoutSpec):
    """1D nonsymmetric tridiagonal: y[i] = -x[i-1] + 4 x[i] - 2 x[i+1] (open BC)."""
    n = layout.dims[0]

    @ti.kernel
    def A(y: ti.template(), x: ti.template()):
        for i in range(n):
            xm = x[i - 1] if i > 0 else 0.0
            xp = x[i + 1] if i < n - 1 else 0.0
            y[i] = -xm + 4.0 * x[i] - 2.0 * xp

    return A


def _fill_with_sine_1d(field, freq: float = 1.0) -> None:
    n = field.shape[0]

    @ti.kernel
    def _fill(f: ti.template()):
        for i in range(n):
            x = (i + 0.5) / n
            f[i] = ti.sin(2 * math.pi * freq * x)

    _fill(field)


# Reference problem 3: a Mat_Vec_Ku-shaped callable backed by a small dense
# stiffness-like matrix, mirroring the callable-operator path tifem's
# solver_factory uses. Kept in pure Taichi (no tifem import — tisolvers must
# remain workspace-DAG-leaf per tools/check_dependency_graph.py).
def _matvec_ku_shaped_callable(layout: LayoutSpec):
    """Build a callable A(y, x) where the matrix is a small dense stiffness
    matrix loaded into a Taichi ``ti.field`` and applied via per-row sums.
    Mimics the ``Mat_Vec_Ku``-shaped callable signature without importing
    from any app workspace member.
    """
    n = layout.dims[0]

    # Deterministic dense matrix K with diagonal dominance + nonsymmetric coupling.
    K_field = ti.field(ti.f64, shape=(n, n))

    @ti.kernel
    def _build_K():
        for i, j in ti.ndrange(n, n):
            if i == j:
                K_field[i, j] = 4.0 + 0.01 * i
            elif j == i + 1:
                K_field[i, j] = -1.5
            elif j == i - 1:
                K_field[i, j] = -1.0
            elif j == (i + 5) % n:
                K_field[i, j] = 0.25  # off-diagonal nonsymmetric coupling
            else:
                K_field[i, j] = 0.0

    _build_K()

    @ti.kernel
    def A(y: ti.template(), x: ti.template()):
        for i in range(n):
            s = 0.0
            for j in range(n):
                s += K_field[i, j] * x[j]
            y[i] = s

    return A


# ---------------------------------------------------------------------------
# Helper: run GMRES once with the requested ``_block_mgs`` setting.
# ---------------------------------------------------------------------------


def _run_gmres(
    layout: LayoutSpec,
    A_kernel,
    b_filler,
    *,
    block_mgs: bool,
    restart: int = 20,
    rtol: float = 1e-10,
    atol: float = 1e-14,
    maxiter: int = 500,
):
    solver = GMRESSolver(layout, restart=restart, use_mgs=True, reduction_mode="pairwise")
    solver.set_operator(A_kernel)
    # ``_block_mgs`` is a private test seam (default True), like ``_fused``: drives the new ``_arnoldi_block_dot`` / ``_arnoldi_block_axpy``
    # path when True, the legacy per-``i`` ``_dot_V`` / ``_axpy_V`` loop when False.
    solver._block_mgs = block_mgs
    b, x = _new_fields(solver, ["b", "x"])
    b_filler(b)
    info, iters, rnorm = solver.solve(
        b, x, rtol=rtol, atol=atol, maxiter=maxiter, precond=IdentityPreconditioner()
    )
    return info, iters, rnorm, x


# ---------------------------------------------------------------------------
# Three-reference-problem convergence equivalence
# ---------------------------------------------------------------------------


def test_block_mgs_convergence_64x64_spd():
    """64x64 SPD: block-MGS GMRES matches legacy MGS within +/-1 inner iter and ``rtol=1e-10`` on the final residual / solution."""
    layout = LayoutSpec(ndim=2, dims=(64, 64), kind="scalar")
    A = _periodic_laplacian_spd_2d(layout)

    def _fill(b):
        _fill_with_sine_2d(b, freq=2.0)

    info_b, iters_b, rnorm_b, x_b = _run_gmres(layout, A, _fill, block_mgs=True)
    info_u, iters_u, rnorm_u, x_u = _run_gmres(layout, A, _fill, block_mgs=False)

    assert info_b == 0, f"block-MGS GMRES failed: info={info_b}, rnorm={rnorm_b}"
    assert info_u == 0, f"legacy MGS GMRES failed: info={info_u}, rnorm={rnorm_u}"

    # +/-1 inner iter tolerance for FP reordering.
    assert abs(iters_b - iters_u) <= 1, (
        f"iteration count diverged: block={iters_b}, legacy={iters_u}"
    )

    # Final-residual parity at rtol=1e-10 (anchored to the legacy run).
    rnorm_max = max(rnorm_u, 1e-30)
    assert abs(rnorm_b - rnorm_u) <= 1e-10 * rnorm_max + 1e-12, (
        f"residual norms diverged: block={rnorm_b}, legacy={rnorm_u}"
    )

    # Solution parity at rtol=1e-8 (looser than residual: a small per-iter FP
    # drift compounds across ~iters_b inner steps, but stays well-bounded).
    xb = _read_field_to_list(x_b)
    xu = _read_field_to_list(x_u)
    max_abs = max(abs(v) for v in xu) or 1.0
    for a, c in zip(xb, xu, strict=True):
        assert abs(a - c) <= 1e-8 * max_abs + 1e-10, (
            f"solution diverged: block={a}, legacy={c}, |diff|={abs(a - c)}"
        )


def test_block_mgs_convergence_256_nonsym_tridiag():
    """256 nonsymmetric tridiagonal: block-MGS GMRES matches legacy MGS within +/-1 inner iter and ``rtol=1e-10``."""
    layout = LayoutSpec(ndim=1, dims=(256,), kind="scalar")
    A = _nonsym_tridiag_1d(layout)

    def _fill(b):
        _fill_with_sine_1d(b, freq=3.0)

    info_b, iters_b, rnorm_b, x_b = _run_gmres(layout, A, _fill, block_mgs=True)
    info_u, iters_u, rnorm_u, x_u = _run_gmres(layout, A, _fill, block_mgs=False)

    assert info_b == 0, f"block-MGS GMRES failed: info={info_b}, rnorm={rnorm_b}"
    assert info_u == 0, f"legacy MGS GMRES failed: info={info_u}, rnorm={rnorm_u}"

    assert abs(iters_b - iters_u) <= 1, (
        f"iteration count diverged: block={iters_b}, legacy={iters_u}"
    )

    rnorm_max = max(rnorm_u, 1e-30)
    assert abs(rnorm_b - rnorm_u) <= 1e-10 * rnorm_max + 1e-12

    xb = _read_field_to_list(x_b)
    xu = _read_field_to_list(x_u)
    max_abs = max(abs(v) for v in xu) or 1.0
    for a, c in zip(xb, xu, strict=True):
        assert abs(a - c) <= 1e-8 * max_abs + 1e-10


def test_block_mgs_convergence_tifem_matvec_callable():
    """Mat_Vec_Ku-shaped callable: block-MGS GMRES matches legacy MGS on a callable-operator backed by a dense stiffness-style matrix."""
    layout = LayoutSpec(ndim=1, dims=(48,), kind="scalar")
    A = _matvec_ku_shaped_callable(layout)

    def _fill(b):
        _fill_with_sine_1d(b, freq=1.5)

    info_b, iters_b, rnorm_b, x_b = _run_gmres(layout, A, _fill, block_mgs=True)
    info_u, iters_u, rnorm_u, x_u = _run_gmres(layout, A, _fill, block_mgs=False)

    assert info_b == 0, f"block-MGS GMRES failed: info={info_b}, rnorm={rnorm_b}"
    assert info_u == 0, f"legacy MGS GMRES failed: info={info_u}, rnorm={rnorm_u}"

    assert abs(iters_b - iters_u) <= 1, (
        f"iteration count diverged: block={iters_b}, legacy={iters_u}"
    )

    rnorm_max = max(rnorm_u, 1e-30)
    assert abs(rnorm_b - rnorm_u) <= 1e-10 * rnorm_max + 1e-12

    xb = _read_field_to_list(x_b)
    xu = _read_field_to_list(x_u)
    max_abs = max(abs(v) for v in xu) or 1.0
    for a, c in zip(xb, xu, strict=True):
        assert abs(a - c) <= 1e-8 * max_abs + 1e-10


@ti.data_oriented
class _ScalePreconditioner(PreconditionerBase):
    def __init__(self, scale: float):
        self.scale = float(scale)

    @ti.kernel
    def _apply(self, z: ti.template(), r: ti.template(), scale: ti.f64):
        for i in r:
            z[i] = scale * r[i]

    def apply(self, z, r):
        self._apply(z, r, self.scale)


@pytest.mark.parametrize("solver_type", [GMRESSolver, GMRESSolverFused, GMRESSolverFast])
def test_back_solve_preserves_negative_pivot_sign(solver_type) -> None:
    assert solver_type.back_solve([[-1.0]], [1.0], 1) == pytest.approx([-1.0])


@pytest.mark.parametrize("solver_type", [GMRESSolver, GMRESSolverFused, GMRESSolverFast])
def test_back_solve_rejects_singular_pivot(solver_type) -> None:
    with pytest.raises(ArithmeticError, match="singular"):
        solver_type.back_solve([[0.0]], [1.0], 1)


@pytest.mark.parametrize("solver_type", [GMRESSolver, GMRESSolverFused, GMRESSolverFast])
def test_back_solve_uses_dtype_appropriate_effective_singularity(solver_type) -> None:
    H = [[1.0, 1.0], [0.0, 1.0e-8], [0.0, 0.0]]
    f32_pivot_rtol = 64.0 * 1.1920928955078125e-7
    with pytest.raises(ArithmeticError, match="singular"):
        solver_type.back_solve(H, [1.0, 1.0, 0.0], 2, f32_pivot_rtol)


@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
def test_stopping_rejects_nonfinite_values(bad_value) -> None:
    finite = (1.0, 1.0, 1.0, 1.0e-6, 0.0)
    for index in range(len(finite)):
        args = list(finite)
        args[index] = bad_value
        assert not LinearSolverBase.stopping(*args)


@pytest.mark.parametrize("index", range(5))
def test_stopping_rejects_negative_norms_or_tolerances(index) -> None:
    args = [1.0, 1.0, 1.0, 1.0e-6, 0.0]
    args[index] = -1.0
    assert not LinearSolverBase.stopping(*args)


def test_stopping_rejects_overflowed_threshold() -> None:
    assert not LinearSolverBase.stopping(1.0, 1.0e308, 1.0e308, 1.0e308, 0.0)


def test_device_true_residual_gate_rejects_nonfinite_norm_and_threshold() -> None:
    solver, b, _x = _negative_scalar_problem()
    b[0] = float("inf")

    residual, accepted = solver.norm2_and_stopping(b, 1.0, 1.0, 1.0e-6, 0.0)
    # Nonfinite, not specifically inf: the compensated fold of an infinite
    # partial is NaN in IEEE arithmetic (its correction is inf - inf). Strict
    # math always returned NaN here; fast math returned inf only while it
    # folded the Kahan correction away (lesson L396).
    assert not math.isfinite(residual)
    assert not accepted

    b[0] = 1.0
    residual, accepted = solver.norm2_and_stopping(b, 1.0e308, 1.0e308, 1.0e308, 0.0)
    assert residual == pytest.approx(1.0)
    assert not accepted


def _negative_scalar_problem(solver_type=GMRESSolver, dtype=ti.f64):
    layout = LayoutSpec(ndim=1, dims=(1,), kind="scalar")
    kwargs = {"restart": 2, "reorth": True}
    if solver_type in (GMRESSolver, GMRESSolverFast):
        kwargs["use_mgs"] = True
    solver = solver_type(layout, dtype=dtype, **kwargs)

    @ti.kernel
    def apply_negative(y: ti.template(), x: ti.template()):
        for i in x:
            y[i] = -x[i]

    solver.set_operator(apply_negative)
    b = solver.build_field("b")
    x = solver.build_field("x")
    solver.place_fields(b, x)
    solver.finalize()
    b[0] = 1.0
    x[0] = 0.0
    return solver, b, x


@pytest.mark.parametrize(
    "solver_type",
    [GMRESSolver, GMRESSolverFused, GMRESSolverFusedV2, GMRESSolverFast],
)
@pytest.mark.parametrize("dtype", [ti.f64, ti.f32])
def test_negative_scalar_happy_breakdown_returns_correct_solution(solver_type, dtype) -> None:
    solver, b, x = _negative_scalar_problem(solver_type, dtype)

    info, iterations, residual = solver.solve(b, x, rtol=1.0e-12, atol=0.0, maxiter=2)

    assert info == 0
    assert iterations == 1
    atol = 1.0e-14 if dtype == ti.f64 else 1.0e-6
    assert x[0] == pytest.approx(-1.0, abs=atol)
    assert residual == pytest.approx(0.0, abs=atol)


@pytest.mark.parametrize("solver_type", [GMRESSolver, GMRESSolverFused, GMRESSolverFast])
def test_estimated_zero_cannot_override_true_residual(monkeypatch, solver_type) -> None:
    solver, b, x = _negative_scalar_problem(solver_type)

    # Reproduce the old sign-discarded coefficient while leaving the Arnoldi
    # estimate at exact happy breakdown.  The solver must not report success.
    monkeypatch.setattr(solver, "back_solve", lambda _H, _g, _m, _rtol: [1.0])
    info, iterations, residual = solver.solve(b, x, rtol=1.0e-12, atol=0.0, maxiter=1)

    assert info != 0
    assert iterations == 1
    assert x[0] == pytest.approx(1.0, abs=1.0e-14)
    assert residual == pytest.approx(2.0, abs=1.0e-14)


def test_fused_v2_estimated_zero_cannot_override_true_residual(monkeypatch) -> None:
    solver, b, x = _negative_scalar_problem(GMRESSolverFusedV2)

    # Suppress the otherwise correct Krylov update.  Happy-breakdown still
    # reports an estimated zero, while the actual residual remains one.
    monkeypatch.setattr(solver, "_accumulate_solution_fused", lambda _m, _x: None)
    info, iterations, residual = solver.solve(b, x, rtol=1.0e-12, atol=0.0, maxiter=1)

    assert info != 0
    assert iterations == 1
    assert x[0] == pytest.approx(0.0, abs=1.0e-14)
    assert residual == pytest.approx(1.0, abs=1.0e-14)


@pytest.mark.parametrize(
    "solver_type",
    [GMRESSolver, GMRESSolverFused, GMRESSolverFusedV2, GMRESSolverFast],
)
def test_first_cycle_rejection_returns_initial_true_not_preconditioned_residual(
    monkeypatch, solver_type
) -> None:
    solver, b, x = _negative_scalar_problem(solver_type)
    preconditioner = _ScalePreconditioner(7.0)

    if solver_type is GMRESSolverFusedV2:

        def reject_backsolve(_m):
            solver.backsolve_ok[None] = 0

        monkeypatch.setattr(solver, "_back_solve", reject_backsolve)
    else:

        def reject_backsolve(*_args, **_kwargs):
            raise ArithmeticError("singular")

        monkeypatch.setattr(solver, "back_solve", reject_backsolve)

    info, iterations, residual = solver.solve(
        b,
        x,
        rtol=1.0e-12,
        atol=0.0,
        maxiter=2,
        precond=preconditioner,
    )

    assert info == 2
    assert iterations == 1
    assert residual == pytest.approx(1.0)
    assert solver.last_solve_diagnostics["singular_pivot_rejections"] == 1
    assert solver.last_solve_diagnostics["final_true_residual"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    "solver_type",
    [GMRESSolver, GMRESSolverFused, GMRESSolverFusedV2, GMRESSolverFast],
)
def test_nonfinite_arnoldi_data_is_rejected_before_correction(solver_type) -> None:
    layout = LayoutSpec(ndim=1, dims=(1,), kind="scalar")
    kwargs = {"restart": 2, "reorth": True}
    if solver_type in (GMRESSolver, GMRESSolverFast):
        kwargs["use_mgs"] = True
    solver = solver_type(layout, dtype=ti.f64, **kwargs)

    @ti.kernel
    def apply_nonfinite(y: ti.template(), x: ti.template()):
        for i in x:
            y[i] = x[i] * float("inf")

    solver.set_operator(apply_nonfinite)
    b = solver.build_field("b_nonfinite")
    x = solver.build_field("x_nonfinite")
    solver.place_fields(b, x)
    solver.finalize()
    b[0] = 1.0
    x[0] = 0.0

    info, iterations, residual = solver.solve(b, x, rtol=1.0e-12, atol=0.0, maxiter=2)

    assert info == 2
    assert iterations == 1
    assert residual == pytest.approx(1.0)
    assert x[0] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "solver_type",
    [GMRESSolver, GMRESSolverFused, GMRESSolverFusedV2, GMRESSolverFast],
)
def test_work_diagnostics_partition_operator_applications(solver_type) -> None:
    solver, b, x = _negative_scalar_problem(solver_type)

    info, iterations, residual = solver.solve(b, x, rtol=1.0e-12, atol=0.0, maxiter=2)

    diagnostics = solver.last_solve_diagnostics
    assert info == 0
    assert iterations == 1
    assert residual == pytest.approx(0.0)
    assert diagnostics["arnoldi_operator_applications"] == 1
    assert diagnostics["true_residual_verification_applications"] == 2
    assert diagnostics["estimated_pass_true_fail_events"] == 0
    assert diagnostics["residual_replacement_restarts"] == 0
    assert diagnostics["singular_pivot_rejections"] == 0
    assert diagnostics["final_true_residual"] == pytest.approx(0.0)
    assert math.isfinite(diagnostics["acceptance_threshold"])


N = 64


@pytest.fixture
def cpu_f64():
    gc.collect()
    ti.init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
    yield
    gc.collect()
    ti.reset()


@ti.data_oriented
class _ScaledIdentity(PreconditionerBase):
    """``M^-1 = s I``: changes the residual's SCALE and nothing else.

    A pure rescaling cannot change how hard the system is -- the Krylov
    space, and so the iteration count, must be identical for every ``s``.
    Any dependence on ``s`` is the units error and nothing else.
    """

    def __init__(self, scale):
        self.scale = float(scale)

    @ti.kernel
    def _scale_into(self, z: ti.template(), r: ti.template(), s: float):
        for i in z:
            z[i] = s * r[i]

    def apply(self, z, r):
        self._scale_into(z, r, self.scale)


def _tridiagonal(n):
    @ti.kernel
    def apply_op(out: ti.template(), v: ti.template()):
        for i in v:
            left = v[i - 1] if i > 0 else 0.0
            right = v[i + 1] if i < n - 1 else 0.0
            out[i] = 4.0 * v[i] - left - right

    return apply_op


def _solve(scale, atol, maxiter=400):
    solver = GMRESSolver(layout=Layout(ndim=1, dims=(N,), kind="scalar"), dtype=ti.f64, restart=20)
    solver.set_operator(_tridiagonal(N))
    b, x = ti.field(ti.f64, shape=N), ti.field(ti.f64, shape=N)
    rng = np.random.default_rng(4)
    b.from_numpy(np.ascontiguousarray(rng.normal(size=N)))
    solver.zero_fields(x)
    kwargs = {} if scale is None else {"precond": _ScaledIdentity(scale)}
    info, iterations, _res = solver.solve(b, x, rtol=0.0, atol=atol, maxiter=maxiter, **kwargs)
    true = float(np.linalg.norm(b.to_numpy() - _applied(x)))
    return {"info": int(info), "iterations": int(iterations), "true_residual": true}


def _applied(x):
    out = ti.field(ti.f64, shape=N)
    _tridiagonal(N)(out, x)
    return out.to_numpy()


@pytest.mark.unit
@pytest.mark.parametrize("scale", [1.0e-6, 1.0e-3, 1.0, 1.0e3])
def test_a_pure_rescaling_of_the_preconditioner_does_not_change_the_solve(cpu_f64, scale):
    """``M^-1 = s I`` leaves the problem identical, so the solve must be too."""
    atol = 1.0e-8
    reference = _solve(None, atol)
    scaled = _solve(scale, atol)
    assert scaled["iterations"] == reference["iterations"], (
        f"M^-1 = {scale} I changed the iteration count from "
        f"{reference['iterations']} to {scaled['iterations']}; a pure "
        "rescaling cannot make the system harder or easier"
    )
    assert scaled["true_residual"] <= atol * 1.05


@pytest.mark.unit
def test_the_true_residual_target_is_still_the_callers_unscaled_atol(cpu_f64):
    """Only the TRIGGER is rescaled; what convergence MEANS must not move."""
    atol = 1.0e-8
    for scale in (1.0e-6, 1.0e3):
        got = _solve(scale, atol)
        assert got["info"] == 0, got
        assert got["true_residual"] <= atol * 1.05, (
            f"M^-1 = {scale} I stopped at true residual "
            f"{got['true_residual']:.3e} against atol {atol:.3e}"
        )


@pytest.mark.unit
def test_it_is_a_bitwise_no_op_without_a_preconditioner(cpu_f64):
    """The safety property: every existing caller is untouched."""
    first = _solve(None, 1.0e-8)
    second = _solve(None, 1.0e-8)
    assert first == second
    # and an explicit identity preconditioner must agree with no preconditioner
    identity = _solve(1.0, 1.0e-8)
    assert identity["iterations"] == first["iterations"]


@pytest.fixture
def layout_16x16():
    return LayoutSpec(ndim=2, dims=(16, 16), kind="scalar")


def advection_diffusion_operator_2d(kappa=0.1, adv=(1.0, 0.5), dims=(16, 16)):
    """Create a 2D nonsymmetric advection-diffusion operator."""
    nx, ny = dims
    ax, ay = adv

    @ti.kernel
    def A_apply(y: ti.template(), x: ti.template()):
        for i, j in x:
            val = 4.0 * x[i, j]  # Diagonal

            # Neighbors with periodic BC
            im = (i - 1 + nx) % nx
            ip = (i + 1) % nx
            jm = (j - 1 + ny) % ny
            jp = (j + 1) % ny

            # Diffusion
            val -= kappa * (x[im, j] + x[ip, j] + x[i, jm] + x[i, jp])

            # Advection (upwind)
            if ti.static(ax > 0):
                val += ax * (x[i, j] - x[im, j])
            else:
                val += ax * (x[ip, j] - x[i, j])

            if ti.static(ay > 0):
                val += ay * (x[i, j] - x[i, jm])
            else:
                val += ay * (x[i, jp] - x[i, j])

            y[i, j] = val

    return A_apply


def test_gmres_fused_v2_without_reorth(layout_16x16):
    """Test GMRESSolverFusedV2 without reorthogonalization."""
    layout = layout_16x16
    A = advection_diffusion_operator_2d(kappa=0.2, adv=(0.5, 0.2))

    solver = GMRESSolverFusedV2(layout, restart=20, reorth=False)
    solver.set_operator(A)

    b, x = solver.build_and_place("b", "x")
    solver.finalize()

    @ti.kernel
    def init():
        for I in ti.grouped(b):
            b[I] = 1.0
            x[I] = 0.0

    init()

    info, _iters, _rnorm = solver.solve(b, x, rtol=1e-6, maxiter=100)

    assert info == 0, f"GMRES FusedV2 (no reorth) did not converge: info={info}"


def test_gmres_fused_v2_with_preconditioner(layout_16x16):
    """Test GMRESSolverFusedV2 with diagonal preconditioning."""
    layout = layout_16x16
    A = advection_diffusion_operator_2d(kappa=0.2, adv=(1.0, 0.3))

    solver = GMRESSolverFusedV2(layout, restart=15)
    solver.set_operator(A)

    b, x = solver.build_and_place("b", "x")
    diag = ti.field(dtype=ti.f64)
    solver.place_fields(diag)
    solver.finalize()

    @ti.kernel
    def init():
        for I in ti.grouped(b):
            b[I] = 1.0
            x[I] = 0.0
            diag[I] = 4.0  # Approximate diagonal of A

    init()

    precond = DiagonalPreconditioner(layout, diag)
    info, _iters, _rnorm = solver.solve(b, x, rtol=1e-6, maxiter=100, precond=precond)

    assert info == 0, f"GMRES FusedV2 with precond did not converge: info={info}"


def test_gmres_fused_v2_vs_fused_v1(layout_16x16):
    """Verify GMRESSolverFusedV2 produces similar results to GMRESSolverFused."""
    from tisolvers.linear import GMRESSolverFused

    layout = layout_16x16
    A = advection_diffusion_operator_2d(kappa=0.2, adv=(0.8, 0.4))

    # V1 solver
    solver_v1 = GMRESSolverFused(layout, restart=15, reorth=True)
    solver_v1.set_operator(A)
    b1, x1 = solver_v1.build_and_place("b1", "x1")
    solver_v1.finalize()

    # V2 solver
    solver_v2 = GMRESSolverFusedV2(layout, restart=15, reorth=True)
    solver_v2.set_operator(A)
    b2, x2 = solver_v2.build_and_place("b2", "x2")
    solver_v2.finalize()

    @ti.kernel
    def init1():
        for I in ti.grouped(b1):
            b1[I] = 1.0
            x1[I] = 0.0

    @ti.kernel
    def init2():
        for I in ti.grouped(b2):
            b2[I] = 1.0
            x2[I] = 0.0

    init1()
    init2()

    info1, _iters1, _rnorm1 = solver_v1.solve(b1, x1, rtol=1e-8, maxiter=100)
    info2, _iters2, _rnorm2 = solver_v2.solve(b2, x2, rtol=1e-8, maxiter=100)

    assert info1 == 0 and info2 == 0, "Both solvers should converge"

    # Check solutions are similar
    @ti.kernel
    def diff_norm() -> ti.f64:
        s = 0.0
        for I in ti.grouped(x1):
            d = x1[I] - x2[I]
            s += d * d
        return s

    err = diff_norm() ** 0.5
    assert err < 1e-6, f"Solutions differ: err={err}"


def test_gmres_fused_v2_solution_accuracy(layout_16x16):
    """Verify that GMRESSolverFusedV2 solution actually satisfies Ax=b."""
    layout = layout_16x16
    A = advection_diffusion_operator_2d(kappa=0.2, adv=(0.5, 0.3))

    solver = GMRESSolverFusedV2(layout, restart=20)
    solver.set_operator(A)

    b, x, Ax = solver.build_and_place("b", "x", "Ax")
    solver.finalize()

    @ti.kernel
    def init():
        for I in ti.grouped(b):
            b[I] = 1.0
            x[I] = 0.0

    init()

    _info, _iters, _rnorm = solver.solve(b, x, rtol=1e-10, maxiter=200)

    # Compute Ax
    A(Ax, x)

    # Check ||Ax - b|| / ||b||
    @ti.kernel
    def residual_norm() -> ti.f64:
        s = 0.0
        for I in ti.grouped(b):
            d = Ax[I] - b[I]
            s += d * d
        return s

    @ti.kernel
    def b_norm() -> ti.f64:
        s = 0.0
        for I in ti.grouped(b):
            s += b[I] * b[I]
        return s

    rel_res = (residual_norm() ** 0.5) / (b_norm() ** 0.5)
    assert rel_res < 1e-8, f"Relative residual too large: {rel_res}"


def test_gmres_fused_v2_vector_field():
    """Test GMRESSolverFusedV2 on vector field problem."""
    layout = LayoutSpec(ndim=2, dims=(12, 12), kind="vector", vec_dim=2)

    @ti.kernel
    def A_apply(y: ti.template(), x: ti.template()):
        for i, j in x:
            # Simple diagonal operator on vector field
            y[i, j] = 2.0 * x[i, j]

    solver = GMRESSolverFusedV2(layout, restart=10)
    solver.set_operator(A_apply)

    b, x = solver.build_and_place("b", "x")
    solver.finalize()

    @ti.kernel
    def init():
        for i, j in b:
            b[i, j] = ti.Vector([1.0, 2.0])
            x[i, j] = ti.Vector([0.0, 0.0])

    init()

    info, _iters, _rnorm = solver.solve(b, x, rtol=1e-8, maxiter=50)

    assert info == 0, f"Vector field GMRES did not converge: info={info}"

    # Check solution (should be [0.5, 1.0])
    @ti.kernel
    def check() -> ti.f64:
        err = 0.0
        for i, j in x:
            err += (x[i, j][0] - 0.5) ** 2 + (x[i, j][1] - 1.0) ** 2
        return err

    assert check() ** 0.5 < 1e-6


def test_gmres_fused_v2_restart_cycle():
    """Test that restart cycles work correctly."""
    # Use a problem with non-constant RHS to require multiple restart cycles
    layout = LayoutSpec(ndim=2, dims=(24, 24), kind="scalar")

    # Advection-diffusion operator
    @ti.kernel
    def A_apply(y: ti.template(), x: ti.template()):
        for i, j in x:
            val = 4.0 * x[i, j]
            im = (i - 1 + 24) % 24
            ip = (i + 1) % 24
            jm = (j - 1 + 24) % 24
            jp = (j + 1) % 24
            val -= 0.8 * (x[im, j] + x[ip, j] + x[i, jm] + x[i, jp])
            val += 0.5 * (x[i, j] - x[im, j])
            y[i, j] = val

    # Use small restart to force multiple cycles
    solver = GMRESSolverFusedV2(layout, restart=3)
    solver.set_operator(A_apply)

    b, x = solver.build_and_place("b", "x")
    solver.finalize()

    # Non-constant RHS to make the problem harder
    @ti.kernel
    def init():
        for i, j in b:
            b[i, j] = ti.sin(ti.cast(i, ti.f64) * 0.5) + ti.cos(ti.cast(j, ti.f64) * 0.3)
            x[i, j] = 0.0

    init()

    info, iters, rnorm = solver.solve(b, x, rtol=1e-8, maxiter=200)

    assert info == 0, f"GMRES with restart did not converge: info={info}, rnorm={rnorm}"
    assert iters > 3, f"Should require more than one restart cycle, got {iters}"


# ----------------------------
# Additional comprehensive tests for GMRES
# ----------------------------


def test_gmres_different_restarts(small_layout_scalar2d):
    """Test GMRES with different restart values."""
    layout = small_layout_scalar2d
    A = advection_diffusion_operator(layout, kappa=0.25, adv=(1.5, 0.5))

    # Test restart=10
    solver1 = GMRESSolver(layout, restart=10, reorth=True, use_mgs=False, reduction_mode="kahan")
    solver1.set_operator(A)
    b1, x1 = new_fields(solver1, ["b1", "x1"])
    fill_with_sine(b1, freq=1.0)
    i1, it1, rn1 = solver1.solve(b1, x1, rtol=1e-6, atol=1e-10, maxiter=500)
    print(f"GMRES(10): info={i1}, iters={it1}, rnorm={rn1}")
    assert i1 == 0, f"GMRES(10) failed: info={i1}"

    # Test restart=30
    solver2 = GMRESSolver(layout, restart=30, reorth=True, use_mgs=False, reduction_mode="kahan")
    solver2.set_operator(A)
    b2, x2 = new_fields(solver2, ["b2", "x2"])
    fill_with_sine(b2, freq=1.0)
    i2, it2, rn2 = solver2.solve(b2, x2, rtol=1e-6, atol=1e-10, maxiter=500)
    print(f"GMRES(30): info={i2}, iters={it2}, rnorm={rn2}")
    assert i2 == 0, f"GMRES(30) failed: info={i2}"

    # Larger restart should typically converge in fewer outer iterations
    # (though total matvecs might be similar or higher)


def test_gmres_with_mgs(small_layout_scalar2d):
    """Test GMRES with Modified Gram-Schmidt orthogonalization."""
    layout = small_layout_scalar2d
    # Use stable parameters that are known to work
    A = advection_diffusion_operator(layout, kappa=0.2, adv=(1.0, 0.3))

    # Enable reorth=True for numerical stability
    solver = GMRESSolver(layout, restart=30, reorth=True, use_mgs=True, reduction_mode="pairwise")
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine(b, freq=1.5)

    info, iters, rnorm = solver.solve(b, x, rtol=1e-6, atol=1e-10, maxiter=600)
    print(f"GMRES with MGS: info={info}, iters={iters}, rnorm={rnorm}")

    assert info == 0, f"GMRES with MGS failed: info={info}"
    assert rnorm <= 1e-6 * max(1.0, solver.norm2(b))


def test_gmres_reduction_modes(small_layout_scalar2d):
    """Test GMRES with different reduction modes."""
    layout = small_layout_scalar2d
    # Use same problem as test_gmres_converges_with_restart which works well
    A = advection_diffusion_operator(layout, kappa=0.2, adv=(1.0, 0.3))

    # Pairwise - use restart=50 and freq=1.5 like the passing test
    solver1 = GMRESSolver(layout, restart=50, reorth=True, use_mgs=False, reduction_mode="pairwise")
    solver1.set_operator(A)
    b1, x1 = new_fields(solver1, ["b1", "x1"])
    fill_with_sine(b1, freq=1.5)
    i1, _it1, rn1 = solver1.solve(b1, x1, rtol=1e-6, atol=1e-10, maxiter=600)

    # Kahan - use same parameters
    solver2 = GMRESSolver(layout, restart=50, reorth=True, use_mgs=False, reduction_mode="kahan")
    solver2.set_operator(A)
    b2, x2 = new_fields(solver2, ["b2", "x2"])

    @ti.kernel
    def copyB(dst: ti.template(), src: ti.template()):
        for I in ti.grouped(dst):
            dst[I] = src[I]

    copyB(b2, b1)
    i2, _it2, rn2 = solver2.solve(b2, x2, rtol=1e-6, atol=1e-10, maxiter=600)

    assert i1 == 0 and i2 == 0, f"GMRES reduction modes failed: pairwise={i1}, kahan={i2}"
    # Both should converge, residuals should be similar
    assert abs(rn1 - rn2) <= 1e-5 * max(1.0, rn1, rn2)


def test_gmres_solution_accuracy(small_layout_scalar2d):
    """Verify that GMRES solution actually satisfies Ax=b."""
    layout = small_layout_scalar2d
    A = advection_diffusion_operator(layout, kappa=0.25, adv=(1.2, 0.6))

    solver = GMRESSolver(layout, restart=30, reorth=True, use_mgs=False, reduction_mode="kahan")
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine(b, freq=2.0)

    info, _iters, rnorm = solver.solve(b, x, rtol=1e-8, atol=1e-11, maxiter=500)
    assert info == 0

    actual_residual = compute_residual_norm(solver, A, b, x)
    b_norm = solver.norm2(b)

    print(f"GMRES accuracy: reported rnorm={rnorm}, actual residual={actual_residual}")
    assert actual_residual <= 1e-7 * b_norm, f"Solution not accurate: ||b-Ax||={actual_residual}"


def test_gmres_3d_problem(small_layout_scalar3d):
    """Test GMRES on a 3D nonsymmetric problem."""
    layout = small_layout_scalar3d
    A = advection_diffusion_3d(layout, kappa=0.25, adv=(0.8, 0.6, 0.4))

    solver = GMRESSolver(layout, restart=30, reorth=True, use_mgs=False, reduction_mode="kahan")
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine(b, freq=1.0)

    info, iters, rnorm = solver.solve(b, x, rtol=1e-6, atol=1e-9, maxiter=800)
    print(f"GMRES 3D: info={info}, iters={iters}, rnorm={rnorm}")
    assert info == 0, f"GMRES 3D failed: info={info}"

    actual_residual = compute_residual_norm(solver, A, b, x)
    b_norm = solver.norm2(b)
    assert actual_residual <= 1e-5 * b_norm


# ----------------------------
# GMRES with preconditioning
# ----------------------------


def test_gmres_with_diagonal_preconditioner(small_layout_scalar2d):
    """Test GMRES with diagonal preconditioning."""
    layout = small_layout_scalar2d
    A = advection_diffusion_operator(layout, kappa=0.15, adv=(2.0, 1.0))

    solver = GMRESSolver(layout, restart=25, reorth=True, use_mgs=False, reduction_mode="kahan")
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine(b, freq=2.0)

    # Create diagonal preconditioner
    d = solver.build_field("diag")
    solver.place_fields(d)
    solver.finalize()

    @ti.kernel
    def fill_diag(D: ti.template()):
        for i, j in D:
            D[i, j] = 0.4  # rough approximation

    fill_diag(d)
    M = DiagonalPreconditioner(layout, d)

    info, iters, rnorm = solver.solve(b, x, rtol=1e-6, atol=1e-10, maxiter=600, precond=M)
    print(f"GMRES with precond: info={info}, iters={iters}, rnorm={rnorm}")
    assert info == 0, f"Preconditioned GMRES failed: info={info}"
    assert rnorm <= 1e-6 * max(1.0, solver.norm2(b))


# ----------------------------
# Tests: GMRESSolverFused variants
# ----------------------------


def test_gmres_fused_basic_convergence(small_layout_scalar2d):
    """Test GMRESSolverFused basic convergence on nonsymmetric problem."""
    layout = small_layout_scalar2d
    A = advection_diffusion_operator(layout, kappa=0.2, adv=(1.0, 0.3))

    solver = GMRESSolverFused(
        layout, restart=30, use_two_phase=False, reorth=True, reduction_mode="pairwise"
    )
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine(b, freq=1.5)

    info, iters, rnorm = solver.solve(b, x, rtol=1e-6, atol=1e-10, maxiter=800)
    print(f"GMRESSolverFused basic: info={info}, iters={iters}, rnorm={rnorm}")
    assert info == 0, f"GMRESSolverFused failed: info={info}"
    assert rnorm <= 1e-6 * max(1.0, solver.norm2(b))


def test_gmres_fused_odd_grid():
    """Test GMRESSolverFused on odd grid sizes (non-power-of-2)."""
    layout = LayoutSpec(ndim=2, dims=(11, 13), kind="scalar")
    A = advection_diffusion_operator(layout, kappa=0.25, adv=(1.0, 0.6))

    # Use atomic mode (use_two_phase=False) to avoid nested struct_for issue
    solver = GMRESSolverFused(
        layout, restart=20, use_two_phase=False, reorth=True, reduction_mode="pairwise"
    )
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine(b, freq=1.0)

    info, iters, rnorm = solver.solve(b, x, rtol=1e-6, atol=1e-10, maxiter=400)
    print(f"GMRESSolverFused odd grid: info={info}, iters={iters}, rnorm={rnorm}")
    assert info == 0, f"GMRESSolverFused on odd grid failed: info={info}"

    actual_residual = compute_residual_norm(solver, A, b, x)
    b_norm = solver.norm2(b)
    assert actual_residual <= 1e-5 * b_norm


def test_gmres_fused_with_preconditioner(small_layout_scalar2d):
    """Test GMRESSolverFused with diagonal preconditioning."""
    layout = small_layout_scalar2d
    A = advection_diffusion_operator(layout, kappa=0.15, adv=(1.5, 0.8))

    # Use atomic mode (use_two_phase=False) to avoid nested struct_for issue
    solver = GMRESSolverFused(
        layout, restart=25, use_two_phase=False, reorth=True, reduction_mode="pairwise"
    )
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine(b, freq=2.0)

    # Create diagonal preconditioner
    d = solver.build_field("diag")
    solver.place_fields(d)
    solver.finalize()

    @ti.kernel
    def fill_diag(D: ti.template()):
        for i, j in D:
            D[i, j] = 0.5

    fill_diag(d)
    M = DiagonalPreconditioner(layout, d)

    info, iters, rnorm = solver.solve(b, x, rtol=1e-6, atol=1e-10, maxiter=600, precond=M)
    print(f"GMRESSolverFused with precond: info={info}, iters={iters}, rnorm={rnorm}")
    assert info == 0, f"GMRESSolverFused with preconditioner failed: info={info}"
    assert rnorm <= 1e-6 * max(1.0, solver.norm2(b))


def test_gmres_fused_vs_standard_gmres(small_layout_scalar2d):
    """Verify GMRESSolverFused produces similar results to standard GMRESSolver."""
    layout = small_layout_scalar2d
    A = advection_diffusion_operator(layout, kappa=0.2, adv=(1.0, 0.3))

    # Standard GMRES
    solver1 = GMRESSolver(layout, restart=30, reorth=True, use_mgs=False, reduction_mode="kahan")
    solver1.set_operator(A)
    b1, x1 = new_fields(solver1, ["b1", "x1"])
    fill_with_sine(b1, freq=1.5)
    info1, iters1, rnorm1 = solver1.solve(b1, x1, rtol=1e-6, atol=1e-10, maxiter=800)

    # Fused GMRES
    solver2 = GMRESSolverFused(
        layout, restart=30, use_two_phase=False, reorth=True, reduction_mode="pairwise"
    )
    solver2.set_operator(A)
    b2, x2 = new_fields(solver2, ["b2", "x2"])

    @ti.kernel
    def copyB(dst: ti.template(), src: ti.template()):
        for I in ti.grouped(dst):
            dst[I] = src[I]

    copyB(b2, b1)
    info2, iters2, rnorm2 = solver2.solve(b2, x2, rtol=1e-6, atol=1e-10, maxiter=800)

    print(f"Standard GMRES: info={info1}, iters={iters1}, rnorm={rnorm1}")
    print(f"Fused GMRES: info={info2}, iters={iters2}, rnorm={rnorm2}")

    assert info1 == 0 and info2 == 0, "Both should converge"

    # Verify both produce accurate solutions
    res1 = compute_residual_norm(solver1, A, b1, x1)
    res2 = compute_residual_norm(solver2, A, b2, x2)
    b_norm = solver1.norm2(b1)

    print(f"Standard residual: {res1 / b_norm:.2e}, Fused residual: {res2 / b_norm:.2e}")
    assert res1 <= 1e-5 * b_norm, "Standard GMRES should be accurate"
    assert res2 <= 1e-5 * b_norm, "Fused GMRES should be accurate"


# ----------------------------
# Tests: GMRESSolverFast (experimental) sanity tests
# ----------------------------


def test_gmres_fast_basic_convergence(small_layout_scalar2d):
    """Sanity test for experimental GMRESSolverFast."""
    layout = small_layout_scalar2d
    A = advection_diffusion_operator(layout, kappa=0.2, adv=(1.0, 0.3))

    # Use larger restart and reorth=True for better convergence
    solver = GMRESSolverFast(
        layout, restart=30, use_mgs=True, reorth=True, reduction_mode="pairwise"
    )
    solver.set_operator(A)
    b, x = new_fields(solver, ["b", "x"])
    fill_with_sine(b, freq=1.5)

    info, iters, rnorm = solver.solve(b, x, rtol=1e-5, atol=1e-10, maxiter=800)
    print(f"GMRESSolverFast: info={info}, iters={iters}, rnorm={rnorm}")
    assert info == 0, f"GMRESSolverFast failed: info={info}"
    assert rnorm <= 1e-5 * max(1.0, solver.norm2(b))


pytestmark = pytest.mark.unit


N_NONFINITE = 8


@pytest.fixture(params=[False, True], ids=["strict", "fast_math"])
def fast_math(request):
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f64, fast_math=request.param, **_TI_CACHE)
    assert bool(ti.lang.impl.current_cfg().fast_math) is request.param
    yield request.param
    gc.collect()
    ti.reset()


@ti.kernel
def _double(out: ti.template(), inp: ti.template()):
    for i in out:
        out[i] = 2.0 * inp[i]


def _rhs(bad):
    host = np.ones(N_NONFINITE)
    host[3] = bad
    b = ti.field(ti.f64, shape=N_NONFINITE)
    b.from_numpy(host)
    return b


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_gmres_fused_v2_nonfinite_rhs_fails_in_both_modes(fast_math, bad):
    solver = GMRESSolverFusedV2(LayoutSpec.scalar(1, (N_NONFINITE,)), restart=3)
    solver.set_operator(_double)
    x = ti.field(ti.f64, shape=N_NONFINITE)
    info, iterations, _residual = solver.solve(_rhs(bad), x, maxiter=6)
    assert info == 2
    assert iterations == 0


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
@pytest.mark.parametrize("where", ["g", "H"])
def test_gmres_fused_v2_back_solve_rejects_nonfinite_data(fast_math, bad, where):
    """The device back-solve rejects nonfinite ``g`` or ``H`` entries (were ordered compares)."""
    restart = 3
    solver = GMRESSolverFusedV2(LayoutSpec.scalar(1, (N_NONFINITE,)), restart=restart)
    solver.finalize()
    hessenberg = np.zeros((restart + 1, restart))
    hessenberg[:restart, :restart] = np.eye(restart) * 2.0
    g = np.ones(restart + 1)
    if where == "g":
        g[1] = bad
    else:
        hessenberg[0, 1] = bad
    solver.H.from_numpy(hessenberg)
    solver.g.from_numpy(g)
    solver._back_solve(restart)
    assert solver.backsolve_ok[None] == 0

    # Control: the same system with finite data is accepted.
    g[:] = 1.0
    hessenberg[0, 1] = 0.0
    solver.H.from_numpy(hessenberg)
    solver.g.from_numpy(g)
    solver._back_solve(restart)
    assert solver.backsolve_ok[None] == 1
    np.testing.assert_array_equal(solver.y.to_numpy(), np.full(restart, 0.5))
