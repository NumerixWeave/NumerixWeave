"""GMRES (``GMRESSolver``, ``GMRESSolverFused``, ``GMRESSolverFusedV2``):
accurate restarted solves, block-MGS Arnoldi, signed pivots, true-residual certification in
the caller's units and non-finite rejection.
"""

import gc
import math
import os
from types import SimpleNamespace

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
from tisolvers.linear.gmres import (
    ADD_CORRECTION,
    CHECK_REORTH,
    STEP_CONTINUE,
    STEP_CONVERGED,
    STEP_NONFINITE,
    STEP_REORTH,
    _gmres_small_solve_backend,
)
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


@pytest.mark.parametrize("solver_type", [GMRESSolver, GMRESSolverFused])
def test_back_solve_preserves_negative_pivot_sign(solver_type) -> None:
    assert solver_type.back_solve([[-1.0]], [1.0], 1) == pytest.approx([-1.0])


@pytest.mark.parametrize("solver_type", [GMRESSolver, GMRESSolverFused])
def test_back_solve_rejects_singular_pivot(solver_type) -> None:
    with pytest.raises(ArithmeticError, match="singular"):
        solver_type.back_solve([[0.0]], [1.0], 1)


@pytest.mark.parametrize("solver_type", [GMRESSolver, GMRESSolverFused])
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


def _negative_scalar_problem(solver_type=GMRESSolver, dtype=ti.f64, **options):
    layout = LayoutSpec(ndim=1, dims=(1,), kind="scalar")
    kwargs = {"restart": 2, "reorth": True, **options}
    if solver_type is GMRESSolver:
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
    [GMRESSolver, GMRESSolverFused, GMRESSolverFusedV2],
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


@pytest.mark.parametrize("solver_type", [GMRESSolver, GMRESSolverFused])
def test_estimated_zero_cannot_override_true_residual(monkeypatch, solver_type) -> None:
    options = {"small_solve_backend": "host"} if solver_type is GMRESSolver else {}
    solver, b, x = _negative_scalar_problem(solver_type, **options)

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
    if solver.small_solve_backend == "device":
        monkeypatch.setattr(solver, "_back_solve_and_accumulate", lambda _m, _x: 1)
    else:
        monkeypatch.setattr(solver, "back_solve", lambda *_args: [0.0])
    info, iterations, residual = solver.solve(b, x, rtol=1.0e-12, atol=0.0, maxiter=1)

    assert info != 0
    assert iterations == 1
    assert x[0] == pytest.approx(0.0, abs=1.0e-14)
    assert residual == pytest.approx(1.0, abs=1.0e-14)


@pytest.mark.parametrize(
    "solver_type",
    [GMRESSolver, GMRESSolverFused, GMRESSolverFusedV2],
)
def test_first_cycle_rejection_returns_initial_true_not_preconditioned_residual(
    monkeypatch, solver_type
) -> None:
    options = {"small_solve_backend": "host"} if solver_type is GMRESSolver else {}
    solver, b, x = _negative_scalar_problem(solver_type, **options)
    preconditioner = _ScalePreconditioner(7.0)

    if solver.small_solve_backend == "device":
        monkeypatch.setattr(solver, "_back_solve_and_accumulate", lambda _m, _x: 0)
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
    [GMRESSolver, GMRESSolverFused, GMRESSolverFusedV2],
)
def test_nonfinite_arnoldi_data_is_rejected_before_correction(solver_type) -> None:
    layout = LayoutSpec(ndim=1, dims=(1,), kind="scalar")
    kwargs = {"restart": 2, "reorth": True}
    if solver_type is GMRESSolver:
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
    [GMRESSolver, GMRESSolverFused, GMRESSolverFusedV2],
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
def cpu_f64(taichi_suite_init):
    taichi_suite_init(arch=ti.cpu, default_fp=ti.f64, **_TI_CACHE)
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
@pytest.mark.bit_identity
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
@pytest.mark.parametrize("backend", ["host", "device"])
def test_gmres_fused_v2_back_solve_rejects_nonfinite_data(fast_math, bad, where, backend):
    """Reject nonfinite triangular data in both floating-point modes."""
    if backend == "device":
        _require_device_gmres()
    restart = 3
    solver = GMRESSolverFusedV2(
        LayoutSpec.scalar(1, (N_NONFINITE,)), restart=restart, small_solve_backend=backend
    )
    solver.finalize()
    hessenberg = np.zeros((restart + 1, restart))
    hessenberg[:restart, :restart] = np.eye(restart) * 2.0
    g = np.ones(restart + 1)
    if where == "g":
        g[1] = bad
    else:
        hessenberg[0, 1] = bad
    if backend == "host":
        with pytest.raises(ArithmeticError, match="non-finite"):
            solver.back_solve(hessenberg.tolist(), g.tolist(), restart)
    else:
        solver.H.from_numpy(hessenberg)
        solver.g.from_numpy(g)
        x = ti.field(ti.f64, shape=N_NONFINITE)
        assert solver._back_solve_and_accumulate(restart, x) == 0

    # Control: the same system with finite data is accepted.
    g[:] = 1.0
    hessenberg[0, 1] = 0.0
    if backend == "host":
        y = solver.back_solve(hessenberg.tolist(), g.tolist(), restart)
    else:
        solver.H.from_numpy(hessenberg)
        solver.g.from_numpy(g)
        assert solver._back_solve_and_accumulate(restart, x) == 1
        y = solver.y.to_numpy()
    np.testing.assert_array_equal(y, np.full(restart, 0.5))


def test_gmres_backend_selection(monkeypatch):
    monkeypatch.delattr(ti, "nw", raising=False)
    assert _gmres_small_solve_backend("host", ti.f32) == "host"
    assert _gmres_small_solve_backend("auto", ti.f64) == "host"
    with pytest.raises(ValueError, match="device GMRES"):
        _gmres_small_solve_backend("device", ti.f64)
    with pytest.raises(ValueError, match="unknown"):
        _gmres_small_solve_backend("other", ti.f64)
    nw = SimpleNamespace(capabilities=lambda: {"version": 7}, supports=lambda *a, **kw: True)
    monkeypatch.setattr(ti, "nw", nw, raising=False)
    assert _gmres_small_solve_backend("auto", ti.f64) == "host"
    with pytest.raises(ValueError, match="device GMRES"):
        _gmres_small_solve_backend("device", ti.f64)
    nw.capabilities = lambda: {"version": 8}
    nw.supports = lambda *a, **kw: False
    assert _gmres_small_solve_backend("auto", ti.f32) == "host"
    arch = ti.lang.impl.current_cfg().arch
    nw.supports = lambda op, **kw: (
        op == "solvers.givens_rotation" and kw == {"arch": arch, "dtype": ti.f64}
    )
    if arch in (ti.cpu, ti.cuda):
        assert _gmres_small_solve_backend("auto", ti.f32) == "device"
        assert _gmres_small_solve_backend("device", ti.f64) == "device"


def _require_device_gmres():
    nw = getattr(ti, "nw", None)
    arch = ti.lang.impl.current_cfg().arch
    if (
        nw is None
        or nw.capabilities().get("version", 0) < 8
        or arch not in (ti.cpu, ti.cuda)
        or not nw.supports("solvers.givens_rotation", dtype=ti.f64, arch=arch)
    ):
        pytest.skip("requires capabilities version 8 with device Givens rotations")


@pytest.fixture(params=[False, True], ids=["strict", "fast"])
def device_math(request, taichi_suite_init):
    _require_device_gmres()
    taichi_suite_init(fast_math=request.param)


@pytest.mark.parametrize("bad", [None, "H", "g", "pivot"])
def test_device_triangular_correction(device_math, bad):
    solver = GMRESSolver(
        LayoutSpec(ndim=1, dims=(1,), kind="scalar"), restart=2, small_solve_backend="device"
    )
    (x,) = solver.build_and_place("x")
    solver.finalize()
    solver.H[0, 0], solver.H[0, 1], solver.H[1, 1] = -2, 3, 4
    solver.g[0], solver.g[1] = 4, 8
    solver.V[0] = [1, 2, 0]
    x[0] = 10
    if bad == "H":
        solver.H[0, 1] = float("nan")
    elif bad == "g":
        solver.g[1] = float("inf")
    elif bad == "pivot":
        solver.H[1, 1] = 1e-16
    assert solver._back_solve_and_accumulate(2, x) == int(bad is None)
    assert x[0] == (15 if bad is None else 10)


@pytest.mark.parametrize("accepted", [False, True])
def test_device_first_cycle_true_residual(monkeypatch, device_math, accepted):
    solver, b, x = _negative_scalar_problem(small_solve_backend="device")
    value = int(accepted)

    @ti.func
    def substitute(k):
        solver.y[k - 1] = 0
        solver._backsolve_ok[None] = value

    monkeypatch.setattr(solver, "_back_solve_device", substitute)
    result = solver.solve(b, x, rtol=1e-12, atol=0, maxiter=1, precond=_ScalePreconditioner(7))
    assert result == (1 if accepted else 2, 1, 1.0)
    assert x[0] == 0
    assert solver.last_solve_diagnostics["singular_pivot_rejections"] == int(not accepted)
    assert solver.last_solve_diagnostics["estimated_pass_true_fail_events"] == int(accepted)


@pytest.mark.parametrize(
    "kind,dims",
    [
        ("scalar", (16,)),
        ("scalar", (16, 2)),
        ("scalar", (16, 2, 2)),
        ("vector", (16, 2)),
        ("matrix", (16, 2)),
    ],
)
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("reorth", [False, True])
@pytest.mark.parametrize("mode", ["kahan", "pairwise"])
@pytest.mark.parametrize("preconditioner", ["identity", "diagonal", "scaled"])
def test_device_restarted_gmres_parity(kind, dims, dtype, reorth, mode, preconditioner):
    _check_restarted_parity(kind, dims, dtype, reorth, mode, preconditioner, "dgks")


@pytest.mark.parametrize("kind", ["scalar", "vector", "matrix"])
@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("mode", ["kahan", "pairwise"])
def test_unconditional_reorth_parity(kind, dtype, mode):
    _check_restarted_parity(kind, (16, 2), dtype, True, mode, "scaled", "always")


def _check_restarted_parity(kind, dims, dtype, reorth, mode, preconditioner, policy):
    _require_device_gmres()
    layout = LayoutSpec(ndim=len(dims), dims=dims, kind=kind, vec_dim=2, mat_dim=2)

    @ti.kernel
    def diagonal(y: ti.template(), x: ti.template()):
        for I in ti.grouped(x):
            y[I] = (1 + I[0]) * x[I]

    pc = None
    if preconditioner != "identity":
        d = ti.field(dtype, shape=dims)
        indices = np.indices(dims)[0]
        d.from_numpy(
            np.asarray(
                1 + indices / 32 if preconditioner == "diagonal" else np.full(dims, 7),
                dtype=np.float64 if dtype == ti.f64 else np.float32,
            )
        )
        pc = DiagonalPreconditioner(layout, d)
    results = []
    for backend in ("host", "device"):
        solver = GMRESSolver(
            layout,
            dtype=dtype,
            restart=2,
            max_restart=4,
            reorth=reorth,
            reorth_policy=policy,
            reduction_mode=mode,
            small_solve_backend=backend,
        )
        solver.set_operator(diagonal)
        b, x = solver.build_and_place("b", "x")
        solver.finalize()
        assert solver.escalate_restart() == 4
        rhs = b.to_numpy()
        rhs[...] = np.linspace(1, 2, rhs.size).reshape(rhs.shape)
        b.from_numpy(rhs)
        rtol = 1e-10 if dtype == ti.f64 else 1e-5
        info, iters, residual = solver.solve(b, x, rtol=rtol, atol=0, maxiter=200, precond=pc)
        solution = x.to_numpy()
        diagonal_values = np.arange(1, 17).reshape((16,) + (1,) * (rhs.ndim - 1))
        assert info == 0 and iters > 2 * solver.restart
        threshold = rtol * np.linalg.norm(rhs)
        assert residual <= threshold
        assert np.linalg.norm(rhs - diagonal_values * solution) <= threshold * 1.01
        results.append((iters, residual, solution, solver.last_solve_diagnostics))
    host, device = results
    assert abs(host[0] - device[0]) <= 1
    # A fused multiply-add may round once while the host rounds both operations.
    residual_tol, solution_tol, absolute = (
        (1e-10, 1e-8, 1e-12) if dtype == ti.f64 else (1e-4, 1e-4, 1e-5)
    )
    assert device[1] == pytest.approx(host[1], rel=residual_tol, abs=absolute)
    np.testing.assert_allclose(device[2], host[2], rtol=solution_tol, atol=max(absolute, 1e-10))
    assert device[3].keys() == host[3].keys()
    for key, expected in host[3].items():
        actual = device[3][key]
        assert type(actual) is type(expected)
        if isinstance(expected, float):
            assert actual == pytest.approx(expected, rel=residual_tol, abs=absolute)
        elif key in ("iterations", "arnoldi_operator_applications"):
            assert actual == device[0] and expected == host[0]
        elif key == "true_residual_verification_applications" and device[0] != host[0]:
            assert abs(actual - expected) <= 1
        else:
            assert actual == expected


@pytest.mark.parametrize("scale", [1e-80, 1.0, 1e80])
def test_device_scaled_happy_breakdown(device_math, scale):
    solver, b, x = _negative_scalar_problem(small_solve_backend="device")

    @ti.kernel
    def scaled(y: ti.template(), v: ti.template()):
        for i in v:
            y[i] = -ti.f64(scale) * v[i]

    solver.set_operator(scaled)
    b[0] = scale
    info, iters, residual = solver.solve(b, x, rtol=1e-12, atol=0, maxiter=2)
    assert (info, iters) == (0, 1)
    assert x[0] == pytest.approx(-1.0, abs=1e-14)
    assert residual <= 1e-12 * scale


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_device_nonfinite_operator(device_math, value):
    solver, b, x = _negative_scalar_problem(small_solve_backend="device")

    def apply(out, inp):
        if inp is x:
            out.fill(0)
        else:
            out.fill(value)

    solver.set_operator(apply)
    assert solver.solve(b, x) == (2, 1, 1.0)
    assert x[0] == 0


@pytest.mark.parametrize("dtype", [ti.f32, ti.f64])
@pytest.mark.parametrize("pivot", [0, 1e-8])
def test_device_pivot_tolerance(device_math, dtype, pivot):
    solver, _, x = _negative_scalar_problem(dtype=dtype, small_solve_backend="device")
    solver.H[0, 0], solver.H[1, 1] = 1, pivot
    solver.V[0] = [0, 1, 0]
    solver.g[1] = 1
    accepted = dtype == ti.f64 and pivot != 0
    assert solver._back_solve_and_accumulate(2, x) == int(accepted)
    assert x[0] == pytest.approx(1 / pivot if accepted else 0)


@pytest.mark.parametrize(
    "diagonal,zero_norm", [("positive", False), ("negative", False), ("nan", False), ("nan", True)]
)
def test_device_overflow_in_previous_rotation(device_math, monkeypatch, diagonal, zero_norm):
    solver = GMRESSolver(
        LayoutSpec(ndim=1, dims=(4,), kind="scalar"),
        restart=2,
        reduction_mode="pairwise",
        small_solve_backend="device",
    )
    b, x = solver.build_and_place("b", "x")
    solver.finalize()
    b.fill(1)
    solver.set_operator(_nonsym_tridiag_1d(solver.layout))
    finish = solver._finish_arnoldi_step

    def overflow(j, pass_kind):
        if j == 1:
            solver.sn[0] = 0
            solver.cs[0] = {"positive": 1e308, "negative": -1e308, "nan": math.nan}[diagonal]
            solver.h_device[0] = solver.h_device[1] = 4
            if zero_norm:
                solver.dot_acc[None] = 0
        return finish(j, pass_kind)

    monkeypatch.setattr(solver, "_finish_arnoldi_step", overflow)
    assert solver.solve(b, x, rtol=0, atol=0, maxiter=2) == (2, 2, 2.0)
    assert solver.last_solve_diagnostics["singular_pivot_rejections"] == int(
        diagonal != "nan" or zero_norm
    )
    np.testing.assert_array_equal(x.to_numpy(), 0)


def test_device_givens_column(device_math):
    solver = GMRESSolver(
        LayoutSpec(ndim=1, dims=(1,), kind="scalar"),
        restart=2,
        reduction_mode="pairwise",
        small_solve_backend="device",
    )
    solver.finalize()
    solver.h_device[0] = 3
    solver.w[0] = 4
    solver.dot_acc[None] = 16
    solver.g[0] = 10
    assert solver._finish_arnoldi_step(0, 0) == STEP_CONTINUE
    assert solver.H[0, 0] == pytest.approx(5)
    assert solver.g[0] == pytest.approx(6)
    assert solver.g[1] == pytest.approx(-8)
    assert solver.V[0][1] == pytest.approx(1)


@pytest.mark.parametrize("bad", ["c", "s", "r", "g"])
def test_device_nonfinite_rotation_result(device_math, monkeypatch, bad):
    solver, _, _ = _negative_scalar_problem(small_solve_backend="device", reduction_mode="pairwise")
    c, s, r = (
        math.nan if bad == name else value
        for name, value in zip(("c", "s", "r"), (0.6, 0.8, 5.0), strict=True)
    )

    @ti.func
    def rotation(a, b):
        return ti.f64(c), ti.f64(s), ti.f64(r)

    monkeypatch.setattr(ti.nw.solvers, "givens_rotation", rotation)
    solver.h_device[0], solver.dot_acc[None] = 3, 16
    solver.g[0] = math.inf if bad == "g" else 1
    assert solver._finish_arnoldi_step(0, 0) == STEP_NONFINITE


@pytest.mark.parametrize("mode", ["kahan", "pairwise"])
def test_device_nonzero_reorth_correction(device_math, mode):
    solver, _, _ = _negative_scalar_problem(small_solve_backend="device", reduction_mode=mode)
    # A deliberately short basis vector leaves an exactly representable projection.
    solver.V[0] = [0.75, 0, 0]
    solver.w[0] = 1
    solver._arnoldi_block_dot_with_norm(0)
    if mode == "kahan":
        solver._reduce_lanes_into(solver.h_device, 1)
    solver._arnoldi_block_axpy_and_norm(0)
    assert solver._finish_arnoldi_step(0, CHECK_REORTH) == STEP_REORTH
    if mode == "kahan":
        solver._reduce_lanes_into(solver.h_device, 1)
    assert solver.h_device[0] == 21 / 64
    solver._arnoldi_block_axpy_and_norm(0)
    solver.g[0] = 1
    assert solver._finish_arnoldi_step(0, ADD_CORRECTION) == STEP_CONTINUE
    assert solver.H[0, 0] == pytest.approx(math.hypot(0.75 + 21 / 64, (7 / 16) ** 2))


@pytest.mark.parametrize("restart_beta", [0.0, -1.0, math.nan, math.inf, 1e-301])
def test_device_estimated_convergence_restart(device_math, monkeypatch, restart_beta):
    solver = GMRESSolver(LayoutSpec.scalar(1, (2,)), restart=2, small_solve_backend="device")
    b, x = solver.build_and_place("b", "x")
    solver.finalize()
    b[0] = 1

    @ti.kernel
    def apply(out: ti.template(), inp: ti.template()):
        out[0], out[1] = inp[0], inp[0] / 8 + inp[1]

    solver.set_operator(apply)

    # Leave x at zero so the true residual rejects the first estimate.
    def leave_candidate_unchanged(k, dst):
        if len(seeds) == 1:
            assert solver._step_status[None] == STEP_CONVERGED
        return 1

    monkeypatch.setattr(solver, "_back_solve_and_accumulate", leave_candidate_unchanged)
    norm = solver.norm2
    seed = solver._init_cycle_and_seed_V0
    seeds = []

    def norm2(field):
        if field is solver.z0 and seeds:
            return restart_beta
        return norm(field)

    def seed_cycle(beta, inv, tol):
        seeds.append((beta, inv))
        if len(seeds) == 1:
            seed(beta, inv, tol)
        else:
            # Exercise the next step with a representable basis after observing its arguments.
            seed(1, 1, tol)

    monkeypatch.setattr(solver, "norm2", norm2)
    monkeypatch.setattr(solver, "_init_cycle_and_seed_V0", seed_cycle)
    result = solver.solve(b, x, rtol=0.2, atol=0, maxiter=2)
    assert solver.last_solve_diagnostics["residual_replacement_restarts"] == 1
    if restart_beta == 1e-301:
        assert seeds == [(1, 1), (restart_beta, 1 / restart_beta)]
        assert result == (1, 2, 1)
    else:
        assert seeds == [(1, 1)]
        assert result == (2, 1, 1)


@pytest.mark.parametrize("failure", ["no_operator", "bad_tolerance", "zero_beta"])
def test_gmres_shared_input_failures(failure):
    solver, b, x = _negative_scalar_problem(small_solve_backend="host")
    if failure == "no_operator":
        solver.set_operator(None)
        info, iters, residual = solver.solve(b, x)
        assert (info, iters) == (-1, 0)
        assert math.isnan(residual)
    elif failure == "bad_tolerance":
        assert solver.solve(b, x, rtol=float("nan")) == (2, 0, 1.0)
    else:
        assert solver.solve(b, x, precond=_ScalePreconditioner(0)) == (2, 0, 1.0)
    assert x[0] == 0


def test_device_nonfinite_verification(device_math):
    solver, b, x = _negative_scalar_problem(small_solve_backend="device")
    apply = solver._A_apply
    calls = 0

    def invalid_verification(out, inp):
        nonlocal calls
        calls += 1
        if calls == 3:
            out.fill(float("nan"))
        else:
            apply(out, inp)

    solver.set_operator(invalid_verification)
    info, iters, residual = solver.solve(b, x)
    assert (info, iters) == (2, 1)
    assert math.isnan(residual)
    assert x[0] == -1


def test_fused_presets():
    layout = LayoutSpec.scalar(1, (2,))
    for cls, backend in ((GMRESSolverFused, "host"), (GMRESSolverFusedV2, "auto")):
        solver = cls(layout)
        assert solver.restart == 30 and not solver.can_escalate_restart()
        assert solver.reorth and solver.reorth_policy == "always"
        assert solver.small_solve_backend == _gmres_small_solve_backend(backend, ti.f64)
    assert (
        GMRESSolverFused(layout, reduction_mode="pairwise", use_two_phase=True).reduction_mode
        == "kahan"
    )
    with pytest.raises(ValueError, match="reorth_policy"):
        GMRESSolver(layout, reorth_policy="sometimes")


# ---------------------------------------------------------------------------
# f64 fields under an f32 default: Arnoldi coefficients keep f64 precision
# ---------------------------------------------------------------------------


def _relative_error(got: float, a: np.ndarray, b: np.ndarray) -> float:
    exact = math.fsum(float(x) * float(y) for x, y in zip(a.tolist(), b.tolist(), strict=True))
    return abs(got - exact) / abs(exact)


@pytest.mark.parametrize("reduction_mode", ["kahan", "pairwise"])
def test_projection_coefficient_keeps_f64_precision_under_f32_default(
    taichi_suite_init, reduction_mode
):
    # Entries in [1, 2) with full 53-bit mantissas and positive products: the f64 dot is
    # well conditioned (relative error about 1e-15), while one product rounded to f32
    # anywhere costs about 1e-8. Subnormals play no part, so the result does not depend on
    # whether the machine flushes them.
    taichi_suite_init(default_fp=ti.f32)
    n = 64
    solver = GMRESSolver(
        LayoutSpec(ndim=1, dims=(n,), kind="scalar"),
        dtype=ti.f64,
        restart=2,
        reduction_mode=reduction_mode,
    )
    (w,) = new_fields(solver, ["w"])
    rng = np.random.default_rng(20261219)
    v = 1.0 + rng.random(n)
    values = 1.0 + rng.random(n)
    basis = solver.V.to_numpy()
    basis[:, 0] = v
    solver.V.from_numpy(basis)
    w.from_numpy(values)

    coefficient = solver._dot_V(0, w)
    assert _relative_error(coefficient, v, values) < 1e-13
