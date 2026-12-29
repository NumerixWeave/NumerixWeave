"""``FGMRESSolver``: representative layouts, varying preconditioners, the restart-boundary true
residual, host stop checks, true-unit reporting and non-finite rejection in strict and fast
math.
"""

import gc
import math
import os

import numpy as np
import pytest
import taichi as ti

from tisolvers.linear import (
    FGMRESSolver,
    IdentityPreconditioner,
    LayoutSpec,
    PreconditionerBase,
)

# Taichi's offline cache stays off unless the environment sets TI_OFFLINE_CACHE:
# concurrent local runs corrupt a shared cache (lessons L404, L230); cluster jobs turn it on.
_TI_CACHE = {} if os.environ.get("TI_OFFLINE_CACHE") else {"offline_cache": False}


def _fields(layout, dtype):
    if layout.kind == "scalar":
        return ti.field(dtype, shape=layout.dims), ti.field(dtype, shape=layout.dims)
    if layout.kind == "vector":
        return (
            ti.Vector.field(layout.vec_dim, dtype, shape=layout.dims),
            ti.Vector.field(layout.vec_dim, dtype, shape=layout.dims),
        )
    return (
        ti.Matrix.field(layout.mat_dim, layout.mat_dim, dtype, shape=layout.dims),
        ti.Matrix.field(layout.mat_dim, layout.mat_dim, dtype, shape=layout.dims),
    )


@pytest.mark.parametrize(
    ("layout", "dtype"),
    [
        (LayoutSpec.scalar(1, (5,)), ti.f64),
        (LayoutSpec(2, (2, 3), "vector", vec_dim=2), ti.f32),
        (LayoutSpec(3, (2, 2, 2), "matrix", mat_dim=2), ti.f64),
    ],
)
def test_identity_representative_layouts(layout, dtype):
    solver = FGMRESSolver(layout, dtype=dtype, restart=3)
    b, x = _fields(layout, dtype)

    @ti.kernel
    def fill(field: ti.template(), value: float):
        for I in ti.grouped(field):
            field[I] = value

    @ti.kernel
    def identity(out: ti.template(), inp: ti.template()):
        for I in ti.grouped(out):
            out[I] = inp[I]

    fill(b, 2.0)
    fill(x, -0.5)
    solver.set_operator(identity)
    info, iterations, residual = solver.solve(b, x, maxiter=6)
    tolerance = 2e-5 if dtype == ti.f32 else 1e-11
    assert info == 0
    assert iterations == 1
    assert residual <= tolerance
    np.testing.assert_allclose(x.to_numpy(), 2.0, rtol=tolerance, atol=tolerance)


def test_signed_operator_zero_rhs_and_installed_preconditioner_are_preserved():
    layout = LayoutSpec.scalar(1, (4,))
    solver = FGMRESSolver(layout, restart=2)
    b, x = _fields(layout, ti.f64)

    @ti.kernel
    def negative_identity(out: ti.template(), inp: ti.template()):
        for i in out:
            out[i] = -inp[i]

    b.from_numpy(np.array([1.0, -2.0, 3.0, -4.0]))
    preconditioner = IdentityPreconditioner()
    solver.set_preconditioner(preconditioner)
    solver.set_operator(negative_identity)
    info, _iterations, residual = solver.solve(b, x, maxiter=4, precond=None)
    assert info == 0
    assert residual < 1e-12
    assert solver._precond is preconditioner
    np.testing.assert_allclose(x.to_numpy(), -b.to_numpy(), atol=1e-12)

    b.fill(0.0)
    x.fill(3.0)
    info, _iterations, residual = solver.solve(b, x, maxiter=4)
    assert info == 0
    assert residual < 1e-12
    np.testing.assert_allclose(x.to_numpy(), 0.0, atol=1e-12)


def test_plain_operator_replacement_clears_stale_masked_callback():
    solver = FGMRESSolver(LayoutSpec.scalar(1, (2,)), restart=2)

    def plain(out, inp):
        del out, inp

    def masked(out, inp, active):
        del out, inp, active

    solver.set_operator(plain, masked_apply=masked)
    assert solver._A_apply_masked is masked
    solver.set_operator(plain)
    assert solver._A_apply_masked is None


@ti.data_oriented
class DenseOperator:
    def __init__(self, matrix, dtype):
        self.n = len(matrix)
        self.a = ti.field(dtype, shape=matrix.shape)
        self.a.from_numpy(matrix)
        self.calls = 0

    @ti.kernel
    def kernel(self, out: ti.template(), inp: ti.template()):
        for i in out:
            value = ti.cast(0.0, out.dtype)
            for j in range(self.n):
                value += self.a[i, j] * inp[j]
            out[i] = value

    def __call__(self, out, inp):
        self.calls += 1
        self.kernel(out, inp)


@ti.data_oriented
class VaryingDiagonal(PreconditionerBase):
    def __init__(self):
        self.calls = ti.field(ti.i32, shape=())

    @ti.kernel
    def apply_masked(self, z: ti.template(), r: ti.template(), active: ti.template()):
        iteration = self.calls[None]
        for i in z:
            z[i] = 0.0
            if active[None] != 0:
                diagonal = 1.0 + ((i + 1) * (iteration + 1)) % 5
                z[i] = r[i] / diagonal
        if active[None] != 0:
            self.calls[None] += 1


def problem(matrix, dtype=ti.f64, restart=7, host_stop_check=True):
    solver = FGMRESSolver(
        LayoutSpec(1, (len(matrix),), "scalar"),
        dtype=dtype,
        restart=restart,
        host_stop_check=host_stop_check,
    )
    operator = DenseOperator(matrix, dtype)
    solver.set_operator(operator)
    b = ti.field(dtype, shape=(len(matrix),))
    x = ti.field(dtype, shape=(len(matrix),))
    return solver, operator, b, x


@pytest.mark.parametrize("dtype", [ti.f64, ti.f32])
def test_nonproportional_varying_preconditioner_and_raw_arnoldi_relation(dtype):
    n = 7
    matrix = np.diag(np.linspace(2.0, 5.0, n)) + np.diag(np.full(n - 1, 0.7), 1)
    solver, _operator, b, x = problem(matrix, dtype, restart=n)
    exact = np.linspace(-0.8, 1.2, n)
    b.from_numpy(matrix @ exact)
    preconditioner = VaryingDiagonal()
    solver.set_preconditioner(preconditioner)
    tolerance = 1e-10 if dtype == ti.f64 else 1e-5
    info, iterations, residual = solver.solve(b, x, rtol=tolerance, atol=0.0, maxiter=n)
    assert info == 0
    assert iterations == int(preconditioner.calls[None])
    np.testing.assert_allclose(x.to_numpy(), exact, rtol=tolerance * 10, atol=tolerance)
    true_residual = np.linalg.norm(b.to_numpy() - matrix @ x.to_numpy())
    assert true_residual <= tolerance * np.linalg.norm(b.to_numpy()) * 2
    assert residual <= tolerance * np.linalg.norm(b.to_numpy())
    # This needs the original Arnoldi H, not its Givens-rotated triangular factor.
    V = solver.V.to_numpy().reshape(n + 1, n).T
    Z = solver.Z.to_numpy().reshape(n, n).T
    H = solver.H.to_numpy()
    np.testing.assert_allclose(
        matrix @ Z[:, :iterations],
        V[:, : iterations + 1] @ H[: iterations + 1, :iterations],
        rtol=tolerance * 10,
        atol=tolerance * 10,
    )


def test_no_interim_readbacks_including_callback_chain(monkeypatch):
    # The fully device-resident schedule: nothing is read back before the
    # terminal diagnostic export, not even the per-block stop flag.
    solver, _operator, b, x = problem(np.eye(3), restart=3, host_stop_check=False)
    b.fill(1.0)
    exporting = False
    original_export = solver._export_result

    def terminal_export():
        nonlocal exporting
        exporting = True
        try:
            return original_export()
        finally:
            exporting = False

    monkeypatch.setattr(solver, "_export_result", terminal_export)
    field_type = type(b)
    for name in ("__getitem__", "to_numpy", "from_numpy"):
        original = getattr(field_type, name)

        def guarded(*args, _original=original, _name=name, **kwargs):
            assert exporting, f"interim field access: {_name}"
            return _original(*args, **kwargs)

        monkeypatch.setattr(field_type, name, guarded)
    info, _iterations, residual = solver.solve(b, x, maxiter=6)
    assert info == 0
    assert residual < 1e-10


def test_true_residual_operator_is_scheduled_only_at_restart_boundaries():
    solver, operator, b, x = problem(np.diag([2.0, 3.0, 4.0]), restart=3, host_stop_check=False)
    b.fill(1.0)
    info, _iterations, _residual = solver.solve(b, x, maxiter=7)
    assert info == 0
    # Initial residual + exactly maxiter Arnoldi callbacks + ceil(maxiter/restart)
    # boundary verification callbacks. The legacy callback executes even masked.
    assert operator.calls == 1 + 7 + math.ceil(7 / 3)
    assert solver.last_solve_diagnostics["scheduled_operator_calls"] == 1 + 7 + math.ceil(7 / 3)


def test_host_stop_check_makes_maxiter_a_bound_not_a_cost():
    # A 3-dof diagonal system is solved exactly by the first restart block of
    # length 3. With the default per-block host check the driver must stop
    # there: one initial residual, three Arnoldi slots, one certification.
    # Without it the fixed schedule would launch all 30 slots and 10 blocks.
    solver, operator, b, x = problem(np.diag([2.0, 3.0, 4.0]), restart=3)
    assert solver.host_stop_check is True
    b.fill(1.0)
    info, iterations, residual = solver.solve(b, x, rtol=1e-12, atol=0.0, maxiter=30)
    assert info == 0
    assert iterations == 3
    assert operator.calls == 1 + 3 + 1
    diagnostics = solver.last_solve_diagnostics
    assert diagnostics["restart_blocks"] == 1
    assert diagnostics["scheduled_operator_calls"] == operator.calls
    assert diagnostics["useful_operator_calls"] == operator.calls
    np.testing.assert_allclose(x.to_numpy(), 1.0 / np.array([2.0, 3.0, 4.0]), rtol=1e-12)
    assert residual <= 1e-12 * np.sqrt(3.0)


def test_host_stop_check_does_not_change_the_answer():
    n = 9
    matrix = (
        np.diag(np.linspace(2.0, 4.0, n))
        + np.diag(np.full(n - 1, 0.6), 1)
        + np.diag(np.full(n - 2, -0.15), -2)
    )
    exact = np.linspace(-1.0, 2.0, n)
    results = {}
    for host_stop_check in (False, True):
        solver, operator, b, x = problem(matrix, restart=3, host_stop_check=host_stop_check)
        b.from_numpy(matrix @ exact)
        x.fill(0.2)
        results[host_stop_check] = (
            solver.solve(b, x, rtol=1e-10, atol=0.0, maxiter=39),
            x.to_numpy().copy(),
            operator.calls,
        )
    (info_fixed, its_fixed, res_fixed), x_fixed, calls_fixed = results[False]
    (info_stop, its_stop, res_stop), x_stop, calls_stop = results[True]
    assert info_fixed == info_stop == 0
    # Same useful work and the same certified iterate; only the wasted
    # post-convergence launches differ.
    assert its_fixed == its_stop
    assert res_fixed == res_stop
    np.testing.assert_array_equal(x_fixed, x_stop)
    assert calls_stop < calls_fixed
    assert calls_fixed == 1 + 39 + math.ceil(39 / 3)


@ti.data_oriented
class ScaledIdentity(PreconditionerBase):
    """``M^{-1} = scale * I``: preconditioned and true residual norms differ by ``scale``."""

    def __init__(self, scale):
        self.scale = float(scale)

    @ti.kernel
    def apply(self, z: ti.template(), r: ti.template()):
        for i in z:
            z[i] = self.scale * r[i]


@pytest.mark.parametrize("scale", [1e-6, 1e6])
def test_reported_residual_and_atol_are_in_true_units_under_scaled_preconditioner(scale):
    # The sibling left-preconditioned GMRES once compared its preconditioned
    # Arnoldi estimate against the caller's true-residual ``atol`` -- a units
    # error that only shows when ||M^-1|| is far from 1. FGMRES is right-
    # preconditioned and certifies with a fresh unpreconditioned residual, so
    # both the acceptance and the reported number must be independent of
    # ``scale``: the same ``atol`` must accept at the same true residual.
    n = 7
    matrix = np.diag(np.linspace(2.0, 5.0, n)) + np.diag(np.full(n - 1, 0.7), 1)
    exact = np.linspace(-0.8, 1.2, n)
    atol = 1e-9 * np.linalg.norm(matrix @ exact)

    solver, _operator, b, x = problem(matrix, restart=n)
    b.from_numpy(matrix @ exact)
    solver.set_preconditioner(ScaledIdentity(scale))
    info, iterations, residual = solver.solve(b, x, rtol=0.0, atol=atol, maxiter=3 * n)
    assert info == 0
    true_residual = np.linalg.norm(b.to_numpy() - matrix @ x.to_numpy())
    assert true_residual <= atol
    # restart=n makes GMRES exact in n steps, so the solve lands on the
    # rounding floor of b - A x, far below atol: there any two evaluations of
    # the residual (device vs numpy, scale=1e-6 vs 1, x86-64 FMA contraction or
    # not) agree only to the backward-error floor n eps (|A||x| + |b|), here
    # ~1e-14, not to 1e-15 (CI x86-64 gave 2.8e-15 vs 4.9e-15).
    floor = (
        n
        * np.finfo(np.float64).eps
        * np.linalg.norm(np.abs(matrix) @ np.abs(exact) + np.abs(matrix @ exact))
    )
    assert residual == pytest.approx(true_residual, rel=1e-6, abs=floor)
    assert solver.last_solve_diagnostics["acceptance_threshold"] == pytest.approx(atol)

    # And the unscaled reference: identical acceptance point in true units.
    reference, _operator, b_ref, x_ref = problem(matrix, restart=n)
    b_ref.from_numpy(matrix @ exact)
    reference.set_preconditioner(ScaledIdentity(1.0))
    info_ref, iterations_ref, residual_ref = reference.solve(
        b_ref, x_ref, rtol=0.0, atol=atol, maxiter=3 * n
    )
    assert info_ref == 0
    assert iterations_ref == iterations
    assert residual_ref == pytest.approx(residual, rel=1e-6, abs=floor)


@pytest.mark.parametrize("x0", [0.2, 50.0])
def test_relative_scale_is_max_of_initial_residual_and_rhs(x0):
    # ``LinearSolverBase.stopping_threshold`` scales ``rtol`` by
    # ``max(||r0||, ||b||)``. With ``x0=50`` the initial residual dwarfs the
    # right-hand side, so a solver scaling by ``||b|| alone would report a
    # threshold ~100x too tight; with ``x0=0.2`` the two agree to a few
    # percent and the case documents the convention rather than testing it.
    n = 5
    matrix = np.diag(np.linspace(2.0, 4.0, n)) + np.diag(np.full(n - 1, 0.3), 1)
    solver, _operator, b, x = problem(matrix, restart=n)
    b.from_numpy(matrix @ np.linspace(-1.0, 1.0, n))
    x.fill(x0)
    r0 = np.linalg.norm(b.to_numpy() - matrix @ x.to_numpy())
    bnorm = np.linalg.norm(b.to_numpy())
    if x0 > 1.0:
        assert r0 > 50.0 * bnorm
    rtol = 1e-3
    info, _iterations, residual = solver.solve(b, x, rtol=rtol, atol=0.0, maxiter=2 * n)
    assert info == 0
    threshold = solver.last_solve_diagnostics["acceptance_threshold"]
    assert threshold == pytest.approx(rtol * max(r0, bnorm), rel=1e-12)
    assert residual <= threshold


def test_diagnostics_expose_the_shared_newton_krylov_work_keys():
    n = 9
    matrix = np.diag(np.linspace(2.0, 4.0, n)) + np.diag(np.full(n - 1, 0.6), 1)
    solver, operator, b, x = problem(matrix, restart=3)
    b.from_numpy(matrix @ np.linspace(-1.0, 2.0, n))
    x.fill(0.2)
    r0 = np.linalg.norm(b.to_numpy() - matrix @ x.to_numpy())
    bnorm = np.linalg.norm(b.to_numpy())
    rtol, atol = 1e-10, 1e-14
    info, iterations, residual = solver.solve(b, x, rtol=rtol, atol=atol, maxiter=39)
    assert info == 0
    d = solver.last_solve_diagnostics
    assert d["info"] == info
    assert d["iterations"] == iterations
    assert d["arnoldi_operator_applications"] == iterations
    # Every useful operator call is either an Arnoldi slot or a true-residual
    # verification (initial residual + one per certified block).
    assert d["true_residual_verification_applications"] == 1 + d["restart_blocks"]
    assert (
        d["arnoldi_operator_applications"] + d["true_residual_verification_applications"]
        == d["useful_operator_calls"]
        == operator.calls
    )
    assert d["initial_true_residual"] == pytest.approx(r0, rel=1e-12)
    assert d["final_true_residual"] == residual
    assert d["acceptance_threshold"] == pytest.approx(max(atol, rtol * max(r0, bnorm)), rel=1e-12)
    assert d["host_stop_check"] is True


@ti.data_oriented
class InvalidCandidateOperator:
    def __init__(self):
        self.useful_calls = ti.field(ti.i32, shape=())

    @ti.kernel
    def apply_masked(self, out: ti.template(), inp: ti.template(), active: ti.template()):
        call = self.useful_calls[None]
        for i in out:
            out[i] = 0.0
            if active[None] != 0:
                out[i] = inp[i]
                if call == 2:  # initial Ax, Arnoldi Az, then candidate certification
                    out[i] = float("inf")
        if active[None] != 0:
            self.useful_calls[None] += 1

    @ti.kernel
    def apply(self, out: ti.template(), inp: ti.template()):
        for i in out:
            out[i] = inp[i]


def test_nonfinite_candidate_preserves_last_verified_solution_and_norm():
    solver, _operator, b, x = problem(np.eye(1), restart=2)
    operator = InvalidCandidateOperator()
    solver.set_operator(operator.apply, masked_apply=operator.apply_masked)
    b.fill(1.0)
    x.fill(0.25)
    info, _iterations, residual = solver.solve(b, x, maxiter=4)
    assert info == 2
    assert x[0] == pytest.approx(0.25)
    assert residual == pytest.approx(0.75)
    assert operator.useful_calls[None] == 3


@pytest.mark.parametrize("scale", [1e-80, 1.0, 1e80])
def test_restarted_nonsymmetric_scaled_system_matches_dense_reference(scale):
    n = 9
    matrix = scale * (
        np.diag(np.linspace(2.0, 4.0, n))
        + np.diag(np.full(n - 1, 0.6), 1)
        + np.diag(np.full(n - 2, -0.15), -2)
    )
    solver, _operator, b, x = problem(matrix, restart=3)
    exact = np.linspace(-1.0, 2.0, n)
    b.from_numpy(matrix @ exact)
    x.fill(0.2)
    info, iterations, residual = solver.solve(b, x, rtol=1e-10, atol=0.0, maxiter=39)
    assert info == 0
    assert iterations > solver.restart
    np.testing.assert_allclose(x.to_numpy(), exact, rtol=1e-9, atol=1e-9)
    true_residual = np.linalg.norm(b.to_numpy() - matrix @ x.to_numpy())
    assert true_residual <= 1e-10 * np.linalg.norm(b.to_numpy())
    assert residual == pytest.approx(true_residual, rel=1e-4, abs=1e-14 * scale)


@pytest.mark.parametrize("scale", [1e-80, 1e80])
def test_f64_fields_under_an_f32_default_keep_the_small_qr_in_f64(taichi_suite_init, scale):
    # The Givens denominator and the pivot row maximum were default-float locals: under
    # default_fp=ti.f32 a Hessenberg entry of 1e80 overflowed (info 2) and one of 1e-80
    # flushed to zero (wrong rotations, maxiter).
    taichi_suite_init(default_fp=ti.f32)
    n = 9
    matrix = scale * (
        np.diag(np.linspace(2.0, 4.0, n))
        + np.diag(np.full(n - 1, 0.6), 1)
        + np.diag(np.full(n - 2, -0.15), -2)
    )
    solver, _operator, b, x = problem(matrix, restart=3)
    exact = np.linspace(-1.0, 2.0, n)
    b.from_numpy(matrix @ exact)
    info, _iterations, residual = solver.solve(b, x, rtol=1e-10, atol=0.0, maxiter=39)
    assert info == 0
    np.testing.assert_allclose(x.to_numpy(), exact, rtol=1e-9, atol=1e-9)
    assert residual <= 1e-10 * np.linalg.norm(b.to_numpy())


def test_f32_default_fp_with_matrix_entries():
    # f64 default_fp can hide incorrectly typed local accumulators on CPU.
    gc.collect()
    ti.reset()
    ti.init(arch=ti.cpu, default_fp=ti.f32, **_TI_CACHE, cpu_max_num_threads=2)
    layout = LayoutSpec(3, (2, 2, 2), "matrix", mat_dim=3)
    solver = FGMRESSolver(layout, dtype=ti.f32, restart=3)
    b = ti.Matrix.field(3, 3, ti.f32, shape=layout.dims)
    x = ti.Matrix.field(3, 3, ti.f32, shape=layout.dims)
    rhs = np.random.default_rng(81).normal(size=(*layout.dims, 3, 3)).astype(np.float32)
    b.from_numpy(rhs)

    @ti.kernel
    def diagonal(out: ti.template(), inp: ti.template()):
        for I in ti.grouped(inp):
            out[I] = (2.0 + I[0]) * inp[I]

    solver.set_operator(diagonal)
    info, _iterations, residual = solver.solve(b, x, rtol=1e-5, atol=0.0, maxiter=6)
    assert info == 0
    expected = rhs / np.asarray([2, 3], dtype=np.float32)[:, None, None, None, None]
    np.testing.assert_allclose(x.to_numpy(), expected, rtol=1e-5, atol=1e-6)
    assert residual <= 1e-5 * np.linalg.norm(rhs)


pytestmark = pytest.mark.unit


N = 8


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
    host = np.ones(N)
    host[3] = bad
    b = ti.field(ti.f64, shape=N)
    b.from_numpy(host)
    return b


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("host_stop_check", [True, False])
def test_fgmres_nonfinite_rhs_fails_in_both_modes(fast_math, bad, host_stop_check):
    solver = FGMRESSolver(LayoutSpec.scalar(1, (N,)), restart=3, host_stop_check=host_stop_check)
    solver.set_operator(_double)
    x = ti.field(ti.f64, shape=N)
    info, iterations, _residual = solver.solve(_rhs(bad), x, maxiter=6)
    assert info == 2
    assert iterations == 0
    assert solver.last_solve_diagnostics["info"] == 2


BAD_TOLERANCES = {
    "nan_atol": {"rtol": 0.0, "atol": float("nan")},
    "nan_rtol": {"rtol": float("nan"), "atol": 0.0},
    "inf_atol": {"rtol": 0.0, "atol": float("inf")},
    "inf_rtol": {"rtol": float("inf"), "atol": 0.0},
}


@pytest.mark.parametrize("name", sorted(BAD_TOLERANCES))
@pytest.mark.parametrize("host_stop_check", [True, False])
def test_a_nonfinite_tolerance_is_a_failed_solve(fast_math, name, host_stop_check):
    solver = FGMRESSolver(LayoutSpec.scalar(1, (N,)), restart=3, host_stop_check=host_stop_check)
    solver.set_operator(_double)
    x = ti.field(ti.f64, shape=N)
    x.fill(0.25)
    # b - A x = 0.5 in each of the 8 entries.
    info, iterations, residual = solver.solve(_rhs(1.0), x, maxiter=6, **BAD_TOLERANCES[name])
    assert (info, iterations) == (2, 0)
    assert residual == pytest.approx(0.5 * math.sqrt(N), rel=1e-12)
    np.testing.assert_array_equal(x.to_numpy(), 0.25)
    diagnostics = solver.last_solve_diagnostics
    assert diagnostics["info"] == 2
    assert diagnostics["restart_blocks"] == 0
    assert diagnostics["scheduled_operator_calls"] == diagnostics["useful_operator_calls"] == 1
    assert math.isnan(diagnostics["acceptance_threshold"])

    # The failure leaves nothing behind: the next solve converges.
    info, _iterations, _residual = solver.solve(_rhs(1.0), x, rtol=1e-12, atol=0.0, maxiter=6)
    assert info == 0
    np.testing.assert_allclose(x.to_numpy(), 0.5, rtol=1e-12)


@pytest.mark.parametrize(
    "tolerances",
    [
        {"rtol": -1e-8, "atol": 0.0},
        {"rtol": 0.0, "atol": -1e-8},
        {"rtol": float("-inf"), "atol": 0.0},
        {"rtol": float("nan"), "atol": -1.0},
    ],
    ids=["rtol", "atol", "minus_inf", "beside_a_nan"],
)
def test_a_negative_tolerance_is_refused_before_any_product(fast_math, tolerances):
    solver = FGMRESSolver(LayoutSpec.scalar(1, (N,)), restart=3)

    def unused(out, inp):
        raise AssertionError("the operator was applied")

    solver.set_operator(unused)
    with pytest.raises(ValueError, match="nonnegative"):
        solver.solve(_rhs(1.0), ti.field(ti.f64, shape=N), maxiter=6, **tolerances)
