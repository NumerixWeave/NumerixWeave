"""The finite-difference product takes ``F(x)`` from the solver, not from an evaluation.

``J v = (F(x + h v) - F(x)) / h`` costs one residual evaluation. The reference here is the
same quotient with ``F(x)`` evaluated again after the perturbed point: the iterates must be
equal bit for bit, with one evaluation less per product.

Taichi runs on one CPU thread with strict math, so that a solve reproduces itself.
"""

import numpy as np
import pytest
import taichi as ti

from tisolvers.nonlinear import NewtonKrylov, NonlinLayout

N = 12
HOST_METHODS = ["gmres", "gmres_fused", "cg", "bicgstab", "minres"]
HISTORY = ("F_norm", "F_norm_old", "alpha", "eta", "krylov_iters", "krylov_info", "krylov_res")


@pytest.fixture
def one_thread(taichi_suite_init):
    if ti.lang.impl.current_cfg().arch != ti.cpu:
        pytest.skip("bitwise comparison on the CPU only")
    taichi_suite_init(arch=ti.cpu, default_fp=ti.f64, cpu_max_num_threads=1)


class Problem:
    """``F_i = 4 x_i + x_i^3 - x_{i-1} - x_{i+1} - 1``: the tangent is symmetric positive
    definite, so CG and MINRES apply. ``products`` counts the products with ``v != 0``."""

    def __init__(self, method, **options):
        layout = NonlinLayout(ndim=1, dims=(N,), kind="scalar")
        solver = NewtonKrylov(layout, dtype=ti.f64, method=method, **options)
        names = ("x", "F", "rhs", "out", "F_perturbed")
        self.x, self.F, self.rhs, self.out, self.F_perturbed = fields = [
            solver.build_field(name) for name in names
        ]
        solver.place_fields(*fields)
        solver.finalize()
        x, F = self.x, self.F

        @ti.kernel
        def residual():
            for i in x:
                left = x[i - 1] if i > 0 else 0.0
                right = x[i + 1] if i < N - 1 else 0.0
                F[i] = 4.0 * x[i] + x[i] ** 3 - left - right - 1.0

        self.solver, self.residual = solver, residual
        solver.set_residual(residual)
        solver.x, solver.F = x, F
        self.products = 0

    def count_products(self):
        product = self.solver._jacobian_vector_product

        def counted(out, v):
            self.products += bool(v.to_numpy().any())
            product(out, v)

        self.solver._jacobian_vector_product = counted

    def evaluate_the_base_in_every_product(self):
        solver, x, F, perturbed = self.solver, self.x, self.F, self.F_perturbed

        def product(out, v):
            norm = solver.norm2(v)
            if norm == 0:
                solver.zero_fields(out)
                return
            eps = solver.finite_diff_epsilon / norm
            solver.copy(solver.x_trial, x)
            solver._fd_axpy(x, eps, v)
            solver._eval_F()
            solver.copy(perturbed, F)
            solver.copy(x, solver.x_trial)
            solver._eval_F()
            solver._fd_axpby(out, 1.0 / eps, perturbed, -1.0 / eps, F)

        solver._jacobian_vector_product = product


@pytest.mark.bit_identity
@pytest.mark.parametrize("line_search", [False, True])
@pytest.mark.parametrize("method", HOST_METHODS)
def test_equal_iterates_with_one_evaluation_per_product(one_thread, method, line_search):
    start = np.linspace(-1.0, 2.0, N)
    runs = []
    for reference in (False, True):
        problem = Problem(method, line_search=line_search)
        if reference:
            problem.evaluate_the_base_in_every_product()
        problem.count_products()
        problem.x.from_numpy(start)
        result = problem.solver.solve(
            problem.x, problem.F, max_iters=20, tol=1e-8, collect_history=True
        )
        assert result["status"] == "converged", result
        runs.append((problem, result))

    (new, result), (old, expected) = runs
    assert result["iters"] == expected["iters"] >= 3
    for step, reference_step in zip(result["history"], expected["history"], strict=True):
        assert [repr(step[k]) for k in HISTORY] == [repr(reference_step[k]) for k in HISTORY]
    assert new.x.to_numpy().tobytes() == old.x.to_numpy().tobytes()
    assert new.F.to_numpy().tobytes() == old.F.to_numpy().tobytes()

    # Each iteration evaluates F at its start and after its update, and at every trial.
    trials = sum(step["ls_backtracks"] + 1 for step in result["history"] if not step["ls_skipped"])
    assert new.products == old.products >= result["iters"]
    evaluations = 2 * result["iters"] + trials + new.products
    assert new.solver.residual_evaluations == evaluations
    assert old.solver.residual_evaluations == evaluations + old.products


@pytest.mark.parametrize("method", [*HOST_METHODS, "fgmres"])
def test_a_residual_that_raises_in_the_first_product_leaves_x_and_f(method):
    problem = Problem(method)
    x, F = problem.x, problem.F
    start = np.linspace(-1.0, 2.0, N)
    x.from_numpy(start)
    base = []

    def raises_on_the_second_call():
        problem.residual()
        if base:
            assert (x.to_numpy() != start).any()  # the perturbed point
            x.fill(-100.0)
            F.fill(float("nan"))
            raise RuntimeError("residual failure")
        base.append(F.to_numpy())

    if method == "fgmres":
        # Its first scheduled product is of the zero direction and evaluates at x itself.
        active = ti.field(ti.i32, shape=())
        active[None] = 1
        problem.rhs.fill(1.0)
        problem.solver.set_residual(raises_on_the_second_call)
        problem.solver._eval_F()
        with pytest.raises(RuntimeError, match="residual failure"):
            problem.solver._jacobian_vector_product_masked(problem.out, problem.rhs, active)
    else:
        problem.solver.set_residual(raises_on_the_second_call)
        with pytest.raises(RuntimeError, match="residual failure"):
            problem.solver.solve(x, F, max_iters=5, tol=1e-8)
    assert x.to_numpy().tobytes() == start.tobytes()
    assert F.to_numpy().tobytes() == base[0].tobytes()


@pytest.mark.parametrize("method", [*HOST_METHODS, "fgmres"])
def test_solve_linearized_evaluates_the_base_once(method):
    """``F`` holds another residual on entry: a product that took it for ``F(x)`` would be
    off by ``1e2 / h``."""
    problem = Problem(method, krylov_maxiter=60)
    problem.count_products()
    at = np.linspace(-0.5, 0.8, N)
    problem.x.from_numpy(at)
    problem.F.fill(123.0)
    problem.rhs.fill(1.0)
    result = problem.solver.solve_linearized(
        problem.x, problem.F, problem.rhs, problem.out, atol=1e-6
    )
    assert result["krylov_info"] == 0
    jacobian = np.diag(4.0 + 3.0 * at**2) - np.eye(N, k=1) - np.eye(N, k=-1)
    # The forward difference and the solve's own 1e-6 target limit the agreement.
    np.testing.assert_allclose(
        problem.out.to_numpy(), np.linalg.solve(jacobian, np.ones(N)), rtol=1e-5
    )
    np.testing.assert_array_equal(problem.x.to_numpy(), at)
    if method != "fgmres":
        assert problem.products > 0
        assert problem.solver.residual_evaluations == 1 + problem.products
    left = problem.F.to_numpy()
    problem.residual()
    np.testing.assert_array_equal(left, problem.F.to_numpy())
