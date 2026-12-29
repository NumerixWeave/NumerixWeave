"""``NewtonKrylov.solve_linearized``: one tangent solve ``J(x) out = rhs`` (load-step predictors).

The solve must use the registered Jacobian-vector product (or the finite-difference one),
the tangent assembler and the preconditioner exactly as a Newton step does, leave ``x``
unchanged and not advance the Newton state.
"""

import numpy as np
import pytest
import taichi as ti

from tisolvers.linear.base import PreconditionerBase
from tisolvers.nonlinear.base import NonlinLayout
from tisolvers.nonlinear.newton_krylov import NewtonKrylov

ti.init(arch=ti.cpu, default_fp=ti.f64)

N = 12


@ti.data_oriented
class _CountingJacobi(PreconditionerBase):
    """Jacobi on the diagonal ``2 + 3 x^2`` of the test tangent, counting rebuilds."""

    def __init__(self, x):
        self.x = x
        self.assemble_calls = 0

    def assemble(self) -> None:
        self.assemble_calls += 1

    @ti.kernel
    def _apply(self, z: ti.template(), r: ti.template()):
        for i in z:
            z[i] = r[i] / (2.0 + 3.0 * self.x[i] ** 2)

    def apply(self, z, r) -> None:
        self._apply(z, r)


def _problem(method, *, analytic_jvp, with_precond=False):
    """``F_i = 2 x_i + x_i^3 - x_{i-1} - x_{i+1}``: SPD tangent ``2 + 3 x_i^2`` on the diagonal."""
    layout = NonlinLayout(ndim=1, dims=(N,), kind="scalar")
    precond = _CountingJacobi(None) if with_precond else None
    solver = NewtonKrylov(layout, method=method, krylov_maxiter=200, preconditioner=precond)
    x = solver.build_field("x")
    F = solver.build_field("F")
    rhs = solver.build_field("rhs")
    out = solver.build_field("out")
    solver.place_fields(x, F, rhs, out)
    solver.finalize()
    if precond is not None:
        precond.x = x

    @ti.kernel
    def eval_residual():
        for i in x:
            left = x[i - 1] if i > 0 else 0.0
            right = x[i + 1] if i < N - 1 else 0.0
            F[i] = 2.0 * x[i] + x[i] ** 3 - left - right

    @ti.kernel
    def jvp(o: ti.template(), v: ti.template()):
        for i in o:
            left = v[i - 1] if i > 0 else 0.0
            right = v[i + 1] if i < N - 1 else 0.0
            o[i] = (2.0 + 3.0 * x[i] ** 2) * v[i] - left - right

    solver.set_residual(eval_residual)
    if analytic_jvp:
        solver.set_jacobian_vector_product(jvp)
    calls = {"tangent": 0}

    def assembler():
        calls["tangent"] += 1

    solver.set_tangent_assembler(assembler)
    return solver, x, F, rhs, out, calls, precond


def _dense_jacobian(x_np):
    J = np.diag(2.0 + 3.0 * x_np**2)
    J -= np.eye(N, k=1) + np.eye(N, k=-1)
    return J


@pytest.mark.parametrize("method", ["cg", "gmres"])
def test_solves_the_tangent_system_with_the_analytic_jvp(method):
    solver, x, F, rhs, out, calls, _ = _problem(method, analytic_jvp=True)
    rng = np.random.default_rng(1)
    x_np = rng.uniform(-1.0, 1.0, N)
    b_np = rng.standard_normal(N)
    x.from_numpy(x_np)
    rhs.from_numpy(b_np)
    out.fill(123.0)  # zeroed by the call

    res = solver.solve_linearized(x, F, rhs, out, atol=1e-12 * np.linalg.norm(b_np))

    sol = np.linalg.solve(_dense_jacobian(x_np), b_np)
    assert res["krylov_info"] == 0
    np.testing.assert_allclose(out.to_numpy(), sol, rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(x.to_numpy(), x_np)
    assert calls["tangent"] == 1


def test_finite_difference_jvp_restores_x():
    solver, x, F, rhs, out, _, _ = _problem("gmres", analytic_jvp=False)
    x_np = np.linspace(-0.5, 0.8, N)
    b_np = np.ones(N)
    x.from_numpy(x_np)
    rhs.from_numpy(b_np)

    # forward differences carry O(eps) noise: a 1e-6 target is what they support
    res = solver.solve_linearized(x, F, rhs, out, atol=1e-6)

    sol = np.linalg.solve(_dense_jacobian(x_np), b_np)
    assert res["krylov_info"] == 0
    np.testing.assert_allclose(out.to_numpy(), sol, rtol=1e-5)
    np.testing.assert_array_equal(x.to_numpy(), x_np)


def test_preconditioner_is_rebuilt_and_tangent_skip_is_honoured():
    solver, x, F, rhs, out, calls, precond = _problem("cg", analytic_jvp=True, with_precond=True)
    x_np = np.linspace(-1.0, 1.0, N)
    b_np = np.arange(N, dtype=np.float64)
    x.from_numpy(x_np)
    rhs.from_numpy(b_np)

    res = solver.solve_linearized(x, F, rhs, out, atol=1e-12, assemble_tangent=False)

    np.testing.assert_allclose(
        out.to_numpy(), np.linalg.solve(_dense_jacobian(x_np), b_np), rtol=1e-10
    )
    assert res["krylov_info"] == 0
    assert calls["tangent"] == 0
    assert precond.assemble_calls == 1


def test_maxiter_caps_the_solve_and_reports_it():
    solver, x, F, rhs, out, _, _ = _problem("cg", analytic_jvp=True)
    x.from_numpy(np.zeros(N))
    rhs.from_numpy(np.ones(N))

    res = solver.solve_linearized(x, F, rhs, out, atol=1e-14, maxiter=2)

    assert res["krylov_info"] == 1
    assert res["krylov_iters"] == 2


# Base residual and the right-hand side in the residual field (built-in FD product).

_N = 8


@pytest.mark.parametrize("method", ["gmres", "fgmres"])
def test_solve_linearized_differences_against_f_of_x_whatever_f_held(method):
    """Mutation caught: a product takes the incoming ``F`` (a fresh zero field) as
    ``F(x)``, adding ``(F(x) - 0) / h ~ 1e8`` to every product. ``F(x) = x + 1`` at
    ``x = 0``, ``J = I``: the solution of ``J out = 1`` is 1."""
    layout = NonlinLayout(ndim=1, dims=(_N,), kind="scalar")
    solver = NewtonKrylov(layout, dtype=ti.f64, method=method, krylov_restart=4)
    x, F, rhs, out = (solver.build_field(n) for n in ("x", "F", "rhs", "out"))
    solver.place_fields(x, F, rhs, out)
    solver.finalize()
    solver.set_residual(lambda: F.from_numpy(x.to_numpy() + 1.0))
    rhs.fill(1.0)
    result = solver.solve_linearized(x, F, rhs, out, atol=1e-12)
    assert result["krylov_info"] == 0
    np.testing.assert_allclose(out.to_numpy(), np.ones(_N), rtol=1e-6)
    assert not x.to_numpy().any()
    np.testing.assert_array_equal(F.to_numpy(), np.ones(_N))


def _linear(method, user_jvp=False):
    layout = NonlinLayout(ndim=1, dims=(_N,), kind="scalar")
    solver = NewtonKrylov(layout, dtype=ti.f64, method=method, krylov_restart=4)
    x, F, out = (solver.build_field(n) for n in ("x", "F", "out"))
    solver.place_fields(x, F, out)
    solver.finalize()
    solver.set_residual(lambda: F.from_numpy(x.to_numpy() + 1.0))
    if user_jvp:
        solver.set_jacobian_vector_product(lambda o, v: o.copy_from(v))
    return solver, x, F, out


@pytest.mark.parametrize("method", ["gmres", "fgmres"])
def test_solve_linearized_refuses_a_rhs_that_is_the_residual_field(method):
    """Mutation caught: ``rhs is F`` accepted. ``F(x)`` is written into ``F`` at entry, so
    the requested right-hand side 2 became ``F(0) = 1`` and the solve returned 1 for
    ``J = I``."""
    solver, x, F, out = _linear(method)
    F.fill(2.0)
    with pytest.raises(ValueError, match="rhs is the residual field"):
        solver.solve_linearized(x, F, F, out, atol=1e-12)
    np.testing.assert_array_equal(F.to_numpy(), np.full(_N, 2.0))
    assert solver.x is not x


def test_solve_linearized_takes_a_rhs_in_the_residual_field_with_a_user_product():
    """The user product never writes ``F``: the alias is safe and accepted."""
    solver, x, F, out = _linear("fgmres", user_jvp=True)
    F.fill(2.0)
    result = solver.solve_linearized(x, F, F, out, atol=1e-12)
    assert result["krylov_info"] == 0
    np.testing.assert_allclose(out.to_numpy(), np.full(_N, 2.0), rtol=1e-12)
