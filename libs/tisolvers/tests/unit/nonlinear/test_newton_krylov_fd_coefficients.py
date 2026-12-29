"""Serial ``NewtonKrylov``: the finite-difference coefficients are not narrowed to
``default_fp``, and the masked step kernel compiles once whatever ``finite_diff_epsilon`` is.
"""

import numpy as np
import pytest
import taichi as ti

from tisolvers.nonlinear.base import NonlinLayout
from tisolvers.nonlinear.newton_krylov import NewtonKrylov

_N = 8


def _matrix():
    rng = np.random.default_rng(3)
    return np.eye(_N) + 0.1 * rng.standard_normal((_N, _N)), rng.standard_normal(_N)


def _fd_solver(dtype):
    layout = NonlinLayout(ndim=1, dims=(_N,), kind="scalar")
    solver = NewtonKrylov(layout, dtype=dtype, method="fgmres", krylov_restart=4)
    x, F, v, out = (solver.build_field(n) for n in ("x", "F", "v", "out"))
    solver.place_fields(x, F, v, out)
    solver.finalize()
    solver.x, solver.F = x, F
    a, _ = _matrix()
    solver.set_residual(lambda: F.from_numpy(a @ x.to_numpy()))
    return solver, a, x, F, v, out


@pytest.mark.bit_identity
def test_unmasked_fd_coefficients_are_not_narrowed_to_an_f32_default(taichi_suite_init):
    """Mutation caught: the step and its reciprocal passed as ``float`` kernel arguments.
    Under ``default_fp=f32`` each was rounded to f32 on its own, so the product of an f64
    linear residual ``F = A x`` at ``x = 0`` came out ``A v (h' / h)(h / h')`` with
    ``|h' (1/h)' - 1|`` about 1e-8. With f64 coefficients it is ``A v`` to rounding.
    (The serial norm's per-entry terms are f64 as well: see
    ``unit/utils/test_f64_fields_under_f32_default.py``.)"""
    taichi_suite_init(default_fp=ti.f32)
    solver, a, _x, _F, v, out = _fd_solver(ti.f64)
    direction = 3.7 * np.random.default_rng(0).standard_normal(_N)
    v.from_numpy(direction)
    solver._jacobian_vector_product(out, v)
    np.testing.assert_allclose(out.to_numpy(), a @ direction, rtol=1e-12)


@pytest.mark.bit_identity
def test_masked_fd_step_takes_epsilon_in_the_reduction_dtype(taichi_suite_init):
    """Mutation caught: ``epsilon`` as a template constant, which takes ``default_fp``.
    Under ``default_fp=f32`` the step was ``f32(1e-8) / ||v||`` instead of
    ``1e-8 / ||v||``."""
    taichi_suite_init(default_fp=ti.f32)
    solver, _a, x, _F, v, out = _fd_solver(ti.f64)
    solver.finite_diff_epsilon = 1e-8
    x.fill(0.5)
    direction = np.random.default_rng(1).standard_normal(_N)
    v.from_numpy(direction)
    active = ti.field(ti.i32, shape=())
    active[None] = 1
    solver._eval_F()
    solver._jacobian_vector_product_masked(out, v, active)
    want = np.float64(1e-8) / np.sqrt(np.float64(solver._fd_norm_sq[None]))
    assert np.float64(solver._fd_step[None]).tobytes() == want.tobytes()


def test_the_masked_step_kernel_compiles_once_for_any_epsilon():
    """Mutation caught: ``epsilon`` as ``ti.template()`` compiled one kernel per distinct
    ``finite_diff_epsilon`` (three here)."""
    solver, _a, _x, _F, v, out = _fd_solver(ti.f64)
    v.fill(1.0)
    solver._eval_F()
    active = ti.field(ti.i32, shape=())
    active[None] = 1
    kernel = type(solver)._prepare_fd_step._primal
    before = len(kernel.compiled_kernels)
    for eps in (1e-8, 2e-8, 3e-8):
        solver.finite_diff_epsilon = eps
        solver._jacobian_vector_product_masked(out, v, active)
    assert len(kernel.compiled_kernels) - before == 1
