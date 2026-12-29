"""A nonfinite tangent under ``NewtonKrylov`` with the smoothed-aggregation preconditioner.

Host route: ``assemble()`` does not raise; the V-cycle returns NaN, the inner solve gives a
nonfinite direction, and Newton ends with status ``'failed'``, a failed solve that a cut-back
may retry. Device route: the refresh reports the nonfinite tangent with ``NonfiniteOperator``,
which Newton turns into the same ``'failed'`` status with a reason that names it. Any other
assembly error (an invalid engine plan, status 22) stays fatal.
"""

import numpy as np
import pytest

from tisolvers.linear import NonfiniteOperator
from tisolvers.nonlinear.base import NonlinLayout
from tisolvers.nonlinear.newton_krylov import NewtonKrylov

from .test_smoothed_aggregation_amg import _hex8_block, _hex8_ke, _hex8_tangent, _vector_amg


def _problem(nan: bool):
    """Linear ``F = K x - b`` on a clamped HEX8 block, with a NaN on one free diagonal of
    ``K`` when ``nan``; ``b`` is finite, so the residual at ``x = 0`` is finite."""
    conn, X, fixed = _hex8_block(3)
    K = _hex8_tangent(conn, len(X), np.ones(len(conn)), _hex8_ke(), fixed).tocsr()
    if nan:
        free = int(np.flatnonzero(fixed.reshape(-1) == 0)[0])
        K[free, free] = np.nan
    nnodes = X.shape[0]
    b = np.where(fixed.reshape(-1) == 0, 1.0, 0.0)

    holder = {"rev": 0, "K": K}
    prec, _sel = _vector_amg(holder, X, fixed)
    layout = NonlinLayout(ndim=1, dims=(nnodes,), kind="vector", vec_dim=3)
    solver = NewtonKrylov(layout, method="cg", krylov_maxiter=50, preconditioner=prec)
    x = solver.build_field("x")
    F = solver.build_field("F")
    solver.place_fields(x, F)
    solver.finalize()

    def residual():
        F.from_numpy((K @ x.to_numpy().reshape(-1) - b).reshape(nnodes, 3))

    def jvp(out, v):
        out.from_numpy((K @ v.to_numpy().reshape(-1)).reshape(nnodes, 3))

    solver.set_residual(residual)
    solver.set_jacobian_vector_product(jvp)
    x.fill(0.0)
    return solver, prec, x, F


def test_host_route_nan_tangent_is_a_failed_newton_solve():
    """Today's host route: the preconditioner assembles without raising and Newton reports
    'failed' (no usable direction), which tifem marks as solver_failed."""
    solver, prec, x, F = _problem(nan=True)
    prec.assemble()  # does not raise: the host route has no finiteness check
    assert not all(np.isfinite(lvl.A_csr.data).all() for lvl in prec.levels)
    result = solver.solve(x, F, max_iters=5, tol=1e-10)
    assert result["status"] == "failed"
    assert "no usable Newton direction" in result["reason"]
    assert np.all(x.to_numpy() == 0.0)


def _raising(error):
    """A stand-in for ``prec.assemble`` that raises ``error``, as a device refresh does."""

    def assemble():
        raise error

    return assemble


def test_nonfinite_operator_is_a_failed_newton_solve(monkeypatch):
    """Device route: NonfiniteOperator from assemble() ends the solve with status 'failed'
    and a reason naming the nonfinite tangent; x keeps its last accepted value."""
    solver, prec, x, F = _problem(nan=False)
    error = NonfiniteOperator(
        "device tangent assembly: engine status 2, the tangent has a nonfinite entry or sum"
    )
    monkeypatch.setattr(prec, "assemble", _raising(error))
    result = solver.solve(x, F, max_iters=5, tol=1e-10)
    assert result["status"] == "failed"
    assert result["reason"].startswith("nonfinite operator: ")
    assert "nonfinite entry" in result["reason"]
    assert result["iters"] == 1 and result["total_krylov_iters"] == 0
    assert np.isfinite(result["F_norm"])
    assert np.all(x.to_numpy() == 0.0)


def test_other_assembly_errors_stay_fatal(monkeypatch):
    """An invalid engine plan (status 22) is not a failed solve: it propagates."""
    solver, prec, x, F = _problem(nan=False)
    monkeypatch.setattr(
        prec, "assemble", _raising(RuntimeError("engine SpGEMM status 22 (an invalid plan)"))
    )
    with pytest.raises(RuntimeError, match="status 22"):
        solver.solve(x, F, max_iters=5, tol=1e-10)


def test_nonfinite_operator_is_not_a_runtime_error():
    """Code that handles RuntimeError (fatal assembly errors) does not swallow it."""
    assert not issubclass(NonfiniteOperator, RuntimeError)
    assert issubclass(NonfiniteOperator, FloatingPointError)
