"""SciPy L-BFGS-B reference runs with certificate-driven restarts under one budget.

Importing this module needs SciPy (the ``nw-tisolvers[scipy]`` extra); without
it the import raises ``ImportError`` with the install command. Nothing in
``tisolvers`` imports this module eagerly.
"""

from __future__ import annotations

import numpy as np

from .._optional import require_scipy

_optimize = require_scipy("scipy.optimize", "tisolvers.nonlinear.lbfgsb_reference")
OptimizeResult = _optimize.OptimizeResult
minimize = _optimize.minimize


class _ReferenceBudgetExhausted(Exception):
    pass


def minimize_referenced_lbfgsb(
    fun,
    initial,
    *,
    bounds,
    options,
    certificate,
    recenter=None,
    certificate_cost=1,
    max_restarts=3,
):
    """L-BFGS-B, restarted after a failed certificate with ``recenter()`` shifting only the objective constant.

    Function and iteration budgets are shared across restarts (see
    lesson L353).
    """
    x = np.asarray(initial, dtype=np.float64).copy()
    function_calls = gradient_calls = iterations = certificates = 0
    total_budget = int(options["maxfun"]) + int(certificate_cost)
    result = cert = None
    stages = []
    for stage in range(1 + (max_restarts if recenter is not None else 0)):
        remaining = total_budget - function_calls - (certificates + 1) * certificate_cost
        remaining_iterations = int(options["maxiter"]) - iterations
        if remaining <= 0 or remaining_iterations <= 0:
            break
        if stage:
            recenter()
        attempted = 0
        accepted_iterations = 0
        latest = None

        def bounded_fun(candidate, limit=remaining):
            nonlocal attempted, latest
            if attempted >= limit:
                raise _ReferenceBudgetExhausted
            value, gradient = fun(candidate)
            attempted += 1
            latest = (np.asarray(candidate).copy(), value, np.asarray(gradient).copy())
            return value, gradient

        def count_iteration(_candidate):
            nonlocal accepted_iterations
            accepted_iterations += 1

        try:
            result = minimize(
                bounded_fun,
                x,
                method="L-BFGS-B",
                jac=True,
                bounds=bounds,
                callback=count_iteration,
                options={**options, "maxfun": remaining, "maxiter": remaining_iterations},
            )
        except _ReferenceBudgetExhausted:
            result = OptimizeResult(
                x=latest[0],
                fun=latest[1],
                jac=latest[2],
                nfev=attempted,
                njev=attempted,
                nit=accepted_iterations,
                success=False,
                status=1,
                message="objective callback budget exhausted",
            )
        function_calls += int(result.nfev)
        gradient_calls += int(result.njev)
        iterations += int(result.nit)
        x = np.asarray(result.x).copy()
        cert = certificate(x)
        certificates += 1
        stages.append(
            {
                "iterations": int(result.nit),
                "function_evaluations": int(result.nfev),
                "optimizer_message": str(result.message),
                "certificate_status": cert.status,
            }
        )
        if cert.passed:
            break
    if result is None:
        raise ValueError("insufficient reference budget for an initial solve and certificate")
    result.nfev, result.njev, result.nit = function_calls, gradient_calls, iterations
    result.reference_stages = stages
    return result, cert, certificates
