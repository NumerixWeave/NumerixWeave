"""Material-point implicit local Newton solvers (``@ti.func``, ``N ≤ 4`` unknowns).

Entry points: :func:`newton_scalar`, :func:`newton_system`, :func:`condensed_tangent`,
:func:`jacobian_is_singular`. These are per-Gauss-point solves, not field-level
solvers (``INV-IMP-4``). None raises: failure is reported as ``converged=False``.
No ``from __future__ import annotations``: it would stringize ``ti.template()``.
"""

import math

import taichi as ti

# Hadamard-ratio floor |det Js| / ∏‖col_j(Js)‖ below which a row-equilibrated
# Jacobian counts as singular; scale-free in the units of F.
_SINGULAR_HADAMARD_RTOL = 1.0e-12

# Forward-difference step h_i = √eps·max(1, |x_i|) balances O(h) truncation
# against O(eps/h) rounding; the max(1, ·) keeps h > 0 at x_i = 0.
_FD_EPS_F64 = 2.220446049250313e-16  # f64 machine epsilon (2^-52)
_FD_REL_STEP = math.sqrt(_FD_EPS_F64)  # ≈ 1.4901161193847656e-08


@ti.func
def jacobian_is_singular(J):
    """Return ``True`` when the ``N×N`` Jacobian (``N ≤ 4``) is numerically singular.

    Tests ``|det Js| ≤ rtol·∏_j‖col_j(Js)‖`` on the row-equilibrated copy
    ``Js = diag(1/max(‖row_i‖, 1e-300))·J``. Unlike an absolute ``|det J|`` floor
    this neither rejects a small but well-conditioned ``J`` (``1e-8·I``) nor flags
    a system that mixes strain-scale and stress-scale rows. Callers guard on
    ``Js`` but solve on ``J``; the Newton step is invariant under row scaling.
    """
    n = ti.static(J.n)  # rows
    m = ti.static(J.m)  # columns
    # The 1e-300 floor avoids 0/0 on a zero row, which keeps det Js = 0.
    Js = ti.Matrix.zero(ti.f64, n, m)
    for _i in ti.static(range(n)):
        row_nrm2 = 0.0
        for _j in ti.static(range(m)):
            row_nrm2 += J[_i, _j] * J[_i, _j]
        inv_row = 1.0 / ti.max(ti.sqrt(row_nrm2), 1e-300)
        for _j in ti.static(range(m)):
            Js[_i, _j] = J[_i, _j] * inv_row
    hadamard = 1.0
    for _j in ti.static(range(m)):
        col_nrm2 = 0.0
        for _i in ti.static(range(n)):
            col_nrm2 += Js[_i, _j] * Js[_i, _j]
        hadamard *= ti.sqrt(col_nrm2)
    return ti.abs(Js.determinant()) <= _SINGULAR_HADAMARD_RTOL * hadamard


@ti.func
def _fd_jacobian(residual_fn: ti.template(), x, F0):
    """Forward-difference Jacobian ``J[:, i] = (F(x + h_i·e_i) − F0) / h_i``; costs ``N`` residual evals."""
    n = ti.static(x.n)
    J = ti.Matrix.zero(ti.f64, n, n)
    for _i in ti.static(range(n)):
        h = _FD_REL_STEP * ti.max(1.0, ti.abs(x[_i]))
        dx = ti.Vector.zero(ti.f64, n)
        dx[_i] = h
        col = (residual_fn(x + dx) - F0) / h
        for _r in ti.static(range(n)):
            J[_r, _i] = col[_r]
    return J


@ti.func
def newton_scalar(
    x0,
    residual_fn: ti.template(),
    jacobian_fn: ti.template(),
    tol,
    max_iter,
    positivity_clamp: ti.template(),
    ls_max_iter,
    ls_alpha,
):
    """Bounded scalar Newton for ``F(x) = 0`` with analytic ``F'``, optional ``x ≥ 0`` clamp and backtracking.

    Backtracking halves ``α`` while ``|F(x+α·dx)| > |F(x)|·(1 − ls_alpha·α)``; if
    all ``ls_max_iter`` halvings fail, the last ``α`` is taken anyway.

    Args:
        residual_fn, jacobian_fn: ``@ti.func`` callables ``x -> f64``.
        positivity_clamp: compile-time bool; clamps the seed, each trial and each
            accepted iterate to ``max(0, ·)``.

    Returns:
        ``(x, residual, converged, iters)``; ``converged`` is ``|F(x)| < tol`` and
        is ``False`` on iteration exhaustion or ``|F'| < 1e-30``.
    """
    x = x0
    if ti.static(positivity_clamp):
        x = ti.max(0.0, x)

    r = residual_fn(x)
    converged = ti.abs(r) < tol
    iters = 0

    # The `if` skips the loop for a converged seed and keeps the range-for off the
    # kernel's outermost (parallel) level, where Taichi forbids `break`.
    if not converged:
        for _itr in range(max_iter):
            iters += 1

            j = jacobian_fn(x)
            if ti.abs(j) < 1e-30:
                break
            step = -r / j

            r_abs = ti.abs(r)
            alpha = 1.0
            for _a in range(ls_max_iter):
                x_try = x + alpha * step
                if ti.static(positivity_clamp):
                    x_try = ti.max(0.0, x_try)
                r_try = residual_fn(x_try)
                if ti.abs(r_try) <= r_abs * (1.0 - ls_alpha * alpha):
                    break
                alpha = 0.5 * alpha

            x = x + alpha * step
            if ti.static(positivity_clamp):
                x = ti.max(0.0, x)

            r = residual_fn(x)
            if ti.abs(r) < tol:
                converged = True
                break

    return x, r, converged, iters


@ti.func
def _newton_core(
    x0,
    residual_fn: ti.template(),
    jacobian_fn: ti.template(),
    tol,
    max_iter,
    ls_max_iter,
    ls_alpha,
    numerical_jac: ti.template(),
):
    """Shared ``N ≤ 4`` Newton loop behind :func:`newton_system` and ``newton_numerical``.

    ``numerical_jac`` (compile-time) selects :func:`_fd_jacobian` instead of
    ``jacobian_fn``; the pruned branch is never traced, so FD callers may pass
    ``residual_fn`` as a dummy ``jacobian_fn``.
    """
    x = x0
    n = ti.static(x0.n)

    F = residual_fn(x)
    res_norm = ti.sqrt(F.dot(F))
    converged = res_norm < tol
    iters = 0

    # The `if` skips the loop for a converged seed and keeps the range-for off the
    # kernel's outermost (parallel) level, where Taichi forbids `break`.
    if not converged:
        for _itr in range(max_iter):
            iters += 1

            # Pre-declared: a variable first assigned inside a static branch is
            # not visible after it.
            J = ti.Matrix.zero(ti.f64, n, n)
            if ti.static(numerical_jac):
                J = _fd_jacobian(residual_fn, x, F)
            else:
                J = jacobian_fn(x)

            if jacobian_is_singular(J):
                break
            dx = -(J.inverse() @ F)

            alpha = 1.0
            for _a in range(ls_max_iter):
                x_try = x + alpha * dx
                F_try = residual_fn(x_try)
                if ti.sqrt(F_try.dot(F_try)) <= res_norm * (1.0 - ls_alpha * alpha):
                    break
                alpha = 0.5 * alpha

            x = x + alpha * dx

            F = residual_fn(x)
            res_norm = ti.sqrt(F.dot(F))
            if res_norm < tol:
                converged = True
                break

    return x, res_norm, converged, iters


@ti.func
def newton_system(
    x0,
    residual_fn: ti.template(),
    jacobian_fn: ti.template(),
    tol,
    max_iter,
    ls_max_iter,
    ls_alpha,
):
    """Bounded Newton on ``N ≤ 4`` local unknowns with the exact dense step ``dx = −J⁻¹·F``.

    ``N ≤ 4`` is Taichi's limit for the closed-form ``inverse()``/``determinant()``.
    Backtracking halves ``α`` while ``‖F(x+α·dx)‖ > ‖F(x)‖·(1 − ls_alpha·α)``; on
    exhaustion the last ``α`` is taken anyway. No positivity clamp.

    Args:
        x0: ``ti.Vector`` of length ``N`` (f64); not mutated.
        residual_fn: ``@ti.func`` ``x -> ti.Vector(N)``; extra inputs come from
            closed-over fields.
        jacobian_fn: ``@ti.func`` ``x -> ti.Matrix(N, N)``, the analytic ``∂F/∂x``.

    Returns:
        ``(x, res_norm, converged, iters)``; ``converged`` is ``‖F(x)‖ < tol`` and
        is ``False`` on iteration exhaustion or a singular Jacobian.
    """
    return _newton_core(
        x0,
        residual_fn,
        jacobian_fn,
        tol,
        max_iter,
        ls_max_iter,
        ls_alpha,
        numerical_jac=False,
    )


@ti.func
def condensed_tangent(sigma_eps, sigma_Y, F_Y_inv, F_eps):
    """Consistent tangent by static condensation: ``Cep = σ_,ε − σ_,Y·F_,Y⁻¹·F_,ε``.

    Shapes for ``σ ∈ ℝ^M``, ``Δε ∈ ℝ^K``, ``Y ∈ ℝ^N``: ``sigma_eps`` M×K,
    ``sigma_Y`` M×N, ``F_Y_inv`` N×N, ``F_eps`` N×K. ``F_Y_inv`` is passed
    pre-inverted so the caller reuses the inverse of its converged Jacobian.
    """
    return sigma_eps - sigma_Y @ F_Y_inv @ F_eps
