"""Compile-time dispatch over material-point root finders for ``F(x) = 0`` (``N ≤ 4``).

Entry point :func:`local_solve` with ``algo_flag`` one of :data:`NEWTON_ANALYTIC`,
:data:`NEWTON_NUMERICAL`, :data:`POWELL_DOGLEG`, :data:`BROYDEN`,
:data:`LEVENBERG_MARQUARDT`. The flag is a plain int resolved by ``ti.static``;
the last two are stubs that fail at compile time when selected.
No ``from __future__ import annotations``: it would stringize ``ti.template()``.
"""

import taichi as ti

from .implicit_local import _newton_core, jacobian_is_singular, newton_system

NEWTON_ANALYTIC = 0  # default; routes to newton_system
NEWTON_NUMERICAL = 1  # forward-difference Jacobian
POWELL_DOGLEG = 2  # trust-region Gauss-Newton / steepest-descent blend
BROYDEN = 3  # stub
LEVENBERG_MARQUARDT = 4  # stub

# Accept a dogleg step when the actual/predicted reduction ratio ρ > η.
_DOGLEG_ETA = 0.1
# Trust-radius cap as a multiple of Δ₀ = max(1, ‖x₀‖).
_DOGLEG_DELTA_MAX_FACTOR = 1.0e3
# Cauchy step is taken as zero when ‖Jg‖² ≤ rtol·‖g‖²; a relative floor bounds
# ‖g‖²/‖Jg‖² by 1/rtol so it cannot overflow on a hard-singular J.
_CAUCHY_DEGENERATE_RTOL = 1.0e-14


@ti.func
def newton_numerical(
    x0,
    residual_fn: ti.template(),
    tol,
    max_iter,
    ls_max_iter,
    ls_alpha,
):
    """:func:`newton_system` with a forward-difference Jacobian (``N`` extra residual evals per step).

    Agrees with the analytic Newton to about ``rtol = 1e-6`` (the FD accuracy floor).
    Returns ``(x, res_norm, converged, iters)``.
    """
    # residual_fn fills the pruned jacobian_fn slot as a dummy.
    return _newton_core(
        x0,
        residual_fn,
        residual_fn,
        tol,
        max_iter,
        ls_max_iter,
        ls_alpha,
        numerical_jac=True,
    )


@ti.func
def powell_dogleg(
    x0,
    residual_fn: ti.template(),
    jacobian_fn: ti.template(),
    tol,
    max_iter,
):
    """Powell single-dogleg trust-region solve of ``F(x) = 0`` minimising ``½‖F‖²`` (``N ≤ 4``).

    Blends the Gauss-Newton step ``−J⁻¹F`` and the Cauchy step
    ``−(‖g‖²/‖Jg‖²)·g`` (``g = JᵀF``) within radius ``Δ``; falls back to the
    Cauchy step when ``J`` is singular. ``Δ₀ = max(1, ‖x₀‖)``; ``Δ`` halves when
    ``ρ < 0.25`` and doubles (up to ``1e3·Δ₀``) when ``ρ > 0.75`` on the boundary;
    a step is accepted when ``ρ > 0.1``. A non-positive or non-finite predicted
    reduction forces ``ρ = −1``. No line search. ``J`` is re-formed only after an
    accepted step.

    Returns:
        ``(x, res_norm, converged, iters)``, as :func:`newton_system`.
    """
    n = ti.static(x0.n)
    x = x0

    F = residual_fn(x)
    res_norm = ti.sqrt(F.dot(F))
    converged = res_norm < tol
    iters = 0

    delta = ti.max(1.0, ti.sqrt(x0.dot(x0)))
    delta_max = _DOGLEG_DELTA_MAX_FACTOR * delta

    if not converged:
        J = jacobian_fn(x)
        for _itr in range(max_iter):
            iters += 1

            g = J.transpose() @ F
            Jg = J @ g
            gg = g.dot(g)
            JgJg = Jg.dot(Jg)
            pU = ti.Vector.zero(ti.f64, n)
            if JgJg > _CAUCHY_DEGENERATE_RTOL * gg:
                pU = -(gg / JgJg) * g
            pU_norm = ti.sqrt(pU.dot(pU))

            singular = jacobian_is_singular(J)
            pB = ti.Vector.zero(ti.f64, n)
            if not singular:
                pB = -(J.inverse() @ F)

            p = ti.Vector.zero(ti.f64, n)
            on_boundary = False
            if singular:
                if pU_norm >= delta:
                    p = (delta / pU_norm) * pU  # pU_norm ≥ delta > 0 ⇒ safe
                    on_boundary = True
                else:
                    p = pU
            else:
                pB_norm = ti.sqrt(pB.dot(pB))
                if pB_norm <= delta:
                    p = pB
                elif pU_norm >= delta:
                    p = (delta / pU_norm) * pU
                    on_boundary = True
                else:
                    # τ ∈ [0, 1] solves ‖p_U + τ(p_B − p_U)‖ = Δ; ‖p_U‖ < Δ gives c < 0, disc > 0.
                    d = pB - pU
                    a = d.dot(d)
                    b = 2.0 * pU.dot(d)
                    c = pU_norm * pU_norm - delta * delta
                    disc = b * b - 4.0 * a * c
                    tau = 0.0
                    if a > 0.0:
                        tau = (-b + ti.sqrt(ti.max(disc, 0.0))) / (2.0 * a)
                    p = pU + tau * d
                    on_boundary = True

            x_new = x + p
            F_new = residual_fn(x_new)
            res_new = ti.sqrt(F_new.dot(F_new))
            ared = 0.5 * res_norm * res_norm - 0.5 * res_new * res_new
            Fp = F + J @ p
            pred = 0.5 * res_norm * res_norm - 0.5 * Fp.dot(Fp)
            # Finite check via ti.abs(·) < 1e300: an x == x NaN test is dead under fast_math.
            rho = -1.0
            if pred > 0.0 and ti.abs(pred) < 1e300 and ti.abs(ared) < 1e300:
                rho = ared / pred

            if rho < 0.25:
                delta = 0.5 * delta
            elif rho > 0.75 and on_boundary:
                delta = ti.min(2.0 * delta, delta_max)

            if rho > _DOGLEG_ETA:
                x = x_new
                F = F_new
                res_norm = res_new
                if res_norm < tol:
                    converged = True
                    break
                J = jacobian_fn(x)

    return x, res_norm, converged, iters


@ti.func
def broyden_step(
    x0,
    residual_fn: ti.template(),
    jacobian_fn: ti.template(),
    tol,
    max_iter,
    ls_max_iter,
    ls_alpha,
):
    """Broyden quasi-Newton solve: not implemented; selecting it fails at compile time."""
    ti.static_assert(
        False,
        "local_solve: algo_flag=BROYDEN is not implemented; use NEWTON_NUMERICAL or POWELL_DOGLEG.",
    )


@ti.func
def lm_step(
    x0,
    residual_fn: ti.template(),
    jacobian_fn: ti.template(),
    tol,
    max_iter,
    ls_max_iter,
    ls_alpha,
):
    """Levenberg-Marquardt solve: not implemented; selecting it fails at compile time."""
    ti.static_assert(
        False,
        "local_solve: algo_flag=LEVENBERG_MARQUARDT is not implemented; use "
        "NEWTON_NUMERICAL or POWELL_DOGLEG.",
    )


@ti.func
def local_solve(
    x0,
    residual_fn: ti.template(),
    jacobian_fn: ti.template(),
    algo_flag: ti.template(),
    tol,
    max_iter,
    ls_max_iter,
    ls_alpha,
):
    """Solve the local system ``F(x) = 0`` with the algorithm chosen by the compile-time ``algo_flag``.

    ``jacobian_fn`` is ignored by :data:`NEWTON_NUMERICAL`; ``ls_max_iter`` and
    ``ls_alpha`` are ignored by :data:`POWELL_DOGLEG`.

    Returns:
        ``(x, res_norm, converged, iters)``, as :func:`newton_system`.
    """
    # Placeholders for the pruned branches; the live branch overwrites them.
    x = x0
    res_norm = 0.0
    converged = False
    iters = 0

    if ti.static(algo_flag == NEWTON_ANALYTIC):
        x, res_norm, converged, iters = newton_system(
            x0, residual_fn, jacobian_fn, tol, max_iter, ls_max_iter, ls_alpha
        )
    elif ti.static(algo_flag == NEWTON_NUMERICAL):
        x, res_norm, converged, iters = newton_numerical(
            x0, residual_fn, tol, max_iter, ls_max_iter, ls_alpha
        )
    elif ti.static(algo_flag == POWELL_DOGLEG):
        x, res_norm, converged, iters = powell_dogleg(x0, residual_fn, jacobian_fn, tol, max_iter)
    elif ti.static(algo_flag == BROYDEN):
        x, res_norm, converged, iters = broyden_step(
            x0, residual_fn, jacobian_fn, tol, max_iter, ls_max_iter, ls_alpha
        )
    elif ti.static(algo_flag == LEVENBERG_MARQUARDT):
        x, res_norm, converged, iters = lm_step(
            x0, residual_fn, jacobian_fn, tol, max_iter, ls_max_iter, ls_alpha
        )
    else:
        ti.static_assert(
            False,
            "local_solve: unknown algo_flag — must be one of NEWTON_ANALYTIC, "
            "NEWTON_NUMERICAL, POWELL_DOGLEG, BROYDEN, LEVENBERG_MARQUARDT.",
        )

    return x, res_norm, converged, iters
