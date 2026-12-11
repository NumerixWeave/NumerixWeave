"""Small-strain associative J2 radial-return bricks (``@ti.func``, material point).

Entry points: :func:`elastic_predictor`, :func:`radial_return_residual`,
:func:`j2_newton_return`, :func:`j2_consistent_tangent`. Stress and strain are
Voigt 6-vectors with tensorial shear in order ``(xx, yy, zz, xy, xz, yz)``; ``C``
is the 6×6 Voigt stiffness. The law's ``R``/``dR`` already include ``yield_scale``.
"""

from __future__ import annotations

import taichi as ti

from ..utils.math_utils import mult_voigt

_VOIGT_I = ti.Vector([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], ti.f64)

# Floor on s:s under the sqrt keeps σeq finite at a hydrostatic trial state.
_VM2_FLOOR = 1e-20

# Voigt contraction metric G = diag(1,1,1,2,2,2) for tensorial shear: σ:ε = σᵀGε.
# The consistent tangent is symmetric in this metric (G·Cep = (G·Cep)ᵀ), not plainly.
_VOIGT_METRIC = ti.Matrix(
    [
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 2.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 2.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 2.0],
    ],
    ti.f64,
)


@ti.func
def elastic_predictor(sigma_n, C, delta_eps):
    """Trial state ``σ_tr = σ_n + C·Δε``; returns ``(sigma_tr, sigma_eq_tr, s_tr)``.

    ``sigma_eq_tr = sqrt(3/2 · s_tr:s_tr)`` and ``s_tr`` is the trial deviator.
    """
    sigma_tr = sigma_n + C @ delta_eps

    hydro = (1.0 / 3.0) * (sigma_tr[0] + sigma_tr[1] + sigma_tr[2])
    s_tr = sigma_tr - hydro * _VOIGT_I

    sigma_eq_tr = ti.sqrt(1.5 * ti.max(mult_voigt(s_tr, s_tr), _VM2_FLOOR))

    return sigma_tr, sigma_eq_tr, s_tr


@ti.func
def radial_return_residual(
    delta_lambda,
    sigma_eq_tr,
    mu,
    peeq_n,
    Dt,
    T,
    yield_scale,
    law,
):
    """J2 consistency residual ``g(Δλ)`` and local Newton slope ``g'``; returns ``(g, g_prime)``.

    ``g = σeq_tr − 3μ·Δλ − R(p_n+Δλ)·H(Δλ/Δt)·Q(T)`` and its exact derivative
    ``g' = −3μ − (dR·H + R·(dH/dedot)/Δt)·Q``. ``Dt`` is the physical step: the rate is
    ``edot = Δλ/Δt``. At explicit steps the rate term ``R·(dH/dedot)/Δt`` exceeds ``3μ`` by
    orders of magnitude near ``Δλ = 0``, so a slope without the ``1/Δt`` is not the
    derivative of ``g`` and Newton with it does not converge.

    Args:
        law: plasticity carrier with ``eval_components(peeq, edot, T, yield_scale)
            -> (R, rate, thermal, dR, drate, dthermal)``; ``R``/``dR`` come back
            already scaled by ``yield_scale``, so it is not applied again here.
    """
    edot = delta_lambda / Dt

    R, rate, thermal, dR, drate, _dthermal = law.eval_components(
        peeq_n + delta_lambda, edot, T, yield_scale
    )

    flow_stress = R * rate * thermal
    g = sigma_eq_tr - 3.0 * mu * delta_lambda - flow_stress

    # dthermal is absent since T is fixed.
    dflow = dR * rate * thermal + R * (drate / Dt) * thermal
    g_prime = -3.0 * mu - dflow

    return g, g_prime


@ti.func
def j2_newton_return(
    sigma_tr,
    sigma_eq_tr,
    s_tr,
    C,
    mu,
    peeq_n,
    Dt,
    T,
    yield_scale,
    law,
    max_iter,
    tol,
    armijo_max_iter,
    armijo_alpha,
    rel_floor=0.0,
):
    """Scalar Newton radial return on ``Δλ ≥ 0`` with Armijo backtracking.

    Elastic exactly when ``σeq_tr ≤ R(p_n)·Q(T)`` (no Newton iterations). Otherwise
    Newton from the seed ``max(0, (σeq_tr − R₀Q₀)/(3μ + dR₀))`` with step halving
    while ``|g(Δλ+step)| > |g(Δλ)|·(1 − 0.5·armijo_alpha)``, then
    ``σ = σ_tr − Δλ·C·n̂`` with the trial normal ``n̂ = 1.5·s_tr/σeq_tr``.
    ``Dt`` is the physical time step; the Newton slope is exact for rate-active laws
    (see :func:`radial_return_residual`).

    Newton stops at ``|g| < max(tol, rel_floor·σeq_tr)`` and then takes one more Newton
    update with the exact slope of ``g``, so the error left is second order in the stop
    and the returned stress does not step where the iteration count changes or at onset.
    ``tol`` is absolute (Pa); ``rel_floor`` keeps the stop above
    the round-off of the working precision (``g`` cannot fall below a few machine
    epsilons of ``σeq_tr``), which an absolute ``tol`` of 1e-4 Pa is in f32.

    Returns:
        ``(delta_lambda, sigma_updated, peeq_updated, converged)``; ``converged`` is
        ``False`` when the stop is not reached (the substepping trigger), and such a
        result gets no final update.
    """
    # see lesson L20261130-9z9j
    # The yield gate excludes the rate factor: H(edot=0) ≠ 1 for a rate-active law
    # (≈0.575 for m = 0.02), and folding it in would misclassify elastic trials.
    R0, _rate0, thermal0, dR0, _drate0, _dth0 = law.eval_components(peeq_n, 0.0, T, yield_scale)
    f_trial = sigma_eq_tr - R0 * thermal0

    delta_lambda = 0.0
    sigma_updated = sigma_tr
    peeq_updated = peeq_n
    # Must be False on plastic entry: only the in-loop stop may set True.
    converged = f_trial <= 0.0
    stop = ti.max(tol, rel_floor * sigma_eq_tr)

    if not converged:
        # Zero seed when 3μ + dR0 ≈ 0 (point-level softening) instead of dividing by ~0.
        seed_denom = 3.0 * mu + dR0
        if ti.abs(seed_denom) < 1e-12 * (3.0 * mu):
            delta_lambda = 0.0
        else:
            delta_lambda = ti.max(0.0, (sigma_eq_tr - R0 * thermal0) / seed_denom)

        for _itr in range(max_iter):
            g, g_prime = radial_return_residual(
                delta_lambda, sigma_eq_tr, mu, peeq_n, Dt, T, yield_scale, law
            )

            # g' < 0 for a well-posed residual; a vanishing g' gives a zero step.
            step = 0.0
            if ti.abs(g_prime) > 1e-30:
                step = -g / g_prime

            g_abs = ti.abs(g)
            for _a in range(armijo_max_iter):
                dl_trial = ti.max(0.0, delta_lambda + step)
                g_trial, _gp_trial = radial_return_residual(
                    dl_trial, sigma_eq_tr, mu, peeq_n, Dt, T, yield_scale, law
                )
                if ti.abs(g_trial) <= g_abs * (1.0 - 0.5 * armijo_alpha):
                    break
                step = 0.5 * step

            delta_lambda = ti.max(0.0, delta_lambda + step)

            g_final, _gp_final = radial_return_residual(
                delta_lambda, sigma_eq_tr, mu, peeq_n, Dt, T, yield_scale, law
            )
            if ti.abs(g_final) < stop:
                converged = True
                break

        if converged:
            R, rate, thermal, dR, drate, _dthermal = law.eval_components(
                peeq_n + delta_lambda, delta_lambda / Dt, T, yield_scale
            )
            g = sigma_eq_tr - 3.0 * mu * delta_lambda - R * rate * thermal
            g_exact = -3.0 * mu - thermal * (dR * rate + R * drate / Dt)
            if g_exact < 0.0:
                delta_lambda = ti.max(0.0, delta_lambda - g / g_exact)

        sigma_eq_tr_safe = ti.max(sigma_eq_tr, 1e-30)
        normal = 1.5 * s_tr / sigma_eq_tr_safe
        sigma_updated = sigma_tr - delta_lambda * (C @ normal)
        peeq_updated = peeq_n + delta_lambda

    return delta_lambda, sigma_updated, peeq_updated, converged


@ti.func
def j2_consistent_tangent(
    s_tr,
    sigma_eq_tr,
    C,
    mu,
    delta_lambda,
    peeq_n,
    Dt,
    T,
    yield_scale,
    law,
):
    """Voigt 6×6 consistent tangent ``∂σ_{n+1}/∂Δε`` of :func:`j2_newton_return` (Simo-Hughes θ/θ̄ split).

    ``Cep = K·v⊗v + 2μθ·I_dev − 2μθ̄·N̂⊗N̂`` with ``θ = 1 − 3μΔλ/σeq_tr``,
    ``θ̄ = 1/(1 + dR_alg/(3μ)) − (1 − θ)`` and
    ``dR_alg = Q·(dR·H + R·dH/dedot / Δt)`` evaluated at ``p_n + Δλ``, the slope of the
    return's own residual. ``N̂`` is unit in the
    metric ``G``; the result is symmetric in ``G``, not plainly. Returns ``C``
    when ``Δλ = 0``.
    """
    v = _VOIGT_I
    G = _VOIGT_METRIC

    # For isotropic C: K_el·v⊗v = K·I_vol and C_dev = 2μ·I_dev.
    K_el = v.dot(C @ v) / 9.0
    vv = v.outer_product(v)
    C_dev = C - K_el * vv

    plastic = ti.select(delta_lambda > 0.0, 1.0, 0.0)

    R, rate, thermal, dR, drate, _dthermal = law.eval_components(
        peeq_n + delta_lambda, delta_lambda / Dt, T, yield_scale
    )

    dR_alg = thermal * (dR * rate + R * drate / Dt)

    # The −(1 − θ) term in θ̄ is required to match the Fréchet derivative.
    sigma_eq_tr_safe = ti.max(sigma_eq_tr, 1e-30)
    theta = 1.0 - 3.0 * mu * delta_lambda / sigma_eq_tr_safe
    theta_bar = 1.0 / (1.0 + dR_alg / (3.0 * mu)) - (1.0 - theta)

    # Metric-consistent rank-1 base; for isotropic C it equals 2μ·N̂⊗N̂, with the
    # √(3/2) normalisation of n̂ = 1.5·s/σeq absorbed by denom = n̂·G·n̂ = 3/2.
    normal = 1.5 * s_tr / sigma_eq_tr_safe
    a = C_dev @ normal
    rhs = C_dev.transpose() @ (G @ normal)
    denom = normal.dot(G @ a) + 1e-24
    rank1 = a.outer_product(rhs) / denom

    scale_dev = 1.0 - plastic * (1.0 - theta)
    scale_rank1 = plastic * theta_bar
    Cep_dev = scale_dev * C_dev - scale_rank1 * rank1
    Cep_vol = K_el * vv

    return Cep_dev + Cep_vol
