"""Associative anisotropic plasticity ``AssociativeAnisotropicPlasticityBlock`` (coupled 7x7 Newton).

Raw tensorial Voigt ``[xx, yy, zz, xy, xz, yz]``, material frame. On any non-convergence the
stress is the last-converged ``sigma_n`` (never the elastic predictor; see ``elastic_trial``),
``converged == 0`` with a zero multiplier. Piecewise-in-peeq criteria (Nixon J2-J3) are split at
knots by ``_knot_split_result``: each segment is the same return on a fraction of the increment.

ACCEPTED DEVIATION: when ``dlam`` jumps past the knot at first yield (rate-free gate, #760) the
knot is skipped, not split. For a non-softening carrier a knot farther than ``dt * edot0`` is
never skipped (softening adds the factor ``(R_n / R_{n+dlam}) ** (1 / m)``). The skip error is
distinct from the bounded error of an ordinary step, but the committed map is
DISCONTINUOUS across the land/skip threshold (~3600x the local variation; line-search chatter
for a global Newton; watch ``knot_skips``). The jump detector is an unproven-safe heuristic
(failure = one extra skip); the bracket-collapse test is
operative only once the low bracket end has left zero. The composed knot-split tangent is
exact but NOT major-symmetric: symmetrize it if the global solver needs symmetry.
"""

import warnings
from inspect import Parameter, signature

import numpy as np
import taichi as ti

from ticonstit.criteria import (
    is_scalar_placeholder,
    make_criterion_param_field,
    validate_criterion_type,
)
from ticonstit.registry import LawSpec, register

from .. import _nw_engine
from ..utils.exact_zero import exact_zero_like
from .anisotropic_substepping import (
    anisotropic_substepped as _plain_retry,
)
from .anisotropic_substepping import (
    anisotropic_substepped_with_tangent as _tangent_retry,
)
from .behaviour_contracts import EVP_BEHAVIOUR_CONTRACT, BehaviourCompatibility, component_name
from .dense7 import lu7_factor, lu7_solve, lu7_solve_multi6, solve7, solve7_multi6
from .j2_small_strain import elastic_predictor
from .runtime_hardening import BAKED, runtime_hardening
from .substepping import SubstepPolicy

# Generic J2 parity is deliberate; see lesson L086
_ANISOTROPIC_CRITERIA = frozenset({"j2", "hill48", "yld2004_18p", "yld2011_27p", "nixon_j2j3"})
_ORIENTATION_STATE = ("orientation", "orientation_matrix", "rotation_matrix")
_HARDENING_DERIVATIVE_SURFACE = ("eval_components", "get_dR", "get_dH", "get_dQ")
_SEPARABLE_STATIC_YIELD_SURFACE = ("get_R", "get_dR", "get_Q")
# Full seam (exact positional arity) a ``piecewise_peeq`` criterion must expose.
_PIECEWISE_PEEQ_SURFACE = {
    "value_frozen_segment": 4,
    "value_grad_frozen_segment": 4,
    "value_grad_hess_frozen_segment": 4,
    "peeq_segment_ceiling": 1,
    "next_peeq_knot": 1,
}
_POSITIONAL_PARAMETER_KINDS = (
    Parameter.POSITIONAL_ONLY,
    Parameter.POSITIONAL_OR_KEYWORD,
)
# see lesson L091
_MAX_NEWTON_ITERATIONS = 128
_MAX_LINE_SEARCH_STEPS = 64
_DERIVATIVE_MODE = "analytic_grad_numeric_hess"

# The provable landing budget covers an initial bracket up to 2**20 wider than the root.
_KNOT_BRACKET_RATIO_BITS = 20
_KNOT_PROBE_SLACK = 4
# Hard cap on the per-knot budget (finite device loop bound).
_MAX_KNOT_LANDING_PROBES = 192
_MAX_KNOT_SEGMENTS = 64
# Jump detector: residual > margin * local slope * bracket width means first-yield jump, not search
# error. UNPROVEN-SAFE HEURISTIC (exact only for affine dlam(w)); failure = one extra skip.
_KNOT_JUMP_MARGIN = 16.0
# Relative bracket width at which the knot is unreachable (cannot fire while fraction_lo == 0).
_KNOT_FRACTION_EPS_MULTIPLE = 16.0
# Fast-accept band in eps multiples (clamped to knot_landing_tolerance): polishing below tol_eff
# keeps the committed map smooth (FD tangent agreement 4e-8 instead of 3e-5).
_KNOT_LANDING_EPS_MULTIPLE = 1024.0

# Convergence: dimensionless ``||R||_inf / stress_scale <= rel_tol + abs_tol`` (unit-free),
# floored at 16 eps of the working dtype.
_TOL_EPS_MULTIPLE = 16.0
_DEFAULT_REL_TOL = {"f32": 1.0e-5, "f64": 1.0e-10}
_DEFAULT_ABS_TOL = {"f32": 1.0e-6, "f64": 1.0e-10}

# Set to True before a kernel is compiled to select the factor-reuse form of the knot-split
# tangent (see ``knot_tangent_reuses_factor``).
KNOT_TANGENT_FACTOR_REUSE = False


def knot_tangent_reuses_factor() -> bool:
    """Whether the knot-split tangent reuses the factor of its fraction-slope solve.

    Opt-in, off by default: it is on only while the module flag ``KNOT_TANGENT_FACTOR_REUSE``
    is True. Call it while the kernel is compiled; the choice is fixed per compilation, and a
    differentiated kernel always takes the default form.

    Default form: every probe of the knot-aware return solves its 7x7 system
    ``[[A, b], [c^T, d]]`` for the slope of ``dlam`` in the increment fraction, and the
    committed final plastic sub-step factors the same matrix again for its six tangent
    columns. Reuse form: the probe keeps its equilibrated LU (``dense7.lu7_factor``) and the
    final sub-step solves the six columns with it; pivot acceptance and the failure status
    are unchanged. A knot landing has another seventh column and diagonal, so it keeps its
    own factorization in both forms. Results agree with the default to rounding, not bitwise.

    Status: not qualified as a default. On a GB10 in f64 the reuse form runs in the same
    time as the default on CUDA and on CPU, because the 7x7 solves are a few percent of the
    return kernel. Before it can become a default it needs a caller in which the tangent
    solves are a larger share of the kernel, and checks on an A100 and on x86_64.
    """

    return bool(KNOT_TANGENT_FACTOR_REUSE) and not _nw_engine.compiling_differentiated_kernel()


def _numpy_float_dtype(ti_type):
    """Map a Taichi float type to its numpy counterpart (f64 fallback)."""

    return np.float32 if ti_type == ti.f32 else np.float64


def convergence_tolerance_floor(ti_type=ti.f64):
    """Return ``16 eps(dtype)``, the floor of the dimensionless convergence tolerance."""

    eps = float(np.finfo(_numpy_float_dtype(ti_type)).eps)
    return _TOL_EPS_MULTIPLE * eps


def default_convergence_tolerances(ti_type=ti.f64):
    """Return the dtype-aware default ``(rel_tol, abs_tol)``; ``rel_tol`` is floored."""

    key = "f32" if ti_type == ti.f32 else "f64"
    floor = convergence_tolerance_floor(ti_type)
    return max(_DEFAULT_REL_TOL[key], floor), _DEFAULT_ABS_TOL[key]


def knot_landing_tolerance(ti_type=ti.f64, rel_tol=None, abs_tol=None):
    """Guaranteed-reachable knot-landing band ``max(rel_tol + abs_tol, tol_floor)``.

    ``dlam`` comes from the inner return, so its tolerance is the noise floor of the landing.
    """

    floor = convergence_tolerance_floor(ti_type)
    rel_default, abs_default = default_convergence_tolerances(ti_type)
    if rel_tol is None:
        rel_tol = rel_default
    if abs_tol is None:
        abs_tol = abs_default
    return max(float(rel_tol) + float(abs_tol), floor)


def knot_landing_probe_budget(ti_type=ti.f64):
    """Per-knot probe budget ``2 (ceil(log2(1/tol_floor)) + 20) + 4`` (140 in f64; worst seen 50).

    Bounds termination only; it is not the safeguard against a rootless landing.
    see lesson L122
    """

    floor = convergence_tolerance_floor(ti_type)
    bits = int(np.ceil(np.log2(1.0 / floor)))
    budget = 2 * (bits + _KNOT_BRACKET_RATIO_BITS) + _KNOT_PROBE_SLACK
    return min(int(budget), _MAX_KNOT_LANDING_PROBES)


def knot_landing_refinement(ti_type=ti.f64, rel_tol=None, abs_tol=None):
    """Eps-level fast-accept landing band ``min(1024 eps, knot_landing_tolerance)``."""

    eps = float(np.finfo(_numpy_float_dtype(ti_type)).eps)
    return min(
        _KNOT_LANDING_EPS_MULTIPLE * eps,
        knot_landing_tolerance(ti_type, rel_tol, abs_tol),
    )


def knot_fraction_resolution(ti_type=ti.f64):
    """Relative bracket width below which no further fraction resolution exists."""

    eps = float(np.finfo(_numpy_float_dtype(ti_type)).eps)
    return _KNOT_FRACTION_EPS_MULTIPLE * eps


@ti.func
def _criterion_value(
    criterion: ti.template(),
    frozen_segment: ti.template(),
    sigma,
    peeq,
    active_peeq,
    params,
):
    """Evaluate ``q``, on the frozen coefficient segment when ``frozen_segment`` (compile-time) is set."""

    if ti.static(frozen_segment):
        return criterion.value_frozen_segment(sigma, peeq, active_peeq, params)
    return criterion.value(sigma, peeq, params)


@ti.func
def _criterion_value_grad(
    criterion: ti.template(),
    frozen_segment: ti.template(),
    sigma,
    peeq,
    active_peeq,
    params,
):
    """Evaluate ``(q, n, q_p)`` on the frozen coefficient segment when declared."""

    if ti.static(frozen_segment):
        return criterion.value_grad_frozen_segment(sigma, peeq, active_peeq, params)
    return criterion.value_grad(sigma, peeq, params)


@ti.func
def _criterion_value_grad_hess(
    criterion: ti.template(),
    frozen_segment: ti.template(),
    sigma,
    peeq,
    active_peeq,
    params,
):
    """Evaluate ``(q, n, H_ss, q_p, n_p)``, frozen so no tangent spans two coefficient segments."""

    if ti.static(frozen_segment):
        return criterion.value_grad_hess_frozen_segment(sigma, peeq, active_peeq, params)
    return criterion.value_grad_hess(sigma, peeq, params)


@ti.func
def _flow_resistance(hardening: ti.template(), peeq, dlam, dt, temperature, yield_scale):
    """Return flow stress and its exact derivative with respect to ``dlam``."""

    edot = dlam / dt
    R, rate, thermal, dR, drate, _dthermal = hardening.eval_components(
        peeq, edot, temperature, yield_scale
    )
    flow = R * rate * thermal
    dflow = (dR * rate + R * drate / dt) * thermal
    return flow, dflow


@ti.func
def _flow_rate_sensitivity(hardening: ti.template(), peeq, edot, temperature, yield_scale):
    """Return ``d flow / d(peeq rate)`` at a committed state (one evaluation, no return-map replay)."""

    R, _rate, thermal, _dR, drate, _dthermal = hardening.eval_components(
        peeq, edot, temperature, yield_scale
    )
    return R * drate * thermal


@ti.func
def _assemble_local_system(
    C,
    G,
    sigma,
    sigma_trial,
    dlam,
    peeq_n,
    temperature,
    dt,
    yield_scale,
    criterion: ti.template(),
    hardening: ti.template(),
    params,
    active_peeq,
    frozen_segment: ti.template(),
):
    """Assemble the seven-variable residual and Jacobian blocks ``(R_sigma, R_f, A, b, c, d, q, flow)``."""

    peeq = peeq_n + dlam
    q, normal, H_ss, q_p, n_p = _criterion_value_grad_hess(
        criterion, frozen_segment, sigma, peeq, active_peeq, params
    )
    flow, dflow = _flow_resistance(hardening, peeq, dlam, dt, temperature, yield_scale)
    Cn = C @ normal
    R_sigma = sigma - sigma_trial + dlam * Cn
    R_f = q - flow
    A = sigma.outer_product(sigma)
    A *= 0.0
    for i in ti.static(range(6)):
        A[i, i] = 1.0
    A += dlam * (C @ H_ss)
    b = C @ (normal + dlam * n_p)
    c = G @ normal
    d = q_p - dflow
    return R_sigma, R_f, A, b, c, d, q, flow


@ti.func
def _assemble_local_residual(
    C,
    sigma,
    sigma_trial,
    dlam,
    peeq_n,
    temperature,
    dt,
    yield_scale,
    criterion: ti.template(),
    hardening: ti.template(),
    params,
    active_peeq,
    frozen_segment: ti.template(),
):
    """Residual blocks only, via ``value_grad`` (no Hessian), for line-search probes.

    Bitwise-identical residuals to the full-Hessian assembly.
    """

    peeq = peeq_n + dlam
    q, normal, _q_p = _criterion_value_grad(
        criterion, frozen_segment, sigma, peeq, active_peeq, params
    )
    flow, _dflow = _flow_resistance(hardening, peeq, dlam, dt, temperature, yield_scale)
    R_sigma = sigma - sigma_trial + dlam * (C @ normal)
    R_f = q - flow
    return R_sigma, R_f, q, flow


@ti.func
def _algorithmic_tangent(C, A, b, c, d):
    """Solve the six strain derivatives through one final factorization."""

    zero = exact_zero_like(C[0, 0])
    J = ti.Matrix([[zero for _column in range(7)] for _row in range(7)])
    rhs_7x6 = ti.Matrix([[zero for _column in range(6)] for _row in range(7)])
    for i, j in ti.static(ti.ndrange(6, 6)):
        J[i, j] = A[i, j]
        rhs_7x6[i, j] = C[i, j]
    for i in ti.static(range(6)):
        J[i, 6] = b[i]
        J[6, i] = c[i]
    J[6, 6] = d

    derivatives, success, min_scaled_pivot = solve7_multi6(J, rhs_7x6)
    Cep = C
    Cep *= 0.0
    if success == 1:
        for i, j in ti.static(ti.ndrange(6, 6)):
            Cep[i, j] = derivatives[i, j]
    return Cep, success, min_scaled_pivot


@ti.func
def _knot_fraction_derivative(A, b, c, d, c_delta_eps, rate_coupling):
    """Return ``(d dlam / d fraction, success)`` at a converged sub-step from its own 7x7 system.

    Solves ``[[A, b], [c^T, d]] [dsigma/dw; ddlam/dw] = [C delta_eps; -rate_coupling]`` (no
    return-map replay); ``success == 0`` means fall back to bisection.
    """

    zero = exact_zero_like(d)
    J = ti.Matrix([[zero for _column in range(7)] for _row in range(7)])
    rhs = ti.Vector([zero for _row in range(7)])
    for i, j in ti.static(ti.ndrange(6, 6)):
        J[i, j] = A[i, j]
    for i in ti.static(range(6)):
        J[i, 6] = b[i]
        J[6, i] = c[i]
        rhs[i] = c_delta_eps[i]
    J[6, 6] = d
    rhs[6] = -rate_coupling

    solution, success, _min_scaled_pivot = solve7(J, rhs)
    slope = zero
    if success == 1:
        slope = solution[6]
    return slope, success


@ti.func
def _knot_fraction_derivative_keeping_factor(A, b, c, d, c_delta_eps, rate_coupling):
    """:func:`_knot_fraction_derivative` that also returns the factor of ``[[A, b], [c^T, d]]``.

    Returns ``(slope, success, lu, pivots, row_scale, col_scale)``; the factor may be used
    only when ``success == 1``.
    """

    zero = exact_zero_like(d)
    J = ti.Matrix([[zero for _column in range(7)] for _row in range(7)])
    rhs = ti.Vector([zero for _row in range(7)])
    for i, j in ti.static(ti.ndrange(6, 6)):
        J[i, j] = A[i, j]
    for i in ti.static(range(6)):
        J[i, 6] = b[i]
        J[6, i] = c[i]
        rhs[i] = c_delta_eps[i]
    J[6, 6] = d
    rhs[6] = -rate_coupling

    lu, pivots, row_scale, col_scale, success, _min_scaled_pivot = lu7_factor(J)
    slope = zero
    if success == 1:
        solution = lu7_solve(lu, pivots, row_scale, col_scale, rhs)
        slope = solution[6]
    return slope, success, lu, pivots, row_scale, col_scale


@ti.func
def _knot_segment_sensitivity(
    C,
    A,
    column7,
    c,
    diagonal7,
    rate_coupling,
    c_delta_eps,
    fraction,
    stress_sensitivity,
    fraction_sensitivity,
):
    """Chain total-increment sensitivities through one committed sub-step.

    Solves ``[[A, column7], [c^T, diagonal7]] [dsigma; d7] = rhs`` with
    ``rhs_sigma = dsigma_prev + fraction C - (C delta_eps) dfraction_prev`` and
    ``rhs_yield = rate_coupling dfraction_prev``. For a knot landing the seventh unknown is the
    CUMULATIVE consumed fraction (``column7 = -C delta_eps``, ``diagonal7 = rate_coupling``; the
    caller overwrites, not accumulates); for the final sub-step it is ``dlam`` (``b``, ``d``).
    """

    zero = exact_zero_like(fraction)
    J = ti.Matrix([[zero for _column in range(7)] for _row in range(7)])
    rhs = ti.Matrix([[zero for _column in range(6)] for _row in range(7)])
    for i, j in ti.static(ti.ndrange(6, 6)):
        J[i, j] = A[i, j]
        rhs[i, j] = stress_sensitivity[i, j] + fraction * C[i, j]
        rhs[i, j] -= c_delta_eps[i] * fraction_sensitivity[j]
    for i in ti.static(range(6)):
        J[i, 6] = column7[i]
        J[6, i] = c[i]
        rhs[6, i] = rate_coupling * fraction_sensitivity[i]
    J[6, 6] = diagonal7

    derivatives, success, _min_scaled_pivot = solve7_multi6(J, rhs)
    new_stress_sensitivity = stress_sensitivity
    new_seventh_sensitivity = fraction_sensitivity
    if success == 1:
        for i, j in ti.static(ti.ndrange(6, 6)):
            new_stress_sensitivity[i, j] = derivatives[i, j]
        for j in ti.static(range(6)):
            new_seventh_sensitivity[j] = derivatives[6, j]
    return new_stress_sensitivity, new_seventh_sensitivity, success


@ti.func
def _knot_final_segment_sensitivity_from_factor(
    C,
    lu,
    pivots,
    row_scale,
    col_scale,
    factor_ok,
    rate_coupling,
    c_delta_eps,
    fraction,
    stress_sensitivity,
    fraction_sensitivity,
):
    """:func:`_knot_segment_sensitivity` of a final sub-step from a factor already at hand.

    The factor is that of ``[[A, b], [c^T, d]]`` at the committed state, with its status
    ``factor_ok``. Not for a knot landing, whose seventh column and diagonal differ.
    """

    zero = exact_zero_like(fraction)
    rhs = ti.Matrix([[zero for _column in range(6)] for _row in range(7)])
    for i, j in ti.static(ti.ndrange(6, 6)):
        rhs[i, j] = stress_sensitivity[i, j] + fraction * C[i, j]
        rhs[i, j] -= c_delta_eps[i] * fraction_sensitivity[j]
    for i in ti.static(range(6)):
        rhs[6, i] = rate_coupling * fraction_sensitivity[i]

    new_stress_sensitivity = stress_sensitivity
    new_seventh_sensitivity = fraction_sensitivity
    if factor_ok == 1:
        derivatives = lu7_solve_multi6(lu, pivots, row_scale, col_scale, rhs)
        for i, j in ti.static(ti.ndrange(6, 6)):
            new_stress_sensitivity[i, j] = derivatives[i, j]
        for j in ti.static(range(6)):
            new_seventh_sensitivity[j] = derivatives[6, j]
    return new_stress_sensitivity, new_seventh_sensitivity, factor_ok


@ti.func
def _max_abs6(vector):
    result = ti.abs(vector[0])
    for i in ti.static(range(1, 6)):
        result = ti.max(result, ti.abs(vector[i]))
    return result


@ti.func
def _scaled_residual_norm(R_sigma, R_f, sigma_trial, q, flow, sigma_ref):
    stress_scale = ti.max(ti.abs(q), ti.abs(flow))
    stress_scale = ti.max(stress_scale, _max_abs6(sigma_trial))
    stress_scale = ti.max(stress_scale, sigma_ref)
    return ti.max(_max_abs6(R_sigma), ti.abs(R_f)) / stress_scale, stress_scale


@ti.func
def _finite_candidate(sigma, dlam, rnorm):
    finite = (dlam == dlam) and (rnorm == rnorm)
    finite = finite and (ti.abs(dlam) < 1.0e30) and (ti.abs(rnorm) < 1.0e30)
    for i in ti.static(range(6)):
        finite = finite and (sigma[i] == sigma[i]) and (ti.abs(sigma[i]) < 1.0e30)
    return finite


@ti.func
def _j2_diagnostic(sigma):
    mean = (sigma[0] + sigma[1] + sigma[2]) / 3.0
    norm2 = (sigma[0] - mean) ** 2
    norm2 += (sigma[1] - mean) ** 2 + (sigma[2] - mean) ** 2
    for i in ti.static(range(3, 6)):
        norm2 += 2.0 * sigma[i] ** 2
    return ti.sqrt(ti.max(1.5 * norm2, 0.0))


@ti.func
def _bounded_newton_attempt(
    C,
    G,
    sigma_start,
    dlam_start,
    sigma_trial,
    peeq_n,
    dt,
    temperature,
    yield_scale,
    criterion: ti.template(),
    hardening: ti.template(),
    params,
    max_iter,
    tol,
    line_search_steps,
    sigma_ref,
    active_peeq,
    frozen_segment: ti.template(),
    require_final_factors: ti.template() = False,
):
    """One bounded Newton/backtracking solve from a supplied ``(sigma_start, dlam_start)``.

    Returns ``(sigma, dlam, iterations, converged, local_failed, A, b, c, d)``; ``local_failed``
    flags a singular 7x7 or a line search with no decreasing candidate. Unless
    ``require_final_factors`` (compile-time), ``A, b, c, d`` belong to the last pre-step iterate;
    factor consumers re-assemble at the returned state. One textual ``_assemble_local_system``
    site keeps compile cost low (cost is quadratic in inlined derivative sites).
    """

    zero = exact_zero_like(dlam_start)
    sigma = sigma_start
    dlam = dlam_start
    A = C
    A *= 0.0
    b = sigma_trial
    b *= 0.0
    c = sigma_trial
    c *= 0.0
    d = zero
    iterations = ti.cast(0, ti.i32)
    converged = False
    local_failed = False

    for _entry in range(_MAX_NEWTON_ITERATIONS + 1):
        if _entry <= max_iter and max_iter > 0 and not converged and not local_failed:
            if _entry < max_iter:
                iterations += 1
            R_sigma, R_f, A, b, c, d, q, flow = _assemble_local_system(
                C,
                G,
                sigma,
                sigma_trial,
                dlam,
                peeq_n,
                temperature,
                dt,
                yield_scale,
                criterion,
                hardening,
                params,
                active_peeq,
                frozen_segment,
            )
            rnorm, _stress_scale = _scaled_residual_norm(
                R_sigma, R_f, sigma_trial, q, flow, sigma_ref
            )
            converged = rnorm <= tol

            if not converged and _entry < max_iter:
                scalar_zero = exact_zero_like(dlam)
                J = ti.Matrix([[scalar_zero for _column in range(7)] for _row in range(7)])
                rhs = ti.Vector([scalar_zero for _row in range(7)])
                for i, j in ti.static(ti.ndrange(6, 6)):
                    J[i, j] = A[i, j]
                for i in ti.static(range(6)):
                    J[i, 6] = b[i]
                    J[6, i] = c[i]
                    rhs[i] = -R_sigma[i]
                J[6, 6] = d
                rhs[6] = -R_f
                increment, solve_ok, _pivot = solve7(J, rhs)
                if solve_ok == 0:
                    local_failed = True
                else:
                    accepted = False
                    alpha = zero + 1.0
                    for _line_step in range(_MAX_LINE_SEARCH_STEPS + 1):
                        if _line_step <= line_search_steps and not accepted:
                            candidate_dlam = dlam + alpha * increment[6]
                            candidate_sigma = sigma
                            for i in ti.static(range(6)):
                                candidate_sigma[i] += alpha * increment[i]
                            if candidate_dlam >= zero:
                                (
                                    candidate_R_sigma,
                                    candidate_R_f,
                                    candidate_q,
                                    candidate_flow,
                                ) = _assemble_local_residual(
                                    C,
                                    candidate_sigma,
                                    sigma_trial,
                                    candidate_dlam,
                                    peeq_n,
                                    temperature,
                                    dt,
                                    yield_scale,
                                    criterion,
                                    hardening,
                                    params,
                                    active_peeq,
                                    frozen_segment,
                                )
                                candidate_norm, _candidate_scale = _scaled_residual_norm(
                                    candidate_R_sigma,
                                    candidate_R_f,
                                    sigma_trial,
                                    candidate_q,
                                    candidate_flow,
                                    sigma_ref,
                                )
                                # see lesson L095
                                if (
                                    _finite_candidate(
                                        candidate_sigma,
                                        candidate_dlam,
                                        candidate_norm,
                                    )
                                    and candidate_norm < rnorm
                                ):
                                    sigma = candidate_sigma
                                    dlam = candidate_dlam
                                    accepted = True
                                    if candidate_norm <= tol:
                                        if ti.static(not require_final_factors):
                                            # Keep the reported count; skip the next full assembly.
                                            if _entry + 1 < max_iter:
                                                iterations += 1
                                            converged = True
                            alpha *= 0.5
                    if not accepted:
                        local_failed = True

    return sigma, dlam, iterations, converged, local_failed, A, b, c, d


@ti.func
def _coupled_return_state(
    C,
    G,
    sigma_n,
    sigma_trial,
    q_trial,
    peeq_n,
    dt,
    temperature,
    yield_scale,
    criterion: ti.template(),
    hardening: ti.template(),
    params,
    max_iter,
    tol,
    line_search_steps,
    sigma_ref,
    active_peeq,
    frozen_segment: ti.template(),
    numerical_q_seed=0.0,
    use_numerical_seed: ti.template() = False,
    require_final_factors: ti.template() = False,
):
    """Common bounded local-return driver for every entry: two physical attempts, one tolerance.

    Attempt 1 starts from the closed-form initializer; if it fails and ``max_iter > 1``, attempt 2
    restarts from ``dlam = 0`` and is adopted only if ``rnorm <= tol``. Returned quantities,
    ``iterations`` included, describe the accepted attempt. Exhaustion REVERTS to ``sigma_n``,
    ``dlam = 0``, ``converged`` false (a refusal, not an elastic answer). ``tol`` is dimensionless.
    ``q_trial`` alone decides validity and the elastic/plastic gate; ``numerical_q_seed`` (with
    compile-time ``use_numerical_seed``) only seeds attempt 1. Without ``require_final_factors``
    the factors may be stale (see ``_bounded_newton_attempt``).
    """

    # Exact in-dtype zero: ``q_trial - q_trial`` becomes an FMA on CUDA (nonzero dlam when elastic).
    # see lesson L442
    zero = exact_zero_like(q_trial)
    flow_trial = zero
    dflow_trial = zero
    # see lesson L092
    valid_trial = (dt > zero) and (dt == dt) and (ti.abs(dt) < 1.0e30)
    # see lesson L094
    for i in ti.static(range(6)):
        valid_trial = valid_trial and (sigma_trial[i] == sigma_trial[i])
        valid_trial = valid_trial and (ti.abs(sigma_trial[i]) < 1.0e30)
        valid_trial = valid_trial and (sigma_n[i] == sigma_n[i])
        valid_trial = valid_trial and (ti.abs(sigma_n[i]) < 1.0e30)
    if valid_trial:
        # see lesson L096
        flow_trial, dflow_trial = hardening.static_yield(peeq_n, temperature, yield_scale)
    f_trial = q_trial - flow_trial
    trial_scale = ti.max(ti.abs(q_trial), ti.abs(flow_trial))
    trial_scale = ti.max(trial_scale, sigma_ref)
    valid_trial = valid_trial and (q_trial == q_trial) and (flow_trial == flow_trial)
    valid_trial = valid_trial and (ti.abs(q_trial) < 1.0e30)
    valid_trial = valid_trial and (ti.abs(flow_trial) < 1.0e30)
    plastic = (not valid_trial) or f_trial > tol * trial_scale

    sigma = sigma_trial
    dlam = zero
    A = C
    A *= 0.0
    b = sigma_n
    b *= 0.0
    c = sigma_n
    c *= 0.0
    d = zero
    iterations = ti.cast(0, ti.i32)
    converged = not plastic
    local_failed = not valid_trial

    if plastic and not local_failed:
        # Gradient entry suffices here (the Hessian would be discarded).
        _q, normal_trial, q_p_trial = _criterion_value_grad(
            criterion, frozen_segment, sigma_trial, peeq_n, active_peeq, params
        )
        Cn_trial = C @ normal_trial
        effective = (G @ normal_trial).dot(Cn_trial)
        denominator = effective + dflow_trial - q_p_trial
        denominator += ti.max(ti.abs(denominator), trial_scale) * 1.0e-14
        dlam_seed = zero
        if ti.static(use_numerical_seed):
            seed_f_trial = numerical_q_seed - flow_trial
            dlam_seed = ti.max(zero, seed_f_trial / denominator)
        else:
            dlam_seed = ti.max(zero, f_trial / denominator)

        for attempt_index in range(2):
            run_attempt = False
            start_dlam = zero
            if attempt_index == 0:
                run_attempt = True
                start_dlam = dlam_seed
            else:
                run_attempt = (not converged) and (max_iter > 1)
                start_dlam = zero
            if run_attempt:
                start_sigma = sigma_trial - start_dlam * Cn_trial
                (
                    a_sigma,
                    a_dlam,
                    a_iterations,
                    a_converged,
                    a_failed,
                    a_A,
                    a_b,
                    a_c,
                    a_d,
                ) = _bounded_newton_attempt(
                    C,
                    G,
                    start_sigma,
                    start_dlam,
                    sigma_trial,
                    peeq_n,
                    dt,
                    temperature,
                    yield_scale,
                    criterion,
                    hardening,
                    params,
                    max_iter,
                    tol,
                    line_search_steps,
                    sigma_ref,
                    active_peeq,
                    frozen_segment,
                    require_final_factors,
                )
                adopt = False
                if attempt_index == 0:
                    adopt = True
                else:
                    adopt = a_converged and not a_failed
                if adopt:
                    sigma = a_sigma
                    dlam = a_dlam
                    # Replaced, not accumulated: results describe the accepted attempt only.
                    iterations = a_iterations
                    converged = a_converged
                    local_failed = a_failed
                    A = a_A
                    b = a_b
                    c = a_c
                    d = a_d

    if plastic and (not converged or local_failed):
        sigma = sigma_n
        dlam = zero
        converged = False

    return sigma, dlam, iterations, converged, plastic, A, b, c, d


@ti.func
def _coupled_return(
    C,
    G,
    sigma_n,
    sigma_trial,
    q_trial,
    peeq_n,
    dt,
    temperature,
    yield_scale,
    criterion: ti.template(),
    hardening: ti.template(),
    params,
    max_iter,
    tol,
    line_search_steps,
    sigma_ref,
    active_peeq,
    frozen_segment: ti.template(),
    numerical_q_seed=0.0,
    use_numerical_seed: ti.template() = False,
):
    """``_coupled_return_state`` with final factors at the returned state (no Newton replay)."""

    sigma, dlam, iterations, converged, plastic, A, b, c, d = _coupled_return_state(
        C,
        G,
        sigma_n,
        sigma_trial,
        q_trial,
        peeq_n,
        dt,
        temperature,
        yield_scale,
        criterion,
        hardening,
        params,
        max_iter,
        tol,
        line_search_steps,
        sigma_ref,
        active_peeq,
        frozen_segment,
        numerical_q_seed,
        use_numerical_seed,
        True,
    )
    return sigma, dlam, iterations, converged, plastic, A, b, c, d


def raw_voigt_metric(ti_type=ti.f64):
    """Return ``diag(1,1,1,2,2,2)`` for raw tensorial Voigt contraction."""

    return ti.Matrix(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 2.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, 2.0],
        ],
        ti_type,
    )


def build_raw_voigt_elastic_matrix(elastic: object, ti_type=ti.f64):
    """Constant device matrix from the carrier's host ``raw_voigt_matrix()`` (raw tensorial Voigt).

    Checks symmetry and positive definiteness in the Voigt metric ``diag(1,1,1,2,2,2)``.
    """

    builder = getattr(elastic, "raw_voigt_matrix", None)
    if not callable(builder):
        raise TypeError(
            "elastic carrier must provide host raw_voigt_matrix() in canonical "
            "tensorial Voigt order."
        )
    raw = np.asarray(builder(), dtype=float)
    if raw.shape != (6, 6):
        raise ValueError(f"raw_voigt_matrix() must return shape (6, 6), got {raw.shape}.")
    if not np.all(np.isfinite(raw)):
        raise ValueError("raw_voigt_matrix() must contain only finite values.")
    metric_np = np.diag([1.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    energy_matrix = metric_np @ raw
    if not np.allclose(energy_matrix, energy_matrix.T, rtol=1.0e-12, atol=1.0e-12):
        raise ValueError("raw_voigt_matrix() must be symmetric in the Voigt metric.")
    if np.min(np.linalg.eigvalsh(energy_matrix)) <= 0.0:
        raise ValueError("raw_voigt_matrix() must be positive definite.")
    return ti.Matrix(raw.tolist(), ti_type)


@ti.data_oriented
class _SeparableStaticYieldAdapter:
    """Adapter giving a separable ``R(p) H(edot) Q(T)`` carrier a rate-free ``static_yield``.

    Requires ``get_R``, ``get_dR``, ``get_Q``; never infers the zero-rate value from ``eval_components``.
    """

    def __init__(self, hardening: object) -> None:
        self.hardening = hardening

    @ti.func
    def static_yield(self, peeq, temperature, yield_scale):
        thermal = self.hardening.get_Q(temperature)
        static_flow = self.hardening.get_R(peeq, yield_scale) * thermal
        static_slope = self.hardening.get_dR(peeq, yield_scale) * thermal
        return static_flow, static_slope

    @ti.func
    def eval_components(self, peeq, edot, temperature, yield_scale):
        return self.hardening.eval_components(peeq, edot, temperature, yield_scale)

    @ti.func
    def get_dR(self, peeq, yield_scale=1.0):
        return self.hardening.get_dR(peeq, yield_scale)

    @ti.func
    def get_dH(self, edot):
        return self.hardening.get_dH(edot)

    @ti.func
    def get_dQ(self, temperature):
        return self.hardening.get_dQ(temperature)


def _has_exact_positional_signature(method: object, arity: int) -> bool:
    try:
        parameters = tuple(signature(method).parameters.values())
    except (TypeError, ValueError):
        return False
    return len(parameters) == arity and all(
        parameter.kind in _POSITIONAL_PARAMETER_KINDS for parameter in parameters
    )


def _require_piecewise_peeq_surface(criterion: object) -> int:
    """Validate a ``piecewise_peeq`` criterion's full knot seam (exact arities); return ``peeq_segment_count``.

    Flag- or name-only admission would let a half-migrated criterion run unsplit.
    """

    missing = [
        name for name in _PIECEWISE_PEEQ_SURFACE if not callable(getattr(criterion, name, None))
    ]
    if missing:
        raise TypeError(
            "AssociativeAnisotropicPlasticity criterion declares piecewise_peeq "
            f"but is missing required knot-seam method(s): {missing}."
        )
    incompatible = [
        name
        for name, arity in _PIECEWISE_PEEQ_SURFACE.items()
        if not _has_exact_positional_signature(getattr(criterion, name), arity)
    ]
    if incompatible:
        raise TypeError(
            "AssociativeAnisotropicPlasticity requires exact knot-seam "
            "signatures value_frozen_segment(sigma, peeq, active_peeq, params), "
            "value_grad_frozen_segment(...), value_grad_hess_frozen_segment(...), "
            "peeq_segment_ceiling(peeq), and next_peeq_knot(peeq); "
            f"incompatible method(s): {sorted(incompatible)}."
        )
    segment_count = getattr(criterion, "peeq_segment_count", None)
    if (
        isinstance(segment_count, bool)
        or not isinstance(segment_count, (int, np.integer))
        or int(segment_count) < 1
        or int(segment_count) > _MAX_KNOT_SEGMENTS
    ):
        raise ValueError(
            "AssociativeAnisotropicPlasticity requires a piecewise_peeq "
            "criterion to declare an integer peeq_segment_count in "
            f"[1, {_MAX_KNOT_SEGMENTS}]; got {segment_count!r}."
        )
    return int(segment_count)


def _require_hardening_derivatives(hardening: object) -> object:
    missing = [
        method
        for method in _HARDENING_DERIVATIVE_SURFACE
        if not callable(getattr(hardening, method, None))
    ]
    if missing:
        raise TypeError(
            "AssociativeAnisotropicPlasticity hardening carrier is missing "
            f"required derivative method(s): {missing}."
        )
    static_yield = getattr(hardening, "static_yield", None)
    if callable(static_yield):
        if not _has_exact_positional_signature(static_yield, 3):
            raise TypeError(
                "AssociativeAnisotropicPlasticity hardening carrier "
                "static_yield must have exact signature "
                "(peeq, temperature, yield_scale)."
            )
        return hardening
    missing_static_components = [
        method
        for method in _SEPARABLE_STATIC_YIELD_SURFACE
        if not callable(getattr(hardening, method, None))
    ]
    if missing_static_components:
        raise TypeError(
            "AssociativeAnisotropicPlasticity hardening carrier must provide "
            "static_yield(peeq, temperature, yield_scale), or the explicit "
            "separable adapter surface get_R/get_dR/get_Q; missing adapter "
            f"method(s): {missing_static_components}."
        )
    expected_arities = {"get_R": 2, "get_dR": 2, "get_Q": 1}
    incompatible_signatures = [
        method
        for method, arity in expected_arities.items()
        if not _has_exact_positional_signature(getattr(hardening, method), arity)
    ]
    # see lesson L098
    if incompatible_signatures:
        raise TypeError(
            "AssociativeAnisotropicPlasticity requires exact separable adapter "
            "signatures get_R(peeq, yield_scale), get_dR(peeq, yield_scale), "
            "and get_Q(temperature); incompatible method(s): "
            f"{incompatible_signatures}. Coupled/nonseparable carriers must "
            "provide an explicit static_yield method."
        )
    return _SeparableStaticYieldAdapter(hardening)


@ti.data_oriented
class AssociativeAnisotropicPlasticityBlock:
    """Registered associative anisotropic plasticity return block.

    Parameter values are read at run time, so a new card reuses the compiled kernels: the
    raw-Voigt elastic matrix lives in a 0-D field, the criterion row in ``criterion_params``
    (:meth:`set_criterion_params`), and the hardening of a typed law (JohnsonCook,
    PowerLawModel, PowerLawSimp, VoceHardeningModel) in a one-row field
    (:meth:`set_hardening_constants`). Any other hardening carrier stays baked
    (``hardening_kind == "baked"``). Every entry's ``criterion_params`` is the criterion row;
    the scalar placeholder ``0.0`` selects the block's own row. The fields die with
    ``ti.reset()``.
    """

    contract = EVP_BEHAVIOUR_CONTRACT
    compatibility = BehaviourCompatibility(criteria=_ANISOTROPIC_CRITERIA)
    plastic_implemented = True

    internal_variables = (
        "sigma",
        "peeq",
        "edot",
        "temperature",
        "plastic_work",
    )
    result_fields = (
        "stress",
        "peeq",
        "edot",
        "eqv_stress",
        "j2_vm",
        "dlam",
        "plastic_work_increment",
        "iterations",
        "substeps",
        "converged",
    )
    tangent_result_fields = (*result_fields, "Cep")
    # Opt-in knot diagnostics, kept out of the fixed-arity ``EVPBehaviour_v1`` result tuples.
    knot_diagnostic_fields = ("knot_skips", "knot_probes")
    diagnostic_result_fields = (*result_fields, *knot_diagnostic_fields)
    tangent_diagnostic_result_fields = (
        *tangent_result_fields,
        *knot_diagnostic_fields,
    )

    def __init__(
        self,
        stress_model: object | None = None,
        criterion: object | None = None,
        *,
        context: object | None = None,
        ti_type=ti.f64,
        max_iter=30,
        rel_tol=None,
        abs_tol=None,
        line_search_steps=8,
        derivative_mode="analytic_grad_numeric_hess",
        substep_policy=None,
    ) -> None:
        if stress_model is None:
            raise ValueError("AssociativeAnisotropicPlasticity requires a stress_model carrier.")
        if criterion is None:
            raise ValueError("AssociativeAnisotropicPlasticity requires a criterion component.")

        criterion_name = component_name(criterion, role="criterion")
        if criterion_name not in _ANISOTROPIC_CRITERIA:
            raise ValueError(
                "AssociativeAnisotropicPlasticity does not support criterion "
                f"{criterion_name!r}; supported={sorted(_ANISOTROPIC_CRITERIA)}."
            )
        validate_criterion_type(type(criterion))
        if criterion.associative is not True:
            raise ValueError(
                "AssociativeAnisotropicPlasticity v1 requires an associative criterion."
            )
        for state_name in _ORIENTATION_STATE:
            if hasattr(criterion, state_name):
                raise ValueError(
                    f"Criterion orientation state {state_name!r} is forbidden; "
                    "orientation is owned outside the behaviour."
                )

        elastic = getattr(stress_model, "elastic", None)
        hardening = getattr(stress_model, "plastic", None)
        if elastic is None:
            raise TypeError("stress_model must expose an elastic carrier.")
        if hardening is None:
            raise TypeError("stress_model must expose a plastic hardening carrier.")
        hardening, self.hardening_kind = runtime_hardening(hardening, ti_type)
        hardening = _require_hardening_derivatives(hardening)

        if isinstance(max_iter, bool) or int(max_iter) != max_iter or int(max_iter) < 0:
            raise ValueError("max_iter must be a non-negative integer.")
        if int(max_iter) > _MAX_NEWTON_ITERATIONS:
            raise ValueError(f"max_iter must not exceed {_MAX_NEWTON_ITERATIONS}.")
        if (
            isinstance(line_search_steps, bool)
            or int(line_search_steps) != line_search_steps
            or int(line_search_steps) < 0
        ):
            raise ValueError("line_search_steps must be a non-negative integer.")
        if int(line_search_steps) > _MAX_LINE_SEARCH_STEPS:
            raise ValueError(f"line_search_steps must not exceed {_MAX_LINE_SEARCH_STEPS}.")
        # Other derivative modes are not implemented; accepting them would run the same algorithm.
        # see lesson L108
        if derivative_mode != _DERIVATIVE_MODE:
            raise ValueError(
                f"derivative_mode must be {_DERIVATIVE_MODE!r}; got {derivative_mode!r}."
            )
        rel_default, abs_default = default_convergence_tolerances(ti_type)
        if rel_tol is None:
            rel_tol = rel_default
        if abs_tol is None:
            abs_tol = abs_default
        rel_tol_value = float(rel_tol)
        abs_tol_value = float(abs_tol)
        # see lesson L087
        if (
            isinstance(rel_tol, bool)
            or isinstance(abs_tol, bool)
            or not np.isfinite(rel_tol_value)
            or not np.isfinite(abs_tol_value)
            or rel_tol_value <= 0.0
            or abs_tol_value <= 0.0
        ):
            raise ValueError("rel_tol and abs_tol must be finite positive numbers.")

        self.stress_model = stress_model
        self.elastic = elastic
        self.hardening = hardening
        self.criterion = criterion
        self.context = context
        self.float_ti = ti_type
        self.max_iter = int(max_iter)
        # Primary tolerance floored at 16 eps (sub-eps targets are unreachable).
        self._tol_floor = convergence_tolerance_floor(ti_type)
        if rel_tol_value < self._tol_floor:
            warnings.warn(
                f"Requested rel_tol={rel_tol_value:.3e} is below the "
                f"dtype-eps floor {self._tol_floor:.3e} for {ti_type}; the "
                f"executed convergence target is clamped to the floor "
                f"(a tighter target is unreachable in this precision).",
                stacklevel=2,
            )
        self.rel_tol = max(rel_tol_value, self._tol_floor)
        self.abs_tol = abs_tol_value
        self.line_search_steps = int(line_search_steps)
        self.derivative_mode = derivative_mode
        if substep_policy is not None:
            if not isinstance(substep_policy, SubstepPolicy):
                raise TypeError("substep_policy must be a SubstepPolicy or None.")
            controls = (
                ("max_substeps", substep_policy.max_substeps, 1, 1 << 20),
                ("cut_factor", substep_policy.cut_factor, 2, 1 << 20),
            )
            for name, value, minimum, maximum in controls:
                if (
                    isinstance(value, bool)
                    or not isinstance(value, (int, np.integer))
                    or int(value) < minimum
                    or int(value) > maximum
                ):
                    raise ValueError(
                        f"substep_policy.{name} must be an integer in [{minimum}, {maximum}]."
                    )
        self.substep_policy = substep_policy
        # Taichi does not lower Python identity operators inside ti.static;
        # see lesson L101
        self.use_substepping = substep_policy is not None
        # Knot-aware return wiring: host bools gating ti.static branches.
        piecewise = getattr(criterion, "piecewise_peeq", False) is True
        knot_landing_budget = 0
        if piecewise:
            knot_landing_budget = _require_piecewise_peeq_surface(criterion)
            if self.use_substepping:
                raise ValueError(
                    "AssociativeAnisotropicPlasticity cannot combine a "
                    f"piecewise-in-peeq criterion ({criterion_name!r}) with a "
                    "substep_policy: knot splitting and the substepping retry "
                    "ladder are two outer orchestrations of the same inner "
                    "return and are not composed in this release. Drop "
                    "substep_policy (the knot split already subdivides the "
                    "increment) or use a criterion without knot structure."
                )
        self.frozen_segment_criterion = piecewise
        self.use_knot_splitting = piecewise
        self.knot_landing_budget = knot_landing_budget
        # Host values so they can bound the device loop at trace time.
        self.knot_landing_tol = knot_landing_tolerance(ti_type, self.rel_tol, self.abs_tol)
        # Clamped so the two bands never invert (the device clamps again for a per-call tol).
        self.knot_landing_refinement = knot_landing_refinement(ti_type, self.rel_tol, self.abs_tol)
        self.knot_probe_budget = knot_landing_probe_budget(ti_type)
        self.knot_fraction_resolution = knot_fraction_resolution(ti_type)
        # Host copy for host use; kernels read the field through ``elastic_operator``.
        self.C = build_raw_voigt_elastic_matrix(elastic, ti_type)
        self.G = raw_voigt_metric(ti_type)
        self._C_field = ti.types.matrix(6, 6, ti_type).field(shape=())
        self._C_field[None] = self.C
        self.criterion_params = make_criterion_param_field(criterion, ti_type)

    @ti.func
    def elastic_operator(self):
        """Raw-Voigt elastic matrix ``C``, read from its 0-D field."""

        return self._C_field[None]

    @ti.func
    def _criterion_params(self, params):
        """``params``, or the block's own criterion row for the scalar placeholder."""

        if ti.static(self._uses_own_row(params)):
            return self.criterion_params[None]
        else:
            return params

    @property
    def _criterion_has_row(self):
        return hasattr(self.criterion.make_param_type(self.float_ti), "field")

    def _uses_own_row(self, params):
        """Trace-time test: a scalar placeholder given to a criterion with a row."""

        return self._criterion_has_row and is_scalar_placeholder(params)

    def set_criterion_params(self, row):
        """Re-card the criterion row without recompiling.

        ``row`` is validated by the criterion's ``encode_palette_row`` (a schema-named
        mapping or a sequence in ``CRITERION_PARAM_SCHEMAS`` order).
        """

        encode = getattr(self.criterion, "encode_palette_row", None)
        if not callable(encode) or not self._criterion_has_row:
            raise RuntimeError(
                f"criterion {type(self.criterion).__name__} has no runtime parameter row."
            )
        self.criterion_params[None] = [float(v) for v in encode(row)]

    def set_hardening_constants(self, **constants):
        """Re-card the values of a typed hardening law without recompiling.

        Omitted names keep their values; a baked carrier raises.
        """

        if self.hardening_kind == BAKED:
            raise RuntimeError(
                "set_hardening_constants needs a typed hardening law (JohnsonCook, "
                "PowerLawModel, PowerLawSimp, VoceHardeningModel) or a carrier with "
                f"runtime_twin(); {type(self.stress_model.plastic).__name__} is baked "
                "into the kernel."
            )
        self.hardening.set_constants(**constants)

    def integrate(self, state, delta_eps, dt, **kwargs):
        """Delegate host integration to the explicit application context."""

        driver = getattr(self.context, "integrate", None)
        if not callable(driver):
            raise RuntimeError(
                "AssociativeAnisotropicPlasticity host integration requires "
                "context.integrate(behaviour, state, delta_eps, dt, **kwargs)."
            )
        result = driver(self, state, delta_eps, dt, **kwargs)
        if not isinstance(result, tuple) or len(result) not in (2, 3):
            raise TypeError(
                "context.integrate must return (sigma, state) or (sigma, state, tangent)."
            )
        return result

    @ti.func
    def _converged_factors(
        self,
        sigma_n,
        delta_eps,
        stress,
        dlam,
        peeq_n,
        dt,
        temperature,
        yield_scale,
        criterion_params,
        active_peeq=-1.0,
    ):
        """Assemble final ``A, b, c, d`` once at a converged state (trial stress not needed: ``stress`` stands in)."""

        active = ti.cast(active_peeq, self.float_ti)
        if ti.static(self.frozen_segment_criterion):
            if active_peeq < 0.0:
                active, _has_ceiling = self.criterion.peeq_segment_ceiling(peeq_n)
        _R_sigma, _R_f, A, b, c, d, _q, _flow = _assemble_local_system(
            self.elastic_operator(),
            self.G,
            stress,
            stress,
            dlam,
            peeq_n,
            temperature,
            dt,
            yield_scale,
            self.criterion,
            self.hardening,
            criterion_params,
            active,
            self.frozen_segment_criterion,
        )
        return A, b, c, d

    @ti.func
    def _update_result(
        self,
        sigma_n,
        delta_eps,
        peeq_n,
        dt,
        temperature,
        yield_scale,
        criterion_params,
        max_iter_override=-1,
        tol_override=-1.0,
        active_peeq=-1.0,
    ):
        """One elastic trial or coupled plastic corrector result (state-only return).

        Negative ``max_iter_override``/``tol_override`` select the defaults; a negative
        ``active_peeq`` resolves to the forward segment ceiling at ``peeq_n``. The trailing
        ``A, b, c, d`` may be stale: factor consumers call ``_converged_factors``.
        """

        eff_max_iter = ti.cast(self.max_iter, ti.i32)
        if max_iter_override >= 0:
            eff_max_iter = ti.min(ti.cast(max_iter_override, ti.i32), _MAX_NEWTON_ITERATIONS)
        tol_eff = ti.cast(self.rel_tol + self.abs_tol, self.float_ti)
        if tol_override >= 0.0:
            tol_eff = ti.cast(tol_override, self.float_ti)
        tol_eff = ti.max(tol_eff, ti.cast(self._tol_floor, self.float_ti))

        active = ti.cast(active_peeq, self.float_ti)
        if ti.static(self.frozen_segment_criterion):
            if active_peeq < 0.0:
                active, _has_ceiling = self.criterion.peeq_segment_ceiling(peeq_n)

        sigma_trial, j2_vm, _deviator = elastic_predictor(
            sigma_n, self.elastic_operator(), delta_eps
        )
        q_trial = _criterion_value(
            self.criterion,
            self.frozen_segment_criterion,
            sigma_trial,
            peeq_n,
            active,
            criterion_params,
        )
        stress, dlam, iterations, converged, plastic, A, b, c, d = _coupled_return_state(
            self.elastic_operator(),
            self.G,
            sigma_n,
            sigma_trial,
            q_trial,
            peeq_n,
            dt,
            temperature,
            yield_scale,
            self.criterion,
            self.hardening,
            criterion_params,
            eff_max_iter,
            tol_eff,
            self.line_search_steps,
            self.criterion.sigma_ref,
            active,
            self.frozen_segment_criterion,
        )
        zero = ti.cast(0.0, self.float_ti)
        one_i = ti.cast(1, ti.i32)
        # see lesson L097
        dlam_result = ti.cast(dlam, self.float_ti)
        peeq = peeq_n
        edot = zero
        j2_vm = _j2_diagnostic(stress)
        plastic_work_increment = zero
        # Equivalent stress evaluated once, at the committed peeq on a converged plastic step.
        eqv_stress = zero
        if converged and plastic:
            peeq = peeq_n + dlam_result
            edot = dlam_result / dt
            eqv_stress = ti.cast(
                _criterion_value(
                    self.criterion,
                    self.frozen_segment_criterion,
                    stress,
                    peeq,
                    active,
                    criterion_params,
                ),
                self.float_ti,
            )
            plastic_work_increment = ti.max(zero, dlam_result * eqv_stress)
        else:
            eqv_stress = ti.cast(
                _criterion_value(
                    self.criterion,
                    self.frozen_segment_criterion,
                    stress,
                    peeq_n,
                    active,
                    criterion_params,
                ),
                self.float_ti,
            )
        return (
            stress,
            peeq,
            edot,
            eqv_stress,
            j2_vm,
            dlam_result,
            plastic_work_increment,
            iterations,
            one_i,
            converged,
            plastic,
            A,
            b,
            c,
            d,
        )

    @ti.func
    def _knot_split_result(
        self,
        sigma_n,
        delta_eps,
        peeq_n,
        dt,
        temperature,
        yield_scale,
        criterion_params,
        max_iter_override,
        tol_override,
        want_tangent: ti.template(),
    ):
        """Integrate one increment split at every crossed peeq knot.

        The remaining increment runs on the frozen segment; on a crossing, the cumulative fraction
        landing on the ceiling is found by safeguarded Newton, committed with ``peeq`` snapped to the
        knot, and the remainder continues on the next segment. A knot jumped at first yield is
        skipped (ACCEPTED DEVIATION, see module docstring). Returns the tangent-carrying result plus
        ``(knot_skips, knot_probes)``; ``want_tangent`` is compile-time (see
        lesson L100). Any failure reverts to ``(sigma_n, peeq_n)`` with
        ``converged == 0``; only ``knot_probes`` (work done) is not reverted.
        """

        zero = ti.cast(0.0, self.float_ti)
        one = ti.cast(1.0, self.float_ti)
        half = ti.cast(0.5, self.float_ti)
        # Landing band resolved like _update_result, so a per-call tol moves it too.
        landing_tol = ti.cast(self.knot_landing_tol, self.float_ti)
        if tol_override >= 0.0:
            landing_tol = ti.cast(tol_override, self.float_ti)
        landing_tol = ti.max(landing_tol, ti.cast(self._tol_floor, self.float_ti))
        # The eps-level band must never be looser than the band it backstops.
        refine_tol = ti.min(ti.cast(self.knot_landing_refinement, self.float_ti), landing_tol)
        fraction_floor = ti.cast(self.knot_fraction_resolution, self.float_ti)
        jump_margin = ti.cast(_KNOT_JUMP_MARGIN, self.float_ti)

        ceiling, has_ceiling = self.criterion.peeq_segment_ceiling(peeq_n)
        eqv_initial = ti.cast(
            _criterion_value(
                self.criterion,
                self.frozen_segment_criterion,
                sigma_n,
                peeq_n,
                ceiling,
                criterion_params,
            ),
            self.float_ti,
        )
        j2_initial = _j2_diagnostic(sigma_n)

        sigma_committed = sigma_n
        peeq_committed = peeq_n
        consumed = zero
        dlam_total = zero
        work_total = zero
        iterations_total = ti.cast(0, ti.i32)
        eqv_committed = eqv_initial
        j2_committed = j2_initial
        landings = ti.cast(0, ti.i32)
        # ``skips`` signals the accepted deviation; ``probes`` is per knot, ``probes_executed`` per call.
        skips = ti.cast(0, ti.i32)
        probes_executed = ti.cast(0, ti.i32)

        # Sensitivities of the committed state; peeq needs none (each sub-step starts at a knot or n).
        c_delta_eps = self.elastic_operator() @ delta_eps
        stress_sensitivity = self.elastic_operator()
        stress_sensitivity *= 0.0
        fraction_sensitivity = sigma_n
        fraction_sensitivity *= 0.0

        searching = False
        probes = ti.cast(0, ti.i32)
        fraction_lo = zero
        fraction_hi = zero
        dlam_hi = zero
        previous_residual = zero
        newton_fraction = zero
        newton_ready = False
        force_bisect = False
        done = False
        failed = False
        # Compile-time: keep each probe's factor for the tangent of the final sub-step.
        reuse_factor = ti.static(want_tangent and knot_tangent_reuses_factor())

        # Serial: each trip reads the previous commit, and ``break`` is illegal in an offloaded loop.
        ti.loop_config(serialize=True)
        for _attempt in range(self.knot_landing_budget * (self.knot_probe_budget + 1) + 2):
            # Exit once settled; an elastic point would otherwise pay every trip.
            if done or failed:
                break
            else:
                target = ceiling - peeq_committed
                fraction = one - consumed
                width = fraction_hi - fraction_lo
                if searching:
                    # Safeguarded Newton in the bracket; bisection is forced after a probe
                    # that failed to halve the bracket (at most two probes per halving).
                    fraction = half * (fraction_lo + fraction_hi)
                    if newton_ready and not force_bisect:
                        if newton_fraction > fraction_lo and newton_fraction < fraction_hi:
                            fraction = newton_fraction

                (
                    stress,
                    peeq,
                    edot,
                    eqv_stress,
                    j2_vm,
                    dlam,
                    plastic_work,
                    iterations,
                    _one_substep,
                    converged,
                    plastic,
                    A,
                    b,
                    c,
                    d,
                ) = self._update_result(
                    sigma_committed,
                    fraction * delta_eps,
                    peeq_committed,
                    fraction * dt,
                    temperature,
                    yield_scale,
                    criterion_params,
                    max_iter_override,
                    tol_override,
                    ceiling,
                )
                probes_executed += 1

                if plastic and converged:
                    A, b, c, d = self._converged_factors(
                        sigma_committed,
                        fraction * delta_eps,
                        stress,
                        dlam,
                        peeq_committed,
                        fraction * dt,
                        temperature,
                        yield_scale,
                        criterion_params,
                        ceiling,
                    )

                # d dlam / d fraction from this probe's own system (search work, not tangent work).
                rate_coupling_probe = zero
                if plastic and edot > zero:
                    rate_coupling_probe = (
                        _flow_rate_sensitivity(self.hardening, peeq, edot, temperature, yield_scale)
                        * edot
                        / fraction
                    )
                fraction_slope = zero
                slope_ok = ti.cast(0, ti.i32)
                if ti.static(reuse_factor):
                    if plastic and converged:
                        (
                            fraction_slope,
                            slope_ok,
                            probe_lu,
                            probe_pivots,
                            probe_row_scale,
                            probe_col_scale,
                        ) = _knot_fraction_derivative_keeping_factor(
                            A, b, c, d, c_delta_eps, rate_coupling_probe
                        )
                        # A probe committed as the final sub-step has the matrix just factored
                        # and this rate coupling, so its tangent columns are solved here, while
                        # the factor is in scope. The test must select exactly the probes that
                        # get ``action = 2`` below.
                        commits_final = (
                            _finite_candidate(stress, dlam, peeq)
                            and not searching
                            and not (has_ceiling == 1 and peeq > ceiling)
                        )
                        if commits_final:
                            (
                                stress_sensitivity,
                                _unchanged_fraction_sensitivity,
                                final_ok,
                            ) = _knot_final_segment_sensitivity_from_factor(
                                self.elastic_operator(),
                                probe_lu,
                                probe_pivots,
                                probe_row_scale,
                                probe_col_scale,
                                slope_ok,
                                rate_coupling_probe,
                                c_delta_eps,
                                fraction,
                                stress_sensitivity,
                                fraction_sensitivity,
                            )
                            if final_ok == 0:
                                failed = True
                elif plastic and converged:
                    fraction_slope, slope_ok = _knot_fraction_derivative(
                        A, b, c, d, c_delta_eps, rate_coupling_probe
                    )
                usable_slope = (slope_ok == 1) and (fraction_slope > zero)

                # action 0: bracket/detect, 1: commit a knot landing, 2: commit the final sub-step.
                # Only converged, finite probes are classified (``peeq > ceiling`` is false for NaN).
                action = 0
                skip_knot = False
                if not converged or not _finite_candidate(stress, dlam, peeq):
                    failed = True
                elif searching:
                    residual = dlam - target
                    residual_abs = ti.abs(residual)
                    # Two-band acceptance: eps-level band, or ``landing_tol`` once the residual stops
                    # halving. Only a plastic probe can land (an elastic one would invent the target).
                    stagnated = (residual_abs <= landing_tol * target) and (
                        residual_abs >= half * previous_residual
                    )
                    if plastic and (residual_abs <= refine_tol * target or stagnated):
                        action = 1
                    elif (
                        plastic
                        and residual > zero
                        and usable_slope
                        and residual > jump_margin * fraction_slope * width
                    ) or (width <= fraction_floor * fraction_hi):
                        # No landing fraction: dlam jumps over the target at first yield, or the
                        # bracket has collapsed to dtype resolution. Skip the knot.
                        skip_knot = True
                    else:
                        if residual < zero:
                            fraction_lo = fraction
                        else:
                            fraction_hi = fraction
                            dlam_hi = dlam
                        force_bisect = (fraction_hi - fraction_lo) > half * width
                        previous_residual = residual_abs
                        newton_ready = False
                        if plastic and usable_slope:
                            newton_fraction = fraction - residual / fraction_slope
                            newton_ready = True
                        probes += 1
                        if probes >= self.knot_probe_budget:
                            failed = True
                elif has_ceiling == 1 and peeq > ceiling:
                    # The remainder crosses the ceiling: dlam(0) = 0 completes the bracket.
                    fraction_lo = zero
                    fraction_hi = fraction
                    dlam_hi = dlam
                    previous_residual = ti.abs(dlam - target)
                    searching = True
                    probes = ti.cast(0, ti.i32)
                    force_bisect = False
                    newton_ready = False
                    if usable_slope:
                        newton_fraction = fraction - (dlam - target) / fraction_slope
                        newton_ready = True
                else:
                    # The factor-reuse form selects these probes by ``commits_final`` above.
                    action = 2

                if skip_knot:
                    # DEVIATION SITE: no fraction lands on this knot (dlam jumps over the target at
                    # first yield), so the committed sub-step spans it on one frozen segment; only
                    # possible for a knot closer than ``dt * edot0`` (#760). Advance the ceiling past
                    # the smallest dlam observed above the target; ``> target`` keeps it increasing.
                    jump_dlam = dlam_hi
                    if plastic and dlam > target and dlam < dlam_hi:
                        jump_dlam = dlam
                    jump_peeq = peeq_committed + jump_dlam
                    ceiling, has_ceiling = self.criterion.peeq_segment_ceiling(jump_peeq)
                    skips += 1
                    searching = False
                    probes = ti.cast(0, ti.i32)
                    newton_ready = False
                    force_bisect = False

                if action != 0:
                    committed_dlam = dlam
                    committed_peeq = peeq
                    committed_work = plastic_work
                    if action == 1:
                        # Snap onto the knot (miss within the landing tolerance) for consistency.
                        committed_dlam = target
                        committed_peeq = ceiling
                        committed_work = ti.max(zero, target * eqv_stress)
                    if ti.static(want_tangent):
                        if plastic:
                            column7 = b
                            diagonal7 = d
                            rate_coupling = zero
                            if edot > zero:
                                rate_coupling = (
                                    _flow_rate_sensitivity(
                                        self.hardening,
                                        committed_peeq,
                                        edot,
                                        temperature,
                                        yield_scale,
                                    )
                                    * edot
                                    / fraction
                                )
                            if action == 1:
                                column7 = -c_delta_eps
                                diagonal7 = rate_coupling
                            if ti.static(reuse_factor):
                                # The tangent of a final sub-step was solved with its probe's factor.
                                if action == 1:
                                    (
                                        stress_sensitivity,
                                        seventh_sensitivity,
                                        sensitivity_ok,
                                    ) = _knot_segment_sensitivity(
                                        self.elastic_operator(),
                                        A,
                                        column7,
                                        c,
                                        diagonal7,
                                        rate_coupling,
                                        c_delta_eps,
                                        fraction,
                                        stress_sensitivity,
                                        fraction_sensitivity,
                                    )
                                    if sensitivity_ok == 0:
                                        failed = True
                                    else:
                                        fraction_sensitivity = seventh_sensitivity
                            else:
                                (
                                    stress_sensitivity,
                                    seventh_sensitivity,
                                    sensitivity_ok,
                                ) = _knot_segment_sensitivity(
                                    self.elastic_operator(),
                                    A,
                                    column7,
                                    c,
                                    diagonal7,
                                    rate_coupling,
                                    c_delta_eps,
                                    fraction,
                                    stress_sensitivity,
                                    fraction_sensitivity,
                                )
                                if sensitivity_ok == 0:
                                    failed = True
                                elif action == 1:
                                    fraction_sensitivity = seventh_sensitivity
                        else:
                            for i, j in ti.static(ti.ndrange(6, 6)):
                                stress_sensitivity[i, j] += fraction * self.elastic_operator()[i, j]
                                stress_sensitivity[i, j] -= c_delta_eps[i] * fraction_sensitivity[j]
                    sigma_committed = stress
                    peeq_committed = committed_peeq
                    consumed += fraction
                    dlam_total += committed_dlam
                    work_total += committed_work
                    # Committed sub-steps only; discarded probes go to ``knot_probes``.
                    iterations_total += iterations
                    eqv_committed = eqv_stress
                    j2_committed = j2_vm
                    if action == 1:
                        landings += 1
                        searching = False
                        probes = ti.cast(0, ti.i32)
                        # Advance from the knot itself, never from a rounded committed peeq.
                        ceiling, has_ceiling = self.criterion.peeq_segment_ceiling(ceiling)
                        if (one - consumed) <= zero:
                            # Whole increment consumed: the knot state is the end state.
                            done = True
                    else:
                        done = True

        stress_out = sigma_committed
        peeq_out = peeq_committed
        edot_out = zero
        eqv_out = eqv_committed
        j2_out = j2_committed
        dlam_out = dlam_total
        work_out = work_total
        iterations_out = iterations_total
        landings_out = landings
        skips_out = skips
        tangent_out = stress_sensitivity
        converged_out = done and not failed
        if converged_out:
            if dt > zero:
                # Whole-increment average rate (as in substepping); yield holds at the final
                # sub-step's own rate, so do not recompute rate-dependent flow from ``edot``.
                edot_out = dlam_total / dt
        else:
            stress_out = sigma_n
            peeq_out = peeq_n
            eqv_out = eqv_initial
            j2_out = j2_initial
            dlam_out = zero
            work_out = zero
            iterations_out = ti.cast(0, ti.i32)
            # Full revert: no landing or skip leaks beside converged == 0 (probes_executed stays).
            landings_out = ti.cast(0, ti.i32)
            skips_out = ti.cast(0, ti.i32)
            tangent_out = self.elastic_operator()
            tangent_out *= 0.0
        return (
            stress_out,
            peeq_out,
            edot_out,
            eqv_out,
            j2_out,
            dlam_out,
            work_out,
            iterations_out,
            landings_out + 1,
            converged_out,
            tangent_out,
            skips_out,
            probes_executed,
        )

    @ti.func
    def j2_diagnostic(self, sigma):
        """Raw-Voigt J2 equivalent stress (diagnostic)."""

        return _j2_diagnostic(sigma)

    @ti.func
    def elastic_trial(self, sigma_n, delta_eps):
        """Elastic predictor ``sigma_n + C : delta_eps``, available after a failed step."""

        sigma_trial, _j2_vm, _deviator = elastic_predictor(
            sigma_n, self.elastic_operator(), delta_eps
        )
        return sigma_trial

    @ti.func
    def update(
        self,
        sigma_n,
        delta_eps,
        peeq_n,
        dt,
        temperature,
        yield_scale,
        criterion_params,
        max_iter=-1,
        tol=-1.0,
    ):
        """Return one elastic trial or coupled plastic corrector result (``result_fields``).

        Negative ``max_iter``/``tol`` keep the defaults (per inner Newton when substepping).
        Knot splitting consumes the next pending ``ti.loop_config``: place your own
        ``ti.loop_config`` after any call into this block, right before your ``for``.
        """

        crit_row = self._criterion_params(criterion_params)

        if ti.static(self.use_substepping):
            return _plain_retry(
                self,
                (sigma_n, peeq_n, temperature, yield_scale),
                delta_eps,
                dt,
                crit_row,
                self.substep_policy.max_substeps,
                self.substep_policy.cut_factor,
                max_iter,
                tol,
            )
        if ti.static(self.use_knot_splitting):
            # Knot split without sensitivities; the knot diagnostics are dropped here.
            # see lesson L100
            (
                knot_stress,
                knot_peeq,
                knot_edot,
                knot_eqv_stress,
                knot_j2_vm,
                knot_dlam,
                knot_work,
                knot_iterations,
                knot_segments,
                knot_converged,
                _unused_tangent,
                _unused_skips,
                _unused_probes,
            ) = self._knot_split_result(
                sigma_n,
                delta_eps,
                peeq_n,
                dt,
                temperature,
                yield_scale,
                crit_row,
                max_iter,
                tol,
                False,
            )
            return (
                knot_stress,
                knot_peeq,
                knot_edot,
                knot_eqv_stress,
                knot_j2_vm,
                knot_dlam,
                knot_work,
                knot_iterations,
                knot_segments,
                knot_converged,
            )
        # see lesson L102
        (
            stress,
            peeq,
            edot,
            eqv_stress,
            j2_vm,
            dlam,
            plastic_work_increment,
            iterations,
            substeps,
            converged,
            _plastic,
            _A,
            _b,
            _c,
            _d,
        ) = self._update_result(
            sigma_n,
            delta_eps,
            peeq_n,
            dt,
            temperature,
            yield_scale,
            crit_row,
            max_iter,
            tol,
        )
        # No tangent factorization on the stress-only path; see lesson L100
        return (
            stress,
            peeq,
            edot,
            eqv_stress,
            j2_vm,
            dlam,
            plastic_work_increment,
            iterations,
            substeps,
            converged,
        )

    @ti.func
    def update_with_tangent(
        self,
        sigma_n,
        delta_eps,
        peeq_n,
        dt,
        temperature,
        yield_scale,
        criterion_params,
        max_iter=-1,
        tol=-1.0,
    ):
        """Return the state plus the exact converged discrete tangent ``Cep`` (``tangent_result_fields``).

        Controls and the ``ti.loop_config`` caveat as in ``update``.
        """

        crit_row = self._criterion_params(criterion_params)

        if ti.static(self.use_substepping):
            return _tangent_retry(
                self,
                (sigma_n, peeq_n, temperature, yield_scale),
                delta_eps,
                dt,
                crit_row,
                self.substep_policy.max_substeps,
                self.substep_policy.cut_factor,
                max_iter,
                tol,
            )
        if ti.static(self.use_knot_splitting):
            # Differentiates the committed split trajectory; knot diagnostics dropped.
            (
                knot_stress,
                knot_peeq,
                knot_edot,
                knot_eqv_stress,
                knot_j2_vm,
                knot_dlam,
                knot_work,
                knot_iterations,
                knot_segments,
                knot_converged,
                knot_tangent,
                _unused_skips,
                _unused_probes,
            ) = self._knot_split_result(
                sigma_n,
                delta_eps,
                peeq_n,
                dt,
                temperature,
                yield_scale,
                crit_row,
                max_iter,
                tol,
                True,
            )
            return (
                knot_stress,
                knot_peeq,
                knot_edot,
                knot_eqv_stress,
                knot_j2_vm,
                knot_dlam,
                knot_work,
                knot_iterations,
                knot_segments,
                knot_converged,
                knot_tangent,
            )

        # see lesson L102
        (
            stress,
            peeq,
            edot,
            eqv_stress,
            j2_vm,
            dlam,
            plastic_work_increment,
            iterations,
            substeps,
            converged,
            plastic,
            A,
            b,
            c,
            d,
        ) = self._update_result(
            sigma_n,
            delta_eps,
            peeq_n,
            dt,
            temperature,
            yield_scale,
            crit_row,
            max_iter,
            tol,
        )
        Cep = self.elastic_operator()
        if plastic:
            Cep *= 0.0
            if converged:
                A, b, c, d = self._converged_factors(
                    sigma_n,
                    delta_eps,
                    stress,
                    dlam,
                    peeq_n,
                    dt,
                    temperature,
                    yield_scale,
                    crit_row,
                )
                Cep, tangent_ok, _tangent_pivot = _algorithmic_tangent(
                    self.elastic_operator(), A, b, c, d
                )
                # see lesson L099
                if tangent_ok == 0:
                    zero = ti.cast(0.0, self.float_ti)
                    stress = sigma_n
                    peeq = peeq_n
                    edot = zero
                    eqv_stress = ti.cast(
                        self.criterion.value(sigma_n, peeq_n, crit_row),
                        self.float_ti,
                    )
                    j2_vm = _j2_diagnostic(sigma_n)
                    dlam = zero
                    plastic_work_increment = zero
                    converged = False
        return (
            stress,
            peeq,
            edot,
            eqv_stress,
            j2_vm,
            dlam,
            plastic_work_increment,
            iterations,
            substeps,
            converged,
            Cep,
        )

    @ti.func
    def update_with_tangent_and_knot_diagnostics(
        self,
        sigma_n,
        delta_eps,
        peeq_n,
        dt,
        temperature,
        yield_scale,
        criterion_params,
        max_iter=-1,
        tol=-1.0,
    ):
        """``update_with_tangent`` plus ``(knot_skips, knot_probes)``."""

        crit_row = self._criterion_params(criterion_params)

        if ti.static(self.use_knot_splitting):
            return self._knot_split_result(
                sigma_n,
                delta_eps,
                peeq_n,
                dt,
                temperature,
                yield_scale,
                crit_row,
                max_iter,
                tol,
                True,
            )
        (
            stress,
            peeq,
            edot,
            eqv_stress,
            j2_vm,
            dlam,
            plastic_work_increment,
            iterations,
            substeps,
            converged,
            Cep,
        ) = self.update_with_tangent(
            sigma_n,
            delta_eps,
            peeq_n,
            dt,
            temperature,
            yield_scale,
            crit_row,
            max_iter,
            tol,
        )
        return (
            stress,
            peeq,
            edot,
            eqv_stress,
            j2_vm,
            dlam,
            plastic_work_increment,
            iterations,
            substeps,
            converged,
            Cep,
            ti.cast(0, ti.i32),
            ti.cast(0, ti.i32),
        )

    @ti.func
    def factored_consistent_tangent(
        self,
        sigma,
        dlam,
        peeq_n,
        dt,
        temperature,
        yield_scale,
        criterion_params,
    ):
        """Consistent tangent ``(Cep, tangent_ok)`` from an already-converged plastic state.

        One factorization of the converged 7x7 system (no Newton), used by ``HillPlasticity``.
        A singular Jacobian gives zero with ``tangent_ok == 0``; so does a ``(peeq_n, dlam)`` pair
        that overruns the frozen knot ceiling (use ``update_with_tangent`` across knots).
        """

        crit_row = self._criterion_params(criterion_params)

        # A, b, c, d do not depend on sigma_trial (only the discarded R_sigma does), so pass sigma.
        active = ti.cast(peeq_n, self.float_ti)
        segment_ok = ti.cast(1, ti.i32)
        if ti.static(self.frozen_segment_criterion):
            active, has_ceiling = self.criterion.peeq_segment_ceiling(peeq_n)
            if has_ceiling == 1 and (peeq_n + dlam) > active:
                segment_ok = ti.cast(0, ti.i32)
        (
            _R_sigma,
            _R_f,
            A,
            b,
            c,
            d,
            _q_conv,
            _flow_conv,
        ) = _assemble_local_system(
            self.elastic_operator(),
            self.G,
            sigma,
            sigma,
            dlam,
            peeq_n,
            temperature,
            dt,
            yield_scale,
            self.criterion,
            self.hardening,
            crit_row,
            active,
            self.frozen_segment_criterion,
        )
        Cep, tangent_ok, _pivot = _algorithmic_tangent(self.elastic_operator(), A, b, c, d)
        if ti.static(self.frozen_segment_criterion):
            if segment_ok == 0:
                Cep *= 0.0
                tangent_ok = ti.cast(0, ti.i32)
        return Cep, ti.cast(tangent_ok, ti.i32)


register(
    LawSpec(
        name="AssociativeAnisotropicPlasticity",
        kind="brick",
        cls=AssociativeAnisotropicPlasticityBlock,
        required=("stress_model", "criterion", "context"),
        optional=(
            "ti_type",
            "max_iter",
            "rel_tol",
            "abs_tol",
            "line_search_steps",
            "derivative_mode",
            "substep_policy",
        ),
        contract=EVP_BEHAVIOUR_CONTRACT,
    )
)

__all__ = [
    "AssociativeAnisotropicPlasticityBlock",
    "build_raw_voigt_elastic_matrix",
    "knot_fraction_resolution",
    "knot_landing_probe_budget",
    "knot_landing_refinement",
    "knot_landing_tolerance",
    "raw_voigt_metric",
]
