"""Bounded transactional substepping for associative anisotropic plasticity.

Raw tensorial Voigt ``[xx, yy, zz, xy, xz, yz]``. Each retry restarts from the original state;
exhaustion returns it with ``converged=False``. The tangent is the exact derivative of the
composed ``n_used``-substep update with the partition frozen, so an FD check must stay at the
same ``n_used`` (index 8 of the result; see ``substep_retry_status``).
"""

import taichi as ti

from ..utils.exact_zero import exact_zero_like
from .dense7 import solve7_multi6

_MAX_SUBSTEPS_CAP = 1 << 20


def substep_retry_status(n_used, cut_factor) -> int:
    """Return the number of retry boundaries crossed, ``floor(log_cut_factor(n_used))``.

    0 means the first attempt converged. Pass the ``cut_factor`` the device ladder used; for a
    non-power ``max_substeps`` cap the depth is a lower bound. Near-misses are not observable.
    """

    count = int(n_used)
    factor = int(cut_factor)
    if factor < 2:
        factor = 2
    if count <= 1:
        return 0
    depth = 0
    while count > 1:
        count //= factor
        depth += 1
    return depth


@ti.func
def _next_subdivision(n_sub, max_substeps, cut_factor):
    """Grow the subdivision count without overflowing device integers."""

    result = max_substeps + 1
    if n_sub <= max_substeps // cut_factor:
        result = n_sub * cut_factor
    return result


@ti.func
def _composed_substep_sensitivity(
    block: ti.template(),
    stress,
    peeq,
    dlam,
    edot,
    dt,
    criterion_params,
    temperature,
    yield_scale,
    A,
    b,
    c,
    d,
    stress_sensitivity,
    peeq_sensitivity,
    inv_substeps,
):
    """Propagate total-increment sensitivities through one plastic substep.

    History columns come from the converged factors (``b - C n = dlam C n_p``,
    ``d + R drate thermal/dt = q_p - dR rate thermal``, ``c = G n``), so no criterion
    Hessian is re-evaluated.
    """

    normal = ti.Vector([c[0], c[1], c[2], 0.5 * c[3], 0.5 * c[4], 0.5 * c[5]])
    R, _rate, thermal, _dR, drate, _dthermal = block.hardening.eval_components(
        peeq, edot, temperature, yield_scale
    )
    history_stress_column = b - block.elastic_operator() @ normal
    history_yield_column = d + R * drate * thermal / dt

    zero = exact_zero_like(dlam)
    J = ti.Matrix([[zero for _column in range(7)] for _row in range(7)])
    rhs = ti.Matrix([[zero for _column in range(6)] for _row in range(7)])
    for i, j in ti.static(ti.ndrange(6, 6)):
        J[i, j] = A[i, j]
        rhs[i, j] = stress_sensitivity[i, j] + inv_substeps * block.elastic_operator()[i, j]
        rhs[i, j] -= history_stress_column[i] * peeq_sensitivity[j]
    for i in ti.static(range(6)):
        J[i, 6] = b[i]
        J[6, i] = c[i]
        rhs[6, i] = -history_yield_column * peeq_sensitivity[i]
    J[6, 6] = d

    derivatives, success, min_scaled_pivot = solve7_multi6(J, rhs)
    new_stress_sensitivity = stress_sensitivity
    new_peeq_sensitivity = peeq_sensitivity
    if success == 1:
        for i, j in ti.static(ti.ndrange(6, 6)):
            new_stress_sensitivity[i, j] = derivatives[i, j]
        for j in ti.static(range(6)):
            new_peeq_sensitivity[j] += derivatives[6, j]
    return (
        new_stress_sensitivity,
        new_peeq_sensitivity,
        success,
        min_scaled_pivot,
    )


@ti.func
def anisotropic_substepped(
    block: ti.template(),
    state,
    delta_eps,
    dt,
    params,
    max_substeps,
    cut_factor,
    max_iter_override=-1,
    tol_override=-1.0,
):
    """Bounded transactional anisotropic update without a tangent.

    ``state = (sigma_n, peeq_n, temperature, yield_scale)``; ``delta_eps`` and ``dt`` are split
    evenly. Negative ``max_iter_override``/``tol_override`` keep the block defaults.
    """

    sigma_n, peeq_n, temperature, yield_scale = state
    cf = ti.min(ti.max(cut_factor, 2), _MAX_SUBSTEPS_CAP)
    ms = ti.min(ti.max(max_substeps, 1), _MAX_SUBSTEPS_CAP)
    zero = ti.cast(0.0, block.float_ti)

    stress_out = sigma_n
    peeq_out = peeq_n
    edot_out = zero
    eqv_out = ti.cast(block.criterion.value(sigma_n, peeq_n, params), block.float_ti)
    j2_out = block.j2_diagnostic(sigma_n)
    dlam_out = zero
    work_out = zero
    iterations_out = ti.cast(0, ti.i32)
    n_used = ti.cast(1, ti.i32)
    converged_out = False

    n_sub = ti.cast(1, ti.i32)
    while (n_sub <= ms) and (not converged_out):
        stress_cur = sigma_n
        peeq_cur = peeq_n
        dlam_total = zero
        work_total = zero
        iterations_total = ti.cast(0, ti.i32)
        inv_n = 1.0 / ti.cast(n_sub, block.float_ti)
        sub_delta_eps = delta_eps * inv_n
        sub_dt = dt * inv_n
        final_eqv = eqv_out
        final_j2 = j2_out
        all_ok = True

        for _isub in range(n_sub):
            if all_ok:
                (
                    stress,
                    peeq,
                    _edot,
                    eqv_stress,
                    j2_vm,
                    dlam,
                    plastic_work,
                    iterations,
                    _one_substep,
                    converged,
                    _plastic,
                    _A,
                    _b,
                    _c,
                    _d,
                ) = block._update_result(
                    stress_cur,
                    sub_delta_eps,
                    peeq_cur,
                    sub_dt,
                    temperature,
                    yield_scale,
                    params,
                    max_iter_override,
                    tol_override,
                )
                if converged:
                    stress_cur = stress
                    peeq_cur = peeq
                    dlam_total += dlam
                    work_total += plastic_work
                    iterations_total += iterations
                    final_eqv = eqv_stress
                    final_j2 = j2_vm
                else:
                    all_ok = False

        n_used = n_sub
        if all_ok:
            stress_out = stress_cur
            peeq_out = peeq_cur
            dlam_out = dlam_total
            work_out = work_total
            iterations_out = iterations_total
            eqv_out = final_eqv
            j2_out = final_j2
            if dt > zero:
                edot_out = dlam_total / dt
            converged_out = True
        else:
            n_sub = _next_subdivision(n_sub, ms, cf)

    return (
        stress_out,
        peeq_out,
        edot_out,
        eqv_out,
        j2_out,
        dlam_out,
        work_out,
        iterations_out,
        n_used,
        converged_out,
    )


@ti.func
def anisotropic_substepped_with_tangent(
    block: ti.template(),
    state,
    delta_eps,
    dt,
    params,
    max_substeps,
    cut_factor,
    max_iter_override=-1,
    tol_override=-1.0,
):
    """Substepped update returning the exact frozen-partition composed tangent (index 10).

    ``block`` must also expose ``_converged_factors`` (final local ``A, b, c, d``).
    """

    sigma_n, peeq_n, temperature, yield_scale = state
    cf = ti.min(ti.max(cut_factor, 2), _MAX_SUBSTEPS_CAP)
    ms = ti.min(ti.max(max_substeps, 1), _MAX_SUBSTEPS_CAP)
    zero = ti.cast(0.0, block.float_ti)

    stress_out = sigma_n
    peeq_out = peeq_n
    edot_out = zero
    eqv_out = ti.cast(block.criterion.value(sigma_n, peeq_n, params), block.float_ti)
    j2_out = block.j2_diagnostic(sigma_n)
    dlam_out = zero
    work_out = zero
    iterations_out = ti.cast(0, ti.i32)
    n_used = ti.cast(1, ti.i32)
    converged_out = False
    tangent_out = block.elastic_operator()
    tangent_out *= 0.0

    n_sub = ti.cast(1, ti.i32)
    while (n_sub <= ms) and (not converged_out):
        stress_cur = sigma_n
        peeq_cur = peeq_n
        dlam_total = zero
        work_total = zero
        iterations_total = ti.cast(0, ti.i32)
        inv_n = 1.0 / ti.cast(n_sub, block.float_ti)
        sub_delta_eps = delta_eps * inv_n
        sub_dt = dt * inv_n
        final_eqv = eqv_out
        final_j2 = j2_out
        stress_sensitivity = block.elastic_operator()
        stress_sensitivity *= 0.0
        peeq_sensitivity = sigma_n
        peeq_sensitivity *= 0.0
        all_ok = True

        for _isub in range(n_sub):
            if all_ok:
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
                ) = block._update_result(
                    stress_cur,
                    sub_delta_eps,
                    peeq_cur,
                    sub_dt,
                    temperature,
                    yield_scale,
                    params,
                    max_iter_override,
                    tol_override,
                )
                if converged:
                    if plastic:
                        A, b, c, d = block._converged_factors(
                            stress_cur,
                            sub_delta_eps,
                            stress,
                            dlam,
                            peeq_cur,
                            sub_dt,
                            temperature,
                            yield_scale,
                            params,
                        )
                        (
                            stress_sensitivity,
                            peeq_sensitivity,
                            tangent_ok,
                            _pivot,
                        ) = _composed_substep_sensitivity(
                            block,
                            stress,
                            peeq,
                            dlam,
                            edot,
                            sub_dt,
                            params,
                            temperature,
                            yield_scale,
                            A,
                            b,
                            c,
                            d,
                            stress_sensitivity,
                            peeq_sensitivity,
                            inv_n,
                        )
                        if tangent_ok == 0:
                            all_ok = False
                    else:
                        stress_sensitivity += inv_n * block.elastic_operator()
                    if all_ok:
                        stress_cur = stress
                        peeq_cur = peeq
                        dlam_total += dlam
                        work_total += plastic_work
                        iterations_total += iterations
                        final_eqv = eqv_stress
                        final_j2 = j2_vm
                else:
                    all_ok = False

        n_used = n_sub
        if all_ok:
            stress_out = stress_cur
            peeq_out = peeq_cur
            dlam_out = dlam_total
            work_out = work_total
            iterations_out = iterations_total
            eqv_out = final_eqv
            j2_out = final_j2
            tangent_out = stress_sensitivity
            if dt > zero:
                edot_out = dlam_total / dt
            converged_out = True
        else:
            n_sub = _next_subdivision(n_sub, ms, cf)

    return (
        stress_out,
        peeq_out,
        edot_out,
        eqv_out,
        j2_out,
        dlam_out,
        work_out,
        iterations_out,
        n_used,
        converged_out,
        tangent_out,
    )
