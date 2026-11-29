"""Central-difference derivatives of criterion device methods (dtype-generic).

Stress is raw tensorial Voigt ``[xx, yy, zz, xy, xz, yz]``: a coordinate gradient
becomes a tensor gradient via ``G^-1 = diag(1, 1, 1, 1/2, 1/2, 1/2)``. Hessians
differentiate the tensor gradient in raw coordinates and are not symmetrized.
"""

import taichi as ti

from ..utils.exact_zero import exact_zero_like


@ti.func
def stress_scale(sigma, q, sigma_ref):
    """Return ``max(||sigma||_inf, |q|, sigma_ref)`` on the device."""

    # Seed from q so Taichi fixes the local scalar to the criterion's dtype.
    scale = ti.abs(q)
    scale = ti.max(scale, sigma_ref)
    for i in ti.static(range(6)):
        scale = ti.max(scale, ti.abs(sigma[i]))
    return scale


@ti.func
def coordinate_gradient_from_value(
    criterion: ti.template(),
    sigma,
    peeq,
    params,
    rel_step,
    abs_step,
):
    """Differentiate ``criterion.value`` in raw stress coordinates."""

    q0 = criterion.value(sigma, peeq, params)
    gradient = exact_zero_like(sigma)
    scale = stress_scale(sigma, q0, criterion.sigma_ref)

    for j in ti.static(range(6)):
        h = rel_step * ti.max(scale, ti.abs(sigma[j])) + abs_step
        perturbation = exact_zero_like(sigma)
        perturbation[j] = h
        q_plus = criterion.value(sigma + perturbation, peeq, params)
        q_minus = criterion.value(sigma - perturbation, peeq, params)
        gradient[j] = (q_plus - q_minus) / (h + h)

    return q0, gradient


@ti.func
def tensor_gradient_from_value(
    criterion: ti.template(),
    sigma,
    peeq,
    params,
    rel_step,
    abs_step,
):
    """Return criterion value and tensor gradient in frozen Voigt order."""

    q0, coordinate_gradient = coordinate_gradient_from_value(
        criterion, sigma, peeq, params, rel_step, abs_step
    )
    tensor_gradient = coordinate_gradient
    for i in ti.static(range(3, 6)):
        tensor_gradient[i] /= 2
    return q0, tensor_gradient


@ti.func
def hessian_from_gradient(
    criterion: ti.template(),
    sigma,
    peeq,
    params,
    rel_step,
    abs_step,
):
    """Differentiate the tensor gradient with respect to raw stress."""

    q, tensor_gradient, q_p = criterion.value_grad(sigma, peeq, params)
    sigma_outer = sigma.outer_product(sigma)
    hessian = exact_zero_like(sigma_outer)
    scale = stress_scale(sigma, q, criterion.sigma_ref)

    for j in ti.static(range(6)):
        h = rel_step * ti.max(scale, ti.abs(sigma[j])) + abs_step
        perturbation = exact_zero_like(sigma)
        perturbation[j] = h
        _, gradient_plus, _ = criterion.value_grad(sigma + perturbation, peeq, params)
        _, gradient_minus, _ = criterion.value_grad(sigma - perturbation, peeq, params)
        column = (gradient_plus - gradient_minus) / (h + h)
        for i in ti.static(range(6)):
            hessian[i, j] = column[i]

    return q, tensor_gradient, hessian, q_p


@ti.func
def peeq_derivatives(
    criterion: ti.template(),
    sigma,
    peeq,
    params,
    stress_rel_step,
    stress_abs_step,
    peeq_rel_step,
    peeq_abs_step,
):
    """Return explicit ``(q_p, n_p)`` at fixed stress by central difference."""

    h = peeq_rel_step * ti.abs(peeq) + peeq_abs_step
    q_plus, gradient_plus = tensor_gradient_from_value(
        criterion,
        sigma,
        peeq + h,
        params,
        stress_rel_step,
        stress_abs_step,
    )
    q_minus, gradient_minus = tensor_gradient_from_value(
        criterion,
        sigma,
        peeq - h,
        params,
        stress_rel_step,
        stress_abs_step,
    )
    q_p = (q_plus - q_minus) / (h + h)
    n_p = (gradient_plus - gradient_minus) / (h + h)
    return q_p, n_p


__all__ = [
    "coordinate_gradient_from_value",
    "hessian_from_gradient",
    "peeq_derivatives",
    "stress_scale",
    "tensor_gradient_from_value",
]
