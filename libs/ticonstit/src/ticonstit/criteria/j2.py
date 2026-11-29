"""Analytical J2 (von Mises) criterion :class:`J2Criterion` in raw tensorial Voigt coordinates.

Stress ``[xx, yy, zz, xy, xz, yz]`` with tensorial shear; the normal is the tensor
gradient and the Hessian differentiates it with respect to raw stress coordinates.
"""

import taichi as ti

from ..utils.exact_zero import exact_zero_like
from .base import CRITERION_DEVICE_CONTRACT, validate_parameter_mapping

_DEVIATOR_NORM2_FLOOR = 1.0e-20


@ti.func
def _j2_state(sigma):
    """Return ``(q_physical, deviator, q_safe, active)``.

    ``q_physical = sqrt(3/2 s:s)`` is exact (0 at a hydrostatic state); the
    floored ``q_safe`` is used only in derivative denominators. Equal normal
    stresses give an exact zero deviator diagonal, so ``active`` is false at
    every hydrostatic state on every backend.
    """

    deviator = sigma
    hydrostatic_stress = (sigma[0] + sigma[1] + sigma[2]) / 3.0
    # s_i - mean(s) leaves a rounding residual at many hydrostatic states (the
    # rounded mean, /3 rewritten as *(1/3), CUDA FMA contraction); any nonzero
    # residual flips ``active`` and the floored q_safe gives a ~1e10 Hessian.
    # see lesson L442 and issue #909
    equal_normals = (sigma[0] == sigma[1]) & (sigma[1] == sigma[2])
    for i in ti.static(range(3)):
        deviator[i] = ti.select(
            equal_normals, exact_zero_like(sigma[i]), sigma[i] - hydrostatic_stress
        )

    deviator_norm2 = deviator.dot(deviator)
    for i in ti.static(range(3, 6)):
        deviator_norm2 += deviator[i] * deviator[i]
    active = deviator_norm2 > 0.0
    q_physical = ti.sqrt(1.5 * deviator_norm2)
    q_safe = ti.sqrt(1.5 * ti.max(deviator_norm2, _DEVIATOR_NORM2_FLOOR))
    return q_physical, deviator, q_safe, active


class J2Criterion:
    """Pressure-insensitive, associative von Mises criterion."""

    name = "j2"
    pressure_insensitive = True
    homogeneous_degree = 1
    associative = True
    evolving = False
    asymmetric = False
    sigma_ref = 1.0
    device_contract = CRITERION_DEVICE_CONTRACT

    def validate_params(self, params: dict) -> None:
        """Require the parameter-free J2 mapping to be empty."""

        validate_parameter_mapping(params)

    def make_param_type(self, ti_type):
        """Use a scalar placeholder carrier for the parameter-free criterion."""

        return ti_type

    @ti.func
    def value(self, sigma, peeq, params):
        """Return exact ``sqrt(3/2 s:s)`` (0 at a hydrostatic apex)."""

        q_physical, _deviator, _q_safe, _active = _j2_state(sigma)
        return q_physical

    @ti.func
    def value_grad(self, sigma, peeq, params):
        """Return exact equivalent stress, tensor normal, and ``q_p = 0``."""

        q_physical, deviator, q_safe, active = _j2_state(sigma)
        normal = exact_zero_like(sigma)
        if active:
            normal = 1.5 * deviator / q_safe
        q_p = exact_zero_like(q_physical)
        return q_physical, normal, q_p

    @ti.func
    def value_grad_hess(self, sigma, peeq, params):
        """Return exact ``q``, analytical tensor normal, and raw Hessian."""

        q_physical, deviator, q_safe, active = _j2_state(sigma)
        normal = exact_zero_like(sigma)
        hessian = sigma.outer_product(sigma)
        hessian *= 0.0

        if active:
            normal = 1.5 * deviator / q_safe
            q_cubed = q_safe * q_safe * q_safe
            for i in ti.static(range(6)):
                for j in ti.static(range(6)):
                    projector = exact_zero_like(q_safe)
                    if ti.static(i == j):
                        projector += 1.0
                    if ti.static(i < 3 and j < 3):
                        projector -= 1.0 / 3.0

                    metric_deviator_j = deviator[j]
                    if ti.static(j >= 3):
                        metric_deviator_j *= 2.0
                    hessian[i, j] = (
                        1.5 * projector / q_safe - 2.25 * deviator[i] * metric_deviator_j / q_cubed
                    )

        q_p = exact_zero_like(q_physical)
        n_p = exact_zero_like(sigma)
        return q_physical, normal, hessian, q_p, n_p


__all__ = ["J2Criterion"]
