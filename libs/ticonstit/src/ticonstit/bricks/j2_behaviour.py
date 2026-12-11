"""Registry-backed small-strain J2 radial-return behaviour (``J2RadialReturn``).

:class:`J2RadialReturnBehaviour` holds configuration only; host integration goes
through the caller's ``context.integrate`` adapter, so it allocates no fields.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import taichi as ti

from ticonstit.registry import LawSpec, register

from .behaviour_contracts import EVP_BEHAVIOUR_CONTRACT, BehaviourCompatibility
from .j2_small_strain import (
    elastic_predictor,
    j2_consistent_tangent,
    j2_newton_return,
)
from .substepping import apply_substepped, j2_substep_fn

_SOLVER_DEFAULTS: dict[str, int | float] = {
    "max_iter": 50,
    "tol": 1.0e-4,
    "armijo_max_iter": 10,
    "armijo_alpha": 0.1,
    "max_substeps": 8,
    "cut_factor": 2,
}


@ti.data_oriented
class J2RadialReturnBehaviour:
    """J2 behaviour composing the predictor, return-map, tangent and substepping bricks.

    A failed ``update_with_tangent`` returns a zero tangent with
    ``converged=False``; the caller discards the state and may retry with
    ``update_substepped``, which has no tangent (substep history is not kept).
    """

    contract = EVP_BEHAVIOUR_CONTRACT
    compatibility = BehaviourCompatibility(criteria=frozenset({"j2"}))

    def __init__(
        self,
        stress_model: object | None = None,
        *,
        criterion: object | None = None,
        context: object | None = None,
        ti_type=ti.f64,
        **options: Any,
    ) -> None:
        if stress_model is None:
            raise ValueError("J2RadialReturn requires a stress_model carrier.")

        unknown = sorted(set(options).difference(_SOLVER_DEFAULTS))
        if unknown:
            raise TypeError(f"Unknown J2RadialReturn option(s): {unknown}")

        values = {**_SOLVER_DEFAULTS, **options}
        self._validate_options(values)

        self.stress_model = stress_model
        self.criterion = criterion
        self.context = context
        self.float_ti = ti_type
        self.max_iter = int(values["max_iter"])
        self.tol = float(values["tol"])
        self.armijo_max_iter = int(values["armijo_max_iter"])
        self.armijo_alpha = float(values["armijo_alpha"])
        self.max_substeps = int(values["max_substeps"])
        self.cut_factor = int(values["cut_factor"])
        # Precision floor of the return's stop relative to the trial von Mises stress: the
        # residual cannot fall below a few f32 epsilons of it (~5e-7), so an absolute ``tol``
        # alone is unreachable in f32. In f64 ``tol`` (1e-4 Pa) stays the stop.
        self.rel_floor = 1e-5 if ti_type == ti.f32 else 0.0

    @staticmethod
    def _validate_options(values: Mapping[str, int | float]) -> None:
        integer_names = ("max_iter", "armijo_max_iter", "max_substeps", "cut_factor")
        for name in integer_names:
            value = values[name]
            if isinstance(value, bool) or int(value) != value:
                raise ValueError(f"{name} must be an integer, got {value!r}.")
        if int(values["max_iter"]) < 0 or int(values["armijo_max_iter"]) < 0:
            raise ValueError("Newton and Armijo iteration caps must be non-negative.")
        tol = values["tol"]
        tol_value = float(tol)
        # see lesson L087 (bool/NaN tol must be rejected)
        if isinstance(tol, bool) or not math.isfinite(tol_value) or tol_value <= 0.0:
            raise ValueError("tol must be a finite positive number.")
        alpha = float(values["armijo_alpha"])
        if not 0.0 < alpha <= 1.0:
            raise ValueError("armijo_alpha must lie in (0, 1].")
        if int(values["max_substeps"]) < 1:
            raise ValueError("max_substeps must be at least one.")
        if int(values["cut_factor"]) < 2:
            raise ValueError("cut_factor must be at least two.")

    def integrate(self, state, delta_eps, dt, **kwargs):
        """Call ``context.integrate(self, state, delta_eps, dt, **kwargs)``; returns ``(sigma, state[, tangent])``."""

        driver = getattr(self.context, "integrate", None)
        if not callable(driver):
            raise RuntimeError(
                "J2RadialReturn host integration requires context.integrate("
                "behaviour, state, delta_eps, dt, **kwargs)."
            )
        result = driver(self, state, delta_eps, dt, **kwargs)
        if not isinstance(result, tuple) or len(result) not in (2, 3):
            raise TypeError(
                "context.integrate must return (sigma, state) or (sigma, state, tangent)."
            )
        return result

    @ti.func
    def update(self, sigma_n, delta_eps, peeq_n, Dt, T, yield_scale, C, mu):
        """Direct predictor/return update; returns ``(dl, sigma, peeq, ok)``."""

        sigma_tr, sigma_eq_tr, s_tr = elastic_predictor(sigma_n, C, delta_eps)
        return j2_newton_return(
            sigma_tr,
            sigma_eq_tr,
            s_tr,
            C,
            mu,
            peeq_n,
            Dt,
            T,
            yield_scale,
            self.stress_model,
            self.max_iter,
            self.tol,
            self.armijo_max_iter,
            self.armijo_alpha,
            self.rel_floor,
        )

    @ti.func
    def update_with_tangent(self, sigma_n, delta_eps, peeq_n, Dt, T, yield_scale, C, mu):
        """Direct update plus its same-state tangent and convergence flag."""

        sigma_tr, sigma_eq_tr, s_tr = elastic_predictor(sigma_n, C, delta_eps)
        delta_lambda, sigma, peeq, converged = j2_newton_return(
            sigma_tr,
            sigma_eq_tr,
            s_tr,
            C,
            mu,
            peeq_n,
            Dt,
            T,
            yield_scale,
            self.stress_model,
            self.max_iter,
            self.tol,
            self.armijo_max_iter,
            self.armijo_alpha,
            self.rel_floor,
        )
        tangent = ti.Matrix.zero(self.float_ti, 6, 6)
        if converged:
            tangent = j2_consistent_tangent(
                s_tr,
                sigma_eq_tr,
                C,
                mu,
                delta_lambda,
                peeq_n,
                Dt,
                T,
                yield_scale,
                self.stress_model,
            )
        return delta_lambda, sigma, peeq, tangent, converged

    @ti.func
    def update_substepped(self, sigma_n, delta_eps, peeq_n, Dt, T, yield_scale, C, mu):
        """Explicit retry path; returns ``(sigma, peeq, n_used, ok)``."""

        return apply_substepped(
            ti.static(j2_substep_fn(self.rel_floor)),
            sigma_n,
            peeq_n,
            delta_eps,
            C,
            mu,
            Dt,
            T,
            yield_scale,
            self.stress_model,
            self.max_iter,
            self.tol,
            self.armijo_max_iter,
            self.armijo_alpha,
            self.max_substeps,
            self.cut_factor,
        )


register(
    LawSpec(
        name="J2RadialReturn",
        kind="brick",
        cls=J2RadialReturnBehaviour,
        required=("stress_model", "criterion", "context"),
        optional=tuple(_SOLVER_DEFAULTS),
        contract=EVP_BEHAVIOUR_CONTRACT,
    )
)

__all__ = ["J2RadialReturnBehaviour"]
