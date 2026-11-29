"""Adaptive time-step control from a local error estimate.

``AdaptiveTimeController.compute_suggested_dt`` scales dt with a ``PIController``
(``dt_new/dt = (tol/err)^kI * (err_old/err)^kP``), then applies the safety,
growth/shrink and ``[dt_min, dt_max]`` limits. Error estimators:
``estimate_error_newmark``, ``estimate_error_richardson``.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class TimeStepResult:
    """Step acceptance, error estimate and suggested next/retry dt."""

    accepted: bool
    error_estimate: float
    suggested_dt: float
    info: dict = field(default_factory=dict)


class PIController:
    """PI step-size controller, ``dt_new/dt = (tol/err)^kI * (err_old/err)^kP``.

    Defaults ``kI = 0.7/order``, ``kP = 0.4/order`` with ``order = 2``.
    """

    def __init__(
        self,
        kI: float = 0.35,
        kP: float = 0.2,
        order: int = 2,
    ):
        self.kI = kI
        self.kP = kP
        self.order = order
        self.err_old = 1.0

    def compute_factor(self, err: float, tol: float) -> float:
        """Return the dt scaling factor and store ``err`` as the previous error."""
        if err <= 0:
            err = 1e-15

        factor = (tol / err) ** self.kI * (self.err_old / err) ** self.kP

        self.err_old = err

        return factor

    def reset(self):
        """Reset error history."""
        self.err_old = 1.0


class AdaptiveTimeController:
    """Adaptive dt controller; a step is accepted when ``error <= tolerance``.

    Only the error-based PI rule is implemented; ``strategy`` is stored but
    not dispatched on.
    """

    def __init__(
        self,
        dt_min: float,
        dt_max: float,
        dt_initial: float,
        strategy: str = "error_based",
        safety_factor: float = 0.9,
        growth_factor: float = 2.0,
        shrink_factor: float = 0.5,
    ):
        """Validate and store the dt bounds and limiting factors.

        Raises:
            ValueError: unless ``0 < dt_min <= dt_initial <= dt_max``,
                ``0 < safety_factor < 1``, ``growth_factor >= 1`` and
                ``0 < shrink_factor <= 1``.
        """
        if dt_min <= 0:
            raise ValueError(f"dt_min must be positive, got {dt_min}")
        if dt_max <= 0:
            raise ValueError(f"dt_max must be positive, got {dt_max}")
        if dt_min > dt_max:
            raise ValueError(f"dt_min ({dt_min}) must be <= dt_max ({dt_max})")

        if dt_initial < dt_min or dt_initial > dt_max:
            raise ValueError(f"dt_initial ({dt_initial}) must be in [{dt_min}, {dt_max}]")

        if safety_factor <= 0 or safety_factor >= 1:
            raise ValueError(f"safety_factor must be in (0, 1), got {safety_factor}")

        if growth_factor < 1:
            raise ValueError(f"growth_factor must be >= 1, got {growth_factor}")

        if shrink_factor <= 0 or shrink_factor > 1:
            raise ValueError(f"shrink_factor must be in (0, 1], got {shrink_factor}")

        self.dt_min = dt_min
        self.dt_max = dt_max
        self.current_dt = dt_initial
        self.strategy = strategy
        self.safety_factor = safety_factor
        self.growth_factor = growth_factor
        self.shrink_factor = shrink_factor

        self.pi_controller = PIController()

        self.step_count = 0
        self.accepted_count = 0
        self.rejected_count = 0

    def compute_suggested_dt(
        self,
        error: float,
        tolerance: float,
        current_dt: float,
        iteration_count: int | None = None,
        damage_increment: float | None = None,
    ) -> TimeStepResult:
        """Return acceptance and the PI-scaled, limited next dt.

        ``iteration_count`` is recorded in ``info`` only; ``damage_increment``
        is unused.
        """
        if tolerance <= 0:
            tolerance = 1e-10

        error_ratio = error / tolerance

        accepted = error_ratio <= 1.0

        pi_factor = self.pi_controller.compute_factor(error, tolerance)

        factor = pi_factor * self.safety_factor

        if factor > self.growth_factor:
            factor = self.growth_factor
        elif factor < self.shrink_factor:
            factor = self.shrink_factor

        new_dt = current_dt * factor

        new_dt = max(self.dt_min, min(self.dt_max, new_dt))

        info = {
            "error_ratio": error_ratio,
            "raw_factor": pi_factor,
            "clamped_factor": factor,
        }

        if iteration_count is not None:
            info["iteration_count"] = iteration_count

        return TimeStepResult(
            accepted=accepted,
            error_estimate=error,
            suggested_dt=new_dt,
            info=info,
        )

    def accept_step(self) -> float:
        """Count an accepted step and return the current dt."""
        self.step_count += 1
        self.accepted_count += 1
        return self.current_dt

    def reject_step(self) -> float:
        """Count a rejected step and return dt reduced by ``shrink_factor`` (floored at ``dt_min``)."""
        self.rejected_count += 1

        new_dt = self.current_dt * self.shrink_factor

        self.current_dt = max(self.dt_min, new_dt)

        return self.current_dt

    def set_dt(self, dt: float) -> None:
        """Set the current dt, clamped to ``[dt_min, dt_max]``."""
        self.current_dt = max(self.dt_min, min(self.dt_max, dt))

    def reset_statistics(self) -> None:
        """Reset step counting statistics."""
        self.step_count = 0
        self.accepted_count = 0
        self.rejected_count = 0
        self.pi_controller.reset()

    @property
    def acceptance_rate(self) -> float:
        """Return the step acceptance rate."""
        total = self.accepted_count + self.rejected_count
        if total == 0:
            return 1.0
        return self.accepted_count / total


def estimate_error_newmark(
    a_n: np.ndarray,
    a_np1: np.ndarray,
    dt: float,
    gamma_low: float = 0.5,
    gamma_high: float = 0.6,
) -> float:
    """Embedded Newmark error estimate from two gamma values (no extra step).

    Returns ``||dt * (gamma_high - gamma_low) * (a_np1 - a_n)||_2``, the velocity
    difference between the two gamma updates.
    """
    delta_gamma = gamma_high - gamma_low
    delta_a = a_np1 - a_n

    error_vector = dt * delta_gamma * delta_a

    return float(np.linalg.norm(error_vector))


def estimate_error_richardson(
    u_full: np.ndarray,
    u_half: np.ndarray,
    order: int = 2,
) -> float:
    """Richardson error estimate ``||u_half - u_full|| / (2^order - 1)``.

    ``u_full``: one step of dt; ``u_half``: two steps of dt/2.
    """
    diff = u_half - u_full
    scaling = 1.0 / (2**order - 1)

    return float(scaling * np.linalg.norm(diff))
