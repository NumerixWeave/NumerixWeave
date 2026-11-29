"""Step guards for models with an explicit concentration update (issue #977).

KKS ``compute_c`` is forward-Euler diffusion under every strategy, so ``implicit_fd``
does not lift its limit ``dt_c``. Config runs clamp ``dt`` at init; these guards catch a
hand-set ``dt`` and a NaN that would otherwise spread silently.
"""

from __future__ import annotations

from typing import Any

from tipf.Models.contracts import ExplicitConcentrationModel


def has_explicit_concentration(model: Any) -> bool:
    """Whether ``model`` implements :class:`ExplicitConcentrationModel`."""
    return isinstance(model, ExplicitConcentrationModel)


def check_concentration_dt(model: ExplicitConcentrationModel, dt: float, strategy: str) -> None:
    """Raise ``ValueError`` when ``dt`` exceeds the model's explicit c limit ``dt_c``."""
    dt_c = float(model.dt_c)
    if dt > dt_c:
        raise ValueError(
            f"{strategy}: the KKS concentration update is explicit; dt must be <= "
            f"dt_c = {dt_c:.6g} (got dt = {dt:.6g}, {dt / dt_c:.3g} x dt_c), see issue #977. "
            "implicit_fd treats only phi implicitly; reduce dt."
        )


def check_finite_state(model: ExplicitConcentrationModel, step_index: int, strategy: str) -> None:
    """Raise ``FloatingPointError`` naming the step and the first non-finite state field."""
    bad = model.nonfinite_state_fields()
    if bad:
        count = getattr(model, "partition_nonconverged_count", None)
        newton = f"; partition Newton unconverged calls so far: {count()}" if count else ""
        raise FloatingPointError(
            f"{strategy} step {step_index}: non-finite {bad[0]} after the concentration "
            f"update (non-finite fields, in step order: {', '.join(bad)}{newton}), "
            "see issue #977."
        )


__all__ = ["check_concentration_dt", "check_finite_state", "has_explicit_concentration"]
