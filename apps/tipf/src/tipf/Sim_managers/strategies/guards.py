"""Step guards for models with an explicit concentration update (issue #977).

KKS ``compute_c`` is forward-Euler diffusion under every strategy, so ``implicit_fd``
does not lift its limit ``dt_c``. Config runs clamp ``dt`` at init; these guards catch a
hand-set ``dt``, and a NaN or an out-of-range concentration that would otherwise spread
silently.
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
    """Raise ``FloatingPointError`` naming the step and the first failed state check.

    The checks are the model's ``nonfinite_state_fields``: a state field holding inf or NaN,
    or (``c_range``) a finite concentration outside [0, 1].
    """
    bad = model.nonfinite_state_fields()
    if bad:
        count = getattr(model, "partition_nonconverged_count", None)
        raise nonfinite_state_error(bad, step_index, strategy, count() if count else None)


def _describe_state_check(name: str) -> str:
    return "c outside [0, 1]" if name == "c_range" else f"non-finite {name}"


def nonfinite_state_error(
    bad: tuple[str, ...], step_index: int, strategy: str, newton_unconverged: int | None
) -> FloatingPointError:
    """The error of :func:`check_finite_state` for the failed checks ``bad`` (step order).

    ``newton_unconverged`` is the partition Newton's unconverged call count so far, or
    ``None`` when the model has none; a distributed run passes the sum over the ranks.
    """
    newton = (
        f"; partition Newton unconverged calls so far: {newton_unconverged}"
        if newton_unconverged is not None
        else ""
    )
    problems = [_describe_state_check(name) for name in bad]
    return FloatingPointError(
        f"{strategy} step {step_index}: {problems[0]} after the concentration "
        f"update (failed state checks, in step order: {', '.join(problems)}{newton}), "
        "see issue #977. Reduce dt."
    )


__all__ = [
    "check_concentration_dt",
    "check_finite_state",
    "has_explicit_concentration",
    "nonfinite_state_error",
]
