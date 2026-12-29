"""Staggered fallback of a coupled block solve: its settings and its report (experimental).

:class:`BlockFallback` is the one place where the settings are defined and checked. This
module needs no Taichi, but importing it imports the package ``tisolvers``, which does: a schema
that must load without Taichi imports it late.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

__all__ = ["FALLBACK_KINDS", "FALLBACK_TRIGGERS", "BlockFallback", "BlockFallbackReport"]

#: Values of :attr:`BlockFallback.kind`.
FALLBACK_KINDS = ("none", "staggered")
#: Outcomes of a coupled solve that start the fallback. ``"stalled"`` (the iterates go round in a
#: circle or make no progress) occurs only with one.
FALLBACK_TRIGGERS = ("line_search", "stalled", "max_iters", "nonfinite", "linear_solve")


@dataclass(frozen=True)
class BlockFallback:
    """What :class:`~tisolvers.nonlinear.BoundedBlockNewton` does when the coupled solve fails.

    ``kind="staggered"`` starts again from the state before the failed solve and solves for one
    field at a time, with all other fields held where they are. One pass visits every field
    once. The coupled solve then goes on from the state the passes reached. A state is accepted
    only by the measure and the tolerances of the coupled solve.

    Args:
        kind: ``"none"`` returns the failure; ``"staggered"`` runs the passes.
        max_passes: largest number of passes.
        tol: the passes have settled when one whole pass changes no value of a field by more
            than ``tol`` times the largest value of that field.
        order: every field once, in the order of a pass. ``None`` takes the order of the layout.
        resume: the coupled solve is tried before the passes have settled, once the scaled
            residual of all fields is at most ``resume`` times its largest value over the passes.
            In ``[0, 1)``; 0 waits for ``tol``.

    A coupled solve that fails again divides ``tol`` and ``resume`` by ten for the passes that
    follow.

    Raises:
        ValueError: a setting is out of its range.
    """

    kind: str = "none"
    max_passes: int = 500
    tol: float = 1e-6
    order: tuple[str, ...] | None = None
    resume: float = 1e-2

    def __post_init__(self):
        if self.kind not in FALLBACK_KINDS:
            raise ValueError(f"fallback kind must be one of {FALLBACK_KINDS}, got {self.kind!r}")
        passes = self.max_passes
        if isinstance(passes, bool) or not isinstance(passes, int) or passes < 1:
            raise ValueError(f"fallback max_passes must be an integer >= 1, got {passes!r}")
        if not (math.isfinite(self.tol) and self.tol > 0.0):
            raise ValueError(f"fallback tol must be positive and finite, got {self.tol!r}")
        if not 0.0 <= self.resume < 1.0:
            raise ValueError(f"fallback resume must be in [0, 1), got {self.resume!r}")
        if self.order is not None:
            if isinstance(self.order, str) or not isinstance(self.order, Sequence):
                raise ValueError(f"fallback order must be a list of fields, got {self.order!r}")
            order = tuple(self.order)
            if not order or len(set(order)) != len(order):
                raise ValueError(f"fallback order must name each field once, got {order}")
            object.__setattr__(self, "order", order)

    @property
    def active(self) -> bool:
        """Whether a failed coupled solve is followed by passes."""
        return self.kind != "none"

    def check_fields(self, names: Sequence[str]) -> None:
        """Refuse an ``order`` that does not name each of ``names`` once.

        Raises:
            ValueError: a field is missing or unknown.
        """
        if self.order is not None and sorted(self.order) != sorted(names):
            raise ValueError(
                f"fallback order must name each of the fields {tuple(names)} once, got {self.order}"
            )


@dataclass
class BlockFallbackReport:
    """What the fallback of one solve did.

    Attributes:
        trigger: status of the coupled solve that failed, one of :data:`FALLBACK_TRIGGERS`.
        reason: ``"converged"``; ``"max_passes"``; ``"no_progress"`` (the passes repeat a state);
            or ``"field_failed"`` (the solve of one field failed).
        passes: passes started.
        iterations: Newton iterations of the single-field solves, by field.
        linear_solves: linear solves of the passes and of the coupled solves after them.
        factorisations: the same number with a direct solver, else zero.
        resumes: coupled solves tried after the first one failed.
        failed_field, field_status: the field that ended the fallback and the status of its solve.
        seconds: wall time of the fallback.
    """

    trigger: str
    reason: str = ""
    passes: int = 0
    iterations: dict[str, int] = field(default_factory=dict)
    linear_solves: int = 0
    factorisations: int = 0
    resumes: int = 0
    failed_field: str | None = None
    field_status: str | None = None
    seconds: float = 0.0

    def as_dict(self) -> dict:
        """Plain values, for the metadata of a run."""
        return {**self.__dict__, "iterations": dict(self.iterations)}

    def describe(self) -> str:
        """One line for a log or an error message."""
        text = f"{self.trigger} of the coupled solve, then {self.passes} staggered passes: "
        if self.reason == "field_failed":
            return text + f"the solve of field {self.failed_field!r} failed ({self.field_status})"
        return text + self.reason
