"""Host-side helpers for step-by-step path following.

Entry points: :class:`StepTransaction`, the hook an application passes to
:meth:`~tisolvers.nonlinear.arc_length.ArcLengthSolver.step` to guard state the
solver does not own, and :class:`PathRecorder`, which finds limit and turning
points in a sequence of accepted step records. Neither touches device fields.
"""

from collections.abc import Mapping
from typing import Any, Protocol

__all__ = ["PathRecorder", "StepTransaction"]


class StepTransaction(Protocol):
    """Application state that must follow the outcome of an arc-length step.

    The solver restores its own unknown and load factor; this hook covers what
    a trial evaluation changes outside them (prescribed values that depend on
    the load factor, history variables, cached output).

    Per call of ``step()``: ``begin`` once, before the first attempt. An optional
    ``begin_attempt(ds)`` receives the current positive length before each
    predictor, including retries after rollback. ``check``
    after each converged attempt that the step controller did not refuse; a
    non-empty string refuses the attempt and is the reason. ``rollback`` once
    per failed or refused attempt, the last one included, and once when an
    exception leaves the step; the unknown and the load factor are back at
    their start values when it runs. ``commit`` once, when a step is accepted.
    A step refused before its first attempt calls none of them.

    The exception may come from ``begin`` or ``commit`` themselves. The step is
    then not accepted and ``rollback`` runs, so ``rollback`` must be able to
    undo a ``begin`` or a ``commit`` that did not finish.
    """

    def begin(self) -> None: ...

    def check(self, record: Mapping[str, Any]) -> str | None: ...

    def commit(self, record: Mapping[str, Any]) -> None: ...

    def rollback(self, record: Mapping[str, Any]) -> None: ...


class PathRecorder:
    """Limit and turning points of a path, from accepted step records in order.

    Keeps no records and writes no files; callers store what they need.

    Attributes:
        lam_history: load factor of every accepted step.
        limit_points: ``(step, lam)`` of each state at which the tangent
            predictor's load increment changed sign. Only steps taken with the
            tangent predictor carry that sign, so a secant path reports none.
        turning_points: ``{"step", "lam", "kind"}`` with kind ``"load"`` (the
            load increment reversed) or ``"displacement"`` (the increment of
            the monitor value reversed).
    """

    def __init__(self) -> None:
        self.lam_history: list[float] = []
        self.limit_points: list[tuple[int, float]] = []
        self.turning_points: list[dict[str, Any]] = []
        self._prev_step = -1
        self._prev_tangent_sign = 0.0
        self._prev_dlam = 0.0
        self._prev_mon_inc = 0.0
        self._mon_prev: float | None = None

    def add(self, record: dict[str, Any]) -> dict[str, Any]:
        """Tag an accepted step record and return it.

        Sets ``record["turning"]`` (a list of kinds or ``None``) and
        ``record["limit_point"]``, which is always ``False`` here: the
        predictor of a step runs at the previous state, so a sign reversal
        marks the previous step. That step is appended to
        :attr:`limit_points`; a caller that keeps rows marks its own.
        """
        n_before = len(self.lam_history)
        step = int(record.get("step", n_before))
        lam = record["lam"]

        sign = record.get("tangent_sign", 0.0)
        record["limit_point"] = False
        if sign != 0.0 and self._prev_tangent_sign != 0.0 and sign != self._prev_tangent_sign:
            self.limit_points.append((self._prev_step, self.lam_history[-1]))
        if sign != 0.0:
            self._prev_tangent_sign = sign

        kinds = []
        if n_before > 0 and self._prev_dlam * record["dlam"] < 0.0:
            kinds.append("load")
        if "monitor" in record:
            mon = record["monitor"]
            if self._mon_prev is not None:
                inc = mon - self._mon_prev
                if n_before > 1 and self._prev_mon_inc * inc < 0.0:
                    kinds.append("displacement")
                self._prev_mon_inc = inc
            self._mon_prev = mon
        record["turning"] = kinds or None
        for kind in kinds:
            self.turning_points.append({"step": step, "lam": lam, "kind": kind})

        self._prev_dlam = record["dlam"]
        self._prev_step = step
        self.lam_history.append(lam)
        return record
