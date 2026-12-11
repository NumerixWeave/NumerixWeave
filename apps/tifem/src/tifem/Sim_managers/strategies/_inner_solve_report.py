"""Run-level reporting of Newton solves: inner solves that hit their cap, and failure text.

tisolvers ``NewtonKrylov.solve`` counts the Newton iterations whose inner Krylov solve stopped
at ``krylov_maxiter`` (``krylov_cap_hits``). Such a step is still taken as an inexact Newton
direction, but it did not meet the forcing-term target ``eta * ||F||``, so the local
convergence rate is no longer guaranteed; when it happens on most iterations, the cap (or the
preconditioner) is usually the reason Newton stalls. The counts otherwise show only in the
per-iteration diagnostics CSV, so the strategies log them here.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

logger = logging.getLogger(__name__)

#: Newton solves with capped inner solves that get their own warning; later ones are counted.
INNER_CAP_WARNINGS = 3

#: The config key that sets ``NewtonKrylov.krylov_maxiter`` (see ``solver_factory``).
INNER_CAP_CONFIG_KEY = "solver.mechanical.nk_krylov_maxiter"


class InnerSolveCapLog:
    """Count Newton iterations whose inner solve hit its cap; warn on the first few solves."""

    def __init__(self, max_warnings: int = INNER_CAP_WARNINGS) -> None:
        self.max_warnings = int(max_warnings)
        self.capped_solves = 0
        self.capped_iterations = 0
        self.newton_iterations = 0
        self.method = "krylov"
        self.maxiter: int | None = None
        self._reported = False

    def record(self, result: Mapping[str, Any], *, where: str) -> None:
        """Add one ``NewtonKrylov.solve`` result; results without the counter are ignored."""
        hits = result.get("krylov_cap_hits")
        if hits is None:
            return
        iters = int(result.get("iters", 0) or 0)
        self.newton_iterations += iters
        hits = int(hits)
        if hits <= 0:
            return
        self.method = str(result.get("krylov_method", self.method))
        maxiter = result.get("krylov_maxiter")
        self.maxiter = None if maxiter is None else int(maxiter)
        self.capped_solves += 1
        self.capped_iterations += hits
        if self.capped_solves > self.max_warnings:
            return
        logger.warning(
            "%s: the inner %s solve of Newton-Krylov stopped at its iteration cap (%s = %s) in "
            "%d of %d Newton iterations, short of the forcing-term target eta*||F||; Newton "
            "went on with the inexact direction, so its convergence rate is not guaranteed.%s",
            where,
            self.method,
            INNER_CAP_CONFIG_KEY,
            self.maxiter,
            hits,
            iters,
            (
                " Further capped inner solves are counted and reported at the end of the run."
                if self.capped_solves == self.max_warnings
                else ""
            ),
        )

    def report_total(self, *, aborted: bool) -> None:
        """Log the run total once (normal end or abort); nothing when no inner solve was capped."""
        if self._reported or self.capped_iterations == 0:
            return
        self._reported = True
        logger.warning(
            "Run %s: the inner %s solve of Newton-Krylov stopped at its iteration cap (%s = %s) "
            "in %d of %d Newton iterations (%d Newton solves).",
            "aborted" if aborted else "finished",
            self.method,
            INNER_CAP_CONFIG_KEY,
            self.maxiter,
            self.capped_iterations,
            self.newton_iterations,
            self.capped_solves,
        )


def record_inner_cap_hits(owner: Any, result: Any, *, where: str) -> None:
    """Record ``result`` (a ``NewtonKrylov.solve`` dict) in ``owner``'s ``InnerSolveCapLog``."""
    if not isinstance(result, Mapping) or result.get("krylov_cap_hits") is None:
        return
    log = owner.__dict__.get("_inner_cap_log")
    if log is None:
        log = InnerSolveCapLog()
        owner._inner_cap_log = log
    log.record(result, where=where)


def newton_summary(
    *,
    status: Any,
    reason: Any,
    iterations: Any,
    residual_norm: Any,
    tol: Any,
    residual_floor: Any = None,
) -> dict[str, Any]:
    """The Newton outcome a step carries in ``StepResult.metadata['newton']``.

    ``residual_floor`` is added for a ``'converged_at_floor'`` solve.
    """
    summary = {
        "status": None if status is None else str(status),
        "reason": None if reason is None else str(reason),
        "iterations": iterations,
        "residual_norm": residual_norm,
        "tol": tol,
    }
    if residual_floor is not None:
        summary["residual_floor"] = residual_floor
    return summary


def describe_newton(summary: Mapping[str, Any] | None) -> str:
    """One-line text of a Newton outcome, e.g. for a cut-back warning; ``''`` when unknown.

    Example: ``Newton status 'failed' (line search failed to reduce ||F||) after 12
    iterations, ||R|| = 3.200000e-04, tol = 1.000000e-06``.
    """
    if not summary or summary.get("status") is None:
        return ""
    text = f"Newton status '{summary['status']}'"
    if summary.get("reason"):
        text += f" ({summary['reason']})"
    iterations = summary.get("iterations")
    if iterations is not None:
        text += f" after {int(iterations)} iterations"
    parts = []
    for label, key in (("||R||", "residual_norm"), ("tol", "tol")):
        value = summary.get(key)
        if value is not None:
            try:
                parts.append(f"{label} = {float(value):.6e}")
            except (TypeError, ValueError):
                continue
    if parts:
        text += ", " + ", ".join(parts)
    return text
