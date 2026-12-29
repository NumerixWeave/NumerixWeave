"""``roller_history.csv``: one row per accepted step of a run with rollers.

Implicit and path-following runs write every accepted step. Explicit runs write every
``contact.history_every`` accepted steps, plus the first and the last step of the run.
Rows are flushed every ``FLUSH_EVERY`` rows, before each checkpoint and on close. A restart
appends to the file only when its header matches the run's rollers, without the rows after its
checkpoint (``_csv_resume.kept_csv_rows``).

Columns: ``step``, ``time``, ``lam`` (path following only), the actuator load ``P`` (the sum
over driven rollers of ``F_r . d_r / |d_r|``, positive in compression), then per roller its
axis point, the force of the roller on the specimen, its load, active nodes and largest
penetration, and finally the limit-point and turning-point tags of the path. A strategy may
add columns after these (``extra_fields``); path following under
``solver.arc_length.control.type: dissipation`` adds the constraint kind and measure and the
energy balance of each step (see ``_path_following.ENERGY_HISTORY_FIELDS``).

The run loop opens the file once, after the strategy's setup checks, and closes it on success
and on an exception. One row is held back until the next accepted step: a limit point is
detected one step late and belongs to the held row. ``close`` writes the held row.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

#: Largest penetration, as a fraction of the radius, above which a warning is logged.
PENETRATION_WARNING = 0.02


#: Default cadence of explicit runs: one row every this many accepted steps.
DEFAULT_EXPLICIT_EVERY = 10

#: Written rows between two flushes of the file (it is always flushed on close).
FLUSH_EVERY = 100


def roller_snapshot(rollers: Any) -> dict[str, Any]:
    """Read the roller state of an accepted step (reactions, loads, diagnostics, centres).

    One device-to-host read (``RollerContact.history_summary``). Raises when the reactions
    are stale (they belong to a rejected trial).
    """
    summary = rollers.history_summary()
    reactions = summary["reactions"]
    return {
        "reactions": reactions,
        "loads": rollers.loads(reactions),
        "P": rollers.actuator_load(reactions),
        "diagnostics": {
            "n_active": summary["n_active"],
            "max_penetration": summary["max_penetration"],
        },
        "centres": summary["centres"],
    }


def roller_history_fields(rollers: Any, extra_fields: tuple = ()) -> list[str]:
    """The columns of ``roller_history.csv`` for ``rollers``."""
    fields = ["step", "time", "lam", "P"]
    for name in rollers.names:
        fields += [f"{name}_{key}" for key in ("cx", "cy", "cz", "Fx", "Fy", "Fz")]
        fields += [f"{name}_load", f"{name}_n_active", f"{name}_max_penetration"]
    return [*fields, "limit_point", "turning", *extra_fields]


class RollerHistoryWriter:
    """Persistent CSV of roller forces and the load path."""

    def __init__(
        self,
        path: Path,
        rollers: Any,
        *,
        append: bool = False,
        extra_fields: tuple = (),
    ) -> None:
        """``append`` continues the file at ``path``, which has these columns
        (``roller_history_fields``); otherwise a new file is started."""
        self.path = Path(path)
        self.rollers = rollers
        self._radius = np.asarray(rollers.radii, dtype=np.float64)
        self._warned = np.zeros(len(rollers.names), dtype=bool)
        self.extra_fields = tuple(extra_fields)
        self.fieldnames = roller_history_fields(rollers, self.extra_fields)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a" if append else "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._handle, fieldnames=self.fieldnames)
        if not append:
            self._writer.writeheader()
        self._handle.flush()
        self._pending: dict[str, Any] | None = None
        self._unflushed = 0

    def snapshot(self) -> dict[str, Any]:
        """``roller_snapshot`` of this writer's rollers."""
        return roller_snapshot(self.rollers)

    def write(
        self,
        *,
        step: int,
        time: float,
        lam: float | None,
        snapshot: dict[str, Any],
        turning: Any = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        """Write the held row and hold this one; ``extra`` fills the extra columns."""
        row: dict[str, Any] = {
            "step": step,
            "time": time,
            "lam": "" if lam is None else lam,
            "P": snapshot["P"],
        }
        diag = snapshot["diagnostics"]
        for r, name in enumerate(self.rollers.names):
            c = snapshot["centres"][r]
            F = snapshot["reactions"][r]
            penetration = float(diag["max_penetration"][r])
            row.update(
                {
                    f"{name}_cx": c[0],
                    f"{name}_cy": c[1],
                    f"{name}_cz": c[2],
                    f"{name}_Fx": F[0],
                    f"{name}_Fy": F[1],
                    f"{name}_Fz": F[2],
                    f"{name}_load": snapshot["loads"][r],
                    f"{name}_n_active": int(diag["n_active"][r]),
                    f"{name}_max_penetration": penetration,
                }
            )
            if not self._warned[r] and penetration > PENETRATION_WARNING * self._radius[r]:
                self._warned[r] = True
                logger.warning(
                    "roller %r: penetration %.3e exceeds %.0f %% of its radius; raise the penalty",
                    name,
                    penetration,
                    100 * PENETRATION_WARNING,
                )
        row["limit_point"] = ""
        row["turning"] = turning if turning else ""
        for key in self.extra_fields:
            value = (extra or {}).get(key)
            row[key] = "" if value is None else value
        self._write_pending()
        self._pending = row

    def mark_limit_point(self) -> None:
        """Tag the held row (the previous accepted step) as a limit point."""
        if self._pending is not None:
            self._pending["limit_point"] = True

    def commit(self) -> None:
        """Put the rows of the accepted steps in the file now, before a checkpoint is published.

        Under path following the held row stays held: its limit-point tag comes one step later,
        and such a run cannot restart from a checkpoint.
        """
        if self._handle is None:
            return
        if self._pending is not None and self._pending["lam"] == "":
            self._write_pending()
        self._handle.flush()
        self._unflushed = 0

    def _write_pending(self) -> None:
        """Write the held row; flush the file every ``FLUSH_EVERY`` rows."""
        if self._pending is None or self._handle is None:
            return
        self._writer.writerow(self._pending)
        self._pending = None
        self._unflushed += 1
        if self._unflushed >= FLUSH_EVERY:
            self._handle.flush()
            self._unflushed = 0

    def close(self) -> None:
        """Write the held row, flush and close the file; a second call does nothing.

        The file is closed even when writing the held row fails; that error is raised.
        """
        handle = self._handle
        if handle is None:
            return
        try:
            self._write_pending()
            handle.flush()
        finally:
            self._handle = None
            self._pending = None
            handle.close()
