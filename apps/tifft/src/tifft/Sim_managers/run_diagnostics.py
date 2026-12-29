"""Per-run ``debug`` outputs: solver CSVs, printed solver diagnostics and the NaN/Inf scan.

``UnifiedSimManager.run`` drives one :class:`RunDiagnostics` per run:

* ``solver_iteration_csv`` gets one row per mechanical solve: one per outer mechanics/phase-field
  stagger pass on damage runs (fed by the strategy's ``stagger_progress_fn`` hook), one per step
  otherwise. Each row carries the outer Newton count, the total Krylov count and the final
  residuals of that solve.
* ``step_diagnostics_csv`` gets one row per accepted step (time, convergence, iteration counts,
  stagger outcome).
* ``print_solver_diagnostics`` prints the same records to stdout.
* ``check_nan_inf`` counts non-finite entries of the strain, stress and damage fields on the
  device at the end of every step (one host read per step) and raises ``FloatingPointError`` or
  warns, per ``nan_inf_raise``.

Relative CSV paths resolve against the working directory, like ``output.directory``. A restarted run
keeps the rows of the steps before its checkpoint and writes the later ones again.
"""

from __future__ import annotations

import csv
import warnings
from pathlib import Path
from typing import Any

from tifft.Sim_managers.wiring.nonfinite_check import NonFiniteCounter, count_nonfinite_host

_MECH_KEYS = (
    "converged",
    "mechanical_mode",
    "newton_iterations",
    "krylov_iterations",
    "final_true_residual",
    "relative_true_residual",
    "residual_threshold",
)

ITERATION_COLUMNS = (
    "step",
    "stagger_iter",
    *(f"mech_{k}" for k in _MECH_KEYS),
    "phase_iterations",
    "phase_stop_reason",
    "phi_delta",
    "phi_relative_l2",
    "strain_relative_l2",
    "outer_stagger_converged",
)

STEP_COLUMNS = (
    "step",
    "time",
    *(f"mech_{k}" for k in _MECH_KEYS),
    "stagger_iterations",
    "stagger_converged",
    "max_stagger_exhausted",
    "phase_iterations",
    "phi_delta",
)

_NONFINITE_FIELDS = ("strain", "stress", "damage")


def _mech_columns(mech: Any) -> dict[str, Any]:
    mech = mech if isinstance(mech, dict) else {}
    return {f"mech_{k}": mech.get(k) for k in _MECH_KEYS}


def _rows_before(path: Path, columns: tuple[str, ...], first_step: int) -> list[dict[str, str]]:
    """The complete rows of ``path`` of the steps before ``first_step``."""
    if first_step == 0 or not path.exists():
        return []
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != columns:
            raise ValueError(
                f"{path} has other columns than this run writes, so a restart cannot continue it. "
                "Move it away or set another path."
            )
        # A run that was stopped may have left a part of its last row.
        rows = [row for row in reader if None not in row.values()]
    return [row for row in rows if int(row["step"]) < first_step]


class _CsvSink:
    def __init__(self, path: Path, columns: tuple[str, ...], kept: list[dict[str, str]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = path.open("w", newline="")
        self._writer = csv.DictWriter(self._handle, fieldnames=list(columns))
        self._writer.writeheader()
        self._writer.writerows(kept)
        self._handle.flush()

    def write(self, row: dict[str, Any]) -> None:
        self._writer.writerow(row)
        # Flushed per row so a run that dies mid-way keeps the rows it reached.
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()


class RunDiagnostics:
    """Debug outputs for one ``UnifiedSimManager.run`` call, which starts at ``first_step``.

    The constructor reads the CSV files of an earlier run and refuses what cannot be continued;
    :meth:`open` is the first to change them.
    """

    def __init__(
        self,
        *,
        print_solver_diagnostics: bool,
        check_nan_inf: bool,
        nan_inf_raise: bool,
        solver_iteration_csv: Path | None,
        step_diagnostics_csv: Path | None,
        sim_data: Any | None,
        stagger_rows: bool,
        first_step: int = 0,
    ) -> None:
        self._print = bool(print_solver_diagnostics)
        self._nan_raise = bool(nan_inf_raise)
        self._stagger_rows = bool(stagger_rows)
        self._files = [
            None if path is None else (Path(path), columns)
            for path, columns in (
                (solver_iteration_csv, ITERATION_COLUMNS),
                (step_diagnostics_csv, STEP_COLUMNS),
            )
        ]
        self._kept = [
            [] if file is None else _rows_before(*file, first_step) for file in self._files
        ]
        self._iter_sink: _CsvSink | None = None
        self._step_sink: _CsvSink | None = None
        self._counter: NonFiniteCounter | None = None
        self._check_host = False
        if check_nan_inf:
            if sim_data is not None:
                self._counter = NonFiniteCounter(
                    [(name, getattr(sim_data, name, None)) for name in _NONFINITE_FIELDS]
                )
            else:
                self._check_host = True

    def open(self) -> None:
        """Start the CSV files with the rows they keep. Call it before the first record."""
        self._iter_sink, self._step_sink = (
            None if file is None else _CsvSink(*file, rows)
            for file, rows in zip(self._files, self._kept, strict=True)
        )

    @property
    def wants_stagger_records(self) -> bool:
        """True when stagger-pass records should be routed here."""
        return self._stagger_rows and (self._files[0] is not None or self._print)

    def on_stagger(self, step_idx: int, record: dict[str, Any]) -> None:
        """Strategy ``stagger_progress_fn`` hook: one row per outer stagger pass."""
        row = {
            "step": step_idx,
            "stagger_iter": record.get("stagger_iter"),
            **_mech_columns(record.get("mech")),
            "phase_iterations": record.get("phase_iterations"),
            "phase_stop_reason": record.get("phase_stop_reason"),
            "phi_delta": record.get("phi_delta"),
            "phi_relative_l2": record.get("phi_relative_l2"),
            "strain_relative_l2": record.get("strain_relative_l2"),
            "outer_stagger_converged": record.get("outer_stagger_converged"),
        }
        self._emit_iteration(row)

    def _emit_iteration(self, row: dict[str, Any]) -> None:
        if self._iter_sink is not None:
            self._iter_sink.write(row)
        if self._print:
            print(
                f"[tifft] step {row['step']} pass {row['stagger_iter']}: "
                f"mech converged={row['mech_converged']} "
                f"newton={row['mech_newton_iterations']} krylov={row['mech_krylov_iterations']} "
                f"residual={row['mech_final_true_residual']} "
                f"phase iters={row['phase_iterations']} phi_delta={row['phi_delta']}",
                flush=True,
            )

    def on_step(self, result: Any) -> None:
        """Record one accepted step and run the NaN/Inf scan."""
        diagnostics = result.diagnostics if isinstance(result.diagnostics, dict) else {}
        mech = diagnostics.get("mech", {})
        pff = diagnostics.get("pff")
        pff = pff if isinstance(pff, dict) else {}
        if not self._stagger_rows:
            self._emit_iteration(
                {
                    "step": result.step,
                    "stagger_iter": 0,
                    **_mech_columns(mech),
                    **{k: None for k in ITERATION_COLUMNS if k.startswith(("phase", "phi"))},
                    "strain_relative_l2": None,
                    "outer_stagger_converged": None,
                }
            )
        step_row = {
            "step": result.step,
            "time": result.time,
            **_mech_columns(mech),
            "stagger_iterations": pff.get("stagger_iterations"),
            "stagger_converged": pff.get("stagger_converged"),
            "max_stagger_exhausted": pff.get("max_stagger_exhausted"),
            "phase_iterations": pff.get("iterations"),
            "phi_delta": pff.get("phi_delta"),
        }
        if self._step_sink is not None:
            self._step_sink.write(step_row)
        if self._print and self._stagger_rows:
            print(
                f"[tifft] step {result.step} t={result.time:.6g}: "
                f"stagger passes={step_row['stagger_iterations']} "
                f"converged={step_row['stagger_converged']}",
                flush=True,
            )
        self._check_nonfinite(result)

    def _check_nonfinite(self, result: Any) -> None:
        if self._counter is not None:
            counts = self._counter.count()
        elif self._check_host:
            counts = count_nonfinite_host(result.fields if isinstance(result.fields, dict) else {})
        else:
            return
        bad = {name: n for name, n in counts.items() if n}
        if not bad:
            return
        message = (
            f"debug.check_nan_inf: non-finite values after step {result.step} "
            f"(t={result.time:.6g}): {bad}"
        )
        if self._nan_raise:
            raise FloatingPointError(message)
        warnings.warn(message, RuntimeWarning, stacklevel=2)

    def close(self) -> None:
        """Close the CSV files."""
        for sink in (self._iter_sink, self._step_sink):
            if sink is not None:
                sink.close()


__all__ = ["ITERATION_COLUMNS", "STEP_COLUMNS", "RunDiagnostics"]
