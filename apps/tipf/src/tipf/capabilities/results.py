"""Summarize the results that one TiPF run wrote: phase fractions, species and their drift.

The reader takes the run folder as the runner leaves it: ``config.yaml``, the output directory
that it names with one ``.npz`` per written step, and ``run_status.json``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from nw_capabilities.contracts import Diagnostic, ResourceFact, ResourceTable, Severity
from nw_capabilities.run_summaries import (
    MAX_STEPS,
    ResultsError,
    RunSummary,
    note,
    number,
    numbers,
    reading,
    spread,
    table,
)
from nw_capabilities.strict_yaml import load_yaml

#: Written by the runner in the run folder once the time loop has ended.
STATUS_FILE = "run_status.json"
#: A phase field this far outside 0 to 1 is reported.
_BOUND_TOLERANCE = 0.01
#: A run whose phase fields change by less than this at every point has not moved.
_STILL = 1.0e-3
#: A point with a phase field between these values counts as interface.
_INTERFACE = (0.05, 0.95)
_STEP_FILE = re.compile(r"_t(\d+)\.npz$")


def _step_files(output: Path) -> list[tuple[int, Path]]:
    found = []
    for file in output.glob("*.npz"):
        match = _STEP_FILE.search(file.name)
        if match:
            found.append((int(match.group(1)), file))
    return sorted(found)


def _components(field: np.ndarray, dims: int) -> np.ndarray:
    """The field with one row per point and one column per phase or species."""
    if field.ndim <= dims:
        return field.reshape(-1, 1)
    return field.reshape(-1, int(np.prod(field.shape[dims:])))


class _Series:
    """Mean, lowest and highest value of every component of one field, step by step."""

    def __init__(self, names: list[str]) -> None:
        self.names = names
        self.rows: list[tuple[int, list[float]]] = []

    def add(self, step: int, values: np.ndarray) -> None:
        self.rows.append(
            (
                step,
                [
                    float(part)
                    for column in values.T
                    for part in (column.mean(), column.min(), column.max())
                ],
            )
        )

    def table(self, title: str) -> ResourceTable:
        labels = [f"{side} {name}" for name in self.names for side in ("mean", "lowest", "highest")]
        return table(title, ("step", *labels), ((step, *numbers(row)) for step, row in self.rows))


def _phase_notes(phases: _Series) -> list[Diagnostic]:
    low = min(min(row[1::3]) for _, row in phases.rows)
    high = max(max(row[2::3]) for _, row in phases.rows)
    if low >= -_BOUND_TOLERANCE and high <= 1.0 + _BOUND_TOLERANCE:
        return []
    text = (
        f"A phase field reached {number(low if low < -_BOUND_TOLERANCE else high):g}. It should "
        "stay between 0 and 1. The time step or the interface resolution may be too coarse."
    )
    return [note("tipf", "phase_out_of_range", Severity.WARNING, text)]


def summarize_run(run_folder: Path) -> RunSummary:
    """Read the results below ``run_folder``. Raises :class:`ResultsError` when there are none."""
    config_file = run_folder / "config.yaml"
    if not config_file.is_file():
        raise ResultsError("the folder has no config.yaml, so it is not a run folder")
    config = load_yaml(config_file.read_text(encoding="utf-8"))
    name = str(config.get("name", ""))
    directory = str((config.get("output") or {}).get("directory", "results"))
    output = (run_folder / directory / name).resolve()
    if not output.is_relative_to(run_folder.resolve()):
        raise ResultsError("the output directory of this run lies outside its folder")
    files = _step_files(output)
    if not files:
        raise ResultsError("the run has written no output step")
    dims = int((config.get("grid") or {}).get("dims", 3))
    used = spread(files, MAX_STEPS)

    phases: _Series | None = None
    species: _Series | None = None
    others: dict[str, _Series] = {}
    interface = []
    shape: tuple[int, ...] = ()
    first: np.ndarray | None = None
    change = 0.0
    for step, file in used:
        with reading(file), np.load(file, allow_pickle=False) as archive:
            for key in archive.files:
                field = np.asarray(archive[key])
                if field.dtype.kind != "f" or field.ndim < dims or field.size == 0:
                    continue
                values = _components(field, dims)
                count = values.shape[1]
                if key == "phis":
                    shape = field.shape[:dims]
                    first = field if first is None else first
                    change = float(np.abs(field - first).max()) if first.shape == field.shape else 0
                    # The fields hold phases 1 and up; phase 0 is what is left.
                    values = np.column_stack([1.0 - values.sum(axis=1), values])
                    names = [f"phase {index}" for index in range(count + 1)]
                    phases = phases or _Series(names)
                    phases.add(step, values)
                    mixed = (values > _INTERFACE[0]) & (values < _INTERFACE[1])
                    interface.append((step, number(mixed.any(axis=1).mean())))
                elif key == "c":
                    species = species or _Series([f"species {i + 1}" for i in range(count)])
                    species.add(step, values)
                else:
                    names = [key] if count == 1 else [f"{key} {i + 1}" for i in range(count)]
                    others.setdefault(key, _Series(names)).add(step, values)

    status_file = run_folder / STATUS_FILE
    try:
        completed = json.loads(status_file.read_text("utf-8")).get("completed") is True
    except (OSError, ValueError, AttributeError):
        completed = False
    notes = []
    if not completed:
        text = "The run did not finish, or is still going. These are the steps written so far."
        notes.append(note("tipf", "unfinished", Severity.WARNING, text))
    every = [item for item in (phases, species, *others.values()) if item is not None]
    finite = all(np.isfinite(row).all() for item in every for _, row in item.rows)
    if not finite:
        text = "The results hold NaN or infinite values. The solve failed, whatever else is shown."
        notes.append(note("tipf", "not_finite", Severity.WARNING, text))
    elif phases is not None:
        notes.extend(_phase_notes(phases))
        if len(used) > 1 and change < _STILL:
            text = (
                f"The phase fields hardly changed: by at most {change:.2g} at any point between "
                f"step {used[0][0]} and step {used[-1][0]}."
            )
            notes.append(note("tipf", "nothing_moved", Severity.INFO, text))
    planned = (config.get("time") or {}).get("n_steps")
    if completed and isinstance(planned, int) and files[-1][0] < planned - 1:
        text = (
            f"The run went to step {planned - 1}, and the last written step is {files[-1][0]}. "
            "output.frequency decides which steps are written."
        )
        notes.append(note("tipf", "end_not_written", Severity.INFO, text))
    if len(used) < len(files):
        text = f"{len(used)} of {len(files)} written steps were read, evenly spread."
        notes.append(note("tipf", "steps_skipped", Severity.INFO, text))

    tables = []
    if phases is not None:
        tables.append(
            phases.table("Phase fields at every step (the mean is the fraction of the domain)")
        )
        tables.append(
            table(
                "Share of the points in an interface",
                ("step", "share with a phase field of 0.05 to 0.95"),
                interface,
            )
        )
    if species is not None:
        tables.append(species.table("Concentration at every step"))
        first, last = species.rows[0][1][0::3], species.rows[-1][1][0::3]
        tables.append(
            table(
                f"Change of the mean concentration from step {used[0][0]} to {used[-1][0]}",
                ("species", "change", "relative"),
                (
                    (label, number(b - a), number((b - a) / a) if a else "")
                    for label, a, b in zip(species.names, first, last, strict=True)
                ),
            )
        )
    tables.extend(series.table(f"{key} at every step") for key, series in others.items())
    facts = (
        ResourceFact(label="Case", value=name),
        ResourceFact(label="Model", value=str((config.get("physics") or {}).get("model", ""))),
        ResourceFact(label="Points", value=" × ".join(str(size) for size in shape)),
        ResourceFact(label="Steps written", value=len(files)),
        ResourceFact(label="Last written step", value=files[-1][0]),
        ResourceFact(label="Steps planned", value=planned if isinstance(planned, int) else ""),
        ResourceFact(label="Finished", value=completed),
        ResourceFact(label="Units", value="those of the case; the results carry none"),
    )
    return RunSummary(
        facts=facts,
        tables=tuple(tables),
        diagnostics=tuple(notes),
        output={"steps": [step for step, _ in used], "finished": completed},
    )


__all__ = ["STATUS_FILE", "ResultsError", "RunSummary", "summarize_run"]
