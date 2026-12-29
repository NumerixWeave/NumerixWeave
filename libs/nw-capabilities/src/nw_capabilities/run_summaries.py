"""What the applications share when they summarize the results of a run.

A provider reads its own files. The parts here give every summary the same form: numbers that
JSON can carry, tables with named columns, and the answer of ``resource.run.summarize``.
"""

from __future__ import annotations

import math
import zipfile
import zlib
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

import yaml

from .contracts import (
    SUMMARIZE_RUN_OPERATION_ID,
    CoreCapability,
    Diagnostic,
    DiagnosticSource,
    OperationResult,
    OperationSafety,
    OperationSpec,
    ResourceColumn,
    ResourceFact,
    ResourceHandle,
    ResourceInspection,
    ResourceKind,
    ResourceTable,
    SchemaRef,
    Severity,
)

#: Steps that a summary reads at most, spread evenly with the last one included.
MAX_STEPS = 60

#: What reading a cut, overwritten or replaced result file raises.
UNREADABLE = (
    OSError,
    ValueError,
    KeyError,
    IndexError,
    TypeError,
    AttributeError,
    EOFError,
    MemoryError,
    zipfile.BadZipFile,
    zlib.error,
    yaml.YAMLError,
)

_Item = TypeVar("_Item")


class ResultsError(ValueError):
    """The folder holds no results that can be summarized."""


@contextmanager
def reading(file: Path) -> Iterator[None]:
    """Name the file when it cannot be read."""
    try:
        yield
    except ResultsError:
        raise
    except UNREADABLE as exception:
        raise ResultsError(f"{file.name} is damaged or incomplete ({exception})") from exception


@dataclass(frozen=True)
class RunSummary:
    facts: tuple[ResourceFact, ...]
    tables: tuple[ResourceTable, ...]
    diagnostics: tuple[Diagnostic, ...]
    output: dict[str, Any] = field(default_factory=dict)


def spread(items: Sequence[_Item], count: int = MAX_STEPS) -> list[_Item]:
    """At most ``count`` items, evenly spread, the first and the last among them."""
    if len(items) <= count:
        return list(items)
    last = len(items) - 1
    return [items[index] for index in sorted({round(i * last / (count - 1)) for i in range(count)})]


def number(value: Any, scale: float = 0.0) -> float | None:
    """``value`` as shown: nine digits, and zero when it is round-off beside ``scale``.

    ``None`` stands for a value that JSON cannot carry; say in a note that the results hold some.
    """
    value = float(value)
    if not math.isfinite(value):
        return None
    return 0.0 if abs(value) <= 1.0e-12 * scale else float(f"{value:.9g}")


def numbers(values: Iterable[Any]) -> list[float | None]:
    """The values as shown; the largest one decides what is round-off."""
    plain = [float(value) for value in values]
    scale = max((abs(value) for value in plain if math.isfinite(value)), default=0.0)
    return [number(value, scale) for value in plain]


def table(title: str, labels: Sequence[str], rows: Iterable[Sequence[Any]]) -> ResourceTable:
    rows = tuple(tuple(row) for row in rows)
    columns = tuple(ResourceColumn(key=label, label=label) for label in labels)
    return ResourceTable(title=title, columns=columns, rows=rows, total_rows=len(rows))


def note(app: str, code: str, severity: Severity, message: str) -> Diagnostic:
    return Diagnostic(
        code=f"{app}.results.{code}",
        severity=severity,
        message=message,
        source=DiagnosticSource.PROVIDER,
    )


def summary_operation(
    title: str, description: str, input_schema: SchemaRef, output_schema: SchemaRef
) -> OperationSpec:
    """The declaration of ``resource.run.summarize`` for one application."""
    return OperationSpec(
        id=SUMMARIZE_RUN_OPERATION_ID,
        title=title,
        description=description,
        safety=OperationSafety.READ_ONLY,
        input_schema=input_schema,
        output_schema=output_schema,
        requires_capability=CoreCapability.OPERATION_INVOKE,
        resource_kind=ResourceKind.DATASET,
        side_effects=False,
        timeout_seconds=300,
    )


def summary_result(app: str, run_folder: Path, summary: RunSummary) -> OperationResult:
    return OperationResult(
        operation_id=SUMMARIZE_RUN_OPERATION_ID,
        ok=True,
        output=summary.output,
        inspection=ResourceInspection(
            resource=ResourceHandle(
                handle=f"resource:{app}-run-{run_folder.name}",
                kind=ResourceKind.DATASET,
                label=run_folder.name,
            ),
            facts=summary.facts,
            tables=summary.tables,
            diagnostics=summary.diagnostics,
        ),
    )


__all__ = [
    "MAX_STEPS",
    "UNREADABLE",
    "ResultsError",
    "RunSummary",
    "note",
    "number",
    "numbers",
    "reading",
    "spread",
    "summary_operation",
    "summary_result",
    "table",
]
