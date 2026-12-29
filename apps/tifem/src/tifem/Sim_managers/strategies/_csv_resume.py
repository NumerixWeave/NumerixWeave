"""Continue the CSV files of the run a checkpoint was taken from (``kept_csv_rows``)."""

from __future__ import annotations

import csv
import logging
import os
import shutil
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

logger = logging.getLogger(__name__)


@contextmanager
def kept_csv_rows(
    files: Iterable[tuple[Path, Sequence[str], str, float]],
) -> Iterator[frozenset[Path]]:
    """Drop the rows a resumed run writes again from the ``files`` it appends to.

    Each file is ``(path, fieldnames, column, last)``: its rows whose ``column`` is above ``last``
    go, and so does an incomplete row, as a killed run leaves it at the end. Yields the paths to
    append to; not among them is a file with nothing to continue: missing, empty or with other
    columns. All new contents are written beside the originals first, and these are replaced only
    when the ``with`` block ends without an error, so a file that cannot be read (``ValueError``)
    or a later failure of the restart leaves every one as it was.
    """
    staged: dict[Path, Path] = {}
    try:
        for path, fieldnames, column, last in files:
            _stage(path, list(fieldnames), column, last, staged)
        yield frozenset(staged)
        for path, partial in staged.items():
            os.replace(partial, path)
    finally:
        for partial in staged.values():
            partial.unlink(missing_ok=True)


def _stage(
    path: Path, fields: list[str], column: str, last: float, staged: dict[Path, Path]
) -> None:
    """Write the kept rows of ``path`` to a new file beside it, entered in ``staged``."""
    if not path.exists() or path.stat().st_size == 0:
        return
    index = fields.index(column)
    with path.open(newline="", encoding="utf-8") as source:
        reader = csv.reader(source)
        if next(reader, None) != fields:
            logger.warning("%s has other columns than this run writes; starting a new file", path)
            return
        with NamedTemporaryFile(
            "w",
            newline="",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}-",
            suffix=".partial",
            delete=False,
        ) as target:
            staged[path] = Path(target.name)
            writer = csv.writer(target)
            writer.writerow(fields)
            for row in reader:
                if len(row) != len(fields):
                    continue
                try:
                    keep = float(row[index]) <= last
                except ValueError as exc:
                    raise ValueError(
                        f"{path}, line {reader.line_num}: {column} is {row[index]!r}, not a "
                        "number; repair or move the file to restart"
                    ) from exc
                if keep:
                    writer.writerow(row)
    shutil.copymode(path, staged[path])
