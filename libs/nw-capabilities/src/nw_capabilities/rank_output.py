"""What one rank of a decomposed run writes, marked with its rank.

All ranks share the pipe of their launcher, so a plain line does not say who wrote it. When
:data:`RANK_OUTPUT_ENV` is set, log records and failures go out as ``NW_RUN_EVENT`` lines that
carry the rank and the level; :mod:`nw_capabilities.rank_launcher` sets it and reads them.
Without it a rank writes plain text, for a run started by hand.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import select
import sys
from collections.abc import Iterator

RANK_OUTPUT_ENV = "NW_RUN_RANK_OUTPUT"
_EVENT_PREFIX = "NW_RUN_EVENT "
_STDERR = 2
#: Longest write that cannot be mixed with the line of another process on the same pipe.
_ATOMIC_BYTES = getattr(select, "PIPE_BUF", 512)


def _event_lines(text: str, rank: int, level: str) -> Iterator[bytes]:
    """``text`` as one event line, or as several when it is too long for an atomic write."""
    event = {"kind": "log", "log": {"text": text, "rank": rank, "level": level}}
    line = f"{_EVENT_PREFIX}{json.dumps(event, separators=(',', ':'))}\n".encode()
    if len(line) <= _ATOMIC_BYTES or len(text) < 2:
        yield line
        return
    middle = len(text) // 2
    yield from _event_lines(text[:middle], rank, level)
    yield from _event_lines(text[middle:], rank, level)


def _write_events(text: str, rank: int, level: str) -> None:
    sys.stderr.flush()
    # A closed pipe means that nobody reads any more; that must not end the solver.
    with contextlib.suppress(OSError):
        for part in text.splitlines():
            for line in _event_lines(part, rank, level):
                os.write(_STDERR, line)


def rank_output_requested() -> bool:
    return bool(os.environ.get(RANK_OUTPUT_ENV))


class _RankLogHandler(logging.Handler):
    def __init__(self, rank: int) -> None:
        super().__init__()
        self._rank = rank

    def emit(self, record: logging.LogRecord) -> None:
        try:
            _write_events(self.format(record), self._rank, record.levelname)
        except Exception:
            self.handleError(record)


def rank_log_handler(rank: int) -> logging.Handler:
    """A handler for this rank's log records: marked with the rank, or plain on stderr."""
    return _RankLogHandler(rank) if rank_output_requested() else logging.StreamHandler()


def write_rank_failure(text: str, rank: int) -> None:
    """Write why this rank fails, before it ends the job."""
    if rank_output_requested():
        _write_events(text, rank, "ERROR")
    else:
        sys.stderr.write(text)
        sys.stderr.flush()


__all__ = [
    "RANK_OUTPUT_ENV",
    "rank_log_handler",
    "rank_output_requested",
    "write_rank_failure",
]
