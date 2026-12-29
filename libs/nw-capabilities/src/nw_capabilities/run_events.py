"""Ordered run-event storage and safe structured stdout parsing."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from pydantic import ValidationError

from .contracts import (
    Diagnostic,
    DiagnosticSource,
    LogStream,
    RunEvent,
    RunEventKind,
    RunLog,
    RunProgress,
    SemanticVersion,
    Severity,
)

RUN_EVENT_VERSION = SemanticVersion(major=1, minor=1, patch=0)
STRUCTURED_EVENT_PREFIX = "NW_RUN_EVENT "
#: Where an application writes the full error of a failed run. Its event names only the kind of
#: error, because an event can leave the machine and an error text can hold anything.
FAILURE_FILE = "failure.txt"


@dataclass(frozen=True)
class ArtifactAnnouncement:
    """Untrusted process output awaiting filesystem containment checks."""

    name: str
    path: str
    media_type: str = ""


@dataclass(frozen=True)
class ParsedProcessLine:
    kind: str
    payload: dict[str, Any]


def _plain_log(line: str, stream: LogStream) -> ParsedProcessLine:
    return ParsedProcessLine(
        kind=RunEventKind.LOG, payload={"log": RunLog(stream=stream, text=line)}
    )


def parse_process_line(line: str, stream: LogStream) -> ParsedProcessLine:
    """Parse one line without letting a child forge service-owned fields.

    Plain or malformed structured lines remain logs. ``started`` and terminal
    events are also logs: only the supervisor owns lifecycle truth, sequence,
    run id, version, and timestamp.
    """

    if not line.startswith(STRUCTURED_EVENT_PREFIX):
        return _plain_log(line, stream)
    encoded = line[len(STRUCTURED_EVENT_PREFIX) :].strip()
    try:
        raw = json.loads(encoded)
    except (json.JSONDecodeError, UnicodeError):
        return _plain_log(line, stream)
    if not isinstance(raw, dict):
        return _plain_log(line, stream)
    kind = raw.get("kind")
    if not isinstance(kind, str) or not kind.strip():
        return _plain_log(line, stream)
    if kind in {
        RunEventKind.STARTED,
        RunEventKind.COMPLETED,
        RunEventKind.FAILED,
        RunEventKind.CANCELLED,
    }:
        return _plain_log(line, stream)
    try:
        if kind == RunEventKind.PROGRESS:
            return ParsedProcessLine(
                kind=kind,
                payload={"progress": RunProgress.model_validate(raw.get("progress"))},
            )
        if kind == RunEventKind.DIAGNOSTIC:
            return ParsedProcessLine(
                kind=kind,
                payload={"diagnostic": Diagnostic.model_validate(raw.get("diagnostic"))},
            )
        if kind == RunEventKind.ARTIFACT:
            artifact = raw.get("artifact")
            if not isinstance(artifact, dict):
                return _plain_log(line, stream)
            name = artifact.get("name")
            path = artifact.get("path")
            media_type = artifact.get("media_type", "")
            if not isinstance(name, str) or not name.strip() or not isinstance(path, str):
                return _plain_log(line, stream)
            if not isinstance(media_type, str):
                return _plain_log(line, stream)
            return ParsedProcessLine(
                kind=kind,
                payload={"artifact": ArtifactAnnouncement(name, path, media_type)},
            )
        if kind == RunEventKind.LOG:
            log = raw.get("log")
            text = log.get("text") if isinstance(log, dict) else None
            if not isinstance(text, str):
                return _plain_log(line, stream)
            rank = log.get("rank")
            known = isinstance(rank, int) and not isinstance(rank, bool) and rank >= 0
            return ParsedProcessLine(
                kind=kind,
                payload={"log": RunLog(stream=stream, text=text, rank=rank if known else None)},
            )
    except ValidationError:
        return _plain_log(line, stream)
    details = raw.get("details", {})
    if not isinstance(details, dict):
        return _plain_log(line, stream)
    return ParsedProcessLine(kind=kind, payload={"details": details})


class OrderedRunEvents:
    """Bounded replayable history with one writer lock and no subscriber queue.

    A slow subscriber reads from immutable history and therefore cannot exert
    backpressure on subprocess pipe readers. The independent event limit
    reserves room for one overflow diagnostic and exactly one terminal event.
    """

    def __init__(
        self,
        run_id: str,
        *,
        version: SemanticVersion = RUN_EVENT_VERSION,
        max_events: int = 1024,
    ) -> None:
        if max_events < 4:
            raise ValueError("max_events must be at least four")
        self.run_id = run_id
        self.version = version
        self.max_events = max_events
        self._events: list[RunEvent] = []
        self._terminal: RunEvent | None = None
        self._overflowed = False
        self._condition = asyncio.Condition()

    @property
    def terminal(self) -> RunEvent | None:
        return self._terminal

    @property
    def overflowed(self) -> bool:
        return self._overflowed

    def snapshot(self) -> tuple[RunEvent, ...]:
        return tuple(self._events)

    async def append(self, kind: str, **payload: Any) -> RunEvent | None:
        async with self._condition:
            if self._terminal is not None:
                return None
            terminal = kind in {
                RunEventKind.COMPLETED,
                RunEventKind.FAILED,
                RunEventKind.CANCELLED,
            }
            if not terminal and len(self._events) >= self.max_events - 2:
                if self._overflowed:
                    return None
                self._overflowed = True
                kind = RunEventKind.DIAGNOSTIC
                payload = {
                    "diagnostic": Diagnostic(
                        code="run_event_limit_reached",
                        severity=Severity.ERROR,
                        message=f"run event history reached its {self.max_events}-event limit",
                        source=DiagnosticSource.SERVICE,
                    )
                }
            event = RunEvent(
                run_id=self.run_id,
                sequence=len(self._events),
                kind=kind,
                version=self.version,
                timestamp=datetime.now(timezone.utc),
                **payload,
            )
            self._events.append(event)
            if event.is_terminal:
                self._terminal = event
            self._condition.notify_all()
            return event

    async def wait_after(self, sequence: int) -> tuple[RunEvent, ...]:
        async with self._condition:
            await self._condition.wait_for(
                lambda: len(self._events) > sequence + 1 or self._terminal is not None
            )
            return tuple(event for event in self._events if event.sequence > sequence)

    async def subscribe(self, after: int = -1) -> AsyncIterator[RunEvent]:
        sequence = after
        while True:
            batch = await self.wait_after(sequence)
            if not batch and self._terminal is not None:
                return
            for event in batch:
                if event.sequence <= sequence:
                    continue
                sequence = event.sequence
                yield event
                if event.is_terminal:
                    return


__all__ = [
    "FAILURE_FILE",
    "RUN_EVENT_VERSION",
    "STRUCTURED_EVENT_PREFIX",
    "ArtifactAnnouncement",
    "OrderedRunEvents",
    "ParsedProcessLine",
    "parse_process_line",
]
