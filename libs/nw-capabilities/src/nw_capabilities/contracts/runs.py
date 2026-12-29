"""Structured runs: ``RunSpec`` in, ordered run events out (D-010).

A provider describes *what to run* as data — argv, cwd, environment entries,
staging, limits. It never returns a shell command string, and there is no
``shell``/``command`` field to put one in: :class:`RunSpec` rejects those keys
by name even though contract models otherwise accept unknown fields for
minor-version tolerance. The service owns spawning, streaming, cancelling, and
reaping; a client owns none of it.

Run events are an ordered stream with a monotonic ``sequence`` and exactly one
terminal event. ``kind`` is a *string*, not a closed enum: a newer service may
emit an event an older client has never heard of, and the right behaviour is to
carry it through and keep going. :func:`validate_run_event_order` states the
ordering contract a transport (SSE today) must preserve.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from itertools import pairwise
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .diagnostics import Diagnostic
from .errors import ErrorEnvelope
from .operations import ResourceHandle
from .versioning import SemanticVersion

#: Characters that turn an executable into a shell line. Rejected in ``argv[0]``.
SHELL_METACHARACTERS = frozenset("|&;<>$`\n\r\t")

#: Keys that would smuggle a shell string past the structured contract.
FORBIDDEN_RUNSPEC_KEYS = frozenset({"cmd", "command", "entrypoint", "script", "shell"})

_ENV_NAME_START = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_")
_ENV_NAME_REST = _ENV_NAME_START | frozenset("0123456789")


class RunEventKind:
    """Known event kinds. A producer may add more in a compatible minor."""

    STARTED = "started"
    PROGRESS = "progress"
    LOG = "log"
    ARTIFACT = "artifact"
    DIAGNOSTIC = "diagnostic"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


#: Exactly one of these ends a run.
TERMINAL_RUN_EVENT_KINDS = frozenset(
    {RunEventKind.COMPLETED, RunEventKind.FAILED, RunEventKind.CANCELLED}
)

KNOWN_RUN_EVENT_KINDS = frozenset(
    {
        RunEventKind.STARTED,
        RunEventKind.PROGRESS,
        RunEventKind.LOG,
        RunEventKind.ARTIFACT,
        RunEventKind.DIAGNOSTIC,
        *TERMINAL_RUN_EVENT_KINDS,
    }
)


def is_terminal_run_event(kind: str) -> bool:
    return kind in TERMINAL_RUN_EVENT_KINDS


class StagingAction(str, Enum):
    """What the service does to prepare the run directory. Closed vocabulary."""

    COPY = "copy"
    WRITE = "write"
    MKDIR = "mkdir"


class LogStream(str, Enum):
    STDOUT = "stdout"
    STDERR = "stderr"


class EnvEntry(BaseModel):
    """One environment variable, set explicitly rather than inherited by accident."""

    model_config = ConfigDict(frozen=True, extra="allow")

    name: str
    value: str

    @field_validator("name")
    @classmethod
    def _looks_like_an_env_name(cls, value: str) -> str:
        if not value or value[0] not in _ENV_NAME_START or not _ENV_NAME_REST.issuperset(value):
            raise ValueError(f"{value!r} is not a valid environment variable name")
        return value


class StagingEntry(BaseModel):
    """One file or directory prepared inside the run directory."""

    model_config = ConfigDict(frozen=True, extra="allow")

    action: StagingAction
    #: Always relative to the run directory, and always inside it.
    target: str
    source: str = ""
    content: str = ""

    @field_validator("target")
    @classmethod
    def _target_stays_inside(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("a staging entry must name a target")
        if stripped.startswith("/") or stripped.startswith("\\") or ":" in stripped.split("/")[0]:
            raise ValueError(f"staging target {value!r} must be relative to the run directory")
        if ".." in stripped.replace("\\", "/").split("/"):
            raise ValueError(f"staging target {value!r} must not escape the run directory")
        return stripped

    @model_validator(mode="after")
    def _action_matches_payload(self) -> StagingEntry:
        if self.action is StagingAction.COPY and not self.source.strip():
            raise ValueError("a copy staging entry must name a source")
        if self.action is not StagingAction.COPY and self.source:
            raise ValueError(f"{self.action.value!r} staging takes no source")
        if self.action is not StagingAction.WRITE and self.content:
            raise ValueError(f"{self.action.value!r} staging takes no content")
        return self


class ResourceLimits(BaseModel):
    """Bounds the service enforces. Every field optional; none of them a promise."""

    model_config = ConfigDict(frozen=True, extra="allow")

    wall_time_seconds: int | None = Field(default=None, gt=0)
    memory_bytes: int | None = Field(default=None, gt=0)
    max_output_bytes: int | None = Field(default=None, gt=0)
    cpu_count: int | None = Field(default=None, gt=0)
    #: Time between the request to stop and the kill. Absent means the service's own;
    #: the service caps it, and shortens it when it is itself ending.
    terminate_grace_seconds: float | None = Field(default=None, gt=0)


class ArtifactDeclaration(BaseModel):
    """A file the run is expected to produce, declared up front so it gets collected."""

    model_config = ConfigDict(frozen=True, extra="allow")

    name: str
    #: Relative glob inside the run directory.
    path: str
    media_type: str = ""
    optional: bool = True

    @field_validator("name", "path")
    @classmethod
    def _non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("an artifact declaration needs a name and a path")
        return value


class RunSpec(BaseModel):
    """Everything needed to start a run, as structured data (D-010).

    There is no shell anywhere in this object: ``argv`` is a list, the
    environment is a list of name/value pairs, staging is declarative, and the
    keys a shell string would arrive under are rejected outright.
    """

    # A provider can add ``diagnostics``, a list of ``Diagnostic``, with what the engineer
    # should know about a case that can run. A case check shows them.
    model_config = ConfigDict(frozen=True, extra="allow")

    argv: tuple[str, ...]
    #: Relative to the run directory. Empty means the run directory itself.
    cwd: str = ""
    env: tuple[EnvEntry, ...] = ()
    #: Parent-environment names that may be inherited, named one by one.
    env_passthrough: tuple[str, ...] = ()
    staging: tuple[StagingEntry, ...] = ()
    limits: ResourceLimits = ResourceLimits()
    artifacts: tuple[ArtifactDeclaration, ...] = ()
    #: Give the program a standard input that ends when the run must end, instead of an
    #: empty one. ``nw_capabilities.rank_guard`` needs it; nothing can be read from it.
    lifeline: bool = False

    @model_validator(mode="after")
    def _structured_not_shelled(self) -> RunSpec:
        smuggled = sorted(FORBIDDEN_RUNSPEC_KEYS.intersection(self.model_extra or {}))
        if smuggled:
            raise ValueError(
                f"RunSpec must not carry {smuggled}: providers return structured argv, and the "
                "service owns process creation (D-010)"
            )
        if not self.argv:
            raise ValueError("a RunSpec must name an executable")
        for index, item in enumerate(self.argv):
            if not item:
                raise ValueError(f"argv[{index}] is empty")
            if "\x00" in item or "\n" in item:
                raise ValueError(f"argv[{index}] contains a NUL or newline")
        if SHELL_METACHARACTERS.intersection(self.argv[0]):
            raise ValueError(
                f"argv[0] {self.argv[0]!r} looks like a shell line; pass the executable and its "
                "arguments as separate argv entries"
            )
        duplicates = sorted(
            {entry.name for entry in self.env if [e.name for e in self.env].count(entry.name) > 1}
        )
        if duplicates:
            raise ValueError(f"environment names must be unique, got duplicates {duplicates}")
        return self


class RunProgress(BaseModel):
    """Where a run has got to. ``fraction`` is 0..1 when it is knowable at all."""

    model_config = ConfigDict(frozen=True, extra="allow")

    fraction: float | None = Field(default=None, ge=0.0, le=1.0)
    stage: str = ""
    message: str = ""
    step: int | None = Field(default=None, ge=0)
    total_steps: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _step_fits_in_total(self) -> RunProgress:
        if self.step is not None and self.total_steps is not None and self.step > self.total_steps:
            raise ValueError("step must not exceed total_steps")
        return self


class RunLog(BaseModel):
    """One chunk of output, attributed to a stream."""

    model_config = ConfigDict(frozen=True, extra="allow")

    stream: LogStream
    text: str
    #: The process of a multi-process run that wrote it, when that is known.
    rank: int | None = Field(default=None, ge=0)


class RunArtifact(BaseModel):
    """Something the run produced, referenced by handle."""

    model_config = ConfigDict(frozen=True, extra="allow")

    name: str
    handle: ResourceHandle
    declared: bool = True


class RunEvent(BaseModel):
    """One event in an ordered run stream."""

    model_config = ConfigDict(frozen=True, extra="allow")

    run_id: str
    sequence: int = Field(ge=0)
    kind: str
    #: The run-event domain version, carried on every event (D-014).
    version: SemanticVersion
    timestamp: datetime | None = None
    progress: RunProgress | None = None
    log: RunLog | None = None
    artifact: RunArtifact | None = None
    diagnostic: Diagnostic | None = None
    exit_code: int | None = None
    error: ErrorEnvelope | None = None
    reason: str = ""
    details: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _known_kinds_carry_their_payload(self) -> RunEvent:
        if not self.kind.strip():
            raise ValueError("a run event must carry a kind")
        required = {
            RunEventKind.PROGRESS: "progress",
            RunEventKind.LOG: "log",
            RunEventKind.ARTIFACT: "artifact",
            RunEventKind.DIAGNOSTIC: "diagnostic",
            RunEventKind.FAILED: "error",
        }.get(self.kind)
        if required is not None and getattr(self, required) is None:
            raise ValueError(f"a {self.kind!r} event must carry {required!r}")
        if self.kind == RunEventKind.COMPLETED and self.exit_code is None:
            raise ValueError("a 'completed' event must carry an exit code")
        return self

    @property
    def is_terminal(self) -> bool:
        return is_terminal_run_event(self.kind)

    @property
    def is_known_kind(self) -> bool:
        return self.kind in KNOWN_RUN_EVENT_KINDS


def validate_run_event_order(events: tuple[RunEvent, ...] | list[RunEvent]) -> tuple[str, ...]:
    """The ordering contract, as a list of violations (empty means conforming).

    A conforming stream: one run id, sequences strictly increasing from 0,
    ``started`` first, exactly one terminal event, and nothing after it.
    """
    violations: list[str] = []
    if not events:
        return ("the stream is empty; a run emits at least a start and a terminal event",)

    run_ids = {event.run_id for event in events}
    if len(run_ids) != 1:
        violations.append(f"one stream carries {len(run_ids)} run ids: {sorted(run_ids)}")

    sequences = [event.sequence for event in events]
    if sequences[0] != 0:
        violations.append(f"the first event has sequence {sequences[0]}, expected 0")
    if any(later <= earlier for earlier, later in pairwise(sequences)):
        violations.append(f"sequences are not strictly increasing: {sequences}")

    if events[0].kind != RunEventKind.STARTED:
        violations.append(f"the first event is {events[0].kind!r}, expected 'started'")

    terminals = [index for index, event in enumerate(events) if event.is_terminal]
    if not terminals:
        violations.append("the stream has no terminal event")
    elif len(terminals) > 1:
        violations.append(f"the stream has {len(terminals)} terminal events")
    elif terminals[0] != len(events) - 1:
        violations.append(
            f"{len(events) - 1 - terminals[0]} events follow the terminal "
            f"{events[terminals[0]].kind!r} event"
        )
    return tuple(violations)
