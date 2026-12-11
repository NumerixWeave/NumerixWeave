"""Collective step status and the abort backstop.

A distributed run must not let one rank raise while its peers carry on into the next exchange
and block there until the transport timeout. Failures are therefore handled in three ways:

1. A check evaluated on globally agreed inputs is collective already: every rank raises the
   same error without communicating.
2. Every other check records its failure in the rank's :class:`StepStatus` and lets the rank
   continue to the next boundary (the end of a step, or of setup). There one
   :meth:`StepStatus.check` gathers every rank's record, folds the records identically, and,
   if any rank failed, raises the same exception on every rank.
3. Anything else, an uncaught exception or an error surfacing at a later sync, goes to the
   backstop of :func:`install_abort_handler`: the failing rank logs its traceback and ends
   the whole job through :meth:`Transport.abort <tidist.transport.Transport.abort>`.

The record
    A :class:`StatusLayout` fixes the record before the run: named failure kinds, each with
    the exception type every rank raises for it, and named scalar inputs of the next
    decisions (for example the local minimum of a time-step bound), each with a fold op
    (``min``, ``max`` or ``sum``). Every rank encodes its record as the same fixed number of
    bytes (:meth:`StatusLayout.record_dtype`), so a boundary is one ``allgather_array``:

    ============== ============ =========================================================
    Field          Type         Meaning
    ============== ============ =========================================================
    ``failures``   int64        bit k set: failure kind k was recorded on this rank
    ``first_kind`` int32        kind of the rank's first recorded failure, -1 if none
    ``length``     int32        bytes used in ``message``
    ``scalars``    float64[n]   the scalar contributions, in declaration order
    ``message``    uint8[m]     the first failure's message, UTF-8, cut to m bytes
    ============== ============ =========================================================

    All fields are little-endian and packed (no padding).

The fold
    Scalars are folded with :func:`tidist.reductions.fold_rank_order`. A scalar no rank
    contributed is the op's identity: ``+inf`` for ``min``, ``-inf`` for ``max``, 0 for
    ``sum``. A NaN contribution makes a ``min`` or ``max`` NaN. If any rank failed, the
    lowest failing rank decides the exception: the type of its first failure's kind and the
    message ``"rank r: <message>"``, with ``" (also failed: rank ...)"`` when other ranks
    failed too. Every rank builds the same exception from the same gathered bytes. The
    exception carries ``failing_ranks`` (a tuple) as an attribute; on the rank whose own
    exception was recorded, it is raised ``from`` that exception.
"""

from __future__ import annotations

import math
import sys
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import IO, Any

import numpy as np

from .reductions import fold_rank_order
from .transport import Transport

SCALAR_OPS = ("min", "max", "sum")
"""Fold operations of a status scalar."""

MAX_FAILURE_KINDS = 63
"""Failure kinds one layout can declare: one bit each in the int64 ``failures`` word."""

DEFAULT_MESSAGE_BYTES = 512
"""Default capacity of the message field, in UTF-8 bytes."""

DEFAULT_FAILURES: Mapping[str, type[BaseException]] = {"error": RuntimeError}
"""The failure kinds of a layout that declares none."""

_IDENTITY = {"min": math.inf, "max": -math.inf, "sum": 0.0}

__all__ = [
    "DEFAULT_FAILURES",
    "DEFAULT_MESSAGE_BYTES",
    "MAX_FAILURE_KINDS",
    "SCALAR_OPS",
    "StatusLayout",
    "StatusService",
    "StepStatus",
    "install_abort_handler",
]


@dataclass(frozen=True)
class StatusLayout:
    """The fixed shape of a status record: failure kinds, scalar inputs, message capacity.

    Every rank must build the same layout for a given boundary; the record size is checked
    by the gather, the names are not.

    Attributes:
        failures: ``(name, exception type)`` per failure kind; kind k is bit k.
        scalars: ``(name, op)`` per scalar, op in :data:`SCALAR_OPS`.
        message_bytes: capacity of the message field in bytes (>= 1).
    """

    failures: tuple[tuple[str, type[BaseException]], ...]
    scalars: tuple[tuple[str, str], ...] = ()
    message_bytes: int = DEFAULT_MESSAGE_BYTES

    @classmethod
    def build(
        cls,
        failures: Mapping[str, type[BaseException]] | None = None,
        scalars: Mapping[str, str] | None = None,
        message_bytes: int = DEFAULT_MESSAGE_BYTES,
    ) -> StatusLayout:
        """Build and validate a layout; ``failures=None`` uses :data:`DEFAULT_FAILURES`.

        Raises:
            ValueError: no failure kinds, more than :data:`MAX_FAILURE_KINDS`, an unknown
                scalar op, a name used twice, or ``message_bytes < 1``.
            TypeError: a failure type that is not an exception class.
        """
        kinds = dict(DEFAULT_FAILURES if failures is None else failures)
        ops = dict(scalars or {})
        if not kinds:
            raise ValueError("a status layout needs at least one failure kind")
        if len(kinds) > MAX_FAILURE_KINDS:
            raise ValueError(f"at most {MAX_FAILURE_KINDS} failure kinds, got {len(kinds)}")
        for name, exc_type in kinds.items():
            if not (isinstance(exc_type, type) and issubclass(exc_type, BaseException)):
                raise TypeError(f"failure kind {name!r}: {exc_type!r} is not an exception class")
        for name, op in ops.items():
            if op not in SCALAR_OPS:
                raise ValueError(
                    f"scalar {name!r}: unknown op {op!r}; expected one of {SCALAR_OPS}"
                )
        clash = set(kinds) & set(ops)
        if clash:
            raise ValueError(f"names used for both a failure kind and a scalar: {sorted(clash)}")
        if (
            isinstance(message_bytes, bool)
            or not isinstance(message_bytes, int)
            or message_bytes < 1
        ):
            raise ValueError(f"message_bytes must be a positive int, got {message_bytes!r}")
        return cls(tuple(kinds.items()), tuple(ops.items()), message_bytes)

    def record_dtype(self) -> np.dtype:
        """The packed little-endian structured dtype of one rank's record."""
        return np.dtype(
            [
                ("failures", "<i8"),
                ("first_kind", "<i4"),
                ("length", "<i4"),
                ("scalars", "<f8", (len(self.scalars),)),
                ("message", "u1", (self.message_bytes,)),
            ]
        )

    def kind_index(self, kind: str | None) -> int:
        """Bit index of failure kind ``kind``; ``None`` is the first declared kind."""
        if kind is None:
            return 0
        for index, (name, _) in enumerate(self.failures):
            if name == kind:
                return index
        names = [name for name, _ in self.failures]
        raise KeyError(f"unknown failure kind {kind!r}; this layout declares {names}")

    def scalar_index(self, name: str) -> int:
        """Position of scalar ``name`` in the record."""
        for index, (scalar, _) in enumerate(self.scalars):
            if scalar == name:
                return index
        names = [scalar for scalar, _ in self.scalars]
        raise KeyError(f"unknown status scalar {name!r}; this layout declares {names}")


class StepStatus:
    """One rank's status record for a boundary, and the collective check that ends it.

    Between boundaries a rank calls :meth:`fail` and :meth:`contribute`; these are local.
    At the boundary every rank calls :meth:`check`, which gathers the records, clears this
    rank's record for the next boundary, and either returns the folded scalars or raises the
    same exception on every rank (see the module docstring).
    """

    def __init__(
        self,
        transport: Transport,
        *,
        failures: Mapping[str, type[BaseException]] | None = None,
        scalars: Mapping[str, str] | None = None,
        message_bytes: int = DEFAULT_MESSAGE_BYTES,
    ) -> None:
        self._transport = transport
        self.layout = StatusLayout.build(failures, scalars, message_bytes)
        self._dtype = self.layout.record_dtype()
        self.reset()

    def reset(self) -> None:
        """Clear this rank's record (local)."""
        self._failures = 0
        self._first_kind = -1
        self._message = ""
        self._cause: BaseException | None = None
        self._scalars = [_IDENTITY[op] for _, op in self.layout.scalars]

    @property
    def failed(self) -> bool:
        """Whether this rank has recorded a failure since the last check (local)."""
        return self._failures != 0

    def fail(self, error: str | BaseException, kind: str | None = None) -> None:
        """Record a failure on this rank and continue to the boundary (local).

        Args:
            error: the message, or the exception whose ``str()`` is the message. Only the
                rank's first failure keeps its message; later ones set their kind's bit.
            kind: a declared failure kind; ``None`` is the first one.
        """
        index = self.layout.kind_index(kind)
        if self._first_kind < 0:
            self._first_kind = index
            self._message = str(error)
            self._cause = error if isinstance(error, BaseException) else None
        self._failures |= 1 << index

    def contribute(self, name: str, value: float) -> None:
        """Fold ``value`` into this rank's contribution to scalar ``name`` (local).

        Repeated contributions before a check combine with the scalar's op, so a rank may
        contribute element by element or once with its local result.
        """
        index = self.layout.scalar_index(name)
        op = self.layout.scalars[index][1]
        pair = np.array([[self._scalars[index]], [float(value)]], dtype=np.float64)
        self._scalars[index] = float(fold_rank_order(pair, op)[0])

    def encode(self) -> np.ndarray:
        """This rank's record as a ``(itemsize,)`` int8 array, ready to gather."""
        record = np.zeros(1, dtype=self._dtype)
        payload = _truncate_utf8(self._message, self.layout.message_bytes)
        record["failures"] = self._failures
        record["first_kind"] = self._first_kind
        record["length"] = len(payload)
        record["scalars"][0] = self._scalars
        record["message"][0, : len(payload)] = np.frombuffer(payload, dtype=np.uint8)
        return record.view(np.int8)

    def check(self, timeout: float | None = None) -> dict[str, float]:
        """Gather every rank's record, fold it, and raise on failure (collective).

        Returns:
            The folded scalars by name; identical bits on every rank.

        Raises:
            The exception type of the lowest failing rank's first failure kind, on every rank.
        """
        own = self.encode()
        cause = self._cause
        self.reset()
        if self._transport.size() == 1:
            rows = own.reshape(1, -1)
        else:
            rows = self._transport.allgather_array(own, timeout)
        records = np.ascontiguousarray(rows).reshape(-1).view(self._dtype)
        error = _failure(self.layout, records)
        if error is not None:
            if error.failing_ranks[0] == self._transport.rank() and cause is not None:
                raise error from cause
            raise error
        return {
            name: float(fold_rank_order(records["scalars"][:, i], op))
            for i, (name, op) in enumerate(self.layout.scalars)
        }


def _truncate_utf8(text: str, limit: int) -> bytes:
    """``text`` as UTF-8, cut to at most ``limit`` bytes without splitting a character."""
    data = text.encode("utf-8", errors="replace")
    if len(data) <= limit:
        return data
    return data[:limit].decode("utf-8", errors="ignore").encode("utf-8")


def _failure(layout: StatusLayout, records: np.ndarray) -> BaseException | None:
    """The exception every rank raises for the gathered ``records``, or ``None``."""
    failing = tuple(int(r) for r in np.flatnonzero(records["failures"] != 0))
    if not failing:
        return None
    first = records[failing[0]]
    kind = int(first["first_kind"])
    if not 0 <= kind < len(layout.failures):
        kind = 0  # a record from a different layout; the gather already checked the size
    length = min(max(int(first["length"]), 0), layout.message_bytes)
    message = bytes(first["message"][:length]).decode("utf-8", errors="replace")
    text = f"rank {failing[0]}: {message}"
    if len(failing) > 1:
        text += f" (also failed: rank {', '.join(str(r) for r in failing[1:])})"
    error = layout.failures[kind][1](text)
    error.failing_ranks = failing  # type: ignore[attr-defined]
    return error


class StatusService:
    """The ``status`` service of a :class:`~tidist.context.DistributedContext`.

    It makes :class:`StepStatus` records on the context's transport and installs the abort
    backstop for it.
    """

    def __init__(self, transport: Transport) -> None:
        self._transport = transport

    def step_status(
        self,
        *,
        failures: Mapping[str, type[BaseException]] | None = None,
        scalars: Mapping[str, str] | None = None,
        message_bytes: int = DEFAULT_MESSAGE_BYTES,
    ) -> StepStatus:
        """A new :class:`StepStatus` with this layout on the context's transport."""
        return StepStatus(
            self._transport, failures=failures, scalars=scalars, message_bytes=message_bytes
        )

    def install_abort_handler(
        self, *, errorcode: int = 1, stream: IO[str] | None = None
    ) -> Callable[[], None]:
        """:func:`install_abort_handler` for the context's transport."""
        return install_abort_handler(self._transport, errorcode=errorcode, stream=stream)


def install_abort_handler(
    transport: Transport, *, errorcode: int = 1, stream: IO[str] | None = None
) -> Callable[[], None]:
    """Make an uncaught exception on this rank end the whole job instead of hanging it.

    Replaces ``sys.excepthook`` with a hook that writes ``tidist: uncaught exception on rank
    r of R; aborting the job`` and the traceback to ``stream`` (default ``sys.stderr``),
    flushes it, and calls ``transport.abort(errorcode)``: ``MPI_Abort`` of the job under MPI,
    otherwise an immediate exit of this process, after which the peers fail as soon as the
    transport sees the connection close, or at their timeout. Without it the peers of a rank
    that died outside a status boundary would block until the transport timeout, or with
    some launchers until the wall-time limit.

    It covers exceptions that reach the top level of the main thread (``KeyboardInterrupt``
    included), not exceptions in other threads. Under ``python -m mpi4py`` an uncaught
    exception already aborts the job; installing the hook as well is harmless. With one rank
    there is no peer to free, so nothing is installed.

    Returns:
        A function that restores the previous hook, if this one is still installed.
    """
    if transport.size() == 1:
        return lambda: None
    rank, size = transport.rank(), transport.size()

    def hook(exc_type: type[BaseException], exc: BaseException, tb: Any) -> None:
        try:
            out = sys.stderr if stream is None else stream
            out.write(f"tidist: uncaught exception on rank {rank} of {size}; aborting the job\n")
            traceback.print_exception(exc_type, exc, tb, file=out)
            out.flush()
        finally:
            transport.abort(errorcode)

    previous = sys.excepthook
    sys.excepthook = hook

    def uninstall() -> None:
        if sys.excepthook is hook:
            sys.excepthook = previous

    return uninstall
