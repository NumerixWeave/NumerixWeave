"""The transport contract shared by every tidist transport.

A transport moves typed buffers between the R ranks of one job and runs the few small
collectives the status check and the host reductions need. It knows nothing about fields,
partitions or schedules: the exchange schedules pack field rows or planes into buffers, hand
them to :meth:`Transport.post`, and unpack after :meth:`Transport.wait`.

Buffers
    A buffer is a C-contiguous NumPy array of one of :data:`SUPPORTED_DTYPES` (float32,
    float64, int32, int64, int8), of any shape; a message carries ``buffer.size`` elements.
    Receive buffers must be writeable. The receive buffer must have the same dtype and
    element count as the matching send; the counts are validated collectively when a schedule
    is built, so a mismatch is a programming error. The loopback and serial transports detect
    it and raise :class:`TransportError`; the host transports detect it only where the
    backend does. A message of zero elements is valid; a transport may elide it, since both
    ends know the count. Device transports (``nccl``) take one-dimensional Torch tensors on
    their device instead of NumPy arrays, under the same rules (:mod:`tidist.transport.nccl`).

    Buffers are allocated once per schedule and reused for every exchange.
    :meth:`BaseTransport.allocate_buffer` returns a zero-filled buffer of the kind the
    transport takes (exchange schedules allocate their staging through it). After ``post``
    and until ``wait`` returns, a send buffer must not be written and a receive buffer must
    not be read or written; the transport may read and write them at any point in between.

Fences
    A device transport may have to order the writes that filled a send buffer before the
    communication library reads it, and the received bytes before the caller's next read.
    ``post`` does the first and ``wait`` the second, so a caller that packs, posts, waits and
    unpacks needs nothing more. The seconds a fence spent blocking are added to
    :attr:`PendingExchange.fence_seconds`; host transports have no fences.

Messages, tags and matching
    A :class:`Message` names the peer rank, a tag in ``[0, MAX_TAG]`` (see
    :mod:`tidist.transport.tags` for the ``(schedule_id, channel, phase)`` packing) and the
    buffer. A send to peer ``p`` with tag ``t`` matches a receive from this rank with tag
    ``t`` posted on ``p``. Messages with the same ``(peer, tag)`` match in the order they
    were posted: within one ``post`` in list order, across posts in program order. Messages
    with different tags are independent.

    ``post`` issues the sends and the receives each sorted by ``(peer, tag)`` (stable), so
    the issue order is the same on both ends of a pair. Transports without tags (NCCL) rely
    on that order; tag-matching transports do not need it. Every rank must post its
    exchanges with a given peer in the same program order.

    Under ``nccl`` tags are ignored altogether, including across posts: the n-th message a
    rank sends to a peer matches the n-th message that peer receives from it, whichever
    schedule posted either. The posts of different schedules must therefore be issued in the
    same order on every rank, and the number of messages between a pair must agree. A
    mismatch is not detected: the exchange hangs (until the watchdog or a ``sync``-fence
    timeout ends it) or pairs messages of different schedules, rather than raising.

    A message to the rank itself (``peer == rank``, the local wrap of a periodic slab at
    R = 1) is copied locally. Its matching receive must be in the same ``post``.

Completion
    :meth:`Transport.post` returns a :class:`PendingExchange`. :meth:`Transport.wait` blocks
    until every send of it has left its buffer and every receive has landed, then returns.
    A device transport that orders on the GPU stream (``nccl`` with ``fence='stream'``)
    means this in stream order: the host may return first, and every kernel launched
    afterwards on the default stream sees the received bytes.
    Each pending exchange is waited exactly once. Several pending exchanges may be
    outstanding at the same time (different schedules), and they may be waited in any order.
    :meth:`Transport.exchange` is ``post`` followed by ``wait``.

Collectives
    :meth:`Transport.allgather_object`, :meth:`Transport.allgather_array` and
    :meth:`Transport.barrier` involve every rank, and every rank must call them in the same
    program order. They are independent of point-to-point traffic: a collective may run while
    an exchange is pending. ``allgather_*`` returns the contributions in rank order, and the
    result is identical (bitwise, for arrays) on every rank, which is what makes a rank-order
    fold of it identical everywhere.

Errors
    Every blocking call has a timeout: the ``timeout`` argument in seconds, or the
    transport's :meth:`Transport.default_timeout` (600 s unless the transport was built with
    another value or ``NW_TIDIST_TIMEOUT`` is set). Expiry raises :class:`TransportTimeout`.
    A peer that exits, a broken connection or a buffer mismatch raises
    :class:`TransportError`. Nothing is retried. After an error from ``wait`` the pending
    exchange is consumed, its receive buffers are undefined, and the message streams to the
    peers involved may be out of step: the only safe next calls are a collective status check
    (when the peers can still reach it) or :meth:`Transport.abort`.

    :meth:`Transport.abort` ends this process without unwinding (MPI: ``MPI_Abort`` of the
    whole job). Peers blocked on this rank then fail at their own timeout, or sooner where
    the transport sees the connection close.

Every method is called from one thread per rank. A transport is not thread-safe.
"""

from __future__ import annotations

import math
import os
import pickle
import sys
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NoReturn, Protocol, runtime_checkable

import numpy as np

from .tags import MAX_TAG, check_tag

DEFAULT_TIMEOUT_S = 600.0
"""Default timeout of every blocking transport call, in seconds."""

TIMEOUT_ENV = "NW_TIDIST_TIMEOUT"
"""Environment variable that overrides :data:`DEFAULT_TIMEOUT_S` (seconds, > 0)."""

SUPPORTED_DTYPES: tuple[np.dtype, ...] = tuple(
    np.dtype(t) for t in (np.float32, np.float64, np.int32, np.int64, np.int8)
)
"""Element types a message buffer may have."""

__all__ = [
    "DEFAULT_TIMEOUT_S",
    "MAX_TAG",
    "SUPPORTED_DTYPES",
    "TIMEOUT_ENV",
    "BaseTransport",
    "Message",
    "PendingExchange",
    "Transport",
    "TransportError",
    "TransportTimeout",
    "TransportUnavailable",
    "default_timeout",
]


class TransportError(RuntimeError):
    """A message could not be delivered: peer gone, connection broken or buffer mismatch."""


class TransportTimeout(TransportError, TimeoutError):
    """A blocking transport call did not complete within its timeout."""


class TransportUnavailable(TransportError):
    """The requested transport cannot be selected here (not implemented, or missing a dependency)."""


@dataclass(frozen=True)
class Message:
    """One point-to-point message: the peer rank, the tag and the typed buffer.

    For a send, ``buffer`` is read; for a receive, it is written. See the module docstring
    for the buffer rules.
    """

    peer: int
    tag: int
    buffer: Any


class PendingExchange:
    """Handle of a posted exchange; pass it to :meth:`Transport.wait` exactly once.

    ``fence_seconds`` is the time the transport's fences blocked for this exchange, in
    seconds: the one before posting once ``post`` returns, both after ``wait``. It stays 0.0
    on transports without fences and on a device transport ordering on the stream.
    """

    __slots__ = ("_backend", "_local", "_owner", "_waited", "fence_seconds", "n_recvs", "n_sends")

    def __init__(
        self,
        owner: object,
        backend: object,
        local: list[tuple[Any, Any]],
        n_sends: int,
        n_recvs: int,
    ) -> None:
        self._owner = owner
        self._backend = backend
        self._local = local
        self._waited = False
        self.fence_seconds = 0.0
        self.n_sends = n_sends
        self.n_recvs = n_recvs

    @property
    def waited(self) -> bool:
        """Whether :meth:`Transport.wait` has consumed this exchange (successfully or not)."""
        return self._waited


@runtime_checkable
class Transport(Protocol):
    """Point-to-point typed buffer exchange plus the small collectives of a distributed run.

    The full contract is in the module docstring of :mod:`tidist.transport.base`. The
    protocol has methods only (no data attributes), so ``isinstance`` checks work on it.
    """

    def name(self) -> str:
        """Short transport name recorded with a run.

        ``serial``, ``loopback``, ``gloo``, ``mpi`` or ``nccl``.
        """
        ...

    def rank(self) -> int:
        """This process's rank in ``[0, size())``."""
        ...

    def size(self) -> int:
        """Number of ranks R."""
        ...

    def default_timeout(self) -> float:
        """Timeout in seconds of a blocking call made with ``timeout=None``."""
        ...

    def post(self, sends: Sequence[Message], recvs: Sequence[Message]) -> PendingExchange:
        """Issue ``sends`` and ``recvs`` without waiting; buffers stay reserved until ``wait``."""
        ...

    def wait(self, pending: PendingExchange, timeout: float | None = None) -> None:
        """Block until every message of ``pending`` has completed."""
        ...

    def exchange(
        self, sends: Sequence[Message], recvs: Sequence[Message], timeout: float | None = None
    ) -> None:
        """``post`` then ``wait``."""
        ...

    def allgather_object(self, obj: Any, timeout: float | None = None) -> list[Any]:
        """Gather one picklable object from every rank; the list is in rank order."""
        ...

    def allgather_array(self, values: np.ndarray, timeout: float | None = None) -> np.ndarray:
        """Gather one array per rank into shape ``(size(), *values.shape)``, row r from rank r.

        Every rank must pass the same shape and dtype; otherwise every rank raises
        :class:`TransportError`.
        """
        ...

    def barrier(self, timeout: float | None = None) -> None:
        """Return once every rank has entered the barrier."""
        ...

    def abort(self, errorcode: int = 1) -> NoReturn:
        """End this process immediately with ``errorcode`` (and the whole job where possible)."""
        ...

    def close(self) -> None:
        """Release connections and threads. Idempotent; later calls other than ``close`` raise."""
        ...


def default_timeout(environ: Mapping[str, str] | None = None) -> float:
    """The default blocking timeout: ``NW_TIDIST_TIMEOUT`` if set, else :data:`DEFAULT_TIMEOUT_S`.

    Raises:
        ValueError: the variable is set but is not a positive number.
    """
    env = os.environ if environ is None else environ
    raw = env.get(TIMEOUT_ENV, "").strip()
    if not raw:
        return DEFAULT_TIMEOUT_S
    return _check_timeout(raw, source=TIMEOUT_ENV)


def _check_timeout(value: Any, *, source: str = "timeout") -> float:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{source} must be a positive number of seconds, got {value!r}") from None
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"{source} must be a finite positive number of seconds, got {value!r}")
    return seconds


def check_buffer(buffer: Any, *, writeable: bool, what: str) -> np.ndarray:
    """Validate a host message buffer and return it.

    Raises:
        TypeError: not a C-contiguous NumPy array of a supported dtype, or not writeable when
            ``writeable`` is set.
    """
    if not isinstance(buffer, np.ndarray):
        raise TypeError(f"{what}: buffer must be a numpy.ndarray, got {type(buffer).__name__}")
    if buffer.dtype not in SUPPORTED_DTYPES:
        names = ", ".join(str(d) for d in SUPPORTED_DTYPES)
        raise TypeError(f"{what}: buffer dtype {buffer.dtype} is not one of {names}")
    if not buffer.flags.c_contiguous:
        raise TypeError(f"{what}: buffer must be C-contiguous")
    if writeable and not buffer.flags.writeable:
        raise TypeError(f"{what}: receive buffer must be writeable")
    return buffer


def describe(message: Message) -> str:
    """``peer p, tag t`` for error messages."""
    return f"peer {message.peer}, tag {message.tag}"


class BaseTransport(ABC):
    """Shared validation, ordering, local copies and timeouts for the concrete transports.

    Subclasses implement the remote part: :meth:`_post_remote`, :meth:`_wait_remote`,
    :meth:`allgather_object` and :meth:`_close`. Messages to the rank itself never reach them.
    """

    _NAME = "base"

    def __init__(self, rank: int, size: int, timeout: float | None = None) -> None:
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise ValueError(f"size must be a positive int, got {size!r}")
        if isinstance(rank, bool) or not isinstance(rank, int) or not 0 <= rank < size:
            raise ValueError(f"rank must be an int in [0, {size}), got {rank!r}")
        self._rank = rank
        self._size = size
        self._timeout = default_timeout() if timeout is None else _check_timeout(timeout)
        self._closed = False

    # -- identity -----------------------------------------------------------------------------

    def name(self) -> str:
        return self._NAME

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._size

    def default_timeout(self) -> float:
        return self._timeout

    def __repr__(self) -> str:
        return f"{type(self).__name__}(rank={self._rank}, size={self._size})"

    # -- point to point -----------------------------------------------------------------------

    def post(self, sends: Sequence[Message], recvs: Sequence[Message]) -> PendingExchange:
        self._check_open()
        sends = [self._check_message(m, writeable=False, kind="send") for m in sends]
        recvs = [self._check_message(m, writeable=True, kind="receive") for m in recvs]
        key = _peer_tag
        sends.sort(key=key)
        recvs.sort(key=key)
        local = self._match_local(
            [m for m in sends if m.peer == self._rank], [m for m in recvs if m.peer == self._rank]
        )
        remote_sends = [m for m in sends if m.peer != self._rank]
        remote_recvs = [m for m in recvs if m.peer != self._rank]
        fence = self._fence_before_post()
        backend = self._post_remote(remote_sends, remote_recvs)
        pending = PendingExchange(self, backend, local, len(sends), len(recvs))
        pending.fence_seconds = fence
        return pending

    def wait(self, pending: PendingExchange, timeout: float | None = None) -> None:
        self._check_open()
        if not isinstance(pending, PendingExchange) or pending._owner is not self:
            raise TransportError("wait() got an exchange that was not posted on this transport")
        if pending._waited:
            raise TransportError("this exchange has already been waited")
        pending._waited = True
        seconds = self._timeout if timeout is None else _check_timeout(timeout)
        self._wait_remote(pending._backend, seconds)
        for src, dst in pending._local:
            self._copy_local(src, dst)
        pending.fence_seconds += self._fence_before_unpack()

    def exchange(
        self, sends: Sequence[Message], recvs: Sequence[Message], timeout: float | None = None
    ) -> None:
        self.wait(self.post(sends, recvs), timeout)

    # -- collectives --------------------------------------------------------------------------

    @abstractmethod
    def allgather_object(self, obj: Any, timeout: float | None = None) -> list[Any]: ...

    def allgather_array(self, values: np.ndarray, timeout: float | None = None) -> np.ndarray:
        self._check_open()
        array = np.ascontiguousarray(values)
        if array.dtype not in SUPPORTED_DTYPES:
            names = ", ".join(str(d) for d in SUPPORTED_DTYPES)
            raise TypeError(f"allgather_array: dtype {array.dtype} is not one of {names}")
        rows = self.allgather_object((array.dtype.str, array.shape, array.tobytes()), timeout)
        layouts = {(dtype, shape) for dtype, shape, _ in rows}
        if len(layouts) != 1:
            detail = "; ".join(
                f"rank {r}: {np.dtype(d)} {tuple(s)}" for r, (d, s, _) in enumerate(rows)
            )
            raise TransportError(f"allgather_array: ranks passed different arrays ({detail})")
        dtype, shape = layouts.pop()
        out = np.empty((self._size, *shape), dtype=np.dtype(dtype))
        for r, (_, _, payload) in enumerate(rows):
            out[r] = np.frombuffer(payload, dtype=out.dtype).reshape(shape)
        return out

    def barrier(self, timeout: float | None = None) -> None:
        self.allgather_object(None, timeout)

    # -- buffers ------------------------------------------------------------------------------

    def allocate_buffer(self, count: int, dtype: Any) -> Any:
        """A zero-filled one-dimensional message buffer of ``count`` elements of ``dtype``.

        Host transports return a NumPy array; a device transport returns a tensor on its
        device. ``dtype`` is anything ``numpy.dtype`` accepts, one of
        :data:`SUPPORTED_DTYPES`.
        """
        return np.zeros(int(count), dtype=np.dtype(dtype))

    # -- lifetime -----------------------------------------------------------------------------

    def abort(self, errorcode: int = 1) -> NoReturn:
        _flush_std_streams()
        os._exit(errorcode)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._close()

    def __enter__(self) -> BaseTransport:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # -- subclass hooks -----------------------------------------------------------------------

    @abstractmethod
    def _post_remote(self, sends: list[Message], recvs: list[Message]) -> object:
        """Issue messages to other ranks, already validated and sorted by ``(peer, tag)``."""

    @abstractmethod
    def _wait_remote(self, backend: object, timeout: float) -> None:
        """Complete what ``_post_remote`` returned, raising ``TransportTimeout`` on expiry."""

    def _close(self) -> None:  # noqa: B027 -- optional hook; most transports hold nothing
        """Release resources; called once by :meth:`close`."""

    def _fence_before_post(self) -> float:
        """Order the writes into the send buffers before the transfer; return seconds blocked."""
        return 0.0

    def _fence_before_unpack(self) -> float:
        """Order the received bytes before the caller reads them; return seconds blocked."""
        return 0.0

    def _check_buffer(self, buffer: Any, *, writeable: bool, what: str) -> Any:
        """Validate one message buffer of the kind this transport takes."""
        return check_buffer(buffer, writeable=writeable, what=what)

    def _buffer_layout(self, buffer: Any) -> tuple[str, int]:
        """``(dtype name, element count)`` of a validated buffer."""
        return str(buffer.dtype), int(buffer.size)

    def _copy_local(self, src: Any, dst: Any) -> None:
        """Copy a message to this rank itself (the receive buffer is already validated)."""
        np.copyto(dst.reshape(-1), src.reshape(-1))

    # -- helpers ------------------------------------------------------------------------------

    def _check_open(self) -> None:
        if self._closed:
            raise TransportError(f"{type(self).__name__} is closed")

    def _check_message(self, message: Message, *, writeable: bool, kind: str) -> Message:
        if not isinstance(message, Message):
            raise TypeError(f"{kind}: expected a tidist Message, got {type(message).__name__}")
        peer = message.peer
        if isinstance(peer, bool) or not isinstance(peer, (int, np.integer)):
            raise ValueError(f"{kind}: peer must be an int, got {peer!r}")
        if not 0 <= int(peer) < self._size:
            raise ValueError(f"{kind}: peer {peer} is outside [0, {self._size})")
        tag = check_tag(message.tag)
        what = f"{kind} with peer {peer}, tag {tag}"
        self._check_buffer(message.buffer, writeable=writeable, what=what)
        return Message(int(peer), tag, message.buffer)

    def _match_local(self, sends: list[Message], recvs: list[Message]) -> list[tuple[Any, Any]]:
        """Pair self-sends with self-receives of the same post, by tag in post order."""
        queues: dict[int, deque[Message]] = {}
        for m in sends:
            queues.setdefault(m.tag, deque()).append(m)
        pairs = []
        for r in recvs:
            queue = queues.get(r.tag)
            if not queue:
                raise TransportError(
                    f"receive from self (rank {self._rank}), tag {r.tag}, has no matching send "
                    "in the same post"
                )
            s = queue.popleft()
            self._check_match(s.buffer, r.buffer, f"self-message on rank {self._rank}, tag {r.tag}")
            pairs.append((s.buffer, r.buffer))
        leftover = [t for t, q in queues.items() if q]
        if leftover:
            raise TransportError(
                f"send to self (rank {self._rank}) with tags {sorted(leftover)} has no matching "
                "receive in the same post"
            )
        return pairs

    def _check_match(self, send: Any, recv: Any, what: str) -> None:
        (send_dtype, send_count), (recv_dtype, recv_count) = (
            self._buffer_layout(send),
            self._buffer_layout(recv),
        )
        if send_dtype != recv_dtype or send_count != recv_count:
            raise TransportError(
                f"{what}: sent {send_count} x {send_dtype} but the receive buffer holds "
                f"{recv_count} x {recv_dtype}"
            )


def _peer_tag(message: Message) -> tuple[int, int]:
    return (message.peer, message.tag)


def _flush_std_streams() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:  # a closed or replaced stream must not stop the abort
            pass


def dumps(obj: Any) -> bytes:
    """Pickle ``obj`` for a collective message."""
    return pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
