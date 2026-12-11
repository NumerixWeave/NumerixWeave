"""The multi-process CPU transport over ``multiprocessing`` pipes.

``LoopbackTransport`` connects R processes on one machine through one duplex pipe per rank
pair. It is selected only by the test harness (:func:`tidist.testing.run_ranks`) and the
``python -m tidist.loopback`` launcher; production runs use ``host`` or a device transport.

Each pipe carries frames of two kinds: point-to-point messages keyed by tag, and collective
contributions keyed by a per-rank collective counter (every rank calls the collectives in the
same order, so the counters agree). A message frame carries its dtype and byte count, so a
receive buffer that does not match the send raises :class:`TransportError` on the receiver.

One sender thread and one receiver thread per peer move the bytes, so a large exchange in both
directions cannot deadlock on a full pipe, and arriving messages wait in an inbox until a
receive claims them. A receive claims the n-th message of its ``(peer, tag)`` stream when it
is the n-th receive posted for that stream, which is the MPI matching rule. A peer that exits
closes its pipe ends; anything still waiting on it raises ``TransportError`` at once instead
of waiting out the timeout.
"""

from __future__ import annotations

import pickle
import queue
import struct
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from multiprocessing.connection import Connection
from typing import Any

import numpy as np

from .base import (
    SUPPORTED_DTYPES,
    BaseTransport,
    Message,
    TransportError,
    TransportTimeout,
    _check_timeout,
    dumps,
)

_KIND_P2P = 0
_KIND_COLLECTIVE = 1
# kind (u8), tag or collective sequence (i64), dtype code (u8), payload bytes (i64)
_HEADER = struct.Struct("<BqBq")
_DTYPE_CODES = {dtype: code for code, dtype in enumerate(SUPPORTED_DTYPES)}
_NO_DTYPE = 255

_StreamKey = tuple[int, int, int]  # (peer, kind, tag)


@dataclass
class _Frame:
    dtype_code: int
    payload: bytes


@dataclass
class _Send:
    header: bytes
    payload: Any
    done: threading.Event = field(default_factory=threading.Event)
    error: BaseException | None = None


@dataclass
class _Posted:
    sends: list[tuple[Message, _Send]]
    recvs: list[tuple[Message, _StreamKey, int]]


def loopback_pipes(size: int, mp_context: Any) -> list[dict[int, Connection]]:
    """Create the full mesh of duplex pipes for ``size`` ranks.

    Returns one ``{peer: connection}`` mapping per rank. The parent passes entry ``r`` to rank
    ``r`` and must then close its own copies, so that a rank's exit closes the pipe for its
    peers.
    """
    if size < 1:
        raise ValueError(f"size must be positive, got {size}")
    ends: list[dict[int, Connection]] = [{} for _ in range(size)]
    for a in range(size):
        for b in range(a + 1, size):
            end_a, end_b = mp_context.Pipe(duplex=True)
            ends[a][b] = end_a
            ends[b][a] = end_b
    return ends


class LoopbackTransport(BaseTransport):
    """One rank of a loopback job; ``connections`` maps every other rank to its pipe end."""

    _NAME = "loopback"

    def __init__(
        self,
        rank: int,
        size: int,
        connections: Mapping[int, Connection],
        timeout: float | None = None,
    ) -> None:
        super().__init__(rank, size, timeout)
        expected = set(range(size)) - {rank}
        if set(connections) != expected:
            raise ValueError(
                f"rank {rank} of {size} needs pipes to ranks {sorted(expected)}, "
                f"got {sorted(connections)}"
            )
        self._conns = dict(connections)
        self._cv = threading.Condition()
        self._inbox: dict[_StreamKey, dict[int, _Frame]] = {}
        self._arrived: dict[_StreamKey, int] = {}
        self._posted: dict[_StreamKey, int] = {}
        self._peer_closed: dict[int, str] = {}
        self._collective_seq = 0
        self._outboxes: dict[int, queue.SimpleQueue[_Send | None]] = {}
        self._threads: list[threading.Thread] = []
        for peer, conn in self._conns.items():
            outbox: queue.SimpleQueue[_Send | None] = queue.SimpleQueue()
            self._outboxes[peer] = outbox
            for target, label in ((self._send_loop, "send"), (self._recv_loop, "recv")):
                arg = outbox if label == "send" else peer
                thread = threading.Thread(
                    target=target,
                    args=(conn, arg),
                    name=f"tidist-loopback-{label}-{rank}-{peer}",
                    daemon=True,
                )
                thread.start()
                self._threads.append(thread)

    # -- point to point -----------------------------------------------------------------------

    def _post_remote(self, sends: list[Message], recvs: list[Message]) -> object:
        posted_recvs = []
        for m in recvs:
            key = (m.peer, _KIND_P2P, m.tag)
            index = self._posted.get(key, 0)
            self._posted[key] = index + 1
            posted_recvs.append((m, key, index))
        posted_sends = []
        for m in sends:
            buf: np.ndarray = m.buffer
            header = _HEADER.pack(_KIND_P2P, m.tag, _DTYPE_CODES[buf.dtype], buf.nbytes)
            # memoryview casts refuse zero-size and 0-d arrays; send those as flat bytes.
            item = _Send(header, buf.reshape(-1) if buf.nbytes else b"")
            self._outboxes[m.peer].put(item)
            posted_sends.append((m, item))
        return _Posted(posted_sends, posted_recvs)

    def _wait_remote(self, backend: object, timeout: float) -> None:
        assert isinstance(backend, _Posted)
        deadline = time.monotonic() + timeout
        for message, key, index in backend.recvs:
            frame = self._take(
                key, index, deadline, f"message from rank {message.peer}, tag {message.tag}"
            )
            _unpack_into(frame, message)
        for message, item in backend.sends:
            self._finish_send(item, deadline, f"send to rank {message.peer}, tag {message.tag}")

    # -- collectives --------------------------------------------------------------------------

    def allgather_object(self, obj: Any, timeout: float | None = None) -> list[Any]:
        self._check_open()
        seconds = self._timeout if timeout is None else _check_timeout(timeout)
        deadline = time.monotonic() + seconds
        seq = self._collective_seq
        self._collective_seq += 1
        payload = dumps(obj)
        header = _HEADER.pack(_KIND_COLLECTIVE, seq, _NO_DTYPE, len(payload))
        items = []
        for peer in sorted(self._conns):
            item = _Send(header, payload)
            self._outboxes[peer].put(item)
            items.append((peer, item))
        result: list[Any] = [None] * self._size
        result[self._rank] = pickle.loads(payload)
        for peer in sorted(self._conns):
            key = (peer, _KIND_COLLECTIVE, seq)
            frame = self._take(key, 0, deadline, f"collective #{seq} contribution of rank {peer}")
            result[peer] = pickle.loads(frame.payload)
        for peer, item in items:
            self._finish_send(item, deadline, f"collective #{seq} send to rank {peer}")
        return result

    # -- lifetime -----------------------------------------------------------------------------

    def _close(self) -> None:
        for outbox in self._outboxes.values():
            outbox.put(None)
        for thread in self._threads:
            if thread.name.startswith("tidist-loopback-send"):
                thread.join(timeout=5.0)
        for conn in self._conns.values():
            try:
                conn.close()
            except OSError:
                pass

    # -- threads ------------------------------------------------------------------------------

    def _send_loop(self, conn: Connection, outbox: queue.SimpleQueue[_Send | None]) -> None:
        broken: BaseException | None = None
        while True:
            item = outbox.get()
            if item is None:
                return
            if broken is None:
                try:
                    conn.send_bytes(item.header)
                    conn.send_bytes(item.payload)
                except (OSError, ValueError) as exc:  # peer gone, or pipe closed under us
                    broken = exc
            item.error = broken
            item.done.set()

    def _recv_loop(self, conn: Connection, peer: int) -> None:
        reason = f"rank {peer} closed its connection (it exited or failed)"
        try:
            while True:
                kind, tag, dtype_code, nbytes = _HEADER.unpack(conn.recv_bytes())
                payload = conn.recv_bytes()
                if len(payload) != nbytes:
                    reason = (
                        f"rank {peer} sent a truncated frame ({len(payload)} of {nbytes} bytes)"
                    )
                    break
                key = (peer, kind, tag)
                with self._cv:
                    index = self._arrived.get(key, 0)
                    self._arrived[key] = index + 1
                    self._inbox.setdefault(key, {})[index] = _Frame(dtype_code, payload)
                    self._cv.notify_all()
        except (EOFError, OSError, struct.error):
            pass
        with self._cv:
            self._peer_closed[peer] = reason
            self._cv.notify_all()

    # -- helpers ------------------------------------------------------------------------------

    def _take(self, key: _StreamKey, index: int, deadline: float, what: str) -> _Frame:
        peer = key[0]
        with self._cv:
            while True:
                stream = self._inbox.get(key)
                if stream is not None and index in stream:
                    frame = stream.pop(index)
                    if not stream:
                        del self._inbox[key]
                    return frame
                if peer in self._peer_closed:
                    raise TransportError(f"rank {self._rank}: {what}: {self._peer_closed[peer]}")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TransportTimeout(f"rank {self._rank}: timed out waiting for {what}")
                self._cv.wait(remaining)

    def _finish_send(self, item: _Send, deadline: float, what: str) -> None:
        if not item.done.wait(max(0.0, deadline - time.monotonic())):
            raise TransportTimeout(f"rank {self._rank}: timed out on {what}")
        if item.error is not None:
            raise TransportError(f"rank {self._rank}: {what} failed: {item.error}") from item.error


def _unpack_into(frame: _Frame, message: Message) -> None:
    buf: np.ndarray = message.buffer
    sent = SUPPORTED_DTYPES[frame.dtype_code] if frame.dtype_code < len(SUPPORTED_DTYPES) else None
    if sent != buf.dtype or len(frame.payload) != buf.nbytes:
        count = len(frame.payload) // sent.itemsize if sent is not None else "?"
        raise TransportError(
            f"message from rank {message.peer}, tag {message.tag}: sent {count} x {sent} but "
            f"the receive buffer holds {buf.size} x {buf.dtype}"
        )
    if buf.nbytes:
        buf.reshape(-1).view(np.uint8)[:] = np.frombuffer(frame.payload, dtype=np.uint8)
