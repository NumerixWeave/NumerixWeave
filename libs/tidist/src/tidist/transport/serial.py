"""The one-rank transport.

``SerialTransport`` is the R = 1 identity: every message is a self-message, copied locally
when the exchange is waited (the local wrap of a periodic slab), and every collective
returns this rank's own contribution.
"""

from __future__ import annotations

from typing import Any

from .base import BaseTransport, Message, TransportError


class SerialTransport(BaseTransport):
    """Rank 0 of a one-rank job."""

    _NAME = "serial"

    def __init__(self, timeout: float | None = None) -> None:
        super().__init__(rank=0, size=1, timeout=timeout)

    def allgather_object(self, obj: Any, timeout: float | None = None) -> list[Any]:
        self._check_open()
        return [obj]

    def _post_remote(self, sends: list[Message], recvs: list[Message]) -> object:
        if sends or recvs:  # peer validation makes every message a self-message
            raise TransportError("serial transport has no remote peers")
        return None

    def _wait_remote(self, backend: object, timeout: float) -> None:
        return None
