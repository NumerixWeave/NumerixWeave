"""Import-light service identity and the loopback READY handshake."""

from __future__ import annotations

import asyncio
import os
import socket
import sys
import threading
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, TextIO

from pydantic import BaseModel, ConfigDict

from ..contracts import SemanticVersion

SERVICE_NAME = "NumerixWeave capability service"
SERVICE_PROTOCOL_VERSION = SemanticVersion(major=1, minor=4, patch=0)
HEALTH_PATH = "/api/healthz"
SYSTEM_PATH = "/api/system"
OPENAPI_PATH = "/api/openapi.json"
LOOPBACK_HOST = "127.0.0.1"


def service_version() -> str:
    """Return the installed distribution version without importing an app."""

    try:
        return metadata.version("nw-capabilities")
    except metadata.PackageNotFoundError:  # pragma: no cover - source-only fallback
        return "0+unknown"


class HealthResponse(BaseModel):
    """Unauthenticated liveness and protocol-major negotiation payload."""

    model_config = ConfigDict(frozen=True)

    status: str = "ok"
    service: str = SERVICE_NAME
    protocol_version: SemanticVersion = SERVICE_PROTOCOL_VERSION


class SystemMetadataResponse(BaseModel):
    """Authenticated, client-neutral service metadata."""

    model_config = ConfigDict(frozen=True)

    service: str = SERVICE_NAME
    service_version: str
    protocol_version: SemanticVersion = SERVICE_PROTOCOL_VERSION
    auth_header: str
    openapi_path: str = OPENAPI_PATH
    #: The folders given with ``--allowed-root``, as absolute paths.
    allowed_roots: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReadyHandshake:
    """The single stdout record consumed by a supervising client."""

    port: int
    token: str

    def __post_init__(self) -> None:
        if not 1 <= self.port <= 65535:
            raise ValueError("READY port must be between 1 and 65535")
        if not self.token or any(character.isspace() for character in self.token):
            raise ValueError("READY token must be non-empty and contain no whitespace")

    def render(self) -> str:
        return f"READY {self.port} {self.token}"

    def emit(self, stream: TextIO = sys.stdout) -> None:
        stream.write(self.render() + "\n")
        stream.flush()


def _wait_for_stdin_eof() -> asyncio.Event:
    """Return an event that is set when the standard input ends.

    A daemon thread reads the descriptor itself: a pipe cannot be watched by every
    event loop, and the lock of ``sys.stdin`` would block the exit of the interpreter.
    """

    ended = asyncio.Event()
    loop = asyncio.get_running_loop()

    def drain() -> None:
        try:
            while os.read(0, 4096):
                pass
        except OSError:
            pass
        try:
            loop.call_soon_threadsafe(ended.set)
        except RuntimeError:  # The service has ended and closed its loop.
            pass

    threading.Thread(target=drain, name="nw-stdin-eof", daemon=True).start()
    return ended


async def _stop_at_stdin_eof(server: Any) -> None:
    await _wait_for_stdin_eof().wait()
    server.should_exit = True


async def _serve_bound_socket(
    *,
    host: str,
    port: int,
    token: str,
    run_root: Path | None = None,
    exit_on_stdin_eof: bool = False,
    allowed_roots: tuple[Path, ...] = (),
) -> None:
    """Bind first, start Uvicorn on that socket, then emit READY exactly once."""

    if host != LOOPBACK_HOST:
        raise ValueError(f"capability service must bind to {LOOPBACK_HOST}, got {host!r}")
    if not 0 <= port <= 65535:
        raise ValueError("port must be between 0 and 65535")

    from uvicorn import Config, Server

    from ..process_supervisor import DisconnectPolicy
    from ..services import ServicePolicy
    from .app import create_app

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((LOOPBACK_HOST, port))
    listener.listen(2048)
    listener.setblocking(False)
    actual_port = int(listener.getsockname()[1])

    config = Config(
        app=create_app(
            token,
            service_policy=ServicePolicy(allowed_roots=allowed_roots),
            run_root=run_root,
            # Without the pipe, the loss of the event stream is the only sign that the
            # client has died.
            disconnect_policy=(
                DisconnectPolicy.KEEP_RUNNING if exit_on_stdin_eof else DisconnectPolicy.CANCEL
            ),
        ),
        host=LOOPBACK_HOST,
        port=actual_port,
        log_config=None,
        log_level="error",
        access_log=False,
        lifespan="on",
        # Runs are stopped only after the open requests, and a request can wait
        # for a run: a cancellation for its grace and, with older uvicorn
        # versions, an event stream for its end. The desktop client kills the
        # service 5 s after SIGTERM.
        timeout_graceful_shutdown=1,
    )
    server = Server(config=config)
    task = asyncio.create_task(server.serve(sockets=[listener]))
    stdin_watch: asyncio.Task[None] | None = None
    try:
        while not server.started:
            if task.done():
                await task
                raise RuntimeError("capability service stopped before startup")
            await asyncio.sleep(0.005)
        ReadyHandshake(port=actual_port, token=token).emit()
        if exit_on_stdin_eof:
            # Not earlier: an exit requested during the startup skips the shutdown hook.
            stdin_watch = asyncio.create_task(_stop_at_stdin_eof(server))
        await task
    finally:
        if stdin_watch is not None:
            stdin_watch.cancel()
        listener.close()


def serve(
    *,
    host: str,
    port: int,
    token: str,
    run_root: Path | None = None,
    exit_on_stdin_eof: bool = False,
    allowed_roots: tuple[Path, ...] = (),
) -> None:
    """Run the capability service until its supervisor requests shutdown.

    With ``exit_on_stdin_eof`` the end of the standard input is such a request. A client
    that holds the write end of that pipe takes the service and its runs with it however
    it ends, and losing an event stream then no longer cancels a run.

    ``allowed_roots`` are the folders whose cases a client may name with absolute paths.
    """

    asyncio.run(
        _serve_bound_socket(
            host=host,
            port=port,
            token=token,
            run_root=run_root,
            exit_on_stdin_eof=exit_on_stdin_eof,
            allowed_roots=allowed_roots,
        )
    )


__all__ = [
    "HEALTH_PATH",
    "LOOPBACK_HOST",
    "OPENAPI_PATH",
    "SERVICE_NAME",
    "SERVICE_PROTOCOL_VERSION",
    "SYSTEM_PATH",
    "HealthResponse",
    "ReadyHandshake",
    "SystemMetadataResponse",
    "serve",
    "service_version",
]
