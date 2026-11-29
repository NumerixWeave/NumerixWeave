"""Import-light service identity and the loopback READY handshake."""

from __future__ import annotations

import asyncio
import socket
import sys
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import TextIO

from pydantic import BaseModel, ConfigDict

from ..contracts import SemanticVersion

SERVICE_NAME = "NumerixWeave capability service"
SERVICE_PROTOCOL_VERSION = SemanticVersion(major=1, minor=0, patch=0)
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


async def _serve_bound_socket(
    *,
    host: str,
    port: int,
    token: str,
    run_root: Path | None = None,
) -> None:
    """Bind first, start Uvicorn on that socket, then emit READY exactly once."""

    if host != LOOPBACK_HOST:
        raise ValueError(f"capability service must bind to {LOOPBACK_HOST}, got {host!r}")
    if not 0 <= port <= 65535:
        raise ValueError("port must be between 0 and 65535")

    from uvicorn import Config, Server

    from .app import create_app

    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((LOOPBACK_HOST, port))
    listener.listen(2048)
    listener.setblocking(False)
    actual_port = int(listener.getsockname()[1])

    config = Config(
        app=create_app(token, run_root=run_root),
        host=LOOPBACK_HOST,
        port=actual_port,
        log_config=None,
        log_level="error",
        access_log=False,
        lifespan="on",
    )
    server = Server(config=config)
    task = asyncio.create_task(server.serve(sockets=[listener]))
    try:
        while not server.started:
            if task.done():
                await task
                raise RuntimeError("capability service stopped before startup")
            await asyncio.sleep(0.005)
        ReadyHandshake(port=actual_port, token=token).emit()
        await task
    finally:
        listener.close()


def serve(
    *,
    host: str,
    port: int,
    token: str,
    run_root: Path | None = None,
) -> None:
    """Run the capability service until its supervisor requests shutdown."""

    asyncio.run(
        _serve_bound_socket(
            host=host,
            port=port,
            token=token,
            run_root=run_root,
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
