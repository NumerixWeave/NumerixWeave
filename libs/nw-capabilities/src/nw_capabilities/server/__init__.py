"""Optional capability-server surface with lazy FastAPI imports."""

from __future__ import annotations

from typing import Any

from .handshake import (
    HEALTH_PATH,
    LOOPBACK_HOST,
    OPENAPI_PATH,
    SERVICE_NAME,
    SERVICE_PROTOCOL_VERSION,
    SYSTEM_PATH,
    HealthResponse,
    ReadyHandshake,
    SystemMetadataResponse,
    service_version,
)

AUTH_HEADER = "X-Auth-Token"


def __getattr__(name: str) -> Any:
    if name == "create_app":
        from .app import create_app

        return create_app
    if name in {"TokenAndCorsMiddleware", "generate_token", "is_allowed_origin"}:
        from . import auth

        return getattr(auth, name)
    if name == "serve":
        from .handshake import serve

        return serve
    raise AttributeError(name)


__all__ = [
    "AUTH_HEADER",
    "HEALTH_PATH",
    "LOOPBACK_HOST",
    "OPENAPI_PATH",
    "SERVICE_NAME",
    "SERVICE_PROTOCOL_VERSION",
    "SYSTEM_PATH",
    "HealthResponse",
    "ReadyHandshake",
    "SystemMetadataResponse",
    "TokenAndCorsMiddleware",
    "create_app",
    "generate_token",
    "is_allowed_origin",
    "serve",
    "service_version",
]
